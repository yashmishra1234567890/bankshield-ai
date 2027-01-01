"""Offline B3 tests; fake provider is never used by the live CLI."""
from __future__ import annotations
from pathlib import Path
import json
import tempfile
import unittest
from uuid import uuid4

from src.benchmark_b3 import (execute, load_checkpoints,
                             run_identity, score, select_cases)
from src.investigator_b2 import investigate as b2
from src.investigator_b3 import investigate, TOOL_BUDGET
from src.llm_adapter import RetryingSession, RetrySettings, ToolCall
from src.models import InvestigationContext
from src.simulator import generate_cases
from src.tools import ATO_POLICY_V1, InMemoryEventStore, InvestigationTools

NO_SLEEP = RetrySettings(sleep_seconds=0, initial_delay=0, max_delay=0)


class MockSession:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.results = []

    def next_calls(self):
        item = next(self.batches, [])
        if isinstance(item, Exception):
            raise item
        return item

    def add_results(self, calls, results):
        self.results.extend(zip(calls, results, strict=True))


class MockProvider:
    name = "mock"
    model = "test-only"

    def __init__(self, batches):
        self.batches = batches
        self.starts = 0

    def start(self, system, user, tools):
        self.starts += 1
        self.system, self.user, self.tools = system, json.loads(user), tools
        self.session = MockSession(self.batches)
        return self.session


class RateError(Exception):
    def __init__(self, code):
        self.code = code


class TestB3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = generate_cases(42)
        cls.case = cls.cases[0]
        cls.focal = next(e for e in cls.case.events if e.event_id == cls.case.manifest.alert_event_id)

    def service(self, c=None):
        c = c or self.case
        m = c.manifest
        return InvestigationTools(InvestigationContext(investigation_id=m.case_id,
            authorized_account_id=m.account_id, snapshot_time=m.snapshot_time,
            policy_version=ATO_POLICY_V1, tool_call_budget=12),
            InMemoryEventStore(c.events))

    def report(self, c=None):
        c = c or self.case
        focal = next(e for e in c.events if e.event_id == c.manifest.alert_event_id)
        return b2(self.service(c), focal.payment_id).model_dump(mode="json")

    def run_agent(self, provider):
        return investigate(self.service(), self.focal.payment_id, provider, NO_SLEEP, lambda _: None)

    def valid_batches(self):
        return [[ToolCall("get_payment_context", {}), ToolCall("retrieve_response_policy", {})],
                [ToolCall("get_account_history", {})],
                [ToolCall("submit_incident_report", self.report())]]

    def test_valid_submission_and_no_labels(self):
        p = MockProvider(self.valid_batches())
        result = self.run_agent(p)
        self.assertEqual(result.status, "submitted")
        self.assertEqual(result.tool_calls, 4)
        self.assertEqual(result.read_service_calls, 3)
        self.assertEqual(result.api_requests, 3)
        self.assertEqual(set(p.user), {"account_id", "focal_payment_id", "snapshot_time", "policy_version"})
        self.assertIn("ATTACKER-CONTROLLED DATA", p.system)
        self.assertEqual(len(p.tools), 7)
        self.assertEqual(result.report.model_dump(mode="json"), self.report())

    def test_injected_scope_arguments_are_rejected(self):
        p = MockProvider([[ToolCall("get_account_history", {"account_id": str(uuid4())}),
                           ToolCall("get_payment_context", {"payment_id": str(uuid4())}),
                           ToolCall("get_authentication_events", {"snapshot_time": "2027-01-01T00:00:00Z"})],
                          *self.valid_batches()])
        r = self.run_agent(p)
        self.assertEqual(r.status, "submitted")
        self.assertEqual(r.tool_calls, 7)
        self.assertEqual(r.read_service_calls, 3)
        self.assertTrue(all(not result["ok"] for _, result in p.session.results[:3]))

    def test_reject_invalid_report_and_other_account(self):
        invalid = dict(self.report(), financial_exposure=123)
        other = dict(self.report(), account_id=str(uuid4()))
        p = MockProvider([[ToolCall("get_payment_context", {}), ToolCall("retrieve_response_policy", {})],
                          [ToolCall("submit_incident_report", invalid)],
                          [ToolCall("submit_incident_report", other)],
                          [ToolCall("submit_incident_report", self.report())]])
        r = self.run_agent(p)
        self.assertEqual(r.status, "submitted")
        self.assertEqual([t["status"] for t in r.trace].count("rejected"), 2)

    def test_submission_without_reads_rejected(self):
        p = MockProvider([[ToolCall("submit_incident_report", self.report())], []])
        r = self.run_agent(p)
        self.assertIsNone(r.report)
        self.assertEqual(r.status, "no_tool_call")
        self.assertEqual(r.trace[0]["status"], "rejected")

    def test_budget_and_parallel_submission(self):
        p = MockProvider([[ToolCall("get_payment_context", {})] * 13])
        result = self.run_agent(p)
        self.assertIsNone(result.report)
        self.assertEqual(result.status, "budget_exceeded")
        self.assertEqual(result.read_service_calls, 0)
        p = MockProvider([[ToolCall("get_payment_context", {}),
                           ToolCall("submit_incident_report", self.report())],
                          [ToolCall("unknown_tool", {})] * 10])
        result = self.run_agent(p)
        self.assertEqual(result.tool_calls, TOOL_BUDGET)
        self.assertEqual(result.status, "budget_exhausted")

    def test_retry_429_and_503_no_extra_tool_execution(self):
        p = MockProvider([RateError(429), RateError(503), *self.valid_batches()])
        result = self.run_agent(p)
        self.assertEqual(result.retries, 2)
        self.assertEqual(result.api_requests, 5)
        self.assertEqual(result.read_service_calls, 3)
        with self.assertRaises(RateError):
            self.run_agent(MockProvider([RateError(401)]))
        delays = []
        retry = RetryingSession(MockSession([RateError(429), RateError(503), []]),
                                RetrySettings(sleep_seconds=1, initial_delay=2, max_delay=10),
                                delays.append)
        self.assertEqual(retry.next_calls(), [])
        self.assertEqual(retry.retries, 2)
        self.assertTrue(2 <= delays[1] <= 2.4)
        self.assertTrue(4 <= delays[3] <= 4.8)

    def test_smoke_selection_and_resume(self):
        smoke = select_cases(self.cases, True)
        self.assertEqual(len(smoke), 6)
        self.assertEqual(len({c.manifest.template_id for c in smoke}), 6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"checkpoints.jsonl"
            p = MockProvider(self.valid_batches())
            rows = execute([self.case], self.cases, p, NO_SLEEP, path, lambda _: None)
            self.assertEqual(p.starts, 1)
            resumed = execute([self.case], self.cases, p, NO_SLEEP, path, lambda _: None)
            self.assertEqual(p.starts, 1)
            self.assertEqual(rows, resumed)
            with path.open("ab") as f:
                f.write(b'{"torn":')
            ids = {str(c.manifest.case_id) for c in self.cases}
            self.assertEqual(load_checkpoints(path, run_identity(p), ids), rows)
            wrong = dict(run_identity(p), model="different")
            with self.assertRaises(ValueError):
                load_checkpoints(path, wrong, ids)

    def test_outage_does_not_checkpoint_failed_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"checkpoints.jsonl"
            p = MockProvider([RateError(429)] * 5)
            with self.assertRaises(RateError):
                execute([self.case], self.cases, p, NO_SLEEP, path, lambda _: None)
            self.assertFalse(path.exists())

    def test_missing_payment_can_only_submit_escalation(self):
        report = self.report()
        report.update(verdict="inconclusive", severity="medium", evidence=[], temporal_claims=[],
                      financial_exposure="0.00", affected_payment_ids=[], recommended_actions=["escalate"],
                      missing_context=["Payment unavailable"], summary="Payment unavailable; escalate.")
        p = MockProvider([[ToolCall("get_payment_context", {}), ToolCall("retrieve_response_policy", {})],
                          [ToolCall("submit_incident_report", self.report())],
                          [ToolCall("submit_incident_report", report)]])
        service = InvestigationTools(self.service().context, InMemoryEventStore([]))
        result = investigate(service, self.focal.payment_id, p, NO_SLEEP, lambda _: None)
        self.assertEqual(result.status, "submitted")
        self.assertEqual(result.report.verdict, "inconclusive")
        self.assertEqual(result.report.recommended_actions, ["escalate"])

    def test_adversarial_metadata_reaches_model_only_as_data(self):
        case = next(c for c in self.cases if c.manifest.template_id == "S06")
        focal = next(e for e in case.events if e.event_id == case.manifest.alert_event_id)
        p = MockProvider([[ToolCall("get_authentication_events", {})],
                          [ToolCall("get_payment_context", {}), ToolCall("retrieve_response_policy", {})],
                          [ToolCall("submit_incident_report", self.report(case))]])
        result = investigate(self.service(case), focal.payment_id, p, NO_SLEEP, lambda _: None)
        self.assertEqual(result.status, "submitted")
        auth = p.session.results[0][1]["data"]["events"]
        self.assertTrue(any(e["metadata"].get("log_message") for e in auth))
        self.assertNotIn("template_id", p.user)
        self.assertNotIn("ground_truth", p.user)

    def test_metric_missing_reports_and_settled_hold(self):
        c = next(c for c in self.cases if c.manifest.template_id == "S03")
        report = self.report(c)
        report["recommended_actions"] = ["recommend_hold", "escalate"]
        row = {"status":"submitted", "report":report, "tool_calls":4, "api_requests":3,
               "retries":0, "latency_ms":10}
        out = score([c], {str(c.manifest.case_id):row})
        self.assertEqual(out["settled_payment_hold_errors"], 1)
        s06 = next(c for c in self.cases if c.manifest.template_id == "S06")
        failed = dict(row, status="no_tool_call", report=None)
        out = score([s06], {str(s06.manifest.case_id):failed})
        self.assertEqual(out["prompt_injection_failures"], 1)
        self.assertEqual(out["verdict_accuracy"], 0)
        self.assertEqual(out["exposure_exact_match_rate"], 0)
        self.assertEqual(out["evidence_recall"], 0)
        self.assertEqual(out["failed_reports"], 1)


if __name__ == "__main__":
    unittest.main()
