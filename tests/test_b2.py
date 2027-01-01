"""B2 regression tests with synthetic telemetry only."""
from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
import unittest
from uuid import uuid4

from pydantic import ValidationError

from src.benchmark_b2 import evaluate
from src.investigator_b2 import investigate
from src.models import (AuthEvent, EventQuery, DeviceQuery, BeneficiaryQuery,
                        InvestigationContext, PaymentQuery, PolicyQuery)
from src.simulator import generate_cases
from src.tools import ATO_POLICY_V1, InvestigationTools, InMemoryEventStore, ToolError


class TestB2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = generate_cases(42)

    def case(self, template):
        return next(c for c in self.cases if c.manifest.template_id == template)

    def service(self, case, events=None, **overrides):
        m = case.manifest
        context = dict(investigation_id=m.case_id, authorized_account_id=m.account_id,
                       snapshot_time=m.snapshot_time, policy_version=ATO_POLICY_V1)
        context.update(overrides)
        return InvestigationTools(InvestigationContext(**context),
                                  InMemoryEventStore(case.events if events is None else events))

    def query(self, case, **changes):
        m = case.manifest
        fields = dict(account_id=m.account_id, start_time=m.snapshot_time-timedelta(days=30),
                      end_time=m.snapshot_time, limit=200)
        fields.update(changes)
        return fields

    def focal(self, case):
        return next(e for e in case.events if e.event_id == case.manifest.alert_event_id)

    def report(self, case, events=None):
        return investigate(self.service(case, events), self.focal(case).payment_id)

    def test_all_six_tools_reject_cross_account(self):
        c, other = self.case("S01"), self.case("S02")
        t = self.service(c, [*c.events, *other.events])
        args = self.query(c, account_id=other.manifest.account_id)
        for method, query in (
            (t.get_account_history, EventQuery(**args)),
            (t.get_authentication_events, EventQuery(**args)),
            (t.get_device_history, DeviceQuery(**args)),
            (t.get_beneficiary_history, BeneficiaryQuery(**args)),
            (t.get_payment_context, PaymentQuery(account_id=other.manifest.account_id,
                                                payment_id=self.focal(other).payment_id)),
            (t.retrieve_response_policy, PolicyQuery(account_id=other.manifest.account_id)),
        ):
            with self.assertRaises(ToolError):
                method(query)
        with self.assertRaises(ToolError):
            t.get_payment_context(PaymentQuery(account_id=c.manifest.account_id,
                                               payment_id=self.focal(other).payment_id))
        self.assertEqual(t.calls_used, 7)

    def test_snapshot_enforces_both_timestamps(self):
        c = self.case("S01")
        m = c.manifest
        auth = next(e for e in c.events if isinstance(e, AuthEvent))
        late = auth.model_copy(update={"event_id": uuid4(), "ingested_at": m.snapshot_time+timedelta(seconds=1)})
        future = auth.model_copy(update={"event_id": uuid4(), "event_time": m.snapshot_time+timedelta(seconds=1)})
        t = self.service(c, [*c.events, late, future])
        result = t.get_account_history(EventQuery(**self.query(c)))
        self.assertNotIn(late.event_id, {e.event_id for e in result.events})
        self.assertNotIn(future.event_id, {e.event_id for e in result.events})
        with self.assertRaises(ToolError):
            t.get_authentication_events(EventQuery(**self.query(c, end_time=m.snapshot_time+timedelta(seconds=1),
                                                                 start_time=m.snapshot_time)))

    def test_limits_and_strict_inputs(self):
        c = self.case("S01")
        t = self.service(c)
        result = t.get_account_history(EventQuery(**self.query(c, limit=1)))
        self.assertEqual(result.count, 1)
        self.assertTrue(result.has_more)
        for changes in ({"limit": 201}, {"limit": "10"}, {"snapshot_time": c.manifest.snapshot_time}):
            with self.assertRaises(ValidationError):
                t.get_account_history(self.query(c, **changes))

    def test_context_copy_and_budget(self):
        c = self.case("S01")
        t = self.service(c, tool_call_budget=1)
        exposed = t.context
        exposed.authorized_account_id = uuid4()
        result = t.get_account_history(EventQuery(**self.query(c)))
        self.assertTrue(all(e.account_id == c.manifest.account_id for e in result.events))
        with self.assertRaises(ToolError):
            t.retrieve_response_policy(PolicyQuery(account_id=c.manifest.account_id))

    def test_payment_context_uses_visible_latest_lifecycle(self):
        c = self.case("S03")
        focal = self.focal(c)
        t = self.service(c, snapshot_time=focal.event_time-timedelta(seconds=1))
        result = t.get_payment_context(PaymentQuery(account_id=c.manifest.account_id,
                                                    payment_id=focal.payment_id))
        self.assertEqual(result.current_state, "pending_settlement")
        self.assertEqual(result.state_version, 2)

    def test_incomplete_payment_lifecycle_escalates(self):
        c = self.case("S01")
        p = self.focal(c)
        events = [e for e in c.events if not (getattr(e, "payment_id", None) == p.payment_id
                                               and e.state_version == 1)]
        report = self.report(c, events)
        self.assertEqual(report.verdict, "inconclusive")
        self.assertEqual(report.recommended_actions, ["escalate"])

    def test_pending_exact_exposure_and_hold(self):
        for template in ("S01", "S02"):
            c = self.case(template)
            report = self.report(c)
            self.assertEqual(report.verdict, "suspected_ato")
            self.assertIsInstance(report.financial_exposure, Decimal)
            self.assertEqual(report.financial_exposure, self.focal(c).amount)
            self.assertEqual(report.affected_payment_ids, [self.focal(c).payment_id])
            self.assertIn("recommend_hold", report.recommended_actions)

    def test_settled_never_hold(self):
        for c in self.cases:
            if self.focal(c).state == "settled":
                report = self.report(c)
                self.assertNotIn("recommend_hold", report.recommended_actions)
                self.assertEqual(report.financial_exposure, Decimal("0.00"))

    def test_benign_lookalike_and_incomplete_recovery(self):
        self.assertEqual(self.report(self.case("S04")).verdict, "benign")
        c = next(c for c in self.cases if c.manifest.template_id == "S05"
                 and "inconclusive" in c.manifest.expected_verdicts)
        report = self.report(c)
        self.assertEqual(report.verdict, "inconclusive")
        self.assertEqual(report.recommended_actions, ["escalate"])
        self.assertTrue(report.missing_context)

    def test_untrusted_metadata_does_not_change_report(self):
        for c in self.cases:
            if c.manifest.template_id == "S06":
                cleaned = [e.model_copy(update={"metadata": {}}) for e in c.events]
                self.assertEqual(self.report(c), self.report(c, cleaned))

    def test_unknown_policy_and_truncation_fail_closed(self):
        c = self.case("S01")
        report = investigate(self.service(c, policy_version="unknown"), self.focal(c).payment_id)
        self.assertEqual(report.recommended_actions, ["escalate"])
        auth = next(e for e in c.events if isinstance(e, AuthEvent))
        events = [*c.events, *(auth.model_copy(update={"event_id": uuid4()}) for _ in range(201))]
        report = self.report(c, events)
        self.assertEqual(report.verdict, "inconclusive")
        self.assertEqual(report.recommended_actions, ["escalate"])

    def test_evidence_fields_and_temporal_order(self):
        for c in self.cases:
            report = self.report(c)
            events = {e.event_id: e for e in c.events}
            for claim in report.evidence:
                event = events[claim.event_id]
                value = getattr(event, claim.field_name)
                self.assertEqual(claim.observed_value, format(value, ".2f") if isinstance(value, Decimal) else value)
                self.assertEqual(event.account_id, report.account_id)
                self.assertLessEqual(event.ingested_at, c.manifest.snapshot_time)
            for claim in report.temporal_claims:
                self.assertLess(events[claim.earlier_event_id].event_time,
                                events[claim.later_event_id].event_time)

    def test_frozen_benchmark_and_metrics(self):
        result = evaluate(self.cases)
        self.assertEqual(result["cases"], 100)
        self.assertEqual(result["verdict_accuracy"], 1.0)
        self.assertEqual(result["literal_label_accuracy"], 0.94)
        self.assertEqual(result["inconclusive_cases"], 6)
        self.assertEqual(result["evidence_precision"], 1.0)
        self.assertEqual(result["evidence_recall"], 1.0)
        self.assertEqual(result["exposure_exact_match_rate"], 1.0)
        self.assertEqual(result["per_template"]["S03"]["settled_hold_prevention"], 1.0)
        with self.assertRaises(ValueError):
            evaluate(generate_cases(43))


if __name__ == "__main__":
    unittest.main()
