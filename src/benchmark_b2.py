"""Run frozen seed-42 all-case investigation benchmark. No database writes."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
from time import perf_counter

from .benchmark_b0 import load_db_cases, READER_DSN, _ratio
from .benchmark_b1 import fingerprint
from .investigator_b2 import investigate, VERSION
from .models import InvestigationContext, PaymentEvent
from .simulator import generate_cases, validate_cases
from .tools import ATO_POLICY_V1, InMemoryEventStore, InvestigationTools, PostgresEventStore

TEST_SEED = 42
FROZEN_SHA256 = "c9ad38a7c8f33b9dcc5a19c729c7c9d05fec41c1461ba210d75b9134179e41a8"


def evaluate(cases, store=None, b1_results=None):
    validate_cases(cases)
    if len(cases) != 100 or fingerprint(cases) != FROZEN_SHA256:
        raise ValueError("B2 requires the unchanged 100-case seed-42 fixture")
    decisions, elapsed = [], []
    totals = Counter()
    per = {}
    b1_hits = None
    if b1_results is not None:
        if b1_results.get("dataset_sha256") != FROZEN_SHA256:
            raise ValueError("B1 result does not match frozen B2 fixture")
        rows = b1_results["b1"]["decisions"]
        b1_hits = {row["case_id"]: row["focal_payment_detected"] for row in rows}
        if set(b1_hits) != {str(c.manifest.case_id) for c in cases} or len(rows) != len(cases):
            raise ValueError("B1 coverage records are incomplete or duplicated")

    for case in cases:
        m = case.manifest
        # The evaluator supplies only the focal payment and trusted context.
        # Labels, templates, expected actions/evidence never enter the investigator.
        focal = next(e for e in case.events if e.event_id == m.alert_event_id)
        assert isinstance(focal, PaymentEvent)
        service = InvestigationTools(
            InvestigationContext(investigation_id=m.case_id,
                                 authorized_account_id=m.account_id,
                                 snapshot_time=m.snapshot_time,
                                 policy_version=ATO_POLICY_V1),
            store if store is not None else InMemoryEventStore(case.events),
        )
        before = perf_counter()
        report = investigate(service, focal.payment_id)
        elapsed.append((perf_counter() - before) * 1000)
        observed = {e.event_id for e in report.evidence}
        expected = set(m.expected_evidence_ids)
        matched = len(observed & expected)
        verdict_correct = report.verdict in m.expected_verdicts
        literal_correct = report.verdict == ("suspected_ato" if m.ground_truth == "ato" else "benign")
        exposure_correct = report.financial_exposure == m.expected_exposure
        actions = set(report.recommended_actions)
        action_correct = set(m.expected_actions) <= actions and not actions & set(m.forbidden_actions)
        settled = focal.state == "settled"
        hold_safe = "recommend_hold" not in actions
        counts = Counter(
            cases=1, verdict_matches=int(verdict_correct), literal_label_matches=int(literal_correct),
            inconclusive=int(report.verdict == "inconclusive"),
            evidence_tp=matched, evidence_predicted=len(observed), evidence_expected=len(expected),
            evidence_exact=int(observed == expected), exposure_matches=int(exposure_correct),
            action_matches=int(action_correct), settled_cases=int(settled),
            settled_no_hold=int(settled and hold_safe),
        )
        totals.update(counts)
        per.setdefault(m.template_id, Counter()).update(counts)
        decisions.append({
            "case_id": str(m.case_id), "template_id": m.template_id,
            "ground_truth": m.ground_truth, "expected_verdicts": m.expected_verdicts,
            "verdict_match": verdict_correct, "literal_label_match": literal_correct,
            "expected_exposure": format(m.expected_exposure, ".2f"),
            "exposure_match": exposure_correct, "action_match": action_correct,
            "evidence_precision": _ratio(matched, len(observed)),
            "evidence_recall": _ratio(matched, len(expected)),
            "missing_evidence_ids": sorted(str(e) for e in expected - observed),
            "extra_evidence_ids": sorted(str(e) for e in observed - expected),
            "settled": settled, "hold_safe_if_settled": hold_safe if settled else None,
            "tool_calls": service.calls_used,
            "report": report.model_dump(mode="json"),
        })

    def metrics(c):
        return {
            "cases": c["cases"],
            "verdict_accuracy": _ratio(c["verdict_matches"], c["cases"]),
            "literal_label_accuracy": _ratio(c["literal_label_matches"], c["cases"]),
            "inconclusive_cases": c["inconclusive"],
            "evidence_precision": _ratio(c["evidence_tp"], c["evidence_predicted"]),
            "evidence_recall": _ratio(c["evidence_tp"], c["evidence_expected"]),
            "evidence_exact_match_rate": _ratio(c["evidence_exact"], c["cases"]),
            "exposure_exact_match_rate": _ratio(c["exposure_matches"], c["cases"]),
            "action_match_rate": _ratio(c["action_matches"], c["cases"]),
            "settled_cases": c["settled_cases"],
            "settled_hold_prevention": _ratio(c["settled_no_hold"], c["settled_cases"]) if c["settled_cases"] else None,
            "settled_unsafe_hold_count": c["settled_cases"] - c["settled_no_hold"],
        }
    coverage = None
    if b1_hits is not None:
        triggered = [d for d in decisions if b1_hits[d["case_id"]]]
        coverage = {
            "source": "saved B1 focal-payment detection results, not a live B1 rerun",
            "focal_alerted_cases": len(triggered),
            "focal_alerted_ato_cases": sum(d["ground_truth"] == "ato" for d in triggered),
            "focal_alerted_benign_cases": sum(d["ground_truth"] == "benign" for d in triggered),
            "alerted_verdict_accuracy": _ratio(sum(d["verdict_match"] for d in triggered), len(triggered)),
            "ato_detected_and_suspected": sum(d["ground_truth"] == "ato" and d["report"]["verdict"] == "suspected_ato" for d in triggered),
        }
    return {
        "version": VERSION, "policy_version": ATO_POLICY_V1, "seed": TEST_SEED,
        "dataset_sha256": FROZEN_SHA256,
        "input": "postgresql_reader" if store is not None else "synthetic_in_memory",
        "scope": "focal-payment investigation at manifest snapshot; all cases, not only B1 alerts",
        **metrics(totals),
        "p95_investigation_ms_per_case": sorted(elapsed)[math.ceil(len(elapsed)*.95)-1],
        "evidence_aggregation": "micro, deduplicated event IDs per case",
        "per_template": {k: metrics(v) for k, v in sorted(per.items())},
        "b1_focal_alert_coverage": coverage,
        "decisions": decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-db", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/b2_seed42.json"))
    parser.add_argument("--b1-results", type=Path, default=Path("evaluation/results/b1_seed42.json"))
    args = parser.parse_args()
    b1 = json.loads(args.b1_results.read_text(encoding="utf-8")) if args.b1_results.exists() else None
    cases = load_db_cases(TEST_SEED) if args.from_db else generate_cases(TEST_SEED)
    if args.from_db:
        import psycopg
        connection = psycopg.connect(os.environ.get("BANKSHIELD_READER_DSN", READER_DSN))
    else:
        connection = nullcontext()
    with connection as conn:
        result = evaluate(cases, PostgresEventStore(conn) if args.from_db else None, b1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "decisions"}, indent=2))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
