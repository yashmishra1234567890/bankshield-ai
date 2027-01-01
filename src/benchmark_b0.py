"""Evaluate B0 on all 100 cases. Offline by default; --from-db uses PostgreSQL."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from time import perf_counter
from decimal import Decimal

from .detection import detect, RULESET_VERSION
from .models import AuthEvent, DeviceEvent, BeneficiaryEvent, PaymentEvent
from .simulator import Case, CaseManifest, generate_cases, validate_cases, LOCAL_DSN, MAX_SEED

READER_DSN = "postgresql://bankshield_reader:bankshield_reader_dev@127.0.0.1:5432/bankshield"
EVENT_TABLES = {
    "auth_events": AuthEvent,
    "device_events": DeviceEvent,
    "beneficiary_events": BeneficiaryEvent,
    "payment_events": PaymentEvent,
}


def load_db_cases(seed: int) -> list[Case]:
    """Trusted evaluator reads labels; a separate reader fetches event data."""
    import psycopg
    from psycopg import sql
    from psycopg.rows import dict_row

    if not 0 <= seed <= MAX_SEED:
        raise ValueError("seed outside supported range")
    with psycopg.connect(os.environ.get("BANKSHIELD_ADMIN_DSN", LOCAL_DSN),
                         row_factory=dict_row) as conn:
        rows = conn.execute(
            """SELECT * FROM benchmark.benchmark_cases
               WHERE seed >= %s AND seed < %s ORDER BY seed""",
            (seed * 1000, seed * 1000 + 100),
        ).fetchall()
    manifests = [CaseManifest.model_validate(row) for row in rows]

    cases = []
    with psycopg.connect(os.environ.get("BANKSHIELD_READER_DSN", READER_DSN),
                         row_factory=dict_row) as conn:
        for m in manifests:
            events = []
            for name, model in EVENT_TABLES.items():
                query = sql.SQL(
                    "SELECT * FROM public.{} WHERE account_id = %s "
                    "AND event_time <= %s AND ingested_at <= %s"
                ).format(sql.Identifier(name))
                rows = conn.execute(query, (m.account_id, m.snapshot_time, m.snapshot_time)).fetchall()
                events.extend(model.model_validate(row) for row in rows)
            cases.append(Case(m, events))
    return cases


def _ratio(n, d):
    return n / d if d else 0.0


def evaluate(cases: list[Case]) -> dict:
    validate_cases(cases)
    confusion = Counter({"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    per_template = {k: Counter({"tp": 0, "fp": 0, "fn": 0, "tn": 0}) for k in ("S01","S02","S03","S04","S05","S06")}
    elapsed = []
    decisions = []
    focal_hits = 0
    nonfocal_alerts = 0
    pre_settlement_focal = 0
    total_alerts = 0
    for case in cases:
        m = case.manifest
        # The detector receives only telemetry, scope, cutoff; no labels or alert anchor.
        start = perf_counter()
        alerts = detect(case.events, m.account_id, m.snapshot_time)
        elapsed.append((perf_counter() - start) * 1000)
        actual = m.ground_truth == "ato"
        predicted = bool(alerts)
        category = "tp" if actual and predicted else "fp" if predicted else "fn" if actual else "tn"
        confusion[category] += 1
        per_template[m.template_id][category] += 1
        focal = next(e for e in case.events if e.event_id == m.alert_event_id)
        focal_alert = next((a for a in alerts if a.payment_id == focal.payment_id), None)
        if actual and focal_alert:
            focal_hits += 1
            if focal_alert.trigger_state in {"initiated", "pending_settlement"}:
                pre_settlement_focal += 1
        total_alerts += len(alerts)
        nonfocal_alerts += sum(a.payment_id != focal.payment_id for a in alerts)
        decisions.append({
            "case_id": str(m.case_id), "template_id": m.template_id,
            "ground_truth": m.ground_truth, "predicted_ato": predicted,
            "category": category, "focal_payment_detected": focal_alert is not None,
            "alerts": [a.model_dump(mode="json") for a in alerts],
        })
    tp, fp, fn, tn = (confusion[k] for k in ("tp","fp","fn","tn"))
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {
        "ruleset_version": RULESET_VERSION,
        "case_count": len(cases),
        "confusion_matrix": dict(confusion),
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "false_positive_rate": _ratio(fp, fp + tn),
        "accuracy": _ratio(tp + tn, len(cases)),
        "focal_payment_recall": _ratio(focal_hits, tp + fn),
        "focal_ato_detected_before_settlement": pre_settlement_focal,
        "total_alerts": total_alerts,
        "nonfocal_alerts": nonfocal_alerts,
        "p95_replay_ms_per_case": sorted(elapsed)[math.ceil(len(elapsed) * .95)-1],
        "per_template": {k: dict(v) for k, v in per_template.items()},
        "decisions": decisions,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--from-db", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    cases = load_db_cases(args.seed) if args.from_db else generate_cases(args.seed)
    result = evaluate(cases)
    result["seed"] = args.seed
    result["input"] = "postgresql" if args.from_db else "synthetic_in_memory"
    summary = {k: v for k, v in result.items() if k != "decisions"}
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
