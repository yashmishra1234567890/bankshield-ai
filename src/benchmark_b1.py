"""Train on seeds 101–103, validate on 104, evaluate frozen seed 42.

python -m src.benchmark_b1
No database writes; --from-db optionally reads the frozen test dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from .benchmark_b0 import evaluate as evaluate_b0, load_db_cases, _ratio
from .detection import detect as detect_b0
from .behavioral_ml import fit_classifier, detect_b1, scored_observations, observations, VERSION
from .features import extract_features, FEATURE_NAMES, FEATURE_VERSION
from .models import PaymentEvent
from .simulator import generate_cases, validate_cases

TRAIN_SEEDS = (101, 102, 103)
VALIDATION_SEED = 104
TEST_SEED = 42
MAX_VALIDATION_FPR = 0.05
THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.01)


def account_ids(cases):
    return {c.manifest.account_id for c in cases}


def assert_disjoint(*splits):
    seen = set()
    for cases in splits:
        ids = account_ids(cases)
        if len(ids) != len(cases) or seen & ids:
            raise ValueError("account overlap between benchmark splits")
        seen |= ids


def fingerprint(cases):
    """Canonical hash of frozen fixtures (not used by the detector)."""
    h = hashlib.sha256()
    for c in sorted(cases, key=lambda c: str(c.manifest.case_id)):
        data = {"manifest": c.manifest.model_dump(mode="json"),
                "events": [e.model_dump(mode="json") for e in
                           sorted(c.events, key=lambda e: str(e.event_id))]}
        h.update(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def training_rows(cases):
    """Label the focal payment offline; past synthetic history is benign.

    One earliest visible observation per payment prevents repeated lifecycle
    records from overweighting a payment. Training, validation and inference
    use the same point-in-time feature extractor.
    """
    x, y = [], []
    for c in cases:
        m = c.manifest
        focal = next(e for e in c.events if e.event_id == m.alert_event_id)
        if not isinstance(focal, PaymentEvent):
            raise ValueError("invalid focal payment")
        visible, payments = observations(c.events, m.account_id, m.snapshot_time)
        seen = set()
        for p in payments:
            if p.payment_id in seen:
                continue
            seen.add(p.payment_id)
            x.append(extract_features(p, visible).values)
            y.append(int(m.ground_truth == "ato" and p.payment_id == focal.payment_id))
    return x, y


def choose_threshold(validation, model):
    """Select highest recall under the validation FPR budget, then precision."""
    scored = []
    for c in validation:
        m = c.manifest
        _, probabilities = scored_observations(c.events, m.account_id, m.snapshot_time, model)
        maximum = max((score for _, _, score in probabilities), default=0.0)
        scored.append((m.ground_truth == "ato", bool(detect_b0(c.events, m.account_id, m.snapshot_time)), maximum))
    candidates = []
    for threshold in THRESHOLDS:
        cm = Counter({"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        for actual, baseline, maximum in scored:
            predicted = baseline or maximum >= threshold
            cm["tp" if actual and predicted else "fp" if predicted else "fn" if actual else "tn"] += 1
        tp, fp, fn, tn = (cm[k] for k in ("tp","fp","fn","tn"))
        candidates.append({"threshold": threshold, "recall": _ratio(tp, tp+fn),
                           "precision": _ratio(tp, tp+fp), "fpr": _ratio(fp, fp+tn),
                           "confusion_matrix": dict(cm)})
    acceptable = [c for c in candidates if c["fpr"] <= MAX_VALIDATION_FPR]
    # B0 cannot be suppressed by the OR; if its FPR alone exceeds budget,
    # disable ML and explicitly document the missed target.
    selected = max(acceptable, key=lambda c: (c["recall"], c["precision"], -c["fpr"], c["threshold"])) if acceptable else candidates[-1]
    return selected, candidates


def train_and_calibrate():
    train = [case for seed in TRAIN_SEEDS for case in generate_cases(seed)]
    validation = generate_cases(VALIDATION_SEED)
    assert_disjoint(train, validation)
    x, y = training_rows(train)
    model = fit_classifier(x, y)
    threshold, candidates = choose_threshold(validation, model)
    constant = [name for i, name in enumerate(FEATURE_NAMES)
                if len({row[i] for row in x}) == 1]
    metadata = {
        "training_seeds": list(TRAIN_SEEDS), "validation_seed": VALIDATION_SEED,
        "training_accounts": len(train), "validation_accounts": len(validation),
        "training_payment_rows": len(y), "training_positive_rows": sum(y),
        "training_negative_rows": len(y)-sum(y),
        "selected_threshold": threshold["threshold"], "validation": threshold,
        "validation_candidates": candidates, "validation_fpr_budget": MAX_VALIDATION_FPR,
        "constant_training_features": constant,
        "features": list(FEATURE_NAMES), "feature_version": FEATURE_VERSION,
        "model": "StandardScaler + LogisticRegression(class_weight=balanced)",
    }
    return model, metadata, train, validation


def evaluate_b1(cases, model, threshold):
    validate_cases(cases)
    cm = Counter({"tp":0,"fp":0,"fn":0,"tn":0})
    per = {k: Counter({"tp":0,"fp":0,"fn":0,"tn":0}) for k in ("S01","S02","S03","S04","S05","S06")}
    elapsed, decisions = [], []
    total = focal_hits = before_settlement = nonfocal = 0
    for c in cases:
        m = c.manifest
        start = perf_counter()
        alerts = detect_b1(c.events, m.account_id, m.snapshot_time, model, threshold)
        elapsed.append((perf_counter()-start)*1000)
        actual = m.ground_truth == "ato"
        predicted = bool(alerts)
        category = "tp" if actual and predicted else "fp" if predicted else "fn" if actual else "tn"
        cm[category] += 1
        per[m.template_id][category] += 1
        focal = next(e for e in c.events if e.event_id == m.alert_event_id)
        hit = next((a for a in alerts if a.payment_id == focal.payment_id), None)
        if actual and hit:
            focal_hits += 1
            before_settlement += int(hit.trigger_state in {"initiated", "pending_settlement"})
        total += len(alerts)
        nonfocal += sum(a.payment_id != focal.payment_id for a in alerts)
        decisions.append({"case_id": str(m.case_id), "template_id": m.template_id,
                          "ground_truth": m.ground_truth, "predicted_ato": predicted,
                          "category": category, "focal_payment_detected": hit is not None,
                          "alerts": [a.model_dump(mode="json") for a in alerts]})
    tp, fp, fn, tn = (cm[k] for k in ("tp","fp","fn","tn"))
    precision, recall = _ratio(tp,tp+fp), _ratio(tp,tp+fn)
    return {
        "ruleset_version": VERSION, "case_count": len(cases), "confusion_matrix": dict(cm),
        "precision": precision, "recall": recall,
        "f1": _ratio(2*precision*recall,precision+recall),
        "false_positive_rate": _ratio(fp,fp+tn), "accuracy": _ratio(tp+tn,len(cases)),
        "focal_payment_recall": _ratio(focal_hits,tp+fn),
        "focal_ato_detected_before_settlement": before_settlement,
        "total_alerts": total, "nonfocal_alerts": nonfocal,
        "p95_replay_ms_per_case": sorted(elapsed)[math.ceil(len(elapsed)*.95)-1],
        "per_template": {k:dict(v) for k,v in per.items()}, "decisions": decisions,
    }


def compare(b0,b1):
    print("\nMetric                       B0          B1")
    print("-" * 47)
    for name in ("precision","recall","false_positive_rate","f1","p95_replay_ms_per_case","focal_payment_recall"):
        print(f"{name:27s} {b0[name]:10.4f} {b1[name]:11.4f}")
    print("\nTemplate       B0: TP FP FN TN     B1: TP FP FN TN")
    for template in b0["per_template"]:
        old = " ".join(f"{b0['per_template'][template][k]:2d}" for k in ("tp","fp","fn","tn"))
        new = " ".join(f"{b1['per_template'][template][k]:2d}" for k in ("tp","fp","fn","tn"))
        print(f"{template:14s} {old:19s} {new}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-db", action="store_true", help="read seed 42 from local PostgreSQL")
    p.add_argument("--output", type=Path, default=Path("evaluation/results/b1_seed42.json"))
    args = p.parse_args()
    # Complete fitting and threshold selection before loading the test accounts.
    model, meta, train, validation = train_and_calibrate()
    frozen = generate_cases(TEST_SEED)
    test = load_db_cases(TEST_SEED) if args.from_db else frozen
    assert_disjoint(train, validation, test)
    if fingerprint(test) != fingerprint(frozen):
        raise ValueError("PostgreSQL dataset does not match frozen seed 42")
    print(f"Training: {meta['training_accounts']} accounts / {meta['training_payment_rows']} payments")
    print(f"Validation: {meta['validation_accounts']} accounts; ML threshold: {meta['selected_threshold']:.2f}")
    print(f"Test: {len(test)} untouched accounts; seed={TEST_SEED}")
    print("Constant training features:", meta["constant_training_features"])
    b0 = evaluate_b0(test)
    b1 = evaluate_b1(test, model, meta["selected_threshold"])
    # OR contract: no B0-alerted payment can vanish in B1.
    by_case = {d["case_id"]:d for d in b1["decisions"]}
    for d in b0["decisions"]:
        old = {a["payment_id"] for a in d["alerts"]}
        new = {a["payment_id"] for a in by_case[d["case_id"]]["alerts"]}
        if not old <= new:
            raise AssertionError("B1 dropped a B0 payment alert")
    compare(b0,b1)
    result = {"seed":TEST_SEED, "input":"postgresql" if args.from_db else "synthetic_in_memory",
              "dataset_sha256":fingerprint(test), "training":meta,
              "b0":b0, "b1":b1, "confusion_matrix":b1["confusion_matrix"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2),encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
