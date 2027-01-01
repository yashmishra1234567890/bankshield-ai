"""B1: frozen B0 OR a lightweight, read-only behavioral classifier."""
from __future__ import annotations

from datetime import datetime
from uuid import UUID

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .detection import detect as detect_b0, score_payment, RuleHit
from .features import extract_features, FEATURE_NAMES, FEATURE_VERSION, available_at
from .models import EventBase, PaymentEvent, StrictModel, Timestamp, PaymentState

VERSION = "B1-v0.1"


class B1Alert(StrictModel):
    account_id: UUID
    payment_id: UUID
    trigger_event_id: UUID
    trigger_state: PaymentState
    detected_at: Timestamp
    rule_score: int
    hits: list[RuleHit]
    b0_triggered: bool
    ml_triggered: bool
    ml_score: float
    ml_threshold: float
    feature_values: dict[str, float]
    feature_evidence_ids: list[UUID]
    ruleset_version: str = VERSION
    feature_version: str = FEATURE_VERSION


def fit_classifier(rows, labels) -> Pipeline:
    """Only caller-provided training features/labels enter fit."""
    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=101)),
    ])
    model.fit(np.asarray(rows, dtype=float), np.asarray(labels, dtype=int))
    return model


def observations(events: list[EventBase], account_id: UUID, snapshot_time: datetime):
    if snapshot_time.tzinfo is None or snapshot_time.utcoffset() is None:
        raise ValueError("snapshot must be timezone-aware")
    if any(e.account_id != account_id for e in events):
        raise ValueError("cross-account input rejected")
    if len({e.event_id for e in events}) != len(events):
        raise ValueError("duplicate event ID")
    visible = sorted((e for e in events if available_at(e) <= snapshot_time),
                     key=lambda e: (available_at(e), e.event_time, e.event_id))
    payments = [e for e in visible if isinstance(e, PaymentEvent)
                and e.state in {"initiated", "pending_settlement", "settled"}]
    return visible, payments


def scored_observations(events, account_id, snapshot_time, model):
    visible, payments = observations(events, account_id, snapshot_time)
    features = [extract_features(p, visible) for p in payments]
    if not payments:
        return visible, []
    # One batch prediction per account; no estimator fitting here.
    rows = np.asarray([f.values for f in features], dtype=float)
    probabilities = model.predict_proba(rows)[:, list(model.classes_).index(1)]
    return visible, list(zip(payments, features, map(float, probabilities)))


def detect_b1(events, account_id, snapshot_time, model, threshold):
    """Earliest alert per payment, preserving every B0-alerted payment."""
    if not 0 <= threshold <= 1.01:
        raise ValueError("invalid ML threshold")
    b0_alerts = detect_b0(events, account_id, snapshot_time)
    b0_trigger_ids = {a.trigger_event_id for a in b0_alerts}
    visible, scored = scored_observations(events, account_id, snapshot_time, model)
    alerted = set()
    output = []
    for p, feature, probability in scored:
        if p.payment_id in alerted:
            continue
        rules = p.event_id in b0_trigger_ids
        ml = probability >= threshold
        if not (rules or ml):
            continue
        rule_score, hits = score_payment(p, visible)
        output.append(B1Alert(
            account_id=account_id, payment_id=p.payment_id, trigger_event_id=p.event_id,
            trigger_state=p.state, detected_at=available_at(p), rule_score=rule_score,
            hits=hits, b0_triggered=rules, ml_triggered=ml, ml_score=probability,
            ml_threshold=threshold, feature_values=feature.as_dict(),
            feature_evidence_ids=list(feature.evidence_ids),
        ))
        alerted.add(p.payment_id)
    return output
