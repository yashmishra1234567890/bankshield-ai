"""B0: rules-only, read-only detector for synthetic ATO telemetry.

This is a deliberately simple baseline, not a bank's fraud policy.
No labels, simulator metadata, LLMs, or response execution are used.
"""
from __future__ import annotations

from datetime import timedelta, datetime
from decimal import Decimal
from uuid import UUID

from pydantic import Field
from .models import (
    AuthEvent, BeneficiaryEvent, DeviceEvent, PaymentEvent,
    EventBase, StrictModel, Timestamp, PaymentState,
)

# Freeze these illustrative choices before evaluating the benchmark.
RULESET_VERSION = "B0-v0.1"
WINDOW = timedelta(minutes=30)
ALERT_THRESHOLD = 60


class RuleHit(StrictModel):
    rule_id: str
    points: int
    evidence_ids: list[UUID]
    explanation: str


class DetectionAlert(StrictModel):
    account_id: UUID
    payment_id: UUID
    trigger_event_id: UUID
    trigger_state: PaymentState
    detected_at: Timestamp
    score: int = Field(ge=0, le=100)
    hits: list[RuleHit]
    ruleset_version: str = RULESET_VERSION


def _available_at(event: EventBase) -> datetime:
    return max(event.event_time, event.ingested_at)


def score_payment(payment: PaymentEvent, visible: list[EventBase]) -> tuple[int, list[RuleHit]]:
    """Score a payment observation using only earlier, already visible facts."""
    cutoff = _available_at(payment)
    start = payment.event_time - WINDOW
    recent = [
        e for e in visible
        if e.account_id == payment.account_id
        and start <= e.event_time <= payment.event_time
        and _available_at(e) <= cutoff
    ]
    hits: list[RuleHit] = []

    failures = [
        e for e in recent if isinstance(e, AuthEvent)
        and e.event_type == "login" and e.outcome == "failure"
    ]
    if len(failures) >= 3:
        hits.append(RuleHit(rule_id="R01", points=30,
                            evidence_ids=[e.event_id for e in failures],
                            explanation="Repeated unsuccessful authentication"))

    # Latest known trust state per device within the payment session.
    latest: dict[UUID, DeviceEvent] = {}
    for e in sorted(recent, key=lambda x: (x.event_time, x.ingested_at, x.event_id)):
        if isinstance(e, DeviceEvent) and payment.session_id is not None and e.session_id == payment.session_id:
            latest[e.device_id] = e
    unverified = [e for e in latest.values() if e.trust_state in {"unknown", "unverified", "revoked"}]
    if unverified:
        hits.append(RuleHit(rule_id="R02", points=30,
                            evidence_ids=[e.event_id for e in unverified],
                            explanation="Unverified device in payment session"))

    additions = [
        e for e in recent if isinstance(e, BeneficiaryEvent)
        and e.beneficiary_id == payment.beneficiary_id
        and e.event_type == "beneficiary_added" and e.outcome == "success"
    ]
    if additions:
        hits.append(RuleHit(rule_id="R03", points=25,
                            evidence_ids=[e.event_id for e in additions],
                            explanation="Recent beneficiary addition"))

    if payment.amount >= Decimal("50000.00"):
        hits.append(RuleHit(rule_id="R04", points=20,
                            evidence_ids=[payment.event_id],
                            explanation="Payment exceeds synthetic baseline amount"))

    return min(100, sum(hit.points for hit in hits)), hits


def detect(events: list[EventBase], account_id: UUID, snapshot_time: datetime) -> list[DetectionAlert]:
    """Replay payment observations and emit at most one first alert per payment.

    Not an authorization service. A settled-payment alert is still valid for
    investigation, but it never authorizes a hold.
    """
    if snapshot_time.tzinfo is None or snapshot_time.utcoffset() is None:
        raise ValueError("snapshot must be timezone-aware")
    seen: set[UUID] = set()
    for e in events:
        if e.account_id != account_id:
            raise ValueError("cross-account input rejected")
        if e.event_id in seen:
            raise ValueError("duplicate event ID")
        seen.add(e.event_id)

    visible = sorted(
        (e for e in events if _available_at(e) <= snapshot_time),
        key=lambda e: (_available_at(e), e.event_time, e.event_id),
    )
    alerts: list[DetectionAlert] = []
    alerted: set[UUID] = set()
    for event in visible:
        if not isinstance(event, PaymentEvent) or event.payment_id in alerted:
            continue
        if event.state not in {"initiated", "pending_settlement", "settled"}:
            continue
        score, hits = score_payment(event, visible)
        if score >= ALERT_THRESHOLD:
            alerts.append(DetectionAlert(
                account_id=account_id, payment_id=event.payment_id,
                trigger_event_id=event.event_id, trigger_state=event.state,
                detected_at=_available_at(event), score=score, hits=hits,
            ))
            alerted.add(event.payment_id)
    return alerts
