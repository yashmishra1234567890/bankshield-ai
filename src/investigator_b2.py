"""B2: deterministic, focal-payment investigation using only the six tools."""
from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from statistics import median
from uuid import UUID

from pydantic import ValidationError

from .models import (
    AuthEvent, BeneficiaryEvent, DeviceEvent, PaymentEvent, EventQuery, DeviceQuery,
    BeneficiaryQuery, PaymentQuery, PolicyQuery, IncidentReport, EvidenceClaim, TemporalClaim,
)
from .tools import InvestigationTools, ToolError

VERSION = "B2-v0.1"
ZERO = Decimal("0.00")
AMOUNT_SPIKE = Decimal("2.5")
NORMAL_RATIO = Decimal("1.25")


def _claim(e, verdict):
    if isinstance(e, AuthEvent):
        field, kind = "outcome", "auth_anomaly"
    elif isinstance(e, DeviceEvent):
        field, kind = "trust_state", "device_change"
    elif isinstance(e, BeneficiaryEvent):
        field, kind = "event_type", "beneficiary_change"
    else:
        field, kind = "state", "payment_anomaly"
    if verdict != "suspected_ato":
        kind = "benign_context"
    return EvidenceClaim(event_id=e.event_id, field_name=field,
                         observed_value=getattr(e, field), claim_type=kind)


def _unavailable(account, reason):
    return IncidentReport(account_id=account, verdict="inconclusive", severity="medium",
                          evidence=[], temporal_claims=[], affected_payment_ids=[],
                          financial_exposure=ZERO, currency="INR", recommended_actions=["escalate"],
                          missing_context=[reason],
                          summary="Investigation incomplete; financial exposure is not verified. Escalate for review.")


def investigate(tools: InvestigationTools, payment_id: UUID) -> IncidentReport:
    """Assess one payment as of the server snapshot, not the detector's old state."""
    ctx = tools.context
    account, snapshot = ctx.authorized_account_id, ctx.snapshot_time
    try:
        payment = tools.get_payment_context(PaymentQuery(account_id=account, payment_id=payment_id))
        policy = tools.retrieve_response_policy(PolicyQuery(account_id=account))
        start = snapshot - timedelta(days=30)
        query = dict(account_id=account, start_time=start, end_time=snapshot, limit=200)
        history = tools.get_account_history(EventQuery(**query))
        # Full point-in-time account window, narrowed to the focal session locally.
        auth = tools.get_authentication_events(EventQuery(**query))
        device = tools.get_device_history(DeviceQuery(**query))
        beneficiary = tools.get_beneficiary_history(BeneficiaryQuery(
            **query, beneficiary_id=payment.beneficiary_id))
    except (ToolError, ValidationError):
        return _unavailable(account, "Required payment, event history or policy unavailable.")
    if any(page.has_more for page in (history, auth, device, beneficiary)):
        return _unavailable(account, "Event history truncated at the V1 limit.")

    first = payment.events[0]
    latest = payment.events[-1]
    cutoff = first.event_time
    if cutoff < start:
        return _unavailable(account, "Payment initiation is outside the history window.")
    # Only information preceding or concurrent with initiation can explain the decision.
    def before(e):
        return e.event_time <= cutoff

    def recent(e):
        return before(e) and e.event_time >= cutoff - timedelta(hours=1)

    def same_session(e):
        return first.session_id is not None and e.session_id == first.session_id

    auth_recent = [e for e in auth.events if recent(e) and same_session(e)]
    logins = [e for e in auth_recent if e.event_type == "login" and e.outcome == "success"]
    login = max(logins, key=lambda e: (e.event_time, e.event_id), default=None)
    device_id = login.device_id if login else None
    device_prior = [e for e in device.events if before(e) and e.device_id == device_id]
    current_device = max(device_prior, key=lambda e: (e.event_time, e.event_id), default=None)
    device_recent = [e for e in device_prior if recent(e) and same_session(e)]
    mfa = any(e.event_type == "mfa_challenge" and e.outcome == "success"
              and e.device_id == device_id and login is not None
              and e.event_time >= login.event_time for e in auth_recent)
    # Recovery can have no successful password login; successful recovery plus MFA
    # identifies the focal device without assuming that a failed login succeeded.
    recovery = [e for e in auth_recent if e.event_type == "password_reset" and e.outcome == "success"]
    if login is None and recovery:
        recovered = max(recovery, key=lambda e: (e.event_time, e.event_id))
        device_id = recovered.device_id
        device_prior = [e for e in device.events if before(e) and e.device_id == device_id]
        current_device = max(device_prior, key=lambda e: (e.event_time, e.event_id), default=None)
        device_recent = [e for e in device_prior if recent(e) and same_session(e)]
        mfa = any(e.event_type == "mfa_challenge" and e.outcome == "success"
                  and e.device_id == device_id and e.event_time >= recovered.event_time for e in auth_recent)
    known_device = bool(current_device and current_device.trust_state == "trusted")
    untrusted = bool(current_device and current_device.trust_state in {"unknown", "unverified", "revoked"})
    beneficiary_prior = [e for e in beneficiary.events if before(e) and e.outcome == "success"]
    beneficiary_recent = [e for e in beneficiary.events if recent(e) and same_session(e)]
    last_beneficiary = max(beneficiary_prior, key=lambda e: (e.event_time, e.event_id), default=None)
    verified_beneficiary = bool(last_beneficiary and last_beneficiary.event_type == "beneficiary_verified")
    failed = sum(e.event_type == "login" and e.outcome == "failure" for e in auth_recent)

    # One settled record per historical payment; never double-count lifecycle rows.
    historical = {}
    for e in history.events:
        if isinstance(e, PaymentEvent) and e.payment_id != payment_id and e.event_time < cutoff and e.state == "settled":
            historical[e.payment_id] = e
    past = list(historical.values())
    reference = max(past, key=lambda e: (e.event_time, e.event_id), default=None)
    ratio = payment.amount / median(e.amount for e in past) if len(past) >= 3 else None

    missing = []
    if ratio is None:
        missing.append("At least three prior settled payments needed for amount baseline.")
    if first.session_id is None or not (login or recovery):
        missing.append("Focal session authentication or recovery not established.")
    if current_device is None:
        missing.append("Device trust evidence unavailable.")
    if not verified_beneficiary:
        missing.append("Beneficiary verification not established.")
    if (ratio is not None and ratio >= AMOUNT_SPIKE and untrusted and login is not None
            and not mfa):
        verdict = "suspected_ato"
    elif (ratio is not None and ratio <= NORMAL_RATIO and known_device and mfa
          and verified_beneficiary and (login or recovery)):
        verdict = "benign"
    else:
        verdict = "inconclusive"
        if not missing:
            missing.append("Signals do not establish either suspicion or a benign explanation.")

    # Evidence is chosen from telemetry, never from expected evidence IDs or labels.
    relevant = {e.event_id: e for e in [*auth_recent, *device_recent, *beneficiary_recent, latest]}
    if reference:
        relevant[reference.event_id] = reference
    ordered = sorted(relevant.values(), key=lambda e: (e.event_time, e.event_id))
    if len(ordered) > 30:
        return _unavailable(account, "Evidence exceeds the V1 report capacity.")
    evidence = [_claim(e, verdict) for e in ordered]
    if reference:
        evidence = [e.model_copy(update={"claim_type": "benign_context"}) if e.event_id == reference.event_id else e for e in evidence]
    if len(evidence) < 30:
        evidence.append(EvidenceClaim(event_id=latest.event_id, field_name="amount",
                                      observed_value=format(payment.amount, ".2f"),
                                      claim_type="payment_anomaly" if verdict == "suspected_ato" else "benign_context"))
    temporal = [TemporalClaim(earlier_event_id=a.event_id, later_event_id=b.event_id)
                for a, b in zip(ordered, ordered[1:]) if a.event_time < b.event_time][:20]
    desired = (["recommend_hold", "escalate"] if payment.current_state == "pending_settlement" else ["escalate"]) if verdict == "suspected_ato" else (["no_action"] if verdict == "benign" else ["escalate"])
    actions = [action for action in desired if any(rule.enabled and rule.action == action
               and verdict in rule.allowed_verdicts and payment.current_state in rule.allowed_payment_states
               for rule in policy.rules)]
    if ("escalate" in desired and "escalate" not in actions) or not actions:
        return _unavailable(account, "Policy does not authorize the needed recommendation.")
    affected = [payment_id] if verdict == "suspected_ato" else []
    # This is focal, verified *pending* exposure, not account balance or realized loss.
    exposure = payment.amount if affected and payment.current_state == "pending_settlement" else ZERO
    ratio_text = format(ratio, ".2f") if ratio is not None else "unavailable"
    return IncidentReport(
        account_id=account, verdict=verdict,
        severity="high" if verdict == "suspected_ato" else "low" if verdict == "benign" else "medium",
        evidence=evidence, temporal_claims=temporal, affected_payment_ids=affected,
        financial_exposure=exposure, currency=payment.currency, recommended_actions=actions,
        missing_context=missing if verdict != "benign" else [],
        alternative_explanation="Legitimate device change or account recovery is possible; analyst confirmation is needed." if verdict != "benign" else None,
        summary=f"Focal payment state: {payment.current_state}; amount/history median ratio: {ratio_text}; "
                f"session login failures: {failed}; device trusted: {known_device}; MFA observed: {mfa}; "
                f"beneficiary verified: {verified_beneficiary}. Verdict: {verdict}. "
                "Pending exposure counts only the suspected focal payment. Actions are recommendations, not execution.",
    )
