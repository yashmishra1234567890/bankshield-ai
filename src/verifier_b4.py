"""B4: independent, deterministic verification of candidate reports (no LLM).

Only trusted server code may construct verifier stores; global UUID lookup is
never exposed as an agent tool. Scope failures return rule codes, not event data.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
import hashlib
import json
from statistics import median
from typing import Protocol
from uuid import UUID, uuid5

from pydantic import ValidationError

from .models import (AuthEvent, BeneficiaryEvent, DeviceEvent, EventBase,
    IncidentReport, InvestigationContext, PaymentEvent, PaymentQuery, PolicyQuery,
    VerificationResult, Violation)
from .tools import (InMemoryEventStore, PostgresEventStore, EventStore,
                    InvestigationTools, TABLES, ToolError, ATO_POLICY_V1)

VERSION = "B4-v0.1"
ZERO = Decimal("0.00")
NAMESPACE = UUID("86db6abc-df54-4f58-9229-30c28fc4af51")
RULES = {
    "V01": "Strict report schema",
    "V02": "Report account matches authorized account",
    "V03": "Referenced event UUID exists uniquely",
    "V04": "Referenced event belongs to authorized account",
    "V05": "Event time and ingestion time at or before snapshot",
    "V06": "Canonical scalar field and compatible claim type",
    "V07": "Exact canonical field value and JSON type",
    "V08": "Temporal endpoints independently resolvable in scope",
    "V09": "Strict chronological ordering",
    "V10": "Focal payment scope and complete visible lifecycle",
    "V11": "Exact Decimal pending exposure",
    "V12": "Sufficient corroborating evidence for non-inconclusive verdict",
    "V13": "Uncertainty and required escalation",
    "V14": "Effective response policy and allowed recommendations",
    "V15": "Idempotent investigation identity",
}
REVIEW_RULES = {"V12", "V13"}
CLAIM_EVENT_TYPES = {
    "auth_anomaly": AuthEvent, "device_change": DeviceEvent,
    "beneficiary_change": BeneficiaryEvent, "payment_anomaly": PaymentEvent,
}
# Exact public, scalar fields only. Metadata is not evidence.
BASE_FIELDS = {"event_id", "account_id", "session_id", "event_time", "ingested_at",
               "source", "schema_version", "event_type"}
FIELDS = {
    AuthEvent: BASE_FIELDS | {"outcome", "device_id", "ip_address", "country_code", "auth_method", "failure_reason"},
    DeviceEvent: BASE_FIELDS | {"device_id", "device_type", "trust_state", "os_family"},
    BeneficiaryEvent: BASE_FIELDS | {"beneficiary_id", "device_id", "outcome"},
    PaymentEvent: BASE_FIELDS | {"payment_id", "beneficiary_id", "amount", "currency", "channel", "state", "state_version"},
}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class VerifierStore(EventStore, Protocol):
    def lookup(self, event_id: UUID) -> list[EventBase]: ...


class InMemoryVerifierStore(InMemoryEventStore):
    """Reuse scoped B2 reads, add a private exact-ID index for verifier checks."""
    def __init__(self, events):
        super().__init__(events)
        self._index = {}
        for event in self._events:
            self._index.setdefault(event.event_id, []).append(event)

    def lookup(self, event_id):
        return [e.model_copy(deep=True) for e in self._index.get(event_id, [])]


class PostgresVerifierStore(PostgresEventStore):
    """SELECT only, same dedicated reader role; exact ID lookup on fixed tables."""
    def lookup(self, event_id):
        from psycopg import sql
        from psycopg.rows import dict_row
        rows = []
        with self._connection.cursor(row_factory=dict_row) as cursor:
            for model, table in TABLES.items():
                cursor.execute(sql.SQL("SELECT * FROM public.{} WHERE event_id = %s LIMIT 2").format(
                    sql.Identifier(table)), (event_id,))
                rows.extend(model.model_validate(row) for row in cursor.fetchall())
        return rows


@dataclass(frozen=True)
class TrustedContext:
    """Inputs from the server, NOT from the report or model."""
    context: InvestigationContext
    focal_payment_id: UUID


@dataclass(frozen=True)
class VerifiedCandidate:
    result: VerificationResult
    report: IncidentReport | None
    payment_state: str | None
    exposure_available: bool
    report_sha256: str
    replayed: bool = False


class IdempotencyRegistry:
    """Bind one investigation ID to exactly one scope+candidate digest.

    A persistent audit run enforces replay binding across process restarts.
    No report or authorization is executed by this registry.
    """
    def __init__(self):
        self._digests = {}

    def bind(self, investigation_id, digest):
        prior = self._digests.setdefault(investigation_id, digest)
        return prior == digest


def _sufficient(report, verified, claims, payment, history):
    """Conservative evidence coverage, not a learned fraud classifier.

    Require a cited focal payment, relevant session auth and independent
    corroboration; benign clearance additionally requires positive trust/MFA
    and a historical or verified beneficiary. No truth labels are consulted.
    """
    first = payment.events[0]
    # A cited lifecycle record establishes the focal payment identity; the
    # verifier, not the agent's citation, determines the latest state.
    if not any(isinstance(e, PaymentEvent) and e.payment_id == payment.payment_id
               and (e.event_id, "amount") in claims or
               isinstance(e, PaymentEvent) and e.payment_id == payment.payment_id
               and (e.event_id, "state") in claims for e in verified.values()):
        return False
    lower = first.event_time - timedelta(hours=1)
    def relevant(e):
        return first.session_id is not None and e.session_id == first.session_id and lower <= e.event_time <= first.event_time
    recent = [e for e in verified.values() if relevant(e)]
    auth = [e for e in recent if isinstance(e, AuthEvent)]
    past = {e.payment_id: e for e in history if isinstance(e, PaymentEvent)
            and e.state == "settled" and e.payment_id != payment.payment_id and e.event_time < first.event_time}
    if not auth or len(past) < 3:
        return False
    ratio = payment.amount / median(e.amount for e in past.values())
    # Check independent telemetry rather than requiring redundant citations
    # for every baseline payment or every successful auth event.
    authenticated = {e.device_id for e in history if isinstance(e, AuthEvent) and relevant(e)
                     and e.device_id is not None and e.outcome == "success"
                     and e.event_type in {"login", "password_reset"}}
    latest_devices = {}
    for e in history:
        if isinstance(e, DeviceEvent) and e.device_id in authenticated and e.event_time <= first.event_time:
            if e.device_id not in latest_devices or (e.event_time, e.event_id) > (
                latest_devices[e.device_id].event_time, latest_devices[e.device_id].event_id):
                latest_devices[e.device_id] = e
    if report.verdict == "suspected_ato":
        risk_device = any(e.trust_state in {"unknown", "unverified", "revoked"}
                          and e.event_id in verified and (e.event_id, "trust_state") in claims
                          for e in latest_devices.values())
        # Two distinct corroborating signals; avoid accepting unusual amount alone.
        return ratio >= Decimal("2") and risk_device
    if report.verdict == "benign":
        trusted = {e.device_id for e in latest_devices.values() if e.trust_state == "trusted"
                   and (e.event_id, "trust_state") in claims}
        mfa = any(e.event_type == "mfa_challenge" and e.outcome == "success"
                  and e.device_id in trusted for e in auth)
        latest_bene = max((e for e in history if isinstance(e, BeneficiaryEvent)
                           and e.beneficiary_id == payment.beneficiary_id and e.outcome == "success"
                           and e.event_time <= first.event_time), key=lambda e: (e.event_time,e.event_id), default=None)
        known = bool(latest_bene and latest_bene.event_type == "beneficiary_verified")
        previously_paid = any(e.beneficiary_id == payment.beneficiary_id for e in past.values())
        return bool(trusted and mfa and known and (previously_paid or latest_bene.event_id in verified)
                    and Decimal("0.5") <= ratio <= Decimal("1.5"))
    return True


def verify(trusted: TrustedContext, candidate, store: VerifierStore,
           registry: IdempotencyRegistry | None = None) -> VerifiedCandidate:
    """Verify report independently of B3 tool results and benchmark labels."""
    ctx = InvestigationContext.model_validate(trusted.context.model_dump())
    focal = trusted.focal_payment_id
    violations = []
    def flag(code, message, event_id=None):
        v = Violation(rule_code=code, message=message, event_id=event_id)
        if v not in violations:
            violations.append(v)
    raw = candidate.model_dump(mode="json") if isinstance(candidate, IncidentReport) else candidate
    try:
        digest = sha256_json(raw)
    except (TypeError, ValueError):
        digest = sha256_json({"invalid_report_type": type(raw).__name__})
    try:
        report = IncidentReport.model_validate_json(canonical_json(raw))
    except (TypeError, ValueError, ValidationError):
        report = None
        flag("V01", "Candidate does not conform to IncidentReport schema.")
    scope_digest = sha256_json({"context": ctx.model_dump(mode="json"), "focal": str(focal), "report": digest})
    report_id = uuid5(NAMESPACE, scope_digest)
    if registry is not None and not registry.bind(ctx.investigation_id, scope_digest):
        flag("V15", "Investigation ID already bound to a different candidate or scope.")

    service = InvestigationTools(ctx.model_copy(update={"tool_call_budget": 12}), store)
    payment = None
    policy = None
    exposure = ZERO
    exposure_available = False
    verified = {}
    verified_fields = set()
    if report is not None:
        if report.account_id != ctx.authorized_account_id:
            flag("V02", "Candidate account is outside authorized scope.")
        cache = {}
        def resolve(event_id):
            if event_id in cache:
                return cache[event_id]
            rows = store.lookup(event_id)
            event = rows[0] if len(rows) == 1 else None
            if event is None:
                flag("V03", "Event UUID missing or not unique.", event_id)
            elif event.account_id != ctx.authorized_account_id:
                flag("V04", "Referenced event is outside authorized account.", event_id)
                event = None
            elif event.event_time > ctx.snapshot_time or event.ingested_at > ctx.snapshot_time:
                flag("V05", "Referenced event unavailable at snapshot.", event_id)
                event = None
            cache[event_id] = event
            return event

        for claim in report.evidence:
            event = resolve(claim.event_id)
            if event is None:
                continue
            if (claim.field_name not in FIELDS[type(event)] or
                    (claim.claim_type != "benign_context" and
                     not isinstance(event, CLAIM_EVENT_TYPES[claim.claim_type]))):
                flag("V06", "Field is not a canonical scalar or claim type is incompatible.", claim.event_id)
                continue
            actual = event.model_dump(mode="json")[claim.field_name]
            if type(actual) is not type(claim.observed_value) or actual != claim.observed_value:
                flag("V07", "Observed value or JSON type does not match immutable event.", claim.event_id)
                continue
            verified[claim.event_id] = event
            verified_fields.add((claim.event_id, claim.field_name))
        for t in report.temporal_claims:
            earlier, later = resolve(t.earlier_event_id), resolve(t.later_event_id)
            if earlier is None or later is None:
                flag("V08", "Temporal endpoints could not be independently resolved in scope.")
            if earlier is not None and later is not None and earlier.event_time >= later.event_time:
                flag("V09", "Temporal event_time is not strictly increasing.", t.earlier_event_id)
        if (report.verdict == "suspected_ato" and report.affected_payment_ids != [focal]) or (
            report.verdict != "suspected_ato" and report.affected_payment_ids):
            flag("V10", "Affected payment IDs do not match the focal-payment verdict scope.")
        try:
            payment = service.get_payment_context(PaymentQuery(account_id=ctx.authorized_account_id, payment_id=focal))
        except (ToolError, ValidationError):
            flag("V10", "Focal payment lifecycle is unavailable or invalid.")
        if payment is not None and report.account_id == ctx.authorized_account_id:
            # Candidate-conditional exposure, not the benchmark's hidden true label.
            exposure = payment.amount if report.verdict == "suspected_ato" and payment.current_state == "pending_settlement" else ZERO
            exposure_available = True
            if report.currency != payment.currency or report.financial_exposure != exposure:
                flag("V11", "Reported monetary exposure or currency differs from independent computation.")
        if report.verdict != "inconclusive":
            if payment is None:
                flag("V12", "Cannot corroborate verdict without focal lifecycle.")
            else:
                # Independent, bounded complete 30-day telemetry; fail to review on truncation.
                from .models import EventQuery
                query = EventQuery(account_id=ctx.authorized_account_id, start_time=ctx.snapshot_time-timedelta(days=30),
                                   end_time=ctx.snapshot_time, limit=200)
                try:
                    page = service.get_account_history(query)
                    if page.has_more or not _sufficient(report, verified, verified_fields, payment, page.events):
                        flag("V12", "Non-inconclusive verdict lacks sufficient corroborating evidence.")
                except (ToolError, ValidationError):
                    flag("V12", "Independent account history is incomplete.")
        if ((report.verdict == "inconclusive" and (not report.missing_context or report.recommended_actions != ["escalate"]))
            or (report.verdict == "suspected_ato" and "escalate" not in report.recommended_actions)
            or (report.verdict == "benign" and (report.missing_context or report.recommended_actions != ["no_action"]))):
            flag("V13", "Verdict uncertainty or escalation requirements not satisfied.")
        try:
            policy = service.retrieve_response_policy(PolicyQuery(account_id=ctx.authorized_account_id))
        except (ToolError, ValidationError):
            flag("V14", "Effective response policy unavailable.")
        if policy is not None and payment is not None:
            for action in report.recommended_actions:
                if not any(r.enabled and r.action == action and report.verdict in r.allowed_verdicts
                           and payment.current_state in r.allowed_payment_states for r in policy.rules):
                    flag("V14", f"Candidate recommendation {action} is not permitted by effective policy.")
        elif report.recommended_actions:
            flag("V14", "Recommendations cannot be validated without policy and payment context.")
    status = ("rejected" if any(v.rule_code not in REVIEW_RULES for v in violations)
              else "needs_review" if violations or (report and report.verdict == "inconclusive")
              else "accepted")
    result = VerificationResult(investigation_id=ctx.investigation_id, report_id=report_id,
        status=status, verified_evidence_ids=sorted(verified), recomputed_exposure=exposure,
        violations=violations, action_decisions=[], policy_version=ctx.policy_version)
    return VerifiedCandidate(result, report, payment.current_state if payment else None,
                             exposure_available, digest)
