"""BankShield AI v0.1 data contracts.

Python inputs: native UUID, datetime, and Decimal values.
JSON inputs: UUID/UTC timestamp strings and decimal strings for money.
Database-level history, account permissions and evidence verification live
outside these models. No tools, database connections or LLM calls here.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Annotated, Generic, Literal, TypeVar
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    IPvAnyAddress,
    JsonValue,
    PlainSerializer,
    ValidationInfo,
    model_validator,
)

# ── Shared primitive types ──────────────────────────────────────────────────

def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must have a timezone")
    return value.astimezone(timezone.utc)


def _money_json(value: object, info: ValidationInfo) -> object:
    if info.mode == "json":
        if not isinstance(value, str):
            raise ValueError("JSON monetary values must be decimal strings")
        try:
            return Decimal(value)
        except InvalidOperation as exc:
            raise ValueError("invalid decimal string") from exc
    return value


def _money_scale(value: Decimal) -> Decimal:
    if value.as_tuple().exponent < -2:
        raise ValueError("money must have at most two decimal places")
    return value.quantize(Decimal("0.01"))


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("source must not be blank")
    return value


Timestamp = Annotated[datetime, AfterValidator(_utc)]
Money = Annotated[
    Decimal,
    Field(ge=Decimal("0"), max_digits=18, decimal_places=2, allow_inf_nan=False),
    BeforeValidator(_money_json),
    AfterValidator(_money_scale),
    PlainSerializer(lambda value: format(value, ".2f"), return_type=str, when_used="json"),
]
PositiveMoney = Annotated[Money, Field(gt=Decimal("0"))]
Currency = Literal["INR"]
Source = Annotated[str, Field(min_length=1, max_length=64), AfterValidator(_nonblank)]
ShortText = Annotated[str, Field(min_length=1, max_length=500)]
ReasonCode = Annotated[str, Field(min_length=1, max_length=64)]

AuthEventType = Literal["login", "mfa_challenge", "password_reset"]
DeviceEventType = Literal["device_observed", "device_registered", "device_verified", "device_revoked"]
BeneficiaryEventType = Literal["beneficiary_added", "beneficiary_verified", "beneficiary_removed"]
Outcome = Literal["success", "failure", "pending"]
AuthMethod = Literal["password", "otp", "passkey", "recovery"]
DeviceType = Literal["mobile", "desktop", "unknown"]
TrustState = Literal["unknown", "unverified", "trusted", "revoked"]
PaymentChannel = Literal["bank_transfer", "upi"]
PaymentState = Literal["initiated", "pending_settlement", "held", "settled", "failed", "cancelled"]
Verdict = Literal["suspected_ato", "benign", "inconclusive"]
Severity = Literal["low", "medium", "high", "critical"]
Action = Literal["no_action", "recommend_hold", "request_step_up_auth", "escalate"]
ClaimType = Literal["auth_anomaly", "device_change", "beneficiary_change", "payment_anomaly", "benign_context"]
VerificationStatus = Literal["accepted", "rejected", "needs_review"]
ActionStatus = Literal["denied", "requires_approval", "recommendation_allowed"]

PAYMENT_TRANSITIONS: dict[str, frozenset[str]] = {
    "initiated": frozenset({"pending_settlement", "failed", "cancelled"}),
    "pending_settlement": frozenset({"held", "settled", "failed", "cancelled"}),
    "held": frozenset({"pending_settlement", "cancelled"}),
    "settled": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}


class StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
        validate_default=True,
        allow_inf_nan=False,
    )


# ── Event contracts ─────────────────────────────────────────────────────────

class EventBase(StrictModel):
    # A record may arrive late; snapshot checks are performed by query tools.
    event_id: UUID
    account_id: UUID
    session_id: UUID | None = None
    event_time: Timestamp
    ingested_at: Timestamp
    source: Source
    schema_version: Annotated[int, Field(ge=1, le=1)] = 1
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class AuthEvent(EventBase):
    event_type: AuthEventType
    outcome: Outcome
    device_id: UUID | None = None
    ip_address: IPvAnyAddress | None = None
    country_code: Annotated[str, Field(pattern=r"^[A-Z]{2}$")] | None = None
    auth_method: AuthMethod
    failure_reason: Annotated[str, Field(max_length=64)] | None = None


class DeviceEvent(EventBase):
    event_type: DeviceEventType
    device_id: UUID
    device_type: DeviceType
    trust_state: TrustState
    os_family: Annotated[str, Field(max_length=32)] | None = None


class BeneficiaryEvent(EventBase):
    event_type: BeneficiaryEventType
    beneficiary_id: UUID
    device_id: UUID | None = None
    outcome: Outcome


class PaymentEvent(EventBase):
    event_type: Literal["payment_state_changed"]
    payment_id: UUID
    beneficiary_id: UUID
    amount: PositiveMoney
    currency: Currency
    channel: PaymentChannel
    state: PaymentState
    state_version: Annotated[int, Field(ge=1, le=2_147_483_647)]

    @model_validator(mode="after")
    def validate_first_version(self) -> PaymentEvent:
        if (self.state_version == 1) != (self.state == "initiated"):
            raise ValueError("only version 1 may be initiated, and version 1 must be initiated")
        return self


BankEvent = Annotated[
    AuthEvent | DeviceEvent | BeneficiaryEvent | PaymentEvent,
    Field(discriminator="event_type"),
]


# ── Investigation input/result contracts (no cursor pagination in V1) ───────

class InvestigationContext(StrictModel):
    investigation_id: UUID
    authorized_account_id: UUID
    snapshot_time: Timestamp
    policy_version: Annotated[str, Field(min_length=1)]
    tool_call_budget: Annotated[int, Field(ge=1)] = 12


class EventQuery(StrictModel):
    account_id: UUID
    start_time: Timestamp
    end_time: Timestamp
    limit: Annotated[int, Field(ge=1, le=200)] = 50

    @model_validator(mode="after")
    def validate_window(self) -> EventQuery:
        if not self.start_time <= self.end_time:
            raise ValueError("start_time must be at or before end_time")
        if self.end_time - self.start_time > timedelta(days=30):
            raise ValueError("query window cannot exceed 30 days")
        return self


class DeviceQuery(EventQuery):
    device_id: UUID | None = None


class BeneficiaryQuery(EventQuery):
    beneficiary_id: UUID | None = None


class PaymentQuery(StrictModel):
    account_id: UUID
    payment_id: UUID


T = TypeVar("T", bound=EventBase)


class EventResult(StrictModel, Generic[T]):
    events: list[T] = Field(max_length=200)
    count: Annotated[int, Field(ge=0, le=200)]
    snapshot_time: Timestamp
    has_more: bool

    @model_validator(mode="after")
    def validate_page(self) -> EventResult[T]:
        if self.count != len(self.events):
            raise ValueError("count must match returned records")
        if any(e.event_time > self.snapshot_time or e.ingested_at > self.snapshot_time
               for e in self.events):
            raise ValueError("event is not visible at the snapshot")
        return self


class PaymentContext(StrictModel):
    payment_id: UUID
    account_id: UUID
    beneficiary_id: UUID
    amount: PositiveMoney
    currency: Currency
    current_state: PaymentState
    state_version: Annotated[int, Field(ge=1, le=2_147_483_647)]
    state_event_id: UUID
    snapshot_time: Timestamp
    events: list[PaymentEvent] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_history(self) -> PaymentContext:
        # Backend must supply the full visible lifecycle ordered by version.
        identity = (self.payment_id, self.account_id, self.beneficiary_id, self.amount, self.currency)
        seen: set[UUID] = set()
        previous: PaymentEvent | None = None
        for event in self.events:
            if (event.payment_id, event.account_id, event.beneficiary_id, event.amount, event.currency) != identity:
                raise ValueError("payment history identity or amount mismatch")
            if event.event_id in seen:
                raise ValueError("duplicate payment event")
            seen.add(event.event_id)
            if event.event_time > self.snapshot_time or event.ingested_at > self.snapshot_time:
                raise ValueError("payment event is not visible at the snapshot")
            if previous is None:
                if event.state_version != 1 or event.state != "initiated":
                    raise ValueError("payment history must start with initiated version 1")
            else:
                if event.state_version != previous.state_version + 1:
                    raise ValueError("nonconsecutive payment history versions")
                if event.state not in PAYMENT_TRANSITIONS[previous.state]:
                    raise ValueError("invalid payment transition")
                if event.event_time < previous.event_time or event.ingested_at < previous.ingested_at:
                    raise ValueError("payment timestamps moved backwards")
            previous = event

        latest = self.events[-1]
        if (latest.event_id, latest.state_version, latest.state) != (
            self.state_event_id, self.state_version, self.current_state
        ):
            raise ValueError("current state must match the latest visible payment event")
        return self


class PolicyQuery(StrictModel):
    account_id: UUID


class PolicyRule(StrictModel):
    rule_id: ReasonCode
    action: Action
    allowed_verdicts: list[Verdict]
    allowed_payment_states: list[PaymentState]
    requires_human_approval: bool
    enabled: bool


class PolicyResult(StrictModel):
    policy_id: UUID
    version: Annotated[str, Field(min_length=1)]
    effective_from: Timestamp
    effective_until: Timestamp | None = None
    rules: list[PolicyRule]

    @model_validator(mode="after")
    def validate_dates(self) -> PolicyResult:
        if self.effective_until is not None and self.effective_until <= self.effective_from:
            raise ValueError("policy end must be after its start")
        return self


# ── Candidate reports and verification response ────────────────────────────

class EvidenceClaim(StrictModel):
    event_id: UUID
    field_name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
    observed_value: str | int | bool | None
    claim_type: ClaimType


class TemporalClaim(StrictModel):
    earlier_event_id: UUID
    later_event_id: UUID

    @model_validator(mode="after")
    def validate_distinct_ids(self) -> TemporalClaim:
        if self.earlier_event_id == self.later_event_id:
            raise ValueError("temporal claim requires two distinct events")
        return self


class IncidentReport(StrictModel):
    account_id: UUID
    verdict: Verdict
    severity: Severity
    evidence: list[EvidenceClaim] = Field(max_length=30)
    temporal_claims: list[TemporalClaim] = Field(max_length=20)
    affected_payment_ids: list[UUID] = Field(max_length=20)
    financial_exposure: Money
    currency: Currency
    recommended_actions: list[Action] = Field(max_length=4)
    missing_context: list[ShortText] = Field(max_length=10)
    alternative_explanation: Annotated[str, Field(max_length=500)] | None = None
    summary: Annotated[str, Field(min_length=1, max_length=1500)]

    @model_validator(mode="after")
    def validate_unique_fields(self) -> IncidentReport:
        if len(set(self.affected_payment_ids)) != len(self.affected_payment_ids):
            raise ValueError("duplicate affected payment IDs")
        if len(set(self.recommended_actions)) != len(self.recommended_actions):
            raise ValueError("duplicate recommended actions")
        if "no_action" in self.recommended_actions and len(self.recommended_actions) > 1:
            raise ValueError("no_action cannot coexist with another action")
        return self


class Violation(StrictModel):
    rule_code: ReasonCode
    message: ShortText
    event_id: UUID | None = None


class ActionDecision(StrictModel):
    action: Action
    status: ActionStatus
    reason_code: ReasonCode


class VerificationResult(StrictModel):
    investigation_id: UUID
    report_id: UUID
    status: VerificationStatus
    verified_evidence_ids: list[UUID]
    recomputed_exposure: Money
    violations: list[Violation]
    action_decisions: list[ActionDecision]
    policy_version: Annotated[str, Field(min_length=1)]
