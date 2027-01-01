"""Point-in-time account behavioral features. No benchmark/label imports."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from ipaddress import ip_network
from statistics import median
from uuid import UUID

from .models import AuthEvent, BeneficiaryEvent, DeviceEvent, EventBase, PaymentEvent

FEATURE_VERSION = "behavior-v0.1"
FEATURE_NAMES = (
    "failed_logins_1h", "new_device", "unverified_device",
    "recent_beneficiary", "beneficiary_previously_paid",
    "payment_to_historical_median", "historical_settled_count",
    "history_missing", "country_novelty", "ip_prefix_novelty",
    "recent_identity_verified",
)
LOOKBACK = timedelta(hours=1)
HISTORY = timedelta(days=30)


@dataclass(frozen=True)
class PaymentFeatures:
    values: tuple[float, ...]
    evidence_ids: tuple[UUID, ...]

    def as_dict(self) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.values))


def available_at(event: EventBase):
    return max(event.event_time, event.ingested_at)


def _prefix(address):
    if address is None:
        return None
    return str(ip_network(f"{address}/{24 if address.version == 4 else 64}", strict=False))


def extract_features(payment: PaymentEvent, events: list[EventBase]) -> PaymentFeatures:
    """Use only records visible when this payment observation is processed.

    All features derive from typed telemetry; IDs only join records, never
    appear in the numeric feature vector. Metadata is never read.
    """
    cutoff = available_at(payment)
    start = payment.event_time - LOOKBACK
    history_start = payment.event_time - HISTORY
    visible = [e for e in events if e.account_id == payment.account_id
               and history_start <= e.event_time <= payment.event_time
               and available_at(e) <= cutoff]
    evidence: set[UUID] = {payment.event_id}
    recent = [e for e in visible if e.event_time >= start]
    historical = [e for e in visible if e.event_time < start]
    failures = [e for e in recent if isinstance(e, AuthEvent)
                and e.event_type == "login" and e.outcome == "failure"]
    evidence.update(e.event_id for e in failures)

    # A known device is one observed before the recent window, not a raw UUID feature.
    known_devices = {e.device_id for e in historical if isinstance(e, (AuthEvent, DeviceEvent))
                     and e.device_id is not None}
    session = [e for e in recent if payment.session_id is not None
               and e.session_id == payment.session_id]
    session_auth = sorted((e for e in session if isinstance(e, AuthEvent) and e.outcome == "success"),
                          key=lambda e: (e.event_time, e.ingested_at, e.event_id))
    latest_auth = session_auth[-1] if session_auth else None
    if latest_auth:
        evidence.add(latest_auth.event_id)
    current_device = latest_auth.device_id if latest_auth else None
    new_device = int(current_device is not None and current_device not in known_devices)
    if current_device is not None:
        device_history = [e for e in historical if isinstance(e, (AuthEvent, DeviceEvent))
                          and e.device_id == current_device]
        evidence.update(e.event_id for e in device_history)

    trust_records = sorted(
        (e for e in visible if isinstance(e, DeviceEvent) and e.device_id == current_device),
        key=lambda e: (e.event_time, e.ingested_at, e.event_id),
    )
    trust = trust_records[-1] if trust_records else None
    if trust:
        evidence.add(trust.event_id)
    unverified = int(trust is not None and trust.trust_state in {"unknown", "unverified", "revoked"})

    additions = [e for e in recent if isinstance(e, BeneficiaryEvent)
                 and e.beneficiary_id == payment.beneficiary_id
                 and e.event_type == "beneficiary_added" and e.outcome == "success"]
    evidence.update(e.event_id for e in additions)

    # One prior, genuinely settled observation per distinct payment.
    # Exclude the current payment, including every earlier lifecycle version.
    settled = {}
    for e in sorted(visible, key=lambda x: (x.event_time, x.ingested_at, x.event_id)):
        if (isinstance(e, PaymentEvent) and e.payment_id != payment.payment_id
                and e.state == "settled" and e.event_time < payment.event_time):
            settled[e.payment_id] = e
    payments = list(settled.values())
    evidence.update(e.event_id for e in payments)
    typical = median([e.amount for e in payments]) if payments else None
    ratio = float(payment.amount / typical) if typical is not None and typical > 0 else 1.0
    paid_before = int(any(e.beneficiary_id == payment.beneficiary_id for e in payments))

    prior_auth = [e for e in historical if isinstance(e, AuthEvent) and e.outcome == "success"]
    countries = {e.country_code for e in prior_auth if e.country_code}
    prefixes = {_prefix(e.ip_address) for e in prior_auth if e.ip_address is not None}
    evidence.update(e.event_id for e in prior_auth)
    country_novelty = int(bool(latest_auth and latest_auth.country_code and countries
                               and latest_auth.country_code not in countries))
    prefix = _prefix(latest_auth.ip_address) if latest_auth else None
    ip_novelty = int(bool(prefix and prefixes and prefix not in prefixes))

    checks = [e for e in session_auth if e.event_type == "mfa_challenge"]
    evidence.update(e.event_id for e in checks)
    values = (len(failures), new_device, unverified, int(bool(additions)),
              paid_before, ratio, len(payments), int(not payments),
              country_novelty, ip_novelty, int(bool(checks)))
    return PaymentFeatures(tuple(map(float, values)), tuple(sorted(evidence)))
