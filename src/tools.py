"""Server-scoped, read-only investigation services. No label or action access."""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID
from typing import Protocol

from .models import (
    AuthEvent, BankEvent, BeneficiaryEvent, BeneficiaryQuery, DeviceEvent,
    DeviceQuery, EventBase, EventQuery, EventResult, InvestigationContext,
    PaymentContext, PaymentEvent, PaymentQuery, PolicyQuery, PolicyResult,
    PolicyRule, PAYMENT_TRANSITIONS,
)

ATO_POLICY_V1 = "ATO_POLICY_V1"
TABLES = {AuthEvent: "auth_events", DeviceEvent: "device_events",
          BeneficiaryEvent: "beneficiary_events", PaymentEvent: "payment_events"}
FILTERS = {AuthEvent: set(), DeviceEvent: {"device_id"},
           BeneficiaryEvent: {"beneficiary_id"}, PaymentEvent: {"payment_id"}}


class ToolError(ValueError):
    """Safe error for unavailable or unauthorized investigation context."""


def _key(event):
    return event.event_time, event.event_id


class EventStore(Protocol):
    def fetch(self, model, account_id, snapshot_time, start_time, end_time,
              limit, filters) -> list[EventBase]: ...


class InMemoryEventStore:
    def __init__(self, events):
        self._events = tuple(e.model_copy(deep=True) for e in events)

    def fetch(self, model, account_id, snapshot_time, start_time, end_time,
              limit, filters):
        rows = [e for e in self._events
                if isinstance(e, model) and e.account_id == account_id
                and e.event_time <= min(snapshot_time, end_time)
                and e.ingested_at <= snapshot_time
                and (start_time is None or e.event_time >= start_time)
                and all(getattr(e, k) == v for k, v in filters.items())]
        return [e.model_copy(deep=True) for e in sorted(rows, key=_key, reverse=True)[:limit]]


class PostgresEventStore:
    """Use a dedicated bankshield_reader connection, never the admin DSN."""
    def __init__(self, connection):
        if connection.execute("SELECT current_user").fetchone()[0] != "bankshield_reader":
            raise ToolError("dedicated reader connection required")
        self._connection = connection

    def fetch(self, model, account_id, snapshot_time, start_time, end_time,
              limit, filters):
        from psycopg import sql
        from psycopg.rows import dict_row
        if model not in TABLES or not set(filters) <= FILTERS[model]:
            raise ToolError("unsupported event query")
        clauses = [sql.SQL("account_id = %s"), sql.SQL("event_time <= %s"),
                   sql.SQL("ingested_at <= %s")]
        params = [account_id, min(snapshot_time, end_time), snapshot_time]
        if start_time is not None:
            clauses.append(sql.SQL("event_time >= %s"))
            params.append(start_time)
        for key, value in filters.items():
            clauses.append(sql.SQL("{} = %s").format(sql.Identifier(key)))
            params.append(value)
        query = sql.SQL("SELECT * FROM public.{} WHERE {} ORDER BY event_time DESC, event_id DESC LIMIT %s").format(
            sql.Identifier(TABLES[model]), sql.SQL(" AND ").join(clauses))
        with self._connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query, (*params, limit))
            return [model.model_validate(row) for row in cursor.fetchall()]


def _policy():
    states = list(PAYMENT_TRANSITIONS)
    return PolicyResult(
        policy_id=UUID("b21e485a-c247-40bc-891d-e2b475b88a01"),
        version=ATO_POLICY_V1, effective_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
        rules=[
            PolicyRule(rule_id="BENIGN_NO_ACTION", action="no_action",
                       allowed_verdicts=["benign"], allowed_payment_states=states,
                       requires_human_approval=False, enabled=True),
            PolicyRule(rule_id="PENDING_HOLD", action="recommend_hold",
                       allowed_verdicts=["suspected_ato"], allowed_payment_states=["pending_settlement"],
                       requires_human_approval=True, enabled=True),
            PolicyRule(rule_id="STEP_UP", action="request_step_up_auth",
                       allowed_verdicts=["suspected_ato"], allowed_payment_states=["initiated", "pending_settlement"],
                       requires_human_approval=True, enabled=True),
            PolicyRule(rule_id="ESCALATE", action="escalate",
                       allowed_verdicts=["suspected_ato", "inconclusive"], allowed_payment_states=states,
                       requires_human_approval=False, enabled=True),
        ],
    )


class InvestigationTools:
    """One instance per investigation. Context is injected by trusted server code.

    Callers supply queries only; never a context, connection or snapshot override.
    The application must not expose this Python object's internals to an agent.
    """
    def __init__(self, context: InvestigationContext, store: EventStore):
        self._context = InvestigationContext.model_validate(context.model_dump())
        self._store = store
        self._calls = 0

    @property
    def context(self):
        return self._context.model_copy(deep=True)

    @property
    def calls_used(self):
        return self._calls

    def _authorize(self, query, model):
        if self._calls >= self._context.tool_call_budget:
            raise ToolError("tool-call budget exhausted")
        self._calls += 1
        # Revalidate even constructed or mutated Pydantic inputs.
        query = model.model_validate(query.model_dump() if isinstance(query, model) else query)
        if query.account_id != self._context.authorized_account_id:
            raise ToolError("account outside investigation scope")
        if isinstance(query, EventQuery) and query.end_time > self._context.snapshot_time:
            raise ToolError("query extends beyond investigation snapshot")
        return query

    def _fetch(self, model, start, end, limit, filters=None):
        ctx = self._context
        filters = filters or {}
        rows = self._store.fetch(model, ctx.authorized_account_id, ctx.snapshot_time,
                                 start, end, limit, filters)
        # Defense in depth: fail closed if an adapter violates scope.
        if len(rows) > limit or any(
            not isinstance(e, model) or e.account_id != ctx.authorized_account_id
            or e.event_time > min(end, ctx.snapshot_time) or e.ingested_at > ctx.snapshot_time
            or (start is not None and e.event_time < start)
            or any(getattr(e, k) != v for k, v in filters.items())
            for e in rows
        ):
            raise ToolError("event backend violated query scope")
        return rows

    def _page(self, query, models, result_type, filters=None):
        rows = []
        for model in models:
            rows.extend(self._fetch(model, query.start_time, query.end_time,
                                    query.limit + 1, filters))
        rows.sort(key=_key, reverse=True)
        page = rows[:query.limit]
        return EventResult[result_type](events=page, count=len(page),
                                         snapshot_time=self._context.snapshot_time,
                                         has_more=len(rows) > query.limit)

    def get_account_history(self, query: EventQuery) -> EventResult[BankEvent]:
        return self._page(self._authorize(query, EventQuery), TABLES, BankEvent)

    def get_authentication_events(self, query: EventQuery) -> EventResult[AuthEvent]:
        return self._page(self._authorize(query, EventQuery), [AuthEvent], AuthEvent)

    def get_device_history(self, query: DeviceQuery) -> EventResult[DeviceEvent]:
        q = self._authorize(query, DeviceQuery)
        return self._page(q, [DeviceEvent], DeviceEvent,
                          {"device_id": q.device_id} if q.device_id is not None else {})

    def get_beneficiary_history(self, query: BeneficiaryQuery) -> EventResult[BeneficiaryEvent]:
        q = self._authorize(query, BeneficiaryQuery)
        return self._page(q, [BeneficiaryEvent], BeneficiaryEvent,
                          {"beneficiary_id": q.beneficiary_id} if q.beneficiary_id is not None else {})

    def get_payment_context(self, query: PaymentQuery) -> PaymentContext:
        q = self._authorize(query, PaymentQuery)
        snapshot = self._context.snapshot_time
        rows = self._fetch(PaymentEvent, None, snapshot, 201, {"payment_id": q.payment_id})
        if not rows or len(rows) > 200:
            raise ToolError("payment unavailable or lifecycle exceeds V1 limit")
        rows.sort(key=lambda e: e.state_version)
        latest = rows[-1]
        return PaymentContext(payment_id=latest.payment_id, account_id=latest.account_id,
                              beneficiary_id=latest.beneficiary_id, amount=latest.amount,
                              currency=latest.currency, current_state=latest.state,
                              state_version=latest.state_version, state_event_id=latest.event_id,
                              snapshot_time=snapshot, events=rows)

    def retrieve_response_policy(self, query: PolicyQuery) -> PolicyResult:
        self._authorize(query, PolicyQuery)
        policy = _policy()
        snapshot = self._context.snapshot_time
        if (self._context.policy_version != policy.version or snapshot < policy.effective_from
                or (policy.effective_until is not None and snapshot >= policy.effective_until)):
            raise ToolError("policy not effective for investigation")
        return policy
