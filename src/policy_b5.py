"""B5: declarative authorization + append-only hash-chained JSONL audit.

FinAgent-Harness-style local audit, no payment execution. Hash chaining detects
edits/reordering against a trusted head/count; it is not a signature or WORM.
Single writer; keep the final head/count externally for truncation detection.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid5

from .models import ActionDecision, PolicyQuery
from .tools import InvestigationTools, ATO_POLICY_V1, ToolError
from .verifier_b4 import (TrustedContext, VerifiedCandidate, NAMESPACE, canonical_json,
                          sha256_json)
from pydantic import ValidationError

VERSION = "B5-v0.1"
GENESIS = "0" * 64
HUMAN_APPROVAL_ACTIONS = {"recommend_hold", "request_step_up_auth"}


class AuditError(ValueError):
    pass


class AuditTrail:
    """One local run per file. Exact replay is a no-op; conflicting payload fails."""
    def __init__(self, path, run_id):
        self.path = Path(path)
        self.run_id = run_id
        self.head = GENESIS
        self.count = 0
        self._decisions = {}
        self._investigations = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        digest = row.pop("hash")
                        expected = sha256_json(row)
                        payload = row["payload"]
                        decision_id = payload["decision_id"]
                        if (row["seq"] != self.count + 1 or row["prev_hash"] != self.head
                                or row["run_id"] != run_id or digest != expected
                                or decision_id in self._decisions or not line.endswith("\n")):
                            raise AuditError("Audit chain or run identity mismatch")
                        self._index(payload, replay=False)
                        self.head = digest
                        self.count += 1
                    except (KeyError, TypeError, ValueError) as exc:
                        raise AuditError("Invalid audit chain; do not authorize or overwrite.") from exc

    def _index(self, payload, replay):
        decision_id = payload["decision_id"]
        prior = self._decisions.get(decision_id)
        if prior is not None:
            if replay and prior == payload:
                return False
            raise AuditError("Conflicting decision identity")
        investigation_id = payload["investigation_id"]
        report_id = payload["report_id"]
        bound = self._investigations.get(investigation_id)
        if bound is not None and bound != report_id:
            raise AuditError("Investigation already bound to different report")
        self._investigations[investigation_id] = report_id
        self._decisions[decision_id] = payload
        return True

    def append(self, payload):
        # Check before touching disk. Return the original logical decision on replay.
        decision_id = payload["decision_id"]
        prior = self._decisions.get(decision_id)
        if prior is not None:
            if prior != payload:
                raise AuditError("Conflicting decision replay")
            return False
        bound = self._investigations.get(payload["investigation_id"])
        if bound is not None and bound != payload["report_id"]:
            raise AuditError("Investigation already bound to different report")
        row = {"seq": self.count + 1, "prev_hash": self.head,
               "run_id": self.run_id, "payload": payload}
        digest = sha256_json(row)
        row["hash"] = digest
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(canonical_json(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._index(payload, replay=False)
        self.head = digest
        self.count += 1
        return True

    def anchor(self):
        return {"run_id": self.run_id, "entries": self.count, "head_sha256": self.head}

    def verify_anchor(self, anchor):
        if self.anchor() != anchor:
            raise AuditError("Audit tail differs from trusted anchor")


def authorize(trusted: TrustedContext, candidate: VerifiedCandidate, store, audit: AuditTrail):
    """Re-read effective policy and focal lifecycle through trusted read service.

    Status requires_approval is NOT approval. No execution or approval API exists.
    Rejected/uncertain candidates are routed to human review only.
    """
    ctx = trusted.context
    result, report = candidate.result, candidate.report
    # B4 result is a server-side object, not untrusted JSON from the agent.
    if result.investigation_id != ctx.investigation_id or result.policy_version != ctx.policy_version:
        raise AuditError("Verification result not bound to this investigation")
    service = InvestigationTools(ctx.model_copy(update={"tool_call_budget": 12}), store)
    policy = payment = None
    from .models import PaymentQuery
    try:
        payment = service.get_payment_context(PaymentQuery(account_id=ctx.authorized_account_id,
                                                           payment_id=trusted.focal_payment_id))
        policy = service.retrieve_response_policy(PolicyQuery(account_id=ctx.authorized_account_id))
    except (ToolError, ValidationError):
        pass
    state = payment.current_state if payment else None
    requested = report.recommended_actions if report else []
    # Missing/invalid report must produce a server-side escalation rather than
    # an empty decision list. Verify all proposed actions, including denied ones.
    decisions = []
    kinds = []
    for action in requested:
        reason = "POLICY_DENIED"
        status = "denied"
        if action == "recommend_hold" and state != "pending_settlement":
            reason = "HOLD_REQUIRES_PENDING_SETTLEMENT"
        elif result.status != "accepted":
            reason = "VERIFICATION_NOT_ACCEPTED"
        elif (not report or report.account_id != ctx.authorized_account_id
              or (action in HUMAN_APPROVAL_ACTIONS and report.affected_payment_ids != [trusted.focal_payment_id])):
            reason = "SCOPE_MISMATCH"
        elif policy is not None and state is not None:
            matches = [r for r in policy.rules if r.enabled and r.action == action
                       and report.verdict in r.allowed_verdicts and state in r.allowed_payment_states]
            if len(matches) == 1 and policy.version == ATO_POLICY_V1 == ctx.policy_version:
                rule = matches[0]
                if rule.requires_human_approval or action in HUMAN_APPROVAL_ACTIONS:
                    status, reason = "requires_approval", rule.rule_id
                else:
                    status, reason = "recommendation_allowed", rule.rule_id
        # Manual review is never equivalent to authorizing a transaction.
        if action == "escalate" and result.status != "accepted":
            status, reason = "recommendation_allowed", "FAIL_CLOSED_HUMAN_REVIEW"
        decisions.append(ActionDecision(action=action, status=status, reason_code=reason))
        kinds.append("candidate")

    if not decisions or any(d.status == "denied" for d in decisions) or result.status != "accepted":
        if not any(d.action == "escalate" and d.status == "recommendation_allowed" for d in decisions):
            decisions.append(ActionDecision(action="escalate", status="recommendation_allowed",
                                            reason_code="FAIL_CLOSED_HUMAN_REVIEW"))
            kinds.append("server_fallback")
    # Persist every decision before returning. A failed audit stops the run.
    for d, kind in zip(decisions, kinds, strict=True):
        payload = {
            "version": VERSION, "investigation_id": str(ctx.investigation_id),
            "account_id": str(ctx.authorized_account_id), "focal_payment_id": str(trusted.focal_payment_id),
            "snapshot_time": ctx.snapshot_time.isoformat(), "report_id": str(result.report_id),
            "report_sha256": candidate.report_sha256, "policy_version": ctx.policy_version,
            "verification_status": result.status, "payment_state": state,
            "violations": sorted({v.rule_code for v in result.violations}),
            "recomputed_exposure": format(result.recomputed_exposure, ".2f"),
            "exposure_available": candidate.exposure_available,
            "decision_origin": kind, "action": d.action, "status": d.status,
            "reason_code": d.reason_code, "execution": "not_executed",
        }
        payload["decision_id"] = str(uuid5(NAMESPACE, f"{result.report_id}:{kind}:{d.action}"))
        audit.append(payload)
    return result.model_copy(update={"action_decisions": decisions})
