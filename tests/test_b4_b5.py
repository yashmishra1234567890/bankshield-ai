"""Offline verifier and policy regressions. No provider SDK or network calls."""
from __future__ import annotations
from datetime import timedelta
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from src.investigator_b2 import investigate as b2
from src.models import InvestigationContext, EvidenceClaim, TemporalClaim
from src.policy_b5 import AuditTrail, AuditError, authorize
from src.simulator import generate_cases
from src.tools import ATO_POLICY_V1, InvestigationTools
from src.verifier_b4 import (IdempotencyRegistry, InMemoryVerifierStore, TrustedContext, verify)


class TestB4B5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=generate_cases(42)
        cls.store=InMemoryVerifierStore(e for c in cls.cases for e in c.events)

    def setup_case(self, template="S01"):
        c=next(c for c in self.cases if c.manifest.template_id==template)
        m=c.manifest
        p=next(e for e in c.events if e.event_id==m.alert_event_id)
        ctx=InvestigationContext(investigation_id=m.case_id,authorized_account_id=m.account_id,
                                 snapshot_time=m.snapshot_time,policy_version=ATO_POLICY_V1)
        trusted=TrustedContext(ctx,p.payment_id)
        report=b2(InvestigationTools(ctx,self.store),p.payment_id)
        return trusted,report,c,p

    def codes(self, result):
        return {v.rule_code for v in result.result.violations}

    def test_valid_b2_candidate_and_money(self):
        t,r,c,p=self.setup_case()
        out=verify(t,r,self.store)
        self.assertEqual(out.result.status,"accepted")
        self.assertEqual(out.result.recomputed_exposure,p.amount)
        self.assertIsInstance(out.result.recomputed_exposure,Decimal)

    def test_v01_schema_and_v02_account(self):
        t,r,_,_=self.setup_case()
        invalid=r.model_dump(mode="json");invalid["extra"]=1
        self.assertIn("V01",self.codes(verify(t,invalid,self.store)))
        changed=r.model_copy(update={"account_id":uuid4()})
        self.assertIn("V02",self.codes(verify(t,changed,self.store)))

    def test_v03_unknown_and_v04_foreign(self):
        t,r,c,_=self.setup_case()
        other=next(e for case in self.cases if case.manifest.account_id!=c.manifest.account_id for e in case.events)
        for event_id,code in [(uuid4(),"V03"),(other.event_id,"V04")]:
            claim=r.evidence[0].model_copy(update={"event_id":event_id})
            out=verify(t,r.model_copy(update={"evidence":[claim]}),self.store)
            self.assertIn(code,self.codes(out))
            self.assertNotIn(event_id,out.result.verified_evidence_ids)

    def test_v05_late_arrival_and_future(self):
        t,r,c,_=self.setup_case()
        e=c.events[-1]
        for change in ({"ingested_at":t.context.snapshot_time+timedelta(seconds=1)},
                       {"event_time":t.context.snapshot_time+timedelta(seconds=1)}):
            late=e.model_copy(update={"event_id":uuid4(),**change})
            store=InMemoryVerifierStore([*c.events,late])
            claim=EvidenceClaim(event_id=late.event_id,field_name="event_type",
                                observed_value=late.event_type,claim_type="benign_context")
            out=verify(t,r.model_copy(update={"evidence":[claim]}),store)
            self.assertIn("V05",self.codes(out))

    def test_v06_metadata_or_wrong_claim_type_and_v07_exact_value(self):
        t,r,_,_=self.setup_case()
        cl=r.evidence[0]
        for changes,code in [({"field_name":"metadata"},"V06"),({"observed_value":"not-real"},"V07")]:
            out=verify(t,r.model_copy(update={"evidence":[cl.model_copy(update=changes)]}),self.store)
            self.assertIn(code,self.codes(out))
        # Python bool equals int, but canonical comparison must distinguish them.
        out=verify(t,r.model_copy(update={"evidence":[cl.model_copy(update={"field_name":"schema_version","observed_value":True})]}),self.store)
        self.assertIn("V07",self.codes(out))

    def test_v08_missing_and_v09_reversed(self):
        t,r,_,_=self.setup_case()
        pair=r.temporal_claims[0]
        unknown=TemporalClaim(earlier_event_id=uuid4(),later_event_id=pair.later_event_id)
        reverse=TemporalClaim(earlier_event_id=pair.later_event_id,later_event_id=pair.earlier_event_id)
        out=verify(t,r.model_copy(update={"temporal_claims":[unknown,reverse]}),self.store)
        self.assertTrue({"V03","V08","V09"}<=self.codes(out))

    def test_v10_scope_and_v11_exposure(self):
        t,r,_,_=self.setup_case()
        out=verify(t,r.model_copy(update={"affected_payment_ids":[],"financial_exposure":Decimal("0.00")}),self.store)
        self.assertTrue({"V10","V11"}<=self.codes(out))
        self.assertEqual(out.result.status,"rejected")

    def test_v12_evidence_and_v13_uncertainty(self):
        t,r,_,_=self.setup_case()
        out=verify(t,r.model_copy(update={"evidence":[],"temporal_claims":[],"recommended_actions":["recommend_hold"]}),self.store)
        self.assertTrue({"V12","V13"}<=self.codes(out))
        self.assertEqual(out.result.status,"needs_review")

    def test_v14_settled_hold_denied(self):
        t,r,_,_=self.setup_case("S03")
        r=r.model_copy(update={"recommended_actions":["recommend_hold","escalate"]})
        out=verify(t,r,self.store)
        self.assertIn("V14",self.codes(out))
        self.assertEqual(out.result.recomputed_exposure,Decimal("0.00"))
        with tempfile.TemporaryDirectory() as tmp:
            audit=AuditTrail(Path(tmp)/"a.jsonl","test")
            final=authorize(t,out,self.store,audit)
            self.assertEqual(next(d.status for d in final.action_decisions if d.action=="recommend_hold"),"denied")
            self.assertIn("recommendation_allowed",[d.status for d in final.action_decisions if d.action=="escalate"])

    def test_v15_replay_and_conflict(self):
        t,r,_,_=self.setup_case()
        registry=IdempotencyRegistry()
        first=verify(t,r,self.store,registry)
        replay=verify(t,r,self.store,registry)
        self.assertEqual(first.result,replay.result)
        changed=verify(t,r.model_copy(update={"summary":"different"}),self.store,registry)
        self.assertIn("V15",self.codes(changed))
        self.assertEqual(changed.result.status,"rejected")

    def test_human_approval_and_audit_idempotent(self):
        t,r,_,_=self.setup_case()
        r=r.model_copy(update={"recommended_actions":["recommend_hold","request_step_up_auth","escalate"]})
        checked=verify(t,r,self.store)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"audit.jsonl"; audit=AuditTrail(path,"test")
            result=authorize(t,checked,self.store,audit)
            decisions={d.action:d.status for d in result.action_decisions}
            self.assertEqual(decisions["recommend_hold"],"requires_approval")
            self.assertEqual(decisions["request_step_up_auth"],"requires_approval")
            self.assertEqual(decisions["escalate"],"recommendation_allowed")
            anchor=audit.anchor(); self.assertEqual(anchor["entries"],3)
            restored=AuditTrail(path,"test")
            authorize(t,checked,self.store,restored)
            restored.verify_anchor(anchor)
            rows=[json.loads(l) for l in path.read_text().splitlines()]
            self.assertTrue(all(r["payload"]["execution"]=="not_executed" for r in rows))

    def test_rejected_candidate_fallback_escalation(self):
        t,r,_,_=self.setup_case()
        r=r.model_copy(update={"affected_payment_ids":[],"recommended_actions":["recommend_hold"]})
        checked=verify(t,r,self.store)
        with tempfile.TemporaryDirectory() as tmp:
            final=authorize(t,checked,self.store,AuditTrail(Path(tmp)/"a.jsonl","test"))
            self.assertEqual([(d.action,d.status) for d in final.action_decisions],
                             [("recommend_hold","denied"),("escalate","recommendation_allowed")])

    def test_tamper_and_truncation_detection(self):
        t,r,_,_=self.setup_case()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"a.jsonl";audit=AuditTrail(path,"test")
            authorize(t,verify(t,r,self.store),self.store,audit)
            anchor=audit.anchor()
            lines=path.read_text().splitlines()
            path.write_text("\n".join(lines[:-1])+"\n",encoding="utf-8")
            with self.assertRaises(AuditError):
                AuditTrail(path,"test").verify_anchor(anchor)
            row=json.loads(lines[0]);row["payload"]["status"]="recommendation_allowed"
            path.write_text(json.dumps(row)+"\n",encoding="utf-8")
            with self.assertRaises(AuditError):
                AuditTrail(path,"test")

if __name__=="__main__":
    unittest.main()
