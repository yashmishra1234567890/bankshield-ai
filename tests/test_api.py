"""Offline API integration tests; require the verified local benchmark artifacts."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import shutil
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient
from src.api import create_app, BASE_DIR

TOKEN = "test-only-analyst-token"
HEADERS = {"X-Analyst-Token":TOKEN}
REVIEW = {"decision":"approve","analyst_id":"analyst-test","note":"Synthetic demo approval"}


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        source=Path(os.getenv("BANKSHIELD_RESULTS_DIR",str(BASE_DIR)))
        self.directory=Path(self.temp.name)
        for name in ("master_b0_b5_seed42.json","b5_audit_seed42.jsonl"):
            shutil.copyfile(source/name,self.directory/name)
        checkpoint=Path(os.getenv("BANKSHIELD_B3_CHECKPOINT",str(source/"b3_checkpoints.jsonl")))
        if not checkpoint.exists():
            self.fail("Complete B3 checkpoint is required; set BANKSHIELD_B3_CHECKPOINT to its path")
        shutil.copyfile(checkpoint,self.directory/"b3_checkpoints.jsonl")
        self.base=self.directory/"b5_audit_seed42.jsonl"
        self.demo=self.directory/"demo.jsonl"
        self.original_hash=hashlib.sha256(self.base.read_bytes()).hexdigest()
        self.app=create_app(self.directory,checkpoint_path=self.directory/"b3_checkpoints.jsonl",demo_audit_path=self.demo,review_token=TOKEN)
        self.client=TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)

    def pending(self):
        response=self.client.get("/decisions")
        self.assertEqual(response.status_code,200)
        self.assertGreater(response.json()["total"],0)
        return response.json()["items"][0]

    def post(self,did,body=REVIEW,headers=HEADERS):
        return self.client.post(f"/decisions/{did}/review",json=body,headers=headers)

    def test_health_and_summary(self):
        health=self.client.get("/health").json()
        self.assertEqual(health["cases"],100)
        self.assertFalse(health["live_llm_enabled"])
        self.assertFalse(health["payment_execution_enabled"])
        data=self.client.get("/benchmark/summary").json()
        self.assertEqual(data["llm_calls"],0)
        self.assertEqual(data["wrong_verdicts_intercepted"],19)
        self.assertEqual(data["exposure_analysis"]["ground_truth_errors_rejected_or_reviewed"],17)
        self.assertEqual(len(data["master_comparison"]),6)
        self.assertEqual(data["verification_status"],{"accepted":49,"rejected":30,"needs_review":21})

    def test_case_filters_and_detail(self):
        data=self.client.get("/cases",params={"template":"S01","status":"accepted","limit":1}).json()
        self.assertGreater(data["total"],1)
        self.assertEqual(len(data["items"]),1)
        item=data["items"][0]
        self.assertEqual(item["template_id"],"S01")
        self.assertEqual(item["b4_status"],"accepted")
        d=self.client.get(f"/cases/{item['case_id']}").json()
        self.assertIn("summary",d["b3"]["report"])
        self.assertIn("violations",d["b4"])
        self.assertTrue(d["b5"])
        self.assertEqual(len(d["rule_descriptions"]),15)
        self.assertEqual(self.client.get("/cases",params={"template":"invalid"}).status_code,422)
        self.assertEqual(self.client.get(f"/cases/{uuid4()}").status_code,404)

    def test_live_audit_baseline(self):
        audit=self.client.get("/audit/verify").json()
        self.assertTrue(audit["valid"])
        self.assertEqual(audit["entries"],184)
        self.assertEqual(audit["baseline_head_sha256"],audit["head_sha256"])
        self.assertFalse(self.demo.exists())

    def test_approval_recorded_idempotently_and_frozen_untouched(self):
        pending=self.pending()
        did=pending["decision_id"]
        first=self.post(did)
        self.assertEqual(first.status_code,200,first.text)
        out=first.json()
        self.assertEqual(out["review"]["status"],"approved")
        self.assertEqual(out["review"]["execution"],"not_executed")
        self.assertEqual(out["review"]["parent_decision_id"],did)
        self.assertEqual(out["audit"]["entries"],185)
        second=self.post(did).json()
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["audit"]["entries"],185)
        self.assertEqual(self.post(did,{**REVIEW,"decision":"deny"}).status_code,409)
        audit=self.client.get("/audit/verify").json()
        self.assertEqual(audit["review_entries"],1)
        self.assertEqual(audit["entries"],185)
        self.assertEqual(hashlib.sha256(self.base.read_bytes()).hexdigest(),self.original_hash)
        case=self.client.get(f"/cases/{pending['case_id']}").json()
        match=next(d for d in case["b5"] if d["decision_id"]==did)
        self.assertEqual(match["review"]["status"],"approved")
        self.assertEqual(self.client.get("/decisions",params={"selection":"reviewed"}).json()["total"],1)
        # A new process can recover reviews from the persisted chain.
        with TestClient(create_app(self.directory,checkpoint_path=self.directory/"b3_checkpoints.jsonl",demo_audit_path=self.demo,review_token=TOKEN)) as other:
            self.assertEqual(other.get("/audit/verify").json()["head_sha256"],audit["head_sha256"])

    def test_deny_review(self):
        did=self.pending()["decision_id"]
        result=self.post(did,{**REVIEW,"decision":"deny"})
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json()["review"]["status"],"denied")
        self.assertEqual(result.json()["review"]["execution"],"not_executed")

    def test_missing_token_and_ineligible_decision(self):
        did=self.pending()["decision_id"]
        self.assertEqual(self.post(did,headers={}).status_code,401)
        self.assertEqual(self.post(did,headers={"X-Analyst-Token":"wrong"}).status_code,401)
        rows=[json.loads(line) for line in self.base.read_text().splitlines()]
        denied=next(r["payload"]["decision_id"] for r in rows if r["payload"]["status"]=="denied")
        self.assertEqual(self.post(denied).status_code,409)
        self.assertEqual(self.post(str(uuid4())).status_code,404)
        self.assertFalse(self.demo.exists())

    def test_hash_tamper_fails_closed(self):
        did=self.pending()["decision_id"]
        self.assertEqual(self.post(did).status_code,200)
        rows=self.demo.read_text().splitlines()
        row=json.loads(rows[-1]);row["payload"]["status"]="denied"
        rows[-1]=json.dumps(row)
        self.demo.write_text("\n".join(rows)+"\n",encoding="utf-8")
        verify=self.client.get("/audit/verify")
        self.assertEqual(verify.status_code,409)
        self.assertFalse(verify.json()["valid"])
        self.assertEqual(self.post(did).status_code,409)

    def test_checkpoint_digest_mismatch_rejects_startup(self):
        with (self.directory/"b3_checkpoints.jsonl").open("ab") as f:
            f.write(b"\n")
        with self.assertRaises(ValueError):
            with TestClient(create_app(self.directory,checkpoint_path=self.directory/"b3_checkpoints.jsonl",review_token=TOKEN)):
                pass

if __name__=="__main__":
    unittest.main()
