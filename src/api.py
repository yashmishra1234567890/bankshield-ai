"""Offline BankShield AI demo API. Synthetic artifacts only; no payment execution.

Run one Uvicorn worker. Review writes use a separate demo branch of the frozen
B5 audit chain. BANKSHIELD_REVIEW_TOKEN must be configured for POST reviews.
"""
from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
from threading import RLock
from typing import Annotated, Literal
from uuid import UUID, uuid5

from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import Field

from .models import IncidentReport, StrictModel
from .policy_b5 import AuditError, AuditTrail
from .verifier_b4 import NAMESPACE, sha256_json

BASE_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "results"
Template = Literal["S01", "S02", "S03", "S04", "S05", "S06"]
Status = Literal["accepted", "rejected", "needs_review"]
ReviewFilter = Literal["pending", "reviewed", "all"]


class ReviewRequest(StrictModel):
    decision: Literal["approve", "deny"]
    analyst_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")]
    note: Annotated[str, Field(max_length=500)] = ""


class DemoData:
    def __init__(self, directory: Path, checkpoint: Path, demo_audit: Path):
        self.directory = directory
        self.base_path = directory / "b5_audit_seed42.jsonl"
        self.demo_path = demo_audit
        if self.demo_path.resolve() in {self.base_path.resolve(),
                checkpoint.resolve(), (directory/"master_b0_b5_seed42.json").resolve()}:
            raise ValueError("Review audit must be separate from immutable benchmark artifacts")
        self.lock = RLock()
        self.master = json.loads((directory/"master_b0_b5_seed42.json").read_text(encoding="utf-8-sig"))
        self.anchor = self.master["b4_b5"]["audit_anchor"]
        self.run_id = self.anchor["run_id"]
        raw = checkpoint.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.master["b3_checkpoint_sha256"]:
            raise ValueError("B3 checkpoint fingerprint differs from master benchmark")
        self.checkpoint = {}
        for line in raw.splitlines():
            row = json.loads(line)
            case_id = str(UUID(row["case_id"]))
            if (case_id in self.checkpoint or row["status"] != "submitted"
                    or row["run"] != self.master["b3_run"]):
                raise ValueError("Invalid or duplicate checkpoint case")
            IncidentReport.model_validate_json(json.dumps(row["report"], allow_nan=False))
            self.checkpoint[case_id] = row
        self.cases = {d["case_id"]: d for d in self.master["b4_b5"]["decisions"]}
        if len(self.cases) != 100 or len(self.master["b4_b5"]["decisions"]) != 100 or set(self.cases) != set(self.checkpoint):
            raise ValueError("Expected the same 100 cases in master and checkpoint")
        self.base_rows = self._read_base()
        self.decisions = {r["payload"]["decision_id"]: r for r in self.base_rows}
        self.by_case = {key: [] for key in self.cases}
        for row in self.base_rows:
            payload = row["payload"]
            cid = payload["investigation_id"]
            if cid not in self.cases:
                raise ValueError("Unknown audit case")
            v = self.cases[cid]["verification"]
            report = self.checkpoint[cid]["report"]
            if (payload["report_id"] != v["report_id"]
                    or payload["report_sha256"] != sha256_json(report)
                    or payload["account_id"] != report["account_id"]
                    or payload["verification_status"] != v["status"]
                    or payload["recomputed_exposure"] != v["recomputed_exposure"]
                    or payload["execution"] != "not_executed"):
                raise ValueError("Audit row inconsistent with verified candidate")
            self.by_case[cid].append(row)
        for cid, rows in self.by_case.items():
            def key(d):
                return d["action"], d["status"], d["reason_code"]
            if Counter(key(r["payload"]) for r in rows) != Counter(
                    key(d) for d in self.cases[cid]["verification"]["action_decisions"]):
                raise ValueError("Audit decisions differ from benchmark")
        self._verify_live()

    def _read_base(self):
        trail = AuditTrail(self.base_path, self.run_id)
        trail.verify_anchor(self.anchor)
        with self.base_path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    @staticmethod
    def _eligible(payload):
        return (payload["status"] == "requires_approval"
                and payload["verification_status"] == "accepted"
                and payload["policy_version"] == "ATO_POLICY_V1"
                and payload["execution"] == "not_executed"
                and ((payload["action"] == "recommend_hold" and payload["payment_state"] == "pending_settlement")
                     or (payload["action"] == "request_step_up_auth"
                         and payload["payment_state"] in {"initiated", "pending_settlement"})))

    def _verify_live(self):
        try:
            return self._verify_live_impl()
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise AuditError("Audit integrity or review validation failed") from exc

    def _verify_live_impl(self):
        base_rows = self._read_base()
        if base_rows != self.base_rows:
            raise AuditError("Frozen baseline changed after startup")
        if not self.demo_path.exists():
            return AuditTrail(self.base_path,self.run_id), {}
        trail = AuditTrail(self.demo_path,self.run_id)
        with self.demo_path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if len(rows) < len(base_rows) or rows[:len(base_rows)] != base_rows:
            raise AuditError("Demo chain does not extend the frozen baseline")
        reviews = {}
        for row in rows[len(base_rows):]:
            p = row["payload"]
            parent_id = p.get("parent_decision_id")
            parent = self.decisions.get(parent_id)
            if parent is None or parent_id in reviews or not self._eligible(parent["payload"]):
                raise AuditError("Review refers to unknown, ineligible or already reviewed decision")
            original = parent["payload"]
            fixed = ("investigation_id","account_id","focal_payment_id","report_id","report_sha256",
                     "action","payment_state","policy_version","snapshot_time","verification_status",
                     "recomputed_exposure","exposure_available","violations")
            if (any(p.get(k) != original[k] for k in fixed)
                    or p.get("decision_id") != str(uuid5(NAMESPACE, f"human-review:{parent_id}"))
                    or p.get("decision_origin") != "human_review" or p.get("version") != "B5-review-v0.1"
                    or p.get("parent_hash") != parent["hash"]
                    or p.get("status") not in {"approved","denied"}
                    or p.get("reason_code") != ("HUMAN_APPROVED" if p["status"]=="approved" else "HUMAN_DENIED")
                    or p.get("execution") != "not_executed"):
                raise AuditError("Review payload does not preserve original decision binding")
            ReviewRequest(decision="approve" if p["status"]=="approved" else "deny",
                          analyst_id=p["analyst_id"], note=p["note"])
            timestamp = datetime.fromisoformat(p["reviewed_at"])
            if timestamp.tzinfo is None:
                raise AuditError("Review timestamp must be timezone aware")
            reviews[parent_id] = p
        return trail, reviews

    def verify_audit(self):
        with self.lock:
            trail, reviews = self._verify_live()
            return {"valid": True, "baseline_entries": self.anchor["entries"],
                    "entries": trail.count, "review_entries": len(reviews),
                    "baseline_head_sha256": self.anchor["head_sha256"],
                    "head_sha256": trail.head, "run_id": self.run_id,
                    "mode": "demo_branch" if self.demo_path.exists() else "frozen_baseline",
                    "note": "Hash-chain integrity against the frozen benchmark anchor; review-tail signatures are not provided."}

    @staticmethod
    def view_decision(row, reviews):
        p = row["payload"]
        return {"decision_id": p["decision_id"], "case_id": p["investigation_id"],
                "action":p["action"],"status":p["status"],"reason_code":p["reason_code"],
                "payment_state":p["payment_state"],"verification_status":p["verification_status"],
                "recomputed_exposure":p["recomputed_exposure"],"snapshot_time":p["snapshot_time"],
                "review":reviews.get(p["decision_id"]),"execution":"not_executed"}

    def list_cases(self, template, status):
        return [{"case_id":cid,"template_id":d["template_id"],"verdict":d["b3_verdict"],
                 "b4_status":d["verification"]["status"],
                 "violation_count":len(d["verification"]["violations"]),
                 "reported_exposure":d["b3_reported_exposure"],
                 "recomputed_exposure":d["verification"]["recomputed_exposure"]}
                for cid,d in self.cases.items()
                if (template is None or d["template_id"]==template)
                and (status is None or d["verification"]["status"]==status)]

    def detail(self, cid):
        if cid not in self.cases:
            raise HTTPException(404, "Case not found")
        d, row = self.cases[cid], self.checkpoint[cid]
        with self.lock:
            _, reviews = self._verify_live()
            return {"case_id":cid,"template_id":d["template_id"],
                    "b3": {"report":row["report"],"tool_calls":row["tool_calls"],
                           "latency_ms":row["latency_ms"],"trace":row["trace"]},
                    "b4":d["verification"],
                    "b5":[self.view_decision(r,reviews) for r in self.by_case[cid]],
                    "benchmark_only":{"verdict_match":d["b3_verdict_match"],
                        "expected_exposure":d["expected_exposure"],"exposure_error":d["b3_exposure_error"]},
                    "rule_descriptions":self.master["b4_b5"]["rule_descriptions"]}

    def list_reviews(self, selection):
        with self.lock:
            _, reviews = self._verify_live()
            return [self.view_decision(row,reviews) for did,row in self.decisions.items()
                    if self._eligible(row["payload"])
                    and (selection=="all" or (selection=="pending" and did not in reviews)
                         or (selection=="reviewed" and did in reviews))]

    def review(self, did, body):
        with self.lock:
            trail, reviews = self._verify_live()
            parent = self.decisions.get(did)
            if parent is None:
                raise HTTPException(404,"Decision not found")
            original = parent["payload"]
            if not self._eligible(original):
                raise HTTPException(409,"Decision is not eligible for human approval")
            target = "approved" if body.decision == "approve" else "denied"
            prior = reviews.get(did)
            if prior:
                if (prior["status"],prior["analyst_id"],prior["note"]) == (target,body.analyst_id,body.note):
                    return {"review":prior,"idempotent_replay":True,"audit":trail.anchor()}
                raise HTTPException(409,"Decision was already reviewed; conflicting review denied")
            if not self.demo_path.exists():
                # Never append to the frozen artifact. Single writer, exclusive creation.
                self.demo_path.parent.mkdir(parents=True,exist_ok=True)
                with self.demo_path.open("xb") as f:
                    f.write(self.base_path.read_bytes()); f.flush(); os.fsync(f.fileno())
                trail,_ = self._verify_live()
            payload = {**original,"version":"B5-review-v0.1",
                       "decision_id":str(uuid5(NAMESPACE,f"human-review:{did}")),
                       "parent_decision_id":did,"parent_hash":parent["hash"],
                       "decision_origin":"human_review","status":target,
                       "reason_code":"HUMAN_APPROVED" if target=="approved" else "HUMAN_DENIED",
                       "analyst_id":body.analyst_id,"note":body.note,
                       "reviewed_at":datetime.now(timezone.utc).isoformat(),"execution":"not_executed"}
            trail.append(payload)
            checked, latest = self._verify_live()
            return {"review":latest[did],"idempotent_replay":False,"audit":checked.anchor()}

    def summary(self):
        b = self.master["b4_b5"]
        return {"mode":"offline_synthetic_demo","seed":self.master["seed"],
                "dataset_sha256":self.master["dataset_sha256"],"cases":len(self.cases),
                "llm_calls":0,"master_comparison":self.master["master_comparison"],
                "verification_status":b["verification_status"],"verdict_analysis":b["verdict_analysis"],
                "exposure_analysis":b["exposure_analysis"],"authorization_counts":b["authorization_counts"],
                "safety":b["safety"],"rule_violation_occurrences":b["rule_violation_occurrences"],
                "wrong_verdicts_intercepted":sum(not d["b3_verdict_match"] and d["verification"]["status"]!="accepted" for d in self.cases.values()),
                "wrong_verdicts_total":sum(not d["b3_verdict_match"] for d in self.cases.values()),
                "metric_notes":self.master["metric_notes"],
                "frozen_audit_anchor":self.anchor}


def create_app(data_dir: Path | str | None = None, checkpoint_path: Path | str | None = None,
               demo_audit_path: Path | str | None = None, review_token: str | None = None):
    @asynccontextmanager
    async def lifespan(application):
        directory=Path(data_dir or os.getenv("BANKSHIELD_RESULTS_DIR",str(BASE_DIR)))
        checkpoint=Path(checkpoint_path or os.getenv("BANKSHIELD_B3_CHECKPOINT",str(directory/"b3_checkpoints.jsonl")))
        demo=Path(demo_audit_path or os.getenv("BANKSHIELD_DEMO_AUDIT",str(directory/"b5_demo_audit_seed42.jsonl")))
        application.state.repo=DemoData(directory,checkpoint,demo)
        application.state.review_token=review_token if review_token is not None else os.getenv("BANKSHIELD_REVIEW_TOKEN")
        yield
    app=FastAPI(title="BankShield AI • Offline Investigation Demo",version="1.0-demo",lifespan=lifespan)

    def repo():
        return app.state.repo

    @app.get("/health")
    def health():
        return {"status":"ok","mode":"offline_synthetic_demo","cases":len(repo().cases),
                "live_llm_enabled":False,"payment_execution_enabled":False,
                "review_enabled":bool(app.state.review_token)}

    @app.get("/benchmark/summary")
    def summary():
        return repo().summary()

    @app.get("/cases")
    def cases(template:Template|None=None,status:Status|None=None,
              limit:int=Query(default=100,ge=1,le=100),offset:int=Query(default=0,ge=0)):
        all_rows=repo().list_cases(template,status)
        return {"total":len(all_rows),"items":all_rows[offset:offset+limit]}

    @app.get("/cases/{case_id}")
    def case_detail(case_id:UUID):
        return repo().detail(str(case_id))

    @app.get("/audit/verify")
    def verify_audit():
        return repo().verify_audit()

    @app.get("/decisions")
    def decisions(selection:ReviewFilter="pending"):
        items=repo().list_reviews(selection)
        return {"total":len(items),"items":items}

    @app.post("/decisions/{decision_id}/review")
    def review(decision_id:UUID,body:ReviewRequest,x_analyst_token:str|None=Header(default=None)):
        token=app.state.review_token
        if not token:
            raise HTTPException(503,"Analyst review disabled; configure BANKSHIELD_REVIEW_TOKEN")
        if not x_analyst_token or not secrets.compare_digest(token.encode(),x_analyst_token.encode()):
            raise HTTPException(401,"Invalid analyst token")
        return repo().review(str(decision_id),body)

    @app.exception_handler(AuditError)
    async def audit_failure(request,exc):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=409,content={"detail":"Audit integrity check failed; review writes blocked","valid":False})

    return app


app=create_app()
