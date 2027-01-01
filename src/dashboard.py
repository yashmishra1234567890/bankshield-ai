"""BankShield AI offline investigation console. Run with streamlit run src/dashboard.py."""
from __future__ import annotations

import os
import httpx
import pandas as pd
import streamlit as st

API = os.getenv("BANKSHIELD_API_URL", "http://127.0.0.1:8001").rstrip("/")
st.set_page_config(page_title="BankShield AI | Investigation Console", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")


def request(method, path, **kwargs):
    try:
        response = httpx.request(method, API+path, timeout=12, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", "Request rejected")
        except ValueError:
            detail = "Request rejected"
        st.error(f"API {exc.response.status_code}: {detail}")
    except (httpx.RequestError, ValueError):
        st.error("Backend unavailable. Start FastAPI on the configured address.")
    return None


def pct(value):
    return f"{value*100:.1f}%" if value is not None else "—"


def money(value):
    if value is None:
        return "—"
    from decimal import Decimal
    return f"₹{Decimal(value):,.2f}"


def latency(value):
    if value is None:
        return "—"
    return f"{value/1000:.2f} s" if value >= 1000 else f"{value:.2f} ms"


def decision_frame(items):
    return pd.DataFrame([{ "Action":d["action"], "Policy status":d["status"],
                          "Reason":d["reason_code"],"Payment state":d["payment_state"],
                          "Human review":d["review"]["status"] if d["review"] else
                          ("Pending" if d["status"]=="requires_approval" else "Not required")}
                         for d in items])


st.title("BankShield AI")
st.caption("Cyber-fraud investigation console • Frozen synthetic benchmark • No live LLM or payment execution")

with st.sidebar:
    st.header("Demo settings")
    st.code(API,language=None)
    st.caption("Read-only benchmark data. Human reviews are recorded only in a separate demo audit branch.")
    key=st.text_input("Analyst review token",type="password",value=os.getenv("BANKSHIELD_REVIEW_TOKEN",""))
    st.caption("Set the same token on the FastAPI server. Never use a banking credential.")
    if st.button("Refresh",use_container_width=True):
        st.rerun()

health=request("GET","/health")
if not health:
    st.stop()
with st.sidebar:
    st.success("Backend connected")
    st.write(f"Cases: **{health['cases']}**")
    st.write("Analyst review: **"+("enabled" if health["review_enabled"] else "disabled")+"**")
summary=request("GET","/benchmark/summary")
if summary is None:
    st.stop()

overview,deep_dive,queue=st.tabs(["Overview","Case Deep-Dive","Human-in-the-Loop & Audit"])

with overview:
    safety=summary["safety"]
    exposure=summary["exposure_analysis"]
    verdict=summary["verdict_analysis"]
    a,b,c,d=st.columns(4)
    a.metric("Wrong verdicts intercepted",f"{summary['wrong_verdicts_intercepted']}/{summary['wrong_verdicts_total']}")
    b.metric("Wrong exposures intercepted",f"{exposure['ground_truth_errors_rejected_or_reviewed']}/{exposure['b3_ground_truth_errors']}")
    c.metric("Unsafe settled holds",safety["settled_hold_not_denied"])
    d.metric("Accepted report coverage",pct(verdict["accepted_coverage"]))
    st.subheader("B0–B5 benchmark")
    comparison=[]
    for stage in summary["master_comparison"]:
        comparison.append({"Stage":stage["stage"],"Task":stage["task"],
            "Detection precision":pct(stage.get("precision")),"Detection recall":pct(stage.get("recall")),
            "Verdict accuracy":pct(stage.get("verdict_accuracy")),
            "Evidence precision":pct(stage.get("evidence_precision")),
            "Evidence recall":pct(stage.get("evidence_recall")),
            "Exposure match":pct(stage.get("exposure_match")),
            "Accepted-only accuracy":pct(stage.get("accepted_only_verdict_accuracy")),
            "P95":latency(stage.get("p95_ms"))})
    st.dataframe(pd.DataFrame(comparison),hide_index=True,use_container_width=True)
    l,r=st.columns(2)
    with l:
        st.subheader("Verification decisions")
        st.bar_chart(pd.DataFrame({"Reports":summary["verification_status"]}))
    with r:
        st.subheader("Authorization outcomes")
        st.bar_chart(pd.DataFrame({"Decisions":summary["authorization_counts"]}))
    st.warning(f"Research limitation: {safety['cases_routed_to_review']}/{summary['cases']} cases escalated. "
               f"Accepted-only verdict accuracy is {pct(verdict['accepted_only_verdict_accuracy'])}, "
               f"not accuracy over all cases. Expected action match: {safety['expected_action_match']}/{summary['cases']}.")
    with st.expander("Benchmark methodology"):
        for note in summary["metric_notes"]:
            st.write("• "+note)
        st.code(summary["dataset_sha256"],language=None)

with deep_dive:
    st.subheader("Investigate a frozen case")
    l,r=st.columns(2)
    template=l.selectbox("Scenario",["All","S01","S02","S03","S04","S05","S06"])
    status=r.selectbox("B4 status",["All","accepted","rejected","needs_review"])
    params={}
    if template!="All": params["template"]=template
    if status!="All": params["status"]=status
    listed=request("GET","/cases",params=params)
    if listed is not None:
        st.caption(f"{listed['total']} matching cases")
        cases=listed["items"]
        if not cases:
            st.info("No matching cases.")
        else:
            options={x["case_id"]:f"{x['template_id']} · {x['b4_status']} · {x['case_id'][:8]}" for x in cases}
            selected=st.selectbox("Case ID",list(options),format_func=options.get)
            case=request("GET",f"/cases/{selected}")
            if case:
                report=case["b3"]["report"]
                verification=case["b4"]
                a,b,c,d=st.columns(4)
                a.metric("B3 verdict",report["verdict"])
                b.metric("B4 verification",verification["status"])
                c.metric("Reported exposure",money(report["financial_exposure"]))
                d.metric("Recomputed exposure",money(verification["recomputed_exposure"]))
                st.caption(f"B3: {case['b3']['tool_calls']} tool calls · {latency(case['b3']['latency_ms'])} · synthetic snapshot")
                st.markdown("#### B3 candidate report")
                st.write(report["summary"])
                st.write("Recommendations: "+", ".join(report["recommended_actions"]))
                if report["missing_context"]:
                    st.write("Missing context:",report["missing_context"])
                with st.expander("Evidence and temporal claims",expanded=True):
                    st.dataframe(pd.DataFrame(report["evidence"]),hide_index=True,use_container_width=True)
                    st.dataframe(pd.DataFrame(report["temporal_claims"]),hide_index=True,use_container_width=True)
                with st.expander("Full B3 JSON and tool trace"):
                    st.json(case["b3"])
                st.markdown("#### B4 independent verification")
                if verification["violations"]:
                    st.dataframe(pd.DataFrame(verification["violations"]),hide_index=True,use_container_width=True)
                else:
                    st.success("No recorded verifier violations. See verification status above.")
                with st.expander("All V01–V15 rules"):
                    counts={}
                    for v in verification["violations"]:
                        counts[v["rule_code"]]=counts.get(v["rule_code"],0)+1
                    st.dataframe(pd.DataFrame([{"Rule":k,"Check":v,"Recorded violations":counts.get(k,0)}
                                              for k,v in case["rule_descriptions"].items()]),
                                 hide_index=True,use_container_width=True)
                st.markdown("#### B5 authorization")
                st.dataframe(decision_frame(case["b5"]),hide_index=True,use_container_width=True)
                with st.expander("Benchmark ground truth (evaluation only)"):
                    st.json(case["benchmark_only"])

with queue:
    st.subheader("Human review queue")
    st.info("Approving a recommendation records a demo analyst decision. No payment, hold or authentication request is executed.")
    if "review_notice" in st.session_state:
        st.success(st.session_state.pop("review_notice"))
    pending=request("GET","/decisions",params={"selection":"pending"})
    reviewed=request("GET","/decisions",params={"selection":"reviewed"})
    if pending is not None and reviewed is not None:
        a,b=st.columns(2)
        a.metric("Pending analyst review",pending["total"])
        b.metric("Reviewed",reviewed["total"])
        if pending["items"]:
            options={d["decision_id"]:d for d in pending["items"]}
            chosen=st.selectbox("Pending decision",list(options),
                  format_func=lambda did:f"{options[did]['action']} · {options[did]['payment_state']} · {options[did]['case_id'][:8]}")
            item=options[chosen]
            st.dataframe(decision_frame([item]),hide_index=True,use_container_width=True)
            st.caption(f"Case {item['case_id']} · exposure {money(item['recomputed_exposure'])}")
            with st.form("review_form",clear_on_submit=False):
                analyst=st.text_input("Analyst identifier",value="demo-analyst",max_chars=64)
                note=st.text_area("Review note (optional)",max_chars=500)
                choice=st.radio("Decision",["Approve recommendation","Deny recommendation"],horizontal=True,index=1)
                submitted=st.form_submit_button("Record analyst review",
                             disabled=not health["review_enabled"] or not key)
            if submitted:
                result=request("POST",f"/decisions/{chosen}/review",
                    headers={"X-Analyst-Token":key},
                    json={"decision":"approve" if choice.startswith("Approve") else "deny",
                          "analyst_id":analyst,"note":note})
                if result:
                    st.session_state["review_notice"]=f"Review {result['review']['status']} recorded. No financial action executed."
                    st.rerun()
        else:
            st.success("No pending recommendations.")
        if reviewed["items"]:
            with st.expander("Reviewed recommendations"):
                st.dataframe(pd.DataFrame([{"Case":d["case_id"][:8],"Action":d["action"],
                     "Review":d["review"]["status"],"Analyst":d["review"]["analyst_id"],
                     "Recorded at":d["review"]["reviewed_at"],"Note":d["review"]["note"]}
                     for d in reviewed["items"]]),hide_index=True,use_container_width=True)
    st.divider()
    st.subheader("SHA-256 audit verifier")
    st.caption("Recalculates every hash, checks sequence and previous hash, and checks the frozen benchmark anchor.")
    if st.button("Verify audit chain",type="primary",use_container_width=True):
        audit=request("GET","/audit/verify")
        if audit:
            st.success("Audit chain verified")
            a,b,c=st.columns(3)
            a.metric("Frozen decisions",audit["baseline_entries"])
            b.metric("Analyst review entries",audit["review_entries"])
            c.metric("Total chain entries",audit["entries"])
            st.write("Current chain head")
            st.code(audit["head_sha256"],language=None)
            st.caption(audit["note"])
