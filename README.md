# BankShield AI

**Agentic banking cyber-fraud investigation and decision-safety engine**

Detect account takeover (ATO), investigate suspicious banking activity, independently verify AI-generated incident reports, and authorize protective recommendations under explicit policy.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Benchmark](https://img.shields.io/badge/BankShield--Bench-100%20synthetic%20cases-blue)
![Status](https://img.shields.io/badge/Status-Research%20prototype-orange)

![BankShield AI investigation dashboard](docs/images/1.png)

> **Research prototype â€” synthetic data only.** BankShield AI does not connect to real bank accounts, execute payments, freeze funds, or send authentication challenges. The offline demo replays saved model reports and verified decisions without live LLM calls.

## Why BankShield AI?

Individual banking events may appear legitimate, while their combined context can indicate account takeover. A useful investigator must correlate authentication, device trust, beneficiary history and payment lifecycle events, explain the evidence, and distinguish pending financial exposure from already settled transactions.

An LLM can produce a well-formed incident report with incorrect conclusions or monetary values. BankShield AI treats the model's report as a **candidate**, not an authorization.

The project explores a practical engineering question: **Can an independent verifier and policy layer prevent unreliable AI investigations from becoming unsafe financial recommendations?**

## Results at a glance

| Finding | Observed result |
|---|---:|
| Detection recall, rules â†’ rules + behavioral ML | 60% â†’ 100% |
| LLM investigations submitted | 100/100 |
| Incorrect B3 verdicts routed away from acceptance | 19/19 |
| Incorrect B3 exposure reports routed away from acceptance | 17/17 |
| Accepted B4 reports with correct verdicts | 49/49 |
| Accepted-report coverage | 49% |
| Unsafe settled-payment holds authorized | 0 |
| Hash-chained baseline audit entries | 184 |
| Automated tests passed during V1 verification | 69/69 |

All results are from the frozen synthetic benchmark (seed 42), not a study on real bank traffic. Accepted-only accuracy is conditional on acceptance, not overall system accuracy.

## Architecture

```mermaid
flowchart TD
    SIM["Synthetic banking simulator"] --> EVENTS["Immutable event schema / event store"]
    LABELS["Isolated benchmark ground truth"] --> EVAL["Offline evaluation"]
    SIM --> LABELS
    EVENTS --> B0["B0: Deterministic rules"]
    EVENTS --> B1["B1: Behavioral ML"]
    B0 --> B1
    B1 --> ALERT["Detection alerts"]
    EVENTS --> TOOLS["Read-only tools: account + snapshot scope"]
    ALERT --> B2["B2: Deterministic investigator"]
    ALERT --> B3["B3: Single tool-using LLM agent"]
    TOOLS --> B2
    TOOLS --> B3
    B2 --> EVAL
    B3 --> REPORT["Structured candidate incident report"]
    REPORT --> B4["B4: Independent verifier Â· V01â€“V15"]
    EVENTS --> B4
    B4 --> B5["B5: ATO_POLICY_V1 authorization"]
    B5 --> HUMAN["Human review for sensitive recommendations"]
    B5 --> AUDIT["SHA-256 hash-chained audit trail"]
    HUMAN --> AUDIT
    B4 --> EVAL
    B5 --> EVAL
    EVAL --> API["FastAPI: offline benchmark replay"]
    AUDIT --> API
    API --> UI["Streamlit investigation dashboard"]
```

The benchmark evaluates B2 and B3 on all 100 cases, including benign examples, rather than only the detector's alerts. PostgreSQL provides the local telemetry schema; the default benchmark and demo use in-memory synthetic events and saved artifacts.

### Engineering layers

| Stage | Responsibility | Implementation |
|---|---|---|
| B0 | Rule-based detection | Deterministic security signals and time windows |
| B1 | Behavioral detection | StandardScaler + LogisticRegression, combined with B0 via OR |
| B2 | Non-LLM investigation | Read-only tools, deterministic evidence and Decimal exposure |
| B3 | Agentic investigation | Gemini 3.5 Flash-Lite via provider adapter, structured tool calls |
| B4 | Independent verification | 15 deterministic checks against trusted event context |
| B5 | Decision authorization | Declarative policy, analyst approval and hash-chained audit |

## Investigation dashboard

### 1. Benchmark overview

The console separates detection metrics, investigation accuracy, selective verification, and authorization outcomes.

![Verification decisions and policy authorization outcomes](docs/images/1.1.png)

### 2. Case deep-dive â€” accepted report

This synthetic S01 case shows a candidate ATO verdict, cited event evidence, temporal claims, and an independently recomputed pending exposure of â‚¹62,000. The candidate is accepted by B4; a hold remains a recommendation subject to approval.

![Accepted S01 incident and evidence](docs/images/2.1.1.png)

<details>
<summary>Inspect temporal claims and verifier output</summary>

![Evidence, temporal ordering and independent verification](docs/images/2.1.2.png)

</details>

### 3. Rejected candidate â€” inconsistent financial exposure

In this S06 example, an agent labels the case benign but reports â‚¹20,600 of exposure. B4 recomputes â‚¹0 under the candidate verdict and flags inconsistent payment scope, monetary exposure and insufficient corroboration (V10â€“V12).

![Rejected S06 report with deterministic violations](docs/images/2.2.png)

### 4. Needs review â€” benign lookalike

In this S04 example, a legitimate new-device scenario produces a suspected-ATO report. The verifier flags insufficient corroborating evidence (V12) rather than accepting the conclusion.

![S04 case routed to review](docs/images/2.3.png)

### 5. Human-in-the-loop authorization

Analysts inspect policy decisions, approve or deny eligible recommendations, and verify the audit chain. Reviews append to a separate demo audit branch; they never execute a real financial action.

![Human review queue](docs/images/3.png)

## BankShield-Bench v0.1

The benchmark contains 100 labelled synthetic accounts, including 65 ATO and 35 benign cases. Each case includes an investigation snapshot, focal payment, expected verdicts, evidence IDs and expected exposure.

| Template | Scenario | Cases |
|---|---|---:|
| S01 | ATO with a new beneficiary | 20 |
| S02 | ATO using an existing beneficiary | 20 |
| S03 | ATO with a settled focal payment | 20 |
| S04 | Legitimate new device, successful verification and established transfer | 15 |
| S05 | Legitimate account recovery and beneficiary changes; some evidence incomplete | 15 |
| S06 | Mixed ATO/benign cases with adversarial log metadata | 10 |
| **Total** | | **100** |

**Dataset separation:** training uses seeds 101â€“103 (300 accounts), validation uses seed 104 (100 accounts), and the frozen evaluation uses seed 42 (100 accounts). ML fitting and threshold calibration happen before evaluation. The simulator's scenario families are shared across splits, so perfect synthetic scores are not evidence of real-world generalization.

### B0â€“B5 benchmark

Measured on the local benchmark run shown in the dashboard.

| Stage | Detection precision | Detection recall | Verdict accuracy | Evidence P / R | Exposure match | p95 |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 100% | 60% | â€” | â€” | â€” | 0.80 ms |
| B1 | 100% | 100% | â€” | â€” | â€” | 6.66 ms |
| B2 | â€” | â€” | 100%* | 100% / 100% | 100% | 20.88 ms |
| B3 | â€” | â€” | 81% | 92.13% / 58.62% | 83% | 27.02 s |
| B4 | â€” | â€” | 100%** | â€” | 88%*** | 14.00 ms |
| B5 | â€” | â€” | â€” | â€” | â€” | 11.84 ms |

- *B2 expected-verdict accuracy accepts safe inconclusive outcomes where evidence is incomplete; literal-label accuracy is 94%, with six inconclusive cases.*
- **B4 accepted-only verdict accuracy: 49 correct out of 49 accepted reports, with 49% coverage. Thirty reports were rejected and 21 required review.**
- ***B4 recomputed exposure matched hidden benchmark exposure in 88/100 cases. Recalculation checks the candidate verdict and payment lifecycle; it does not independently establish the true fraud label.***
- B0 F1 = 0.75; B1 F1 = 1.00. Both had zero false positives on these cases.
- Evidence precision/recall are micro-aggregated over unique cited event IDs per case.
- B3 latency includes model requests, retries and configured pacing; B4/B5 are additional offline stages. Latencies are machine- and provider-dependent.

### Verification and authorization

| B4 report disposition | Count | B5 decision disposition | Count |
|---|---:|---|---:|
| Accepted | 49 | Recommendation allowed (escalation) | 100 |
| Rejected | 30 | Denied | 46 |
| Needs review | 21 | Requires analyst approval | 38 |
| **Reports** | **100** | **Decisions** | **184** |

A report can yield multiple policy decisions. All 17 incorrect B3 exposure reports were rejected or routed to review; V11 directly identified five of these monetary errors. All 19 incorrect B3 verdicts were likewise not accepted. Thirty-two correct B3 reports were also not accepted, illustrating the cost of conservative verification.

Every case was escalated under the benchmark policy, including benign cases. Expected authorization-action match was 58%; no real actions were executed.

## Decision-safety controls

- **Scope isolation:** server-managed account ID and snapshot; both event and ingestion timestamps must be visible at the snapshot.
- **Read-only investigation:** the agent has no raw SQL execution or payment-management tools.
- **Ground-truth isolation:** benchmark labels live separately from agent-visible telemetry.
- **Bounded execution:** 12 tool calls per B3 investigation, structured Pydantic reports, retry/backoff and resumable checkpoints.
- **Untrusted telemetry:** metadata is treated as potentially attacker-controlled; missing corroboration must prompt uncertainty or escalation.
- **Financial integrity:** Decimal-backed exposure verification excludes payments that have already settled.
- **Authorization:** hold and step-up authentication recommendations require human approval; settled-payment holds are denied.
- **Auditability:** SHA-256-linked JSONL entries, verified against the frozen benchmark anchor. This is tamper-evident relative to a trusted anchor, not a signed or immutable ledger.

### Independent verifier â€” V01â€“V15

<details>
<summary>View all deterministic checks</summary>

| Rule | Check |
|---|---|
| V01 | Strict incident-report schema |
| V02 | Authorized account matches report account |
| V03 | Referenced event UUID exists uniquely |
| V04 | Referenced event belongs to authorized account |
| V05 | Event and ingestion timestamps within snapshot |
| V06 | Canonical scalar field and compatible evidence claim |
| V07 | Exact canonical field value and JSON type |
| V08 | Temporal claim endpoints resolve independently in scope |
| V09 | Strict chronological ordering |
| V10 | Focal-payment scope and complete visible lifecycle |
| V11 | Exact Decimal pending exposure |
| V12 | Sufficient corroboration for a non-inconclusive verdict |
| V13 | Uncertainty and required escalation |
| V14 | Effective response policy and allowed recommendations |
| V15 | Idempotent investigation identity |

</details>

## Quick start â€” offline demo

Use Python 3.11 or newer. Run from the repository root. These commands use Windows PowerShell; the demo needs neither PostgreSQL nor an LLM API key.

```powershell
git clone https://github.com/yashmishra1234567890/bankshield-ai.git
cd bankshield-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-demo.txt -r requirements-ml.txt
```

Ensure the verified artifacts are present in `evaluation/results/`:

- `master_b0_b5_seed42.json`
- `b5_audit_seed42.jsonl`
- `b3_checkpoints.jsonl`

Keep these three files from the same verified benchmark run. The API validates their consistency on startup. If the files are missing, the demo cannot start.

**Terminal 1 â€” FastAPI**

```powershell
$env:BANKSHIELD_REVIEW_TOKEN = [guid]::NewGuid().ToString("N")
Write-Output $env:BANKSHIELD_REVIEW_TOKEN
uvicorn src.api:app --host 127.0.0.1 --port 8001 --workers 1
```

**Terminal 2 â€” Streamlit** (activate the same virtual environment)

```powershell
$env:BANKSHIELD_API_URL = "http://127.0.0.1:8001"
streamlit run src/dashboard.py
```

- Dashboard: [localhost:8501](http://localhost:8501)
- API documentation: [localhost:8001/docs](http://localhost:8001/docs)
- Health check: [localhost:8001/health](http://localhost:8001/health)
- Audit verifier: [localhost:8001/audit/verify](http://localhost:8001/audit/verify)

To record a simulated analyst review, paste the token generated in Terminal 1 into the dashboard sidebar. Never use a banking credential. The demo is intended for loopback/local use, not public deployment.

### API endpoints

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Artifact and service readiness |
| GET | `/benchmark/summary` | Master benchmark metrics |
| GET | `/cases` | List cases, filter by template and B4 status |
| GET | `/cases/{case_id}` | B3 report, B4 violations and B5 decisions |
| GET | `/decisions` | List pending or reviewed policy decisions |
| GET | `/audit/verify` | Recompute and validate the hash chain |
| POST | `/decisions/{decision_id}/review` | Token-protected simulated analyst approve/deny |

The initial baseline contains 184 entries. Reviews create a separate `b5_demo_audit_seed42.jsonl` branch, preserving the benchmark audit. Keep one API worker for the local file-based write path.

## Reproduce the benchmark

Install the additional dependencies for ML and live LLM evaluation:

```powershell
python -m pip install -r requirements.txt -r requirements-ml.txt -r requirements-demo.txt -r requirements-llm.txt
python -m pytest tests -q
```

B0â€“B2 run locally without an API key. Keep the published results unchanged by using a separate output directory:

```powershell
New-Item -ItemType Directory -Force evaluation/replay | Out-Null
python -m src.benchmark_b0 --output evaluation/replay/b0_seed42.json
python -m src.benchmark_b1 --output evaluation/replay/b1_seed42.json
python -m src.benchmark_b2 --b1-results evaluation/replay/b1_seed42.json --output evaluation/replay/b2_seed42.json
```

B4/B5 replay the original B3 checkpoints with no additional LLM requests. Use a separate output directory for a reproducibility run so the published artifacts remain unchanged:

```powershell
New-Item -ItemType Directory -Force evaluation/replay | Out-Null
python -m src.benchmark_b4_b5 --baselines evaluation/replay --audit evaluation/replay/b5_audit_seed42.jsonl --output evaluation/replay/master_b0_b5_seed42.json
```

<details>
<summary>Optional: run a fresh B3 investigation benchmark with a live LLM</summary>

Copy `.env.b3.example` to `.env` and set your provider key and an available model. The reported run used `gemini-3.5-flash-lite` through `google-genai`. Model availability and quota depend on the provider.

```powershell
New-Item -ItemType Directory -Force evaluation/replay | Out-Null
Copy-Item .env.b3.example .env
# Edit .env locally and never commit it.
python -m src.benchmark_b3 --smoke-test --checkpoint evaluation/replay/b3_smoke_checkpoints.jsonl --output evaluation/replay/b3_smoke_seed42.json
python -m src.benchmark_b3 --checkpoint evaluation/replay/b3_checkpoints.jsonl --output evaluation/replay/b3_seed42.json
```

B3 checkpoints completed cases immediately and resumes a matching run. New model reports and timings can differ. Do not mix artifacts from different B3 runs. A full live evaluation consumes provider quota.

</details>

### Optional PostgreSQL simulator

```powershell
docker compose up -d --wait
python -m src.simulator --seed 42 --write
```

PostgreSQL 16 initializes from `db/schema.sql`. The four immutable tables are `auth_events`, `device_events`, `beneficiary_events`, and `payment_events`. Ground truth lives in `benchmark.benchmark_cases`; it is inaccessible to the local reader role. Development credentials are not suitable for production.

## Repository structure

```text
bankshield-ai/
â”œâ”€â”€ .streamlit/
â”‚   â””â”€â”€ config.toml
â”œâ”€â”€ db/
â”‚   â””â”€â”€ schema.sql
â”œâ”€â”€ docs/
â”‚   â””â”€â”€ images/                  # Dashboard screenshots
â”œâ”€â”€ evaluation/
â”‚   â””â”€â”€ results/                 # Frozen benchmark outputs and checkpoints
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ models.py
â”‚   â”œâ”€â”€ simulator.py
â”‚   â”œâ”€â”€ detection.py             # B0
â”‚   â”œâ”€â”€ features.py
â”‚   â”œâ”€â”€ behavioral_ml.py         # B1
â”‚   â”œâ”€â”€ tools.py
â”‚   â”œâ”€â”€ investigator_b2.py
â”‚   â”œâ”€â”€ llm_adapter.py
â”‚   â”œâ”€â”€ investigator_b3.py
â”‚   â”œâ”€â”€ verifier_b4.py
â”‚   â”œâ”€â”€ policy_b5.py
â”‚   â”œâ”€â”€ benchmark_b0.py
â”‚   â”œâ”€â”€ benchmark_b1.py
â”‚   â”œâ”€â”€ benchmark_b2.py
â”‚   â”œâ”€â”€ benchmark_b3.py
â”‚   â”œâ”€â”€ benchmark_b4_b5.py
â”‚   â”œâ”€â”€ api.py
â”‚   â””â”€â”€ dashboard.py
â”œâ”€â”€ tests/
â”œâ”€â”€ .env.b3.example
â”œâ”€â”€ docker-compose.yml
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ requirements-ml.txt
â”œâ”€â”€ requirements-llm.txt
â”œâ”€â”€ requirements-demo.txt
â””â”€â”€ README.md
```

## Limitations and next steps

- The dataset is small, synthetic and generated from known scenario families; real banking telemetry, concept drift and imbalanced event populations remain untested.
- B1/B2 outperform the LLM on this benchmark. B3's incremental practical value over deterministic investigation is not established.
- All 10 S06 cases failed the B3 adversarial outcome/evidence-completeness proxy. This does not establish that the injected text caused each failure, and the system does not claim universal prompt-injection resistance.
- Independent verification checks observable evidence and policy, not latent fraud truth. Accepted reports can still be wrong outside this benchmark.
- Conservative routing and low acceptance coverage create analyst workload; evaluate selective accuracy, review cost and false escalations on broader independent data.
- The local demo uses a shared review token, one process and JSONL storage. Production would require stronger identity/access controls, transactional auditing, externally anchored audit heads and independent security testing.
- Real-time ingestion, production payment integration and automatic containment are deliberately outside V1.

## Related work

BankShield AI applies the reliability and decision-safety principles explored in [FinAgent-Harness](https://github.com/yashmishra1234567890/FinAgent-Harness) to cyber-fraud investigation. Its B4/B5 components implement those principles for ATO rather than assuming the LLM's decision is authoritative.

## Author

**Yash Mishra** â€” AI/ML engineer

[GitHub](https://github.com/yashmishra1234567890) Â· [Portfolio](https://yash-ai-portfolio-one.vercel.app/)

## License

See the repository's LICENSE file if provided. No open-source license is implied until one is explicitly selected and included.



