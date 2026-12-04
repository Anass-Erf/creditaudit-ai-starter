# CreditAudit AI

**Master IA research prototype**: explainable, counterfactual and regulation-aware credit-risk auditing. Research and decision-support only; **never use this prototype to automatically decide real loans**.

## Phase 7 delivery: frozen-model research evaluation

Phases 1–7 are implemented locally. **Do not retrain or rerun historical artifact-writing
commands when reviewing this delivery.** Use the preserved trusted research bundle and
new output directories. Local demo authentication is not verified enterprise identity;
model classes and academic acknowledgements are never loan approvals or legal certification.

```mermaid
flowchart LR
    Browser[Local browser] -->|127.0.0.1:8501| UI[Streamlit]
    UI -->|private HTTP and configured role| API[FastAPI]
    API --> G[Typed LangGraph supervisor]
    G --> T[Frozen scoring / SHAP / constrained DiCE]
    G --> A[Aggregate Fairlearn / regulatory evidence]
    T --> V[Independent verification]
    A --> V
    V -->|bounded recheck| G
    V --> R[Evidence synthesis / human-review interrupt]
    G --- S[(Protected SQLite volume)]
```

The direct-tool comparison retains all existing scientific validation. Across 200 holdout
cases and three repetitions, **600/600 paired scientific payloads matched**. Both systems
found validated alternatives for **29/49** eligible predicted-bad cases (59.18%); all
**86 accepted candidates** replayed successfully. All **200 SHAP reconstructions** passed.

| Observed workflow time | Direct tools | Graph with extra replay |
|---|---:|---:|
| Mean | 0.239950 s | 0.664297 s |
| Median | 0.150799 s | 0.569248 s |
| p95 | 0.591700 s | 1.032678 s |

Mean paired additional time was **0.424347 s**. This includes extra verification, not just
framework dispatch. No predictive, fairness or incremental candidate-validity improvement
is claimed. ROC AUC remains 0.80345238; recall of bad-credit labels remains 0.55.

### Local application startup

With Docker, the trusted original artifacts and the locked Python environment available:

```bash
uv run --locked --offline --extra application python scripts/prepare_local_bundle.py
uv run --locked --offline --extra application python scripts/provision_local_demo.py
CREDITAUDIT_TRUST_MODEL=yes docker compose --env-file .local/demo.env -p creditaudit-phase7 config --quiet
docker build -t creditaudit-local:phase7 .
CREDITAUDIT_TRUST_MODEL=yes docker compose --env-file .local/demo.env -p creditaudit-phase7 up -d --no-build --wait
```

Open **http://127.0.0.1:8501**. The API has no host port; the UI calls it on the private
network. Both processes run nonroot. Bundle/credential helpers refuse overwrites; skip them
on an existing verified installation. Generated UI credentials use the viewer role.
Setting model trust is an explicit local operator attestation: untrusted joblib is unsafe.

The dashboard displays score, class-1 grouped SHAP, validated alternatives, aggregate
fairness, legal-evidence warnings, authorized academic review and minimized JSON downloads.
Real container checks passed for rows 289 and 30, authorization, digest conflicts, checkpoint
resume after recreation and localhost health. An initial Docker port-publishing issue was
recorded and fixed with a frontend-only bridge network. Containers were stopped after
verification; the test volume remains. These are automated tests, not genuine human review.

```bash
# Stop without destroying persistent review/checkpoint state:
CREDITAUDIT_TRUST_MODEL=yes docker compose --env-file .local/demo.env -p creditaudit-phase7 down
# Fresh benchmark output; never overwrite the completed experiment:
uv run --locked --offline --extra application python -m creditaudit.experiments \
  --trust-model --out artifacts/experiments/repeat-01
```

Delivery documents:

- [Final research report, French/English abstracts and actual results](docs/FINAL_RESEARCH_REPORT.md)
- [Experiment protocol and measured comparisons](docs/PHASE_07_EXPERIMENTS.md)
- [Tested Docker setup, security boundaries and limitations](docs/PHASE_07_LOCAL_DEPLOYMENT.md)
- [Reproducibility checklist, versions, hashes and test results](docs/REPRODUCIBILITY_CHECKLIST.md)
- [14-slide defense outline, demo script and examiner questions](docs/DEFENSE_PRESENTATION_OUTLINE.md)

No application screenshots were fabricated or supplied. This is local research delivery,
with no IdP, automated backup/retention, tested restore, production security assessment or
public deployment. Historical population limitations, proxy bias, economic feasibility and
legal applicability remain unresolved. The original 27 captured scientific files are unchanged.
Final validation: **188 tests passed**, zero skipped, three existing SHAP warnings; Ruff,
lockfile and installed dependency checks passed.

## Phase 1 (implemented)
- Load UCI German Credit original symbolic data (`german.data`, 1,000 rows, 20 features).
- Explicit target mapping: source 1=good -> 0; source 2=bad -> 1.
- Exclude `age` and `personal_status_sex` from the baseline model's inputs; preserve source attributes separately for aggregate fairness analysis.
- Preprocess with sklearn Pipeline, one-hot categorical features, scale numeric features.
- 80/20 stratified split, 5-fold cross-validation on **training set only**, held-out metrics.
- Save fitted model, metrics and dataset SHA-256 provenance.

## Historical Phase 1 bootstrap (new research workspace only)

The following trains and writes artifacts. **Do not run it against the frozen delivery.**

```bash
# In the extracted credit-audit folder:
uv sync --extra dev
uv run python scripts/download_data.py
uv run creditaudit-train --data data/raw/german.data --out artifacts
uv run pytest -q
uv run ruff check .
code .
```

The download script uses the publicly hosted file from UCI. If unavailable, use the original-format `german.data` from [UCI dataset #144](https://archive.ics.uci.edu/dataset/144/statlog-german-credit-data), and place it at `data/raw/german.data`. **Do not substitute** `german.data-numeric`; it uses different columns.

Metrics: `artifacts/metrics.json` and provenance: `artifacts/metadata.json`. The validated workspace contains local results; generated models/data/reports are intentionally excluded from Git. A fresh clone needs a separately trusted research bundle to reproduce the frozen Phase 7 evidence.

## Phase 2: SHAP explanations

Explain the existing trusted baseline without retraining or changing its metrics:

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra explain
uv run --extra explain creditaudit-explain --trust-model
uv run --extra dev --extra explain pytest -q
uv run --extra dev --extra explain ruff check .
```

Only use `--trust-model` for a trusted local artifact: joblib/pickle can execute code.
The CLI uses 100 seeded training background rows and validates explanations on 200
holdout rows, marking the first 20 for local review. Outputs in `artifacts/explain/`
are `report.json`, `local_waterfall.png`, and `global_importance.png`.

Contributions explain **class-1 bad-credit log-odds**, not probability percentage
points or causal effects. Each explanation must reconstruct the classifier logit
and full pipeline probability within absolute tolerance `1e-6`. All 18 original
scoring features are retained in grouped summaries; excluded sensitive attributes
are not explanation inputs. See [Phase 2 method, schema and limitations](docs/PHASE_02_EXPLAINABILITY.md).

## Phase 3: constrained counterfactual audits

Generate bounded raw-feature alternatives with DiCE's random method and independently
validate them against the unchanged baseline:

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra explain --extra counterfactual
uv lock --check --offline
uv run --extra counterfactual creditaudit-counterfactual --trust-model --max-cases 10 --total-cfs 3 --seed 42
uv run --extra dev --extra explain --extra counterfactual pytest -q
uv run --extra dev --extra explain --extra counterfactual ruff check .
```

Only `credit_amount` (non-increasing positive integer) and `duration` (observed training
terms) may change; all other scoring features stay frozen. Training-only data defines
the domains. Cases are selected by predicted bad credit, never by holdout labels.
Outputs are `artifacts/counterfactual/report.json` and `summary.csv`, with validated
prediction flips, explicit rejection reasons, no-solution/error statuses, measurements
and artifact hashes. A valid model flip does not establish actionability or approval.
See [Phase 3 policy, method and report schema](docs/PHASE_03_COUNTERFACTUALS.md).

## Phase 4: fairness and regulatory evidence audit

Evaluate the unchanged holdout with Fairlearn and deterministic evidence checks:

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra explain --extra counterfactual --extra audit
uv lock --check --offline
uv run --extra audit creditaudit-audit --trust-model
uv run --extra dev --extra explain --extra counterfactual --extra audit pytest -q
uv run --extra dev --extra explain --extra counterfactual --extra audit ruff check .
```

Audit-only age and historical sex-as-coded attributes stay separate from scoring.
Outputs under `artifacts/audit/` include internal `fairness.json`, shareable
`fairness_public.json` with small-cell suppression, `regulatory.json`, and `summary.json`.
Reports contain aggregate metrics, denominators, seeded bootstrap intervals, support
warnings, evidence statuses and integrity hashes. An internal PASS is not legal compliance;
no human sign-off is fabricated. See [Phase 4 methodology](docs/PHASE_04_FAIRNESS_REGULATORY.md)
and [official source register](docs/REGULATORY_SOURCES.md).

## Phase 5: offline LangGraph orchestration

Coordinate the existing validated modules with conditional routing, independent
verification, bounded rechecks and durable human-review pause/resume:

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra agent
uv run --offline --extra agent creditaudit-agent run --thread-id bad-demo --run-id bad-demo --row-id 289 --trust-model
uv run --offline --extra agent creditaudit-agent inspect --thread-id bad-demo
uv run --offline --extra agent creditaudit-agent run --thread-id good-demo --run-id good-demo --row-id 30 --trust-model
# Only after a person supplies a deliberate review response:
uv run --offline --extra agent creditaudit-agent resume --thread-id bad-demo --review-json /path/to/actual-review.json --trust-model
uv run --offline --extra dev --extra agent pytest -q
uv run --offline --extra dev --extra agent ruff check .
uv lock --check --offline
uv pip check
```

Use unused run/thread IDs. Outputs and SQLite checkpoints stay under `artifacts/agentic/`.
Initial runs remain **PENDING**; no reviewer action is generated automatically.
Acknowledge/escalate actions concern academic findings only. Earlier regulatory findings,
including `AUD-006`, remain unchanged; a new review event is recorded separately.
No LLM, network access or paid credentials are needed during execution.
See [Phase 5 architecture, review JSON schema, module contracts and limitations](docs/PHASE_05_AGENTIC_WORKFLOW.md).

## Phase 6: local FastAPI + Streamlit application

The API owns authentication, run ownership, graph execution and review/resume. Streamlit
uses a typed HTTP client and displays the existing evidence; it never loads the model.

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra application
# Provision private credentials first, as documented below. There are no default tokens.
source .env.api
uv run --offline --extra application creditaudit-api
# Separate terminal, using only the intended operator's UI credential:
source .env.viewer
uv run --offline --extra application streamlit run src/creditaudit/ui/app.py
```

Both servers bind to localhost. Open `http://127.0.0.1:8501`, choose public held-out row
289 or 30, inspect the evidence, and download sanitized research JSON. A configured local
reviewer can open the run ID and explicitly acknowledge or escalate academic findings.
Static demo credentials are **not verified enterprise identity**. Existing Phase 5
checkpoints and scientific artifacts are preserved; new state uses `artifacts/application`.

See [Phase 6 setup, credential provisioning, API contract and limitations](docs/PHASE_06_APPLICATION.md).

```bash
uv run --locked --offline --extra dev --extra application pytest -q
uv run --locked --offline --extra dev --extra application ruff check .
uv lock --check --offline
uv pip check
uv run --locked --offline --extra application python scripts/verify_application.py
```

## Repo layout

```
src/creditaudit/data.py   # UCI schema, target mapping, scoring features
src/creditaudit/model.py  # sklearn baseline pipeline and evaluation
src/creditaudit/train.py  # training CLI and artifact output
src/creditaudit/explain.py # validated SHAP CLI, reports and headless plots
src/creditaudit/constraints.py # versioned training-derived counterfactual policy
src/creditaudit/counterfactual.py # DiCE CLI, independent validation and audit reports
src/creditaudit/audit_policy.py # typed research thresholds and bootstrap configuration
src/creditaudit/fairness.py # Fairlearn metrics, uncertainty and aggregate suppression
src/creditaudit/regulatory.py # versioned, noncertifying evidence checklist
src/creditaudit/audit.py # read-only audit CLI and deterministic reports
src/creditaudit/agents/   # typed LangGraph workflow, evidence adapters, checkpoint/review CLI
scripts/download_data.py  # original UCI data downloader
tests/                    # synthetic test fixtures, not real benchmark data
AGENTS.md                 # Codex coding/safety instructions
```

## Roadmap
Phase 2 (implemented): SHAP (global + local explanations, assertions)  
Phase 3 (implemented): DiCE counterfactuals (constraints and independent validation)  
Phase 4 (implemented): Fairlearn + regulatory evidence checks and provenance  
Phase 5 (implemented): offline LangGraph stateful agents (dossier, scoring, explanation, counterfactual, fairness, regulatory)  
Phase 6 (implemented): local FastAPI + Streamlit research dashboard and sanitized JSON reports  
Phase 7 (implemented): paired scientific evaluation, tested local Docker packaging and academic delivery

## Limitations
The UCI German Credit dataset dates to 1994 and is not representative of today's lending population. Dataset labels are credit risk classes rather than measured forward-looking default probabilities. An arbitrary 0.5 threshold is only a classification baseline. Tests use generated mock records and cannot validate statistical performance. Sensitive variables can be correlated with retained predictors, so exclusions alone do not establish fairness. Later regulatory checks support research and documentation, not a legal compliance certification.

## Source
UCI Machine Learning Repository, *Statlog (German Credit Data)*, https://archive.ics.uci.edu/dataset/144/statlog-german-credit-data.
