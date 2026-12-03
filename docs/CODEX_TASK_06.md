# CreditAudit AI — CODEX TASK 06

**Phase:** 6 — Secure research application (FastAPI + Streamlit)  
**Status:** implementation specification; Phase 5 is the baseline  
**Scope:** local, offline-first, academic decision-support application, **not** a lender or production credit system.

## 0. Read before editing

Read `AGENTS.md`, `README.md`, `pyproject.toml`, `docs/PROJECT_SCOPE.md`, `docs/PHASE_02_EXPLAINABILITY.md`, `docs/PHASE_03_COUNTERFACTUALS.md`, `docs/PHASE_04_FAIRNESS_REGULATORY.md`, `docs/REGULATORY_SOURCES.md`, `docs/PHASE_05_AGENTIC_WORKFLOW.md`, and inspect `src/creditaudit/agents/**`, existing test fixtures and CLI entry points.

**Do not assume filenames, function signatures, or extras exist:** inspect them, and adapt this task to the actual repository while recording any divergence.

### Immutable baseline

- Do **not** retrain, tune, calibrate, or replace the classifier, alter threshold 0.5, or change Phase 1–5 numerical semantics.
- Do **not** overwrite Phase 1–5 artifacts. Compute and compare SHA-256 manifests before and after. The reported model SHA-256 is `eb0c509e081a8f264ef80c872620aa264fdfd6a5837021a965447e1606178b9d`; verify locally, never treat this report alone as proof.
- Preserve all existing tests and CLI behavior. Existing agentic run directories and checkpoints are read-only fixtures unless a test explicitly uses its own temporary directory.
- Never represent a predicted `good_credit` class as an approved loan, SHAP as causal proof, a counterfactual as an affordable intervention, subgroup gaps as discrimination findings, or internal `PASS` as legal compliance.
- Do not silently resolve `AUD-006` or Moroccan/EU legal `REVIEW_REQUIRED` / `NOT_ASSESSED` statuses.

## 1. Objective and checkpoints

Deliver a locally runnable application with a **single implementation of scientific logic**: FastAPI calls the existing Phase 5 LangGraph service; Streamlit calls FastAPI through a thin client; the original ML/XAI/audit modules remain authoritative. The backend is the security boundary.

Implement two ordered sub-checkpoints:

- **6A Backend:** API schemas, service adapter, local authenticated access, per-run authorization, checkpoint-safe review/resume, API tests.
- **6B UI:** streamlined Streamlit application for running the two demo cases, reading evidence, and performing a permitted academic review; UI tests and human-readable instructions.

Do not begin the dashboard until 6A tests pass. If genuine ambiguity or blockers appear, implement the largest safe subset, document them and stop rather than substituting mock scientific outputs.

## 2. FastAPI application

Suggested modules (adjust to repository):

```
src/creditaudit/api/__init__.py
src/creditaudit/api/main.py
src/creditaudit/api/schemas.py
src/creditaudit/api/security.py
src/creditaudit/api/service.py
src/creditaudit/api/routes.py
src/creditaudit/ui/app.py
src/creditaudit/ui/client.py
src/creditaudit/ui/views.py
```

Use Pydantic request/response models with `extra='forbid'` where appropriate, explicit limits, typed status enums, safe error schemas and explicit `response_model`s. Do not serialize raw graph state, dataset rows, sensitive feature values, or arbitrary model objects. All routes must use a single service adapter around the existing graph; do not call or reimplement SHAP/DiCE in route handlers.

### Minimum routes (prefix `/api/v1`)

| Method | Route | Behavior |
|---|---|---|
| GET | `/health` | Minimal health information, no sensitive paths/secrets |
| POST | `/runs` | Accept a validated **holdout** `source_row_id` (e.g. 289 or 30), create a fresh run/thread, return run ID and current status (including pending review). Reject unknown/training IDs and duplicate/unsafe identifiers. |
| GET | `/runs/{run_id}` | Authorized concise run state, score class/score, statuses, summary, warnings; research disclaimer. |
| GET | `/runs/{run_id}/evidence` | Authorized **redacted** explanation, candidates, aggregate fairness, regulatory findings, verifier summary and evidence digest; safe, bounded payload only. |
| POST | `/runs/{run_id}/reviews` | **Reviewer role only**; accept `acknowledge`, `request_changes`, or `escalate` plus optional notes and exact pending evidence digest; validate the real checkpoint and resume only the matching pending run. |
| GET | `/runs/{run_id}/report` | Download or return a **sanitized research JSON report** with no private applicant record, secrets, reviewer tokens or protected attributes. |

`GET /health` can be public only if its response is minimal. Require authentication on all run/evidence/review endpoints. Configure a sensible request size and generation concurrency limit; start with 1 concurrent expensive run and documented limits. Avoid unbounded retries or unlimited background jobs. For an expensive `POST /runs`, a synchronous bounded endpoint is acceptable for the local demo if latency is measured; otherwise use a controlled job state without unmanaged background threads.

### AuthN/AuthZ — local demo only

Implement a clear **local demonstration** authentication mode using independently provisioned, secret environment-configured credentials/tokens mapped to a server-side subject and role (`viewer`, `reviewer` or equivalent). Do not hard-code tokens, check them into Git, expose them in Streamlit HTML, log them, or accept the client's supplied `reviewer_id` as authority. The server determines reviewer identity from validated credentials and stamps the review using an offset-aware server timestamp. The API must distinguish this **demo-authenticated** identity from verified enterprise identity: do not claim external identity proof or legal sign-off.

- Default bind addresses to `127.0.0.1`; do not open the app publicly or enable permissive wildcard CORS.
- Enforce **per-object access authorization** for `run_id`; possessing a run ID is not sufficient. Define and document a local-demo ownership policy and privileged reviewer access.
- Reject unauthorized role, wrong run, wrong thread, stale evidence digest, malformed action, replayed review, completed/nonpending run, and mismatched reviewer identity with deterministic errors.
- Never let `Streamlit session_state` alone authorize a review: authorization lives in FastAPI.
- Store only minimum reviewer metadata in audit logs: authenticated subject, role, action, timestamp, run ID, evidence digest, and appropriately bounded notes. Mask secrets in errors/logs and sanitize exceptions.
- Document the limitations of static development tokens, localhost-only execution, SQLite local filesystem security, log retention, backups and any path to stronger authentication before deployment.
- Explicitly leave old Phase 5 review records and statuses intact. **Do not automatically convert** prior internal `REVIEW_REQUIRED` findings into compliance `PASS`.

### Checkpoint and replay safety

- Use the existing checkpoint store and **exact** saved thread ID to resume. Check `pending` state and digest on the server before `Command(resume=...)`. Do not treat a GET or UI refresh as a resume.
- Ensure review POST does not accidentally generate a new run; handle retries/double-clicks with an idempotency key or a deterministic conflict outcome. Use locking/transactions to prevent duplicate review under concurrent requests.
- On `request_changes` or `escalate`, preserve the current graph's defined semantics; never fabricate completion if these states are unsupported. Return a clear status and document what is actually implemented.
- Keep all existing scientific payloads stable, apart from action-dependent workflow/review metadata.

## 3. Streamlit dashboard

User flow: choose public **held-out sample ID** (prepopulate 289, 30) → start a new run → see score and workflow status → inspect SHAP and feature contributions → see counterfactual candidates or an explicit skipped reason → inspect **population-level** fairness report and internal regulatory evidence → verify warnings → if role permits, submit evidence-bound academic review → refresh to see persisted result → download a sanitized report.

Suggested sections/tabs:

1. **Overview:** model threshold and class semantics, case status, disclaimer; 0/1 means predicted good/bad *credit risk*, never a lending decision.
2. **Explainability:** selected case SHAP values clearly labeled **class-1 log-odds**, including base value, top features and numerical reconstruction. Avoid treating SHAP values as probability-point changes.
3. **Counterfactuals:** original vs changed inputs and model scores; label `NOT_ESTABLISHED` economic actionability; show skipped status for predicted-good case.
4. **Fairness:** group tables, sample sizes, uncertainty, and warnings from existing **aggregate holdout** data; do not suggest an individual fairness verdict.
5. **Regulatory / evidence:** list internal and reference-only statuses, evidence IDs, hash/version provenance, and unresolved reviews without implying compliance.
6. **Review:** read pending evidence digest, display action/notes controls only for authenticated reviewer role, handle stale/conflicting resumption safely.

Use `st.session_state` to track UI run IDs and request progress, **not** to grant privileges. Use a typed thin API client; no graph/model calls from the Streamlit process. Cache immutable aggregate data where safe, but avoid caching sensitive or reviewer-specific API responses across users. Provide meaningful empty, loading, error and pending states. Prefer accessible charts and label all score units. Do not embed source-row PII or raw sensitive fields in tooltips, logs or exported files.

A sane local dev setup can provision backend/API tokens via `.env.example` (placeholder names only) and separate noncommitted environment variables for the Streamlit API client. Explain that the single-user local demo is *not* robust multi-user authentication.

## 4. Tests and threat-oriented checks

Use `pytest`, FastAPI `TestClient`, and Streamlit `st.testing.v1.AppTest` where appropriate. All tests must run offline with synthetic/fake service fixtures where possible; add bounded real-data integration smoke tests separately.

**API tests:** valid case creation, class 1 vs class 0 branching, retrieval, redaction, report export, no raw record fields, unknown/training row denial, validation errors and safe server errors. 

**Security tests:** missing/invalid token; viewer cannot review; subject cannot access unauthorized run; guessed ID access denied; forged reviewer ID ignored/rejected; mismatched evidence digest; wrong thread; duplicate POST; stale/completed review; concurrent review safety; malicious input characters; no secrets in logs/responses. Verify public health is minimal. 

**Workflow tests:** restart backend process (or reconstruct app using same checkpoint DB) and then resume pending case; `Command(resume=...)` used correctly; UI refresh makes no review call; no auto-ack; existing old reports/checkpoints unaffected. 

**UI tests:** predicted-good branch displays skipped counterfactuals; bad case shows three candidate results with explicit caveat; no user interface privileges granted without backend role; pending/acknowledged review render; API failures handled gracefully. 

**Scientific invariants:** row 289 score ~`0.5939821483`, row 30 score ~`0.2362629772`, 0.5 threshold, model hash unchanged, SHAP additivity and comparison within established tolerances, 12 Phase 1–4 artifact files byte-identical; old tests remain passing. Fail rather than silently recalculating or modifying original evidence.

## 5. Acceptance evidence and deliverables

Add `docs/PHASE_06_APPLICATION.md` documenting API contract and auth model, example local startup, role provisioning, threat-model/limitations, user workflow, screens and research disclaimers; update `README.md`, `pyproject.toml`, and lockfile only as needed. Update `.gitignore` for `.env`, `.streamlit/secrets.toml`, SQLite files, temporary logs and local reports. Add tests. Do **not** commit actual credentials or generated evidence files.

Run and report actual results for the current environment:

- `uv sync --locked` with the actual extras selected from the repository (do not assume their names); `uv lock --check --offline`; `uv pip check`.
- Full `pytest` suite and `ruff check .`.
- HTTP integration flow for rows 289 and 30, in fresh temporary run stores.
- Viewer denied review, reviewer permitted only with correct digest; stale/duplicate attempts denied.
- Restart/resume persistence demonstration with fresh temp SQLite checkpoint.
- Verify all previously locked scientific artifacts remain byte-identical and report hashes.
- One or more **actual** UI screenshots only if screenshots can be genuinely captured; otherwise say not captured. No fabricated demonstrations or metrics.
- Report source files changed, endpoints implemented, actual status responses, run IDs, tests, run durations, known limitations and any recommended Phase 7 work.

**Stop after Phase 6 for review.** No production deployment, external user data intake, real lending decisions, model training, model mitigation, active legal compliance certification, or independent LLM advice.

## 6. Useful current documentation

- FastAPI security: https://fastapi.tiangolo.com/tutorial/security/first-steps/
- FastAPI testing: https://fastapi.tiangolo.com/tutorial/testing/
- Streamlit testing: https://docs.streamlit.io/develop/concepts/app-testing
- Streamlit Session State: https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state
- LangGraph interrupts: https://docs.langchain.com/oss/python/langgraph/interrupts
- OWASP API Security Top 10: https://api-security.owasp.org/editions/2023/en/0x00-header/
