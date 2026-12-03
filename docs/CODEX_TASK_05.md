# CODEX_TASK_05 — Agentic Orchestration with LangGraph

**Project:** CreditAudit AI — Master IA / Hybrid Multi-Agent AI System  
**Phase:** 5 only (no Phase 6 API/UI, no model retraining, no legal certification)  
**Status:** Implementation specification for Codex  
**Primary aim:** Orchestrate the already-validated Phases 1–4 with specialized, evidence-driven agents, a supervisor, independent verification, bounded feedback, checkpointing, and human-review interrupt/resume.

## 0. Read and inspect before editing

Read `AGENTS.md`, `README.md`, `docs/PROJECT_SCOPE.md`, all Phase 2–4 methodology documents, `docs/REGULATORY_SOURCES.md`, `pyproject.toml`, and the existing implementation/tests for:

- `data.py`, `model.py`, `train.py`
- `explain.py`
- `constraints.py`, `counterfactual.py`
- `audit_policy.py`, `fairness.py`, `regulatory.py`, `audit.py`

Inspect real public function signatures, schemas, CLI behavior, artifact contents and existing unit-test fixtures. **Never guess an API** from filenames or this specification. Integrate through existing public/internal functions where sensible; avoid copying numerical/statistical logic into agents. Confirm current LangGraph Python API from official documentation before implementing.

## 1. Nonnegotiable preservation rules

1. No retraining, refitting, relabeling, recalibration, threshold changes, data re-splitting, counterfactual-policy relaxation, fairness-definition changes, or modifications to regulatory source statuses.
2. The baseline `joblib`, `metrics.json`, `metadata.json`, Phase 2 SHAP outputs, Phase 3 counterfactual reports, and Phase 4 fairness/regulatory reports must remain byte-for-byte unchanged during the Phase 5 test and demonstration runs.
3. Preserve class semantics: **class 1 = bad credit**, **class 0 = good credit**, threshold **0.5**. A prediction of class 0 does not mean loan approval.
4. Reuse trusted-model loading/provenance verification; preserve the existing explicit trust gate for deserializing local artifacts. Do not load arbitrary submitted pickle/joblib files.
5. Always operate in **research / decision-support mode**. Never approve/reject a real loan, produce a certification of legal compliance, or claim a real reviewer acted when none did.
6. Keep age and personal-status/sex audit-only; do not reinsert them into model features, counterfactuals, SHAP features, or explanatory text as model inputs.
7. Keep deterministic scoring, SHAP, counterfactual validation, fairness counting/statistics and regulatory evidence evaluation in the existing verified modules. Do not let an LLM compute, overwrite, or approve them.
8. No network dependencies or paid LLM credentials required for normal execution or tests; no external transmission of applicant records. Any optional LLM must be **disabled by default** and have a deterministic fallback.

## 2. Desired multi-agent design (not merely a linear script)

Implement a versioned and explicitly testable agentic workflow using `langgraph.graph.StateGraph`, conditional routing and shared typed state. Agents may be deterministic tool-using workers; add bounded autonomous decisions (which checks to invoke or repeat), a verifier/critic that can request revalidation, and observable routing. Do not label an ordinary sequence of wrappers as advanced autonomous reasoning.

Recommended roles (adjust names to actual code):

1. **Intake / Dossier Agent** — resolves and validates a *public German Credit dataset source-row ID*; checks that the case belongs to the holdout, verifies dataset/model provenance. Do not invent a loan applicant or ask for actual personal records.
2. **Scoring Agent** — uses the frozen fitted pipeline to obtain class 1 score and predicted class, recording exact model/threshold provenance.
3. **Explanation Agent** — calls existing SHAP functions or validates/extracts a compatible existing explanation with matching case, model, dataset, background and configuration hashes. Verifies additivity and the explanatory units (log-odds). Do not silently accept mismatched prior reports.
4. **Counterfactual Agent** — only if `predicted_class == 1`, runs the bounded existing DiCE pipeline using the immutable `german-credit-exploratory-1.0` policy. Independently validates proposals. If predicted class is 0, report `NOT_APPLICABLE`, not a failure.
5. **Fairness Agent** — uses the holdout **population-level** Phase 4 audit (200 cases), with provenance/integrity checks; attaches aggregate group context to the audit without treating a demographic group result as an individualized fairness verdict. Recompute using existing functions if necessary and permitted, without modifying baseline artifacts.
6. **Regulatory Evidence Agent** — reuses the existing deterministic evidence register, with explicit `PASS`, `FAIL`, `REVIEW_REQUIRED`, `NOT_ASSESSED` per control. Do not convert open legal applicability questions into compliance conclusions.
7. **Independent Verifier / Critic Agent** — checks consistency across agents: source-row and artifact identities, log-odds/probability reconstruction, counterfactual flips and policy adherence, aggregate fairness class semantics, regulatory evidence completeness, allowed outputs, missing/invalid evidence. May route to a targeted recheck with a strict retry budget. Preserve warnings and record failure reasons.
8. **Supervisor / Router** — applies documented routing policy and chooses whether to run the CF agent, request a bounded recheck, escalate unexpected failures, or send to a human-review checkpoint.
9. **Synthesis Agent** — produces a structured, strictly evidence-based audit synopsis with citations/identifiers of evidence objects; optionally an LLM can **paraphrase** validated evidence, but must never introduce factual numbers or change statuses. Implement deterministic narrative by default.
10. **Human Review Gate** — LangGraph `interrupt()` with checkpointer and unique `thread_id`. The initial run must pause with `REVIEW_REQUIRED`, pending an actual response. A response records *review of research findings only*, not a credit decision or legal certification. Implement at least `acknowledge`, `request_changes`/`escalate` with explicit schema and evidence. Never synthesize a review event.

Flow outline:

```
START -> validate_input -> supervisor -> score -> shap -> supervisor
                                           |
                                           +-- if predicted bad --> counterfactual --> verifier
                                           +-- if predicted good --------------------> verifier
verifier --> bounded targeted recheck OR aggregate_fairness -> regulatory_evidence
        -> synthesis -> human_review_interrupt -> END
```

The final graph may use finer-grained nodes to make the routes explicit. Avoid cycles without a hard bound. Do not run all 200 SHAP cases or full DiCE benchmark for every single-case request unless required by an existing trusted audit verification path; reuse verifiably matching aggregate reports or recompute responsibly.

## 3. Shared state and contracts

Use `TypedDict` and/or Pydantic for graph inputs and outputs. Include at minimum:

- `schema_version`, `run_id`, `thread_id`, `source_row_id`, `workflow_status`
- artifact/dataset/policy hashes or trusted references
- `scoring_result` with explicit bad-credit probability, classification and threshold
- `explanation_result` with additivity residual, explanatory units and top features
- `counterfactual_status`, accepted validated candidate IDs/count, explicit search limitations
- `fairness_context` as **aggregate population statistics** and methodology/uncertainty notes
- `regulatory_findings` with original control IDs and unchanged statuses
- `verification_findings`, `warnings`, `errors`, `retry_counts`, `route_trace`
- `human_review_status` (`PENDING` / `ACKNOWLEDGED` / `ESCALATED` etc.); only user-provided reviewer evidence for completed review

Minimize persisted state: store only approved feature identifiers, aggregate numeric results, hashes and evidence paths/identifiers. Avoid raw protected values and unnecessary full applicant records in logs, exported JSON or checkpoints. Outputs are JSON-serializable and self-describing. Design node returns as state updates; do not mutate global singletons or reuse stale state between distinct thread IDs.

## 4. Control logic and evidence validity

- **Validating explanations:** SHAP reconstruction error for class-1 log-odds and probability must meet the previously established absolute `1e-6` tolerance; validate group sums and source-row alignment.
- **Counterfactual validation:** class flip to 0 with `P(bad) < 0.5`, the two configurable features only (`credit_amount`, `duration`), no increase in amount, training support for duration, and all constraints from original policy. If none found, keep `NO_VALID_CANDIDATE` with limited-search disclaimer. No inferred economic feasibility.
- **Fairness:** retain positive-class meaning `bad_credit == 1`, the correct group denominators and sample-size/CI warnings. The 0.166667 age good-selection gap is descriptive only. Never conclude group discrimination or individual fairness from this diagnostic.
- **Regulatory:** retain unassessed/comparative-law status. `AUD-006` must remain `REVIEW_REQUIRED` before any genuinely captured review event; even after acknowledgement, do not reclassify legal applicability or assert automated-loan-decision compliance.
- **Integrity:** mismatch of artifact hash, source-row ID, score, feature schema or report version should fail closed with an explicit machine-readable error/review status; do not quietly regenerate 'supportive' evidence without recording what changed.
- **Retry budget:** maximum 1–2 targeted verification retries per failure category, configurable and covered by tests. Avoid rerunning expensive DiCE without evidence it can help. Report exhausted retries.

## 5. Human-review pause, persistence and resume

- Use `InMemorySaver` in unit tests; for a CLI that must resume after a separate process invocation, use SQLite-based LangGraph checkpointing (if compatible with the installed pinned version), stored under a gitignored local path. Consult official LangGraph docs and pin dependencies. If durable SQLite is infeasible, explicitly document the limitation and do not imply persistence across process restarts.
- Every execution must supply a unique `thread_id` when starting; resume requires the same existing thread ID and validated reviewer payload.
- Call `interrupt()` with a minimal JSON-serializable summary and requested reviewer action. No non-idempotent external writes before the interrupt. Avoid swallowing interrupt exceptions.
- Resume with `Command(resume=...)` and typed validation of the reviewer response; timestamp, reviewer ID in demo-safe form and review decision may be recorded only from actual input. `ACKNOWLEDGED` indicates a person examined the *research report*, not approval of a loan or a legal compliance certification.
- Demonstrate both pending and resumed flows in automated tests and a CLI smoke test. Do not build a web UI in this phase.

## 6. Optional language model integration

If simple and feasible, create a feature-flagged `NarrativeProvider` protocol with deterministic default and an optional LLM implementation. The default must run without a token, API key or internet. LLM output must pass schema/number/status verification against the authoritative structured evidence; invalid narratives are discarded in favor of deterministic output. No model is allowed to decide regulatory `PASS`, perform loan approvals, or override the verifier.

Do not add a local 7B+ model requirement. Avoid turning Phase 5 into a general chatbot.

## 7. Suggested code additions (adapt to actual conventions)

```
src/creditaudit/agents/
    __init__.py
    state.py              # Typed schemas, status enums, versioned contracts
    tools.py              # Adapters over already-validated phase modules
    nodes.py              # Specialized agent node functions
    routing.py            # Supervisor logic, conditional edges, retry guards
    graph.py              # StateGraph construction + checkpoint injection
    review.py             # Interrupt / reviewer payload validation
    reports.py            # Structured synthesis, redaction and export
    cli.py                # Run, inspect pending, resume (no UI)
tests/
    test_agent_tools.py
    test_agent_graph.py
    test_agent_review.py
    test_agent_integration.py
docs/
    PHASE_05_AGENTIC_WORKFLOW.md
```

Prefer dependency injection for loading preexisting pipeline/data and for DiCE calls; allow fast synthetic fixtures to test every route. Create a separate `agent` optional dependency extra and `creditaudit-agent` entry point if that matches project conventions. Use bounded CPU-friendly operations. Respect existing `UV_CACHE_DIR` and `MPLCONFIGDIR` configuration requirements.

## 8. CLI contract

Add a **documented** Phase 5 CLI supporting at least these actions (exact syntax is flexible but must be shown in README):

- `run`: start a research-case workflow from an official holdout source-row ID, with explicit trusted-model flag, configured output directory and durable checkpoint location if supported.
- `inspect`: show a pending workflow and sanitized reason/status by thread ID.
- `resume`: accept a deliberate human review response and continue that **same** thread. Never auto-generate a reviewer identity or consent.

Write versioned artifacts under `artifacts/agentic/<run_id>/`, e.g. `audit_result.json`, `trace.json` or equivalent. Only use sanitized/aggregate data in public/shareable reports. Include source hashes, tool versions, agent action outcomes, route history and pending/resumed status. Keep time-dependent and runtime fields separate from stable scientific payloads; compare reproducibility on stable portions rather than forcing timestamp equality.

## 9. Required tests and scenarios

Unit and integration tests must include:

1. Valid public holdout record: exact preserved Phase 1 prediction and Phase 2 SHAP reconstruction.
2. Predicted-bad case with accepted counterfactual: exact validated candidate replays and constraints.
3. Predicted-bad case with zero accepted counterfactual: graceful `NO_VALID_CANDIDATE` and no false success.
4. Predicted-good case: counterfactual branch skipped/`NOT_APPLICABLE`.
5. Corrupted, stale, missing or mismatched model/report hashes: fail-closed/review, no fabricated output.
6. Agent-specific exception and verifier-requested rerun: bounded retry, appropriate event trace; exhausted retries terminate cleanly.
7. Fairness statistics are correctly labeled **aggregate** and age/sex audit attributes never enter model scoring.
8. Regulatory statuses stay unchanged without new actual evidence; missing human review remains pending.
9. Initial run halts at human-review interrupt; resume with validated real test input resumes same thread; malformed/unauthorized/replayed actions are rejected. Test both acknowledgement and escalation paths.
10. Distinct thread IDs do not contaminate shared state; no leakage of protected values or unneeded raw data into artifacts/checkpoints.
11. Deterministic seed handling, provenance and stable JSON payloads; baseline and all Phase 1–4 artifacts remain SHA-256 unchanged.
12. No paid API, live LLM call, FastAPI or Streamlit needed for full tests; optional narrative provider is mocked.

Do not assert a fixed total test count in advance; report the actual new and cumulative totals after running.

## 10. Real-data demonstration and academic measurements

Run at least:

- **One pred-bad real holdout case** (use source row 289 if verified as eligible and compatible with existing Phase 3 example), capturing scoring, explainability, CF generation/verification, aggregate fairness context, regulatory findings and the human-review **pending** state.
- **One pred-good real holdout case** (verify its membership/score first), showing that the CF branch is skipped.
- **One actual explicit demo resume action** (performed by the developer/test user, clearly labeled *academic review acknowledgement*, not a bank decision).
- A second execution with the same inputs and random seeds using new run/thread IDs to compare scientific outputs while allowing runtime/timestamp differences.

Measure tool-level runtimes, graph step count, route paths, retry count, and integrity failures (if any). Do not report Phase 3's `7/10` coverage as population-level coverage; do not silently rerun all 49 predicted-bad cases.

## 11. Acceptance criteria and stopping condition

Before declaring Phase 5 complete:

- All old and new `pytest` tests pass; Ruff passes; lock validation and dependency compatibility pass.
- Trained baseline and all prior artifacts hash-identical pre/post.
- Demonstrated conditional branching, an independent verifier with bounded feedback, checkpointed interruption/resume, source-backed reports and no unsupported claims.
- One real end-to-end research-case workflow completes or pauses for human review as designed; one other case follows a different conditional path.
- The report distinguishes **operational audit checks**, **fairness diagnostics**, **legal applicability**, and **human-review status**.
- README and `docs/PHASE_05_AGENTIC_WORKFLOW.md` explain graph, state, functions, commands, reproducibility, limitations and what is (and is not) agentic.
- Do **not** implement Phase 6 FastAPI, Streamlit, authorization portal, bulk real-customer uploads, or production deployment.

**Finish by reporting:** changed files; architecture and routing; tests and warnings; actual two-case demonstration; pause/resume result; sample sanitized report; artifact hashes; unresolved limitations and suggested Phase 6 scope. Then stop for review.

## Official API references

- LangGraph Python Graph API: https://docs.langchain.com/oss/python/langgraph/graph-api
- Interrupts / Command resume: https://docs.langchain.com/oss/python/langgraph/interrupts
- Checkpointers/persistence: https://docs.langchain.com/oss/python/langgraph/checkpointers
- LangGraph testing: https://docs.langchain.com/oss/python/langgraph/test
