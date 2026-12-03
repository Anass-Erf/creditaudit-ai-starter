# CODEX_TASK_07 — CreditAudit AI: Scientific Evaluation, Local Packaging & Academic Delivery

## Context and constraints

Phases 1–6 have been completed according to the supplied Codex implementation report. Phase 6 reported 167 passing tests (139 existing, 18 API/security, 10 UI/client), zero skipped tests, Ruff passing, and 25 original dataset/artifact/report/checkpoint files unchanged. Demonstration records: source row 289 has P(bad)=0.5939821483 and three validated counterfactuals; source row 30 has P(bad)=0.2362629772 and correctly skips counterfactual generation. These are *reported* results, not permission to assume current workspace state. Inspect actual repository files and recompute baselines before changing anything.

This project is an academic, research-only decision-support audit prototype. No actual loan approval or legal/fairness certification. Frozen model and classification threshold 0.5, dataset schema, split seed 42, and all scientific calculations from Phases 1–6 must remain unchanged. No retraining, no post-hoc tuning on the holdout, no changing old report contents, no artificial review approvals, and no unreviewed changes to the graph's scientific behavior.

Implement Phase 7 as **three strictly sequential checkpoints**. Complete and verify 7A before 7B; complete and verify 7B before 7C. If Docker is unavailable, finish 7A and documentation and report packaging as **NOT_TESTED**; never invent a successful container run. Stop after Phase 7 and report actual verification results.

## Checkpoint 7A — Reproducible experimental evaluation

1. Read `AGENTS.md`, `README.md`, `docs/PROJECT_SCOPE.md`, all `docs/PHASE_0*_*.md`, `docs/REGULATORY_SOURCES.md`, and relevant existing API/graph source. Determine actual CLI/API entrypoints and data locations rather than guessing.
2. Create `src/creditaudit/experiments/` (or use a simpler structure justified by the existing code) containing a non-invasive evaluation harness. Use the **unchanged** fitted model, dataset and saved provenance; collect fresh outputs separately under `artifacts/experiments/`, protected by `.gitignore` where appropriate. Make configurations versioned and saved in each report.
3. Define two clear experimental systems:
   - **Direct-tool baseline:** the existing scoring/SHAP/DiCE/audit modules invoked directly with all normal independent constraint and prediction validation that already belongs to the scientific modules. Do *not* deliberately weaken their safety to make the agent graph look better.
   - **Agentic workflow:** the existing LangGraph system with supervisor routing, independent evidence replay, bounded rechecks, checkpoints and review interrupts.
   The same source rows, model, policy and seeds must be used. Explain which controls are inherent to scientific tools and which extra controls are added by orchestration; no unsupported causal claims.
4. Measure, when supported by real executions: numerical consistency of scoring and SHAP; candidate validity, prediction flips, policy compliance and query coverage; routing correctness for predicted-good and predicted-bad; verification/retry/interrupt paths; structured audit evidence completeness; runtime distributions and overhead. Distinguish generator-only time, whole-workflow time and process startup. Use `time.perf_counter` for elapsed time; runtime observations are not deterministic and must never be included in byte-identical scientific-payload assertions.
5. For counterfactual coverage, report exact denominators and selection method: 49 predicted-bad eligible holdout records existed in the prior reported run, while the previous bounded experiment attempted 10. If computationally feasible, evaluate all eligible holdout cases with clearly fixed budget and seed; otherwise explicitly call the evaluation a bounded sample. Separate **no result found** from **infeasible** and from **execution failure**.
6. Evaluate all 200 holdout SHAP reconstructions if feasible, but **do not change the model, threshold or SHAP background**. Keep validation tolerances documented. Do not interpret SHAP additivity as fairness, causal validity or correctness.
7. Report fairness findings from the existing Phase 4 audit as descriptive *context only*. If including confidence intervals, retain the original subgroup counts, bootstrap assumptions and limitations. Do not present an age-group selection gap as a discrimination finding; do not evaluate individual fairness from population-level metrics.
8. Add tests for reproducibility of scientific payloads, exact metric denominators, error outcomes, checkpoint non-mutation from read-only benchmarks, equal source-row selection across comparators, and no destructive writes to existing artifacts. Prefer fresh temporary workspaces for integration tests.
9. Produce `artifacts/experiments/summary.json` plus a machine-readable per-case CSV/JSONL, and `docs/PHASE_07_EXPERIMENTS.md` describing hypotheses, protocol, measured results, limitations and validity threats. Make sure accepted candidates are independently replayed.

### Suggested evaluation questions

- Does the orchestrated workflow preserve the direct-tool numerical results?
- Which additional integrity, routing, audit-trail and review controls are demonstrable in the agentic workflow?
- What is the measured latency/runtime overhead of orchestration, with a fair same-environment comparison?
- For how many eligible predicted-bad cases can the bounded constrained search find at least one valid counterfactual?
- What failure classes require a review or halt instead of being quietly classified as success?

Never claim the agent system improves credit-risk ROC-AUC, that all counterfactuals are economically actionable, that regulatory applicability is resolved, or that academic reviewer aliases establish real-world identity.

## Checkpoint 7B — Local-only Docker packaging and security review

1. Inspect actual command entrypoints and existing Streamlit configuration. Add a minimal `Dockerfile` (or separate backend/frontend Dockerfiles if necessary), `.dockerignore`, and `compose.yaml`. Pin dependency installation to `uv.lock`; prefer a reproducible Python 3.12 base. Avoid installing unnecessary developer dependencies in runtime images.
2. Compose architecture: FastAPI backend on a private service network and Streamlit frontend, with a documented browser port published on **127.0.0.1 only** by default. Streamlit must call FastAPI via the internal Compose hostname. Add a backend healthcheck and condition Streamlit startup on service health where supported. Never default to a publicly accessible endpoint.
3. Protect SQLite checkpoints and reviewer records with a persistent writable local volume. Document concurrency limitations and file ownership. **Do not copy** sensitive reports, datasets, original checkpoint databases, local `.env`, `.git`, cache directories or developer credentials into container build layers or image; if run-time access to the public dataset and frozen model is needed, provide a minimal, explicit local mount or documented initialization mechanism. Avoid mutating original research artifacts.
4. Credentials: use explicit environment configuration with strong failure behavior if missing/weak. Never hardcode demo secrets or return credentials in responses/logs. Maintain server-owned role checks and digest-based review validation. Confirm the UI does not expose raw protected attributes or arbitrary server file paths through report downloads.
5. Apply local checkpoint deserialization hardening compatible with the installed LangGraph SQLite checkpointer. Review the current `LANGGRAPH_STRICT_MSGPACK` security guidance before setting it and verify integration tests still pass. Record residual limitations: local-demo auth, no identity provider, no automated retention/backups, no production authorization review, no cryptographic evidence of training history.
6. Test `docker compose config`, clean-image build, backend health, Streamlit health, authorized workflow, forbidden viewer action, stale/replayed review conflict, restart persistence, localhost bind, and `docker compose down` **without deleting persisted volumes**. Test non-privileged service processes where feasible. If Docker is unavailable in the environment, mark every unperformed item **NOT_TESTED** and provide reproducible commands rather than fake output.
7. Add `docs/PHASE_07_LOCAL_DEPLOYMENT.md` with prerequisites, local-only startup/shutdown, security warnings, troubleshooting, backup/restore test procedure and exact tested commands.

## Checkpoint 7C — Academic research and presentation package

1. Create `docs/FINAL_RESEARCH_REPORT.md` containing: French title and abstract + English abstract, problem statement, research questions, contributions, dataset/split/model details, agent roles and routing, XAI mathematical validation, counterfactual policy/limitations, population fairness evaluation, regulatory evidence framework, reviewer interrupt process, reproducibility protocol, experimental comparison, result tables, threat-to-validity discussion, conclusions, and future work. Separate sourced facts from project measurements; cite primary sources from the repo's source register and confirm exact references where possible.
2. Create `docs/DEFENSE_PRESENTATION_OUTLINE.md` with 12–15 slide headings, recommended figures/screenshots to capture from the *actual running UI*, a 10–15 minute demo script, and 10–15 potential examiner questions with concise scientific answers. Do not fabricate screenshots; mark capture placeholders if not produced by a functioning local run.
3. Create `docs/REPRODUCIBILITY_CHECKLIST.md`: environment versions, locked dependencies, dataset integrity, model/report hashes, fresh evaluation commands, local-start commands, expected invariants, model limitations, human-review provenance warning and public-repo hygiene.
4. Update `README.md` with architecture diagram in Mermaid, **actual tested** startup commands, features, methodology, reproducibility, limitations, security note and images only if generated from the app. Use a demo-only disclaimer prominent enough for evaluators to notice.
5. Ensure no private credentials, personally identifying dataset data, uncontrolled logs, large trained artifacts, environment files, local database or internal reports leak into Git commits. Preserve existing `.gitignore` rules and check `git status` if repository metadata exists; if absent, say so.

## Final acceptance gates and report

- All previous unit/integration tests and new Phase 7 tests pass; Ruff passes; lockfile is consistent; no silently skipped tests.
- Existing frozen baseline metrics and classifier outputs remain unchanged on the known cases, including rows 289 and 30.
- Existing 25 captured original files and Phase 5/6 evidence digests remain unchanged where they exist. Record before/after SHA-256 and scope of the comparison; do not assert files exist without checking.
- Experimental tables match raw per-case evidence, with reproducible random choices and precise denominators. Runtime values documented separately with hardware/context.
- Review status and regulatory statuses remain distinct from academic acknowledgement. Do not mark a human as authenticated from a local reviewer alias or an automated test identity.
- Final answer must contain three distinct checkpoint outcomes (7A, 7B, 7C), actual tests and execution traces, changed files, observed performance results, Docker validation or explicit NOT_TESTED, data integrity results, and remaining limitations. Stop before any cloud/public/production deployment.

## Helpful primary documentation (verify applicability against installed versions)

- Docker Compose startup health: https://docs.docker.com/compose/how-tos/startup-order/
- Streamlit Docker deployment: https://docs.streamlit.io/deploy/tutorials/docker
- LangGraph SQLite checkpointer guidance: https://github.com/langchain-ai/langgraph/blob/main/libs/checkpoint-sqlite/README.md
