# Codex repository instructions — CreditAudit AI

## Mission
Build a research-grade **hybrid multi-agent credit-risk audit** prototype, not an automated loan decision platform. Work incrementally, with tests and reliable provenance. Academic context: Master AI.

## Development workflow
- Use Python 3.12, `uv`, type hints, Pydantic where relevant, pytest, Ruff.
- Small, reviewable modifications. Read README and affected files before editing.
- At the start of each task, state implementation plan and impacted files; do not change unrelated files.
- Run `uv run --extra dev pytest -q` and `uv run --extra dev ruff check .` when possible; report exact results, any skipped checks and errors.
- Preserve reproducibility: fixed seeds, stratified train/test split, preprocessing fit only on training folds.
- Never fabricate benchmark results, citations, laws, SHAP values, counterfactuals, or fairness outcomes.
- No production bank integrations, no auto approve/deny. Keep human review and educational disclaimers.
- Avoid collecting/committing sensitive applicant data or secrets. Ignore raw datasets and model artifacts in Git.
- Treat `joblib.load`/pickle as unsafe for untrusted files.
- Baseline: target `bad_credit` = 1 (original label 2); good = 0 (original label 1).
- Baseline scoring excludes age and personal-status/sex; consider proxy bias and data limitations.
- Do not feed test-set labels into model selection, validation, or counterfactual generation.

## Roadmap (do not implement later phases unless task requests it)
1. Dataset + baseline model + metrics + tests (current)
2. SHAP model explanations, with independent validation
3. DiCE counterfactuals with mutable-feature constraints and validity checks
4. Fairlearn group audits and versioned regulatory evidence (not legal certification)
5. LangGraph stateful agent orchestration and feedback loops
6. FastAPI, Streamlit, human review and PDF report
7. Experimental comparison, deployment, docs
