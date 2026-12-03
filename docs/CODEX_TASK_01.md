# Codex Task 01 — Verify and strengthen the Phase 1 baseline

You are working inside the CreditAudit AI repository. Read AGENTS.md, README.md,
docs/PROJECT_SCOPE.md and the src/creditaudit modules before changing anything.

Goal: make Phase 1 reproducibly run end-to-end on the official UCI *original symbolic*
German Credit dataset, and strengthen correctness without implementing later phases.

Steps:
1. Inspect the Python/uv environment and run `uv sync --extra dev`.
2. Obtain `data/raw/german.data` with `uv run python scripts/download_data.py`.
   If the download fails, report the exact error and suggest the official UCI manual route;
   do not silently substitute synthetic data or `german.data-numeric`.
3. Run `uv run pytest -q` and `uv run ruff check .`; fix any failures in scope.
4. Run `uv run creditaudit-train --data data/raw/german.data --out artifacts`.
5. Confirm that source labels map 1=good -> 0 and 2=bad -> 1,
   that the test split is untouched until final evaluation, and that preprocessing
   is fit inside the CV folds. Verify age/personal_status_sex are not model features.
6. Inspect metrics.json and metadata.json. Report actual numbers with source, sample
   sizes and held-out qualification. Explain ROC-AUC, recall_bad and Brier briefly.
7. If useful, add tests for distribution, source schema, or stable predictions;
   keep modifications small and do not fabricate benchmark or compliance results.
8. Summarize modified files, commands/results, known limitations, and propose the
   single next phase (SHAP explanations). Do not implement SHAP yet.

Keep the project strictly research-only; no approval/denial API and no handling of
real private applicant information. Never commit secrets, raw data or .joblib files.
