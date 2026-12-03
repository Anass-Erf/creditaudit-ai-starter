# CreditAudit AI — Phase 2: SHAP explainability with independent validation

## Starting point

Phase 1 has passed its real-data verification: 1,000 official UCI German Credit rows; 800/200 stratified split; class `1` = bad credit; deterministic LogisticRegression pipeline; seven existing tests passing. Baseline held-out ROC-AUC 0.803452, recall for bad risk 0.55. The user's local repository is authoritative; inspect its current files rather than assuming it matches a prior starter ZIP.

Read `AGENTS.md`, `README.md`, `docs/PROJECT_SCOPE.md`, `src/creditaudit/data.py`, `src/creditaudit/model.py`, `src/creditaudit/train.py`, and existing tests before editing.

## Goal

Explain individual and global model predictions using SHAP. Validate every individual explanation numerically against the already fitted sklearn pipeline. Do not retrain or tune the model in this phase.

## Implementation requirements

1. Add `shap` and plotting dependencies explicitly in `pyproject.toml` (prefer an `explain` optional extra), resolve/update the `uv.lock`, and document commands. Respect the current Python 3.12 environment and reproduce installs with `UV_CACHE_DIR=/tmp/creditaudit-uv-cache` if the user cache is inaccessible.
2. Add `src/creditaudit/explain.py` with typed, testable functions for loading a **trusted local** fitted model, selecting reproducible train-only background samples, computing linear SHAP values, validating their reconstruction, mapping transformed features back to original features, and summarizing local/global importance.
3. Reconstruct Phase 1's *exact* train/holdout split using the same seed, target mapping, 80/20 stratification, and column order. Check consistency against the baseline metadata. Never use holdout records to fit preprocessing, form the SHAP background distribution, or adjust the model. A modest fixed-size seeded training background (e.g. 100 training records) is acceptable.
4. Apply the serialized pipeline's fitted `preprocessor` to both training background and cases; pass its fitted `classifier` to `shap.LinearExplainer`. Do not fit a second encoder/scaler, and do not explain raw categorical strings with a linear estimator trained on encoded features. If conversion to dense arrays is needed, restrict it to small, bounded SHAP inputs.
5. Explain the class-1 (bad-credit) *raw log-odds* output. SHAP values are in log-odds, **not percentage points of risk**. Document the distinction and use `scipy.special.expit` only to convert the reconstructed logit into the displayed class-1 probability.
6. For each explained case, numerically assert:
   `base_value + sum(feature_SHAP_values) ≈ classifier.decision_function(transformed_case)`;
   `expit(reconstructed_logit) ≈ full_pipeline.predict_proba(original_case)[:, class_1_index]`.
   Use an explicit absolute tolerance (suggest `1e-6`) and fail visibly if either check fails. Confirm the positive class index from `classes_`; do not assume it silently.
7. Preserve one-hot feature names via `get_feature_names_out()`. Map transformed features back to **all 18 original scoring features** using the fitted transformer configuration (not naive string-prefix splitting, which breaks for underscores). Add a per-row aggregation of grouped SHAP values, preserving the total sum. Define global original-feature importance as mean over cases of absolute *grouped per-row* contribution. Do not imply group attribution is causal.
8. Create a CLI script/entry point (for example `creditaudit-explain`) to explain a small fixed set of holdout rows (default around 10–20) and compute global summary on a bounded holdout subset. Save to a dedicated `artifacts/explain/` directory (gitignored): a schema-documented JSON report, a local waterfall image, and a global bar chart. Optionally include a beeswarm plot if reliable for the installed SHAP version. Make figure generation headless with matplotlib `Agg` backend.
9. The JSON report should include: training-data SHA256 or matching model provenance, model type and versions, chosen background seed/count, explained row indices or stable anonymous IDs, class direction, model probabilities, raw logit, expected/base logit, encoded-feature contributions, grouped original-feature contributions, reconstruction error, plot paths, and clear educational/research disclaimers. Avoid storing unnecessary personal/sensitive attributes.
10. Add automated tests with **synthetic fixtures** for: stable background sampling; SHAP attribution shapes; class direction; logit additivity; probability reconstruction; correct one-hot grouping (especially original feature names containing underscores); aggregate conservation; excluded age/personal_status_sex staying out of scoring explanations; input validation. Tests must not rely on internet or the real downloaded dataset. Add one optional manual real-data smoke test through the CLI.
11. Update README and add `docs/PHASE_02_EXPLAINABILITY.md` describing: why linear SHAP fits LogisticRegression; why values are log-odds; how to interpret a local waterfall plot; correlated-feature and data-distribution caveats; the difference between association, explanation and causation; background choice; and reproducibility.

## Scope boundaries

- Do NOT implement DiCE, counterfactual explanations, Fairlearn, regulatory compliance checks, LangGraph, LLM agents, Streamlit, or FastAPI yet.
- Do NOT alter Phase 1's target mapping, scoring-feature exclusions, train/holdout split, model hyperparameters, 0.5 evaluation threshold, or baseline metric definitions.
- Do NOT interpret a local SHAP contribution as a causal change or claim legal compliance.
- Keep code modular, typed where useful, linted and tested.

## Acceptance criteria

- `uv run --extra dev --extra explain pytest -q` passes all tests.
- `uv run --extra dev --extra explain ruff check .` passes.
- Phase 1 training metrics remain numerically unchanged if rerun.
- Repeated Phase 2 CLI runs with the same seed produce equivalent JSON explanation numbers (timestamps/file paths may differ).
- For every explained case, the reconstructed class-1 logit and probability match the real pipeline output within the documented tolerance.
- Encoded-to-original grouping covers all transformed features exactly once and preserves each row's SHAP total.
- At least one readable local plot and one global plot are saved with documented units and labels.

## Delivery report

When done, return:
1. Files added/modified.
2. Commands executed and precise test/lint results.
3. Example class-1 probability, model logit, SHAP base value, sum of SHAP values, logit reconstruction residual and probability reconstruction residual for 1–2 anonymized holdout cases.
4. Top 5 *original* features by mean absolute grouped SHAP contribution, including units and evaluation sample size.
5. Remaining limitations and whether Phase 2 is ready for Phase 3.

Explain key code and design decisions succinctly; do not make claims that were not validated on the actual project.
