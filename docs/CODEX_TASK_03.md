# CODEX TASK 03 — Constrained Counterfactual Explainability (DiCE)

**Project:** CreditAudit AI — Hybrid Multi-Agent Credit Risk Audit System  
**Phase:** 3 of 7  
**Scope:** Add *validated, constrained counterfactual explanations* for the unchanged Phase 1 credit-risk model. **Do not implement fairness agents, regulatory agents, LangGraph, FastAPI, Streamlit, or model retraining.**

## 0. Read first / source of truth

Before writing code, inspect:

- `AGENTS.md`
- `README.md`
- `docs/PROJECT_SCOPE.md`
- `docs/PHASE_02_EXPLAINABILITY.md`
- `src/creditaudit/data.py`
- `src/creditaudit/model.py`
- `src/creditaudit/train.py`
- `src/creditaudit/explain.py`
- existing tests and `pyproject.toml`

The operator reports that Phase 1 and 2 passed all checks: the class-1 (bad-credit) logistic-regression pipeline is unchanged, SHAP explanations are measured in class-1 log-odds, and 200 holdout explanations passed additivity validation. **Verify these facts using the local repository; do not assume the preceding report is sufficient evidence.** Respect existing project conventions and filenames if they differ from this document.

## 1. Technical objective

For a holdout applicant whose **model prediction** is class `1` (bad credit), generate alternative raw feature records that the *same serialized, trusted scikit-learn pipeline* predicts as class `0` (good credit), under explicit constraints. Use the **original raw 18 scoring features**; do not directly optimize the 56 preprocessed one-hot features. A candidate is accepted only after independent checks against the original pipeline and the constraint policy.

The goal is to study model decision changes, not to propose real loan approvals, estimate causal effects, or offer financial advice. Be explicit that a mathematically valid counterfactual does not automatically establish financial feasibility or an actionable plan.

## 2. Core invariants (must not break)

1. Preserve `artifacts/baseline_logreg.joblib`, `artifacts/metrics.json`, `artifacts/metadata.json` byte-for-byte. Record their before/after SHA-256 digests.
2. Preserve the Phase 2 explanation implementation and artifacts; no refit and no modification of SHAP semantics.
3. Keep labels exactly `0 = good credit`, `1 = bad credit`; target **class 0** only for applicants whose predicted class is `1`. Do not use ground-truth labels to choose desired class.
4. Reconstruct and verify the original stratified, seeded split using the project's established mechanism. Fit nothing on the 200-row holdout. Use **training rows only** for DiCE's reference data, categorical levels, observed integer terms, and range estimates. Avoid duplicate, inconsistent split logic.
5. Preserve 18 scoring features and their original symbolic categorical encodings. Age and `personal_status_sex` remain excluded from both generation and reports.
6. Never load an untrusted serialized `joblib` file. Reuse the existing explicit `--trust-model` convention and provenance safeguards. Don't accept arbitrary model paths without the same trust controls.
7. Reproducibility: use fixed seeds, deterministic row ordering, versioned policy/metadata, and no global mutable random state when practical. Record any source of nondeterminism.
8. Preserve original source-row identifiers in the outputs. Validate that any requested row is in the **holdout**, never in the training split.

## 3. Dependencies and implementation choices

- Add `dice-ml` as an optional, locked dependency group `counterfactual` (same packaging style as Phase 2's `explain` optional group).
- Use `dice_ml.Data` with a training-only dataframe containing the **raw scoring columns + binary outcome**, `continuous_features` taken from the actual project schema, and `outcome_name` mapped to the existing label column. Use `dice_ml.Model(model=<trusted fitted pipeline>, backend="sklearn")` and `dice_ml.Dice(..., method="random")` as the initial implementation.
- Use `generate_counterfactuals(..., total_CFs=..., desired_class=0, features_to_vary=..., permitted_range=..., random_seed=...)` as supported by the installed DiCE version. Check the real API before implementation; do not assume all options behave identically across methods.
- DiCE should see inputs in the same raw-column order and categorical format as the serialized pipeline expects. Verify outputs against the original pipeline, not against a recreated model or DiCE's internal approximations.
- Start with bounded CPU-friendly generation for 5–10 predicted-bad holdout rows. Do **not** run a large benchmark by default.
- `random` is required. `genetic` is optional only if easy to test reliably; do not add complexity before acceptance criteria pass.

## 4. Constraints: explicit conservative MVP policy

Implement the policy as a typed, versioned configuration module, e.g. `src/creditaudit/constraints.py`, not as hidden values embedded in the generator. All columns other than those explicitly whitelisted must remain unchanged.

**Default allowed changes:**

- `credit_amount`: integer-valued, strictly positive, **must not increase**, within observed training bounds and any tighter explicitly documented policy bounds.
- `duration`: integer-valued, must be one of the **observed training-set durations**, within observed training bounds; can increase or decrease under the exploratory policy. Record that changing duration without recomputing installment-related features does *not* prove economic consistency.

**Default frozen:** `credit_history`, `checking_status`, `savings`, `purpose`, `employment`, `installment_rate`, and **all remaining scoring features**. Also exclude the two non-scoring protected variables entirely.

The generator may use DiCE's `features_to_vary` and `permitted_range` to limit its search, but **the independent validator** must check all constraints again, including directional rules, integer representation, membership in permitted duration values, category validity, and equality of frozen features. If the installed DiCE version cannot enforce a rule directly, apply it through filtering/rejection after generation; never silently weaken the rule.

Possible outcome: **NO_VALID_CANDIDATE_FOUND**. This must be handled as a legitimate, non-crashing result and must not be misrepresented as proof that no such candidate exists.

## 5. Independent candidate validation

Create small, testable functions whose inputs/outputs can be unit-tested without invoking DiCE. For every proposed candidate:

- Verify precisely the expected 18 scoring fields, in the model's expected order; fail closed for missing/extra fields.
- Verify values satisfy input schema (including original symbolic categories, finite numeric values, integer numeric semantics where applicable).
- Verify frozen features match the query exactly; no changes to excluded protected fields or hidden columns.
- Verify `credit_amount` is positive, integer, within bounds, and `candidate <= original`.
- Verify `duration` belongs to allowed observed training duration values and within bounds.
- Verify candidate is not identical to the query.
- Rerun the **original serialized fitted pipeline**: `predict(candidate) == 0` and `predict_proba(candidate)[class_1_index] < 0.5`. Derive `class_1_index` from `classes_` explicitly; do not hardcode probability-column positions. Use the model's already established decision threshold (0.5) and report it.
- Record `p_bad_before`, `p_bad_after`, `delta_p_bad`, changed original fields, rejection reasons, and whether constraints passed. Label model class flips as **prediction flips**, not loan approvals.
- Keep counterfactual status distinct from human-adjudicated real-world *actionability*.

If a proposed candidate fails, reject and report why. Try the configured finite search budget, then report no validated candidate found if nothing acceptable remains. Never fabricate successful results.

## 6. Reports and CLI

Implement `src/creditaudit/counterfactual.py` (or a small cohesive module set) and a new CLI entrypoint `creditaudit-counterfactual` (or consistent existing CLI naming).

Example invocation after checking actual CLI conventions:

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra explain --extra counterfactual
uv run --extra dev --extra explain --extra counterfactual pytest -q
uv run --extra dev --extra explain --extra counterfactual ruff check .
uv run --extra counterfactual creditaudit-counterfactual --trust-model --max-cases 10 --total-cfs 3 --seed 42
```

CLI design requirements:

- Default target: up to 10 **holdout rows predicted as class 1** using stable deterministic selection. Optionally accept a specific source-row ID but reject IDs not in holdout.
- Safe bounded defaults: total requested CFs per case <= 3, finite search budget, and clear warnings if computation is expensive.
- Noninteractive; no automatic network access once the official dataset is present.
- Output at least `artifacts/counterfactual/report.json` and a readable summary table (CSV or Markdown); optional before/after comparison plot is useful but not necessary.
- Reports must include dataset hash, baseline hashes, training/holdout indices or provenance, policy version, DiCE version, seed, selected query IDs, original class-1 probabilities, candidate class-1 probabilities, changed fields, status, validation findings, and generator runtime. No raw sensitive variables.
- Case statuses: `SUCCESS`, `NO_VALID_CANDIDATE_FOUND`, `ALREADY_TARGET`, `INVALID_INPUT`, `GENERATION_ERROR`. Distinguish 'no valid candidate' from runtime errors. Include candidate-specific rejection explanations.
- Write outputs atomically when possible; output directories and reports must not overwrite Phase 1/2 artifacts.
- Do not label original dataset's credit amount as MAD or EUR; retain the dataset's original amount scale/units with clear caveats.

## 7. Research measurements (only real measured values)

For the subset of eligible cases, compute:

- Total selected cases, eligible (predicted bad) cases, successful cases, and **per-query counterfactual coverage**.
- Number of proposed/validated/rejected candidates and rejection reason counts.
- Prediction flip rate among candidates independently validated (or give numerator/denominator explicitly).
- Mean and median **number of changed original features** (L0 sparsity) for valid candidates.
- Mean absolute class-1 probability reduction among valid candidates (a model-output difference, not causal risk reduction).
- Optional normalized L1 proximity on changed numeric features using training-only ranges; describe formula precisely.
- Runtime per query and aggregate; record failed/no-solution cases separately from successes.

If there are too few/no valid candidates, return `null` or "not applicable" for undefined averages, never manufactured zeros or claims of success.

## 8. Tests and acceptance gates

Add `tests/test_counterfactual.py` (and tests for constraints as warranted), mostly with small synthetic fixtures. Required tests:

1. Feature schema/type validation, original categorical encoding, and class-0/class-1 mapping.
2. Reject a changed frozen field, even when the model flips.
3. Reject `credit_amount` increases, negatives, decimals, and out-of-training-range amounts.
4. Reject a `duration` outside the permitted observed values or a noninteger duration.
5. Reject candidates that satisfy constraints but do not actually flip prediction using the original pipeline.
6. Reject missing/extra columns, malformed values, NaN/inf, and protected-field inclusion.
7. Accept a hand-constructed valid candidate when a test stub/model makes the flip certain.
8. Handle `NO_VALID_CANDIDATE_FOUND` and `ALREADY_TARGET` without crashing.
9. Verify deterministic case selection and report order for fixed seed; output schema remains stable.
10. Verify generation doesn't refit the model, mutate baseline files, or use holdout values to populate DiCE's training reference data.
11. Verify class-1 probability retrieval does not assume a column index.
12. Optional slow smoke test with the real data: choose 1–3 eligible holdout cases and ensure CLI and result schema work whether or not a candidate is found.

Run the complete old + new test suite, Ruff, and the real-data bounded CLI. Record actual outcomes. Keep any integration test isolated from external network access.

## 9. Documentation to add

Create `docs/PHASE_03_COUNTERFACTUALS.md` describing:

- Counterfactual definition and distinction from SHAP and causal interventions;
- why target class is `0` and query selection uses **predicted** class `1`;
- the exact policy with justifications and limitations;
- DiCE method and parameters;
- training-only reference data and split provenance;
- independent validation protocol;
- how to reproduce, report schema, error/no-solution semantics;
- metrics with formulas and denominators;
- limitations of historical German Credit and why this is **not a loan-approval tool**;
- Phase 4 handoff: fairness & regulatory audit, not implemented here.

Update `README.md` usage and optional dependencies. Update `uv.lock` and add a lockfile consistency check. Preserve `.gitignore` policies for data, serialized models and derived reports.

## 10. Scope exclusions (strict)

No SHAP replacement, no model retraining/calibration, no additional model, no sensitive-feature inclusion, no fairness/discrimination claims, no regulatory compliance certification, no LangGraph agent simulation, no LLM-generated financial explanations, no dashboard, and no deployment. Those belong to later phases.

## 11. Completion report Codex must return

1. Exact files created/modified.
2. Tests and Ruff commands + actual outputs.
3. Baseline and Phase 2 artifact hash verification.
4. Version-locked DiCE API and actual generator settings.
5. Real-data number of eligible holdout cases checked; attempted cases; successes; no-solution cases.
6. At least one genuine validated example *if one was found*, with raw original fields changed and before/after **model** probabilities. If none, report truthfully and diagnose constraints/search limits.
7. Independent validation failures/reasons, metric definitions, and actual metric values.
8. Technical limitations and whether Phase 3 is ready for Phase 4.

**Success criterion:** an independently tested, reproducible counterfactual **audit** tool that never presents an invalid or unverified DiCE suggestion as a valid scenario and never modifies the Phase 1/2 baselines.

## Official background documentation

- DiCE documentation: https://interpret.ml/DiCE/
- DiCE scikit-learn introductory example: https://interpret.ml/DiCE/notebooks/DiCE_getting_started.html
- DiCE model-agnostic counterfactuals & range restrictions: https://interpret.ml/DiCE/notebooks/DiCE_model_agnostic_CFs.html
- DiCE API reference: https://interpret.ml/DiCE/dice_ml.explainer_interfaces.html
