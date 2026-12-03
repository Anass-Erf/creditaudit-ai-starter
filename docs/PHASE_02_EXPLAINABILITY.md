# Phase 2: validated SHAP explanations

This phase explains the saved Phase 1 model. It never refits preprocessing, retrains,
tunes, changes the classification threshold, or writes baseline model/metric files.
Research and human review only; these outputs must not automate lending decisions.

## Reproduce the explanation run

Use Python 3.12 and the existing trusted Phase 1 artifacts:

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra explain
uv run --extra explain creditaudit-explain --trust-model
uv run --extra dev --extra explain pytest -q
uv run --extra dev --extra explain ruff check .
```

The real-data CLI command is the optional manual smoke test; automated tests use
synthetic data and need neither internet access nor the real UCI file. `--trust-model`
acknowledges that the model is a trusted local artifact: joblib/pickle deserialization
can execute code. Schema checks after loading do not make an untrusted pickle safe.

Defaults: `--data data/raw/german.data`, `--model artifacts/baseline_logreg.joblib`,
`--metadata artifacts/metadata.json`, `--out artifacts/explain`,
`--background-count 100`, `--background-seed 42`, `--local-count 20`, and
`--global-count 200`. The local cases are the first 20 of the global cases; all global
cases receive individual reconstruction checks and contributions in the report.
Only the first local case gets a waterfall image. Counts of cases are capped at the
available holdout size; the background count must not exceed the training size.
Require `1 <= local-count <= global-count <= 1000`. Dense transformations are bounded
to 1,000 rows and 1,000,000 cells per input. Outputs are covered by `artifacts/*` in
`.gitignore`; they contain source row indices and contributions, not raw applicant
attributes or labels. Row indices refer to zero-based rows of the hash-matched file;
they are identifiers for reproducibility, not a guarantee of anonymization.

To repeat without overwriting the first explanation outputs:

```bash
uv run --extra explain creditaudit-explain --trust-model --out /tmp/creditaudit-explain-repeat
```

JSON numbers and relative plot filenames should be identical for the same inputs,
versions, seed and counts. Plot bytes need not be portable across plotting versions.

## Method and units

The fitted classifier is binary LogisticRegression with classes `[0, 1]`; the code
explicitly checks this ordering and resolves the probability column for class 1
(bad credit). Logistic regression is linear in the preprocessed inputs **in raw
log-odds space**, so `shap.LinearExplainer` is appropriate. It receives the saved
classifier and inputs transformed by the saved fitted preprocessor, including its
one-hot encoder and scaler. There is no second fitted preprocessing pipeline.

We explicitly use `shap.maskers.Independent` and retain the entire selected background
with `max_samples` equal to its size. For this linear model, each encoded attribution
is its coefficient times the difference between its encoded value and the background
mean. The base value is the background's mean model logit. This deterministic method
uses the independent/interventional SHAP convention; it does not estimate conditional
feature distributions. See the [LinearExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html)
and [Independent masker documentation](https://shap.readthedocs.io/en/latest/generated/shap.maskers.Independent.html).

Every case must pass both checks, using absolute tolerance `1e-6` and zero relative
tolerance. A failure raises an exception before report or plot output:

```text
reconstructed_logit = base_logit + sum(encoded_SHAP)
reconstructed_logit ~= classifier.decision_function(transformed_case)
expit(reconstructed_logit) ~= full_pipeline.predict_proba(original_case)[class_1_index]
```

`expit(z) = 1 / (1 + exp(-z))` converts a reconstructed logit into a displayed
probability. A SHAP value of +0.2 means +0.2 log-odds relative to this background,
not a 20-percentage-point probability increase. The base probability after expit is
not generally the average background probability, because expit is nonlinear.

Encoded names are taken from `get_feature_names_out()`. Mapping uses fitted column
selectors, transformer output order, and one-hot category counts, without splitting
feature names on underscores. Each encoded column belongs to exactly one original
feature. The mapping covers all 18 scoring features and excludes age and
personal-status/sex. Encoded SHAP values are summed within each original feature for
each row, and the row total is checked for conservation. Global importance is:

```text
mean_over_explained_cases(abs(sum_encoded_contributions_for_original_feature))
```

Taking absolute values before grouping would be a different quantity, particularly
when one-hot contributions cancel. Grouped contributions are a summary of encoded
attributions, not a claim to conditional or causal group importance. This mapper is
intentionally restricted to the baseline transformer layout and fails for incompatible
layouts rather than guessing.

## Reading the plots

- `local_waterfall.png`: starts at the expected/base logit and adds signed original-feature
  contributions to reach the case's class-1 model logit. Positive (red) contributions
  increase the model's bad-credit log-odds relative to the background; negative (blue)
  contributions decrease it. All 18 scoring features are displayed, in log-odds units.
- `global_importance.png`: ranks all 18 original features by mean absolute grouped
  contribution across the reported holdout subset. Bar lengths show magnitude, not
  direction, prediction accuracy, fairness, or a causal effect.

Plot generation selects matplotlib's `Agg` backend and works without a display.
`MPLCONFIGDIR` above provides a writable font cache in restricted environments.
SHAP 0.50.0 with matplotlib 3.11.2 emits three upstream pending-deprecation warnings
for color-map setters during tests; these do not affect the numerical checks or plots.

References: [SHAP LinearExplainer](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html)
and [Independent masker](https://shap.readthedocs.io/en/latest/generated/shap.maskers.Independent.html).

## Provenance, split and background

The loader checks dataset SHA-256, row count, scoring feature order, sensitive
exclusions, target mapping and installed scikit-learn version against Phase 1 metadata.
It recreates the exact seed-42 stratified 80/20 split. Labels are used only to reproduce
that existing split; explanation functions receive no labels. The background is a
seeded sample without replacement from training rows alone. Cases are the first rows
in reconstructed holdout order, with no selection based on outcomes or explanation
quality. The background and case indices must be disjoint.

The report records hashes of the dataset, serialized model and baseline metadata,
plus dependency versions. Existing Phase 1 metadata does not contain a model hash or
explicit split indices, so it cannot independently prove which records trained an
arbitrary substituted model. These checks rely on the trusted Phase 1 artifact and
its documented fixed split; they are not a signed provenance system.

## JSON schema (version 1.0)

`report.json` is UTF-8 JSON, with finite numeric values only:

| Field | Meaning |
|---|---|
| `schema_version` | Report format version, `1.0`. |
| `provenance` | Dataset/model/metadata SHA-256, dataset row count, model type, Python and package versions. |
| `split` | Fixed seed, test fraction, stratification, training and holdout counts. |
| `background` | Sample seed, actual count, source row indices, training-only selection method. |
| `class_direction` | Positive label/name and verified probability column. |
| `units`, `method`, `absolute_tolerance` | Log-odds units, explainer convention and numerical acceptance tolerance. |
| `encoded_to_original` | Each transformed feature name mapped to exactly one original scoring feature. |
| `local_case_indices` | Source row indices selected for the small local review set. |
| `cases` | One entry for every global-summary case; includes the local review set. |
| `cases[].source_row_index` | Stable zero-based source-file row index. |
| `cases[].probability_bad`, `model_logit`, `base_logit`, `shap_sum` | Pipeline probability, classifier output, SHAP expected value and total contribution. |
| `cases[].reconstructed_logit`, `reconstructed_probability` | Reconstructed logit and its expit. |
| `cases[].logit_residual`, `probability_residual` | Signed reconstructed-minus-model differences. |
| `cases[].encoded_contributions`, `grouped_contributions` | Feature-name to signed SHAP contribution mappings in log-odds. |
| `global_summary` | Actual sample size, deterministic selection, aggregation definition, descending feature ranking. |
| `validation` | Success flag and maximum absolute residuals over all explained cases. |
| `plots` | PNG paths relative to the directory containing the report. |
| `disclaimer` | Research-only interpretation and non-causality/fairness qualifications. |

## Module responsibilities and validation

`explain.py` keeps artifact loading, split reconstruction, background sampling,
bounded transformation, encoded-feature mapping, SHAP computation, numerical validation,
local/global summarization, plotting and CLI orchestration in separate testable functions.
It depends on Phase 1's schema, pandas/NumPy, scikit-learn/joblib, SHAP, SciPy and matplotlib.
`ExplanationBatch` carries attribution arrays and independently computed residuals.
The CLI writes only the dedicated explanation outputs.

Synthetic tests verify deterministic backgrounds, class direction, SHAP shapes,
the independent linear attribution formula, additivity and probability reconstruction,
underscore-safe grouping, cancellation before global aggregation, excluded features,
invalid inputs/provenance, rejection of corrupted explanations, plot generation,
repeatability, absence of fitting, and preservation of baseline artifact bytes.

## Interpretation limits and next phase

An explanation is an accounting of a fitted model's output. Associations learned from
historical data do not establish causal effects, and changing an input in an attribution
formula does not establish a feasible intervention. Correlated predictors and mutually
exclusive one-hot categories complicate independent masking interpretation. Background
choice changes the baseline and attributions; 100 sampled training rows do not represent
every possible reference population. Global rankings describe the chosen cases only.

The historical German Credit dataset does not represent modern lending populations.
SHAP does not improve discrimination, validate calibration, establish fairness, certify
legal compliance, or prove that a prediction is correct. Sensitive attributes can have
proxies among scoring features. Explanations remain subject to human review.

The next phase is constrained DiCE counterfactuals with independent validity and feasibility
checks. No counterfactual, fairness, orchestration, regulatory or UI functionality is
implemented here.
