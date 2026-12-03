# Phase 3: constrained counterfactual audits

A counterfactual here is an alternative **raw input record** that changes the saved
model's prediction from class 1 (bad credit) to class 0 (good credit), while satisfying
a versioned policy. It is a model prediction flip, not an approval, causal effect,
financial recommendation, or evidence of real-world actionability. SHAP explains a
prediction relative to a reference distribution; this phase searches for different
inputs and verifies their outputs. Neither method proves causal interventions.

## Reproduce

Use Python 3.12 and the trusted Phase 1 model, dataset and metadata. No retraining is
performed. Once dependencies and the official dataset are present, execution needs no
network access.

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra explain --extra counterfactual
uv lock --check --offline
uv run --extra dev --extra explain --extra counterfactual pytest -q
uv run --extra dev --extra explain --extra counterfactual ruff check .
uv run --extra counterfactual creditaudit-counterfactual --trust-model --max-cases 10 --total-cfs 3 --seed 42
```

`--trust-model` is required because joblib/pickle deserialization can execute code.
Use only the trusted locally trained artifact. Default paths are the existing
`data/raw/german.data`, `artifacts/baseline_logreg.joblib`, and
`artifacts/metadata.json`. The new outputs are `artifacts/counterfactual/report.json`
and `summary.csv`, covered by `.gitignore`.

For a smaller run use `--max-cases 3`. For a specific **zero-based source row** use
`--row-id ID`; training IDs and nonexistent IDs are rejected. A requested holdout row
already predicted as class 0 returns `ALREADY_TARGET` without generation. Changing
`--out /tmp/creditaudit-counterfactual-repeat` permits comparison with a prior run.

The `counterfactual` extra includes `dice-ml` and the existing `explain` extra, because
it reuses Phase 2's trusted loader and split/provenance functions without modifying
that module. DiCE 0.12's upstream dependencies include XGBoost/LightGBM and, on this
Linux environment, an NVIDIA runtime package; this implementation uses only its CPU
random search with the existing sklearn logistic-regression pipeline.

## Constraints: `german-credit-exploratory-1.0`

`constraints.py` defines the typed policy and derives its domains from training rows
only. The actual bounds, observed duration values, category levels and frozen fields
are saved in every report.

| Feature | Rule |
|---|---|
| `credit_amount` | Strictly positive integer; within observed training min/max; may decrease but never increase relative to the query. Original dataset amount scale, with no MAD/EUR denomination or conversion claim. |
| `duration` | Positive integer drawn from the observed training duration values, within training min/max; either direction allowed. |
| All other 16 scoring features | Frozen exactly, including checking status, savings, credit history, purpose, employment_since and installment_rate. |
| `age`, `personal_status_sex` | Not scoring inputs; forbidden in generation and candidate records/reports. |

These two mutable fields are an exploratory, conservative whitelist, not a claim that
they are freely actionable. Duration changes do not recompute installment-related
features; accepted scenarios therefore do not establish economic consistency.
All numeric scoring fields require finite positive integer semantics (e.g. `12.0`
is accepted, `12.5`, booleans and numeric strings are not). Categorical values must
match original symbolic levels observed in training. Queries with unseen categorical
levels are marked invalid rather than expanding domains from holdout data.

## Split, reference data and model integrity

`explain.reconstruct_split` checks the dataset SHA-256, row count, feature order,
sensitive exclusions, normalized labels and sklearn version, then recreates the
seed-42 stratified 80/20 split. Labels are used to reconstruct the pre-existing split;
only **training labels** are supplied to `dice_ml.Data`. No holdout labels enter
selection, desired class, policy, or generation.

The training-only reference contains all 18 raw scoring columns in model order plus
`bad_credit`. The model adapter receives the actual fitted pipeline. It never fits a
replacement scaler, encoder or classifier. Model predictions select the first up to
10 predicted-bad holdout rows in stable reconstructed order; desired class is always 0.

Before/after hashes cover the baseline model, metrics, metadata and files under the
baseline's `explain/` directory. An in-memory joblib hash checks that the fitted model
was not mutated during generation. Report paths cannot overwrite these inputs or
Phase 1/2 output directories. Each CSV/JSON file is written using a temporary file and
atomic replacement; the two-file pair is not a filesystem transaction.

As in Phase 2, the original metadata cannot cryptographically establish the training
history of an arbitrarily substituted model. It is assumed to accompany the trusted
Phase 1 artifact. Reports include training and holdout row indices for reproducibility.
These public dataset row IDs are not a general anonymization technique.

## DiCE API and finite search

The lockfile pins **dice-ml 0.12**. The adapter uses:

- `dice_ml.Data(dataframe=training_reference, continuous_features=NUMERIC_FEATURES,
  outcome_name="bad_credit", continuous_features_precision=...0...)`;
- `dice_ml.Model(model=existing_pipeline, backend="sklearn")`;
- `dice_ml.Dice(..., method="random")`;
- `generate_counterfactuals` with `desired_class=0`, the two mutable fields,
  training-derived permitted ranges, `random_seed`, `sample_size`,
  `stopping_threshold=0.5`, and `posthoc_sparsity_param=0`.

Defaults are 10 cases, up to 3 accepted candidates per case, at most 3 attempts per
case, and 1,000 sampled records per attempt. Retries request only the remaining
candidate count. Hard limits are 10 cases, 3 requested candidates, 5 attempts and
5,000 sampled records. With two mutable fields, DiCE 0.12 examines up to two rounds
of each sample per attempt, plus prediction overhead; this is a bounded workload,
not a wall-clock timeout. Post-hoc optimization is disabled to keep the search budget
and validation path simple. There is no alternate genetic method or fallback policy.

DiCE's interval sampler cannot enforce membership in the discrete observed duration
set, so the independent validator rejects unobserved terms. It does not round or
repair candidates silently. The adapter removes only DiCE's documented outcome column;
extra fields remain visible to the validator and cause rejection.

Per-attempt seed:
`(seed + source_row_index * configured_attempts + zero_based_attempt) % 2**32`.
DiCE 0.12 also uses Python/NumPy global RNGs and pandas sampling. The adapter seeds and
restores both RNG states, including on failure, and is intended for **serial** use.
Equal inputs, settings and locked versions produce equal cases, contributions to
measurements and report ordering; measured runtime varies. No timestamps are inserted.

Sources: [DiCE random-method source/API](https://interpret.ml/DiCE/_modules/dice_ml/explainer_interfaces/dice_random.html)
and [DiCE API reference](https://interpret.ml/DiCE/dice_ml.explainer_interfaces.html).
The installed source was inspected to confirm supported arguments and its no-result
exception behavior.

## Independent validation

`validate_candidate` is testable without DiCE. It verifies exact fields and order,
numeric/category schema, frozen fields, amount bounds/direction, duration membership,
and that the record differs from the query. For schema-valid candidates it independently
calls the original pipeline, even if a policy check fails. It checks both:

```text
original prediction == 1
candidate prediction == 0 AND candidate P(bad_credit=1) < 0.5
```

The class-1 probability column is resolved from `classes_`, with tests covering reversed
class columns. DiCE's claimed outcome is never trusted. Reports distinguish constraint
validity from prediction flips: a prediction can flip while the scenario is rejected.
Repeated accepted records are rejected as duplicates and do not inflate coverage.

Each result records signed `delta_p_bad = after - before`, before/after probabilities,
changed raw scoring fields, L0 change count, constraint status, flip status and rejection
reasons. Invalid schema values are not serialized; unavailable measurements are `null`.
Actionability remains `NOT_ESTABLISHED` even for accepted candidates.

## Status and error semantics

| Status | Meaning |
|---|---|
| `SUCCESS` | At least one unique independently validated candidate found; the requested count may not be reached. |
| `NO_VALID_CANDIDATE_FOUND` | Finite search completed with no accepted candidates. This does not prove infeasibility. |
| `ALREADY_TARGET` | An explicitly requested holdout row is already predicted class 0; no generation. |
| `INVALID_INPUT` | Query schema is invalid; no generation. |
| `GENERATION_ERROR` | Search or validation encountered an execution error; type/message recorded separately from no solution. |

Only DiCE's specific documented no-counterfactual exception maps to an empty search
result. Other exceptions are recorded as errors. Provenance/trust failures and invalid
row IDs fail visibly before generation instead of producing a misleading success report.

## Report schema and measurements

`report.json` has `report_type="counterfactual_audit"` and `schema_version="1.0"`.
Top-level fields include dataset hash, before/after artifact hashes, software versions,
split indices, full policy, generator settings, eligible holdout count, selected query
IDs, per-case findings, aggregate measurements and disclaimer. Cases contain original
probability, status, eligibility, input errors, attempt seeds/runtimes/errors and
candidate findings. Candidates contain changed fields rather than an unnecessary full
copy of each raw record. Combine the source ID with the hash-matched dataset to replay.
`summary.csv` has one row per query, with status, original probability, proposed/accepted
counts and generation runtime. The report records no raw protected attributes.

Measurements use these denominators:

- **Coverage:** successful queries / selected eligible (predicted-bad) queries. Errors
  and no-solution cases remain in the denominator. Selected predicted-bad queries with
  invalid policy inputs also remain in it and have their own status.
- **Proposed / validated / rejected:** rows returned by DiCE and independently examined,
  not every internally sampled search point. A retry duplicate counts as a rejection.
- **Rejection reason counts:** one count per recorded reason; a candidate may have several.
- **Prediction flip rate:** independently observed class-1-to-class-0 flips / candidates
  with successfully recomputed model outputs. Constraint-invalid but schema-valid
  candidates remain in this denominator; this is **not** the acceptance rate.
- **L0 mean and median:** count of changed original fields among accepted candidates.
- **Mean absolute probability reduction:** mean of `abs(p_bad_after - p_bad_before)`
  over accepted candidates, in probability units. It is a model-output difference,
  not a causal reduction in credit risk.
- **Runtime:** measured seconds inside each generator call; per-case sum and aggregate
  sum. It excludes environment startup, adapter construction, independent validation
  and report writing. Failed calls are included and identified in attempt records.

Undefined averages/rates are `null`. Status counts distinguish no solution from errors.
Compare repeated reports after removing `runtime_seconds` and
`generation_runtime_seconds` recursively. No proximity or financial-feasibility score
is claimed in this phase.

## Testing and handoff

The offline suite tests schema failures, frozen-field changes despite a flip, amount
and duration constraints, actual model flips, probability-column ordering, malformed
inputs, valid hand-constructed candidates, all case statuses, finite budgets, stable
selection, repeatability, RNG restoration, and the real DiCE adapter on synthetic data.
Integration tests forbid refitting and verify training-only reference data, baseline
file integrity and protected output directories. Phase 1/2 tests remain part of the suite.

The historical German Credit data and classifier do not establish present-day lending
validity, calibrated probabilities, fairness or legal compliance. Feasible lending
interventions require domain expertise and richer relationships than this two-feature
policy. Phase 4 may add fairness and versioned regulatory-evidence auditing; neither is
implemented here. No LangGraph, API, UI, or automatic loan-decision functionality is added.
