# Phase 4: fairness assessment and regulatory evidence

This read-only research audit evaluates the unchanged fitted baseline on its existing
holdout. It produces descriptive subgroup statistics and an evidence checklist. It does
not optimize, refit, tune thresholds, mitigate the model, decide loans, or certify fairness
or legal compliance. No Phase 5 orchestration, API or UI is implemented.

## Reproduce

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra explain --extra counterfactual --extra audit
uv lock --check --offline
uv run --extra dev --extra explain --extra counterfactual --extra audit pytest -q
uv run --extra dev --extra explain --extra counterfactual --extra audit ruff check .
uv run --extra audit creditaudit-audit --trust-model
uv run --extra audit creditaudit-audit --trust-model --out /tmp/creditaudit-audit-repeat
```

Python 3.12 and Fairlearn 0.12.0 are used in the validated environment. The `audit` extra
includes the existing `explain` extra because it reuses its provenance and trusted-model
helpers; it does not require invoking SHAP or DiCE generation. Only trusted local joblib
artifacts may be deserialized. The audit needs no network after dependencies are installed;
legal sources were inspected during implementation and recorded in
[REGULATORY_SOURCES.md](REGULATORY_SOURCES.md).

Defaults: existing dataset/model/metadata paths, output `artifacts/audit`, 500 bootstrap
replicates, seed 42, 95% confidence, low-support heuristics `n < 20` or actual class count
`< 5`, and public suppression below `n = 10`. The CLI exposes `--bootstrap-replicates`
(20–2000), `--seed`, `--min-group-n`, `--min-class-n`, `--public-min-n`. The small replicate
minimum supports fast synthetic tests; use the 500-replicate default for the research run.
These settings are recorded in the report and are not legal thresholds. A descriptive
max-min gap of at least 0.10 triggers a research review flag; it is not a discrimination
finding. This heuristic was configured before inspecting the held-out audit results.

## Input separation, model and split

The existing trusted loader and `reconstruct_split` verify dataset hash, feature order,
class mapping, sensitive exclusions, sklearn version and the original stratified 80/20
seed-42 split. Real data yields 800 training and 200 held-out records. The audit reproduces
saved baseline evaluation metrics and split sizes and checks that `pipeline.predict`
agrees with the Phase 1 threshold rule `P(bad) >= 0.5`. Any disagreement fails visibly.
The probability column is resolved from explicit class labels, not assumed by position.

Only the 18 raw scoring columns reach prediction, preprocessing, SHAP validation or
counterfactual replay. A separate in-memory table holds `age` and `personal_status_sex`
for group extraction. Holdout labels are used for evaluation only. Nothing is fitted.
Predictions mean model-predicted good/bad credit risk, not actual lending decisions or
established probabilities of default.

Historical sex-as-coded mapping is exact:

- `A91`, `A93`, `A94`: `male_as_coded`.
- `A92`, `A95`: `female_as_coded`.
- Unknown/malformed codes: explicit `AUDIT_SCHEMA_ERROR`; no guessing.

This source attribute combines sex and marital-status coding and does not represent
modern gender identity. Age bins are fixed under policy `holdout-audit-1.0`:
`under_25` (<25), `25_to_44` (25 through 44), `45_plus` (45 and above). Ages must be finite
positive integers. Separate sex and age analyses are implemented; no intersectional
breakdown or row-level memberships are exported.

## Metrics and independent cross-check

Fairlearn `MetricFrame` evaluates group rates. Independent Boolean confusion counts
must match every Fairlearn rate to absolute tolerance `1e-12`. Positive class is **bad=1**;
the favorable selection outcome is **good=0**:

| Quantity | Definition |
|---|---|
| `tn`, `fp`, `fn`, `tp` | Actual/predicted good-good, good-bad, bad-good, bad-bad counts. |
| `actual_good_n`, `actual_bad_n` | `tn+fp`, `fn+tp`. |
| `predicted_good_n`, `predicted_bad_n` | `tn+fn`, `fp+tp`. |
| `selection_rate_good` | `(tn+fn)/n`. |
| `false_positive_rate_bad` | `fp/(tn+fp)`: good cases flagged bad. |
| `false_negative_rate_bad` | `fn/(fn+tp)`: bad cases missed. |
| `true_positive_rate_bad` | `tp/(fn+tp)`: bad-class recall. |
| `accuracy` | `(tn+tp)/n`. |
| `mean_predicted_bad_score` | Mean class-1 model score, not a measured default rate. |

Overall and subgroup records contain counts, denominators, rates, intervals and warnings.
Absent expected groups appear with `n=0`. A zero denominator yields JSON `null` and
`UNDEFINED_METRIC`, never a silent zero. All JSON serialization rejects NaN/Infinity.

Disparities are max-min differences for each of the six rates/score summaries among
groups where that quantity is defined. The contributing group list is recorded; fewer
than two valid groups yields null. Undefined exclusions are explicit. Low-support groups
remain in internal descriptive calculations with warnings; they are not silently dropped.

## Uncertainty and public suppression

Bootstrap sampling is iid within each group, with replacement and fixed group size.
Overall intervals use an analogous bootstrap over the entire holdout. A local NumPy
Generator seeded from the policy seed and a stable SHA-256 group key avoids global random
state and makes ordering reproducible. Each replicate computes the same count formulas.
95% intervals use 2.5th/97.5th percentiles of supported replicates. Every interval records
both effective and undefined replicate counts; unsupported class-conditional resamples
are omitted explicitly, not replaced with zero.

Disparity intervals combine independent group resamples at each replicate. A replicate
is undefined if any originally contributing group loses the required class support.
These percentile intervals, especially for nonnegative max-min gaps near zero, can be
biased away from zero and are **not significance tests**. There is no multiple-comparison
correction, retraining uncertainty or population sampling correction. Stable results do
not establish population representativeness, causal effects or absence of confounding.

`fairness.json` is an **internal aggregate audit**, retaining all group counts. It is not
the externally shareable file. `fairness_public.json` is the shareable aggregate output:
when any expected group falls below the configured threshold, all demographic breakdowns,
disparities and overall metrics are withheld with `SUPPRESSED_SMALL_GROUP`. This conservative
complementary suppression prevents recovering a small cell by subtracting the other group
from overall counts. It is not a formal privacy guarantee or differential privacy. Neither
file contains raw audit attributes, row IDs or per-row group memberships. Do not share the
internal report when its small cells are unsuitable for disclosure.

## Evidence controls and legal references

The deterministic registry `evidence-registry-1.0` separates engineering controls from
legal references. Each entry includes jurisdiction, source, provision, version,
applicability, required/found evidence, finding, rationale and limitations.

| Control | Evidence assessed |
|---|---|
| AUD-001 | Verified dataset/metadata, split identity, before/after artifact hashes. |
| AUD-002 | Reproduced saved evaluation, fixed 0.5 threshold, unchanged model state. |
| AUD-003 | Same-model/dataset Phase 2 artifact, training-only background, mapping and reconstruction checks on stored held-out explanations. Missing report → NOT_ASSESSED. |
| AUD-004 | Same-model/dataset Phase 3 artifact, exact policy/split and independent replay of accepted raw candidates. Missing report → NOT_ASSESSED. |
| AUD-005 | Fairlearn/count agreement, support diagnostics and reproducible uncertainty. |
| AUD-006 | No actual reviewer record is supplied; REVIEW_REQUIRED. No sign-off is synthesized. |
| AUD-007 | Aggregate public schema and complementary suppression. |
| AUD-008 | This audit emits research evidence only; no real credit decision output. External organizational behavior is not assessed. |

Phase 2/3 artifacts are evidence, not blindly trusted PASS flags. Foreign model/dataset
hashes fail safely before report generation; structural/numerical evidence failures yield
FAIL. Existing SHAP contributions are reconstructed without generating new explanations.
Accepted counterfactual changes are reapplied to their original scoring records and
revalidated without running DiCE. Counterfactual model validity does not establish economic
feasibility or actionability. Missing artifacts do not imply a successful check.

Moroccan applicability remains unknown (REVIEW_REQUIRED); GDPR and EU AI Act references
remain comparison-only (NOT_ASSESSED). A PASS is an internal evidence result, never a legal
conclusion. Actual deployment scope, contractual context, organizational governance,
meaningful human procedures and current legal applicability require independent review.
See the source register for exact provisions, qualifications and source access limitations.

## Outputs, integrity and module responsibilities

- `audit_policy.py`: typed research configuration and bounded settings.
- `fairness.py`: audit-only group extraction, Fairlearn/count comparisons, bootstrap,
  descriptive disparities and public suppression.
- `regulatory.py`: versioned rule registry, evidence inspection and candidate replay.
- `audit.py`: trusted loading, scoring isolation, prior-artifact checks, CLI, deterministic
  report assembly and atomic writes.

Outputs are `fairness.json`, `fairness_public.json`, `regulatory.json` and `summary.json`
in the dedicated ignored audit directory. Schema version is `1.0`. Core JSON has stable
key ordering, no timestamps or runtime fields, and finite numbers or null. The source-review
date is a fixed registry-version attribute, not the time of each run. Same artifacts,
versions and policy yield byte-identical reports even when output directories differ.

All reports record model/dataset/metadata hashes, software versions, policy version,
class semantics, threshold, and **hashes** of ordered train/holdout indices with their
sizes. The summary contains before/after prior-artifact hashes and hashes of the other
three audit reports. Relative artifact names avoid exporting workstation paths.
Prior model, metrics, metadata, SHAP outputs and counterfactual outputs are read-only.
The in-memory fitted pipeline is also hash-checked. Existing provenance is not a signed
attestation and cannot reconstruct training history for arbitrary substituted artifacts.

Outputs use atomic replacement per file, not a transaction over the four-file set. The
summary is written last; its hashes allow detecting a mixed or incomplete output set.
The output path cannot overwrite an earlier phase's directory or input file. No raw data
or model artifact is committed or newly exported by this phase.

## Validation and interpretation

The full old+new suite exercises exact group mappings and age boundaries, manual
class-oriented counts, missing denominators, small-cell suppression, bootstrap
reproducibility/effective counts, raw-input isolation, adversarial subgroup disparities,
missing human evidence, unestablished legal applicability, evidence tampering, no fitting,
artifact integrity and byte-identical reports. Synthetic fixtures require no internet.
The real-data audit uses the full original 200-row holdout and never chooses bins or
thresholds based on the observed results.

Historical data limitations, proxy bias, marital-status confounding, limited subgroup
support and economic feasibility gaps remain. Absence of a support warning is not proof
of adequate statistical power. No fairness or legal compliance certification is produced.
Phase 4 stops before LangGraph orchestration or any API/UI implementation.
