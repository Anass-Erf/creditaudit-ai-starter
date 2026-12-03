# CreditAudit AI — CODEX TASK 04
## Phase 4: Fairness assessment and evidence-based regulatory audit

**Status:** implementation specification (not completed code)
**Project root (user machine):** `~/Documents/projects/creditaudit-ai-starter`
**Scope:** Add reproducible, read-only audits around the **existing fitted Phase 1 pipeline** and outputs of Phases 2–3. No retraining, no threshold tuning, no LangGraph, FastAPI, Streamlit, or new prediction model.

## 0. Inspect before coding
Read `AGENTS.md`, `README.md`, `docs/PROJECT_SCOPE.md`, `docs/PHASE_02_EXPLAINABILITY.md`, `docs/PHASE_03_COUNTERFACTUALS.md`, and inspect `data.py`, `model.py`, `train.py`, `explain.py`, `constraints.py`, `counterfactual.py`, their tests, and `pyproject.toml`.

**Do not assume filenames, APIs, schema, column order, or metadata fields** beyond what actually exists. Adapt the implementation to the repository. Verify dataset SHA-256, model provenance, exact seed-42 800/200 stratified split, and positive class mapping `0=good`, `1=bad` using the *existing* validated loaders. Do not deserialize arbitrary untrusted `.joblib` files; reuse the project's explicit trust guard.

## 1. Purpose and research boundaries
Produce two deterministic evaluations:
1. **Fairness assessment:** disaggregated performance, selection rates, group sample sizes, disparities, and uncertainty for the **unchanged 200-row holdout**.
2. **Regulatory evidence audit:** a transparent, rule-based checklist referencing official legal texts, actual artifacts, limitations, and documented human oversight status. This is **not** a legal compliance certification.

Never produce an automatic credit approval or adverse action notice. Show labels as "model predicts good/bad credit risk", not a real lending decision or an established probability of default.

## 2. Suggested modules and outputs
Add, adjusting paths if repository conventions require:

```
src/creditaudit/fairness.py           # groups, Fairlearn metrics, uncertainty, diagnostics
src/creditaudit/regulatory.py         # versioned rule definitions and evidence checks
src/creditaudit/audit.py              # bounded CLI and report assembly
src/creditaudit/audit_policy.py       # typed, explicit configuration (optional)
tests/test_fairness.py
tests/test_regulatory.py
tests/test_audit.py
docs/PHASE_04_FAIRNESS_REGULATORY.md
docs/REGULATORY_SOURCES.md
```

Generated ignored artifacts (do not commit sensitive/raw row exports):

```
artifacts/audit/fairness.json
artifacts/audit/regulatory.json
artifacts/audit/summary.json
artifacts/audit/fairness_groups.png  # optional, generated from aggregates only
```

Add an optional dependency group `audit` containing **Fairlearn** and its compatible locked dependencies; do not upgrade scikit-learn or SHAP needlessly. Add `creditaudit-audit` CLI entry point. Pin via the project's existing `uv` practices.

## 3. Fairness: datasets, labels, and group extraction
- Reuse **identical** saved model, data parsing, provenance checks, class mapping, and the original held-out indices. Never fit/re-fit preprocessing or model on holdout data. Never select a new train/test split.
- Compute predictions using `pipeline.predict` and class-1 scores using `pipeline.predict_proba` with explicit `classes_` validation. Threshold remains as in Phase 1 (0.5) unless proven otherwise from code/metadata.
- Keep audit-only source attributes (age and `personal_status_sex`) **separate** from the 18 scoring columns; test that they never reach the scoring pipeline, SHAP, or DiCE.
- Derive only the historical dataset's **sex-as-coded** grouping from original symbolic categories:
  - `A91, A93, A94 -> male_as_coded`
  - `A92, A95 -> female_as_coded`
  - Any unknown or malformed code: raise an auditable schema error; do not guess.
  - Document that this combines sex with marital-status coding and is a limited binary historical category, not a modern account of gender.
- Define age bins explicitly and version them: `under_25`, `25_to_44`, `45_plus` (`age <25`, `25<=age<45`, `age>=45`). Do not adapt bins after viewing the results.
- Optionally compute intersectional groups, but suppress public reporting of small cells; at minimum evaluate sex-as-coded and age-bin groups separately.

## 4. Fairness metrics (clear positive-class semantics)
Use Fairlearn `MetricFrame` where practical, with an auditable independent cross-check using raw confusion matrix counts.

For every group and the holdout overall, report at least:
- `n`, `actual_good_n`, `actual_bad_n`, `predicted_good_n`, `predicted_bad_n`
- `selection_rate_good = P(prediction == 0)`  (**favorable outcome**)
- `false_positive_rate_bad = P(prediction == 1 | actual == 0)` (good cases flagged bad)
- `false_negative_rate_bad = P(prediction == 0 | actual == 1)` (bad cases missed)
- `true_positive_rate_bad = P(prediction == 1 | actual == 1)` (bad-credit recall)
- `accuracy` and `mean_predicted_bad_score` (clearly marked predicted score, not true default probability)

Compute max-min **differences** for each group-comparable rate across valid groups. Ratios are optional and must handle zeros. Label all disparities *descriptive diagnostics*, not automatic evidence of illegal bias. Optionally report demographic parity and equalized odds indicators with class-orientation documented; do not confuse selection for class 0 with Fairlearn's default positive class 1.

### Small sample, undefined rates, and uncertainty
- Report denominators for all conditional rates; if a denominator is zero, use JSON `null` and issue `UNDEFINED_METRIC`, **never silently replace with 0**.
- Configurable experimental adequacy flags: group `n < 20` or conditioning class count `< 5` -> `LOW_SUPPORT`. These are **research heuristics**, **not legal thresholds**.
- Calculate reproducible confidence intervals using a fixed-seed bootstrap (e.g. 500–1000 replicates, 95% percentile CI). Handle resamples without class support as undefined; report number of effective replicates. Distinguish group uncertainty from full-population representativeness. If a robust bootstrap implementation is impractical, fail with a clear limitation rather than inventing intervals.
- Include all available group counts in the internal audit. For an externally shareable aggregate report, suppress values for groups with `n < 10` and mark `SUPPRESSED_SMALL_GROUP`; make any threshold configurable.
- Avoid individually identifying row-level attributes or membership in exported reports.

## 5. Regulatory evidence audit: rules, not hallucinations
Implement a **small deterministic versioned rules registry**, each entry containing:
`rule_id`, `jurisdiction`, `title`, `source_url`, `legal_reference`, `rule_version`, `applicability` (`applicable`, `reference_only`, `unknown`, `out_of_scope`), `evidence_required`, `evidence_found`, `finding` (`PASS`, `FAIL`, `REVIEW_REQUIRED`, `NOT_ASSESSED`), `rationale`, `limitations`.

Regulatory references (read the exact official texts and cite actual provisions; no overstatement):
- **Morocco:** Loi 09-08, Article 11 on certain solely automated decisions; article includes qualifications/exceptions. Primary source: https://www.dgssi.gov.ma/sites/default/files/legislative/brochure/2023-07/loi%2009-08.pdf
- **EU comparison only unless context is established:** GDPR Article 22, its paragraph 2 exceptions and paragraph 3 safeguards: https://eur-lex.europa.eu/eli/reg/2016/679/oj
- **EU comparison only unless context is established:** EU AI Act (Regulation (EU) 2024/1689), Annex III creditworthiness assessment and relevant high-risk requirements, subject to latest effective/applicability dates: https://eur-lex.europa.eu/eli/reg/2024/1689/oj and https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai

Avoid an assertion that a 200-row research prototype satisfies Moroccan or EU laws. A `PASS` indicates **the configured internal evidence check passed**, not that the law was complied with. Legal applicability must not be inferred from the country of the dataset or developer.

Create at least these auditable **engineering controls**, separately distinguished from legal obligations:
- `AUD-001`: provenance/metadata and reproducibility evidence validated.
- `AUD-002`: frozen model, unchanged prediction and 0.5 threshold verified.
- `AUD-003`: Phase 2 SHAP validation evidence exists and is attributable to same model/dataset. If missing, `NOT_ASSESSED` (not `PASS`).
- `AUD-004`: Phase 3 constraints and counterfactual validation evidence exists and is attributable to same model/dataset. Distinguish valid model flip from economic feasibility.
- `AUD-005`: fairness group metrics, support warnings, and uncertainty calculated.
- `AUD-006`: human-review evidence: if no real reviewer record is supplied, `REVIEW_REQUIRED`; do **not** simulate sign-off.
- `AUD-007`: output data minimization, no row-level sensitive fields in public reports.
- `AUD-008`: no automated credit decision made; artifacts explicitly marked research and decision support.

Source-based legal checks can yield `REVIEW_REQUIRED` or `NOT_ASSESSED` if applicability / human procedures cannot be established. Do not pretend to audit organizational processes we have not implemented.

## 6. Deterministic reports and CLI
Example intended CLI (adapt to actual patterns):

```
uv sync --locked --extra dev --extra explain --extra counterfactual --extra audit
uv run --extra dev --extra explain --extra counterfactual --extra audit pytest -q
uv run --extra dev --extra explain --extra counterfactual --extra audit ruff check .
uv run --extra audit creditaudit-audit --trust-model
```

The audit CLI shall:
- Reject untrusted model deserialization unless the existing explicit trust flag is provided.
- Reuse **Phase 1–3** provenance validation and avoid rewriting any previous artifacts.
- Produce deterministic, JSON-serializable reports with schema version, audit-policy version, hashes, training/test split identity, package versions, threshold, group metrics, uncertainty, rule findings, timestamps **only if isolated from a deterministic comparison**. Prefer no wall-clock time in reproducible core JSON.
- Keep runtime measurements in a separate optional file so reruns yield byte-identical core reports.
- Report omitted/undefined checks explicitly; never fill missing evidence with imagined values.
- Use atomic writes to a separate output directory and avoid mutating the baseline or earlier-phase artifacts.

## 7. Required automated tests
At minimum, add tests that prove:
1. Original UCI category-to-sex grouping is exact; unknown categories fail closed.
2. Age bins enforce precise boundaries (`24/25/44/45`).
3. Positive-class orientation is correct: `0=good`, `1=bad`; **good selection rate** matches manual counts.
4. FPR/FNR/TPR match manually computed confusion matrices; do not swap denominators.
5. Zero-denominator subgroup yields JSON `null` + explicit warning, not 0, NaN, or Infinity.
6. Small groups get low-support warning; public reports suppress cells under configured threshold.
7. Bootstrap reproducibility with fixed seed; no silent omission of undefined resamples.
8. Sensitive features are never passed to `predict`, `predict_proba`, SHAP, or DiCE.
9. Audit regulatory findings are evidence-driven. Missing human sign-off cannot yield `PASS`.
10. Unknown jurisdiction/applicability cannot yield legal `PASS`.
11. Repeated real-data CLI runs yield identical core JSON (excluding optional runtime file).
12. Existing baseline and Phase 2/3 artifact hashes are exactly unchanged; all old tests continue passing.
13. Tampered metadata, dataset, or model provenance fails safely.
14. No raw audit-only sensitive columns or per-row protected attributes are exported in public JSON/CSV.
15. Synthetic, adversarial test where overall accuracy is stable but one subgroup has poor FPR; audit flags the discrepancy without declaring discrimination.

## 8. Actual Phase 4 research experiment and acceptance criteria
Run one bounded **read-only audit on the full 200-row holdout**. Do not optimize the model or threshold on this holdout.

Report:
- Exact commands and installed Fairlearn version
- Full test count and Ruff result
- Overall and each group's `n`, confusion counts, good selection rate, bad-class FPR/FNR/TPR
- Fairness gaps, uncertainty intervals, support/undefined flags
- Number of regulatory checklist items in PASS/FAIL/REVIEW_REQUIRED/NOT_ASSESSED
- No real human sign-off claimed; exact evidence absent/present
- Reproducible report hashes and unchanged hashes for baseline + Phase 2 and 3 artifacts
- Interpretation, risks, and limitations (historical dataset, proxy bias, sample size, confounding, lack of evidence of economic feasibility, noncertifying audit)

**Success requires** reproducible metrics; correct denominator/label semantics; genuine support warnings; documented legal-source references; evidence-linked findings; preservation of all prior functionality. Phase 4 ends **before** LangGraph orchestration, API/UI, retraining, or model mitigation.

## 9. End-of-task Codex report format
1. Files added/modified
2. Verification: package versions, tests, lint, reproducibility, artifact hashes
3. Actual group metrics with n and support warnings
4. Fairness gaps, CI estimation, undefined or suppressed cells
5. Exact regulatory controls and statuses; note where legal applicability is unknown
6. Examples of a true auditable finding and a missing-evidence finding
7. Limitations and recommended next steps
8. Stop and await review: **do not implement Phase 5**
