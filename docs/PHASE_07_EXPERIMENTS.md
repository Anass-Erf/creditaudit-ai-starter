# Phase 7A — paired evaluation of direct tools and orchestration

This protocol evaluates the existing frozen research prototype. It does not train, select,
calibrate or mitigate a model; change threshold 0.5; relax counterfactual constraints; or
rewrite any historical audit. Class 1 remains bad-credit risk. Outputs are not loan decisions,
legal compliance certificates, calibrated probabilities of default or causal interventions.

## Questions and hypotheses

- Numerical fidelity: does orchestration preserve direct scientific results?
- H1 (validity): does the graph add observed candidate-validity improvement beyond the
  independent validation already built into the direct tools? Equality is a legitimate
  result; an unsafe baseline is not introduced to manufacture improvement.
- H2 (auditability): which additional verification, routing, trace and review controls can
  be demonstrated? Completeness of evidence is distinct from actual human review quality.
- H3 (cost): what elapsed-time difference accompanies the graph **and its extra controls**?
  This two-system experiment does not isolate pure LangGraph scheduling overhead from
  independent replay, repeated fairness validation, serialization and checkpoint costs.
- Coverage: what fraction of all model-predicted bad holdout queries yields at least one
  accepted alternative under the fixed finite search budget?

These are prototype measurements, not a randomized evaluation of lending outcomes or a
causal demonstration that multi-agent systems outperform other designs.

## Systems and invariant controls

**Direct:** calls the existing `AuditTools` adapters in order: intake, score, explanation,
conditional counterfactual, fairness and regulatory evidence. These adapters call the
original numerical modules. Intake checks model/data/report provenance, SHAP validates
additivity, `audit_case` independently validates all generated candidates and predictions,
and aggregate reports are hash-checked. The direct workflow fails safely on tool errors.
No validation inherent to these scientific tools is disabled.

**Graph:** uses the unchanged `build_graph` and `start`, supervisor routing, the same
adapters, independent cross-worker replay, bounded rechecks and a review interrupt. A fresh
`InMemorySaver` is used per trial. Existing SQLite checkpoints are never opened. Durable
SQLite/HTTP/UI/process-startup performance is outside this experiment. No benchmark trial
is resumed and no human acknowledgement is fabricated.

For both systems, an experimental observer replays accepted alternatives after the timed
workflow by reconstructing the changed fields and calling the existing independent
validator. This symmetric measurement step is excluded from both workflow durations and
reported separately per case. It does not repair or replace a failed system output.

## Fixed protocol and sampling

Configuration `paired-experiment-1.0` uses three repetitions, all 200 holdout rows in the
original split order, and the original saved SHAP background configuration (100 training
rows, seed 42). The existing split helper reconstructs the original seed-42 stratified
800/200 partition. Labels are used only for that reconstruction, baseline evaluation and
the established population fairness audit. No holdout label enters CF generation, case
eligibility, intervention choice or model selection.

A fresh trusted model/tool context is constructed per trial. Direct-first and graph-first
execution alternate by case position and repetition. Execution is serial, preserving
DiCE's existing save/restore handling of global RNGs. Both comparators receive exactly the
same source-row IDs and search settings. All predicted-good cases exercise the skipped
branch. All predicted-bad cases are searched, including those that may fail the policy.

DiCE settings remain: up to 3 accepted alternatives, 3 attempts, 1,000 random samples per
attempt, base seed 42; `german-credit-exploratory-1.0` policy; only amount and duration
mutable. Per-attempt seeds remain `(42 + source_row_id * 3 + attempt) % 2**32`. Amount may
not increase; duration must have training support. Frozen fields and economic feasibility
limitations remain unchanged. The budget is finite, not a wall-clock guarantee.

All 200 holdout SHAP reconstructions are additionally checked in one batch with the
original background and absolute tolerance 1e-6. Existing held-out evaluation metrics must
exactly match the saved baseline before the experimental loop starts.

## Measures and denominators

Coverage is successful queries / **all selected predicted-bad queries**, including errors
in the denominator. A successful query has at least one accepted alternative. Outcomes
are distinguished as SUCCESS, NO_VALID_CANDIDATE, NOT_APPLICABLE and EXECUTION_FAILURE.
No-valid-candidate does not prove infeasibility; execution failure is not an empty search.

The unique-case coverage and candidate counts use repetition zero only. Repeated trials
reuse the same cases and seeds; they are not extra independent observations. Repetitions
support determinism checks and descriptive latency distributions, not narrower population
confidence intervals. Eligibility is recomputed from actual model predictions, not assumed
from the historical count of 49.

Returned-candidate denominators count proposals returned by DiCE across bounded attempts,
including rejected proposals and duplicates, not all internally sampled points. Prediction
flip counts use candidates with a computed `p_bad_after`; policy passes and acceptance are
separate counts. Returned proposals unavailable because a tool terminated with an exception
are not invented. Accepted replay counts must match accepted counts.

Common scientific payloads include scoring, explanations, CF status/candidates, aggregate
fairness and regulatory findings. Run IDs, timing, errors/retries, graph trace and the extra
verifier's output are excluded from equality assertions because they are operational
measurements or system-specific controls. Exact SHA-256 equality of common payloads is
stronger than tolerance-based agreement for this same-environment paired experiment.

Evidence completeness means that all six common output fields are present. It does not
mean a human reviewed them or the regulatory findings are PASS. Independent graph verifier
passes and actual checkpoint interrupts are counted separately. Direct trials have no
graph-verifier or interrupt step; zero counts there mean not implemented, not failed
scientific validation. Routing checks use actual worker traces and predicted class.

Runtime uses `time.perf_counter`. Whole-workflow measurements include intake/model loading,
scientific workers, graph construction and in-memory checkpoints where applicable. They
exclude imports, process startup, report export, observer replay and human waiting.
Generator-only measurements wrap `generate()` including failed calls, excluding adapter
construction and independent candidate validation. Runtime fields are never part of
scientific-payload equality checks. Summaries include mean, median, p95, min/max and paired
absolute overhead; the ratio of total workflow times is not a ratio of medians.

## Fault experiments and validity threats

Three explicitly injected scenarios run separately from natural-data comparisons, on
fresh tool instances and temporary graph state: omit one explanation, repeatedly time out
explanation, and alter one returned score. The unchanged graph must respectively recheck
within budget, stop after exhaustion, and fail closed on independent score replay. These
are demonstrations of designed failure handling, not estimated real-world failure rates.
No historical source, candidate or report is modified by fault injection.

The dataset is historical and small; exclusions do not eliminate proxies. The policy's
financial feasibility is not established. Runtime measurements depend on host scheduling,
caching, hardware, versions, filesystem and workload. Three repetitions cannot support
broad performance guarantees. A control-matched direct-plus-verifier ablation would be
needed to isolate framework-only overhead. No claim of improved ROC-AUC or fairness is
supported by orchestration around an unchanged classifier.

Fairness is retained as **descriptive population context only**. Source subgroup counts,
within-group bootstrap assumptions, small-sample warnings and original legal evidence
statuses remain unchanged. The age selection gap is not a discrimination finding, and
population metrics do not produce an individual fairness verdict.

## Reproduce and inspect

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv run --locked --offline --extra application python -m creditaudit.experiments --trust-model
# A repeat must use a NEW directory; existing experiment outputs are not overwritten.
uv run --locked --offline --extra application python -m creditaudit.experiments \
  --trust-model --out artifacts/experiments/repeat
uv run --locked --offline --extra dev --extra application pytest -q tests/test_experiments.py
```

Outputs are `summary.json` and `cases.jsonl` under `artifacts/experiments/`. Summary records
configuration, selected IDs, model metrics, full prior-artifact hashes, original policy and
background identity, versions, machine context, paired measurements and fault traces.
The JSONL contains every trial's scientific hash, score, SHAP evidence, candidate findings,
route, status, errors and independent replay count. It contains no raw protected values or
full applicant records. Both files are gitignored; reviewed aggregate research tables can
be copied into academic documentation without publishing applicant-level evidence.

## Observed results — completed 7A run

| System | Trials | CF success / eligible | Mean workflow s | Median s | p95 s |
|---|---:|---:|---:|---:|---:|
| direct | 600 | 29/49 | 0.239950 | 0.150799 | 0.591700 |
| graph | 600 | 29/49 | 0.664297 | 0.569248 | 1.032678 |

Across 600 paired executions (200 unique cases × 3 repetitions), **600/600 common
scientific payloads were exactly equal**. All 400 case/system combinations were identical
across repetitions. All 200 batch SHAP reconstructions passed: maximum absolute logit
residual 8.881784197001252e-16, probability residual 2.220446049250313e-16.

Each system found valid alternatives for **29/49 eligible queries (59.1837%)**. The other
20 queries returned no valid candidate within budget, with zero execution failures.
Repetition zero returned 104 proposals: 104 model flips, 86 policy passes / accepted
candidates, and 18 rejections. All 86 accepted candidates independently replayed. These
counts are identical for both comparators. The direct tools already rejected invalid
proposals, so these results do **not** demonstrate an incremental validity improvement
from orchestration. The 29/49 denominator covers every predicted-bad holdout case, not the
historical first-ten benchmark. It is not general-population coverage or feasibility.

Both systems had 600/600 correct routes and complete evidence records. Graph trials had
600/600 successful independent verification passes and 600/600 real interrupts, all left
PENDING. Natural-data trials triggered zero retries/errors. Direct trials intentionally
have no graph-verifier or interrupt stage; their inherent scientific validation remains.

Mean paired overhead was **0.424347 seconds**; median paired overhead 0.394246 seconds;
p95 paired overhead 0.615867 seconds. The ratio of total workflow time was **2.768480×**.
This measures graph plus extra replay/control work, not pure framework overhead. Mean
generator time across all 600 trials/system (including zero for skipped good cases) was
0.055120 seconds direct and 0.050937 seconds graph; these small differences are observed
timing variability, not evidence of a superior generation algorithm.

Injected missing explanation recovered after one targeted recheck and reached review.
Persistent explanation timeout exhausted one retry and stopped FAILED_REVIEW_REQUIRED.
Injected score corruption stopped with SCORE_MISMATCH and no retry. These three deliberate
fault probes are excluded from the natural-data success and timing tables.

Environment: Python 3.12.16, Linux x86_64, 8 logical CPUs; exact platform and package
versions are in the raw summary. Imports and OS startup were not timed. No confidence
interval for runtime or population counterfactual coverage is claimed. The generated
`workflow_runtime.png` shows observed repeated workflow times, not independent samples.

The original ROC-AUC 0.8034523809523809, PR-AUC 0.6460245425076989, accuracy 0.785,
bad-class recall 0.55 and Brier score 0.1560984546124349 were independently reproduced.
All 27 captured original dataset/artifact/checkpoint files remained byte-identical.
The machine-readable metrics table was checked against JSONL and summary hashes before
rendering. Eleven experiment tests passed; three existing SHAP warnings remain.
