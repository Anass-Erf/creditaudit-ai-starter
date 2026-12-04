# CreditAudit AI : audit explicable du risque de crédit par orchestration multi-agents

Master AI — final research delivery, 4 December 2026. **Research prototype only: no loan
decision, regulatory certification or claim of verified enterprise identity.**

## Résumé

Ce projet étudie une orchestration déterministe d'outils d'audit du risque de crédit.
Une régression logistique figée est accompagnée d'explications SHAP, de contrefactuels
DiCE soumis à des contraintes, d'une analyse descriptive des sous-groupes et d'un registre
de preuves réglementaires. Le graphe LangGraph ajoute une vérification indépendante,
des reprises bornées et une interruption pour revue académique. Sur 200 observations de
test et trois répétitions, les 600 comparaisons appariées préservent exactement les résultats
scientifiques des outils directs. Les deux systèmes trouvent au moins un contrefactuel
validé pour 29 des 49 cas prédits à risque élevé. Le temps moyen passe de 0,240 à 0,664 seconde.
Ces résultats montrent des contrôles de traçabilité supplémentaires, sans amélioration
prouvée de la validité des contrefactuels, de la performance prédictive ou de l'équité.
L'ancienneté des données, les faibles effectifs et l'absence de validation économique
limitent la portée des conclusions. Une application locale FastAPI/Streamlit permet
l'inspection des preuves sans transformer les scores en décisions de prêt.

## English abstract

This research evaluates deterministic orchestration of a frozen credit-risk model and
its explanation and audit tools. A paired comparison covers the same 200 held-out records
with three repetitions per system. All 600 pairs preserve identical common scientific
payloads. Direct tools and LangGraph each find validated counterfactual alternatives for
29 of 49 eligible predicted-bad cases. Average workflow latency increases from 0.240 to
0.664 seconds when the graph adds independent replay, routing controls and review
interrupts. Fault injection demonstrates bounded recovery and integrity failure handling.
The results support engineering traceability, but do not establish better classification,
causal explanations, economically feasible recourse or regulatory compliance. A local-only
application and reproducibility package support academic inspection; all historical
scientific artifacts remain unchanged.

## 1. Problem, questions and contribution

A score alone does not document its explanation, the validity of proposed changes, the
population context or the origin of an audit finding. This project asks whether explicit
coordination can preserve validated calculations while making execution and review
traceable. The original [research scope](PROJECT_SCOPE.md) defines three hypotheses:

| Hypothesis | Evidence and conclusion |
|---|---|
| H1: feedback reduces invalid counterfactuals | Not established against the fair direct baseline: both systems already independently reject invalid proposals; 86 accepted and 18 rejected in each. |
| H2: structured reports improve traceability/completeness | Extra graph traces, verification records and interrupts are demonstrated. Both systems have complete common scientific evidence; no measured incremental completeness or reviewer-performance benefit. |
| H3: orchestration adds runtime/control overhead | Supported in this environment: mean paired additional time 0.424347 s; explicit bounded fault handling observed. |

Contributions are an integrated, typed evidence workflow, independently validated
explanations and proposals, explicit uncertainty/status semantics, a reproducible paired
measurement harness and tested local delivery. Agents are specialized deterministic
Python tool users; an LLM is not used to compute scores, legal statuses or decisions.
No novelty claim is made for logistic regression, SHAP, DiCE, Fairlearn or LangGraph.

## 2. Data and frozen model

The original categorical `german.data` contains 1,000 observations and 20 attributes.
UCI records its donation in 1994 and describes labels as good/bad credit risk, not future
observed default probabilities. [UCI dataset record](https://archive.ics.uci.edu/dataset/144/statlog-german-credit-data).

The existing seed-42 stratified split contains 800 training and 200 held-out observations.
Original label 2 maps to `bad_credit=1`, label 1 to good=0. Age and personal-status/sex are
excluded from the 18 scoring inputs and retained separately for aggregate auditing.
The frozen fitted pipeline performs its original numerical and categorical preprocessing
and logistic regression. Five-fold training-partition evaluation belongs to Phase 1;
Phase 7 neither refits nor selects a model. Threshold remains **0.5**.

Holdout labels are used only for evaluation, never model selection, SHAP background or
counterfactual generation. The training-only SHAP background and DiCE reference/policy
are reused. Repeated use of this historical holdout limits confirmatory claims: it is not
a fresh external validation set. Absence of direct protected attributes does not remove
proxy bias. Metadata and byte hashes document consistency, not signed proof of training.

Recomputed frozen holdout results:

| Metric | Actual value |
|---|---:|
| ROC AUC | 0.8034523809523809 |
| PR AUC | 0.6460245425076989 |
| Accuracy / balanced accuracy | 0.785 / 0.7178571428571429 |
| Precision bad / recall bad | 0.673469387755102 / 0.55 |
| Brier score | 0.1560984546124349 |
| TN / FP / FN / TP | 124 / 16 / 27 / 33 |

These predictive metrics are unchanged by orchestration. No threshold optimization,
calibration improvement or causal interpretation of the probability is claimed.

## 3. Architecture and module contracts

```mermaid
flowchart TD
    UI[Streamlit: local operator] --> API[FastAPI: role and request validation]
    API --> SUP[LangGraph supervisor: typed shared state]
    SUP --> IN[Intake: provenance and raw case]
    IN --> SC[Scoring: frozen pipeline]
    SC --> EX[SHAP: class 1 explanation]
    EX --> BR{Predicted bad?}
    BR -->|yes| CF[DiCE: constrained raw-feature search]
    BR -->|no| FA[Aggregate Fairlearn context]
    CF --> FA
    FA --> RE[Versioned regulatory evidence]
    RE --> VE[Independent verification]
    VE -->|recoverable missing evidence, bounded| SUP
    VE -->|integrity failure| HALT[Fail and require review]
    VE -->|pass| SY[Synthesis: evidence-linked report]
    SY --> HR[Human-review interrupt]
    HR -->|authorized digest-bound response| DONE[Academic review status]
    SUP --- DB[(Protected SQLite checkpoints)]
```

| Module | Inputs → outputs; dependencies |
|---|---|
| `data.py`, `model.py` | Raw UCI schema → scoring/audit fields; fitted preprocessing + LogisticRegression → class-1 probability. pandas/sklearn; training entrypoint is not invoked. |
| `explain.py` | Trusted frozen pipeline, training background, raw case → encoded and original-feature SHAP contributions plus reconstruction residuals. SHAP LinearExplainer and fitted preprocessing. |
| `constraints.py`, `counterfactual.py` | Training-derived policy and raw 18-feature query → DiCE proposals, independent prediction/constraint checks, accepted alternatives or explicit no-result/error status. |
| `fairness.py`, `audit.py` | Held-out scores/labels and separate audit attributes → subgroup counts, confusion metrics, uncertainty and provenance. Fairlearn metrics cross-checked with counts. |
| `regulatory.py` | Versioned rules and supplied evidence → PASS/REVIEW_REQUIRED/NOT_ASSESSED findings. PASS is restricted to internal engineering controls. |
| `agents/state.py`, `graph.py`, `tools.py` | Typed run input and shared state → routed tool results, bounded rechecks, independent replay and interrupt. Reuses prior modules and trusted artifact checks. |
| `agents/review.py`, `reports.py` | Pending evidence digest and explicit response → academic review status; scientific payload is separate from timing/identity/review. |
| `api/`, `ui/` | Typed HTTP requests and configured local role → minimized research views/downloads. UI uses FastAPI exclusively; server enforces ownership/reviewer authorization. |
| `experiments/runner.py` | Same holdout IDs, seeds, frozen sources and budgets → fresh direct/graph records, timings, SHAP batch checks and fault probes. No old checkpoint writes. |
| `experiments/metrics.py`, `reporting.py`, `faults.py` | Per-case evidence → explicit denominators and hash-checked tables/plot; isolated injected faults → actual execution traces. NumPy/Matplotlib and existing graph. |

Normal graph path: intake → scoring → explanation → counterfactual (bad only) → fairness
→ regulatory → verification → synthesis → review interrupt; supervisor routing occurs
between workers. Good cases explicitly mark counterfactuals NOT_APPLICABLE. Recoverable
missing evidence gets at most one recheck under the experiment configuration. Persistent
timeouts halt with FAILED_REVIEW_REQUIRED; score corruption halts with SCORE_MISMATCH.

## 4. Explanation and counterfactual validity

SHAP LinearExplainer explains the logistic regression's **class-1 log-odds** after the
existing fitted transformation. Encoded contributions are summed back to the original
18 fields, preserving the total. The identity is `logit(p_bad) = base + sum(phi)`;
applying the sigmoid must reproduce the model probability. Linear SHAP's attribution
meaning depends on its background/masking assumptions; reconstruction alone is not causal
validation. [SHAP reference](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html).

All 200 held-out reconstructions passed the unchanged 1e-6 tolerance. Maximum absolute
logit residual was 8.881784197001252e-16; probability residual 2.220446049250313e-16.
The background remains the original 100 training rows. No holdout explanation background
was fitted. Global/local Phase 2 plots remain unchanged.

DiCE proposes changes in raw feature space and calls the original fitted pipeline.
Generation and independent validation are separate operations; DiCE supports constrained
counterfactual search, but domain actionability needs additional knowledge.
[DiCE documentation](https://interpret.ml/DiCE/).

The existing policy permits only credit amount (nonincreasing) and duration within the
training-derived permitted values; the other 16 inputs are immutable. The budget is three
requested alternatives, three attempts, sample size 1,000 and seed 42, per eligible case.
Every returned proposal is checked for schema/domain validity, immutable fields, permitted
changes and a class flip; accepted proposals are independently replayed. A model flip is
not proof of affordability, income compatibility, causal recourse or a lender's acceptance.
No result within this bounded search is **not** a proof of infeasibility.

## 5. Population fairness context and uncertainty

These are unchanged Phase 4 descriptive results on the original 200 observations. They
are not individual fairness verdicts, discrimination findings or evidence that orchestration
improves fairness. Fairlearn provides disaggregated assessment tools; their interpretation
requires context. [Fairlearn assessment reference](https://fairlearn.org/main/user_guide/assessment/common_fairness_metrics.html).

Good-selection rate means predicted class 0, **not loan approval**. FPR_bad is FP/actual
good; FNR_bad is FN/actual bad. The label convention is not reversed to fit metric names.

| Audit group | n | Actual bad / good | Predicted-good rate | FPR bad | FNR bad |
|---|---:|---:|---:|---:|---:|
| Under 25 | 39 | 19 / 20 | 0.666667 | 0.150000 | 0.473684 |
| 25–44 | 113 | 33 / 80 | 0.752212 | 0.112500 | 0.424242 |
| 45+ | 48 | 8 / 40 | 0.833333 | 0.100000 | 0.500000 |
| Female as coded | 61 | 20 / 41 | 0.721311 | 0.146341 | 0.450000 |
| Male as coded | 139 | 40 / 99 | 0.769784 | 0.101010 | 0.450000 |

The age-group predicted-good maximum-minus-minimum gap is 0.1666667, with the original
bootstrap interval [0.0363299864, 0.3573717949], 500 replicates. Keep the original
within-group resampling assumptions, fixed model and small-sample warnings. The 45+ group
has only eight bad-labeled records; one bootstrap replicate has an undefined class-conditional
rate. These intervals do not include model-selection uncertainty or establish population
causality. Sex-as-coded derives from the historical combined personal-status field and
must not be represented as modern self-reported gender identity. Intersectional and
external-population conclusions are not established.

## 6. Regulatory evidence and academic review

The frozen `evidence-registry-1.0` contains **7 internal PASS, 2 REVIEW_REQUIRED and
2 NOT_ASSESSED** findings. AUD-006 human-review evidence and LAW-MA-011 remain
REVIEW_REQUIRED in the historical audit. GDPR and EU AI Act checks remain NOT_ASSESSED,
with reference-only applicability. No legal check returns PASS.

The [historical source register](REGULATORY_SOURCES.md), reviewed 2026-12-03, distinguishes
Morocco Loi 09-08 Article 11, GDPR Article 22, and the EU AI Act references. On 2026-12-04,
the [official DGSSI PDF](https://www.dgssi.gov.ma/sites/default/files/legislative/brochure/2023-07/loi%2009-08.pdf)
was retrievable, although extracted text has encoding problems; the register records its
prior visual Article 11 inspection. The [GDPR canonical reference](https://eur-lex.europa.eu/eli/reg/2016/679/oj)
again returned a JavaScript verification challenge. The Commission's
[Annex III 5(b)](https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-3) was accessible
and includes natural-person creditworthiness/scoring with a financial-fraud exception.
These access checks are not a new legal applicability review. Historical source dates,
qualifications and evidence remain unchanged; this report does not assert new legal dates
or certify compliance from software controls.

Graph interruptions require an explicit response tied to a run, reviewer alias and exact
scientific digest. API authorization derives role from server configuration. Requests for
changes and escalation remain review outcomes, never loan decisions. The earlier Phase 5
user-supplied acknowledgement remains preserved; all 600 benchmark interrupts stay pending.
Container resume tests use explicit automated identities/notes and are not actual human
sign-off. A local alias and token do not establish identity, competence or meaningful
organizational oversight. Historical regulatory findings are not rewritten after a demo
review.

## 7. Paired experiment and observed results

The same 200 holdout IDs, original model/policy/background and fixed seeds are used for
both systems in three repetitions. Comparator order alternates by case/repetition.
All 49 predicted-bad cases are eligible; good cases skip search. Direct tools retain their
normal independent checks. The graph adds independent full evidence replay and real
interrupts. Each graph trial uses a fresh in-memory checkpointer; SQLite persistence is
verified separately in application tests. No original checkpoint is resumed by the benchmark.

Timing uses `perf_counter`. Workflow time includes fresh tool/model intake, scientific
work and, for the graph, compilation/control/replay/interrupt serialization. Generator-only
time measures generation calls, excluding constructor and validation. Process startup,
imports, report export and the observer's accepted-candidate replay are excluded. Runtime
is not included in deterministic scientific hashes. CPU/load was not isolated: Python
3.12.16, Linux x86_64, 8 logical CPUs. Repeated timings are not independent population samples.

| Measurement | Direct tools | LangGraph + extra replay |
|---|---:|---:|
| Unique held-out cases / total trials | 200 / 600 | 200 / 600 |
| Successful eligible queries | 29 / 49 (59.1837%) | 29 / 49 (59.1837%) |
| No valid result / execution failure | 20 / 0 | 20 / 0 |
| Returned / accepted / rejected candidates, repetition 0 | 104 / 86 / 18 | 104 / 86 / 18 |
| Returned model flips / policy passes | 104 / 86 | 104 / 86 |
| Accepted independent replay | 86 / 86 | 86 / 86 |
| Correct routing / complete scientific evidence | 600 / 600 | 600 / 600 |
| Extra graph verifier / pending interrupt | Not applicable | 600 / 600 each |
| Mean workflow seconds | 0.239950 | 0.664297 |
| Median / p95 workflow seconds | 0.150799 / 0.591700 | 0.569248 / 1.032678 |
| Mean generator seconds, includes skipped zeros | 0.055120 | 0.050937 |

All **600/600 paired scientific payloads** match exactly; all **400/400 case/system groups**
match across repetitions. Mean paired additional workflow time is 0.424347 s (median
0.394246; p95 0.615867). Total-time ratio is 2.768480×. This includes the graph's additional
verification work, so it is not a pure LangGraph framework benchmark. The small generator
timing difference is not an algorithm improvement. No statistical runtime significance,
energy, dollar-cost or generalization estimate is claimed.

Fault probes are separate from natural-data success/timing tables:

| Injected fault | Observed control behavior |
|---|---|
| Explanation missing once | Targeted explanation recheck; retry count 1; verified, then review interrupt |
| Persistent explanation timeout | One retry exhausted; FAILED_REVIEW_REQUIRED |
| Score altered by 0.001 | SCORE_MISMATCH; halt without retry |

No natural-data trial needed a retry. Fault probes establish behavior for these fault
classes only, not production resilience. See [experiment protocol](PHASE_07_EXPERIMENTS.md)
and local `artifacts/experiments/{cases.jsonl,summary.json,metrics.csv,tables.md}`.
`workflow_runtime.png` is an actual Matplotlib scientific plot, not an application screenshot.

## 8. Reproducibility and local delivery

The [checklist](REPRODUCIBILITY_CHECKLIST.md) specifies lockfile, hashes, repeat commands
and artifact boundaries. A new output directory is mandatory for repeat experiments;
historical evidence is never overwritten. Tables are regenerated only after verifying
raw-case hashes and equality with recomputed metrics.

Docker/Compose were tested with the real frozen artifacts. Both processes run nonroot;
only the UI publishes 127.0.0.1:8501, and only it joins a separate publishing network.
The backend uses a private network, readonly inputs and a protected persistent SQLite
volume. Strict msgpack deserialization, role checks and digest-bound review resume passed.
An initial internal-only UI port failure was recorded and corrected. Real rows 289/30
preserved their probabilities and their three/zero alternatives across container recreation.
See [tested local packaging](PHASE_07_LOCAL_DEPLOYMENT.md) for commands and exact status.

Final acceptance: **188 tests passed**, zero skipped, three existing SHAP deprecation
warnings, in 262.00 seconds. Ruff, lock consistency, installed dependency checks and
whitespace checks passed. All 27 captured historical files remained byte-identical, and
both container case digests matched preserved Phase 5 evidence. These software checks
are separate from the empirical findings and do not validate external generalization.

## 9. Threats to validity, limitations and future work

The dataset is small, historical and not representative of modern lending. Repeated use
of one holdout is not external validation. No demographic exclusion establishes fairness;
subgroup intervals are broad and class denominators can be small. Counterfactual changes
lack causal, income and economic feasibility models. SHAP additivity tests arithmetic
faithfulness, not ethical correctness. Internal evidence checks do not establish law,
organizational governance, genuine identity or loan approval.

The direct baseline already validates proposals; stronger H1 claims would require a
predefined controlled study without weakening normal safety. The extra graph replay is a
confound in attributing overhead to the framework alone. No reviewer user study, alternative
model comparison, repeated-hardware benchmark or external holdout was run. Future work
could preregister these studies, obtain appropriate modern data, evaluate causal/economic
recourse and study reviewer understanding with genuine consent and identity governance.

Packaging is local research delivery: no public deployment, enterprise identity provider,
TLS gateway, automated retention, tested backup/restore or production security assessment.
The approximately 2.01 GB image includes transitive scientific libraries. Versioned base
images and OS repositories can change; lockfile fidelity is not bit-for-bit OS reproducibility.
No UI screenshots were captured; the presentation lists explicit capture placeholders.

## 10. Conclusion

The observed contribution is preservation of validated numerical results with explicit
routing, independent evidence replay, bounded fault handling and review provenance. Its
measured cost is additional latency. The experiment does not support improved predictive
accuracy, incremental counterfactual validity, fairness certification or real-world recourse.
Phases 1–6 evidence is preserved, and Phase 7 ends at local research delivery for review.
