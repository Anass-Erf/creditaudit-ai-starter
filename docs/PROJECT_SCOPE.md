# Research scope and acceptance criteria

## Problem statement
How can a coordinated hybrid agent workflow make credit-risk scores more interpretable, counterfactual explanations more feasible, and audit trails more consistent than a stand-alone ML+XAI pipeline?

## Research hypotheses (to test, not assume)
H1: Validation feedback reduces the rate of invalid counterfactual scenarios.
H2: Structured audit reports improve traceability and completeness without altering model outputs.
H3: An agentic pipeline introduces measurable computational and error-handling overhead versus direct tool invocation.

## Phase 1 acceptance criteria
- Train a real model on UCI german.data, after an 80/20 stratified holdout.
- Run five-fold ROC-AUC cross-validation on training partition only.
- Save full preprocessing+classifier together.
- Explain positive class and threshold; do not claim 0.5 is optimal.
- Record data hash and library version.
- Run pytest and Ruff with no failures.
- Do not use age/personal_status_sex as direct predictors in baseline scoring.

## Future evaluation
Predictive: ROC-AUC, PR-AUC, recall of bad-risk cases, Brier and calibration.
Counterfactual: model validity, feature sparsity, proximity, feasibility, diversity, runtime.
Fairness: group sizes, per-group FPR/FNR and metric disparities with uncertainty.
Agentic: successful workflow rate, audit completeness, retry/validation rates, latency and cost.
