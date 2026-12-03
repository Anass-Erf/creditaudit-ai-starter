# CreditAudit AI

**Master IA research prototype**: explainable, counterfactual and regulation-aware credit-risk auditing. Research and decision-support only; **never use this prototype to automatically decide real loans**.

## Phase 1 (implemented)
- Load UCI German Credit original symbolic data (`german.data`, 1,000 rows, 20 features).
- Explicit target mapping: source 1=good -> 0; source 2=bad -> 1.
- Exclude `age` and `personal_status_sex` from the baseline model's inputs; preserve source attributes for future fairness analysis.
- Preprocess with sklearn Pipeline, one-hot categorical features, scale numeric features.
- 80/20 stratified split, 5-fold cross-validation on **training set only**, held-out metrics.
- Save fitted model, metrics and dataset SHA-256 provenance.

## Run on Ubuntu with uv + VS Code

```bash
# In the extracted credit-audit folder:
uv sync --extra dev
uv run python scripts/download_data.py
uv run creditaudit-train --data data/raw/german.data --out artifacts
uv run pytest -q
uv run ruff check .
code .
```

The download script uses the publicly hosted file from UCI. If unavailable, use the original-format `german.data` from [UCI dataset #144](https://archive.ics.uci.edu/dataset/144/statlog-german-credit-data), and place it at `data/raw/german.data`. **Do not substitute** `german.data-numeric`; it uses different columns.

Metrics: `artifacts/metrics.json` and provenance: `artifacts/metadata.json`. Read them only after an actual training run; there are no precomputed results in this archive.

## Repo layout

```
src/creditaudit/data.py   # UCI schema, target mapping, scoring features
src/creditaudit/model.py  # sklearn baseline pipeline and evaluation
src/creditaudit/train.py  # training CLI and artifact output
scripts/download_data.py  # original UCI data downloader
tests/                    # synthetic test fixtures, not real benchmark data
AGENTS.md                 # Codex coding/safety instructions
```

## Roadmap
Phase 2: SHAP (global + local explanations, assertions)  
Phase 3: DiCE counterfactuals (immutable/mutable feature constraints)  
Phase 4: Fairlearn + regulatory-audit rules with evidence and provenance  
Phase 5: LangGraph stateful agents (dossier, scoring, explanation, counterfactual, fairness, regulatory)  
Phase 6: FastAPI + Streamlit UI + report exports  
Phase 7: experimental comparisons, docs, Docker

## Limitations
The UCI German Credit dataset dates to 1994 and is not representative of today's lending population. Dataset labels are credit risk classes rather than measured forward-looking default probabilities. An arbitrary 0.5 threshold is only a classification baseline. Tests use generated mock records and cannot validate statistical performance. Sensitive variables can be correlated with retained predictors, so exclusions alone do not establish fairness. Later regulatory checks support research and documentation, not a legal compliance certification.

## Source
UCI Machine Learning Repository, *Statlog (German Credit Data)*, https://archive.ics.uci.edu/dataset/144/statlog-german-credit-data.
