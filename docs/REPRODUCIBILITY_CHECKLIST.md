# Phase 7 reproducibility and delivery checklist

Delivery date: 2026-12-04. Research only; no loan decision or compliance certificate.
This checklist distinguishes repeatable scientific values from variable timings and
operational test identities from genuine academic review.

## Environment and provenance

- [x] Python 3.12.16; uv 0.13.10; Linux x86_64, 8 logical CPUs in the benchmark environment.
- [x] Installed versions: NumPy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, SHAP 0.50.0,
  DiCE 0.12, Fairlearn 0.12.0, LangGraph 1.2.25, SQLite checkpointer 3.1.3,
  Pydantic 2.14.4, FastAPI 0.165.1, Streamlit 1.68.0, pytest 9.2.0, Ruff 0.17.6.
- [x] `uv lock --check --offline`: 99 packages resolved; `uv pip check`: 97 packages checked,
  all installed dependencies compatible. `pyproject.toml` and `uv.lock` unchanged.
- [x] Original categorical UCI data, seed-42 800/200 stratified split and threshold 0.5.
- [x] Training-only preprocessing/background/DiCE reference; no retraining or threshold tuning.
- [x] All 27 files captured before Phase 7 compare byte-for-byte unchanged afterward.
  Scope includes dataset, saved metrics/model, Phase 2–4 reports/plots, Phase 5 reports and
  checkpoint database, and Phase 6 demonstration/integrity reports. See the full manifests;
  this is not a claim that every possible file on the host was hashed.

| File | SHA-256 |
|---|---|
| `uv.lock` | `b6107f193e62c5791b7756a72564cf2e12f6f8af1671f5f7570e1c1090213b9c` |
| `data/raw/german.data` | `b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871` |
| `artifacts/baseline_logreg.joblib` | `eb0c509e081a8f264ef80c872620aa264fdfd6a5837021a965447e1606178b9d` |
| `artifacts/metrics.json` | `b0cf7a529d60240d263ba6a4c353239220392c9076e646f17feccfa98c29c44d` |
| `artifacts/metadata.json` | `9bf49ca19a5aa10b6833aae89f35c550d4654481fd4db4961eae51faecf37794` |
| `artifacts/explain/report.json` | `0f2de38679c016224007952800728b5c8b22b1a5dd158c3594d4f781a99b540b` |
| `artifacts/audit/regulatory.json` | `0dade37fa884a89688e3ae5a63d978f6d3539c87db6088b15d17e6359064b529` |
| `artifacts/experiments/summary.json` | `76ee077bfe849488b937d1200e66deb0ebd17b37d9e48f871ef7680ccce9628a` |
| `artifacts/experiments/cases.jsonl` | `4ad017a0b478ef702cc0c52ff7351d951b17f3dee1c944af467a090ec1b07a80` |

Historical Phase 5 scientific evidence digests: row 289
`5f8177262d049b37a7fa432140e2013f75a8861a2caefb0e3d3c0dfc3f9c09bd`, row 30
`b56dcb6c54d092954ef25ea33008a2687a65164e6b7925ed0c70122a948bd059`.
New run digests may include the applicable provenance bundle; do not equate a file hash,
scientific digest, authenticated identity and proof of training history.

## Fresh scientific repeat

Obtain the trusted frozen Phase 1–4 bundle and original public UCI data separately;
models/data/reports are deliberately not committed. A fresh Git clone alone cannot reproduce
this exact frozen evidence. Do not run training or overwrite historical reports to recreate
missing provenance. Use Python 3.12 and install the exact lockfile (network is required if
packages are not cached):

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra application
uv run --locked --offline --extra application python -m creditaudit.experiments \
  --trust-model --repetitions 3 --max-cases 200 --out artifacts/experiments/repeat-01
uv run --locked --offline --extra application python -m creditaudit.experiments.reporting \
  artifacts/experiments/repeat-01
```

Use a new directory name for each repeat; the runner refuses existing output directories.
The completed initial run used `artifacts/experiments` and 1,200 total executions. The
reporter checks the raw-case SHA and recomputes summary metrics before generating tables
and its scientific plot. It refuses an existing `metrics.csv` rather than quietly replacing it.

Expected invariants: 200 held-out IDs, 49 predicted-bad eligible cases; 600/600 paired
scientific matches; 29/49 successful bounded queries, 86 accepted/replayed proposals in
repetition zero; all SHAP residuals below 1e-6. Runtime distributions, process IDs and fresh
run IDs are not byte-identical invariants. Natural benchmark reviews remain PENDING.

## Tests and local startup

```bash
uv run --locked --offline --extra dev --extra application pytest -q
uv run --locked --offline --extra dev --extra application ruff check .
uv lock --check --offline
uv pip check
```

API TestClient tests require local event-loop sockets. In the restricted execution sandbox
used here these tests were run with local socket access; they were not silently skipped.
No tests need an LLM or online regulatory lookup. Some plotting imports emit three SHAP
PendingDeprecationWarnings (`set_bad`, `set_over`, `set_under`).

Use the [tested packaging guide](PHASE_07_LOCAL_DEPLOYMENT.md) for setup and full warnings:

```bash
uv run --locked --offline --extra application python scripts/prepare_local_bundle.py
uv run --locked --offline --extra application python scripts/provision_local_demo.py
CREDITAUDIT_TRUST_MODEL=yes docker compose --env-file .local/demo.env -p creditaudit-phase7 config --quiet
docker build -t creditaudit-local:phase7 .
CREDITAUDIT_TRUST_MODEL=yes docker compose --env-file .local/demo.env -p creditaudit-phase7 up -d --no-build --wait
# In a separate terminal; this creates automated test reviews, not genuine sign-off:
uv run --locked --offline --extra application python scripts/verify_local_compose.py
```

Open http://127.0.0.1:8501. Helpers refuse overwrites; skip them when the verified bundle
and credentials already exist. The verification script stops containers, preserves the
named volume and saves sanitized results. Restart with `up`; ordinary shutdown uses
`down` **without `-v`**. Do not display full Docker inspect/config output or private env files.

## Delivery gates and limitations

- [x] 7A paired benchmark, 200 SHAP checks and three isolated fault probes completed.
- [x] 7B actual Docker build/health/security/restart/shutdown tests completed after recording
  and fixing the UI's internal-only network publishing failure.
- [x] Real rows 289/30 remain 0.5939821483031011 / 0.23626297722176093, with three/zero
  alternatives respectively. Automated test acknowledgement is not actual human review.
- [x] Final research report, 14-slide defense outline with 15 Q&As and a 12-minute demo
  script, architecture diagrams, tables and reproducibility instructions supplied.
- [ ] Manual backup/restore verification, enterprise identity, production security review,
  browser screenshot capture, external-population validation and reviewer user study were
  not performed. No public deployment occurred.
- [x] Git exists; initially clean. Tracked artifact/data paths contain only `.gitkeep`;
  `.env.example` is the only tracked env template. `.local/`, real credentials, databases,
  datasets, generated reports, models, logs and caches are ignored. No commit was made.

## Final acceptance results

Final command: `uv run --locked --offline --extra dev --extra application pytest -q`.
**188 passed, zero skipped, three existing SHAP warnings, 262.00 seconds**. This includes
all prior tests, 11 experiment tests and 10 packaging/security tests. Earlier checkpoint
runs also passed; these final counts supersede their intermediate suite totals.

Ruff: **all checks passed**. `git diff --check`: passed. Lock validation resolved 99
packages; dependency validation checked 97 installed packages, all compatible. All local
links in the six delivery/README documents resolved. Recomputing every summary metric
from the 1,200 raw case records matched exactly, and CSV values matched those metrics.

Final SHA comparison: **27/27 historical files unchanged**. Both real container case
scientific digests exactly match the corresponding preserved Phase 5 digests. Detailed
before/after hashes, test command and limitations are saved in the gitignored local
`artifacts/experiments/final_acceptance.json`. Containers are stopped; the named test
volume is retained. Phase 7 is complete for academic review, not production deployment.
