# Phase 6 — local research application

This application presents the unchanged Phase 5 workflow through FastAPI and Streamlit.
It is academic decision support, not a lender, a production service, a legal compliance
certificate or a fairness certification. No model training, mitigation or recalibration
is introduced. Prediction class 1 is bad credit, class 0 is good credit, threshold 0.5.
Neither class is a loan decision. Previous phase code, artifacts and review events remain
unchanged; Phase 6 uses its own store.

## Ordered checkpoints and architecture

Checkpoint **6A** implemented typed API contracts, a graph adapter, local bearer
credentials, object ownership, checkpoint-safe review, redacted reports and security tests.
Its 17 initial API/security tests and Ruff passed before dashboard development began.
A further artifact-change/resume security test was added during final hardening.

Checkpoint **6B** adds a thin typed HTTP client and Streamlit presentation. UI tests use
Streamlit AppTest and explicitly synthetic display fixtures. They are not benchmark data.
The application never falls back to fabricated evidence when FastAPI is unavailable.

```text
Streamlit (presentation + typed HTTP client)
  → FastAPI (authentication, authorization, validated contracts)
    → GraphService (run ownership, serial lock, SQLite, start/inspect/resume)
      → unchanged Phase 5 StateGraph
        → existing scoring / SHAP / DiCE / fairness / regulatory modules
```

| Module | Inputs → outputs / responsibilities |
|---|---|
| `api/schemas.py` | Strict Pydantic inputs and explicit public response contracts; bounded notes/candidates; class/status semantics. |
| `api/security.py` | Secret environment mapping → server-owned subject/role; constant-time credential-digest comparisons; safe domain errors. |
| `api/service.py` | Authenticated identity + public source ID/digest → graph-backed run/evidence/review result; ownership registry, SQLite lifecycle, locking, projection/redaction. |
| `api/routes.py` | HTTP → service calls; no scientific calculations. |
| `api/main.py` | Environment → localhost FastAPI app; request limits, trusted hosts, safe errors and startup command. |
| `ui/client.py` | Typed HTTP requests → validated public response models; no model, graph or dataset access. |
| `ui/views.py` | Public evidence → labeled tables, SHAP chart, uncertainty, warnings and source references. |
| `ui/app.py` | Case selection / authorized run ID → interactive panels, explicit review form and JSON download. Session state tracks navigation only. |
| `scripts/verify_application.py` | Original public rows + temporary credentials/store → real-data HTTP smoke evidence and immutable-artifact checks. Automated review events are labeled as tests. |

## Local setup and credentials

Use Python 3.12. The `application` extra includes previous phase extras plus FastAPI
0.165.1, Uvicorn 0.55.0, Streamlit 1.68.0 and HTTPX. The lockfile pins all dependencies.

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra application
uv lock --check --offline
uv pip check
```

Provision independent random credentials locally. The following creates **three private,
gitignored files**, refuses to overwrite existing files, and does not print credentials:

```bash
uv run --offline --extra application python - <<'PY'
import json, os, secrets, shlex
viewer, reviewer = secrets.token_urlsafe(48), secrets.token_urlsafe(48)
values = {
    '.env.api': {
        'CREDITAUDIT_TOKENS': json.dumps({
            viewer: {'subject': 'research-viewer', 'role': 'viewer'},
            reviewer: {'subject': 'research-reviewer', 'role': 'reviewer'}}),
        'CREDITAUDIT_TRUST_MODEL': 'yes'},
    '.env.viewer': {'CREDITAUDIT_UI_TOKEN': viewer},
    '.env.reviewer': {'CREDITAUDIT_UI_TOKEN': reviewer},
}
for filename, config in values.items():
    fd = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as stream:
        for key, value in config.items():
            stream.write(f'export {key}={shlex.quote(value)}\n')
print('Private local configuration created; credentials were not printed.')
PY
```

`.env.example` documents names only and is not automatically loaded. There are no default
or hard-coded credentials. Tokens must be ASCII secrets of 32–256 characters; generate
random tokens rather than choosing passwords. Configure distinct subjects, at least one
viewer and exactly **one designated reviewer** for this demo. Multiple reviewer assignment
is deliberately outside this local ownership policy.

Terminal 1, backend:

```bash
source .env.api
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv run --offline --extra application creditaudit-api
```

Terminal 2, dashboard:

```bash
source .env.viewer
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
uv run --offline --extra application streamlit run src/creditaudit/ui/app.py
```

Open `http://127.0.0.1:8501`. API defaults to `http://127.0.0.1:8000`. To operate as the
configured reviewer, stop this single-user dashboard process, load `.env.reviewer`, and
restart it; paste the existing run ID into **Open authorized run**. Never provide token
values in browser widgets, URLs, screenshots or review notes. The UI displays the role
returned by authenticated `/me`, not a user-selectable role.

Configuration: `CREDITAUDIT_DATA`, `CREDITAUDIT_ARTIFACTS`, `CREDITAUDIT_STORE` select trusted
local paths on the server. Default application store is `artifacts/application`. It must
not overlap the previous phase directories. `CREDITAUDIT_TRUST_MODEL=yes` explicitly
acknowledges the trusted local joblib artifact; untrusted deserialization remains unsafe.
`CREDITAUDIT_API_URL` can select a localhost HTTP endpoint; external hosts, URL credentials,
query parameters, environment proxies and redirects are not used by the thin client.

## Endpoints and public schemas

All paths start `/api/v1`. Bearer authentication is required except for minimal health.
No arbitrary dataset records, filesystem paths, model uploads or client-selected thread
IDs are accepted. Extra input fields are rejected; errors never echo submitted payloads.

| Method / path | Request / behavior |
|---|---|
| `GET /health` | Public `{status: ok, mode: local_research_demo}` only. |
| `GET /me` | Authenticated subject, role and `identity_assurance=local_demo_only`; supports UI controls. |
| `POST /runs` | `{source_row_id: 289}` or another verified public holdout ID; required `Idempotency-Key` (8–64 ASCII letters/digits/underscore/hyphen); server generates run/thread IDs; returns 201 with current status. |
| `GET /runs/{run_id}` | Authorized score, classification, threshold, workflow/review/CF statuses, synopsis, warnings and digest. No checkpoint internals. |
| `GET /runs/{run_id}/evidence` | Grouped SHAP, accepted alternatives, shareable population audit, original regulatory findings, verifier summary and provenance. |
| `POST /runs/{run_id}/reviews` | Designated reviewer only; `{action, evidence_sha256, notes?}`; actions `acknowledge`, `request_changes`, `escalate`. Server stamps UTC time and derives reviewer identity. |
| `GET /runs/{run_id}/report` | Attachment containing the sanitized run + evidence JSON. No private reviewer identity/notes, tokens, thread IDs or raw protected attributes. |

Error envelope is `{error: CODE}`. Missing/invalid credentials: 401; viewer review attempt:
403; nonexistent or unauthorized object: indistinguishable 404; busy service, stale digest,
changed evidence or consumed review: 409; excessive body: 413; invalid request: 422;
capacity: 429; unexpected internal error: sanitized 500. Trusted-host middleware rejects
foreign Host headers with 400. Browser Origin requests are denied; Streamlit calls from
its server process. No permissive CORS, cookie authentication or public API docs endpoint
is enabled. Authenticated response payloads use `Cache-Control: no-store`.

Successful run creation can return `FAILED_REVIEW_REQUIRED` if the graph safely stopped
on an evidence problem. It is not scientific success. The UI shows the failure; incomplete
evidence cannot be downloaded as a successful report. Run creation is synchronous and
bounded by the unchanged Phase 5/DiCE budgets. The API does not spawn unmanaged jobs.

## Authentication, ownership and review guarantees

The server maps independently provisioned bearer secrets to subjects and roles. A viewer
can create runs and access **only their own** run objects. The single designated reviewer
can read all local runs and review them. Run IDs are random UUID hex values; knowing an ID
does not authorize access. Request bodies cannot supply `reviewer_id`, role, timestamp,
thread ID, model path or any protected input attributes.

Static local tokens authenticate possession of a demo credential. They are **not external
identity proof**, enterprise authentication, legal sign-off or a multi-user security
system. Anyone with the reviewer token can act as that configured demo subject. The
single-user Streamlit process uses one server-side credential for all its browser sessions;
do not expose it to multiple untrusted users.

Each review checks the owner registry's saved thread, checkpoint's pending status,
assigned reviewer, exact evidence digest and current source integrity, then calls the
existing graph's `resume` with `Command(resume=...)`. There is no new run on review.
`acknowledge` records `ACKNOWLEDGED` / `REVIEWED`; `request_changes` and `escalate` preserve
the existing `ESCALATED` terminal semantics. A completed review cannot be submitted again.
GET/refresh never resumes or acknowledges anything. UI forms require deliberate submission
and an explicit confirmation checkbox, but the backend remains the authorization boundary.

Process-local locking plus Linux `flock` serializes graph and store access across app
instances sharing the store. A competing operation receives 409 `SERVICE_BUSY`. Review
completion is checkpointed before the secondary review-log insert. A crash between these
writes may omit the secondary row, but the authoritative checkpoint still prevents replay;
the system does not claim an atomic transaction across LangGraph and that auxiliary log.
A unique review-log key also prevents multiple rows for the same run.

Creation retries with the same owner/idempotency key and case return the existing run
without regeneration. Reusing that key for another case is a conflict. Run/thread IDs are
server-generated and the frontend never chooses them. No inference call reuses old Phase 5
checkpoints. Rotating the designated reviewer subject does not silently transfer previously
assigned checkpoints; investigate pending records explicitly before changing identities.

## Limits, storage and redaction

- One concurrent graph/store operation; no unbounded background queue. Default run capacity
  100 per store (internal constructor accepts at most 1,000). Run IDs cannot exhaust an
  unlimited job pool. This is not an internet-scale rate limiter.
- Request body limit 8 KiB applies to streamed bodies as well as ordinary JSON. Notes are
  bounded to 1,000 characters; control characters and angle brackets are rejected.
- Evidence payload is capped at 256 KiB; candidates capped at three. The UI client uses a
  120-second request timeout and preserves a failed creation's idempotency key for retry.
- Store directory must be mode 0700, database/lock files mode 0600. Known symlink store/file
  paths are refused. Use a dedicated directory owned by the operator; do not share it with
  untrusted local accounts. Filesystem-owner compromise is outside the threat model.
- The application store contains SQLite checkpoints, object ownership and minimal private
  review metadata: subject, role, action, server timestamp, run ID, digest and bounded notes.
  No credential is stored in that database. Checkpoints inherit Phase 5's minimized state.
- Public responses project explicit schemas; raw graph state is not exported. SHAP includes
  original-feature contributions, not one-hot encoded values or the source record. Only
  accepted CF changes to amount/duration are shown. Age/sex group statistics are aggregate;
  no individual memberships are exported. Source-row IDs refer to the public research
  dataset, not a general anonymization technique.
- User-provided notes are private and omitted from downloads. Do not place credentials or
  personal records in notes. Errors discard unexpected exception text; access logging is
  disabled in the provided startup command. Logs/SQLite/secrets are gitignored.

There is no automatic retention/deletion or backup policy. For this demo, stop all server
processes before removing a dedicated store. Back up its complete SQLite state privately,
including any SQLite companion files, or use SQLite's backup API while quiescent. Do not
copy a live database casually. Keep backups access-restricted and retain only as needed
for the academic exercise. Production retention, encryption, audit-log durability, identity
provider integration, TLS, rate limits and deployment hardening remain future work.

## Dashboard screens and research workflows

The sidebar selects public source row **289** or **30**, starts a run, opens an authorized
existing run and refreshes evidence. Empty/loading/error states are explicit. There is no
external applicant input form and no local scoring fallback.

The overview displays model P(bad), predicted risk class, unchanged threshold, workflow and
human-review status. A persistent research warning stays visible. Five tabs provide:

1. **Explainability:** signed original-feature SHAP bars, log-odds units, background value,
   reconstructed model logit, residuals and causal limitations.
2. **Counterfactuals:** explicit skipped/no-solution status or validated before/after changes
   and model scores; economic actionability remains `NOT_ESTABLISHED`.
3. **Fairness:** population context, selectable metrics, group and class counts, confidence
   intervals, disparity intervals, support warnings, suppression explanation and source
   limitations. No individual fairness verdict is inferred.
4. **Regulatory evidence:** original control IDs, statuses, applicability, source references,
   evidence and limitations; original `AUD-006` is not silently resolved after a new review.
5. **Academic review:** pending digest and permitted actions for the backend-authenticated
   reviewer only. Viewer refreshes cannot grant privileges or submit review actions.

Download returns the backend's sanitized research JSON. No PDF export was added because
this task specifically requests JSON research downloads. No production deployment,
automatic lending action, independent LLM advice or new scientific computation is included.

## Verification commands and actual demonstrations

```bash
uv run --locked --offline --extra dev --extra application pytest -q
uv run --locked --offline --extra dev --extra application ruff check .
uv lock --check --offline
uv pip check
uv run --locked --offline --extra application python scripts/verify_application.py
```

In this environment FastAPI TestClient's event-loop wakeup sockets hung under the restricted
execution sandbox even for a minimal app. API tests and HTTP demonstrations were run with
permission outside that sandbox. This is an execution-environment limitation, not a
requirement for external services. All tests and demonstrations use local data and no paid
API. The first automatic permission review timed out; its permitted retry succeeded.

The real-data script uses ephemeral random credentials and a temporary store. Its reviewer
subject is `transport-test-reviewer`; the review note explicitly says **automated transport
smoke test, no human sign-off**. This tests the HTTP contract, not whether a person examined
the findings. It does not alter the actual Phase 5 user acknowledgement or any prior run.

Recorded HTTP demonstration:

| Case | Run ID | P(bad) | CF branch | HTTP results |
|---|---|---:|---|---|
| 289 | `a7ca2ea2bfa84b0a8ebfb2a62d25ce57` | 0.5939821483031011 | 3 accepted | create 201; viewer review 403; stale digest 409; restart/resume 200; replay 409 |
| 30 | `d8fa2679a0f44a40828c74845804ab4e` | 0.23626297722176093 | NOT_APPLICABLE | create 201; viewer review 403; stale digest 409; left PENDING |

Measured creation-to-pending plus denial checks: 1.558 seconds for row 289 and 0.899 seconds
for row 30, excluding process startup. The resumed test acknowledgement preserved the exact
scientific evidence response. Temporary stores were deleted after demonstration; sanitized
reports and measurements are saved in ignored `artifacts/application-demo.json`. These
figures are observations, not latency guarantees.

No screenshots were captured. Streamlit AppTest exercised actual rendered UI elements;
no screenshot, benchmark data or human review was invented. For a visual inspection, run
the dashboard locally using the commands above.

## References inspected

- [FastAPI security](https://fastapi.tiangolo.com/tutorial/security/first-steps/)
- [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/)
- [Streamlit application testing](https://docs.streamlit.io/develop/concepts/app-testing)
- [Streamlit Session State](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state)

This local application is ready for academic review, not production rollout. Suggested
Phase 7 work includes experimental comparisons, authenticated multi-user review design,
retention/privacy review and deployment threat modeling before considering hosting.

Final validation on the completed implementation: **167 tests passed in 128.05 seconds**,
including 18 new API/security tests and 10 new UI/client tests; none skipped. The three
existing SHAP color-map pending-deprecation warnings remain. Ruff passed. Locked offline
synchronization and lock validation passed (99 resolved packages); all 97 installed
packages passed `uv pip check`. UI form tests initially exposed a test-driver form-commit
ordering issue; committing the checkbox and submit in the same simulated form submission
resolved it. No scientific calculations were changed.

The final post-test manifest checks **25 original dataset/artifact/checkpoint files**, all
byte-identical, including every Phase 5 run and its SQLite checkpoint. The original model
hash is `eb0c509e081a8f264ef80c872620aa264fdfd6a5837021a965447e1606178b9d`.
Both real cases retained exactly the Phase 5 scientific evidence digests. Full pre/post
hashes and validation results are in ignored `artifacts/application-integrity.json`.
