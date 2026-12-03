# Phase 5 — deterministic multi-agent research workflow

Phase 5 coordinates the existing model, SHAP, constrained DiCE, aggregate fairness and
regulatory evidence modules. It does not fit models, change the 0.5 threshold, decide
loans, certify compliance, or implement an API/UI. The positive class remains bad=1;
good=0 is a prediction, never approval. Age and personal-status/sex remain audit-only.

## Architecture and what is agentic

The implementation uses LangGraph `StateGraph` with shared `AuditState`, specialized
workers, conditional supervisor edges, an independent verifier and bounded feedback.
Workers make deterministic tool calls. There is no LLM, paid service, narrative adapter,
network lookup, or open-ended reasoning. LangSmith tracing is explicitly disabled around
execution and checkpoint access, including when tracing is enabled in the environment.
Dependencies and the public dataset must already be installed for offline execution.

```mermaid
flowchart TD
  START --> supervisor
  supervisor --> intake
  intake --> supervisor
  supervisor --> score
  score --> supervisor
  supervisor --> explanation
  explanation --> supervisor
  supervisor -->|predicted bad only| counterfactual
  counterfactual --> supervisor
  supervisor --> fairness
  fairness --> supervisor
  supervisor --> regulatory
  regulatory --> supervisor
  supervisor --> verifier
  verifier --> supervisor
  supervisor -->|missing evidence or timeout; budget available| recheck[Targeted worker recheck]
  recheck --> supervisor
  supervisor -->|verified| synthesis
  supervisor -->|integrity failure or exhausted retry| failed[FAILED_REVIEW_REQUIRED]
  synthesis --> review[Human interrupt / SQLite checkpoint]
  review -->|explicit valid response| END
```

Normal worker order is intake, score, explanation, optional counterfactual, fairness,
regulatory, verify. The supervisor chooses the next incomplete worker. For predicted-good
cases it records `NOT_APPLICABLE`, zero candidates and skips DiCE. The verifier can request
regeneration of a missing worker output. Timeouts on scoring, explanation, fairness,
regulatory or verification are also eligible for recheck. Default budget: one retry per
category; configurable 0–2. Each attempt and failure remains in the trace. Corrupt/mismatched
evidence fails closed, rather than being regenerated until it agrees. DiCE has its existing
finite search budget and is never rerun by the supervisor. Exhausted/unexpected failures
terminate with `FAILED_REVIEW_REQUIRED`; no successful synopsis is fabricated. A fresh
thread is required after investigating a terminal failure.

This is bounded, observable task coordination and feedback, not advanced autonomous
reasoning. A missing output can be regenerated; a changed identity, score or artifact
cannot be excused by the retry mechanism.

## Modules, inputs, outputs and dependencies

| Module | Input → output | Responsibilities / dependencies |
|---|---|---|
| `agents/state.py` | Validated run request → typed JSON state | Pydantic strict input, safe IDs, source-row ID and bounded retries; `TypedDict` shared contract. |
| `agents/tools.py` | Trusted artifact directory, public dataset, state IDs → evidence updates | Reuses Phase 2 loading/split/background/SHAP validation, Phase 3 policy/DiCE/validator, Phase 4 metrics/registry. Raw frames and fitted objects remain outside state. Generator factory and search settings are injectable for tests. |
| `agents/nodes.py` | State + injected tool → partial state update | Worker boundaries, timing, sanitized exceptions, explicit retry requests. |
| `agents/routing.py` | Completed workers/failure/budget/class → next worker | Conditional CF branch, targeted retries and terminal escalation. No statistical logic. |
| `agents/graph.py` | Tools + injected checkpointer → compiled graph | Start/inspect/resume helpers, unique thread checks, recursion bound, disabled tracing. LangGraph + LangSmith's tracing-disable context. |
| `agents/review.py` | Interrupt response → validated review event | Pydantic, LangGraph `interrupt` and external `Command(resume=...)`; evidence/thread/reviewer matching and replay rejection. |
| `agents/reports.py` | Evidence state → synopsis, stable evidence digest and files | Existing canonical JSON/hash/atomic-write helpers. Scientific payload separated from identities, timings and review events. |
| `agents/cli.py` | CLI arguments and explicit JSON review file → local run/inspect/resume | SQLite checkpointer, trust flag and dedicated output tree. No web service. |

No previous numerical modules are modified. The graph's adapters call their verified
functions instead of reproducing scoring, SHAP, counterfactual or fairness formulas.

## Evidence verification and provenance

Intake verifies Phase 4's report hashes and before/after manifest against prior artifacts,
checks report versions, dataset/model/metadata hashes and class semantics, and checks the
reconstructed split identity. The saved model is deserialized only with explicit trust and
after the manifest checks. Dataset hash and metadata are validated by the existing loader.
Only public holdout source-row IDs are accepted. The original split is reconstructed using
the established helper; no alternative split or fit is introduced.

For each case, SHAP runs on just that case with the saved Phase 2 training background
configuration. The sampled background IDs must exactly match the prior report. The
verifier rechecks reconstruction at absolute tolerance 1e-6, original-feature grouping,
row identity, background hash and all output fields against a fresh single-case SHAP
calculation. Single-row versus batch floating-point arithmetic may differ at machine
precision; integration tests compare earlier batch outputs at absolute tolerance 1e-12.

DiCE uses raw training-only reference records and training labels, never holdout labels.
Defaults remain seed 42, three attempts, up to three accepted alternatives and 1,000
samples per attempt. Only `credit_amount` and `duration` may change, under the unchanged
`german-credit-exploratory-1.0` policy. The existing `audit_case` validates each returned
proposal. The independent verifier reconstructs accepted alternatives from their changed
fields, recomputes predictions and all validator fields, checks candidate IDs/counts,
and rejects unsupported flips. `NO_VALID_CANDIDATE` means finite search found none, not
proof of infeasibility. Candidate IDs hash their recorded validation evidence; changed
fields and the public source ID permit exact replay. Actionability remains unestablished.

The fairness worker attaches **shareable aggregate population context**, not a demographic
membership or an individual fairness verdict. The verifier independently recomputes the
original holdout's Fairlearn metrics and bootstrap results with its saved policy, then
compares every core field. This costs more than hash-only reuse but checks rates, group
denominators, uncertainty and suppression without rerunning SHAP for all 200 cases or
any full counterfactual benchmark. All original support and descriptive-disparity warnings
remain nested in the report. Age good-selection gap 0.166667 is descriptive, not evidence
of individual fairness or a discrimination finding.

Regulatory findings are the unchanged Phase 4 evidence register. The verifier checks
registry identity, original rule IDs, allowed statuses and source/legal metadata. Legal
statuses must match the deterministic registry. `AUD-006` stays `REVIEW_REQUIRED` in that
historical report even after a Phase 5 review: the new review event is separate evidence,
not a rewrite of Phase 4. Moroccan applicability stays unresolved, EU references remain
comparison-only. The source register is not automatically refreshed or reinterpreted.

File hashes and an in-memory fitted-model hash detect changes. Provenance is not signed;
the local baseline and its manifests remain a trust assumption. A coordinated malicious
replacement of all trusted inputs is outside this prototype's threat model.

## Persistence, review and CLI

Pinned direct dependencies: LangGraph 1.2.25, SQLite checkpointer 3.1.3, Pydantic 2.14.4;
`uv.lock` pins transitive dependencies. The `agent` extra includes prior phase extras.

```bash
export UV_CACHE_DIR=/tmp/creditaudit-uv-cache
export MPLCONFIGDIR=/tmp/creditaudit-matplotlib
uv sync --locked --extra dev --extra agent
uv run --offline --extra agent creditaudit-agent run \
  --thread-id my-bad-thread --run-id my-bad-run --row-id 289 --trust-model
uv run --offline --extra agent creditaudit-agent inspect --thread-id my-bad-thread
uv run --offline --extra agent creditaudit-agent run \
  --thread-id my-good-thread --run-id my-good-run --row-id 30 --trust-model
```

Initial runs stop at `interrupt()` with `workflow_status=REVIEW_REQUIRED` and
`human_review_status=PENDING`. No review event exists until explicit input is received.
The interruption is durable across processes via
`artifacts/agentic/checkpoints.sqlite`. Tests use `InMemorySaver` and SQLite reopening.
`--checkpoint` and `--out` can select other locations **within `<artifacts>/agentic/`**.
`--artifacts` selects a trusted baseline directory; it is not a public-upload interface.

Starting requires unused run/thread IDs. The default allowed reviewer alias is
`project-reviewer`; `--reviewer-id` can reserve another demo-safe alias at start. Reserving
an alias does not mean anyone has reviewed a report. To resume, a reviewer must supply
this JSON shape, replacing all placeholders with actual reviewed-run information:

```json
{
  "thread_id": "my-bad-thread",
  "run_id": "my-bad-run",
  "reviewer_id": "project-reviewer",
  "evidence_sha256": "<digest displayed by inspect>",
  "action": "acknowledge",
  "scope": "academic_research_findings_only",
  "reviewed_at": "<reviewer's actual ISO-8601 timestamp with timezone>"
}
```

Optional `timezone` and `review_notes` retain reviewer-supplied context; avoid personal
records in free text. Do not copy invented identity, consent or timestamps into a demo.
The deliberately invalid placeholders above cannot pass validation.

```bash
uv run --offline --extra agent creditaudit-agent resume --thread-id my-bad-thread \
  --review-json /path/to/actual-review.json --trust-model
```

`acknowledge` produces `ACKNOWLEDGED`/`REVIEWED`; `request_changes` and `escalate` produce
`ESCALATED` and stop for investigation. They do not mutate numerical evidence or launch
an unbounded revision cycle. Resume must target the pending thread, exact evidence digest,
run and reserved reviewer ID. Malformed, mismatched and already-consumed actions are
rejected before sending `Command`. Sources are reloaded and hashes/configuration checked
again before resume. No writes occur inside the review node before its interrupt.

The CLI trusts the local operator and local SQLite file. Matching an alias is a contract
check, **not authenticated human identity**. There is no authorization portal, multi-user
access control or concurrent-session service. Commands are intended for serial local use,
which also respects DiCE's existing global-RNG save/restore behavior. Do not use arbitrary
untrusted SQLite or joblib files. These limitations belong in any future API/UI design.

## Reports, privacy and reproducibility

Each run writes `artifacts/agentic/<run_id>/audit_result.json` and `trace.json` atomically
per file. The two files are not a transaction. All new outputs/checkpoints are gitignored.
Reports include source hashes, versions, policy/settings, source-row identifier,
contributions, validated candidate changes, aggregate context and unchanged source-backed
regulatory findings. They exclude raw protected attributes, membership lists, full
applicant records and training/holdout tables. Public dataset row IDs are reproducibility
references, not a general anonymization method. Checkpoints contain the same minimized
state; raw frames/model objects stay in the tool context. Third-party exception messages
are not logged because they may contain raw records; types and machine-readable error
categories remain visible. Integrity errors retain controlled diagnostic codes.

`scientific_payload` excludes run/thread IDs, timing, route/retry operational metadata,
review identity/timestamp/notes and narrative. Its SHA-256 binds a review to the scientific
evidence. Repeated seeds/inputs with new thread IDs must have equal scientific payloads;
runtimes and review events may differ. `trace.json` records paths, tool-level elapsed
seconds, retry counts, integrity failures and graph-node visit count, including the
interrupt/resume visits. These are research observations, not performance guarantees.

An example sanitized synopsis is: “The frozen model score is explained in class-1
log-odds. Counterfactuals are bounded model-input experiments, not recommendations.
Fairness statistics describe the holdout population, not this individual. Legal
applicability remains unresolved.” Numeric results remain in cited evidence objects
(`score`, `shap`, `counterfactual`, `fairness`, `regulatory`), never invented by narration.

## Validation and limitations

```bash
uv run --offline --extra dev --extra agent pytest -q
uv run --offline --extra dev --extra agent ruff check .
uv lock --check --offline
uv pip check
```

Tests cover real adapters on synthetic data, exact historical outputs within numerical
tolerance, no fitting, scoring schema isolation, counterfactual replay/no-solution/skip,
artifact corruption/missing evidence, targeted feedback and retry exhaustion, schema
bounds, state isolation, explicit review acknowledgement/escalation, invalid/replayed
review actions, SQLite reopening, separate-process CLI run/inspect/resume, offline
execution and byte-identical preserved artifacts. Synthetic test review events are not
presented as real human sign-off. Real demos use the original public heldout rows 289
(predicted bad) and 30 (predicted good), plus repeat executions with new IDs.

Historical dataset representativeness, proxy bias, bootstrap limitations, uncalibrated
risk interpretation, economic feasibility, legal applicability and unsignable provenance
remain unchanged. This phase does not test research hypotheses H1–H3 conclusively. Future
Phase 6 may expose the workflow through a reviewed API/UI, add actual authentication and
review authorization, retention controls and report presentation. None is implemented here.

## Official API references inspected

- [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Interrupt and Command resume](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [Testing](https://docs.langchain.com/oss/python/langgraph/test)

The implementation uses these documented APIs and tests the installed pinned versions;
no hosted LangGraph or LangSmith service is required.

## Recorded real-data demonstrations (3 December 2026)

The local demonstration artifacts live under `artifacts/agentic/`. The default threshold
remained 0.5 and all 200 original holdout records supplied the population audit context.

| Measurement | Source row 289 | Source row 30 |
|---|---:|---:|
| Predicted class | 1 (bad) | 0 (good) |
| P(bad) | 0.5939821483031011 | 0.23626297722176093 |
| SHAP logit residual | -2.220446049250313e-16 | -2.220446049250313e-16 |
| SHAP probability residual | 0 | -1.1102230246251565e-16 |
| CF status | SUCCESS; 3 accepted | NOT_APPLICABLE; skipped |
| Tool errors / retries / integrity failures | 0 / 0 / 0 | 0 / 0 / 0 |
| Initial graph-node visits, including interrupt | 17 | 15 |
| Sum of measured tool times (seconds) | 2.479727 | 0.612717 |
| Human review | ACKNOWLEDGED after explicit input | PENDING |

Row 289's three accepted candidate scores were 0.4781645439860505,
0.4960139302755266 and 0.46351115687532746. The first changed credit amount 1024→602
and duration 24→9 under the unchanged policy. All accepted candidates were independently
replayed. One attempt used seed 909; no full holdout CF benchmark was run. Runtime sums
exclude process startup, supervisor overhead, checkpoint/export I/O and human waiting.

The user supplied an academic acknowledgement under `project-reviewer`, timestamp
`2026-12-03T18:39:31+01:00`, timezone `Africa/Casablanca`. Their notes explicitly preserve
fairness, economic-feasibility and regulatory limitations. The supplied `review_timestamp`
and `review_scope` were mapped to CLI schema fields `reviewed_at` and `scope`. The same
SQLite thread resumed successfully and gained one further node visit (18 total). This
records a research review only. No review was fabricated for row 30 or repeat runs.

Runs `phase5-bad-289-repeat` and `phase5-good-30-repeat` had exactly equal scientific
payloads to their respective originals and remain pending. Evidence digests:

- Row 289: `5f8177262d049b37a7fa432140e2013f75a8861a2caefb0e3d3c0dfc3f9c09bd`
- Row 30: `b56dcb6c54d092954ef25ea33008a2687a65164e6b7925ed0c70122a948bd059`

The unchanged age-group good-selection gap is 0.166667 with descriptive bootstrap
95% interval [0.036330, 0.357372]; age-group sizes are 39, 113 and 48. It remains a
`DESCRIPTIVE_DISPARITY_REVIEW` warning, not a discrimination or individual-fairness
finding. Prior registry counts remain 7 PASS, 2 REVIEW_REQUIRED and 2 NOT_ASSESSED,
including the historical `AUD-006` pending evidence status. The separate Phase 5 review
event does not rewrite any of those findings.

`artifacts/agentic/verification_summary.json` contains full pre/post SHA-256 manifests,
repeat comparisons and measurements. All 12 Phase 1–4 artifact files plus `.gitkeep`
were unchanged. Baseline model SHA-256:
`eb0c509e081a8f264ef80c872620aa264fdfd6a5837021a965447e1606178b9d`.

Final validation: **139 tests passed**, including 48 new Phase 5 tests, in 73.63 seconds;
none skipped. Three existing upstream SHAP color-map pending-deprecation warnings remain.
Ruff passed. Offline locked synchronization and lock validation passed (83 resolved
packages); `uv pip check` found all 81 installed packages compatible. The initial numerical
comparison test exposed only a ~4e-17 single-row/batch arithmetic difference and was fixed
with the documented 1e-12 absolute test tolerance. Final real demonstrations had no errors.
