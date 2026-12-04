# Academic defense — CreditAudit AI

Suggested 14 slides, approximately 12 minutes of presentation, followed by a separate
10–15 minute demonstration. Research only: never present risk classes as loan decisions.
All numbers below come from the completed Phase 7 experiment, not synthetic UI fixtures.

| Slide | Main point and evidence | Figure or capture |
|---|---|---|
| 1. Question and scope | Can coordinated tools improve traceability while preserving validated calculations? Master AI; research-only boundary. | Project title; no bank branding. |
| 2. Data and labels | UCI 1,000 records; 800/200 split; class 1 bad; age/status excluded from scoring. | Dataset/split diagram, with 1994 limitation. |
| 3. Frozen baseline | ROC AUC 0.80345; recall bad 0.55; threshold 0.5 unchanged. | Actual confusion table: TN124 FP16 FN27 TP33. |
| 4. Architecture | Specialized deterministic workers, supervisor, verifier, interrupt. | Mermaid diagram in final report/README. |
| 5. SHAP interpretation | Class-1 log-odds; fitted preprocessing; grouped one-hot contributions. | Existing actual Phase 2 waterfall, with source path/hash. |
| 6. Mathematical validation | 200/200 reconstructions; max logit residual 8.88e-16. | Reconstruction equation and observed residuals. |
| 7. Constrained counterfactuals | Raw features; amount/duration policy; independent candidate validation. | CAPTURE PLACEHOLDER: live row 289 alternatives with NOT_ESTABLISHED warning. |
| 8. Population context | Age group sizes 39/113/48; good-selection gap 0.1667, broad interval. | Actual aggregate table; no individual fairness badge. |
| 9. Evidence and review | 7 internal PASS, 2 REVIEW_REQUIRED, 2 NOT_ASSESSED; academic review separate. | CAPTURE PLACEHOLDER: live legal warnings and pending review. |
| 10. Fair experimental protocol | Same 200 cases × 3 repetitions, alternating order, direct checks retained. | Protocol diagram; memory checkpoint versus separate SQLite test scope. |
| 11. Numerical/coverage results | 600/600 matching pairs; 29/49 coverage in both systems; 86 validated alternatives. | Actual `artifacts/experiments/metrics.csv` table. |
| 12. Runtime and fault behavior | Means 0.240 versus 0.664 s; extra replay included. Missing/timeout/tamper probes. | Actual `workflow_runtime.png`; fault-path table. |
| 13. Local application and security | Loopback UI, private API, nonroot, strict checkpoint serializer, persistence. | CAPTURE PLACEHOLDER: running UI and sanitized health status; no secrets. |
| 14. Conclusions and limits | H1 not established; H2 controls shown, not user benefit; H3 measured overhead. | Limitations and prospective study plan. |

No screenshot is supplied or implied by these placeholders. Capture from a functioning
local application after starting it using the tested packaging guide. Do not substitute
mocked AppTest fixtures, generated images or invented benchmark visuals. Preserve warning
panels in captures; crop tokens, terminal environments, internal paths and reviewer notes.
The scientific runtime plot is generated from actual measurements, not an app capture.

## Demonstration script (12 minutes)

1. **0:00–1:00 — Scope.** State that this is academic risk auditing, with no loan
   approval/denial or legal certification. Show the frozen model/data hashes and threshold.
2. **1:00–2:00 — Local boundary.** Open http://127.0.0.1:8501 after Compose health succeeds.
   Explain that the server-configured demo identity is shared by this local UI, not verified
   identity. Never display `.local/demo.env`, full Compose config or Docker environment.
3. **2:00–4:00 — Source row 289.** Create a fresh viewer run. Confirm P(bad)=0.5939821483,
   predicted bad, pending review. Read the explanation units and reconstruction residuals;
   show grouped original fields. State that an attribution is not a causal reason.
4. **4:00–5:30 — Alternatives.** Show three independently validated candidates. Inspect
   changed amount/duration, immutable-field preservation and NOT_ESTABLISHED actionability.
   Explain the 29/49 aggregate coverage and why no-result is not infeasibility.
5. **5:30–7:00 — Source row 30.** Create a fresh run. Confirm P(bad)=0.2362629772 and explicit
   skipped counterfactual branch. A predicted-good class is not an approval.
6. **7:00–8:30 — Aggregate context.** Inspect fairness counts, rate definitions, uncertainty
   and the sparse 45+ bad-label denominator. Show legal statuses without changing them.
7. **8:30–10:00 — Review boundary.** Show that a viewer has no review control. If an actual
   authorized reviewer is operating, inspect the pending review screen under their separate
   local credential. Do not submit merely for a screenshot or claim that a test identity is
   a human. Explain digest-bound resume and point to automated 403/409/persistence evidence.
8. **10:00–11:00 — Safe report.** Download the minimized research JSON through the API;
   inspect its scientific digest and warnings. Do not open raw checkpoint databases publicly.
9. **11:00–12:00 — Research conclusion.** Show actual paired tables and runtime figure.
   Distinguish extra control behavior from improvements in model quality. End with limitations.

If the UI fails, disclose the failure and show the stored, hash-verified research artifacts
as prerecorded evidence; do not call that a live application demonstration. Original
Phase 5 acknowledgements and automated container test reviews must remain distinguishable.

## Likely examiner questions and concise answers

1. **Why call this multi-agent when no LLM runs?** Agents are specialized typed tool
   workers coordinated by explicit shared-state routing. The contribution is workflow
   evidence and verification; no claim of autonomous reasoning or emergent cooperation.
2. **Did the graph improve ROC AUC?** No. The model and threshold are frozen; paired
   scoring results are identical. ROC AUC remains 0.80345238.
3. **Is H1 confirmed?** No. Both direct tools and the graph retained independent checks
   and accepted the same 86 candidates. No incremental validity improvement was observed.
4. **What does SHAP additivity prove?** Numerical reconstruction of class-1 model output
   under the chosen background. It does not prove causality, fairness or correct decisions.
5. **Could there be test leakage?** Background, preprocessing and DiCE reference/policy
   come from training. Labels are used for evaluation only. Repeated development on this
   historical holdout remains a threat; a new external validation set was not supplied.
6. **What is the coverage denominator?** All 49 predicted-bad cases among the 200 holdout
   rows, counted once using repetition zero; 29 succeeded. Repeats do not triple the sample.
7. **Are counterfactuals economically actionable?** Not established. Feature constraints
   and model flips do not validate income, affordability, causal effects or lending policy.
8. **Does an age gap prove discrimination?** No. It is a descriptive maximum-minus-minimum
   rate gap with limited data and uncertainty, not a causal or legal finding.
9. **Does PASS mean compliant?** Only internal artifact checks may PASS. Legal applicability
   and safeguards remain unresolved or unassessed, independently of demo review status.
10. **What exactly costs 0.424 seconds?** Mean paired additional workflow time including
    graph control and extra independent replay, not framework dispatch alone. Imports and
    process startup are excluded; measurements came from one nonisolated environment.
11. **Are faults representative of production failures?** Only three controlled classes
    were exercised: missing explanation, persistent timeout and score corruption. Recovery
    and halt behavior are established for those probes, not comprehensive resilience.
12. **Is authentication production-ready?** No. Static local credentials, shared UI identity,
    one SQLite worker, no IdP or production security review. Host-owner compromise remains
    outside the protection offered by serializer and role checks.
13. **How can another researcher verify results?** Use the lockfile and original hashes,
    run fresh-output paired experiments, recompute tables from cases, run the tests and
    compare frozen metrics/digests. Runtime values should vary; scientific values should not.
14. **What was the delivery failure and fix?** Internal-only Docker networking did not
    publish the UI port on this engine. A separate frontend bridge restored localhost
    access while keeping the API private; the failed attempt and successful rerun are recorded.
15. **What should follow this study?** Preregister external evaluation and a reviewer study,
    investigate causal/economic recourse, obtain appropriate data/governance, and separately
    assess production security. None was silently implemented in this delivery.
