"""Evidence presentation. Charts format API values, never recompute scientific results."""

import altair as alt
import pandas as pd
import streamlit as st

from creditaudit.api.schemas import EvidenceResponse, RunResponse


def overview(run: RunResponse) -> None:
    st.subheader("Case overview")
    st.caption(f"Public UCI source row {run.source_row_id} · run {run.run_id}")
    a, b, c = st.columns(3)
    if run.score:
        a.metric("Model P(bad credit)", f"{run.score.probability_bad:.6f}")
        b.metric("Predicted risk class", "1 · bad" if run.score.predicted_class else "0 · good")
        c.metric("Frozen threshold", f"{run.score.threshold:.1f}")
    st.info(f"Workflow: {run.workflow_status} · Academic review: {run.human_review_status}")
    st.write(run.summary)
    for warning in run.warnings:
        st.caption(warning)
    if run.error_codes:
        st.error("Evidence incomplete: " + ", ".join(run.error_codes))


def explanation(evidence: EvidenceResponse) -> None:
    st.subheader("Why this model score?")
    st.caption("SHAP LinearExplainer · class 1 (bad credit) · log-odds, not probability points")
    x = evidence.explanation
    frame = pd.DataFrame(
        [
            {
                "Feature": k,
                "Contribution (log-odds)": v,
                "Direction": "Raises bad-credit log-odds"
                if v >= 0
                else "Lowers bad-credit log-odds",
            }
            for k, v in x.grouped_contributions.items()
        ]
    )
    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("Contribution (log-odds):Q", title="Contribution to class-1 log-odds"),
            y=alt.Y("Feature:N", sort="-x"),
            color=alt.Color("Direction:N", scale=alt.Scale(range=["#287d8e", "#b45309"])),
            tooltip=["Feature", "Contribution (log-odds)", "Direction"],
        )
        .properties(height=420)
    )
    st.altair_chart(chart, width="stretch")
    left, right = st.columns(2)
    left.metric("Background log-odds", f"{x.base_logit:.6f}")
    right.metric("Reconstructed model log-odds", f"{x.reconstructed_logit:.6f}")
    st.caption(
        f"Logit residual: {x.logit_residual:.3e} · Probability residual: "
        f"{x.probability_residual:.3e} · required absolute tolerance: 1e-6"
    )
    st.warning("Associations explain model behavior; they do not establish causal effects.")


def counterfactuals(evidence: EvidenceResponse) -> None:
    st.subheader("Constrained model alternatives")
    st.warning("Economic actionability: NOT_ESTABLISHED. Alternatives are not lending advice.")
    st.write(f"Counterfactual status: {evidence.counterfactual_status}")
    st.caption(evidence.counterfactual_limitations)
    if evidence.counterfactual_status == "NOT_APPLICABLE":
        st.info(
            "Counterfactual search skipped: this case is already predicted class 0. "
            "No approval implied."
        )
    elif not evidence.candidates:
        st.info(
            "No validated alternative found in this bounded search. This does not "
            "prove infeasibility."
        )
    for i, candidate in enumerate(evidence.candidates, 1):
        with st.container(border=True):
            st.markdown(f"**Validated alternative {i}**")
            st.caption(f"Evidence ID: {candidate.candidate_id}")
            st.write(f"Model P(bad): {candidate.p_bad_before:.6f} → {candidate.p_bad_after:.6f}")
            st.dataframe(
                [
                    {"Feature": name, "Original": change.before, "Alternative": change.after}
                    for name, change in candidate.changed_fields.items()
                ],
                hide_index=True,
                width="stretch",
            )


def fairness(evidence: EvidenceResponse) -> None:
    st.subheader("Population-level fairness diagnostics")
    st.warning(
        "Aggregate holdout statistics only. No individual fairness verdict or "
        "discrimination finding."
    )
    report = evidence.fairness
    st.caption(str(report.get("uncertainty_method", "See source methodology")))
    st.caption(str(report.get("suppression", "")))
    metric = st.selectbox(
        "Group metric",
        [
            "selection_rate_good",
            "false_positive_rate_bad",
            "false_negative_rate_bad",
            "true_positive_rate_bad",
            "accuracy",
            "mean_predicted_bad_score",
        ],
    )
    for dimension, block in report.get("dimensions", {}).items():
        st.markdown(f"**{dimension.replace('_', ' ').title()}**")
        rows = []
        for group, record in block.get("groups", {}).items():
            ci = record.get("confidence_intervals", {}).get(metric, {})
            rows.append(
                {
                    "Group": group,
                    "n": record.get("n"),
                    "Actual good n": record.get("actual_good_n"),
                    "Actual bad n": record.get("actual_bad_n"),
                    metric: record.get(metric),
                    "95% lower": ci.get("lower"),
                    "95% upper": ci.get("upper"),
                    "Warnings": "; ".join(record.get("warnings", [])),
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")
        gap = block.get("disparities", {}).get(metric)
        if gap:
            st.write("Descriptive max–min gap", gap.get("difference_max_min"))
            st.caption("Disparity interval: " + str(gap.get("confidence_interval")))
            for warning in gap.get("warnings", []):
                st.warning(warning)
    for limitation in report.get("limitations", []):
        st.caption(limitation)
    with st.expander("Full aggregate evidence and uncertainty"):
        st.json(report)


def regulatory(evidence: EvidenceResponse) -> None:
    st.subheader("Regulatory references and internal evidence")
    st.warning("PASS refers to internal evidence only. Legal applicability remains unresolved.")
    st.dataframe(
        [
            {
                "Control": f.rule_id,
                "Title": f.title,
                "Type": f.kind,
                "Status": f.finding,
                "Applicability": f.applicability,
            }
            for f in evidence.regulatory
        ],
        hide_index=True,
        width="stretch",
    )
    for item in evidence.regulatory:
        with st.expander(f"{item.rule_id} · {item.finding}"):
            st.write(item.rationale)
            st.write(item.limitations)
            st.caption(item.legal_reference)
            st.write("Source:", item.source_url)
            st.write("Evidence:", item.evidence_found)
    st.caption("AUD-006 describes the historical Phase 4 evidence. New reviews do not rewrite it.")
    with st.expander("Hashes, versions and independent verification"):
        st.json(evidence.provenance)
        st.json(evidence.verification)
