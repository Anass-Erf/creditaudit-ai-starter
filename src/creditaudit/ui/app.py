"""Run with Streamlit. Authentication and all operations go through the backend."""

from uuid import uuid4

import streamlit as st

from creditaudit.ui import views
from creditaudit.ui.client import APIClient, APIError


def main() -> None:
    st.set_page_config(
        page_title="CreditAudit AI · Research workspace", page_icon="◈", layout="wide"
    )
    st.title("CreditAudit AI")
    st.caption("RESEARCH WORKSPACE  /  Frozen model · Traceable evidence · Human review")
    st.warning(
        "Academic decision support only — no loan approvals, legal certification or "
        "individual fairness verdict."
    )
    try:
        api = APIClient.from_env()
        principal = api.me()  # Backend authority on every render; session state cannot grant roles.
    except APIError as exc:
        st.error(str(exc))
        st.info(
            "Start the localhost API and provision this operator's credential before continuing."
        )
        return
    st.sidebar.header("Research session")
    st.sidebar.caption(f"Demo identity: {principal.subject} · {principal.role}")
    st.sidebar.caption("Static local credentials do not establish verified enterprise identity.")
    row = st.sidebar.selectbox(
        "Public holdout sample", [289, 30], format_func=lambda n: f"Source row {n}"
    )
    if st.session_state.get("selected_row") != row:
        st.session_state.selected_row = row
        st.session_state.request_key = uuid4().hex
    if st.sidebar.button("Start research run", type="primary"):
        try:
            with st.spinner("Running verified tools and saving a review checkpoint…"):
                run = api.create(row, st.session_state.request_key)
            st.session_state.run_id = run.run_id
            st.session_state.request_key = uuid4().hex
        except APIError as exc:
            st.error(str(exc))
    with st.sidebar.form("open_run"):
        existing = st.text_input("Existing run ID", max_chars=32)
        if st.form_submit_button("Open authorized run"):
            st.session_state.run_id = existing
    st.sidebar.button("Refresh evidence")  # GET-only rerender; never an acknowledgement.
    run_id = st.session_state.get("run_id")
    if not run_id:
        st.info(
            "Choose a public held-out sample and start a research run, or open an "
            "authorized run ID."
        )
        st.markdown(
            "**One case, one traceable audit.** Inspect a frozen score, its explanation, "
            "validated alternatives, population context and outstanding review needs."
        )
        return
    try:
        run = api.run(run_id)
        views.overview(run)
        if run.workflow_status == "FAILED_REVIEW_REQUIRED":
            return
        evidence = api.evidence(run_id)
        tabs = st.tabs(
            [
                "Explainability",
                "Counterfactuals",
                "Fairness",
                "Regulatory evidence",
                "Academic review",
            ]
        )
        with tabs[0]:
            views.explanation(evidence)
        with tabs[1]:
            views.counterfactuals(evidence)
        with tabs[2]:
            views.fairness(evidence)
        with tabs[3]:
            views.regulatory(evidence)
        with tabs[4]:
            st.subheader("Evidence-bound academic review")
            st.write("Review status:", run.human_review_status)
            st.code(evidence.evidence_sha256, language=None)
            st.caption(
                "Acknowledgement concerns research findings only. It does not approve a loan "
                "or establish legal compliance. Backend identity and timestamp are recorded."
            )
            if principal.role != "reviewer":
                st.info("Viewer access: only the configured demo reviewer can submit a review.")
            elif run.human_review_status != "PENDING":
                st.info("This review has been consumed. The stored result is shown above.")
            else:
                with st.form("academic_review"):
                    action = st.selectbox(
                        "Academic action", ["acknowledge", "request_changes", "escalate"]
                    )
                    notes = st.text_area(
                        "Research review notes (no personal data or credentials)", max_chars=1000
                    )
                    confirmed = st.checkbox(
                        "I reviewed these research findings and their limitations."
                    )
                    submitted = st.form_submit_button("Submit academic review")
                if submitted:
                    if not confirmed:
                        st.error("Explicit acknowledgement of reviewing the findings is required.")
                    else:
                        api.review(run_id, evidence.evidence_sha256, action, notes)
                        st.rerun()
        report = api.report(run_id)
        st.download_button(
            "Download sanitized research JSON",
            report.model_dump_json(indent=2),
            file_name=f"research-{run_id}.json",
            mime="application/json",
        )
    except APIError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
