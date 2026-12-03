"""Synthetic UI contracts via Streamlit AppTest; never benchmark/scientific evidence."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from creditaudit.api.schemas import EvidenceResponse, Principal, ResearchReport, RunResponse
from creditaudit.ui.client import APIClient, APIError

APP = Path(__file__).parents[1] / "src/creditaudit/ui/app.py"


class FakeAPI:
    def __init__(self, predicted=0, role="viewer", status="PENDING"):
        self.role, self.predicted = role, predicted
        self.status, self.reviews = status, []
        self.failed = False

    def me(self):
        if self.failed:
            raise APIError("API unavailable")
        return Principal(subject="synthetic-ui-test", role=self.role)

    def create(self, row_id, request_key):
        return self.run("a" * 32)

    def run(self, run_id):
        return RunResponse(
            run_id="a" * 32,
            source_row_id=289 if self.predicted else 30,
            workflow_status="REVIEWED" if self.status == "ACKNOWLEDGED" else "REVIEW_REQUIRED",
            human_review_status=self.status,
            counterfactual_status="SUCCESS" if self.predicted else "NOT_APPLICABLE",
            score={
                "probability_bad": 0.6 if self.predicted else 0.2,
                "predicted_class": self.predicted,
                "threshold": 0.5,
                "positive_class": "bad_credit",
            },
            evidence_sha256="b" * 64,
            summary="Synthetic display fixture, not evaluation evidence.",
            warnings=[],
            error_codes=[],
        )

    def evidence(self, run_id):
        candidates = [
            {
                "candidate_id": str(i) * 64,
                "changed_fields": {"duration": {"before": 24, "after": 12}},
                "p_bad_before": 0.6,
                "p_bad_after": 0.4,
                "l0": 1,
                "actionability": "NOT_ESTABLISHED",
            }
            for i in (1, 2, 3)
        ]
        return EvidenceResponse(
            run_id="a" * 32,
            evidence_sha256="b" * 64,
            provenance={},
            explanation={
                "units": "log-odds",
                "positive_class": 1,
                "base_logit": 0.0,
                "model_logit": 0.1,
                "reconstructed_logit": 0.1,
                "reconstructed_probability": 0.5,
                "logit_residual": 0.0,
                "probability_residual": 0.0,
                "grouped_contributions": {"duration": 0.1},
                "top_features": ["duration"],
            },
            counterfactual_status="SUCCESS" if self.predicted else "NOT_APPLICABLE",
            candidates=candidates if self.predicted else [],
            counterfactual_limitations="Bounded search",
            fairness={"dimensions": {}, "limitations": ["Synthetic fixture"]},
            regulatory=[],
            verification=[],
        )

    def review(self, run_id, digest, action, notes):
        self.reviews.append((run_id, digest, action, notes))
        self.status = "ACKNOWLEDGED"
        return self.run(run_id)

    def report(self, run_id):
        return ResearchReport(run=self.run(run_id), evidence=self.evidence(run_id))


def display(monkeypatch, api):
    monkeypatch.setattr(APIClient, "from_env", lambda: api)
    app = AppTest.from_file(str(APP), default_timeout=20)
    app.session_state["run_id"] = "a" * 32
    return app.run()


def test_good_case_skip_viewer_no_review_even_forged_session(monkeypatch):
    api = FakeAPI()
    app = display(monkeypatch, api)
    assert not app.exception
    assert any("search skipped" in item.value for item in app.info)
    assert not any(b.label == "Submit academic review" for b in app.button)
    app.session_state["role"] = "reviewer"
    app.run()
    assert not any(b.label == "Submit academic review" for b in app.button)
    assert api.reviews == []


def test_bad_case_three_alternatives_and_caveats(monkeypatch):
    app = display(monkeypatch, FakeAPI(predicted=1))
    assert not app.exception
    assert sum("Validated alternative" in item.value for item in app.markdown) == 3
    assert any("NOT_ESTABLISHED" in item.value for item in app.warning)
    assert any("Aggregate holdout" in item.value for item in app.warning)
    assert len(app.tabs) == 5


def test_reviewer_pending_explicit_submit_and_refresh_is_readonly(monkeypatch):
    api = FakeAPI(role="reviewer")
    app = display(monkeypatch, api)
    app.run()
    assert api.reviews == []
    submit = next(b for b in app.button if b.label == "Submit academic review")
    submit.click().run()
    assert not api.reviews
    assert any("Explicit acknowledgement" in e.value for e in app.error)
    app.checkbox[0].check()
    next(b for b in app.button if b.label == "Submit academic review").click().run()
    assert not app.exception
    assert len(api.reviews) == 1 and api.reviews[0][1] == "b" * 64
    assert any("ACKNOWLEDGED" in i.value for i in app.info)
    app.run()
    assert len(api.reviews) == 1


def test_unavailable_api_is_safe_empty_state(monkeypatch):
    api = FakeAPI()
    api.failed = True
    app = display(monkeypatch, api)
    assert not app.exception
    assert "API unavailable" in app.error[0].value
    assert not app.metric


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "http://example.com",
        "http://localhost@evil.test",
        "http://127.0.0.1/path",
        "http://localhost?token=bad",
    ],
)
def test_client_cannot_transmit_credentials_off_host(url):
    with pytest.raises(APIError):
        APIClient(url, "test-only-secret")


def test_client_does_not_follow_redirect_or_echo_error(monkeypatch):
    import httpx

    actual = httpx.Client
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(403, json={"error": "do not echo this secret"})

    monkeypatch.setattr(
        httpx, "Client", lambda **kw: actual(transport=httpx.MockTransport(handle), **kw)
    )
    with pytest.raises(APIError, match="cannot perform") as exc:
        APIClient("http://127.0.0.1:8000", "test-only-secret").me()
    assert "secret" not in str(exc.value)
    assert len(seen) == 1
