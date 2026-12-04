"""Single scientific adapter: serial local store plus the unchanged Phase 5 graph."""

from __future__ import annotations

import fcntl
import json
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from creditaudit.agents.graph import build_graph, inspect, resume, start
from creditaudit.agents.reports import scientific_payload
from creditaudit.agents.state import RunInput
from creditaudit.agents.tools import AuditTools
from creditaudit.api.schemas import (
    DISCLAIMER,
    Candidate,
    CreateRun,
    EvidenceResponse,
    Explanation,
    Finding,
    Principal,
    ResearchReport,
    ReviewRequest,
    RunResponse,
    Score,
)
from creditaudit.api.security import ServiceError
from creditaudit.audit import object_hash
from creditaudit.data import SCORING_FEATURES
from creditaudit.explain import reconstruct_split


class GraphService:
    def __init__(
        self,
        data: Path,
        artifacts: Path,
        store: Path,
        reviewer: str,
        *,
        trusted: bool = False,
        tools_factory=None,
        max_runs: int = 100,
    ):
        self.data, self.artifacts, self.store = Path(data), Path(artifacts), Path(store)
        root, target = self.artifacts.resolve(), self.store.resolve()
        if (
            target == root
            or root.is_relative_to(target)
            or (target.is_relative_to(root) and not target.is_relative_to(root / "application"))
        ):
            raise ValueError("Application store must not overlap prior phase artifacts")
        if self.store.is_symlink():
            raise ValueError("Symlink store refused")
        if not 1 <= max_runs <= 1000:
            raise ValueError("Run capacity out of bounds")
        self.max_runs, self.reviewer = max_runs, reviewer
        self.factory = tools_factory or (
            lambda: AuditTools(self.data, self.artifacts, trusted=trusted)
        )
        self.store.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.store.stat().st_mode & 0o077:
            raise ValueError("Application directory must have mode 0700")
        self.db = self.store / "application.sqlite"
        self.lockfile = self.store / "application.lock"
        for path in (self.db, self.lockfile):
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            os.close(fd)
            if path.stat().st_mode & 0o077:
                raise ValueError("Application files must have mode 0600")
        self.mutex = threading.Lock()
        with self.exclusive(), self.connection() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS app_runs (run_id TEXT PRIMARY KEY, "
                "thread_id TEXT UNIQUE, owner TEXT, request_key TEXT, row_id INTEGER, "
                "UNIQUE(owner,request_key))"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS app_reviews (run_id TEXT PRIMARY KEY, "
                "subject TEXT, role TEXT, action TEXT, timestamp TEXT, digest TEXT, notes TEXT)"
            )
        metadata = json.loads((self.artifacts / "metadata.json").read_text())
        _, holdout = reconstruct_split(self.data, metadata)
        self.holdout_ids = frozenset(int(i) for i in holdout.index)

    @contextmanager
    def exclusive(self):
        if not self.mutex.acquire(blocking=False):
            raise ServiceError(409, "SERVICE_BUSY")
        fd = None
        try:
            fd = os.open(self.lockfile, os.O_RDWR | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ServiceError(409, "SERVICE_BUSY") from None
            yield
        finally:
            if fd is not None:
                os.close(fd)
            self.mutex.release()

    @contextmanager
    def connection(self):
        if self.db.is_symlink():
            raise ServiceError(503, "STORE_UNAVAILABLE")
        conn = sqlite3.connect(self.db, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def graph(self):
        with self.connection() as conn:
            tools = self.factory()
            serde = JsonPlusSerializer(allowed_msgpack_modules=None, pickle_fallback=False)
            yield build_graph(tools, SqliteSaver(conn, serde=serde)), tools

    def lookup(self, run_id: str, principal: Principal) -> dict:
        if not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise ServiceError(404, "RUN_NOT_FOUND")
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM app_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None or (row["owner"] != principal.subject and principal.role != "reviewer"):
            raise ServiceError(404, "RUN_NOT_FOUND")
        return dict(row)

    def create(self, request: CreateRun, principal: Principal, request_key: str) -> RunResponse:
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", request_key):
            raise ServiceError(422, "INVALID_IDEMPOTENCY_KEY")
        if request.source_row_id not in self.holdout_ids:
            raise ServiceError(422, "NOT_HOLDOUT_ROW")
        with self.exclusive():
            with self.connection() as conn:
                prior = conn.execute(
                    "SELECT * FROM app_runs WHERE owner=? AND request_key=?",
                    (principal.subject, request_key),
                ).fetchone()
                if prior:
                    if prior["row_id"] != request.source_row_id:
                        raise ServiceError(409, "IDEMPOTENCY_CONFLICT")
                    with self.graph() as (graph, _):
                        return self.summary(inspect(graph, prior["thread_id"]))
                if conn.execute("SELECT count(*) FROM app_runs").fetchone()[0] >= self.max_runs:
                    raise ServiceError(429, "RUN_CAPACITY_REACHED")
                run_id, thread_id = uuid4().hex, uuid4().hex
                conn.execute(
                    "INSERT INTO app_runs VALUES(?,?,?,?,?)",
                    (run_id, thread_id, principal.subject, request_key, request.source_row_id),
                )
            with self.graph() as (graph, _):
                state = start(
                    graph,
                    RunInput(
                        run_id=run_id,
                        thread_id=thread_id,
                        source_row_id=request.source_row_id,
                        reviewer_id=self.reviewer,
                    ),
                )
            return self.summary(state)

    def read(self, run_id: str, principal: Principal, *, evidence=False):
        with self.exclusive():
            row = self.lookup(run_id, principal)
            with self.graph() as (graph, _):
                state = inspect(graph, row["thread_id"])
            if evidence == "report":
                return ResearchReport(run=self.summary(state), evidence=self.evidence(state))
            return self.evidence(state) if evidence else self.summary(state)

    def review(self, run_id: str, principal: Principal, request: ReviewRequest) -> RunResponse:
        if principal.role != "reviewer" or principal.subject != self.reviewer:
            raise ServiceError(403, "REVIEWER_REQUIRED")
        with self.exclusive():
            row = self.lookup(run_id, principal)
            with self.graph() as (graph, tools):
                state = inspect(graph, row["thread_id"])
                if (
                    state["human_review_status"] != "PENDING"
                    or state["workflow_status"] != "REVIEW_REQUIRED"
                ):
                    raise ServiceError(409, "REVIEW_NOT_PENDING")
                if state["reviewer_id"] != principal.subject:
                    raise ServiceError(409, "REVIEW_IDENTITY_MISMATCH")
                if request.evidence_sha256 != state["evidence_sha256"]:
                    raise ServiceError(409, "EVIDENCE_MISMATCH")
                timestamp = datetime.now(timezone.utc).isoformat()
                payload = {
                    "thread_id": row["thread_id"],
                    "run_id": run_id,
                    "reviewer_id": principal.subject,
                    "action": request.action,
                    "evidence_sha256": request.evidence_sha256,
                    "scope": "academic_research_findings_only",
                    "reviewed_at": timestamp,
                    "review_notes": request.notes,
                }
                try:
                    after = resume(graph, tools, row["thread_id"], payload)
                except ValueError:
                    raise ServiceError(409, "REVIEW_EVIDENCE_INVALID") from None
            # Checkpoint is authoritative if process exits before this secondary audit log write.
            with self.connection() as conn:
                conn.execute(
                    "INSERT INTO app_reviews VALUES(?,?,?,?,?,?,?)",
                    (
                        run_id,
                        principal.subject,
                        principal.role,
                        request.action,
                        timestamp,
                        request.evidence_sha256,
                        request.notes,
                    ),
                )
            return self.summary(after)

    @staticmethod
    def summary(state: dict) -> RunResponse:
        score = state.get("scoring_result")
        warnings = list(state["warnings"])
        warnings += [
            "Local demo identity only; no enterprise identity verification.",
            "Legal applicability remains unresolved; fairness is descriptive.",
        ]
        return RunResponse(
            run_id=state["run_id"],
            source_row_id=state["source_row_id"],
            workflow_status=state["workflow_status"],
            human_review_status=state["human_review_status"],
            counterfactual_status=state.get("counterfactual_status", "NOT_RUN"),
            score=Score(**{k: score[k] for k in Score.model_fields}) if score else None,
            evidence_sha256=state.get("evidence_sha256"),
            summary=state.get("synopsis", {}).get(
                "text", "Evidence incomplete; research review required."
            ),
            warnings=warnings,
            error_codes=[e["code"] for e in state["errors"]],
        )

    @staticmethod
    def evidence(state: dict) -> EvidenceResponse:
        if (
            not state.get("evidence_sha256")
            or object_hash(scientific_payload(state)) != state["evidence_sha256"]
        ):
            raise ServiceError(409, "EVIDENCE_UNAVAILABLE")
        explanation = state["explanation_result"]
        if set(explanation["grouped_contributions"]) != set(SCORING_FEATURES):
            raise ServiceError(409, "EVIDENCE_UNAVAILABLE")
        cf = state["counterfactual_result"]
        accepted = [c for c in cf.get("candidates", []) if c["accepted"]]
        candidates = [
            Candidate(
                candidate_id=identity,
                **{
                    k: c[k]
                    for k in (
                        "changed_fields",
                        "p_bad_before",
                        "p_bad_after",
                        "l0",
                        "actionability",
                    )
                },
            )
            for identity, c in zip(cf.get("accepted_ids", []), accepted, strict=True)
        ]
        report = EvidenceResponse(
            run_id=state["run_id"],
            evidence_sha256=state["evidence_sha256"],
            provenance={
                k: state["provenance"][k]
                for k in (
                    "dataset_sha256",
                    "policy_sha256",
                    "policy_version",
                    "background_sha256",
                    "settings",
                    "n_holdout",
                    "versions",
                )
            },
            explanation=Explanation(**{k: explanation[k] for k in Explanation.model_fields}),
            counterfactual_status=state["counterfactual_status"],
            candidates=candidates,
            counterfactual_limitations=cf.get("limitations", cf.get("reason", DISCLAIMER)),
            fairness=state["fairness_context"]["report"],
            regulatory=[
                Finding(**{k: r[k] for k in Finding.model_fields})
                for r in state["regulatory_findings"]["findings"]
            ],
            verification=state["verification_findings"],
        )
        report.provenance["model_sha256"] = state["provenance"]["artifact_hashes"][
            "baseline_logreg.joblib"
        ]

        # Fail closed on accidental future schema expansion containing private/raw fields.
        def check(value):
            if isinstance(value, dict):
                if set(value) & {
                    "age",
                    "personal_status_sex",
                    "reviewer_id",
                    "review_notes",
                    "thread_id",
                    "training_indices",
                    "holdout_indices",
                    "token",
                }:
                    raise ServiceError(409, "REDACTION_FAILED")
                for item in value.values():
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)

        check(report.model_dump())
        if len(report.model_dump_json().encode()) > 262144:
            raise ServiceError(409, "EVIDENCE_SIZE_LIMIT")
        return report
