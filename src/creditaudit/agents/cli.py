"""Local serial CLI: durable SQLite checkpoints, no services or network calls."""

import argparse
import json
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from creditaudit.agents.graph import build_graph, inspect, resume, start
from creditaudit.agents.reports import export_report
from creditaudit.agents.state import RunInput
from creditaudit.agents.tools import AuditTools
from creditaudit.audit import canonical_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline research-case audit; never a loan decision"
    )
    parser.add_argument("action", choices=("run", "inspect", "resume"))
    parser.add_argument("--thread-id", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--row-id", type=int)
    parser.add_argument("--reviewer-id", default="project-reviewer")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--review-json", type=Path)
    parser.add_argument("--trust-model", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/raw/german.data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/agentic"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/agentic/checkpoints.sqlite")
    )
    args = parser.parse_args()
    root = args.artifacts.resolve()
    # Confine all new files below the dedicated Phase 5 tree, including symlink resolution.
    for path in (args.out, args.checkpoint):
        if not path.resolve().is_relative_to(root / "agentic"):
            parser.error("Outputs/checkpoint must stay under <artifacts>/agentic")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    tools = AuditTools(args.data, args.artifacts, trusted=args.trust_model)
    try:
        with SqliteSaver.from_conn_string(str(args.checkpoint)) as saver:
            graph = build_graph(tools, saver)
            if args.action == "run":
                request = RunInput(
                    run_id=args.run_id,
                    thread_id=args.thread_id,
                    source_row_id=args.row_id,
                    reviewer_id=args.reviewer_id,
                    max_retries=args.max_retries,
                )
                if (args.out / request.run_id).exists():
                    raise ValueError("Run directory already exists")
                state = start(graph, request)
            elif args.action == "inspect":
                state = inspect(graph, args.thread_id)
            else:
                if args.review_json is None:
                    raise ValueError("--review-json containing explicit review input is required")
                state = resume(
                    graph, tools, args.thread_id, json.loads(args.review_json.read_text())
                )
            if args.action != "inspect":
                export_report(state, args.out / state["run_id"])
            print(
                canonical_json(
                    {
                        k: state.get(k)
                        for k in (
                            "run_id",
                            "thread_id",
                            "source_row_id",
                            "workflow_status",
                            "human_review_status",
                            "evidence_sha256",
                            "scoring_result",
                            "counterfactual_status",
                            "errors",
                            "route_trace",
                        )
                    }
                )
            )
            if state["workflow_status"] == "FAILED_REVIEW_REQUIRED":
                raise SystemExit(2)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Workflow rejected: {type(exc).__name__}\n")


if __name__ == "__main__":
    main()
