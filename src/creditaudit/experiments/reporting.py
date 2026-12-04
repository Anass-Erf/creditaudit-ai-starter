"""Derive shareable aggregate tables/plots from completed, hash-verified measurements."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from creditaudit.experiments.metrics import summarize
from creditaudit.explain import sha256_file


def render(directory: Path) -> dict:
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    if sha256_file(directory / "cases.jsonl") != summary["cases_sha256"]:
        raise ValueError("Per-case evidence changed")
    records = [json.loads(line) for line in (directory / "cases.jsonl").read_text().splitlines()]
    metrics = summarize(records)
    if metrics != summary["measurements"]:
        raise ValueError("Summary does not match raw measurements")
    fields = (
        "system",
        "unique_cases",
        "trials",
        "eligible_queries",
        "successful_queries",
        "coverage",
        "returned_candidates",
        "accepted_candidates",
        "rejected_candidates",
        "accepted_replay_passes",
        "routing_correct_trials",
        "complete_evidence_trials",
    )
    with (directory / "metrics.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for system in ("direct", "graph"):
            writer.writerow({"system": system, **{k: metrics[system][k] for k in fields[1:]}})
    table = [
        "| System | Trials | CF success / eligible | Mean workflow s | Median s | p95 s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for system in ("direct", "graph"):
        m, t = metrics[system], metrics[system]["workflow_seconds"]
        table.append(
            f"| {system} | {m['trials']} | {m['successful_queries']}/{m['eligible_queries']} "
            f"| {t['mean']:.6f} | {t['median']:.6f} | {t['p95']:.6f} |"
        )
    (directory / "tables.md").write_text("\n".join(table) + "\n")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(
        [
            [r["workflow_seconds"] for r in records if r["system"] == system]
            for system in ("direct", "graph")
        ],
        tick_labels=["Direct tools", "Graph + replay"],
    )
    ax.set_ylabel("Workflow time (seconds)")
    ax.set_title("Repeated serial measurements; not independent population samples")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(directory / "workflow_runtime.png", dpi=160)
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
