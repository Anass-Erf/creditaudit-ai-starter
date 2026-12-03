"""Finite supervisor policy; expensive DiCE is never retried by the supervisor."""

ORDER = ("intake", "score", "explanation", "counterfactual", "fairness", "regulatory", "verify")
RETRYABLE = frozenset({"score", "explanation", "fairness", "regulatory", "verify"})


def supervisor(state: dict) -> dict:
    update = {"route_trace": [*state["route_trace"], "supervisor"]}
    failure = state.get("failure")
    if failure:
        node = failure["node"]
        used = state["retry_counts"].get(node, 0)
        if failure["retryable"] and node in RETRYABLE and used < state["max_retries"]:
            update.update(
                next_node=node, retry_counts={**state["retry_counts"], node: used + 1}, failure=None
            )
        else:
            update.update(
                next_node="stop",
                workflow_status="FAILED_REVIEW_REQUIRED",
                warnings=[*state["warnings"], "RECHECK_EXHAUSTED_OR_NOT_PERMITTED"],
            )
        return update
    for node in ORDER:
        if node in state["completed"]:
            continue
        if node == "counterfactual" and state["scoring_result"]["predicted_class"] == 0:
            update.update(
                counterfactual_status="NOT_APPLICABLE",
                counterfactual_result={
                    "accepted_count": 0,
                    "accepted_ids": [],
                    "evidence_id": "counterfactual",
                    "reason": "Already predicted class 0; no loan approval",
                },
                completed=[*state["completed"], "counterfactual"],
                next_node="fairness",
            )
            return update
        update["next_node"] = node
        return update
    update["next_node"] = "synthesis"
    return update
