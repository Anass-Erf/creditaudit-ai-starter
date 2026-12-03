"""Specialized workers return state updates and sanitized action outcomes."""

from time import perf_counter

from creditaudit.agents.tools import IntegrityError, RecheckRequested


def worker(name: str, function):
    def invoke(state: dict) -> dict:
        start = perf_counter()
        trace = [*state["route_trace"], name]
        try:
            result = function(state)
            update = {
                **result,
                "completed": list(dict.fromkeys([*state["completed"], name])),
                "failure": None,
            }
            outcome = "PASS"
        except Exception as exc:
            # Do not persist exception messages: third-party messages can contain raw data.
            retryable = isinstance(exc, (TimeoutError, RecheckRequested))
            target = exc.node if isinstance(exc, RecheckRequested) else name
            code = "INTEGRITY_FAILURE" if isinstance(exc, IntegrityError) else "TOOL_FAILURE"
            failure = {
                "node": target,
                "code": str(exc) if isinstance(exc, IntegrityError) else code,
                "category": code,
                "exception_type": type(exc).__name__,
                "retryable": retryable,
            }
            update = {"failure": failure, "errors": [*state["errors"], failure]}
            if isinstance(exc, RecheckRequested):
                update["completed"] = [n for n in state["completed"] if n not in (target, "verify")]
            outcome = "FAIL"
        return {
            **update,
            "route_trace": trace,
            "timings": [
                *state["timings"],
                {"node": name, "outcome": outcome, "seconds": perf_counter() - start},
            ],
        }

    return invoke
