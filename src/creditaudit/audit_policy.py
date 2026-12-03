"""Explicit research heuristics; none are legal fairness thresholds."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AuditPolicy:
    version: str = "holdout-audit-1.0"
    bootstrap_replicates: int = 500
    seed: int = 42
    confidence: float = 0.95
    min_group_n: int = 20
    min_class_n: int = 5
    public_min_n: int = 10
    disparity_warning: float = 0.10

    def __post_init__(self) -> None:
        if (
            type(self.bootstrap_replicates) is not int
            or not 20 <= self.bootstrap_replicates <= 2000
        ):
            raise ValueError("bootstrap_replicates must be an integer in 20..2000")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in 0..2**32-1")
        for value in (self.min_group_n, self.min_class_n, self.public_min_n):
            if type(value) is not int or value < 1:
                raise ValueError("Support/suppression counts must be positive integers")
        if not 0 < self.confidence < 1 or not 0 < self.disparity_warning <= 1:
            raise ValueError("Invalid confidence or descriptive disparity threshold")
