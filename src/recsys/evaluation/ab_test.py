"""Compare supplied metric samples with Welch's t-test and bootstrap intervals.

The command-line example uses synthetic per-user Recall@10 samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class ABResult:
    metric: str
    control_mean: float
    treatment_mean: float
    lift_pct: float
    p_value: float
    significant: bool

    def __str__(self) -> str:
        flag = "significant" if self.significant else "not significant"
        return (
            f"{self.metric}: control={self.control_mean:.4f} "
            f"treatment={self.treatment_mean:.4f} "
            f"lift={self.lift_pct:+.1f}% (p={self.p_value:.4f}, {flag})"
        )


def compare(
    control: np.ndarray, treatment: np.ndarray, metric: str, alpha: float = 0.05
) -> ABResult:
    """Welch's t-test on per-user metric arrays plus relative lift."""
    c_mean, t_mean = float(np.mean(control)), float(np.mean(treatment))
    _, p = stats.ttest_ind(treatment, control, equal_var=False)
    lift = (t_mean - c_mean) / c_mean * 100 if c_mean else 0.0
    return ABResult(metric, c_mean, t_mean, lift, float(p), bool(p < alpha))


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def main() -> None:  # pragma: no cover - CLI entry point
    # Demonstration on synthetic per-user Recall@10 samples.
    rng = np.random.default_rng(0)
    control = rng.normal(0.35, 0.1, 5000).clip(0, 1)
    treatment = rng.normal(0.41, 0.1, 5000).clip(0, 1)
    print("Synthetic A/B demonstration")
    result = compare(control, treatment, "recall@10")
    print(result)
    print("95% CI (treatment):", bootstrap_ci(treatment))


if __name__ == "__main__":
    main()
