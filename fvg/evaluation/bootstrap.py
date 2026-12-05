"""Group-aware bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def grouped_bootstrap_ci(
    values: Sequence[float],
    groups: Sequence[object],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    scores = np.asarray(values, dtype=float)
    if len(scores) != len(groups):
        raise ValueError("values and groups must have the same length.")
    if not scores.size:
        raise ValueError("Cannot bootstrap an empty collection.")
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    defined = np.isfinite(scores)
    scores, groups = scores[defined], [group for group, keep in zip(groups, defined, strict=True) if keep]
    if not scores.size:
        return {"estimate": float("nan"), "low": float("nan"), "high": float("nan"), "n_boot": n_boot}
    unique_groups = list(dict.fromkeys(groups))
    indices = {group: np.flatnonzero([item == group for item in groups]) for group in unique_groups}
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_boot):
        chosen = rng.choice(len(unique_groups), size=len(unique_groups), replace=True)
        sample = np.concatenate([indices[unique_groups[index]] for index in chosen])
        estimates.append(float(statistic(scores[sample])))
    alpha = (1 - confidence) / 2
    return {
        "estimate": float(statistic(scores)),
        "low": float(np.quantile(estimates, alpha)),
        "high": float(np.quantile(estimates, 1 - alpha)),
        "n_boot": n_boot,
        "num_groups": len(unique_groups),
        "num_values": int(scores.size),
    }
