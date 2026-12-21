"""Counterbalancing and descriptive paired intervals for the adviser study."""
from __future__ import annotations

from collections.abc import Sequence
import math
import random
from statistics import NormalDist, fmean


_NORMAL = NormalDist()


def normal_quantile(p: float) -> float:
    return _NORMAL.inv_cdf(p)


def wilson(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    z = normal_quantile(1 - (1 - confidence) / 2)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)

def williams_square(arms: int) -> list[list[int]]:
    """Williams design for an even number of arms: every arm follows every other exactly once."""
    if arms < 2 or arms % 2:
        raise ValueError("this construction needs an even number of arms")
    first, low, high = [0], 1, arms - 1
    while len(first) < arms:
        first.append(low)
        low += 1
        if len(first) < arms:
            first.append(high)
            high -= 1
    return [[(value + shift) % arms for value in first] for shift in range(arms)]


def williams_balanced(rows: Sequence[Sequence[int]]) -> bool:
    arms = len(rows[0])
    follows = {}
    for row in rows:
        if sorted(row) != list(range(arms)):
            return False
        for a, b in zip(row, row[1:]):
            follows[(a, b)] = follows.get((a, b), 0) + 1
    return all(follows.get((a, b), 0) == 1 for a in range(arms) for b in range(arms) if a != b)


def _percentile_interval(values: list[float], confidence: float) -> tuple[float, float]:
    ordered = sorted(values)
    count = len(ordered)
    alpha = 1 - confidence
    low_index = min(count - 1, max(0, int(math.floor(alpha / 2 * count))))
    high_index = min(count - 1, max(0, int(math.ceil((1 - alpha / 2) * count)) - 1))
    return ordered[low_index], ordered[high_index]


def bootstrap_mean(values: Sequence[float], *, replicates: int = 2000, seed: int = 0,
                   confidence: float = 0.95) -> dict:
    """Seeded percentile bootstrap interval for the mean of item scores."""
    items = list(values)
    n = len(items)
    if n == 0:
        return {"estimate": None, "reason": "no items", "n": 0}
    estimate = fmean(items)
    rng = random.Random(seed)
    means = [fmean([items[rng.randrange(n)] for _ in range(n)]) for _ in range(replicates)]
    low, high = _percentile_interval(means, confidence)
    return {"estimate": estimate, "low": low, "high": high, "n": n, "replicates": replicates, "seed": seed,
            "confidence": confidence, "method": "percentile bootstrap over items"}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], *, replicates: int = 2000, seed: int = 0,
                     confidence: float = 0.95) -> dict:
    """Seeded paired item bootstrap for mean(B - A).

    Items are resampled with replacement as pairs, so the interval respects the
    pairing. Deterministic for a given seed.
    """
    if len(a) != len(b):
        raise ValueError("paired sequences must have the same length")
    differences = [y - x for x, y in zip(a, b)]
    result = bootstrap_mean(differences, replicates=replicates, seed=seed, confidence=confidence)
    if result.get("estimate") is not None:
        result["method"] = "paired percentile bootstrap over items"
    return result
