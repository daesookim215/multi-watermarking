"""Exact known-message tests and image-level 95% confidence intervals."""

from dataclasses import dataclass
from functools import lru_cache
from math import comb, sqrt
from statistics import NormalDist
from typing import Final

import numpy as np

from errors import ExperimentError

BOOTSTRAP_REPLICATES: Final = 1000


@dataclass(frozen=True, slots=True)
class MeanCI:
    mean: float
    ci: tuple[float, float]


@dataclass(frozen=True, slots=True)
class RateCI:
    rate: float
    ci: tuple[float, float]
    successes: int
    n: int


@lru_cache(maxsize=2)
def binomial_tails(n: int) -> tuple[float, ...]:
    denominator = 2**n
    tail = 0
    values = [0.0] * (n + 1)
    for k in range(n, -1, -1):
        tail += comb(n, k)
        values[k] = tail / denominator
    return tuple(values)


def match_score(decoded: str, reference: str) -> tuple[float, float]:
    if not reference or len(decoded) != len(reference) or set(decoded + reference) - {"0", "1"}:
        raise ExperimentError("Raw scoring requires two complete binary words of equal length")
    matches = sum(a == b for a, b in zip(decoded, reference, strict=True))
    return matches / len(reference), binomial_tails(len(reference))[matches]


def wilson(flags: list[bool]) -> RateCI:
    n = len(flags)
    if not n:
        raise ExperimentError("Cannot estimate a rate from zero observations")
    successes = sum(flags)
    p = successes / n
    z = NormalDist().inv_cdf(0.975)
    divisor = 1 + z * z / n
    center = (p + z * z / (2 * n)) / divisor
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / divisor
    return RateCI(p, (max(0.0, center - radius), min(1.0, center + radius)), successes, n)


def bootstrap_mean(values: list[float], seed: int) -> MeanCI:
    if not values:
        raise ExperimentError("Cannot bootstrap zero observations")
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 901]))
    # Resampling whole images preserves dependence among bits in each codeword.
    means = [float(rng.choice(array, size=len(array), replace=True).mean())
             for _ in range(BOOTSTRAP_REPLICATES)]
    low, high = np.quantile(means, [0.025, 0.975])
    return MeanCI(float(array.mean()), (float(low), float(high)))
