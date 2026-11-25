"""Exact binomial helpers behind the priced boundary and the repetition price.

Everything here is deterministic and stdlib-only. `clopper_pearson_lower` is
the one-sided exact lower bound on a proportion; `binomial_sf` is the exact
upper tail used by the majority-vote repetition budget (Theorem 15).
"""
from __future__ import annotations

import math


def binomial_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), exactly."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0, 1]")
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return sum(math.comb(n, i) * p ** i * (1.0 - p) ** (n - i)
               for i in range(k, n + 1))


def clopper_pearson_lower(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided exact lower confidence bound on a proportion.

    Solves ``P(Bin(n, p) >= k) = 1 - conf`` for ``p`` by bisection. For
    k = 1, n = 2 at 95% this returns ~0.0253 and for k = 10, n = 20 ~0.299,
    the two channels the monograph uses to show that a point estimate is not
    a bound (Theorem 12).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0 < conf < 1):
        raise ValueError("conf must be in (0, 1)")
    if k < 0 or k > n:
        raise ValueError("k must be in [0, n]")
    if k == 0:
        return 0.0
    alpha = 1.0 - conf
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if binomial_sf(k, n, mid) > alpha:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def majority_error(k: int, eta: float) -> float:
    """P(a majority of k queries errs) when each errs with rate eta < 1/2."""
    if k <= 0:
        raise ValueError("k must be positive")
    return binomial_sf(k // 2 + 1, k, eta)


__all__ = ["binomial_sf", "clopper_pearson_lower", "majority_error"]
