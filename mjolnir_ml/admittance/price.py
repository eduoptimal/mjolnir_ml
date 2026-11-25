"""The price: the priced boundary, the acquisition option value, the floors.

`D` is the zero-risk core (`calculus.permitted_set`). This module adds the
objects the monograph prices:

    priced_set        D_eps = {x : LCB_eps(x) >= 1 - c_abs/c_err}   (Thm 12)
    option_value      OV(x) = c_abs * E[permitted mass gained] - c_acq (Thm 17)
    mu_inexpressible  the mass no member of the class represents     (Thm 11)

`LCB_eps` is the one-sided exact (Clopper-Pearson) lower bound on the
probability that the plugged-in value is right. It is deliberately not a point
estimate: two channels with the same point estimate can fall on opposite sides
of the boundary, which is the content of Theorem 12.
"""
from __future__ import annotations

from dataclasses import dataclass

from mjolnir_ml.admittance._stats import clopper_pearson_lower
from mjolnir_ml.admittance.calculus import (
    State,
    permitted_set,
    version_space,
)


@dataclass(frozen=True)
class Price:
    """Declared costs. `c_err` is the price of a wrong permission."""

    c_err: float = 10.0
    c_abs: float = 2.0
    c_rev: float = 1.0
    c_acq: float = 1.0

    def __post_init__(self):
        for name in ("c_err", "c_abs", "c_rev", "c_acq"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or v < 0:
                raise ValueError(f"{name} must be a non-negative number")
        if self.c_err <= 0:
            raise ValueError("c_err must be > 0")

    @property
    def threshold(self) -> float:
        """The LCB cutoff `1 - c_abs/c_err`, clipped to [0, 1]."""
        return max(0.0, min(1.0, 1.0 - self.c_abs / self.c_err))


@dataclass(frozen=True)
class PricedBoundary:
    cells: frozenset
    threshold: float
    bounds: dict
    excluded: frozenset

    def as_dict(self) -> dict:
        return {"cells": sorted(self.cells, key=repr),
                "threshold": self.threshold,
                "bounds": dict(self.bounds),
                "excluded": sorted(self.excluded, key=repr)}


@dataclass(frozen=True)
class OptionValue:
    value: float
    expected_gain: float
    gains: dict

    def as_dict(self) -> dict:
        return {"value": self.value, "expected_gain": self.expected_gain,
                "gains": dict(self.gains)}


def one_sided_lower(k: int, n: int, conf: float = 0.95) -> float:
    return clopper_pearson_lower(k, n, conf)


def priced_set(counts, price: Price, *, conf: float = 0.95) -> PricedBoundary:
    """D_eps from per-cell `(correct, total)` evidence counts.

    `counts` maps a cell to a pair `(k, n)`; the cell is priced in when the
    one-sided lower bound on `k/n` clears `price.threshold`.
    """
    bounds = {}
    inside = set()
    excluded = set()
    for cell, (k, n) in counts.items():
        if n <= 0:
            bounds[cell] = 0.0
            excluded.add(cell)
            continue
        lcb = one_sided_lower(int(k), int(n), conf)
        bounds[cell] = lcb
        (inside if lcb >= price.threshold else excluded).add(cell)
    return PricedBoundary(frozenset(inside), price.threshold, bounds,
                          frozenset(excluded))


def _permitted_mass(hypotheses, cells) -> float:
    cells = tuple(cells)
    if not hypotheses or not cells:
        return 0.0
    n = len(cells)
    agree = sum(1 for i in range(n)
                if len({h[i] for h in hypotheses}) == 1)
    return agree / n


def option_value(state: State, cell, price: Price, *,
                 prior=None) -> OptionValue:
    """The exact option value of acquiring `cell` (Theorem 17 / X1).

    Enumerates the values the survivors allow at `cell`, restricts the version
    space to each, and prices the gain in permitted mass. Acquiring a refuted
    state gains nothing, so its option value is `-c_acq`.
    """
    V = version_space(state)
    cells = state.cells
    i = state.index(cell)
    if not V:
        return OptionValue(-price.c_acq, 0.0, {})
    base = _permitted_mass(V, cells)
    values = sorted({h[i] for h in V}, key=repr)
    gains = {}
    for v in values:
        sub = [h for h in V if h[i] == v]
        gains[v] = max(0.0, _permitted_mass(sub, cells) - base)
    if prior is None:
        weights = {v: 1.0 / len(values) for v in values}
    else:
        total = sum(prior.get(v, 0.0) for v in values)
        if total <= 0:
            raise ValueError("prior assigns no mass to any realised value")
        weights = {v: prior.get(v, 0.0) / total for v in values}
    expected = sum(weights[v] * gains[v] for v in values)
    return OptionValue(price.c_abs * expected - price.c_acq, expected, gains)


def mu_inexpressible(state: State, target) -> dict:
    """Mass of cells no member of the class can represent (Theorem 11).

    `target` is the true function, a tuple aligned with the state's cells.
    """
    target = tuple(target)
    if len(target) != len(state.cells):
        raise ValueError("target width does not match the cells")
    mass = 0.0
    cells = []
    n = len(state.cells)
    for i, cell in enumerate(state.cells):
        if all(h[i] != target[i] for h in state.hypotheses):
            mass += 1.0 / n
            cells.append(cell)
    return {"mass": mass, "cells": cells}


__all__ = ["Price", "PricedBoundary", "OptionValue", "one_sided_lower",
           "priced_set", "option_value", "mu_inexpressible"]
