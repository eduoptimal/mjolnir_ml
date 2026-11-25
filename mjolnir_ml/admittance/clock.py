"""The clock: retention is fatal, and the horizon couples to the repeat budget.

Theorem 16: two retained observations of one cell with different values admit
no consistent hypothesis, so the cell is forbidden for as long as both are
kept; expiry restores it. Given a staleness cost `c_stale`, a forbidden-margin
cost `c_forbidden`, hazard `lam` and observation rate `rho`, the horizon that
minimises

    R(tau) = c_stale * lam * tau / 2 + c_forbidden / (rho * tau)

is `tau* = sqrt(2 c_forbidden / (c_stale lam rho))`.

Theorem 17: when each retained point must be re-observed `k` times inside the
window, `k*` and `tau*` do not separate; they solve a coupled fixed point, so a
system that fixes one budget from noise and the other from drift is wrong
wherever the two disagree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from mjolnir_ml.admittance.calculus import State, acquire, expire


@dataclass(frozen=True)
class Budget:
    k_star: float
    tau_star: float
    iterations: int
    converged: bool

    def as_dict(self) -> dict:
        return {"k_star": self.k_star, "tau_star": self.tau_star,
                "iterations": self.iterations, "converged": self.converged}


def _positive(**kw):
    for name, v in kw.items():
        if not isinstance(v, (int, float)) or v <= 0:
            raise ValueError(f"{name} must be a positive number")


def expiry_horizon(*, c_stale: float, c_forbidden: float, lam: float,
                   rho: float) -> float:
    """`tau*` from Theorem 16."""
    _positive(c_stale=c_stale, c_forbidden=c_forbidden, lam=lam, rho=rho)
    return math.sqrt(2.0 * c_forbidden / (c_stale * lam * rho))


def drift_risk(tau: float, *, c_stale: float, c_forbidden: float, lam: float,
               rho: float) -> float:
    """`R(tau)` from Theorem 16."""
    _positive(tau=tau, c_stale=c_stale, c_forbidden=c_forbidden, lam=lam,
              rho=rho)
    return c_stale * lam * tau / 2.0 + c_forbidden / (rho * tau)


def repeat_for_tau(tau: float, *, c_err: float, c_acq: float,
                   eta: float) -> float:
    """`k*(tau)`: the interior stationary repeat count at a fixed horizon."""
    _positive(tau=tau, c_err=c_err, c_acq=c_acq)
    c = _chernoff(eta)
    return max(1.0, math.log(c_err * c * tau / c_acq) / c)


def coupled_budgets(*, c_stale: float, c_forbidden: float, c_acq: float,
                    c_err: float, lam: float, eta: float,
                    tol: float = 1e-9, max_iter: int = 10000) -> Budget:
    """Solve the coupled fixed point of Theorem 17 by iteration."""
    _positive(c_stale=c_stale, c_forbidden=c_forbidden, c_acq=c_acq,
              c_err=c_err, lam=lam)
    c = _chernoff(eta)
    k, tau = 1.0, 1.0
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        k_new = max(1.0, math.log(max(c_err * c * tau / c_acq, 1.0 + 1e-15))
                    / c)
        tau_new = math.sqrt(
            2.0 * (c_acq * k_new + c_err * math.exp(-c * k_new))
            / (c_stale * lam))
        if abs(k_new - k) < tol and abs(tau_new - tau) < tol:
            k, tau = k_new, tau_new
            converged = True
            break
        k, tau = k_new, tau_new
    return Budget(k, tau, it, converged)


def _chernoff(eta: float) -> float:
    if not (0.0 < eta < 0.5):
        raise ValueError("eta must be in (0, 1/2) for repetition to help")
    return math.log(1.0 / (2.0 * math.sqrt(eta * (1.0 - eta))))


@dataclass(frozen=True)
class ExpiryClock:
    """Decides which observed cells have outlived the horizon."""

    horizon: float

    def __post_init__(self):
        _positive(horizon=self.horizon)

    def due(self, observed_at: dict, now: float) -> frozenset:
        return frozenset(cell for cell, t in observed_at.items()
                         if now - t > self.horizon)

    def expire(self, state: State, observed_at: dict, now: float) -> State:
        out = state
        for cell in self.due(observed_at, now):
            out = expire(out, cell)
        return out


def expired_cells(observed_at: dict, now: float, tau: float) -> frozenset:
    return ExpiryClock(tau).due(observed_at, now)


def retention_refutes(state: State, cell, first, second) -> dict:
    """Witness for Theorem 16: two retained values of one cell forbid it, and
    expiry restores the state."""
    both = acquire(acquire(state, cell, first), cell, second)
    restored = expire(both, cell)
    return {"refuted": not any(_consistent(h, both) for h in both.hypotheses),
            "retained_evidence": sorted(map(repr, both.evidence)),
            "restored_permitted": sorted(
                c for c in restored.cells
                if _agrees(restored, c))}


def _consistent(h, state) -> bool:
    return all(h[state.index(c)] == v for c, v in state.evidence)


def _agrees(state, cell) -> bool:
    i = state.index(cell)
    vals = {h[i] for h in state.hypotheses if _consistent(h, state)}
    return len(vals) == 1


__all__ = ["Budget", "expiry_horizon", "drift_risk", "repeat_for_tau",
           "coupled_budgets", "ExpiryClock", "expired_cells",
           "retention_refutes"]
