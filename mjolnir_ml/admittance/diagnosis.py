"""Diagnosis: the state alone cannot decide insufficiency from channel noise.

Theorem 14: two worlds — a correct class on a noisy channel, and a wrong class
on a sound channel — admit the same state but require opposite verdicts, so no
rule that reads only the state can diagnose. Theorem 15 prices the escape: a
channel model or a repetition budget.

This module is the gate. From a refuted state it refuses to license growth
unless the caller supplies a channel error rate and a repetition count that
meets `k_min(delta, eta)`; otherwise the honest answer is "no position".
"""
from __future__ import annotations

from dataclasses import dataclass

from mjolnir_ml.admittance._stats import majority_error
from mjolnir_ml.admittance.calculus import State, is_refuted


@dataclass(frozen=True)
class GrowthDecision:
    allowed: bool
    reason: str
    k_min: int | None = None
    repetition: int | None = None

    def as_dict(self) -> dict:
        return {"allowed": self.allowed, "reason": self.reason,
                "k_min": self.k_min, "repetition": self.repetition}


def majority_k(delta: float, eta: float) -> int:
    """Smallest odd `k` with P(a majority of k queries errs) <= delta."""
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0, 1)")
    if not (0.0 < eta < 0.5):
        raise ValueError("eta must be in (0, 1/2)")
    k = 1
    while majority_error(k, eta) > delta:
        k += 2
    return k


def diagnose_refutation(state: State, *, channel_noise: float | None = None,
                        repetition: int | None = None,
                        delta: float = 0.05) -> GrowthDecision:
    """May we grow the class (or re-observe) after a refutation?

    Without a channel model and a repetition budget the answer is no: the
    state does not distinguish `insufficiency` from `noise` (Theorem 14).
    """
    if not is_refuted(state):
        raise ValueError("diagnosis is only well-posed on a refuted state")
    if channel_noise is None and repetition is None:
        return GrowthDecision(
            False,
            "diagnostic impossibility: the state alone cannot distinguish a "
            "wrong class from a noisy channel (Theorem 14)")
    if channel_noise is None:
        return GrowthDecision(
            False,
            "a repetition count without a channel model does not set k_min",
            None, repetition)
    k_min = majority_k(delta, channel_noise)
    if repetition is None:
        return GrowthDecision(
            False, f"channel modelled (eta={channel_noise:g}); supply at least "
                   f"k_min={k_min} repeated queries", k_min, None)
    if repetition < k_min:
        return GrowthDecision(
            False, f"repetition {repetition} < k_min={k_min} at "
                   f"eta={channel_noise:g}, delta={delta:g}",
            k_min, repetition)
    return GrowthDecision(
        True, f"channel modelled and repeated {repetition} >= k_min={k_min}",
        k_min, repetition)


__all__ = ["GrowthDecision", "majority_k", "diagnose_refutation"]
