"""Closed-set recovery: identify a label among a finite set of candidates.

The admission calculus is a closed-set machine. This module exposes the operator
the theory uses when the target is one of a declared finite set ``C``:

    readers   K : independent reviewer/model labels
    evidence  E : confirmed label facts (zero or one value for a single cell)
    posterior    counts of surviving readers by label
    credal set   {c in C : p(c) >= tau}
    recovery     argmax label, confidence, credal set, entropy, refuted flag

Exact claim recovery is not attempted. The output is the closed-set label or,
when the evidence leaves several labels plausible, the credal set.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from mjolnir_ml.admittance.calculus import State, version_space


@dataclass(frozen=True)
class Recovery:
    """The result of a closed-set judgement."""

    labels: tuple
    counts: tuple
    evidence: tuple
    tau: float
    label: object | None
    confidence: float
    credal_set: tuple
    set_size: int
    entropy: float
    n_survivors: int
    refuted: bool

    def as_dict(self) -> dict:
        return {
            "labels": list(self.labels),
            "counts": [[label, count] for label, count in self.counts],
            "evidence": list(self.evidence),
            "tau": self.tau,
            "label": self.label,
            "confidence": self.confidence,
            "credal_set": list(self.credal_set),
            "set_size": self.set_size,
            "entropy": self.entropy,
            "n_survivors": self.n_survivors,
            "refuted": self.refuted,
        }

    @property
    def digest(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, default=repr)
        return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()

    @property
    def informative(self) -> bool:
        return self.set_size > 1


def _validate(labels, tau):
    labels = tuple(labels)
    if not labels:
        raise ValueError("the closed set must be non-empty")
    if len(set(labels)) != len(labels):
        raise ValueError("the closed set must be unique")
    if not (0.0 < tau <= 1.0):
        raise ValueError("tau must be in (0, 1]")
    return labels


def posterior(readings, labels, *, evidence=()) -> dict:
    """Count surviving readers per label.

    A reading survives only if it matches every confirmed evidence value. Two
    distinct confirmed values are a contradiction and leave no survivors.
    """
    labels = _validate(labels, 0.5)
    evidence = tuple(evidence)
    for value in evidence:
        if value not in labels:
            raise ValueError(f"evidence {value!r} is not in the closed set")
    if len(set(evidence)) > 1:
        return {label: 0 for label in labels}
    allowed = set(evidence)
    counts = {label: 0 for label in labels}
    for reading in readings:
        if reading not in counts:
            raise ValueError(f"reading {reading!r} is not in the closed set")
        if allowed and reading not in allowed:
            continue
        counts[reading] += 1
    return counts


def recover(readings, labels, *, evidence=(), tau: float = 0.1) -> Recovery:
    """Recover the closed-set label, or the credal set when not sharp."""
    labels = _validate(labels, tau)
    counts = posterior(readings, labels, evidence=evidence)
    evidence = tuple(evidence)
    n = sum(counts.values())
    if n == 0:
        return Recovery(labels, tuple((l, 0) for l in labels), evidence, tau,
                        None, 0.0, (), 0, 0.0, 0, True)
    p = {label: counts[label] / n for label in labels}
    label = max(labels, key=lambda l: (counts[l], -labels.index(l)))
    credal = tuple(l for l in labels if p[l] >= tau)
    entropy = -sum(v * math.log2(v) for v in p.values() if v > 0)
    return Recovery(labels, tuple((l, counts[l]) for l in labels), evidence,
                    tau, label, p[label], credal, len(credal), entropy, n,
                    False)


def recover_from_state(state: State, cell, *, labels=None,
                       tau: float = 0.1) -> Recovery:
    """Closed-set recovery read off the survivors of an admission state.

    Counts are over unique survivors; if a reviewer's reading is duplicated the
    state's set semantics collapse it. Use `recover` with the raw reader list
    when reader multiplicity matters.
    """
    V = version_space(state)
    i = state.index(cell)
    values = [h[i] for h in V]
    if labels is None:
        labels = tuple(sorted(set(values), key=repr))
    if not V:
        labels = tuple(labels)
        return Recovery(labels, tuple((l, 0) for l in labels), (), tau,
                        None, 0.0, (), 0, 0.0, 0, True)
    return recover(values, labels, tau=tau)


__all__ = ["Recovery", "posterior", "recover", "recover_from_state"]
