"""The admission calculus: permission as containment, priced by a default.

This module is a direct transcription of the monograph's judgement

    Gamma |- Admit(x) => v ,     v in {rel, rev, den, abs}

over a finite, enumerable state ``Gamma = (K, E)``: a class ``K`` of hypotheses
(functions from cells to values) and an evidence set ``E`` (a set of observed
cell/value pairs, possibly contradictory).

The four structural moves are implemented as pure functions on ``State``:

    acquire(state, cell, value)   E |-> E union {(cell, value)}
    expire(state, cell[, value])  E |-> E minus a pair
    extend(state, hypothesis)     K |-> K union {hypothesis}
    restrict(state, hypotheses)   K |-> K intersect hypotheses

`coarsen` is the query map ``Q' = phi . Q``; it is one of the two sources
outside the calculus (Corollary 4), and is offered explicitly rather than
smuggled into a state move.

The judgement fixes only ``x in D  <=>  Admit(x) = rel``. Off ``D`` the default
is exclusion; this module implements that default as an ordered rule:

    rel   the survivors agree at x (x in D)
    den   the version space is empty (refuted; nothing can be asserted)
    rev   x is undetermined but an observable cell separates the survivors
    abs   x is undetermined and no observation in the channel can separate them

`rev` is the deferral the calculus routes; `abs` is the channel-bound residual
of Corollary 3, not a timidity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

REL = "rel"
REV = "rev"
DEN = "den"
ABS = "abs"
VERDICTS = (REL, REV, DEN, ABS)

_WIRE = {REL: "release", REV: "ask", DEN: "deny", ABS: "abstain"}


@dataclass(frozen=True)
class Ruling:
    """One judgement ``Gamma |- Admit(cell) => verdict``."""

    cell: object
    verdict: str
    value: object | None = None
    reason: str = ""

    def as_dict(self) -> dict:
        return {"cell": self.cell, "verdict": self.verdict,
                "value": self.value, "reason": self.reason}


@dataclass(frozen=True)
class State:
    """A finite state ``Gamma = (K, E)``.

    cells       the ordered cells of X
    hypotheses  the class K, each a tuple of values aligned with `cells`
    evidence    E, a set of (cell, value) pairs (a partial section; two pairs
                on one cell with different values are a contradiction)
    """

    cells: tuple
    hypotheses: frozenset
    evidence: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        cells = tuple(self.cells)
        if len(set(cells)) != len(cells):
            raise ValueError("cells must be unique")
        hyps = frozenset(tuple(h) for h in self.hypotheses)
        for h in hyps:
            if len(h) != len(cells):
                raise ValueError(
                    f"hypothesis {h!r} has {len(h)} values for "
                    f"{len(cells)} cells")
        ev = frozenset((c, v) for c, v in self.evidence)
        for c, _ in ev:
            if c not in cells:
                raise ValueError(f"evidence cell {c!r} is not in the state "
                                 f"cells")
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "hypotheses", hyps)
        object.__setattr__(self, "evidence", ev)

    @classmethod
    def of(cls, cells, hypotheses, evidence=()) -> "State":
        return cls(tuple(cells), frozenset(tuple(h) for h in hypotheses),
                   frozenset((c, v) for c, v in evidence))

    def visualize(self, cell=None, *, path=None, **params):
        """Render G_cell as a matplotlib Figure (optional `path` saves it).

        Pass matplotlib-style `figsize=(w, h)`, `dpi=`, `style=`, plus the
        diagram knobs `node_size`, `fontsize`, `edge_labels`, `title`.
        """
        from mjolnir_ml.admittance.render import to_image
        return to_image(self, cell, path=path, **params)

    def index(self, cell) -> int:
        try:
            return self.cells.index(cell)
        except ValueError as ex:
            raise KeyError(f"unknown cell {cell!r}") from ex


# ------------------------------------------------------------ version space --
def version_space(state: State) -> frozenset:
    """V(Gamma) = {h in K : h is consistent with every pair in E}."""
    pairs = [(state.index(c), v) for c, v in state.evidence]
    return frozenset(h for h in state.hypotheses
                     if all(h[i] == v for i, v in pairs))


def is_refuted(state: State) -> bool:
    """V(Gamma) = empty. Refutation is absorbing (Theorem 5)."""
    return not version_space(state)


def realized_values(state: State, cell) -> frozenset:
    """{h(cell) : h in V}; empty when the state is refuted."""
    i = state.index(cell)
    return frozenset(h[i] for h in version_space(state))


def _permitted_of(hypotheses, cells) -> frozenset:
    cells = tuple(cells)
    if not hypotheses:
        return frozenset()
    out = []
    for i, cell in enumerate(cells):
        if len({h[i] for h in hypotheses}) == 1:
            out.append(cell)
    return frozenset(out)


def permitted_set(state: State) -> frozenset:
    """D(Gamma) = {x : |{h(x) : h in V}| = 1}; empty when V is empty."""
    return _permitted_of(version_space(state), state.cells)


def forbidden_margin(state: State) -> frozenset:
    return frozenset(state.cells) - permitted_set(state)


def permitted_value(state: State, cell) -> object:
    i = state.index(cell)
    values = {h[i] for h in version_space(state)}
    if len(values) != 1:
        raise ValueError(f"cell {cell!r} is not permitted "
                         f"(realised values: {sorted(values, key=repr)})")
    return next(iter(values))


def total_permission(state: State) -> bool:
    """Corollary 2: permission is total iff the survivors are identical."""
    return permitted_set(state) == frozenset(state.cells)


# --------------------------------------------------- discrimination graphs --
def _edges(hypotheses, i) -> frozenset:
    hs = list(hypotheses)
    return frozenset(frozenset((a, b))
                     for a, b in combinations(range(len(hs)), 2)
                     if hs[a][i] != hs[b][i])


def discrimination_edges(hypotheses, cells, cell) -> frozenset:
    """Edges of G_x: pairs of hypotheses that disagree at `cell`."""
    cells = tuple(cells)
    i = cells.index(cell)
    return _edges(list(hypotheses), i)


def is_complete_multipartite(hypotheses, cells, cell) -> bool:
    """True iff G_x is the complement of the value-class partition (Thm 2)."""
    hs = list(hypotheses)
    if len(hs) < 2:
        return True
    i = tuple(cells).index(cell)
    edges = _edges(hs, i)
    want = frozenset(frozenset((a, b))
                     for a, b in combinations(range(len(hs)), 2)
                     if hs[a][i] != hs[b][i])
    return edges == want


def permission_is_independence(state: State, cell) -> bool:
    """Proposition 2: x in D iff V is independent in G_x."""
    V = version_space(state)
    i = state.index(cell)
    return not any(h1[i] != h2[i] for h1, h2 in combinations(V, 2))


def hitting_sets(hypotheses, cells, cell, candidates=None) -> list:
    """Minimal sets of cells that hit every x-edge (the separators).

    A set S hits every edge of G_x iff observing S determines `cell` given the
    class. `{cell}` itself always hits; the sets not containing `cell` are the
    instruments of the causal vocabulary.
    """
    cells = tuple(cells)
    hs = list(hypotheses)
    if len(hs) < 2:
        return []
    i = cells.index(cell)
    edges = [e for e in combinations(range(len(hs)), 2)
             if hs[e[0]][i] != hs[e[1]][i]]
    if not edges:
        return []
    cand = list(range(len(cells))) if candidates is None else \
        [cells.index(c) for c in candidates]

    def hits(combo):
        return all(any(hs[a][u] != hs[b][u] for u in combo)
                   for a, b in edges)

    found: list = []
    for r in range(1, len(cand) + 1):
        for combo in combinations(cand, r):
            if any(set(prev) <= set(combo) for prev in found):
                continue
            if hits(combo):
                found.append(combo)
    return [tuple(cells[u] for u in combo) for combo in found]


def separators(hypotheses, cells, cell, candidates=None) -> list:
    """Instruments: minimal hitting sets that do not include `cell`."""
    return [s for s in hitting_sets(hypotheses, cells, cell, candidates)
            if cell not in s]


# --------------------------------------------------------------- judgement --
def admit(state: State, cell, *, channel=None) -> Ruling:
    """Emit the verdict for `cell` under `state`.

    `channel` is the set of cells the evidence channel can still observe
    (default: every cell). It only changes the off-D verdict: an undetermined
    cell is `rev` when some observation in the channel separates the
    survivors, and `abs` when none does (channel-relative completeness).
    """
    state.index(cell)
    V = version_space(state)
    i = state.index(cell)
    values = {h[i] for h in V}
    if not V:
        return Ruling(cell, DEN, None, "refuted:version-space-empty")
    if len(values) == 1:
        return Ruling(cell, REL, next(iter(values)), "determined")

    observable = set(state.cells) if channel is None else set(channel)
    for c in observable:
        state.index(c)
    hits = [s for s in hitting_sets(V, state.cells, cell)
            if set(s) <= observable]
    if hits:
        best = min(hits, key=lambda s: (len(s), tuple(map(str, s))))
        return Ruling(cell, REV, None,
                      "defer:observation " + ",".join(map(str, best)) +
                      " would determine it")
    return Ruling(cell, ABS, None,
                  "channel-bound:no separating observation in the channel")


def admit_all(state: State, *, channel=None) -> dict:
    return {c: admit(state, c, channel=channel) for c in state.cells}


def to_wire(ruling) -> str:
    """Map a ruling onto the package's wire vocabulary."""
    v = ruling.verdict if isinstance(ruling, Ruling) else ruling
    if v not in _WIRE:
        raise ValueError(f"unknown verdict {v!r}")
    return _WIRE[v]


# -------------------------------------------------------------------- moves --
def acquire(state: State, cell, value) -> State:
    """Acq: observe `cell` as `value` (E grows)."""
    state.index(cell)
    return State(state.cells, state.hypotheses,
                 state.evidence | frozenset({(cell, value)}))


def expire(state: State, cell, value=None) -> State:
    """Exp: remove one observed pair (or every pair at `cell`)."""
    state.index(cell)
    if value is None:
        kept = frozenset(p for p in state.evidence if p[0] != cell)
    else:
        kept = state.evidence - frozenset({(cell, value)})
    return State(state.cells, state.hypotheses, kept)


def extend(state: State, hypothesis) -> State:
    """Ext: add a hypothesis to the class."""
    h = tuple(hypothesis)
    if len(h) != len(state.cells):
        raise ValueError("hypothesis width does not match the cells")
    return State(state.cells, state.hypotheses | frozenset({h}),
                 state.evidence)


def restrict(state: State, hypotheses) -> State:
    """Class restriction (permission-preserving while the class survives)."""
    keep = frozenset(tuple(h) for h in hypotheses)
    return State(state.cells, state.hypotheses & keep, state.evidence)


def coarsen(state: State, mapping) -> State:
    """Query coarsening Q' = phi . Q (one of the two outside-calculus sources)."""
    cells = state.cells
    hyps = frozenset(tuple(mapping[v] for v in h) for h in state.hypotheses)
    ev = frozenset((c, mapping[v]) for c, v in state.evidence)
    return State(cells, hyps, ev)


def creation_source(before: State, after: State) -> str:
    """Classify the source of a change (Theorem 10, Corollaries 4-5).

    Returns one of: none, acquisition, expiry, acquisition+expiry,
    extension, restriction, replacement, mixed, coarsening. Coarsening is not
    detectable from the two states alone; it is reported by `coarsen` callers.
    """
    ev_same = before.evidence == after.evidence
    cl_same = before.hypotheses == after.hypotheses
    if ev_same and cl_same:
        return "none"
    if cl_same:
        if after.evidence < before.evidence:
            return "expiry"
        if before.evidence < after.evidence:
            return "acquisition"
        return "acquisition+expiry"
    if ev_same:
        if before.hypotheses < after.hypotheses:
            return "extension"
        if after.hypotheses < before.hypotheses:
            return "restriction"
        return "replacement"
    return "mixed"


# ------------------------------------------------------------------- report --
def explain(state: State, cell, *, channel=None) -> dict:
    """Everything the judgement reads, for inspection."""
    V = version_space(state)
    i = state.index(cell)
    ruling = admit(state, cell, channel=channel)
    return {
        "cell": cell,
        "verdict": ruling.verdict,
        "value": ruling.value,
        "reason": ruling.reason,
        "version_space": len(V),
        "realized": sorted({h[i] for h in V}, key=repr),
        "permitted_set": sorted(permitted_set(state), key=repr),
        "edges": len(discrimination_edges(V, state.cells, cell)),
        "hitting_sets": hitting_sets(V, state.cells, cell),
    }


__all__ = ["REL", "REV", "DEN", "ABS", "VERDICTS", "Ruling", "State",
           "version_space", "is_refuted", "realized_values", "permitted_set",
           "forbidden_margin", "permitted_value", "total_permission",
           "discrimination_edges", "is_complete_multipartite",
           "permission_is_independence", "hitting_sets", "separators",
           "admit", "admit_all", "to_wire", "acquire", "expire", "extend",
           "restrict", "coarsen", "creation_source", "explain"]
