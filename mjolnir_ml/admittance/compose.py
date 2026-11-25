"""Composition and the interface void (Theorems 8 and 9).

A component commits a non-empty *set* of plausible values at each permitted
cell. Chaining A then B is sound exactly off the interface void: every value A
still allows must lie in B's permitted set, and the chain's commitment must
collapse to a singleton.

    S_{B.A}(x) = union_{y in S_A(x)} S_B(y)
    D_{B.A}    = {x in D_A : S_A(x) subseteq D_B and |S_{B.A}(x)| = 1}

A downstream collapser can heal an upstream ambiguity — two plausible
intermediates that B maps to the same output — which is why priced composition
is not a function of the priced parts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from mjolnir_ml.admittance.calculus import State, permitted_set, version_space


@dataclass(frozen=True)
class Component:
    """A component over `cells`, committing sets of values on `permitted`."""

    name: str
    cells: tuple
    permitted: frozenset
    commitment: tuple = ()          # ((cell, frozenset(values)), ...)

    def __post_init__(self):
        cells = tuple(self.cells)
        if len(set(cells)) != len(cells):
            raise ValueError("component cells must be unique")
        perm = frozenset(self.permitted)
        if not perm <= frozenset(cells):
            raise ValueError("permitted must be a subset of the cells")
        commit = dict(self.commitment)
        for cell in perm:
            if not commit.get(cell):
                raise ValueError(f"permitted cell {cell!r} needs a non-empty "
                                 f"commitment")
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "permitted", perm)
        object.__setattr__(self, "commitment",
                           tuple((c, frozenset(commit[c])) for c in cells
                                 if c in commit))

    def commit(self, cell) -> frozenset:
        for c, vs in self.commitment:
            if c == cell:
                return vs
        return frozenset()

    @classmethod
    def of(cls, name, cells, permitted, commitment) -> "Component":
        return cls(name, tuple(cells), frozenset(permitted),
                   tuple((c, frozenset(v)) for c, v in commitment.items()))

    def as_dict(self) -> dict:
        return {"name": self.name, "cells": list(self.cells),
                "permitted": sorted(self.permitted, key=repr),
                "commitment": {c: sorted(vs, key=repr)
                               for c, vs in self.commitment}}


def component_from_state(state: State, name: str) -> Component:
    """Read a component off a calculus state: D is the permitted set, and each
    cell commits the values its survivors still allow."""
    V = version_space(state)
    commitment = {}
    for i, cell in enumerate(state.cells):
        vals = frozenset(h[i] for h in V)
        if vals:
            commitment[cell] = vals
    return Component.of(name, state.cells, permitted_set(state), commitment)


def compose(a: Component, b: Component, *, name=None) -> Component:
    """The chain B after A (Theorem 8)."""
    permitted = set()
    commit = {}
    for x in a.cells:
        if x not in a.permitted:
            continue
        s_a = a.commit(x)
        if not s_a or not s_a <= b.permitted:
            continue
        union = set()
        for y in s_a:
            union |= set(b.commit(y))
        if len(union) == 1:
            permitted.add(x)
            commit[x] = frozenset(union)
    return Component.of(name or f"{b.name}.{a.name}", a.cells,
                        permitted, commit)


def interface_void(a: Component, b: Component) -> frozenset:
    """Cells in D_A whose commitment reaches B, but where the chain is
    nevertheless forbidden. The void is created by neither component."""
    chain = compose(a, b)
    blocked = {x for x in a.permitted
               if a.commit(x) & b.permitted} - set(chain.permitted)
    return frozenset(blocked)


def heals(b: Component, x_values) -> bool:
    """True when B collapses the set `x_values` to a single output."""
    union = set()
    for y in x_values:
        union |= set(b.commit(y))
    return len(union) == 1


__all__ = ["Component", "component_from_state", "compose", "interface_void",
           "heals"]
