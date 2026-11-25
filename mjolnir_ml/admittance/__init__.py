"""Admission calculus: permission under evidence, with a price.

The package is a direct transcription of the monograph. Read it in this order:

    calculus  State (K, E), the judgement Admit(x) => {rel, rev, den, abs},
              the four moves, the discrimination graph and canonical form
    price     D_eps (one-sided bound), acquisition option value, the floors
    compose   the interface void, cancellation, the non-commuting chain
    clock     retention is fatal; tau* and the coupled repeat budget
    diagnosis the impossibility, and the gate that prices the escape
"""
from __future__ import annotations

from mjolnir_ml.admittance.calculus import (
    ABS,
    DEN,
    REL,
    REV,
    VERDICTS,
    Ruling,
    State,
    acquire,
    admit,
    admit_all,
    coarsen,
    creation_source,
    discrimination_edges,
    expire,
    explain,
    extend,
    forbidden_margin,
    hitting_sets,
    is_complete_multipartite,
    is_refuted,
    permitted_set,
    permitted_value,
    permission_is_independence,
    realized_values,
    restrict,
    separators,
    to_wire,
    total_permission,
    version_space,
)
from mjolnir_ml.admittance.datasets import (
    AD_SCHEMA,
    AD_VALUES,
    FAIL,
    PASS,
    Case,
    ad_calibration,
    ad_case,
    ad_cases,
    ad_rows,
    ad_state,
    cases_from_rows,
)
from mjolnir_ml.admittance.prior_auth import (
    MET,
    NOT_MET,
    PA_SCHEMA,
    PA_VALUES,
    PriorAuthCase,
    pa_calibration,
    pa_case,
    pa_cases,
    pa_cases_from_rows,
    pa_rows,
    pa_state,
)
from mjolnir_ml.admittance.clock import (
    Budget,
    ExpiryClock,
    coupled_budgets,
    drift_risk,
    expired_cells,
    expiry_horizon,
    repeat_for_tau,
    retention_refutes,
)
from mjolnir_ml.admittance.compose import (
    Component,
    component_from_state,
    compose,
    heals,
    interface_void,
)
from mjolnir_ml.admittance.diagnosis import (
    GrowthDecision,
    diagnose_refutation,
    majority_k,
)
from mjolnir_ml.admittance.price import (
    OptionValue,
    Price,
    PricedBoundary,
    mu_inexpressible,
    one_sided_lower,
    option_value,
    priced_set,
)
from mjolnir_ml.admittance.render import (
    GraphView,
    graph_view,
    to_ascii,
    to_dot,
    to_figure,
    to_image,
    to_mermaid,
    to_png_bytes,
    visualize,
)

__all__ = [
    "ABS", "DEN", "REL", "REV", "VERDICTS",
    "Ruling", "State", "version_space", "is_refuted", "realized_values",
    "permitted_set", "forbidden_margin", "permitted_value",
    "total_permission", "discrimination_edges", "is_complete_multipartite",
    "permission_is_independence", "hitting_sets", "separators", "admit",
    "admit_all", "to_wire", "acquire", "expire", "extend", "restrict",
    "coarsen", "creation_source", "explain",
    "Price", "PricedBoundary", "OptionValue", "one_sided_lower",
    "priced_set", "option_value", "mu_inexpressible",
    "Component", "component_from_state", "compose", "interface_void", "heals",
    "Budget", "ExpiryClock", "expiry_horizon", "drift_risk", "repeat_for_tau",
    "coupled_budgets", "expired_cells", "retention_refutes",
    "GrowthDecision", "majority_k", "diagnose_refutation",
    "GraphView", "graph_view", "to_ascii", "to_mermaid", "to_dot",
    "to_figure", "to_image", "to_png_bytes", "visualize",
    "PASS", "FAIL", "AD_VALUES", "AD_SCHEMA", "Case", "ad_cases", "ad_case",
    "ad_state", "ad_rows", "ad_calibration", "cases_from_rows",
    "MET", "NOT_MET", "PA_VALUES", "PA_SCHEMA", "PriorAuthCase",
    "pa_cases", "pa_case", "pa_state", "pa_rows", "pa_calibration",
    "pa_cases_from_rows",
]
