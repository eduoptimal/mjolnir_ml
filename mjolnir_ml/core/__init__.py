"""The frozen engine, policy, DSL, wire vocabulary, and content digests.

Import from this package, not from the repository root:

    from mjolnir_ml.core import DecisionModel, dsl, rule, RELEASE, DENY

Wire values (`RELEASE`, `ASK`, `DENY`, `ABSTAIN`) are the operational verdict
vocabulary. The engine's own verdict names (`ROUTE`, `ESCALATE`, `DENY`,
`ABSTAIN`, `VERDICTS`) remain in `mjolnir_ml.core.verdict`; only the non-colliding
engine names are re-exported here.
"""
from __future__ import annotations

from mjolnir_ml.core.verdict import (ESCALATE, ROUTE, Rule, UNSTATED,  # noqa: F401
                                     VERDICTS, Verdict, evaluate)
from mjolnir_ml.core.wire import (ABSTAIN_W, ASK, DENY_W, RANK,  # noqa: F401
                                  RELEASE, WIRE, project, strictest)
from mjolnir_ml.core.digest import estimator_digest  # noqa: F401
from mjolnir_ml.core.dsl import (DecisionPolicyBase, DslError,  # noqa: F401
                                 compile_class, dsl, rule)
from mjolnir_ml.core.policy import MODEL_FACTS, Policy, Statement  # noqa: F401
from mjolnir_ml.core.model import BindError, DecisionModel, Disposition  # noqa: F401

# The façade's DENY/ABSTAIN are the wire values, not the engine's.
DENY = DENY_W
ABSTAIN = ABSTAIN_W

__all__ = [
    "ABSTAIN",
    "ABSTAIN_W",
    "ASK",
    "BindError",
    "DENY",
    "DENY_W",
    "DecisionModel",
    "DecisionPolicyBase",
    "Disposition",
    "DslError",
    "ESCALATE",
    "MODEL_FACTS",
    "Policy",
    "RANK",
    "RELEASE",
    "ROUTE",
    "Rule",
    "Statement",
    "UNSTATED",
    "VERDICTS",
    "Verdict",
    "WIRE",
    "compile_class",
    "dsl",
    "estimator_digest",
    "evaluate",
    "project",
    "rule",
    "strictest",
]
