"""Application datasets and real-export loaders.

    from mjolnir_ml.datasets import pa_cases, ad_cases
    from mjolnir_ml.datasets.prior_auth import PriorAuthCase

Each domain owns one submodule and the schema a real export must satisfy. The
façade re-exports the loaders and constants; the domain classes stay in their
submodule when their names would collide (`Case` is ad-specific and is exported
here as `AdCase`; the prior-auth class is `PriorAuthCase`).
"""
from __future__ import annotations

from mjolnir_ml.datasets.ad_claims import (
    AD_SCHEMA,
    AD_VALUES,
    FAIL,
    PASS,
    AdCase,
    ad_calibration,
    ad_case,
    ad_cases,
    ad_cases_from_rows,
    ad_rows,
    ad_state,
    cases_from_rows,
)
from mjolnir_ml.datasets.prior_auth import (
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

__all__ = [
    "AD_SCHEMA",
    "AD_VALUES",
    "AdCase",
    "FAIL",
    "MET",
    "NOT_MET",
    "PASS",
    "PA_SCHEMA",
    "PA_VALUES",
    "PriorAuthCase",
    "ad_calibration",
    "ad_case",
    "ad_cases",
    "ad_cases_from_rows",
    "ad_rows",
    "ad_state",
    "cases_from_rows",
    "pa_calibration",
    "pa_case",
    "pa_cases",
    "pa_cases_from_rows",
    "pa_rows",
    "pa_state",
]
