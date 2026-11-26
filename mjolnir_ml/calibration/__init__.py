"""Trust and risk calibration.

    from mjolnir_ml.calibration import Kappa, fit_kappa, RiskIndex, crc_threshold
"""
from __future__ import annotations

from mjolnir_ml.calibration.calibration import (
    REGRESSOR_METHODS,
    AdaptiveKappa,
    CalibrationError,
    Kappa,
    fit_kappa,
)
from mjolnir_ml.calibration.risk import (
    RiskError,
    RiskIndex,
    adverse_event,
    crc_threshold,
    crc_thresholds,
    fit_risk_index,
)
from mjolnir_ml.calibration.regime import (
    MultivariateRegimeFloor,
    RegimeError,
)

__all__ = [
    "AdaptiveKappa",
    "CalibrationError",
    "Kappa",
    "MultivariateRegimeFloor",
    "REGRESSOR_METHODS",
    "RegimeError",
    "RiskError",
    "RiskIndex",
    "adverse_event",
    "crc_threshold",
    "crc_thresholds",
    "fit_kappa",
    "fit_risk_index",
]
