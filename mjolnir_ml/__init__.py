"""mjolnir_ml — functional subpackages; the root is a version marker only.

Import from the functional entry point:

    from mjolnir_ml.core import DecisionModel, dsl, rule
    from mjolnir_ml.calibration import Kappa, fit_kappa
    from mjolnir_ml.release import Costs, RiskControlledReleaseGate
    from mjolnir_ml.warrant import WarrantLedger
    from mjolnir_ml.auditor import verify_bundle
    from mjolnir_ml.operations import LiveSession, DiscoverySession
    from mjolnir_ml.admittance import admit, State
    from mjolnir_ml.datasets import ad_cases, pa_cases
"""
__version__ = "0.2.0"

__all__ = [
    "__version__",
]
