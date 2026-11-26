"""Certificates, signed bundles, the ledger, and developer replay.

The façade is lazy: importing `mjolnir_ml.warrant` does not import the model,
cryptography, or the auditor. Each symbol loads its module on first use.

    from mjolnir_ml.warrant import WarrantLedger
"""
import importlib as _importlib

__all__ = [
    "CERT_SCHEMA",
    "CertificateError",
    "WarrantLedger",
    "certify",
    "issue_bundle",
    "key_id",
    "private_from_bytes",
    "public_bytes",
    "public_key_b64",
    "replay_local",
    "sign",
    "verify",
    "verify_certificate",
]

_LAZY = {
    "CERT_SCHEMA": "mjolnir_ml.warrant.certificate",
    "CertificateError": "mjolnir_ml.warrant.certificate",
    "certify": "mjolnir_ml.warrant.certificate",
    "verify_certificate": "mjolnir_ml.warrant.certificate",
    "key_id": "mjolnir_ml.warrant.signing",
    "private_from_bytes": "mjolnir_ml.warrant.signing",
    "public_bytes": "mjolnir_ml.warrant.signing",
    "public_key_b64": "mjolnir_ml.warrant.signing",
    "sign": "mjolnir_ml.warrant.signing",
    "verify": "mjolnir_ml.warrant.signing",
    "WarrantLedger": "mjolnir_ml.warrant.ledger",
    "issue_bundle": "mjolnir_ml.warrant.issue",
    "replay_local": "mjolnir_ml.warrant.dev_replay",
}


def __getattr__(name):
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module 'mjolnir_ml.warrant' has no attribute "
                             f"{name!r}")
    value = getattr(_importlib.import_module(module_name), name)
    globals()[name] = value
    return value
