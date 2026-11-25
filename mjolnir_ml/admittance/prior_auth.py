"""Prior-authorization adjudication: criteria, readings, confirmed chart facts.

The calculus is used here exactly as in the ad-claims module, but the domain and
the schema are different. A prior-authorization request is reviewed by several
readings (an EHR extractor, a payer rules engine, a nurse reviewer); some
criteria are confirmed by a medical director from the chart. The question is
which criteria every plausible reading agrees on, so the packet can assert them
without a human, and which need review.

The synthetic corpus is designed to exercise the regimes:

    PA-7741  mixed: six criteria determined, two contested, one unverifiable
    PA-9120  refuted: a confirmed safety fact contradicts every reading
    PA-3388  clean: every criterion determined and met

A conforming export is one row per request x reviewer x criterion. `PA_SCHEMA`
names the columns; `pa_cases_from_rows` validates the export.
"""
from __future__ import annotations

from dataclasses import dataclass

from mjolnir_ml.admittance.calculus import State

MET = "met"
NOT_MET = "not_met"
PA_VALUES = (MET, NOT_MET)

PA_SCHEMA = {
    "case_id": "unique prior-authorization request id",
    "therapy": "drug or therapy requested (optional; default empty)",
    "payer": "payer or plan (optional; default empty)",
    "reviewer": "one reviewer/engine per hypothesis",
    "criterion": "the coverage criterion being judged (a cell)",
    "verdict": "that reviewer's value: met | not_met",
    "confirmed_verdict": "medical-director-confirmed fact, the evidence E "
                         "(optional)",
    "confirmed_days_ago": "age of the confirmed evidence in days (optional)",
    "verifiable": "whether the criterion is observable from the submission "
                  "(optional; default true)",
}

_REQUIRED = ("case_id", "reviewer", "criterion", "verdict")


@dataclass(frozen=True)
class PriorAuthCase:
    """One request and the readings it has attracted."""

    case_id: str
    therapy: str
    payer: str
    criteria: tuple
    readings: dict
    confirmed: dict
    confirmed_days_ago: dict
    channel: tuple

    def __post_init__(self):
        criteria = tuple(self.criteria)
        if not criteria or len(set(criteria)) != len(criteria):
            raise ValueError("criteria must be non-empty and unique")
        if not self.readings:
            raise ValueError("a case needs at least one reading")
        wanted = set(criteria)
        for reviewer, reading in self.readings.items():
            if set(reading) != wanted:
                missing = sorted(wanted - set(reading))
                extra = sorted(set(reading) - wanted)
                raise ValueError(f"reading {reviewer!r} does not cover the "
                                 f"criteria (missing {missing}, extra {extra})")
        unknown = (set(self.confirmed) | set(self.confirmed_days_ago)
                   | set(self.channel)) - wanted
        if unknown:
            raise ValueError(f"unknown criteria {sorted(unknown)}")
        object.__setattr__(self, "criteria", criteria)
        object.__setattr__(self, "channel", tuple(self.channel))

    def state(self) -> State:
        """Build `Gamma = (K, E)` (criteria sorted for stability)."""
        criteria = tuple(sorted(self.criteria))
        hypotheses = [tuple(reading[c] for c in criteria)
                      for reading in self.readings.values()]
        return State.of(criteria, hypotheses,
                        evidence=list(self.confirmed.items()))

    def to_rows(self) -> list:
        rows = []
        for reviewer, reading in self.readings.items():
            for criterion in self.criteria:
                rows.append({
                    "case_id": self.case_id,
                    "therapy": self.therapy,
                    "payer": self.payer,
                    "reviewer": reviewer,
                    "criterion": criterion,
                    "verdict": reading[criterion],
                    "confirmed_verdict": self.confirmed.get(criterion),
                    "confirmed_days_ago": self.confirmed_days_ago.get(criterion),
                    "verifiable": criterion in self.channel,
                })
        return rows


def _case(case_id, therapy, payer, criteria, readings, confirmed=None,
          confirmed_days_ago=None, channel=None) -> PriorAuthCase:
    return PriorAuthCase(case_id, therapy, payer, tuple(criteria), readings,
                         confirmed or {}, confirmed_days_ago or {},
                         channel if channel is not None else tuple(criteria))


_PA_7741 = _case(
    "PA-7741", "upadacitinib 15 mg — moderate-to-severe rheumatoid arthritis",
    "Plan A",
    ("diagnosis", "severity", "step_therapy", "prior_biologic", "biomarker",
     "safety", "prescriber", "documentation", "functional_status"),
    {
        # the EHR extractor cannot read the patient-reported functional score
        "ehr_extractor": {
            "diagnosis": MET, "severity": MET, "step_therapy": MET,
            "prior_biologic": MET, "biomarker": MET, "safety": MET,
            "prescriber": MET, "documentation": MET,
            "functional_status": NOT_MET},
        # the payer engine disputes the prior-biologic history
        "payer_rules_engine": {
            "diagnosis": MET, "severity": MET, "step_therapy": MET,
            "prior_biologic": NOT_MET, "biomarker": MET, "safety": MET,
            "prescriber": MET, "documentation": MET,
            "functional_status": MET},
        "nurse_reviewer": {
            "diagnosis": MET, "severity": MET, "step_therapy": MET,
            "prior_biologic": MET, "biomarker": MET, "safety": MET,
            "prescriber": MET, "documentation": MET,
            "functional_status": MET},
    },
    confirmed={"diagnosis": MET, "severity": MET, "step_therapy": MET,
               "safety": MET},
    confirmed_days_ago={"diagnosis": 400, "severity": 120,
                        "step_therapy": 300, "safety": 200},
    channel=("diagnosis", "severity", "step_therapy", "prior_biologic",
             "biomarker", "safety", "prescriber", "documentation"),
)

_PA_9120 = _case(
    "PA-9120", "tofacitinib — moderate-to-severe rheumatoid arthritis",
    "Plan B",
    ("diagnosis", "severity", "step_therapy", "biomarker", "safety",
     "prescriber", "documentation"),
    {
        "ehr_extractor": {
            "diagnosis": MET, "severity": MET, "step_therapy": MET,
            "biomarker": MET, "safety": MET, "prescriber": MET,
            "documentation": MET},
        "payer_rules_engine": {
            "diagnosis": MET, "severity": MET, "step_therapy": MET,
            "biomarker": MET, "safety": MET, "prescriber": MET,
            "documentation": MET},
        "nurse_reviewer": {
            "diagnosis": MET, "severity": MET, "step_therapy": MET,
            "biomarker": MET, "safety": MET, "prescriber": MET,
            "documentation": MET},
    },
    confirmed={"diagnosis": MET, "severity": MET, "safety": NOT_MET},
    confirmed_days_ago={"diagnosis": 30, "severity": 90, "safety": 200},
)

_PA_3388 = _case(
    "PA-3388", "secukinumab — moderate-to-severe plaque psoriasis",
    "Plan C",
    ("diagnosis", "severity", "step_therapy", "safety", "prescriber",
     "documentation"),
    {
        "ehr_extractor": {c: MET for c in
                          ("diagnosis", "severity", "step_therapy", "safety",
                           "prescriber", "documentation")},
        "payer_rules_engine": {c: MET for c in
                               ("diagnosis", "severity", "step_therapy",
                                "safety", "prescriber", "documentation")},
        "nurse_reviewer": {c: MET for c in
                           ("diagnosis", "severity", "step_therapy", "safety",
                            "prescriber", "documentation")},
    },
    confirmed={"diagnosis": MET, "severity": MET, "safety": MET},
    confirmed_days_ago={"diagnosis": 60, "severity": 30, "safety": 45},
)

_CASES = (_PA_7741, _PA_9120, _PA_3388)

_CALIBRATION = {
    "diagnosis": (49, 50), "severity": (47, 50), "step_therapy": (45, 50),
    "prior_biologic": (44, 50), "biomarker": (40, 50), "safety": (48, 50),
    "prescriber": (46, 50), "documentation": (38, 50),
    "functional_status": (28, 50),
}


def pa_cases(payer=None) -> list:
    return [c for c in _CASES if payer is None or c.payer == payer]


def pa_case(case_id: str) -> PriorAuthCase:
    for case in _CASES:
        if case.case_id == case_id:
            return case
    raise KeyError(f"unknown case {case_id!r} (one of "
                   f"{[c.case_id for c in _CASES]})")


def pa_state(case_id: str) -> State:
    return pa_case(case_id).state()


def pa_rows(payer=None) -> list:
    return [row for case in pa_cases(payer) for row in case.to_rows()]


def pa_calibration() -> dict:
    """Per-criterion `(correct, total)` counts on a historical batch."""
    return dict(_CALIBRATION)


def pa_cases_from_rows(rows) -> list:
    """Build prior-authorization cases from a real long-form export.

    Required columns: `case_id`, `reviewer`, `criterion`, `verdict`.
    Optional: `therapy`, `payer`, `confirmed_verdict`, `confirmed_days_ago`,
    `verifiable`. Every reviewer must cover every criterion; conflicting
    confirmed facts are refused.
    """
    rows = list(rows)
    if not rows:
        return []
    missing = [c for c in _REQUIRED if c not in rows[0]]
    if missing:
        raise ValueError(f"missing required columns {missing}; see PA_SCHEMA")
    groups = {}
    for row in rows:
        cid = row["case_id"]
        group = groups.setdefault(cid, {
            "meta": row, "readings": {}, "confirmed": {},
            "confirmed_days_ago": {}, "verifiable": {}})
        reviewer, criterion = row["reviewer"], row["criterion"]
        reading = group["readings"].setdefault(reviewer, {})
        if criterion in reading:
            raise ValueError(f"duplicate verdict for {cid!r}/{reviewer!r}/"
                             f"{criterion!r}")
        reading[criterion] = row["verdict"]

        fact = row.get("confirmed_verdict")
        if fact not in (None, ""):
            previous = group["confirmed"].get(criterion, _MISSING)
            if previous is not _MISSING and previous != fact:
                raise ValueError(
                    f"conflicting confirmed_verdict for {cid!r}/"
                    f"{criterion!r}: {previous!r} vs {fact!r}")
            group["confirmed"][criterion] = fact
            age = row.get("confirmed_days_ago")
            if age is not None:
                group["confirmed_days_ago"][criterion] = age
        if "verifiable" in row:
            group["verifiable"][criterion] = bool(row["verifiable"])

    out = []
    for cid in sorted(groups):
        group = groups[cid]
        criteria = tuple(sorted({c for reading in group["readings"].values()
                                 for c in reading}))
        channel = tuple(c for c in criteria
                        if group["verifiable"].get(c, True))
        out.append(PriorAuthCase(
            cid, group["meta"].get("therapy", ""),
            group["meta"].get("payer", ""), criteria, group["readings"],
            group["confirmed"], group["confirmed_days_ago"], channel))
    return out


_MISSING = object()


__all__ = ["MET", "NOT_MET", "PA_VALUES", "PA_SCHEMA", "PriorAuthCase",
           "pa_cases", "pa_case", "pa_state", "pa_rows", "pa_calibration",
           "pa_cases_from_rows"]
