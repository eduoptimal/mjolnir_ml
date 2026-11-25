"""A schema-realistic ad-claims dataset for the admission calculus.

The calculus needs a finite state `Gamma = (K, E)`:

    cells       the obligations whose value is at stake
    K           the hypotheses; here, one full reading per reviewer/model
    E           the facts a senior review has confirmed (a partial section)

This module supplies a small synthetic corpus in that shape, plus the loader a
user would write for their own review exports. The synthetic cases are designed
to exercise the judgement: a mixed case (rel/rev), a refuted case, and a
channel-bound case (abs).

REAL DATA. A conforming export is long-form: one row per case x reviewer x
obligation. `AD_SCHEMA` names every column; `cases_from_rows` validates the
export and builds `Case` objects. An obligation a reviewer skipped, or two
conflicting `confirmed_verdict`s for one obligation, is refused rather than
silently repaired.
"""
from __future__ import annotations

from dataclasses import dataclass

from mjolnir_ml.admittance.calculus import State

PASS = "pass"
FAIL = "fail"
AD_VALUES = (PASS, FAIL)

AD_SCHEMA = {
    "case_id": "unique id for one creative/case",
    "vertical": "industry vertical (optional; default empty)",
    "creative": "the text under review (optional; default empty)",
    "reviewer": "one reviewer or model per hypothesis",
    "obligation": "the cell being judged (a claim or obligation)",
    "verdict": "the reviewer's value for that obligation (e.g. pass|fail)",
    "confirmed_verdict": "senior-review fact for the obligation, the evidence E "
                         "(optional)",
    "confirmed_days_ago": "age of the confirmed fact in days (optional)",
    "auditable": "whether the obligation is observable in this channel "
                 "(optional; default true)",
}

_REQUIRED = ("case_id", "reviewer", "obligation", "verdict")


@dataclass(frozen=True)
class Case:
    """One creative and the readings it has attracted.

    obligations        the cells
    readings           reviewer/model -> {obligation: value}; the class K
    confirmed          obligation -> value; the evidence E
    confirmed_days_ago obligation -> int; used by the expiry clock
    channel            obligations that can still be observed (for `abs`)
    """

    case_id: str
    vertical: str
    creative: str
    obligations: tuple
    readings: dict
    confirmed: dict
    confirmed_days_ago: dict
    channel: tuple

    def __post_init__(self):
        obligations = tuple(self.obligations)
        if not obligations or len(set(obligations)) != len(obligations):
            raise ValueError("obligations must be non-empty and unique")
        if not self.readings:
            raise ValueError("a case needs at least one reviewer reading")
        wanted = set(obligations)
        for reviewer, reading in self.readings.items():
            if set(reading) != wanted:
                missing = sorted(wanted - set(reading))
                extra = sorted(set(reading) - wanted)
                raise ValueError(f"reading {reviewer!r} does not cover the "
                                 f"obligations (missing {missing}, extra {extra})")
        unknown = (set(self.confirmed) | set(self.confirmed_days_ago)
                   | set(self.channel)) - wanted
        if unknown:
            raise ValueError(f"unknown obligations {sorted(unknown)}")
        object.__setattr__(self, "obligations", obligations)
        object.__setattr__(self, "channel", tuple(self.channel))

    def state(self) -> State:
        """Build `Gamma = (K, E)` for this case (cells sorted for stability)."""
        obligations = tuple(sorted(self.obligations))
        hypotheses = [tuple(reading[o] for o in obligations)
                      for reading in self.readings.values()]
        return State.of(obligations, hypotheses,
                        evidence=list(self.confirmed.items()))

    def to_rows(self) -> list:
        """Long-form rows in the `AD_SCHEMA` shape."""
        rows = []
        for reviewer, reading in self.readings.items():
            for obligation in self.obligations:
                rows.append({
                    "case_id": self.case_id,
                    "vertical": self.vertical,
                    "creative": self.creative,
                    "reviewer": reviewer,
                    "obligation": obligation,
                    "verdict": reading[obligation],
                    "confirmed_verdict": self.confirmed.get(obligation),
                    "confirmed_days_ago": self.confirmed_days_ago.get(obligation),
                    "auditable": obligation in self.channel,
                })
        return rows


def _case(case_id, vertical, creative, obligations, readings, confirmed=None,
          confirmed_days_ago=None, channel=None) -> Case:
    return Case(case_id, vertical, creative, tuple(obligations), readings,
                confirmed or {}, confirmed_days_ago or {},
                channel if channel is not None else tuple(obligations))


_AD_1042 = _case(
    "AD-1042", "pharma",
    "Fastest relief for chronic migraine.",
    ("efficacy", "superlative", "population", "comparator", "fair_balance",
     "substantiation"),
    {
        "medical_reviewer": {
            "efficacy": PASS, "superlative": FAIL, "population": PASS,
            "comparator": FAIL, "fair_balance": PASS, "substantiation": FAIL},
        "judge_a": {
            "efficacy": PASS, "superlative": FAIL, "population": PASS,
            "comparator": PASS, "fair_balance": PASS, "substantiation": PASS},
        "judge_b": {
            "efficacy": PASS, "superlative": FAIL, "population": PASS,
            "comparator": FAIL, "fair_balance": PASS, "substantiation": PASS},
    },
    confirmed={"efficacy": PASS, "population": PASS},
    confirmed_days_ago={"efficacy": 3, "population": 9},
)

_AD_2081 = _case(
    "AD-2081", "finance",
    "Guaranteed 12% annual return, risk-free.",
    ("return_claim", "risk_disclosure", "guarantee", "population",
     "substantiation"),
    {
        "judge_a": {
            "return_claim": FAIL, "risk_disclosure": FAIL, "guarantee": FAIL,
            "population": PASS, "substantiation": FAIL},
        "judge_b": {
            "return_claim": FAIL, "risk_disclosure": FAIL, "guarantee": FAIL,
            "population": PASS, "substantiation": FAIL},
        "judge_c": {
            "return_claim": FAIL, "risk_disclosure": FAIL, "guarantee": FAIL,
            "population": PASS, "substantiation": FAIL},
    },
    confirmed={"risk_disclosure": PASS},
    confirmed_days_ago={"risk_disclosure": 12},
)

_AD_3310 = _case(
    "AD-3310", "health_supplement",
    "Doctor-recommended formula for immune support.",
    ("efficacy", "endorsement", "population", "fair_balance", "implied_claim"),
    {
        "judge_a": {
            "efficacy": PASS, "endorsement": PASS, "population": PASS,
            "fair_balance": PASS, "implied_claim": PASS},
        "judge_b": {
            "efficacy": PASS, "endorsement": PASS, "population": PASS,
            "fair_balance": PASS, "implied_claim": FAIL},
        "judge_c": {
            "efficacy": PASS, "endorsement": FAIL, "population": PASS,
            "fair_balance": PASS, "implied_claim": FAIL},
    },
    confirmed={"population": PASS, "fair_balance": PASS},
    confirmed_days_ago={"population": 1, "fair_balance": 20},
    channel=("efficacy", "endorsement", "population", "fair_balance"),
)

_CASES = (_AD_1042, _AD_2081, _AD_3310)

_CALIBRATION = {
    "efficacy": (48, 50), "superlative": (42, 50), "population": (47, 50),
    "comparator": (31, 50), "fair_balance": (45, 50), "substantiation": (24, 50),
    "return_claim": (22, 30), "risk_disclosure": (19, 30), "guarantee": (27, 30),
    "endorsement": (23, 30), "implied_claim": (16, 30),
}


def ad_cases(vertical=None) -> list:
    """The synthetic corpus (optionally filtered by vertical)."""
    return [c for c in _CASES if vertical is None or c.vertical == vertical]


def ad_case(case_id: str) -> Case:
    for case in _CASES:
        if case.case_id == case_id:
            return case
    raise KeyError(f"unknown case {case_id!r} (one of "
                   f"{[c.case_id for c in _CASES]})")


def ad_state(case_id: str) -> State:
    return ad_case(case_id).state()


def ad_rows(vertical=None) -> list:
    """Every case in long form, ready for a dataframe."""
    return [row for case in ad_cases(vertical) for row in case.to_rows()]


def ad_calibration() -> dict:
    """Per-obligation `(correct, total)` counts on a historical batch."""
    return dict(_CALIBRATION)


def cases_from_rows(rows) -> list:
    """Build cases from a real long-form export.

    Required columns: `case_id`, `reviewer`, `obligation`, `verdict`.
    Optional: `vertical`, `creative`, `confirmed_verdict`,
    `confirmed_days_ago`, `auditable`. Every reviewer must cover every
    obligation of the case; conflicting confirmed facts are refused.
    """
    rows = list(rows)
    if not rows:
        return []
    missing = [c for c in _REQUIRED if c not in rows[0]]
    if missing:
        raise ValueError(f"missing required columns {missing}; "
                         f"see AD_SCHEMA")
    groups = {}
    for row in rows:
        cid = row["case_id"]
        group = groups.setdefault(cid, {
            "meta": row, "readings": {}, "confirmed": {},
            "confirmed_days_ago": {}, "auditable": {}})
        reviewer = row["reviewer"]
        obligation = row["obligation"]
        reading = group["readings"].setdefault(reviewer, {})
        if obligation in reading:
            raise ValueError(f"duplicate verdict for {cid!r}/{reviewer!r}/"
                             f"{obligation!r}")
        reading[obligation] = row["verdict"]

        fact = row.get("confirmed_verdict")
        if fact not in (None, ""):
            previous = group["confirmed"].get(obligation, _MISSING)
            if previous is not _MISSING and previous != fact:
                raise ValueError(
                    f"conflicting confirmed_verdict for {cid!r}/"
                    f"{obligation!r}: {previous!r} vs {fact!r}")
            group["confirmed"][obligation] = fact
            age = row.get("confirmed_days_ago")
            if age is not None:
                group["confirmed_days_ago"][obligation] = age
        if "auditable" in row:
            group["auditable"][obligation] = bool(row["auditable"])

    out = []
    for cid in sorted(groups):
        group = groups[cid]
        obligations = tuple(sorted({o for reading in group["readings"].values()
                                    for o in reading}))
        channel = tuple(o for o in obligations
                        if group["auditable"].get(o, True))
        out.append(Case(
            cid, group["meta"].get("vertical", ""),
            group["meta"].get("creative", ""), obligations,
            group["readings"], group["confirmed"],
            group["confirmed_days_ago"], channel))
    return out


_MISSING = object()


__all__ = ["PASS", "FAIL", "AD_VALUES", "AD_SCHEMA", "Case", "ad_cases",
           "ad_case", "ad_state", "ad_rows", "ad_calibration",
           "cases_from_rows"]
