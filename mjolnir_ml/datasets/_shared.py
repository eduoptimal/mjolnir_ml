"""Shared validation for the long-form dataset loaders.

Both domain loaders ask the same contract of an export: one row per
case x reviewer x item, full reviewer coverage, no duplicate verdicts, no
conflicting confirmed facts. This module owns that contract once; the domain
modules only map the grouped rows onto their own case class.
"""
from __future__ import annotations

from dataclasses import dataclass

_MISSING = object()


@dataclass(frozen=True)
class Grouped:
    case_id: str
    meta: dict
    items: tuple
    readings: dict
    confirmed: dict
    days: dict
    channel: tuple


def assemble(rows, *, required, item_field, channel_field,
             confirmed_field="confirmed_verdict",
             age_field="confirmed_days_ago", schema_name) -> list:
    rows = list(rows)
    if not rows:
        return []
    missing = [c for c in required if c not in rows[0]]
    if missing:
        raise ValueError(f"missing required columns {missing}; see "
                         f"{schema_name}")
    groups = {}
    for row in rows:
        cid = row["case_id"]
        group = groups.setdefault(cid, {
            "meta": row, "readings": {}, "confirmed": {},
            "days": {}, "channel": {}})
        reviewer = row["reviewer"]
        item = row[item_field]
        reading = group["readings"].setdefault(reviewer, {})
        if item in reading:
            raise ValueError(f"duplicate verdict for {cid!r}/{reviewer!r}/"
                             f"{item!r}")
        reading[item] = row["verdict"]

        fact = row.get(confirmed_field)
        if fact not in (None, ""):
            previous = group["confirmed"].get(item, _MISSING)
            if previous is not _MISSING and previous != fact:
                raise ValueError(
                    f"conflicting confirmed_verdict for {cid!r}/{item!r}: "
                    f"{previous!r} vs {fact!r}")
            group["confirmed"][item] = fact
            age = row.get(age_field)
            if age is not None:
                group["days"][item] = age
        if channel_field in row:
            group["channel"][item] = bool(row[channel_field])

    out = []
    for cid in sorted(groups):
        group = groups[cid]
        items = tuple(sorted({i for reading in group["readings"].values()
                              for i in reading}))
        channel = tuple(i for i in items if group["channel"].get(i, True))
        out.append(Grouped(cid, group["meta"], items, group["readings"],
                           group["confirmed"], group["days"], channel))
    return out


__all__ = ["Grouped", "assemble"]
