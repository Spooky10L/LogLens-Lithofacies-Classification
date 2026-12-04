"""Suspected-NULL ("sentinel") protection between the raw LAS data and the model.

Petroleum-engineering background
--------------------------------
A LAS header declares one NULL value (usually -999.25), but real files are messy: a contractor may
splice in a curve that uses -9999, or 9999, or 999.25. If such a number reaches the model it is read
as a measurement: a "density of -9999 g/cm3" is nonsense, but a Random Forest will still route it down
its trees and return a confident-looking lithology.

Two representations, never mixed
--------------------------------
* RAW  (`LasFile.curves`): exactly what the file contains. Never modified here.
* MODEL INPUT (`SentinelScreen.model_input`): a COPY in which values identified as sentinels are NaN
  ("unavailable"), so the model's imputer + missing-indicator treat them as missing measurements.
Rows are never removed: both tables have identical length and index. Every change is listed in
`flags` (curve, depth, value, reason, action).

How a value is classified (exact match against a short list of known sentinels that differs from the
header NULL):
* CONFIDENT  if physically impossible for that feature in ANY unit v2 accepts:
    - any known sentinel <= -999 (no supported log reads below -999), or
    - a positive sentinel above MAX_CREDIBLE[feature] (e.g. 9999 for RHOB, GR, NPHI, DTC, CALI);
  -> set to NaN (unavailable) automatically.
* AMBIGUOUS  otherwise (e.g. 9999 for a deep resistivity, 999 for GR/DTC/CALI, which a rare real
  reading could equal). The curve is BLOCKED (all values unavailable, reported) until the user reviews
  it with reviews={curve: "null" | "measurement"}.
No numeric-range guessing beyond this: a value that is not exactly a known sentinel is never touched here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KNOWN_SENTINELS = (-99999.0, -9999.25, -9999.0, -999.25, -999.0, 999.0, 999.25, 9999.0, 9999.25, 99999.0)
# Largest value any supported input unit could credibly reach (raw file units, incl. kg/m3, %, us/m, mm).
# Provisional engineering limits chosen with wide margins; not fitted to data.
MAX_CREDIBLE = {"GR": 1500.0, "RHOB": 5000.0, "NPHI": 100.0, "RDEP": 1.0e5, "DTC": 2000.0, "CALI": 1000.0}
FLAG_COLUMNS = ["curve", "feature", "row", "depth", "value", "sentinel_class", "action", "reason"]


@dataclass
class SentinelScreen:
    model_input: pd.DataFrame            # copy of the curves with suspected sentinels -> NaN
    flags: pd.DataFrame                  # one row per affected sample
    summary: pd.DataFrame                # one row per (curve, sentinel value)
    blocked_curves: list[str] = field(default_factory=list)   # ambiguous, awaiting user review

    @property
    def needs_review(self) -> bool:
        return bool(self.blocked_curves)

    def metadata(self) -> dict:
        return {"blocked_curves": self.blocked_curves,
                "summary": self.summary.to_dict(orient="records"), "n_flagged_samples": int(len(self.flags))}


def _classify(feature: str, s: float) -> str:
    if s <= -999.0:
        return "confident"
    return "confident" if s > MAX_CREDIBLE[feature] else "ambiguous"


def screen_sentinels(curves: pd.DataFrame, depth: pd.Series, selected: dict[str, str], null_value: float,
                     reviews: dict[str, str] | None = None) -> SentinelScreen:
    reviews = reviews or {}
    for c, v in reviews.items():
        if v not in ("null", "measurement"):
            raise ValueError(f"review for {c!r} must be 'null' or 'measurement', got {v!r}")
    model_input = curves.copy()
    d = depth.to_numpy(dtype=float)
    flag_rows, summary, blocked = [], [], []

    for feature, name in selected.items():
        if name not in curves.columns:
            raise KeyError(f"{feature}: curve {name!r} not in the measurement curves")
        raw = curves[name].to_numpy(dtype=float)
        hits = []
        for s in KNOWN_SENTINELS:
            if np.isclose(s, null_value, rtol=0, atol=1e-9):
                continue                                  # the declared NULL is already NaN
            idx = np.flatnonzero(np.isclose(raw, s, rtol=0, atol=1e-9))
            if len(idx):
                hits.append((s, idx, _classify(feature, s)))
        if not hits:
            continue
        ambiguous = any(h[2] == "ambiguous" for h in hits)
        review = reviews.get(name) if ambiguous else None
        curve_blocked = ambiguous and review is None
        if curve_blocked:
            blocked.append(name)
            model_input[name] = np.nan                    # unavailable until reviewed; raw data untouched
        for s, idx, cls in hits:
            if cls == "confident":
                action = "set_unavailable"
                why = (f"{s:g} is a known NULL sentinel but the header NULL is {null_value:g}; "
                       + ("it is a physically impossible " if s <= -999 else f"it exceeds any credible {feature} reading ({MAX_CREDIBLE[feature]:g}) for ")
                       + (f"{feature} value" if s <= -999 else "supported units"))
                model_input.iloc[idx, model_input.columns.get_loc(name)] = np.nan
            elif curve_blocked:
                action = "blocked_pending_review"
                why = (f"{s:g} may be a NULL sentinel (header NULL {null_value:g}) but is not impossible for {feature}; "
                       "the whole curve is unavailable until reviewed (reviews={curve: 'null'|'measurement'})")
            elif review == "null":
                action = "set_unavailable_by_user_review"
                why = f"{s:g}: user review says this is a NULL sentinel"
                model_input.iloc[idx, model_input.columns.get_loc(name)] = np.nan
            else:
                action = "kept_by_user_review"
                why = f"{s:g}: user review says these are real measurements; kept as input"
            for i in idx:
                flag_rows.append((name, feature, int(i), float(d[i]), float(raw[i]), cls, action, why))
            summary.append({"curve": name, "feature": feature, "sentinel": s, "n_samples": int(len(idx)),
                            "first_depth": float(d[idx].min()), "last_depth": float(d[idx].max()),
                            "class": cls, "action": action})
    flags = pd.DataFrame(flag_rows, columns=FLAG_COLUMNS)
    return SentinelScreen(model_input=model_input, flags=flags, summary=pd.DataFrame(summary),
                          blocked_curves=blocked)
