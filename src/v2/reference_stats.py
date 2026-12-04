"""QC reference ranges for the six model inputs, from ALL depth samples of the 94 v1 TRAINING wells.

Purpose and scope
-----------------
The v2 QC step asks "does this uploaded curve look like the wireline data the model was built
around?". The reference therefore describes the available LOG MEASUREMENTS of the 94 FORCE training wells
(models/v1/train_wells.txt). It is a descriptive range of THOSE wells (Norwegian Sea, public benchmark),
NOT a universal geological or physical limit, and not a model decision rule.

Rules (each is enforced in code and covered by tests)
-----------------------------------------------------
* Only wells listed in train_wells.txt are read. Validation wells are never opened; the code refuses to run
  if the two lists overlap or a training LAS is missing. The SHA-256 of the training list is stored.
* EVERY depth sample counts, labelled or not. The lithology/confidence curves are never used: only DEPT and the six
  feature curves are taken from each file, so the target cannot influence the statistics.
* Same conventions as model inputs: the declared NULL -> NaN; units checked to be exactly the training units
  (an identity, no conversion); suspected sentinels screened with src.v2.sentinels; then the v1 cleaning
  (force_v1.clean_values: non-positive RHOB/RDEP/DTC/CALI -> NaN).
* Percentiles: numpy.percentile (linear interpolation) over all remaining valid samples pooled across wells
  (a long well weighs more than a short one).

Run (from LogLens_AI/):   python -m src.v2.reference_stats
Writes models/v1/qc_reference_thresholds.json and docs/V2_QC_REFERENCE.md
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit_force_las import parse_las
from ..force_v1 import FEATURES, clean_values
from .sentinels import screen_sentinels
from .units import decide_unit

ROOT = Path(__file__).resolve().parents[2]
LAS_DIR = ROOT / "data" / "force_las"
TRAIN_WELLS = ROOT / "models" / "v1" / "train_wells.txt"
VAL_WELLS = ROOT / "models" / "v1" / "val_wells.txt"
OUT_JSON = ROOT / "models" / "v1" / "qc_reference_thresholds.json"
OUT_MD = ROOT / "docs" / "V2_QC_REFERENCE.md"
UNITS = {"GR": "gAPI", "RHOB": "g/cm3", "NPHI": "v/v", "RDEP": "ohm.m", "DTC": "us/ft", "CALI": "inch"}
WARN_FRACTION, WARN_MIN_SAMPLES = 0.30, 50
SCHEMA = 2


def _wells(p: Path) -> list[str]:
    return [w for w in p.read_text().splitlines() if w.strip()]


def sha256_of(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compute(las_dir: Path = LAS_DIR, train_file: Path = TRAIN_WELLS, val_file: Path = VAL_WELLS) -> dict:
    train, val = _wells(train_file), _wells(val_file)
    if set(train) & set(val):
        raise ValueError("train and validation well lists overlap")
    pooled = {f: [] for f in FEATURES}
    cnt = {f: dict(n_null_or_absent=0, n_sentinel_set_unavailable=0, n_nonpositive_removed=0, n_valid=0)
           for f in FEATURES}
    total_rows, blocked = 0, []
    for well in train:                                       # validation files are never opened
        path = Path(las_dir) / f"{well}.las"
        if not path.exists():
            raise FileNotFoundError(f"training well file missing: {path}")
        _, curve_list, df, null_val = parse_las(path)
        units = dict(curve_list)
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            raise ValueError(f"{well}: missing feature curves {missing}")
        for f in FEATURES:                                   # units must already be the training units (identity)
            d, _ = decide_unit(f, units.get(f, ""))
            if d.status != "verified":
                raise ValueError(f"{well}: {f} unit {units.get(f)!r} is not an identity match ({d.status})")
        feats = df[["DEPT", *FEATURES]].replace(null_val, np.nan)       # ONLY depth + features are taken
        total_rows += len(feats)
        sc = screen_sentinels(feats[FEATURES], feats["DEPT"], {f: f for f in FEATURES}, null_val)
        if sc.blocked_curves:                                # ambiguous sentinel: curve excluded for this well, reported
            blocked += [f"{well}:{c}" for c in sc.blocked_curves]
        screened = sc.model_input
        cleaned = clean_values(screened[FEATURES])
        for f in FEATURES:
            n = len(feats)
            n_null = int(feats[f].isna().sum())
            n_sent = int(screened[f].isna().sum()) - n_null
            n_nonpos = int(cleaned[f].isna().sum()) - int(screened[f].isna().sum())
            valid = cleaned[f].dropna().to_numpy(dtype=float)
            cnt[f]["n_null_or_absent"] += n_null
            cnt[f]["n_sentinel_set_unavailable"] += n_sent
            cnt[f]["n_nonpositive_removed"] += n_nonpos
            cnt[f]["n_valid"] += int(len(valid))
            pooled[f].append(valid)
    feats_out = {}
    for f in FEATURES:
        v = np.concatenate(pooled[f])
        feats_out[f] = {"unit": UNITS[f], "n_depth_rows": total_rows, **cnt[f],
                        "p01": round(float(np.percentile(v, 1)), 4), "p99": round(float(np.percentile(v, 99)), 4),
                        "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
    return {
        "schema": SCHEMA,
        "purpose": "QC warning reference only (never changes data or units, never a model input rule)",
        "scope": "ALL usable depth samples (labelled or not) of the v1 TRAINING wells, read from the original LAS "
                 "files; lithology/confidence curves are never read",
        "interpretation": "descriptive ranges of these 94 FORCE 2020 wells (Norwegian Sea, public benchmark); "
                          "NOT universal geological or physical limits",
        "method": "numpy.percentile, linear interpolation, over valid samples pooled across wells; NaN ignored",
        "cleaning": "declared NULL -> NaN; units verified as identity with training units; suspected sentinels "
                    "screened (src.v2.sentinels); then force_v1.clean_values (non-positive RHOB/RDEP/DTC/CALI -> NaN)",
        "n_training_wells": len(train),
        "train_wells_sha256": sha256_of(train_file),
        "excluded_validation_wells": val,
        "n_depth_rows_total": total_rows,
        "curves_blocked_by_ambiguous_sentinel": blocked,
        "features": feats_out,
        "warning_criterion": {
            "rule": "warn when >= fraction_outside of the converted valid values lie outside [p01, p99]",
            "fraction_outside": WARN_FRACTION, "min_valid_samples": WARN_MIN_SAMPLES,
            "status": "PROVISIONAL: chosen by judgement, not validated or calibrated; a clean in-distribution well "
                      "has about 2 % outside by construction"},
    }


def verify_training_list(ref: dict, train_file: Path = TRAIN_WELLS) -> None:
    """Raise if the training list changed since the reference was computed."""
    if ref["train_wells_sha256"] != sha256_of(train_file):
        raise ValueError("training well list changed since the QC reference was computed (SHA-256 mismatch)")


def render_markdown(ref: dict) -> str:
    L = ["# LogLens v2: QC reference thresholds", "",
         "Descriptive ranges used **only to raise warnings** about uploaded curves. They never change a value or a unit.", "",
         f"- Computed from the **{ref['n_training_wells']} v1 training wells only**; the {len(ref['excluded_validation_wells'])} "
         "held-out validation wells are excluded (never opened, and the code refuses to run if the lists overlap).",
         f"- Scope: {ref['scope']}.",
         f"- **{ref['n_depth_rows_total']:,} depth rows** were considered in total. The lithology target is not used to filter samples.",
         f"- Cleaning: {ref['cleaning']}.",
         f"- Method: {ref['method']}.",
         f"- Interpretation: {ref['interpretation']}. Wells from other basins may legitimately fall outside these ranges.",
         "- Reference data type: **public benchmark** (FORCE 2020; CC BY 4.0, see README).", "",
         "| Feature | Unit | P1 | P99 | min | max | valid samples |", "|---|---|---|---|---|---|---|"]
    for f, d in ref["features"].items():
        L.append(f"| {f} | {d['unit']} | {d['p01']} | {d['p99']} | {d['min']} | {d['max']} | {d['n_valid']:,} |")
    L += ["", "Where the other depth rows went (per feature):", "",
          "| Feature | depth rows | null / absent | sentinel set unavailable | non-positive removed | valid |",
          "|---|---|---|---|---|---|"]
    for f, d in ref["features"].items():
        L.append(f"| {f} | {d['n_depth_rows']:,} | {d['n_null_or_absent']:,} | {d['n_sentinel_set_unavailable']:,} | "
                 f"{d['n_nonpositive_removed']:,} | {d['n_valid']:,} |")
    c = ref["warning_criterion"]
    L += ["", "## Warning criterion (provisional)", "",
          f"A curve gets a warning when at least **{c['fraction_outside']:.0%}** of its converted valid values "
          f"(minimum {c['min_valid_samples']} samples) fall outside [P1, P99]. {c['status']}.", "",
          "Machine-readable copy: `models/v1/qc_reference_thresholds.json`. "
          "Regenerate with `python -m src.v2.reference_stats`.", ""]
    return "\n".join(L)


def main():
    ref = compute()
    OUT_JSON.write_text(json.dumps(ref, indent=2) + "\n")
    OUT_MD.write_text(render_markdown(ref))
    print(render_markdown(ref))
    print("blocked by ambiguous sentinel:", ref["curves_blocked_by_ambiguous_sentinel"] or "none")


if __name__ == "__main__":
    main()
