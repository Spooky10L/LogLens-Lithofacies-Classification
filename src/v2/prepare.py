"""Unified LAS -> model-input preparation (Step 3). No prediction happens here.

Data flow (every box is an EXISTING v2 module; nothing is re-implemented here)
------------------------------------------------------------------------------
 LAS bytes/text/file
   -> las_io.read_las            raw curves + metadata; label/confidence/depth-location curves quarantined
   -> curve_mapping.resolve_mapping   canonical auto / alias needs explicit confirmation / ambiguous blocked
   -> sentinels.screen_sentinels      suspected NULLs -> unavailable in a COPY (raw untouched); BEFORE units
   -> units.normalize_features        exact conversions to training units, or the feature is unusable
   -> preprocess.prepare_features     force_v1.clean_values + exact schema GR,RHOB,NPHI,RDEP,DTC,CALI
   -> units.distribution_check        non-clipping comparison with the 94-training-well reference
   -> file-level rule: >= 4 of 6 features safely mapped AND usable, otherwise status "skipped"

Petroleum-engineering reasons for the main decisions
----------------------------------------------------
* A curve is "usable" only if its identity (mapping), its unit AND its values are all trustworthy. Anything
  unresolved becomes a NaN column. The model's imputer then fills the gap with the training median plus a
  missing-indicator, exactly as it was trained to handle gaps. We never invent a measurement.
* The four-of-six rule is a PROVISIONAL, FILE-level availability rule: with fewer than four trustworthy
  inputs the model is mostly guessing from medians. Individual depth rows are never dropped or thresholded.
  A row with no usable measurement at all is flagged so a later stage cannot give it an unqualified prediction.
* Percentile warnings are distribution checks only: a different basin can legitimately lie outside the FORCE
  training-wells range, so they never clip a value or reject a feature.

Row accounting: the prepared table has exactly one row per original LAS depth row, in the original order and
with the original index. `PreparedLas.rows` links each row to its original depth, and `cell_status` records,
for every row and feature, why a value is valid or unavailable. `qc.reconciliation` proves the counts add up.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..force_v1 import FEATURES
from .curve_mapping import MappingResult, resolve_mapping
from .las_io import LasFile, read_las
from .preprocess import prepare_features
from .sentinels import SentinelScreen, screen_sentinels
from .units import RULES, TRAINING_UNITS, NormalizedFeatures, distribution_check, normalize_features

MIN_USABLE_FEATURES = 4        # PROVISIONAL (not a scientifically established cutoff; see Step 3 report)

# cell-level status codes (one per row and feature)
VALID = "valid"
RAW_MISSING = "raw_missing"                                  # ordinary NaN / declared NULL in the file
SENTINEL_UNAVAILABLE = "sentinel_unavailable"                # confident suspected-NULL, set unavailable
BLOCKED_SENTINEL_REVIEW = "curve_blocked_sentinel_review"    # ambiguous sentinel: whole curve unavailable
UNIT_UNAVAILABLE = "curve_unit_unusable"                     # unit unconfirmed / blocked
CONVERSION_INVALID = "conversion_invalid"                    # e.g. non-positive conductivity
NONPOSITIVE_REMOVED = "nonpositive_removed"                  # v1 clean_values rule
NOT_MAPPED = "curve_not_mapped"                              # not found / unresolved / not confirmed
CELL_CODES = [VALID, RAW_MISSING, SENTINEL_UNAVAILABLE, BLOCKED_SENTINEL_REVIEW, UNIT_UNAVAILABLE,
              CONVERSION_INVALID, NONPOSITIVE_REMOVED, NOT_MAPPED]


class PreparationSkipped(RuntimeError):
    """The file did not meet the preparation rules; it has no model input."""


@dataclass
class FeatureRecord:
    feature: str
    training_unit: str
    mnemonic: str | None
    mapping_status: str
    mapping_class: str
    mapping_source: str
    confirmation: str              # auto_canonical | user_confirmed | none
    evidence: dict
    raw_unit: str
    unit_status: str
    unit_formula: str
    unit_user_confirmed: str | None
    usable: bool
    reason_codes: list
    reasons: list


@dataclass
class QCReport:
    file_status: dict                      # status, reason_code, message, counts, min required
    features: pd.DataFrame                 # one row per feature: mapping, unit, availability
    reconciliation: pd.DataFrame           # per feature: counts per cell status, summing to n_rows
    distribution: pd.DataFrame             # per feature: P1/P99, valid, outside, warning
    sentinel_flags: pd.DataFrame           # one row per flagged sample (curve, row, depth, value, reason)
    sentinel_summary: pd.DataFrame
    blocked_sentinel_curves: list
    row_summary: dict                      # row-level counts (no usable measurement, with sentinel ...)
    required_actions: list                 # what the user must do to make unavailable curves usable
    issues: list                           # LAS-level issues from las_io
    notes: list

    def to_dict(self) -> dict:
        return {"file_status": self.file_status, "features": self.features.to_dict("records"),
                "reconciliation": self.reconciliation.to_dict("records"),
                "distribution": self.distribution.to_dict("records"),
                "sentinel_flags": self.sentinel_flags.to_dict("records"),
                "sentinel_summary": self.sentinel_summary.to_dict("records"),
                "blocked_sentinel_curves": self.blocked_sentinel_curves, "row_summary": self.row_summary,
                "required_actions": self.required_actions, "issues": self.issues, "notes": self.notes}


@dataclass
class PreparedLas:
    status: str                            # "ready" | "skipped"
    skip_reason_code: str | None
    skip_message: str | None
    las: LasFile                           # RAW data, untouched
    mapping: MappingResult
    screen: SentinelScreen
    normalized: NormalizedFeatures
    inspection_input: pd.DataFrame         # always available: prepared schema, original rows (for QC/tracing)
    rows: pd.DataFrame                     # one row per original depth row (trace + flags)
    cell_status: pd.DataFrame              # rows x FEATURES, CELL_CODES
    feature_records: list
    usable_features: list
    qc: QCReport

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    @property
    def model_input(self) -> pd.DataFrame:
        """The six-column model-input table. Refuses to hand out inputs for a skipped file."""
        if not self.ready:
            raise PreparationSkipped(f"{self.las.source_name}: {self.skip_reason_code}: {self.skip_message}")
        return self.inspection_input


# --------------------------------------------------------------------------- helpers
def _reasons_for(feature, fm, rec_unit, blocked_sentinel, n_valid):
    codes, text = [], []
    if fm.selected is None:
        codes.append("curve_not_found" if fm.status == "not_found" else "mapping_unresolved")
        text.append("; ".join(fm.reasons) or fm.status)
    else:
        if blocked_sentinel:
            codes.append("blocked_ambiguous_sentinel_review")
            text.append("ambiguous sentinel values found; review required (sentinel_reviews={curve: 'null'|'measurement'})")
        if not rec_unit.usable:
            codes.append("unit_blocked" if rec_unit.status == "blocked" else "unit_unconfirmed")
            text.append(rec_unit.reason or rec_unit.status)
        if not codes and n_valid == 0:
            codes.append("no_valid_samples")
            text.append("curve is mapped but contains no valid values")
    return codes, text


def _action(feature, action, detail, *, section=None, key=None, curve=None, choices=None):
    """One pending/unfixable item. STRUCTURED fields drive software (dashboard, decisions template);
    `detail` is human-readable text for display only and must never be parsed.
      section : which part of the decisions file resolves it (mapping_choices | unit_confirmations | sentinel_reviews | None)
      key     : the key inside that section (a feature name, or for sentinel reviews the exact curve mnemonic)
      curve   : exact curve mnemonic the action is about (None when no curve is involved)
      choices : the values a decision may take (None when a decision cannot resolve it)
    """
    return {"feature": feature, "action": action, "detail": detail, "section": section, "key": key, "curve": curve,
            "choices": list(choices) if choices is not None else None}


def _required_actions(records, mapping, screen):
    acts = []
    for r in records:
        if r.usable:
            continue
        fm = mapping.features[r.feature]
        if fm.status == "needs_confirmation":
            acts.append(_action(r.feature, "confirm_alias",
                                f"confirm {fm.proposed} via mapping_choices={{'{r.feature}': '{fm.proposed}'}}",
                                section="mapping_choices", key=r.feature, curve=fm.proposed, choices=[fm.proposed]))
        elif fm.status == "needs_selection":
            opts = [c.mnemonic for c in fm.candidates]
            acts.append(_action(r.feature, "select_curve", f"choose one of {opts or 'a curve'}; " + "; ".join(fm.reasons),
                                section="mapping_choices", key=r.feature, choices=opts))
        if "unit_unconfirmed" in r.reason_codes:
            acts.append(_action(r.feature, "confirm_unit",
                                f"declared unit {r.raw_unit!r}; supply unit_confirmations={{'{r.feature}': <one of {sorted(RULES[r.feature])}>}}",
                                section="unit_confirmations", key=r.feature, curve=r.mnemonic, choices=sorted(RULES[r.feature])))
        if "unit_blocked" in r.reason_codes:
            acts.append(_action(r.feature, "unsupported_unit_cannot_be_overridden", f"declared unit {r.raw_unit!r}", curve=r.mnemonic))
        if "blocked_ambiguous_sentinel_review" in r.reason_codes:
            acts.append(_action(r.feature, "review_sentinel", f"curve {r.mnemonic}: reviews={{'{r.mnemonic}': 'null'|'measurement'}}",
                                section="sentinel_reviews", key=r.mnemonic, curve=r.mnemonic, choices=["null", "measurement"]))
    return acts


# --------------------------------------------------------------------------- the public function
def prepare_las_for_inference(source, *, source_name: str | None = None,
                              mapping_choices: dict | None = None,
                              unit_confirmations: dict | None = None,
                              sentinel_reviews: dict | None = None,
                              min_usable_features: int = MIN_USABLE_FEATURES) -> PreparedLas:
    """Turn an uploaded LAS into the six-column model-input table plus a full QC report.

    Raises LasReadError / UnsupportedLasError when the content cannot be parsed into rows at all, and
    MappingError / ValueError for an invalid user choice. Everything else is reported, never raised:
    unusable curves become NaN columns and the file may be marked "skipped".
    """
    las = read_las(source, source_name=source_name)
    n = len(las.depth)
    index = las.depth.index
    curves = las.curves if len(las.curves.columns) else pd.DataFrame(index=index)
    curves = curves.set_axis(index, axis=0)

    mapping = resolve_mapping(las, mapping_choices)                       # canonical auto; aliases explicit
    selected = mapping.selected
    screen = screen_sentinels(curves, las.depth, selected, las.null_value, sentinel_reviews)   # BEFORE units
    norm = normalize_features(screen.model_input, selected, las.units(), unit_confirmations)
    prepared = prepare_features(norm.features)                            # clean_values + exact schema
    prepared.index = index

    # ---- per feature availability ------------------------------------------------------------
    decisions = {d.feature: d for d in norm.decisions}
    records, usable = [], []
    cells = pd.DataFrame(NOT_MAPPED, index=index, columns=FEATURES, dtype=object)
    for f in FEATURES:
        fm, d = mapping.features[f], decisions[f]
        name = fm.selected
        blocked_s = bool(name) and name in screen.blocked_curves
        n_valid = int(prepared[f].notna().sum())
        codes, texts = _reasons_for(f, fm, d, blocked_s, n_valid)
        ok = not codes
        if name is not None:        # one status per row, first matching rule wins (so the counts always add up)
            raw_missing = curves[name].isna().to_numpy()
            scr_missing = screen.model_input[name].isna().to_numpy()
            conv_missing = norm.features[f].isna().to_numpy()
            prep_missing = prepared[f].isna().to_numpy()
            cells[f] = np.select(
                [raw_missing, scr_missing, not d.usable, conv_missing, prep_missing],
                [RAW_MISSING, BLOCKED_SENTINEL_REVIEW if blocked_s else SENTINEL_UNAVAILABLE, UNIT_UNAVAILABLE,
                 CONVERSION_INVALID, NONPOSITIVE_REMOVED], default=VALID)
        if not ok:
            prepared[f] = np.nan                                           # defensive: unusable == NaN column
        records.append(FeatureRecord(
            feature=f, training_unit=TRAINING_UNITS[f], mnemonic=name, mapping_status=fm.status, mapping_class=fm.mapping_class,
            mapping_source=fm.source,
            confirmation=("auto_canonical" if fm.source == "auto" else "user_confirmed" if fm.source == "user" else "none"),
            evidence=fm.evidence, raw_unit=d.raw_unit, unit_status=d.status, unit_formula=d.formula,
            unit_user_confirmed=d.user_confirmed_unit, usable=ok, reason_codes=codes, reasons=texts))
        if ok:
            usable.append(f)

    # ---- file-level rule ----------------------------------------------------------------------------
    file_errors = [i for i in las.issues if i.severity == "error"]
    status, code, msg = "ready", None, None
    if file_errors:
        status, code = "skipped", "las_has_errors"
        msg = "; ".join(f"{i.code}: {i.message}" for i in file_errors)
    elif len(usable) < min_usable_features:
        status, code = "skipped", f"fewer_than_{min_usable_features}_usable_features"
        why = "; ".join(f"{r.feature}: {', '.join(r.reason_codes)}" for r in records if not r.usable)
        msg = (f"{len(usable)} of {len(FEATURES)} features are safely mapped and usable ({', '.join(usable) or 'none'}); "
               f"at least {min_usable_features} are required (provisional rule). Unavailable: {why}")

    # ---- rows table ---------------------------------------------------------------------------------------
    n_use = prepared.notna().sum(axis=1)
    sent_cells = cells.isin([SENTINEL_UNAVAILABLE, BLOCKED_SENTINEL_REVIEW]).any(axis=1)
    rows = pd.DataFrame({"original_row": np.arange(n), "depth": las.depth.to_numpy(), "depth_unit": las.depth_unit_raw,
                         "depth_m": (las.depth_m.to_numpy() if las.depth_m is not None else np.nan),
                         "n_usable_measurements": n_use.to_numpy(),
                         "no_usable_measurements": (n_use == 0).to_numpy(),
                         "has_sentinel_flag": sent_cells.to_numpy()}, index=index)

    # ---- QC tables ----------------------------------------------------------------------------------------------
    rec_df = pd.DataFrame([{**{k: v for k, v in r.__dict__.items() if k not in ("evidence", "reasons", "reason_codes")},
                            "evidence": r.evidence, "reason_codes": ", ".join(r.reason_codes), "reasons": " | ".join(r.reasons)}
                           for r in records])
    recon = pd.DataFrame({f: cells[f].value_counts().reindex(CELL_CODES).fillna(0).astype(int) for f in FEATURES}).T
    recon.insert(0, "n_rows", n)
    recon["reconciled"] = recon[CELL_CODES].sum(axis=1) == n
    dist = pd.DataFrame([distribution_check(prepared[f], f) if f in usable else
                         {"feature": f, "unit": TRAINING_UNITS[f], "p01": None, "p99": None, "n_valid": 0, "n_outside": 0,
                          "fraction_outside": 0.0, "criterion_fraction": None, "criterion_min_samples": None,
                          "evaluated": False, "warning_crossed": False} for f in FEATURES])
    row_summary = {"n_rows": n, "n_rows_no_usable_measurements": int(rows["no_usable_measurements"].sum()),
                   "n_rows_with_sentinel_flag": int(rows["has_sentinel_flag"].sum()),
                   "rows_preserved": bool(len(prepared) == n and prepared.index.equals(index))}
    notes = ["NPHI matrix scale (limestone/sandstone/dolomite) is not harmonised by v2.",
             "Distribution warnings are non-clipping checks against the 94 FORCE training wells, not universal limits.",
             f"The {min_usable_features}-of-6 rule is provisional and applies to the whole file, not to individual depths."]
    qc = QCReport(
        file_status={"status": status, "reason_code": code, "message": msg, "n_usable_features": len(usable),
                     "usable_features": usable, "min_usable_features_required": min_usable_features, "rule_status": "provisional",
                     "las_version": las.las_version, "source_name": las.source_name, "sha256": las.sha256, "n_rows": n},
        features=rec_df, reconciliation=recon, distribution=dist, sentinel_flags=screen.flags,
        sentinel_summary=screen.summary, blocked_sentinel_curves=list(screen.blocked_curves), row_summary=row_summary,
        required_actions=_required_actions(records, mapping, screen),
        issues=[i.__dict__ for i in las.issues], notes=notes)
    return PreparedLas(status=status, skip_reason_code=code, skip_message=msg, las=las, mapping=mapping, screen=screen,
                       normalized=norm, inspection_input=prepared, rows=rows, cell_status=cells, feature_records=records,
                       usable_features=usable, qc=qc)
