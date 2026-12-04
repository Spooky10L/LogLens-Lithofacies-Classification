"""Standalone inference: LAS file -> per-depth lithofacies predictions (decision support only).

Beginner-friendly picture of what happens
------------------------------------------
1. prepare_las_for_inference() (Step 3) reads the file, maps curves, converts units, screens sentinels and builds the
   six-column model input plus a QC report. NOTHING about cleaning is repeated here.
2. If the user's explicit decisions leave something unresolved (an alias nobody confirmed, a unit the file did not
   declare, an ambiguous sentinel), prediction STOPS with UnresolvedDecisions. A person has to decide; we never guess.
3. If the file is "skipped" (fewer than 4 usable curves, provisional rule) prediction is REFUSED and the model is never loaded.
4. Only then is the frozen model loaded through model_store (SHA-256 and version checks happen BEFORE unpickling).
5. The model predicts every depth row that has at least one usable measurement. Rows with none get no prediction
   (null) and an explicit status, because the trained imputer would otherwise invent a median-based guess.

Petroleum-engineering caution: the output is a statistical interpretation trained on the public FORCE 2020 (Norwegian Sea)
benchmark, applied depth by depth with no bed context. It supports, and never replaces, petrophysical interpretation.

Vote shares: the Random Forest averages the votes of its trees. The shares are labelled
"Random Forest model vote share (not calibrated probability)": they were not calibrated against real frequencies and
the model was trained with class re-weighting, so they must not be read as probabilities or confidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..force_v1 import FEATURES, LITHOLOGY_NAMES
from .decisions import Decisions, coerce
from .model_store import TrustedModel, load_trusted_pipeline
from .prepare import CELL_CODES, MIN_USABLE_FEATURES, VALID, PreparedLas, prepare_las_for_inference

VOTE_SHARE_LABEL = "Random Forest model vote share (not calibrated probability)"
VOTE_SHARE_PREFIX = "rf_vote_share_"
# What a person can still resolve with a decision. "unsupported_unit_cannot_be_overridden" is deliberately absent:
# no decision can fix it, so that feature simply stays unavailable (and is reported).
BLOCKING_ACTIONS = ("confirm_alias", "select_curve", "confirm_unit", "review_sentinel")

ROW_PREDICTED = "predicted"
ROW_NO_MEASUREMENT = "no_usable_measurement"
ROW_FILE_SKIPPED = "file_skipped"


class PredictionError(RuntimeError):
    pass


class UnresolvedDecisions(PredictionError):
    def __init__(self, actions: list, prepared: PreparedLas):
        self.actions, self.prepared = actions, prepared
        lines = [f"  - {a['feature']}: {a['action']} ({a['detail']})" for a in actions]
        super().__init__("prediction stopped: unresolved decisions (nothing was guessed). Run `inspect`, edit the decisions "
                         "template and pass it with --decisions.\n" + "\n".join(lines))


class PredictionRefused(PredictionError):
    def __init__(self, result: "PredictionResult"):
        self.result = result
        super().__init__(f"prediction refused: {result.prepared.skip_reason_code}: {result.prepared.skip_message}")


@dataclass
class PredictionResult:
    status: str                              # "predicted" | "skipped"
    prepared: PreparedLas
    table: pd.DataFrame                      # exactly one row per original LAS depth row
    decisions: Decisions
    model_sha256: str | None
    model_info: dict
    vote_share_columns: list = field(default_factory=list)
    n_rows: int = 0
    n_predicted: int = 0
    n_unscored: int = 0

    def summary(self) -> dict:
        return {"status": self.status, "n_rows": self.n_rows, "n_predicted": self.n_predicted, "n_unscored": self.n_unscored}


def pending_actions(prepared: PreparedLas, decisions: Decisions) -> list[dict]:
    """Decisions still required after applying the user's choices (acknowledged exclusions are not pending)."""
    for f in decisions.exclude_features:
        rec = next(r for r in prepared.feature_records if r.feature == f)
        if rec.usable:
            raise ValueError(f"cannot exclude {f}: it is already usable. exclude_features only acknowledges unavailable features")
    return [a for a in prepared.qc.required_actions
            if a["action"] in BLOCKING_ACTIONS and a["feature"] not in decisions.exclude_features]


def _safe(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def _unavailable_text(prepared: PreparedLas) -> pd.Series:
    parts = []
    for f in FEATURES:
        code = prepared.cell_status[f]
        parts.append(pd.Series(np.where(code != VALID, f + ":" + code.astype(str), ""), index=code.index))
    return pd.concat(parts, axis=1).apply(lambda r: ";".join(x for x in r if x), axis=1)


def build_table(prepared: PreparedLas, codes, shares, classes, *, status_all: str | None, include_inputs: bool) -> pd.DataFrame:
    rows = prepared.rows
    t = pd.DataFrame({"original_row": rows["original_row"].to_numpy(), "depth": rows["depth"].to_numpy(),
                      "depth_unit": rows["depth_unit"].to_numpy(), "depth_m": rows["depth_m"].to_numpy()}, index=rows.index)
    eligible = ~rows["no_usable_measurements"].to_numpy()
    t["row_status"] = status_all if status_all else np.where(eligible, ROW_PREDICTED, ROW_NO_MEASUREMENT)
    t["pred_code"] = pd.array(codes, dtype="Int64") if codes is not None else pd.array([pd.NA] * len(t), dtype="Int64")
    t["pred_name"] = t["pred_code"].map(lambda c: LITHOLOGY_NAMES[int(c)] if pd.notna(c) else None).astype(object)
    if shares is not None:
        for j, c in enumerate(classes):
            t[VOTE_SHARE_PREFIX + _safe(LITHOLOGY_NAMES[int(c)])] = shares[:, j]
    t["n_usable_measurements"] = rows["n_usable_measurements"].to_numpy()
    t["unavailable_features"] = _unavailable_text(prepared).to_numpy()
    if include_inputs:
        for f in FEATURES:
            t["input_" + f] = prepared.inspection_input[f].to_numpy()
    return t


def predict_las(source, *, source_name: str | None = None, decisions=None, include_vote_shares: bool = True,
                include_inputs: bool = True, refuse_skipped: bool = True, model: TrustedModel | None = None,
                min_usable_features: int = MIN_USABLE_FEATURES) -> PredictionResult:
    """Prepare a LAS with the approved workflow and predict lithofacies for every eligible depth row.

    Raises: LasReadError/UnsupportedLasError (unreadable), MappingError/ValueError/DecisionsError (invalid decisions),
    UnresolvedDecisions (a person must decide), PredictionRefused (file skipped; only if refuse_skipped=True),
    ModelStoreError (model failed the checksum/compatibility checks).
    """
    dec = coerce(decisions)
    prepared = prepare_las_for_inference(source, source_name=source_name, min_usable_features=min_usable_features,
                                         **dec.prepare_kwargs())
    pending = pending_actions(prepared, dec)
    if pending:
        raise UnresolvedDecisions(pending, prepared)
    n = len(prepared.rows)

    if not prepared.ready:                                    # refused: the model is never loaded, no predictions exist
        table = build_table(prepared, None, None, [], status_all=ROW_FILE_SKIPPED, include_inputs=include_inputs)
        res = PredictionResult("skipped", prepared, table, dec, None, {}, [], n, 0, n)
        if refuse_skipped:
            raise PredictionRefused(res)
        return res

    trusted = model or load_trusted_pipeline()                # SHA-256 + version checks happen inside, before unpickling
    pipe = trusted.pipeline
    X = prepared.model_input                                  # the guarded six-column table
    eligible = X.notna().any(axis=1).to_numpy()
    assert (eligible == ~prepared.rows["no_usable_measurements"].to_numpy()).all()
    codes = np.full(n, np.nan)
    classes = [int(c) for c in pipe.named_steps["model"].classes_]
    shares = np.full((n, len(classes)), np.nan) if include_vote_shares else None
    if eligible.any():
        Xe = X[eligible]
        codes[eligible] = pipe.predict(Xe)
        if include_vote_shares:
            shares[eligible] = pipe.predict_proba(Xe)
    table = build_table(prepared, codes, shares, classes, status_all=None, include_inputs=include_inputs)
    info = {"model_file": trusted.manifest["model_file"], "classes": classes, "trained_with": trusted.manifest["trained_with"],
            "training_units": trusted.manifest["training_units"], "features": trusted.manifest["features"],
            "warnings": list(trusted.warnings)}
    return PredictionResult("predicted", prepared, table, dec, trusted.sha256, info,
                            [c for c in table.columns if c.startswith(VOTE_SHARE_PREFIX)], n,
                            int(eligible.sum()), int((~eligible).sum()))
