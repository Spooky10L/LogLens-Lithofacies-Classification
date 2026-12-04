"""Denominator audit of the dropout sensitivity experiment (read-only with respect to the existing results).

Why it exists
-------------
dropout_experiment.py scores each configuration on the labelled rows that RECEIVED a prediction. When a
configuration leaves some depths with no usable measurement, its denominator is slightly smaller than another's,
so the 22 rows of the summary table are not computed on identical rows. This audit
  (1) accounts for every labelled row in every configuration (predicted / unscored and why), and
  (2) recomputes all metrics on the COMMON rows: labelled rows that received a prediction in ALL 22 configurations.

It does not change any prediction, model setting, threshold or mapping. It recomputes the predictions with
exactly the same steps as the experiment and asserts they reproduce the saved summary to 1e-12, then writes
NEW files only (the original dropout_* files are not opened for writing).

Still a sensitivity analysis on the v1 held-out wells: nothing here tunes the provisional four-of-six rule.

Run (from LogLens_AI/):  python -m src.v2.dropout_audit
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..force_v1 import FEATURES, LITHOLOGY_NAMES, evaluate
from .dropout_experiment import LAS_DIR, OUT, VAL_WELLS, configurations
from .las_io import FORCE_TARGET
from .model_store import load_trusted_pipeline
from .prepare import MIN_USABLE_FEATURES, prepare_las_for_inference

METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
COVERAGE_FORMULA = "prediction_coverage = rows_predicted / labelled_rows_total (labelled rows over all 24 wells)"


def _predictions():
    wells = [w for w in VAL_WELLS.read_text().splitlines() if w.strip()]
    pipe = load_trusted_pipeline().pipeline
    X, well_col, labels, usable = [], [], [], {}
    for w in wells:
        p = prepare_las_for_inference(LAS_DIR / f"{w}.las")
        assert p.ready
        X.append(p.model_input)
        well_col += [w] * len(p.rows)
        labels.append(p.las.held_back[FORCE_TARGET].to_numpy())      # kept aside; used only after prediction
        usable[w] = set(p.usable_features)
    X = pd.concat(X, ignore_index=True)
    well_col, labels_all = np.array(well_col), np.concatenate(labels)
    out = {}
    for cid, removed in configurations():
        avail = [f for f in FEATURES if f not in removed]
        Xc = X.copy()
        Xc[list(removed)] = np.nan
        well_ok_by = {w: len([f for f in avail if f in usable[w]]) >= MIN_USABLE_FEATURES for w in wells}
        well_ok = np.array([well_ok_by[w] for w in well_col])
        has = Xc.notna().any(axis=1).to_numpy()
        y = np.full(len(Xc), np.nan)
        do = well_ok & has
        if do.any():
            y[do] = pipe.predict(Xc[do])
        out[cid] = {"y": y, "well_ok": well_ok, "wells_eligible": int(sum(well_ok_by.values())), "n_avail": len(avail)}
    return wells, labels_all, out


def audit(out_dir: Path = OUT) -> dict:
    wells, labels_all, pred = _predictions()
    lab = ~np.isnan(labels_all)
    y_true = labels_all[lab].astype(int)
    n_total = int(lab.sum())
    saved = pd.read_csv(out_dir / "dropout_summary.csv").set_index("config")

    acc_rows, common = [], np.ones(n_total, dtype=bool)
    for cid, _ in configurations():
        common &= ~np.isnan(pred[cid]["y"][lab])
    n_common = int(common.sum())

    common_rows = []
    for cid, _ in configurations():
        y, well_ok = pred[cid]["y"], pred[cid]["well_ok"]
        yp = y[lab]
        got = ~np.isnan(yp)
        wok_l = well_ok[lab]
        m, _ = evaluate(y_true[got], yp[got].astype(int), sorted(set(y_true[got])))
        s = saved.loc[cid]
        for k in METRICS:                                        # the audit must reproduce the saved numbers exactly
            assert abs(m[k] - float(s[k])) < 1e-12, (cid, k)
        assert int(got.sum()) == int(s["predicted_labelled_rows"])
        acc_rows.append({
            "config": cid, "n_available_curves": pred[cid]["n_avail"], "labelled_rows_total": n_total,
            "rows_predicted": int(got.sum()), "rows_unscored": int((~got).sum()),
            "unscored_in_skipped_wells": int((~wok_l).sum()),
            "unscored_no_usable_measurement_in_processed_wells": int((wok_l & ~got).sum()),
            "coverage": float(got.sum() / n_total), "coverage_formula": "rows_predicted / labelled_rows_total",
            "wells_parsed": len(wells), "wells_eligible_for_prediction": pred[cid]["wells_eligible"],
            "wells_skipped": len(wells) - pred[cid]["wells_eligible"],
            "metric_denominator_rows": int(got.sum()),
            "metric_denominator_note": "accuracy, balanced accuracy, macro-F1 and weighted-F1 use ONLY the predicted labelled rows",
            "accuracy_if_unscored_counted_wrong": float((yp[got].astype(int) == y_true[got]).sum() / n_total)})
        # common-row recomputation (identical rows for every configuration)
        mc, _ = evaluate(y_true[common], yp[common].astype(int), sorted(set(y_true[common])))
        row = {"config": cid, "n_available_curves": pred[cid]["n_avail"], "common_rows": n_common,
               "common_fraction_of_labelled": n_common / n_total, "n_classes_scored_common": mc["n_classes_scored"]}
        for k in METRICS:
            row[k + "_common"] = mc[k]
            row[k + "_original"] = float(s[k])
            row[k + "_change"] = mc[k] - float(s[k])
        common_rows.append(row)
    A, C = pd.DataFrame(acc_rows), pd.DataFrame(common_rows)
    base = C.loc[C["config"] == "all6"].iloc[0]
    for k in ("balanced_accuracy", "macro_f1"):
        C[f"{k}_common_delta_vs_all6"] = C[f"{k}_common"] - base[f"{k}_common"]
    A.to_csv(out_dir / "dropout_accounting.csv", index=False)
    C.to_csv(out_dir / "dropout_common_rows_metrics.csv", index=False)
    (out_dir / "DROPOUT_AUDIT.md").write_text(render_markdown(A, C, n_total, n_common))
    meta = {"n_labelled": n_total, "n_common_rows": n_common, "common_fraction": n_common / n_total,
            "reproduced_saved_summary_exactly": True, "coverage_formula": COVERAGE_FORMULA}
    (out_dir / "dropout_audit_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"accounting": A, "common": C, "meta": meta}


def render_markdown(A: pd.DataFrame, C: pd.DataFrame, n_total: int, n_common: int) -> str:
    f = lambda v: f"{v:.4f}"
    L = ["# LogLens v2: dropout experiment, denominator audit", "",
         "Sensitivity analysis on the v1 held-out wells; it tunes nothing and does not validate the provisional four-of-six rule. "
         "Existing predictions, metrics and files are unchanged; this audit only adds accounting and a common-rows comparison.", "",
         "## 1. Which rows the original metrics use", "",
         "**Yes: the original table's accuracy, balanced accuracy, macro-F1 and weighted-F1 are computed only on labelled rows that "
         "received a prediction.** A labelled row without a prediction (a depth with no usable measurement, or a row in a skipped well) "
         "is excluded from those four metrics and lowers *coverage* instead. Because the excluded rows differ between configurations, the "
         "original 22 rows were not scored on exactly identical rows. "
         f"Coverage formula: `{COVERAGE_FORMULA}`.", "",
         "## 2. Row and well accounting (all 22 configurations)", "",
         f"Labelled validation rows available: **{n_total:,}** in every configuration.", "",
         "| Config | Curves | Predicted | Unscored | (skipped wells) | (no usable meas.) | Coverage | Wells parsed / eligible / skipped | Metric denominator |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in A.iterrows():
        L.append(f"| {r['config']} | {r['n_available_curves']} | {r['rows_predicted']:,} | {r['rows_unscored']:,} | "
                 f"{r['unscored_in_skipped_wells']:,} | {r['unscored_no_usable_measurement_in_processed_wells']:,} | {r['coverage']:.6f} | "
                 f"{r['wells_parsed']} / {r['wells_eligible_for_prediction']} / {r['wells_skipped']} | {r['metric_denominator_rows']:,} |")
    L += ["", "## 3. Paired comparison on common rows", "",
          f"Common rows = labelled rows that received a prediction in **all 22** configurations: **{n_common:,}** "
          f"({n_common / n_total:.4%} of {n_total:,}). Every configuration below is scored on exactly these rows.", "",
          "| Config | Curves | Acc (common) | Bal. acc (common) | Macro-F1 (common) | Weighted-F1 (common) | Macro-F1 original | Change |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in C.iterrows():
        L.append(f"| {r['config']} | {r['n_available_curves']} | {f(r['accuracy_common'])} | {f(r['balanced_accuracy_common'])} | "
                 f"{f(r['macro_f1_common'])} | {f(r['weighted_f1_common'])} | {f(r['macro_f1_original'])} | {r['macro_f1_change']:+.4f} |")
    L += ["", "Files: `dropout_accounting.csv`, `dropout_common_rows_metrics.csv` (also holds original values and changes for all four metrics), "
          "`dropout_audit_metadata.json`. The original `dropout_summary.csv`, `dropout_per_class.csv` and report are unchanged.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    audit()
    print((OUT / "DROPOUT_AUDIT.md").read_text())
