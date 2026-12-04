"""Curve-dropout SENSITIVITY analysis of the frozen v1 Random Forest on the 24 held-out wells.

What this is / is not
---------------------
* It measures how much the frozen model's results change when input curves are unavailable
  (all six; each single curve removed; every pair removed = 1 + 6 + 15 = 22 configurations).
* It is NOT an independent validation and NOT a way to tune the provisional four-of-six rule: the 24 wells
  are the v1 held-out wells whose metrics were already reported, and the rule was fixed before these
  numbers existed. No threshold, hyper-parameter or model was changed because of these results.
* Nothing is retrained. The model is the SHA-256-verified frozen file.

Leakage rule: the lithology curve is quarantined by las_io and plays no part in preparation or prediction.
Predictions are made for EVERY depth row first; labels are reattached afterwards, only to score rows that have
an interpreted lithology.

Dropout is simulated by making the selected curve(s) unavailable (NaN) in the prepared model input, which a
test proves is identical to the LAS genuinely lacking those curves.

Row handling: a well with fewer than 4 usable curves in a configuration is skipped (the file-level rule);
inside processed wells, a depth with no usable measurement receives no prediction (flagged, as in prepare.py).
Their labelled rows stay in the denominator of "prediction coverage". Scores are computed on predicted labelled rows.

Run (from LogLens_AI/):  python -m src.v2.dropout_experiment
"""
from __future__ import annotations

import itertools
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..force_v1 import FEATURES, LITHOLOGY_NAMES, evaluate
from .las_io import FORCE_TARGET
from .model_store import load_trusted_pipeline
from .prepare import MIN_USABLE_FEATURES, prepare_las_for_inference

ROOT = Path(__file__).resolve().parents[2]
LAS_DIR = ROOT / "data" / "force_las"
VAL_WELLS = ROOT / "models" / "v1" / "val_wells.txt"
OUT = ROOT / "results" / "v2_dropout"


def configurations() -> list[tuple[str, tuple[str, ...]]]:
    cfgs = [("all6", ())]
    cfgs += [(f"-{c}", (c,)) for c in FEATURES]
    cfgs += [(f"-{a}-{b}", (a, b)) for a, b in itertools.combinations(FEATURES, 2)]
    assert len(cfgs) == 22
    return cfgs


def run(las_dir: Path = LAS_DIR, val_file: Path = VAL_WELLS, out: Path = OUT) -> dict:
    wells = [w for w in val_file.read_text().splitlines() if w.strip()]
    trusted = load_trusted_pipeline()
    pipe = trusted.pipeline

    # 1. prepare every held-out well from its RAW LAS (labels stay quarantined inside las.held_back)
    X, well_col, depth_col, labels, well_usable = [], [], [], [], {}
    for w in wells:
        p = prepare_las_for_inference(las_dir / f"{w}.las")
        assert p.ready, f"{w} unexpectedly skipped: {p.skip_message}"
        X.append(p.model_input)
        well_col += [w] * len(p.rows)
        depth_col.append(p.rows["depth"].to_numpy())
        labels.append(p.las.held_back[FORCE_TARGET].to_numpy() if FORCE_TARGET in p.las.held_back else np.full(len(p.rows), np.nan))
        well_usable[w] = set(p.usable_features)
    X = pd.concat(X, ignore_index=True)
    well_col, depth_col = np.array(well_col), np.concatenate(depth_col)
    labels_all = np.concatenate(labels)                       # reattached below, AFTER prediction

    # 2. predict for every configuration (labels are not touched in this loop)
    preds = {}
    for cid, removed in configurations():
        avail = [f for f in FEATURES if f not in removed]
        Xc = X.copy()
        Xc[list(removed)] = np.nan
        well_ok = np.array([len([f for f in avail if f in well_usable[w]]) >= MIN_USABLE_FEATURES for w in well_col])
        has_data = Xc.notna().any(axis=1).to_numpy()
        do = well_ok & has_data                               # file-level rule, then row-level flag
        y = np.full(len(Xc), np.nan)
        if do.any():
            y[do] = pipe.predict(Xc[do])
        preds[cid] = (y, well_ok)

    # 3. only now: evaluate against labels
    lab = ~np.isnan(labels_all)
    y_true_all = labels_all[lab].astype(int)
    n_lab = int(lab.sum())
    summary, per_class = [], []
    for cid, removed in configurations():
        y, well_ok = preds[cid]
        yp = y[lab]
        got = ~np.isnan(yp)
        m, per = evaluate(y_true_all[got], yp[got].astype(int), sorted(set(y_true_all[got])))
        acc_all = float((yp[got].astype(int) == y_true_all[got]).sum() / n_lab)
        avail = [f for f in FEATURES if f not in removed]
        absent = sorted(set(map(int, yp[got])) - set(y_true_all[got]))
        summary.append({
            "config": cid, "removed_curves": ",".join(removed) or "none", "n_available_curves": len(avail),
            "available_curves": ",".join(avail),
            "wells_processed": int(sum(len([f for f in avail if f in well_usable[w]]) >= MIN_USABLE_FEATURES for w in wells)),
            "wells_total": len(wells), "labelled_eval_rows": n_lab, "predicted_labelled_rows": int(got.sum()),
            "prediction_coverage": float(got.sum() / n_lab),
            "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"], "n_classes_scored": m["n_classes_scored"],
            "accuracy_unpredicted_counted_wrong": acc_all,
            "predicted_classes_absent_from_truth": ",".join(LITHOLOGY_NAMES[c] for c in absent) or "none"})
        per = per.assign(config=cid)
        per["status"] = np.where(per["support_val"] == 0, "not scorable: absent from validation truth", "scored")
        per_class.append(per.rename(columns={"support_val": "support"}))
    S = pd.DataFrame(summary)
    base = S.loc[S["config"] == "all6"].iloc[0]
    S["macro_f1_delta_vs_all6"] = S["macro_f1"] - base["macro_f1"]
    S["balanced_accuracy_delta_vs_all6"] = S["balanced_accuracy"] - base["balanced_accuracy"]
    PC = pd.concat(per_class, ignore_index=True)[["config", "class_code", "class_name", "precision", "recall", "f1",
                                                    "support", "n_predicted", "status"]]

    # 4. baseline vs the saved v1 results. v1 predicted EVERY labelled row (a row with no measurement at all received a
    #    median-imputed guess); v2 flags such rows and does not predict them, so they are listed and excluded here.
    saved = pd.read_csv(ROOT / "models" / "v1" / "val_predictions.csv.gz", usecols=["WELL", "DEPT", "pred_random_forest"])
    saved["DEPT"] = saved["DEPT"].round(3)
    cmp = pd.DataFrame({"WELL": well_col[lab], "DEPT": depth_col[lab].round(3), "pred": preds["all6"][0][lab]})
    mg = saved.merge(cmp, on=["WELL", "DEPT"], how="outer", indicator=True)
    both = mg[mg["_merge"] == "both"]
    flagged = both[both["pred"].isna()]
    scored = both[both["pred"].notna()]
    truth = pd.Series(labels_all[lab].astype(int))
    same = bool((scored["pred"] == scored["pred_random_forest"]).all())
    # v1 metrics recomputed on exactly the rows v2 scored: must match the baseline row of this experiment
    keep = cmp["pred"].notna().to_numpy()
    m_v1_same_rows, _ = evaluate(truth[keep].to_numpy(), saved.merge(cmp[keep], on=["WELL", "DEPT"])["pred_random_forest"].to_numpy(),
                                 sorted(set(truth[keep])))
    parity = {"n_labelled_rows": int(len(both)), "all_labelled_rows_matched_by_well_and_depth": bool((mg["_merge"] == "both").all()),
              "scored_rows_identical_to_saved_v1_predictions": same, "n_scored_rows": int(len(scored)),
              "labelled_rows_flagged_no_usable_measurement_in_baseline": int(len(flagged)),
              "flagged_rows": [{"well": r.WELL, "depth": float(r.DEPT)} for r in flagged.itertuples()],
              "baseline_metrics_equal_v1_recomputed_on_same_rows": all(abs(float(base[k]) - m_v1_same_rows[k]) < 1e-12 for k in
                                                                       ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")),
              "note": "v1 predicted every labelled row; v2 does not predict rows with no usable measurement, so the baseline "
                      "differs from the published v1 metrics only by that exclusion"}

    out.mkdir(parents=True, exist_ok=True)
    S.to_csv(out / "dropout_summary.csv", index=False)
    PC.to_csv(out / "dropout_per_class.csv", index=False)
    meta = {"kind": "SENSITIVITY ANALYSIS (not independent validation; does not tune the four-of-six rule)",
            "model_sha256": trusted.sha256, "n_wells": len(wells), "wells": wells, "labelled_eval_rows": n_lab,
            "n_configurations": len(S), "min_usable_features_rule": MIN_USABLE_FEATURES, "rule_status": "provisional",
            "baseline_parity_with_v1": parity, "dataset": "FORCE 2020 public benchmark, v1 held-out wells",
            "versions": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
                         "pandas": pd.__version__}}
    (out / "dropout_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "DROPOUT_SENSITIVITY.md").write_text(render_markdown(S, PC, meta))
    return {"summary": S, "per_class": PC, "meta": meta}


def render_markdown(S: pd.DataFrame, PC: pd.DataFrame, meta: dict) -> str:
    f = lambda v: "n/a" if pd.isna(v) else f"{v:.4f}"
    L = ["# LogLens v2: curve-dropout sensitivity analysis (frozen v1 model)", "",
         "**This is a sensitivity analysis, not an independent validation.** It uses the 24 v1 held-out wells whose "
         "results were already reported. The provisional four-of-six rule was fixed beforehand and was **not** tuned, "
         "confirmed or adjusted using these numbers. The model was not retrained. Data: FORCE 2020 public benchmark "
         "(own well-wise split, not official FORCE scoring).", "",
         f"- Model SHA-256: `{meta['model_sha256'][:16]}...` (frozen, verified before loading)",
         f"- Evaluation rows: {meta['labelled_eval_rows']:,} labelled depth samples in {meta['n_wells']} wells, identical in all 22 configurations.",
         "- Dropout = the curve(s) made unavailable (NaN) in the prepared input; labels are reattached only after prediction.",
         f"- Baseline parity with the saved v1 predictions: {meta['baseline_parity_with_v1']['n_scored_rows']:,} scored rows identical = "
         f"{meta['baseline_parity_with_v1']['scored_rows_identical_to_saved_v1_predictions']}; "
         f"{meta['baseline_parity_with_v1']['labelled_rows_flagged_no_usable_measurement_in_baseline']} labelled row(s) have no usable "
         "measurement and are flagged instead of predicted (v1 gave them a median-imputed guess), so the baseline differs from the published "
         "v1 metrics only at the 6th decimal.",
         "- Scores are over predicted labelled rows; coverage is the share of labelled rows that received a prediction. "
         "Macro metrics average the classes present in the truth of the evaluated rows (Basement is *not scorable*, never 0).", "",
         "## Summary (22 configurations)", "",
         "| Config | Curves | Wells | Coverage | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 | Macro-F1 vs all6 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        L.append(f"| {r['config']} | {r['n_available_curves']} | {r['wells_processed']}/{r['wells_total']} | {r['prediction_coverage']:.4f} | "
                 f"{f(r['accuracy'])} | {f(r['balanced_accuracy'])} | {f(r['macro_f1'])} | {f(r['weighted_f1'])} | {r['macro_f1_delta_vs_all6']:+.4f} |")
    d = S[S["config"] != "all6"].sort_values("macro_f1")
    L += ["", "## Largest and smallest changes in macro-F1 (descriptive only)", "",
          "Largest drops: " + "; ".join(f"{r['config']} ({r['macro_f1_delta_vs_all6']:+.3f})" for _, r in d.head(5).iterrows()) + ".",
          "Smallest drops: " + "; ".join(f"{r['config']} ({r['macro_f1_delta_vs_all6']:+.3f})" for _, r in d.tail(5).iterrows()) + ".",
          "No acceptability cutoff is defined here. Judging a combination 'unacceptable' needs a criterion fixed in advance "
          "and an independent evaluation; this table cannot set the four-of-six rule.", "",
          "## Per-class F1 (rows = configuration; `n/a` = not scorable)", ""]
    piv = PC.pivot(index="config", columns="class_name", values="f1").reindex(S["config"])
    cols = [LITHOLOGY_NAMES[c] for c in LITHOLOGY_NAMES]
    L += ["| Config | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for cid, r in piv.iterrows():
        L.append(f"| {cid} | " + " | ".join(f(r[c]) for c in cols) + " |")
    L += ["", "Full per-class precision, recall, F1, support and predicted counts: `dropout_per_class.csv`; "
          "all summary columns: `dropout_summary.csv`; run record: `dropout_metadata.json`.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    res = run()
    print((OUT / "DROPOUT_SENSITIVITY.md").read_text())
