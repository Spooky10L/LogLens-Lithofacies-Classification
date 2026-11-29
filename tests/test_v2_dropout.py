"""Dropout sensitivity experiment: structure, label-leakage guard and saved-result consistency."""
import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from src.force_v1 import FEATURES
from src.v2 import dropout_experiment as dx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v2_dropout"
needs_results = pytest.mark.skipif(not (OUT / "dropout_summary.csv").exists(), reason="experiment not run locally")


def test_exactly_22_configurations_baseline_6_singles_15_pairs():
    cfgs = dx.configurations()
    assert len(cfgs) == 22 and len({c for c, _ in cfgs}) == 22
    sizes = [len(r) for _, r in cfgs]
    assert sizes.count(0) == 1 and sizes.count(1) == 6 and sizes.count(2) == 15
    assert {r[0] for _, r in cfgs if len(r) == 1} == set(FEATURES)
    assert len({frozenset(r) for _, r in cfgs}) == 22


def test_labels_are_not_used_before_predictions_are_made():
    src = inspect.getsource(dx.run)
    predict_block = src[src.index("# 2. predict"):src.index("# 3. only now")]
    for forbidden in ("labels_all", "y_true", "FORCE_TARGET", "lab[", "evaluate("):
        assert forbidden not in predict_block
    assert "prepare_las_for_inference" in src and "model_input" in src          # inputs come from the unified pipeline
    assert "pipe.predict(Xc[do])" in predict_block


@needs_results
def test_saved_results_are_complete_and_consistent():
    S = pd.read_csv(OUT / "dropout_summary.csv")
    PC = pd.read_csv(OUT / "dropout_per_class.csv")
    meta = json.loads((OUT / "dropout_metadata.json").read_text())
    assert len(S) == 22 and S["labelled_eval_rows"].nunique() == 1 and S["labelled_eval_rows"].iloc[0] == 286_870
    assert S["wells_total"].eq(24).all() and (S["prediction_coverage"] <= 1).all() and (S["prediction_coverage"] > 0.9).all()
    assert sorted(S["n_available_curves"].unique()) == [4, 5, 6]
    assert len(PC) == 22 * 12 and PC.groupby("config").size().eq(12).all()
    b = PC[PC["class_name"] == "Basement"]                                          # absent from truth: never a zero score
    assert b["f1"].isna().all() and b["recall"].isna().all() and b["status"].str.startswith("not scorable").all()
    assert PC[PC["class_name"] == "Dolomite"]["f1"].notna().all()                    # genuinely scored classes keep their numbers
    assert meta["rule_status"] == "provisional" and "not independent validation" in meta["kind"]
    p = meta["baseline_parity_with_v1"]
    assert p["scored_rows_identical_to_saved_v1_predictions"] and p["baseline_metrics_equal_v1_recomputed_on_same_rows"]
    assert p["labelled_rows_flagged_no_usable_measurement_in_baseline"] == 1
    base = S[S["config"] == "all6"].iloc[0]
    v1 = json.loads((ROOT / "models" / "v1" / "metrics.json").read_text())["metrics_validation"]["random_forest"]
    assert abs(base["macro_f1"] - v1["macro_f1"]) < 1e-5 and round(base["accuracy"], 4) == 0.6786   # differs only by the flagged row
    assert meta["model_sha256"] == json.loads((ROOT / "models" / "v1" / "model_manifest.json").read_text())["sha256"]


@needs_results
def test_report_states_sensitivity_not_validation_and_sets_no_cutoff():
    md = (OUT / "DROPOUT_SENSITIVITY.md").read_text()
    assert "sensitivity analysis, not an independent validation" in md and "not** tuned" in md
    assert "No acceptability cutoff is defined here" in md and "n/a" in md
