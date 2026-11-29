"""Denominator audit of the dropout experiment: accounting identities and common-row recomputation."""
import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from src.v2 import dropout_audit as da

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v2_dropout"
needs = pytest.mark.skipif(not (OUT / "dropout_accounting.csv").exists(), reason="audit not run locally")


@needs
def test_every_labelled_row_and_well_is_accounted_for_in_all_22_configurations():
    A = pd.read_csv(OUT / "dropout_accounting.csv")
    S = pd.read_csv(OUT / "dropout_summary.csv")
    assert len(A) == 22 and A["config"].tolist() == S["config"].tolist()
    assert A["labelled_rows_total"].eq(286_870).all()
    assert (A["rows_predicted"] + A["rows_unscored"] == A["labelled_rows_total"]).all()
    assert (A["unscored_in_skipped_wells"] + A["unscored_no_usable_measurement_in_processed_wells"] == A["rows_unscored"]).all()
    assert (A["wells_eligible_for_prediction"] + A["wells_skipped"] == A["wells_parsed"]).all() and A["wells_parsed"].eq(24).all()
    assert ((A["rows_predicted"] / A["labelled_rows_total"]) - A["coverage"]).abs().lt(1e-12).all()
    assert (A["metric_denominator_rows"] == A["rows_predicted"]).all()          # metrics use ONLY predicted rows
    assert (A["rows_predicted"].to_numpy() == S["predicted_labelled_rows"].to_numpy()).all()
    assert (A["coverage"].to_numpy() == pytest.approx(S["prediction_coverage"].to_numpy(), abs=1e-12))
    assert A["coverage_formula"].eq("rows_predicted / labelled_rows_total").all()


@needs
def test_common_rows_are_an_intersection_and_original_metrics_are_preserved():
    A = pd.read_csv(OUT / "dropout_accounting.csv")
    C = pd.read_csv(OUT / "dropout_common_rows_metrics.csv")
    S = pd.read_csv(OUT / "dropout_summary.csv").set_index("config")
    meta = json.loads((OUT / "dropout_audit_metadata.json").read_text())
    n = int(C["common_rows"].iloc[0])
    assert len(C) == 22 and C["common_rows"].eq(n).all() and n == meta["n_common_rows"]
    assert n <= A["rows_predicted"].min()                                         # intersection cannot exceed any configuration
    assert n >= 286_870 - A["rows_unscored"].sum()                               # and is at least total minus the union bound
    assert abs(C["common_fraction_of_labelled"].iloc[0] - n / 286_870) < 1e-12
    for k in da.METRICS:                                                          # originals reproduced exactly; change = common - original
        assert (C[k + "_original"].to_numpy() == pytest.approx(S.loc[C["config"], k].to_numpy(), abs=1e-12))
        assert ((C[k + "_common"] - C[k + "_original"]) - C[k + "_change"]).abs().lt(1e-12).all()


def test_audit_never_overwrites_the_original_result_files_and_asserts_reproduction():
    src = inspect.getsource(da)
    for original in ("dropout_summary.csv", "dropout_per_class.csv", "dropout_metadata.json", "DROPOUT_SENSITIVITY.md"):
        assert f'out_dir / "{original}").to_csv' not in src and f'(out_dir / "{original}").write_text' not in src
    assert "assert abs(m[k] - float(s[k])) < 1e-12" in src                         # predictions reproduce the saved table exactly
    assert "rows_predicted / labelled_rows_total" in da.COVERAGE_FORMULA


@needs
def test_audit_report_states_predicted_rows_only_and_per_class_csv_is_complete():
    md = (OUT / "DROPOUT_AUDIT.md").read_text()
    assert "computed only on labelled rows that received a prediction" in md and "tunes nothing" in md
    PC = pd.read_csv(OUT / "dropout_per_class.csv")
    assert len(PC) == 22 * 12 and PC.groupby("config").size().eq(12).all()
    b = PC[PC["class_name"] == "Basement"]
    assert b["f1"].isna().all() and b["status"].str.startswith("not scorable").all()
