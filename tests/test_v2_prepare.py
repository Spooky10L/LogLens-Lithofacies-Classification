"""Step 3 tests: the unified LAS preparation pipeline (src/v2/prepare.py). Synthetic LAS files are built with
tests/las_builder.py (no whitespace-splitting of well names); one end-to-end parity test uses the real 15_9-13 well."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from las_builder import build_las

from src.audit_force_las import parse_las
from src.force_v1 import FEATURES
from src.v2 import prepare as P
from src.v2.curve_mapping import MappingError
from src.v2.las_io import UnsupportedLasError
from src.v2.preprocess import prepare_features
from src.v2.prepare import CELL_CODES, PreparationSkipped, prepare_las_for_inference

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "force_las" / "15_9-13.las"
STD = {"GR": "gAPI", "RHOB": "g/cm3", "NPHI": "m3/m3", "RDEP": "ohm.m", "DTC": "us/ft", "CALI": "in"}
N = 300


@pytest.fixture(scope="module")
def df():
    r = np.random.RandomState(1)
    return pd.DataFrame({"GR": 30 + 80 * r.rand(N), "RHOB": 2.0 + 0.7 * r.rand(N), "NPHI": 0.05 + 0.4 * r.rand(N),
                         "RDEP": 0.5 + 40 * r.rand(N), "DTC": 60 + 90 * r.rand(N), "CALI": 8 + 4 * r.rand(N)})


def cur(df, drop=(), units=None, descr=None, extra=()):
    u, d = {**STD, **(units or {})}, descr or {}
    return [(f, u[f], d.get(f, f"{f} curve"), df[f].to_numpy()) for f in FEATURES if f not in drop] + list(extra)


def las_text(df, curves, depth=None, **kw):
    return build_las(1000 + np.arange(len(df)) * 0.152 if depth is None else depth, curves, **kw)


def run(df, curves, **kw):
    kw_las = kw.pop("las_kw", {})
    return prepare_las_for_inference(las_text(df, curves, **kw_las), **kw)


def assert_accounting(p, n=N):
    rec = p.qc.reconciliation
    assert rec["reconciled"].all() and (rec["n_rows"] == n).all() and set(rec.columns) >= set(CELL_CODES)
    assert len(p.inspection_input) == n == len(p.rows) == len(p.cell_status)
    assert p.qc.row_summary["rows_preserved"]


# ======================= 1-5: availability and the four-of-six file rule =======================
def test_all_six_canonical_curves(df):
    p = run(df, cur(df))
    assert p.status == "ready" and p.usable_features == FEATURES and p.skip_reason_code is None
    assert list(p.model_input.columns) == FEATURES and p.model_input.dtypes.eq("float64").all()
    pd.testing.assert_frame_equal(p.model_input.reset_index(drop=True), df[FEATURES], check_exact=True)   # exact values
    assert all(r.confirmation == "auto_canonical" and r.mapping_class == "canonical" and r.usable for r in p.feature_records)
    assert (p.cell_status == P.VALID).all().all() and not p.qc.required_actions
    assert_accounting(p)


def test_five_usable_curves_proceeds(df):
    p = run(df, cur(df, drop=("NPHI",)))
    assert p.status == "ready" and len(p.usable_features) == 5 and "NPHI" not in p.usable_features
    assert p.model_input["NPHI"].isna().all() and (p.cell_status["NPHI"] == P.NOT_MAPPED).all()
    rec = next(r for r in p.feature_records if r.feature == "NPHI")
    assert rec.reason_codes == ["curve_not_found"] and not rec.usable
    assert_accounting(p)


def test_exactly_four_usable_curves_proceeds(df):
    p = run(df, cur(df, drop=("NPHI", "CALI")))
    assert p.status == "ready" and len(p.usable_features) == 4 and p.qc.file_status["rule_status"] == "provisional"
    assert_accounting(p)


def test_three_usable_curves_is_skipped_with_clear_reason_and_rows_kept(df):
    p = run(df, cur(df, drop=("NPHI", "CALI", "DTC")))
    assert p.status == "skipped" and p.skip_reason_code == "fewer_than_4_usable_features" and not p.ready
    assert "3 of 6" in p.skip_message and "NPHI" in p.skip_message and "at least 4" in p.skip_message
    with pytest.raises(PreparationSkipped, match="fewer_than_4_usable_features"):
        _ = p.model_input
    assert len(p.inspection_input) == N and len(p.rows) == N                     # skipped file keeps every original row
    assert (p.rows["depth"].to_numpy() == 1000 + np.arange(N) * 0.152).all()
    assert p.qc.file_status["status"] == "skipped" and p.qc.file_status["n_usable_features"] == 3
    assert_accounting(p)


def test_missing_features_are_nan_columns_in_the_exact_schema(df):
    p = run(df, cur(df, drop=("RHOB", "DTC")))
    mi = p.model_input
    assert list(mi.columns) == FEATURES                                            # order unchanged
    assert mi["RHOB"].isna().all() and mi["DTC"].isna().all()
    pd.testing.assert_series_equal(mi["GR"].reset_index(drop=True), df["GR"], check_names=False, check_exact=True)
    assert not mi[["GR", "NPHI", "RDEP", "CALI"]].isna().any().any()                # nothing invented elsewhere


def test_curve_mapped_but_with_no_valid_values_is_not_usable(df):
    d = df.copy(); d["GR"] = np.nan
    p = run(d, cur(d))
    assert "GR" not in p.usable_features and next(r for r in p.feature_records if r.feature == "GR").reason_codes == ["no_valid_samples"]
    assert (p.cell_status["GR"] == P.RAW_MISSING).all()


# ======================= 6-10: mapping evidence, units =======================
def test_verified_alias_requires_confirmation(df):
    c = cur(df, drop=("RDEP",)) + [("ILD", "ohm.m", "Deep induction resistivity", df["RDEP"].to_numpy())]
    p = run(df, c)
    rec = next(r for r in p.feature_records if r.feature == "RDEP")
    assert not rec.usable and rec.mapping_status == "needs_confirmation" and rec.reason_codes == ["mapping_unresolved"]
    assert p.model_input["RDEP"].isna().all() and p.status == "ready"                # other five still fine
    assert any(a["action"] == "confirm_alias" and a["feature"] == "RDEP" for a in p.qc.required_actions)
    q = run(df, c, mapping_choices={"RDEP": "ILD"})
    rec = next(r for r in q.feature_records if r.feature == "RDEP")
    assert rec.usable and rec.mnemonic == "ILD" and rec.mapping_class == "verified_alias" and rec.confirmation == "user_confirmed"
    assert all(rec.evidence.values()) and rec.mapping_source == "user"
    pd.testing.assert_series_equal(q.model_input["RDEP"].reset_index(drop=True), df["RDEP"], check_names=False, check_exact=True)


def test_unverified_alias_requires_explicit_selection(df):
    c = cur(df, drop=("RHOB",)) + [("DEN", "g/cc", "", df["RHOB"].to_numpy())]
    p = run(df, c)
    rec = next(r for r in p.feature_records if r.feature == "RHOB")
    assert not rec.usable and rec.mapping_class == "unverified_alias" and rec.mnemonic is None
    assert any(a["action"] == "select_curve" for a in p.qc.required_actions)
    q = run(df, c, mapping_choices={"RHOB": "DEN"})
    rec = next(r for r in q.feature_records if r.feature == "RHOB")
    assert rec.usable and rec.confirmation == "user_confirmed" and rec.mapping_class == "unverified_alias"
    assert rec.evidence["description_supports"] is False
    assert q.mapping.features["RHOB"].warnings                                    # incomplete evidence is recorded


def test_ambiguous_mappings_are_blocked(df):
    dup = cur(df) + [("GR", "gAPI", "second gamma", df["GR"].to_numpy() * 1.2)]
    p = run(df, dup)
    assert "GR" not in p.usable_features and p.model_input["GR"].isna().all()
    shallow = cur(df, drop=("RDEP",)) + [("RMED", "ohm.m", "medium", df["RDEP"].to_numpy()), ("RSHA", "ohm.m", "shallow", df["RDEP"].to_numpy())]
    q = run(df, shallow)
    assert "RDEP" not in q.usable_features and q.mapping.not_deep_resistivity == ["RMED", "RSHA"]
    with pytest.raises(MappingError, match="DEEP"):
        run(df, shallow, mapping_choices={"RDEP": "RMED"})
    sgr = cur(df, drop=("GR",)) + [("SGR", "gAPI", "spectral gamma", df["GR"].to_numpy())]
    assert "GR" not in run(df, sgr).usable_features


def test_unsupported_declared_unit_is_blocked_and_cannot_be_overridden(df):
    p = run(df, cur(df, units={"GR": "cps"}), mapping_choices={"GR": "GR"})
    rec = next(r for r in p.feature_records if r.feature == "GR")
    assert rec.unit_status == "blocked" and "unit_blocked" in rec.reason_codes and p.model_input["GR"].isna().all()
    assert (p.cell_status["GR"] == P.UNIT_UNAVAILABLE).all()
    with pytest.raises(ValueError, match="incompatible"):
        run(df, cur(df, units={"GR": "cps"}), mapping_choices={"GR": "GR"}, unit_confirmations={"GR": "gAPI"})
    # an alias confirmation cannot launder a contradictory declared unit
    c = cur(df, drop=("RHOB",)) + [("DEN", "mm", "Bulk density", df["RHOB"].to_numpy())]      # 'mm' is a caliper unit
    q = run(df, c, mapping_choices={"RHOB": "DEN"})
    assert next(r for r in q.feature_records if r.feature == "RHOB").unit_status == "blocked" and "RHOB" not in q.usable_features
    with pytest.raises(ValueError, match="incompatible|cannot be overridden"):
        run(df, c, mapping_choices={"RHOB": "DEN"}, unit_confirmations={"RHOB": "g/cm3"})


def test_missing_unit_needs_explicit_confirmation(df):
    d = df.copy(); d["CALI"] = d["CALI"] * 25.4                                     # really millimetres
    c = cur(d, units={"CALI": ""})
    p = run(d, c)
    assert "CALI" not in p.usable_features and p.mapping.features["CALI"].status == "needs_selection"
    q = run(d, c, mapping_choices={"CALI": "CALI"})
    rec = next(r for r in q.feature_records if r.feature == "CALI")
    assert not rec.usable and "unit_unconfirmed" in rec.reason_codes and any(a["action"] == "confirm_unit" for a in q.qc.required_actions)
    assert q.model_input["CALI"].isna().all()                                       # NOT assumed to be inches
    r = run(d, c, mapping_choices={"CALI": "CALI"}, unit_confirmations={"CALI": "mm"})
    rec = next(x for x in r.feature_records if x.feature == "CALI")
    assert rec.usable and rec.unit_user_confirmed == "mm" and rec.unit_status == "converted"
    np.testing.assert_allclose(r.model_input["CALI"].to_numpy(), df["CALI"].to_numpy(), rtol=1e-12)


def test_unit_conversion_through_the_pipeline(df):
    d = df.copy(); d["RHOB"] *= 1000; d["NPHI"] *= 100
    p = run(d, cur(d, units={"RHOB": "kg/m3", "NPHI": "%"}))
    assert {r.feature: r.unit_status for r in p.feature_records}["RHOB"] == "converted"
    np.testing.assert_allclose(p.model_input[["RHOB", "NPHI"]].to_numpy(), df[["RHOB", "NPHI"]].to_numpy(), rtol=1e-12)


# ======================= 11-13: sentinels =======================
def test_confident_sentinel_is_removed_before_unit_conversion(df):
    d = df.copy(); d["CALI"] = d["CALI"] * 25.4; d.loc[7, "CALI"] = -9999.0
    p = run(d, cur(d, units={"CALI": "mm"}))
    assert np.isnan(p.model_input["CALI"].iloc[7])                                  # not -393.7 in
    assert p.cell_status["CALI"].iloc[7] == P.SENTINEL_UNAVAILABLE and p.rows["has_sentinel_flag"].iloc[7]
    f = p.qc.sentinel_flags.iloc[0]
    assert (f["curve"], f["row"], f["value"]) == ("CALI", 7, -9999.0) and f["depth"] == pytest.approx(1000 + 7 * 0.152)
    assert "NULL sentinel" in f["reason"]
    assert (p.las.curves["CALI"].iloc[7] == -9999.0)                                # raw preserved
    assert p.model_input["CALI"].drop(7).notna().all() and len(p.model_input) == N  # no row deleted
    assert_accounting(p)


def test_unresolved_ambiguous_sentinel_blocks_the_curve_and_the_file_rule(df):
    d = df.copy(); d.loc[[3, 4], "RDEP"] = 9999.0
    p = run(d, cur(d))
    rec = next(r for r in p.feature_records if r.feature == "RDEP")
    assert not rec.usable and "blocked_ambiguous_sentinel_review" in rec.reason_codes and "RDEP" in p.qc.blocked_sentinel_curves
    assert p.model_input["RDEP"].isna().all() and (p.cell_status["RDEP"] == P.BLOCKED_SENTINEL_REVIEW).all()
    assert any(a["action"] == "review_sentinel" for a in p.qc.required_actions)
    assert (p.qc.sentinel_flags["action"] == "blocked_pending_review").all() and set(p.qc.sentinel_flags["row"]) == {3, 4}
    # a blocked curve cannot count towards the four-of-six requirement
    q = run(d, cur(d, drop=("NPHI", "CALI")))                                         # RDEP is the 4th curve, but blocked
    assert q.status == "skipped" and q.usable_features == ["GR", "RHOB", "DTC"]
    assert_accounting(p)


def test_reviewed_sentinel(df):
    d = df.copy(); d.loc[[3, 4], "RDEP"] = 9999.0
    nul = run(d, cur(d), sentinel_reviews={"RDEP": "null"})
    assert "RDEP" in nul.usable_features and nul.model_input["RDEP"].isna().sum() == 2
    assert set(nul.cell_status["RDEP"][[3, 4]]) == {P.SENTINEL_UNAVAILABLE}
    assert (nul.qc.sentinel_flags["action"] == "set_unavailable_by_user_review").all()
    keep = run(d, cur(d), sentinel_reviews={"RDEP": "measurement"})
    assert "RDEP" in keep.usable_features and keep.model_input["RDEP"].iloc[3] == 9999.0 and keep.cell_status["RDEP"].iloc[3] == P.VALID
    assert (keep.qc.sentinel_flags["action"] == "kept_by_user_review").all()
    assert_accounting(nul); assert_accounting(keep)


# ======================= 14: distribution warnings never alter or reject =======================
def test_distribution_warning_is_non_clipping_and_does_not_reject(df):
    d = df.copy(); d["RDEP"] = 5000.0                                                # far above the training P99, declared ohm.m
    p = run(d, cur(d))
    row = p.qc.distribution.set_index("feature").loc["RDEP"]
    assert bool(row["warning_crossed"]) and row["fraction_outside"] == 1.0 and row["n_outside"] == N and row["p99"] == pytest.approx(79.4739)
    assert p.status == "ready" and "RDEP" in p.usable_features                       # not rejected
    assert (p.model_input["RDEP"] == 5000.0).all()                                   # not clipped or altered
    others = p.qc.distribution.set_index("feature").drop(index="RDEP")
    assert not others["warning_crossed"].any()


def test_distribution_table_reports_counts_and_criterion(df):
    p = run(df, cur(df, drop=("NPHI",)))
    dist = p.qc.distribution.set_index("feature")
    assert dist.loc["GR", "n_valid"] == N and dist.loc["GR", "criterion_fraction"] == 0.30 and dist.loc["GR", "unit"] == "gAPI"
    assert dist.loc["NPHI", "n_valid"] == 0 and not dist.loc["NPHI", "evaluated"] and not dist.loc["NPHI", "warning_crossed"]


# ======================= 15-16, 18: rows =======================
def test_rows_with_no_usable_measurements_are_flagged_not_dropped(df):
    d = df.copy(); d.loc[10:12, FEATURES] = np.nan
    p = run(d, cur(d))
    assert list(p.rows.index[p.rows["no_usable_measurements"]]) == [10, 11, 12]
    assert p.qc.row_summary["n_rows_no_usable_measurements"] == 3 and len(p.model_input) == N
    assert (p.rows["n_usable_measurements"].iloc[10:13] == 0).all() and (p.rows["n_usable_measurements"].drop([10, 11, 12]) == 6).all()
    assert (p.cell_status.iloc[10:13] == P.RAW_MISSING).all().all()
    assert_accounting(p)


def test_row_count_depth_and_order_are_preserved_even_for_descending_depth(df):
    depth = 5000.0 - np.arange(N) * 0.152
    p = run(df, cur(df), las_kw={"depth": depth})
    assert [i["code"] for i in p.qc.issues] == ["depth_descending"] and p.status == "ready"
    assert (p.rows["depth"].to_numpy() == depth).all() and (p.rows["original_row"].to_numpy() == np.arange(N)).all()
    assert p.model_input.index.equals(p.las.depth.index) and (p.las.depth.to_numpy() == depth).all()
    pd.testing.assert_frame_equal(p.model_input.reset_index(drop=True), df[FEATURES], check_exact=True)     # same order


def test_depth_unit_is_preserved_and_metres_are_separate(df):
    depth = 3000 + np.arange(N) * 0.5
    p = run(df, cur(df), las_kw={"depth": depth, "depth_unit": "ft"})
    assert (p.rows["depth"].to_numpy() == depth).all() and (p.rows["depth_unit"] == "ft").all()
    np.testing.assert_allclose(p.rows["depth_m"].to_numpy(), depth * 0.3048)


def test_las_with_depth_errors_is_skipped_but_keeps_all_rows(df):
    depth = 1000 + np.arange(N) * 0.152
    depth[100], depth[101] = depth[101], depth[100]
    p = run(df, cur(df), las_kw={"depth": depth})
    assert p.status == "skipped" and p.skip_reason_code == "las_has_errors" and "depth_not_monotonic" in p.skip_message
    assert len(p.inspection_input) == N and (p.rows["depth"].to_numpy() == depth).all()
    with pytest.raises(PreparationSkipped):
        _ = p.model_input


def test_unparseable_or_unsupported_files_raise_instead_of_pretending(df):
    with pytest.raises(UnsupportedLasError):
        prepare_las_for_inference(las_text(df, cur(df), version="3.0"))


# ======================= 17: label / confidence / location isolation =======================
def test_label_confidence_and_location_never_enter_model_inputs(df):
    lab = np.where(np.arange(N) % 3 == 0, 65000.0, np.nan)
    extra = [("FORCE_2020_LITHOFACIES_LITHOLOGY", "_", "label", lab), ("FORCE_2020_LITHOFACIES_CONFIDENCE", "_", "conf", np.ones(N)),
             ("DEPTH_MD", "_", "md", np.arange(N) * 1.0), ("x_loc", "_", "x", np.full(N, 5e5)), ("z_loc", "_", "z", np.full(N, -400.0))]
    p = run(df, cur(df, extra=extra))
    assert list(p.model_input.columns) == FEATURES and p.status == "ready"
    assert set(p.las.held_back.columns) == {c[0] for c in extra}
    assert not (set(p.las.held_back.columns) & set(p.model_input.columns))
    scr = [(n, u, d, (np.random.RandomState(0).permutation(a) if n.startswith("FORCE_2020_LITHOFACIES_LITHO") else a * 7)) for n, u, d, a in extra]
    q = run(df, cur(df, extra=scr))
    pd.testing.assert_frame_equal(p.model_input, q.model_input, check_exact=True)    # identical regardless of labels/location
    with pytest.raises(MappingError, match="held back"):
        run(df, cur(df, extra=extra), mapping_choices={"RDEP": "FORCE_2020_LITHOFACIES_LITHOLOGY"})


# ======================= 19: previously approved safeguards, at pipeline level =======================
def test_units_are_never_inferred_from_the_numbers(df):
    d = df.copy(); d["NPHI"] = d["NPHI"] * 100                                       # looks exactly like percent
    p = run(d, cur(d, units={"NPHI": ""}), mapping_choices={"NPHI": "NPHI"})
    assert "NPHI" not in p.usable_features and p.model_input["NPHI"].isna().all()
    q = run(d, cur(d, units={"NPHI": "v/v"}))                                         # declared unit is respected, range only warns
    assert "NPHI" in q.usable_features and q.model_input["NPHI"].max() > 5 and bool(q.qc.distribution.set_index("feature").loc["NPHI", "warning_crossed"])


def test_description_contradiction_blocks_the_canonical_mapping(df):
    p = run(df, cur(df, descr={"GR": "Spectral gamma ray (uranium free)"}))
    assert "GR" not in p.usable_features and p.mapping.features["GR"].mapping_class == "ambiguous_or_different"


def test_reading_and_preparing_never_changes_raw_data(df):
    d = df.copy(); d.loc[5, "GR"] = -9999.0
    p = run(d, cur(d))
    assert p.las.curves["GR"].iloc[5] == -9999.0 and p.las.null_value == -999.25
    assert p.model_input["GR"].isna().sum() == 1


def test_masking_a_curve_equals_the_curve_being_absent(df):
    """Basis of the dropout experiment: NaN-masking the prepared column == the LAS truly lacking that curve."""
    full = run(df, cur(df))
    absent = run(df, cur(df, drop=("NPHI", "CALI")))
    masked = full.model_input.copy(); masked[["NPHI", "CALI"]] = np.nan
    pd.testing.assert_frame_equal(masked, absent.model_input, check_exact=True)


@pytest.mark.skipif(not REF.exists(), reason="FORCE LAS not present locally")
def test_real_reference_well_end_to_end_parity():
    p = prepare_las_for_inference(REF)
    _, _, raw, nv = parse_las(REF)
    truth = raw.replace(nv, np.nan)
    assert p.status == "ready" and p.usable_features == FEATURES and len(p.rows) == len(truth) == 21441
    pd.testing.assert_frame_equal(p.model_input.reset_index(drop=True), prepare_features(truth), check_exact=True)
    assert (p.rows["depth"].to_numpy() == truth["DEPT"].to_numpy()).all()
    assert p.qc.reconciliation["reconciled"].all() and not p.qc.sentinel_flags.shape[0]
    assert {"FORCE_2020_LITHOFACIES_LITHOLOGY", "FORCE_2020_LITHOFACIES_CONFIDENCE"} <= set(p.las.held_back.columns)


@pytest.mark.skipif(not REF.exists(), reason="FORCE LAS not present locally")
def test_real_well_predictions_match_saved_v1_predictions():
    from src.v2.model_store import DEFAULT_MODEL, load_trusted_pipeline
    if not DEFAULT_MODEL.exists():
        pytest.skip("frozen model not present")
    saved = pd.read_csv(ROOT / "models" / "v1" / "val_predictions.csv.gz", usecols=["WELL", "DEPT", "pred_random_forest"])
    saved = saved[saved["WELL"] == "15_9-13"].assign(DEPT=lambda x: x["DEPT"].round(3))
    p = prepare_las_for_inference(REF)
    pred = pd.DataFrame({"DEPT": p.rows["depth"].round(3).to_numpy(), "pred": load_trusted_pipeline().pipeline.predict(p.model_input)})
    m = saved.merge(pred, on="DEPT")
    assert len(m) == len(saved) == 18270 and (m["pred"] == m["pred_random_forest"]).all()


# ======================= structured required actions =======================
def test_required_actions_carry_structured_fields_for_every_kind(df):
    from src.v2.units import RULES
    alias = cur(df, drop=("RDEP",)) + [("ILD", "ohm.m", "Deep induction resistivity", df["RDEP"].to_numpy())]
    a = next(x for x in run(df, alias).qc.required_actions if x["action"] == "confirm_alias")
    assert (a["section"], a["key"], a["curve"], a["choices"]) == ("mapping_choices", "RDEP", "ILD", ["ILD"])
    dup = cur(df) + [("GR", "gAPI", "second", df["GR"].to_numpy())]
    s = next(x for x in run(df, dup).qc.required_actions if x["action"] == "select_curve")
    assert s["section"] == "mapping_choices" and s["key"] == "GR" and sorted(s["choices"]) == ["GR:1", "GR:2"]
    u = next(x for x in run(df, cur(df, units={"CALI": ""}), mapping_choices={"CALI": "CALI"}).qc.required_actions if x["action"] == "confirm_unit")
    assert (u["section"], u["key"], u["curve"]) == ("unit_confirmations", "CALI", "CALI") and u["choices"] == sorted(RULES["CALI"])
    b = next(x for x in run(df, cur(df, units={"GR": "cps"}), mapping_choices={"GR": "GR"}).qc.required_actions
             if x["action"] == "unsupported_unit_cannot_be_overridden")
    assert b["section"] is None and b["choices"] is None and b["curve"] == "GR"                  # no decision can resolve it
    d = df.copy(); d.loc[[3], "RDEP"] = 9999.0
    r = next(x for x in run(d, cur(d)).qc.required_actions if x["action"] == "review_sentinel")
    assert (r["section"], r["key"], r["curve"], r["choices"]) == ("sentinel_reviews", "RDEP", "RDEP", ["null", "measurement"])
