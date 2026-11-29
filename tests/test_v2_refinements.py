"""Step 2 refinements: (1) evidence-based mapping classes, (2) suspected-NULL protection,
(3) QC reference thresholds from the 94 training wells only."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from las_builder import build_las

from src.audit_force_las import parse_las
from src.force_v1 import FEATURES
from src.v2 import reference_stats as rs
from src.v2 import units as U
from src.v2.curve_mapping import MappingError, resolve_mapping
from src.v2.las_io import read_las
from src.v2.preprocess import prepare_features
from src.v2.sentinels import screen_sentinels
from src.v2.units import normalize_feature, normalize_features

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "force_las" / "15_9-13.las"
STD = {"GR": "gAPI", "RHOB": "g/cm3", "NPHI": "m3/m3", "RDEP": "ohm.m", "DTC": "us/ft", "CALI": "in"}
needs_ref = pytest.mark.skipif(not REF.exists(), reason="FORCE LAS not present locally")


def _synthetic_window(n, seed=11):
    """Deterministic stand-in used ONLY when the FORCE reference well is not on this machine (for example a fresh clone):
    plausible values inside the training ranges, all six curves present. The logic under test does not depend on the real numbers."""
    r = np.random.RandomState(seed)
    return pd.DataFrame({"GR": 30 + 80 * r.rand(n), "RHOB": 2.0 + 0.7 * r.rand(n), "NPHI": 0.05 + 0.45 * r.rand(n),
                         "RDEP": np.exp(r.uniform(np.log(0.6), np.log(40), n)), "DTC": 60 + 90 * r.rand(n), "CALI": 8 + 6 * r.rand(n)})


@pytest.fixture(scope="module")
def ref_df():
    if not REF.exists():                       # fresh clone without the FORCE data: deterministic synthetic window
        return _synthetic_window(400)
    _, _, df, nv = parse_las(REF)
    return df.replace(nv, np.nan).iloc[8000:8400].reset_index(drop=True)


def _cur(df, units=None, descr=None, names=None, drop=()):
    u, d, n = {**STD, **(units or {})}, descr or {}, names or {}
    return [(n.get(f, f), u[f], d.get(f, f"{f} curve"), df[f].to_numpy()) for f in FEATURES if f not in drop]


def _las(df, cur, **kw):
    return read_las(build_las(1000 + np.arange(len(df)) * 0.152, cur, **kw))


# =============================== 1. mapping classes and evidence ===============================
def test_canonical_with_recognised_unit_is_the_only_automatic_class(ref_df):
    mp = resolve_mapping(_las(ref_df, _cur(ref_df)))
    for f, m in mp.features.items():
        assert (m.status, m.source, m.mapping_class) == ("accepted", "auto", "canonical")
        assert m.evidence["unit_recognised"] and m.evidence["description_has_no_contradiction"]
    assert mp.pending == []


@pytest.mark.parametrize("unit", ["", "_", "cps", "furlong"])
def test_canonical_with_unrecognised_unit_is_not_accepted(ref_df, unit):
    fm = resolve_mapping(_las(ref_df, _cur(ref_df, units={"GR": unit}))).features["GR"]
    assert fm.status == "needs_selection" and fm.selected is None and fm.mapping_class == "canonical"
    assert fm.evidence["unit_recognised"] is False


@pytest.mark.parametrize("feat,name,unit,descr", [
    ("RDEP", "ILD", "ohm.m", "Deep induction resistivity"), ("RHOB", "RHOZ", "g/cc", "Bulk density"),
    ("NPHI", "TNPH", "v/v", "Thermal neutron porosity"), ("DTC", "DT", "us/ft", "Compressional sonic slowness"),
    ("CALI", "HCAL", "in", "Hole caliper"), ("GR", "GRC", "gAPI", "Gamma ray corrected")])
def test_verified_alias_carries_evidence_and_needs_confirmation(ref_df, feat, name, unit, descr):
    cur = _cur(ref_df, drop=(feat,)) + [(name, unit, descr, ref_df[feat].to_numpy())]
    las = _las(ref_df, cur)
    fm = resolve_mapping(las).features[feat]
    assert fm.mapping_class == "verified_alias" and fm.status == "needs_confirmation"
    assert fm.selected is None and fm.proposed == name and all(fm.evidence.values())
    assert feat not in resolve_mapping(las).selected                       # not usable until confirmed
    ok = resolve_mapping(las, {feat: name}).features[feat]
    assert (ok.status, ok.source, ok.mapping_class) == ("accepted", "user", "verified_alias")
    assert not any("incomplete" in w for w in ok.warnings)


@pytest.mark.parametrize("unit,descr,missing", [
    ("g/cc", "", "description_supports"),              # unit fine, description silent
    ("", "Bulk density", "unit_recognised"),           # description fine, unit missing
    ("g/cc", "DEN", "description_supports")])
def test_unverified_alias_needs_explicit_confirmation_and_warns(ref_df, unit, descr, missing):
    cur = _cur(ref_df, drop=("RHOB",)) + [("DEN", unit, descr, ref_df["RHOB"].to_numpy())]
    las = _las(ref_df, cur)
    fm = resolve_mapping(las).features["RHOB"]
    assert fm.mapping_class == "unverified_alias" and fm.status == "needs_selection" and fm.selected is None
    assert any(missing in r for r in fm.reasons)
    chosen = resolve_mapping(las, {"RHOB": "DEN"}).features["RHOB"]
    assert chosen.status == "accepted" and any("incomplete" in w and missing in w for w in chosen.warnings)


def test_similar_looking_names_are_not_equivalent(ref_df):
    cur = _cur(ref_df, drop=("NPHI", "RHOB")) + [("NPHI_LS", "v/v", "Neutron porosity limestone", ref_df["NPHI"].to_numpy()),
                                                  ("DENSITY_CORR", "g/cm3", "Bulk density", ref_df["RHOB"].to_numpy())]
    mp = resolve_mapping(_las(ref_df, cur))
    assert mp.features["NPHI"].status == "not_found" and mp.features["RHOB"].status == "not_found"
    assert {"NPHI_LS", "DENSITY_CORR"} <= set(mp.unmapped_curves)


def test_user_picked_unlisted_curve_is_unverified_and_warned(ref_df):
    cur = _cur(ref_df, drop=("RDEP",)) + [("RT", "ohm.m", "True resistivity", ref_df["RDEP"].to_numpy())]
    fm = resolve_mapping(_las(ref_df, cur), {"RDEP": "RT"}).features["RDEP"]
    assert fm.mapping_class == "unverified_alias" and fm.evidence["mnemonic_in_approved_list"] is False
    assert any("incomplete" in w and "mnemonic_in_approved_list" in w for w in fm.warnings)


def test_ambiguous_or_different_measurements_are_never_automatic(ref_df):
    g = ref_df["GR"].to_numpy()
    both = _las(ref_df, _cur(ref_df, drop=("GR",)) + [("GR", "gAPI", "a", g), ("GRC", "gAPI", "b", g)])
    assert resolve_mapping(both).features["GR"].mapping_class == "ambiguous_or_different"
    sgr = _las(ref_df, _cur(ref_df, drop=("GR",)) + [("SGR", "gAPI", "Spectral gamma ray", g)])
    assert resolve_mapping(sgr).features["GR"].mapping_class == "ambiguous_or_different"
    contradicted = _las(ref_df, _cur(ref_df, descr={"GR": "Spectral gamma ray (uranium free)"}))
    fm = resolve_mapping(contradicted).features["GR"]
    assert fm.status == "needs_selection" and fm.mapping_class == "ambiguous_or_different"


def test_shallow_resistivity_protection_is_retained(ref_df):
    r = ref_df["RDEP"].to_numpy()
    las = _las(ref_df, _cur(ref_df, drop=("RDEP",)) + [("RMED", "ohm.m", "Deep resistivity (mislabelled)", r)])
    with pytest.raises(MappingError, match="DEEP"):
        resolve_mapping(las, {"RDEP": "RMED"})
    las2 = _las(ref_df, _cur(ref_df, drop=("RDEP",)) + [("ILD", "ohm.m", "Shallow induction", r)])
    with pytest.raises(MappingError):
        resolve_mapping(las2, {"RDEP": "ILD"})
    assert resolve_mapping(las2).features["RDEP"].status == "needs_selection"


def test_mapping_evidence_is_in_the_metadata(ref_df):
    cur = _cur(ref_df, drop=("RDEP",)) + [("ILD", "ohm.m", "Deep induction resistivity", ref_df["RDEP"].to_numpy())]
    md = resolve_mapping(_las(ref_df, cur)).metadata()["features"]["RDEP"]
    assert md["mapping_class"] == "verified_alias" and md["proposed"] == "ILD"
    assert md["evidence"] == {"mnemonic_in_approved_list": True, "unit_recognised": True,
                              "description_supports": True, "description_has_no_contradiction": True}


# =============================== 2. suspected NULL protection ===============================
def _sentinel_las(df, feat, value, rows, **kw):
    d = df.copy()
    d.loc[rows, feat] = value
    return d, _las(d, _cur(d), **kw)


def test_raw_is_preserved_but_confident_sentinel_never_reaches_the_model(ref_df):
    rows = [3, 4, 50]
    _, las = _sentinel_las(ref_df, "GR", -9999.0, rows)
    mp = resolve_mapping(las)
    raw_before = las.curves.copy()
    sc = screen_sentinels(las.curves, las.depth, mp.selected, las.null_value)
    assert (las.curves["GR"].iloc[rows] == -9999.0).all()                      # RAW untouched
    pd.testing.assert_frame_equal(las.curves, raw_before, check_exact=True)
    assert sc.model_input["GR"].iloc[rows].isna().all() and sc.model_input["GR"].drop(rows).notna().all()
    assert len(sc.model_input) == len(las.curves) and sc.model_input.index.equals(las.curves.index)   # no rows deleted
    assert not sc.needs_review
    # without the screen the sentinel WOULD be a model input (training cleaning only fixes <=0 for RHOB/RDEP/DTC/CALI)
    assert (prepare_features(las.curves)["GR"].iloc[rows] == -9999.0).all()
    nf = normalize_features(sc.model_input, mp.selected, las.units())
    assert prepare_features(nf.features)["GR"].iloc[rows].isna().all()


def test_flags_record_curve_depth_value_and_reason(ref_df):
    rows = [7, 8]
    _, las = _sentinel_las(ref_df, "NPHI", -9999.0, rows)
    sc = screen_sentinels(las.curves, las.depth, resolve_mapping(las).selected, las.null_value)
    f = sc.flags
    assert list(f["row"]) == rows and (f["curve"] == "NPHI").all() and (f["value"] == -9999.0).all()
    assert list(f["depth"]) == list(las.depth.iloc[rows])
    assert (f["action"] == "set_unavailable").all() and "NULL sentinel" in f["reason"].iloc[0] and "-999.25" in f["reason"].iloc[0]
    s = sc.summary.iloc[0]
    assert (s["curve"], s["sentinel"], s["n_samples"], s["class"]) == ("NPHI", -9999.0, 2, "confident")
    assert sc.metadata()["n_flagged_samples"] == 2


@pytest.mark.parametrize("feat,val", [("GR", 9999.0), ("RHOB", 9999.0), ("NPHI", 999.0), ("DTC", 9999.0), ("CALI", 9999.0),
                                      ("RDEP", -999.0), ("CALI", -99999.0)])
def test_physically_impossible_sentinels_are_confident(ref_df, feat, val):
    _, las = _sentinel_las(ref_df, feat, val, [10])
    sc = screen_sentinels(las.curves, las.depth, resolve_mapping(las).selected, las.null_value)
    assert sc.flags["sentinel_class"].tolist() == ["confident"] and np.isnan(sc.model_input[feat].iloc[10])
    assert sc.model_input[feat].drop(10).notna().all() and not sc.needs_review


@pytest.mark.parametrize("feat,val", [("RDEP", 9999.0), ("RDEP", 99999.0), ("GR", 999.0), ("DTC", 999.0), ("CALI", 999.0)])
def test_ambiguous_sentinel_blocks_the_curve_until_reviewed(ref_df, feat, val):
    _, las = _sentinel_las(ref_df, feat, val, [10, 11])
    mp = resolve_mapping(las)
    sc = screen_sentinels(las.curves, las.depth, mp.selected, las.null_value)
    assert sc.needs_review and sc.blocked_curves == [feat]
    assert sc.model_input[feat].isna().all() and len(sc.model_input) == len(las.curves)     # unavailable, rows kept
    assert (sc.flags["action"] == "blocked_pending_review").all() and set(sc.flags["sentinel_class"]) == {"ambiguous"}
    assert las.curves[feat].notna().all()                                                     # raw intact
    # user review: 'null' -> only the flagged samples unavailable; 'measurement' -> kept
    nul = screen_sentinels(las.curves, las.depth, mp.selected, las.null_value, reviews={feat: "null"})
    assert not nul.needs_review and nul.model_input[feat].isna().sum() == 2 and (nul.flags["action"] == "set_unavailable_by_user_review").all()
    keep = screen_sentinels(las.curves, las.depth, mp.selected, las.null_value, reviews={feat: "measurement"})
    assert not keep.needs_review and keep.model_input[feat].notna().all() and (keep.flags["action"] == "kept_by_user_review").all()


def test_review_value_is_validated(ref_df):
    _, las = _sentinel_las(ref_df, "RDEP", 9999.0, [1])
    with pytest.raises(ValueError, match="'null' or 'measurement'"):
        screen_sentinels(las.curves, las.depth, resolve_mapping(las).selected, las.null_value, reviews={"RDEP": "maybe"})


def test_declared_null_is_not_flagged_and_clean_data_is_untouched(ref_df):
    d = ref_df.copy(); d.loc[5, "GR"] = np.nan
    las = _las(d, _cur(d), null=-9999.0)
    sc = screen_sentinels(las.curves, las.depth, resolve_mapping(las).selected, las.null_value)
    assert sc.flags.empty and sc.summary.empty and not sc.needs_review
    pd.testing.assert_frame_equal(sc.model_input, las.curves, check_exact=True)


def test_sentinel_is_removed_before_unit_conversion(ref_df):
    d = ref_df.copy(); d["CALI"] = d["CALI"] * 25.4
    d.loc[2, "CALI"] = -9999.0
    las = _las(d, _cur(d, units={"CALI": "mm"}))
    mp = resolve_mapping(las)
    sc = screen_sentinels(las.curves, las.depth, mp.selected, las.null_value)
    nf = normalize_features(sc.model_input, mp.selected, las.units())
    assert np.isnan(nf.features["CALI"].iloc[2])                       # not -393.7 inch
    assert nf.features["CALI"].iloc[3] == pytest.approx(ref_df["CALI"].iloc[3], rel=1e-12)


def test_only_mapped_curves_are_screened_and_held_back_curves_untouched(ref_df):
    cur = _cur(ref_df) + [("SP", "mV", "spont", np.full(len(ref_df), -9999.0))]
    las = _las(ref_df, cur)
    sc = screen_sentinels(las.curves, las.depth, resolve_mapping(las).selected, las.null_value)
    assert sc.flags.empty and (sc.model_input["SP"] == -9999.0).all()    # SP is not a model input, so not our business


# =============================== 3. QC reference: ALL depth samples of the 94 training wells ===============================
import shutil

REF_JSON = ROOT / "models" / "v1" / "qc_reference_thresholds.json"
TRAIN, VAL = ROOT / "models" / "v1" / "train_wells.txt", ROOT / "models" / "v1" / "val_wells.txt"
PROCESSED = ROOT / "data" / "processed" / "force_v1_labelled.csv.gz"
needs_las = pytest.mark.skipif(not REF.exists(), reason="FORCE LAS not present locally")


def _sub(tmp_path, name):
    d = tmp_path / name
    d.mkdir()
    return d


def _synth_dir(tmp_path, with_label=True, label_mode="partial", val_gr=1400.0, cali_unit="in", gr_bad_rows=()):
    """Tiny controlled FORCE-like folder: train wells T1, T2 and validation well V1 (extreme values)."""
    d = tmp_path / "las"; d.mkdir(exist_ok=True)
    rng = np.random.RandomState(0)
    for name, n, gr0 in (("T1", 100, 20.0), ("T2", 100, 60.0), ("V1", 100, val_gr)):
        gr = gr0 + np.arange(n, dtype=float)
        for r in gr_bad_rows:
            if name == "T1":
                gr[r] = -9999.0
        cur = [("GR", "gAPI", "gr", gr), ("RHOB", "g/cm3", "rho", 2.0 + 0.005 * np.arange(n)),
               ("NPHI", "m3/m3", "n", 0.1 + 0.002 * np.arange(n)), ("RDEP", "ohm.m", "r", 1.0 + np.arange(n) * 0.5),
               ("DTC", "us/ft", "d", 60.0 + np.arange(n)), ("CALI", cali_unit if name == "T2" else "in", "c", 8.0 + 0.01 * np.arange(n))]
        if with_label:
            lab = np.full(n, np.nan)
            if label_mode == "partial":
                lab[:40] = 65000.0
            elif label_mode == "shuffled":
                lab = rng.permutation(np.where(np.arange(n) < 40, 65000.0, np.nan))
            cur += [("FORCE_2020_LITHOFACIES_LITHOLOGY", "_", "label", lab)]
        text = build_las(np.arange(n) * 0.152 + 100.0, cur, well=name)
        (d / f"{name}.las").write_text(text)
    tr, va = tmp_path / "train.txt", tmp_path / "val.txt"
    tr.write_text("T1\nT2\n"); va.write_text("V1\n")
    return d, tr, va


def test_unlabelled_depth_samples_contribute_to_the_statistics(tmp_path):
    d, tr, va = _synth_dir(tmp_path, label_mode="partial")              # only 40 of 100 rows are labelled
    ref = rs.compute(d, tr, va)
    assert ref["n_depth_rows_total"] == 200
    g = np.concatenate([20.0 + np.arange(100.0), 60.0 + np.arange(100.0)])      # ALL rows of both training wells
    assert ref["features"]["GR"]["n_valid"] == 200
    assert ref["features"]["GR"]["p01"] == round(float(np.percentile(g, 1)), 4)
    assert ref["features"]["GR"]["p99"] == round(float(np.percentile(g, 99)), 4)
    labelled_only = np.concatenate([20.0 + np.arange(40.0), 60.0 + np.arange(40.0)])
    assert ref["features"]["GR"]["p99"] != round(float(np.percentile(labelled_only, 99)), 4)


@pytest.mark.parametrize("mode", ["none", "shuffled", "all_nan"])
def test_lithology_label_never_influences_the_reference(tmp_path, mode):
    base = rs.compute(*_synth_dir(_sub(tmp_path, "a"), label_mode="partial"))
    other = rs.compute(*_synth_dir(_sub(tmp_path, "b"), with_label=(mode != "none"),
                                   label_mode={"none": "", "shuffled": "shuffled", "all_nan": "all_nan"}[mode]))
    assert other["features"] == base["features"] and other["n_depth_rows_total"] == base["n_depth_rows_total"]


def test_only_feature_curves_are_read_from_each_file():
    import inspect
    src = inspect.getsource(rs.compute)
    assert 'df[["DEPT", *FEATURES]]' in src and "LITHOLOGY" not in src and "LABEL" not in src


def test_validation_wells_are_never_opened_or_used(tmp_path, monkeypatch):
    d, tr, va = _synth_dir(tmp_path, val_gr=1400.0)
    opened = []
    real_parse = rs.parse_las
    monkeypatch.setattr(rs, "parse_las", lambda p: (opened.append(Path(p).stem), real_parse(p))[1])
    ref = rs.compute(d, tr, va)
    assert sorted(opened) == ["T1", "T2"] and "V1" not in opened
    assert ref["features"]["GR"]["max"] < 1000 and ref["excluded_validation_wells"] == ["V1"]
    (d / "V1.las").write_bytes(b"\x00 not a LAS file at all")            # even a corrupt validation file cannot matter
    assert rs.compute(d, tr, va)["features"] == ref["features"]


def test_overlap_missing_wells_and_non_training_units_are_refused(tmp_path):
    d, tr, va = _synth_dir(tmp_path)
    va.write_text("T2\n")
    with pytest.raises(ValueError, match="overlap"):
        rs.compute(d, tr, va)
    va.write_text("V1\n"); tr.write_text("T1\nT2\nT3\n")
    with pytest.raises(FileNotFoundError, match="T3"):
        rs.compute(d, tr, va)
    tr.write_text("T1\nT2\n")
    d2, tr2, va2 = _synth_dir(_sub(tmp_path, "u"), cali_unit="mm")
    with pytest.raises(ValueError, match="CALI unit"):
        rs.compute(d2, tr2, va2)


def test_sentinels_and_nonpositive_values_are_excluded_and_counted(tmp_path):
    d, tr, va = _synth_dir(tmp_path, gr_bad_rows=(3, 4, 5))
    f = rs.compute(d, tr, va)["features"]["GR"]
    assert f["n_sentinel_set_unavailable"] == 3 and f["n_valid"] == 197 and f["min"] >= 20.0
    assert f["n_depth_rows"] == 200 and f["n_null_or_absent"] == 0
    f2 = rs.compute(*_synth_dir(_sub(tmp_path, "z")))["features"]["RHOB"]
    assert f2["n_valid"] + f2["n_null_or_absent"] + f2["n_nonpositive_removed"] + f2["n_sentinel_set_unavailable"] == f2["n_depth_rows"]


def test_reference_file_documents_scope_counts_and_method():
    ref = json.loads(REF_JSON.read_text())
    train, val = TRAIN.read_text().splitlines(), VAL.read_text().splitlines()
    assert ref["schema"] == 2 and ref["n_training_wells"] == len(train) == 94
    assert ref["excluded_validation_wells"] == val and len(val) == 24 and not set(train) & set(val)
    assert ref["train_wells_sha256"] == hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    assert {f: d["unit"] for f, d in ref["features"].items()} == {
        "GR": "gAPI", "RHOB": "g/cm3", "NPHI": "v/v", "RDEP": "ohm.m", "DTC": "us/ft", "CALI": "inch"}
    assert "numpy.percentile" in ref["method"] and "linear" in ref["method"]
    assert "NOT universal" in ref["interpretation"] and "labelled or not" in ref["scope"]
    for f, d in ref["features"].items():                                  # every sample is accounted for, per feature
        assert d["n_depth_rows"] == ref["n_depth_rows_total"]
        assert d["n_valid"] + d["n_null_or_absent"] + d["n_sentinel_set_unavailable"] + d["n_nonpositive_removed"] == d["n_depth_rows"]
    assert "PROVISIONAL" in ref["warning_criterion"]["status"] and ref["warning_criterion"]["fraction_outside"] == 0.30


@needs_las
def test_real_reference_reproduces_and_includes_unlabelled_samples():
    ref = json.loads(REF_JSON.read_text())
    assert rs.compute() == ref
    assert ref["n_depth_rows_total"] > 1_144_513                         # more rows than the labelled training rows
    if PROCESSED.exists():
        df = pd.read_csv(PROCESSED, usecols=["WELL", *FEATURES])
        lab = df[df["WELL"].isin(set(TRAIN.read_text().splitlines()))]
        assert len(lab) == 1_144_513
        for f in FEATURES:
            assert ref["features"][f]["n_valid"] > int(lab[f].notna().sum())     # unlabelled samples add measurements


@needs_las
def test_real_run_opens_exactly_the_94_training_files(monkeypatch):
    opened = []
    real_parse = rs.parse_las
    monkeypatch.setattr(rs, "parse_las", lambda p: (opened.append(Path(p).stem), real_parse(p))[1])
    rs.compute()
    assert sorted(opened) == sorted(TRAIN.read_text().splitlines()) and not set(opened) & set(VAL.read_text().splitlines())


def test_training_list_hash_is_enforced(tmp_path):
    ref = json.loads(REF_JSON.read_text())
    rs.verify_training_list(ref)                                          # real list matches
    sib = tmp_path / "models"; sib.mkdir()
    shutil.copy(REF_JSON, sib / "qc_reference_thresholds.json")
    shutil.copy(TRAIN, sib / "train_wells.txt")
    U.load_reference_thresholds.cache_clear()
    assert U.load_reference_thresholds(str(sib / "qc_reference_thresholds.json"))["n_training_wells"] == 94
    (sib / "train_wells.txt").write_text(TRAIN.read_text() + "EXTRA\n")  # list edited after the reference was computed
    U.load_reference_thresholds.cache_clear()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        U.load_reference_thresholds(str(sib / "qc_reference_thresholds.json"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        rs.verify_training_list(ref, sib / "train_wells.txt")
    U.load_reference_thresholds.cache_clear()


def test_corrupt_reference_file_is_rejected(tmp_path):
    for field, value in (("n_training_wells", 118), ("schema", 1)):
        bad = json.loads(REF_JSON.read_text()); bad[field] = value
        p = tmp_path / f"ref_{field}.json"; p.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="unexpected QC reference"):
            U.load_reference_thresholds(str(p))


def test_units_module_uses_the_reference_file():
    ref = json.loads(REF_JSON.read_text())
    for f in FEATURES:
        assert U.reference_range(f) == (ref["features"][f]["p01"], ref["features"][f]["p99"])
    assert not hasattr(U, "TRAINING_P01_P99")


def test_warning_criterion_boundaries():
    lo, hi = U.reference_range("RDEP")
    inside, outside = hi * 0.9, hi * 1.5
    _, d = normalize_feature(pd.Series([1.0] * 69 + [outside] * 31), "RDEP", "ohm.m")
    assert len(d.warnings) == 1 and "training-wells" in d.warnings[0]              # 31 % >= 30 %
    _, d = normalize_feature(pd.Series([1.0] * 71 + [outside] * 29), "RDEP", "ohm.m")
    assert d.warnings == []                                                        # 29 % < 30 %
    _, d = normalize_feature(pd.Series([1.0] * 69 + [inside] * 31), "RDEP", "ohm.m")
    assert d.warnings == []                                                        # inside P1..P99
    _, d = normalize_feature(pd.Series([1.0] * 5 + [outside] * 5), "RDEP", "ohm.m")
    assert d.warnings == []                                                        # < 50 samples: no judgement


def test_reference_doc_matches_the_json():
    md = (ROOT / "docs" / "V2_QC_REFERENCE.md").read_text()
    ref = json.loads(REF_JSON.read_text())
    assert md.strip() == rs.render_markdown(ref).strip()
    for must in ("94 v1 training wells only", "PROVISIONAL", "public benchmark", "NOT universal", "numpy.percentile",
                 "labelled or not", f"{ref['n_depth_rows_total']:,}"):
        assert must in md
    for f, d in ref["features"].items():
        assert f"| {f} | {d['unit']} | {d['p01']} | {d['p99']} |" in md and f"{d['n_valid']:,}" in md
