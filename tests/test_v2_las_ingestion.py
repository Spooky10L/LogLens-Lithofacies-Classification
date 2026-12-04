"""Step 2 tests: LAS reading, curve mapping, unit normalisation (no model needed)."""
import builtins
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from las_builder import build_las

from src.audit_force_las import parse_las
from src.force_v1 import FEATURES, LABEL
from src.v2 import units as U
from src.v2.curve_mapping import MappingError, resolve_mapping
from src.v2.las_io import LasReadError, UnsupportedLasError, read_las
from src.v2.preprocess import prepare_features
from src.v2.units import normalize_feature, normalize_features

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "force_las" / "15_9-13.las"
needs_ref = pytest.mark.skipif(not REF.exists(), reason="FORCE LAS not present locally")
STD_UNITS = {"GR": "gAPI", "RHOB": "g/cm3", "NPHI": "m3/m3", "RDEP": "ohm.m", "DTC": "us/ft", "CALI": "in"}


def _synthetic_window(n, seed=11):
    """Deterministic stand-in used ONLY when the FORCE reference well is not on this machine (for example a fresh clone):
    plausible values inside the training ranges, all six curves present. The logic under test does not depend on the real numbers."""
    r = np.random.RandomState(seed)
    return pd.DataFrame({"GR": 30 + 80 * r.rand(n), "RHOB": 2.0 + 0.7 * r.rand(n), "NPHI": 0.05 + 0.45 * r.rand(n),
                         "RDEP": np.exp(r.uniform(np.log(0.6), np.log(40), n)), "DTC": 60 + 90 * r.rand(n), "CALI": 8 + 6 * r.rand(n)})


@pytest.fixture(scope="module")
def ref_df():
    """Real values from the FORCE reference well (800 rows from mid-well, all six curves present), NULL -> NaN. Controlled test input.
    Falls back to a deterministic synthetic window when the FORCE data are not present (fresh clone)."""
    if not REF.exists():
        return _synthetic_window(800)
    _, _, df, nv = parse_las(REF)
    return df.replace(nv, np.nan).iloc[8000:8800].reset_index(drop=True)


def _curves(df, units=None, names=None, only=None):
    units, names = {**STD_UNITS, **(units or {})}, names or {}
    return [(names.get(f, f), units[f], f"{f} curve", df[f].to_numpy()) for f in FEATURES if only is None or f in only]


def _pipeline(text, **kw):
    las = read_las(text)
    mp = resolve_mapping(las, kw.get("choices"))   # curves with a missing/unknown unit need an explicit choice
    return las, mp, normalize_features(las.curves, mp.selected, las.units(), kw.get("confirm"))


# ================= 1. the controlled reference: real FORCE 15_9-13 =================
@needs_ref
def test_reference_well_reproduces_exact_training_scale_values():
    las, mp, nf = _pipeline(REF.read_bytes().decode())
    _, _, df, nv = parse_las(REF)
    truth = df.replace(nv, np.nan)
    assert las.las_version == 2.0 and not las.wrapped and las.null_value == -999.25 and len(las.depth) == len(truth)
    assert set(mp.selected) == set(FEATURES) and all(m.source == "auto" for m in mp.features.values())
    assert all(d.status == "verified" for d in nf.decisions)                       # no conversion applied
    pd.testing.assert_frame_equal(nf.features, truth[FEATURES].reset_index(drop=True), check_exact=True)
    pd.testing.assert_frame_equal(prepare_features(nf.features), prepare_features(truth), check_exact=True)
    assert (las.depth.to_numpy() == truth["DEPT"].to_numpy()).all()                # original depth untouched
    assert las.depth_unit_raw == "m" and las.depth_unit == "m" and las.usable


@needs_ref
def test_reference_metadata_is_preserved():
    raw = REF.read_bytes()
    las = read_las(raw)
    assert las.sha256 == hashlib.sha256(raw).hexdigest()
    cal = next(c for c in las.curve_info if c.mnemonic == "CALI")
    assert (cal.unit, cal.description, cal.original_mnemonic) == ("in", "CALI", "CALI")
    assert las.well_header["NULL"][0] == "-999.25" and las.well_header["STRT"][1] == "m"
    assert las.metadata()["depth"]["unit"] == "m" and len(las.metadata()["curves"]) == 21


@needs_ref
def test_accepts_bytes_text_fileobject_and_upload_like_object():
    raw = REF.read_bytes()
    class Upload(io.BytesIO):
        name = "upload.las"
    a, b, c = read_las(raw), read_las(raw.decode()), read_las(Upload(raw))
    assert c.source_name == "upload.las"
    for x in (b, c):
        pd.testing.assert_frame_equal(a.curves, x.curves, check_exact=True)


@needs_ref
def test_reading_never_touches_the_disk(monkeypatch):
    raw = REF.read_bytes()
    import lasio  # noqa: F401  (import before patching)
    def boom(*a, **k):
        raise AssertionError("open() called while reading an in-memory LAS")
    with monkeypatch.context() as m:
        m.setattr(builtins, "open", boom)
        las = read_las(raw)
    assert len(las.curves) > 0


# ================= 10. label / confidence isolation =================
@needs_ref
def test_target_confidence_and_location_curves_are_held_back():
    las = read_las(REF.read_bytes())
    roles = {c.mnemonic: c.role for c in las.curve_info}
    assert roles["FORCE_2020_LITHOFACIES_LITHOLOGY"] == "target"
    assert roles["FORCE_2020_LITHOFACIES_CONFIDENCE"] == "confidence"
    assert all(roles[c] == "forbidden_input" for c in ("DEPTH_MD", "x_loc", "y_loc", "z_loc"))
    held = {"FORCE_2020_LITHOFACIES_LITHOLOGY", "FORCE_2020_LITHOFACIES_CONFIDENCE", "DEPTH_MD", "x_loc", "y_loc", "z_loc"}
    assert held <= set(las.held_back.columns) and not (held & set(las.curves.columns))
    mp = resolve_mapping(las)
    assert set(mp.held_back) == held
    for bad in held:
        with pytest.raises(MappingError, match="held back"):
            resolve_mapping(las, {"RDEP": bad})
    with pytest.raises(KeyError, match="held-back"):
        normalize_features(las.curves, {"GR": "FORCE_2020_LITHOFACIES_LITHOLOGY"}, las.units())


def test_unusual_label_names_are_also_held_back(ref_df):
    cur = _curves(ref_df) + [("LITHOLOGY", "_", "x", ref_df["GR"].to_numpy()),
                             ("ZZ9", "_", "Lithofacies interpretation", ref_df["GR"].to_numpy()),
                             ("MYCONFIDENCE", "_", "", ref_df["GR"].to_numpy())]
    las = read_las(build_las(ref_df["GR"].index.to_numpy() + 1000.0, cur))
    assert {"LITHOLOGY", "ZZ9", "MYCONFIDENCE"} == set(las.held_back.columns)
    assert not {"LITHOLOGY", "ZZ9", "MYCONFIDENCE"} & set(resolve_mapping(las).unmapped_curves)


def test_label_curve_never_reaches_the_feature_table(ref_df):
    lab = ref_df["GR"].to_numpy()
    txt = build_las(np.arange(len(ref_df)) * 0.152, _curves(ref_df) + [("FORCE_2020_LITHOFACIES_LITHOLOGY", "_", "L", lab)])
    _, _, nf = _pipeline(txt)
    assert list(nf.features.columns) == FEATURES


# ================= 2. wrapped LAS =================
def test_wrapped_las_equals_unwrapped(ref_df):
    d = 1000 + np.arange(len(ref_df)) * 0.152
    plain = read_las(build_las(d, _curves(ref_df)))
    wrapped = read_las(build_las(d, _curves(ref_df), wrap=True))
    assert wrapped.wrapped and not plain.wrapped
    pd.testing.assert_frame_equal(plain.curves, wrapped.curves, check_exact=True)
    assert (plain.depth == wrapped.depth).all()


# ================= 3. NULL values =================
@pytest.mark.parametrize("null", [-999.25, -9999.0, -999.0, 9999.0])
def test_header_null_value_becomes_nan(ref_df, null):
    d = 1000 + np.arange(len(ref_df)) * 0.152
    las = read_las(build_las(d, _curves(ref_df), null=null))
    assert las.null_value == null
    pd.testing.assert_frame_equal(las.curves[FEATURES].reset_index(drop=True),
                                  ref_df[FEATURES].reset_index(drop=True), check_exact=True, check_names=False)


def test_other_sentinel_is_reported_not_silently_changed(ref_df):
    df = ref_df.copy()
    df.loc[5, "GR"] = -9999.0                           # header says -999.25, data uses -9999
    las = read_las(build_las(1000 + np.arange(len(df)) * 0.152, _curves(df), null=-999.25))
    assert las.curves.loc[5, "GR"] == -9999.0           # unchanged
    assert any(i.code == "unexpected_sentinel" and "GR" in i.message for i in las.issues)


def test_missing_null_declaration_is_reported(ref_df):
    las = read_las(build_las(1000 + np.arange(len(ref_df)) * 0.152, _curves(ref_df), null_in_header=False))
    assert any(i.code == "null_missing" for i in las.issues)


# ================= 4. missing curves =================
def test_missing_curves_are_reported_and_become_not_provided(ref_df):
    txt = build_las(1000 + np.arange(len(ref_df)) * 0.152, _curves(ref_df, only=["GR", "RHOB", "RDEP", "DTC"]))
    las, mp, nf = _pipeline(txt)
    assert set(mp.not_found) == {"NPHI", "CALI"}
    assert nf.features["NPHI"].isna().all() and nf.features["CALI"].isna().all()
    assert {d.feature for d in nf.decisions if d.status == "not_provided"} == {"NPHI", "CALI"}
    assert sorted(nf.usable_features) == sorted(["GR", "RHOB", "RDEP", "DTC"])


def test_unused_curves_are_listed(ref_df):
    cur = _curves(ref_df) + [("SP", "mV", "spont", ref_df["GR"].to_numpy())]
    mp = resolve_mapping(read_las(build_las(1000 + np.arange(len(ref_df)) * 0.152, cur)))
    assert mp.unmapped_curves == ["SP"]


# ================= 5. duplicate candidates =================
def test_duplicate_gr_needs_explicit_choice(ref_df):
    cur = _curves(ref_df) + [("GR", "gAPI", "second", ref_df["GR"].to_numpy() * 1.1)]
    las = read_las(build_las(1000 + np.arange(len(ref_df)) * 0.152, cur))
    mp = resolve_mapping(las)
    assert mp.features["GR"].status == "needs_selection" and mp.features["GR"].selected is None
    assert "GR" in mp.needs_selection and {c.mnemonic for c in mp.features["GR"].candidates} == {"GR:1", "GR:2"}
    chosen = resolve_mapping(las, {"GR": "GR:2"})
    assert chosen.features["GR"].selected == "GR:2" and chosen.features["GR"].source == "user"


def test_user_choice_validation(ref_df):
    las = read_las(build_las(1000 + np.arange(len(ref_df)) * 0.152, _curves(ref_df)))
    with pytest.raises(MappingError, match="not a measurement curve"):
        resolve_mapping(las, {"GR": "NOPE"})
    with pytest.raises(MappingError, match="more than one feature"):
        resolve_mapping(las, {"GR": "RHOB"})
    with pytest.raises(MappingError, match="unknown feature"):
        resolve_mapping(las, {"POROSITY": "NPHI"})


# ================= 6. ambiguous resistivity / gamma ray =================
def _with(ref_df, extra, drop=()):
    cur = [c for c in _curves(ref_df) if c[0] not in drop] + extra
    return read_las(build_las(1000 + np.arange(len(ref_df)) * 0.152, cur))


def test_shallow_and_medium_resistivity_are_never_deep(ref_df):
    r = ref_df["RDEP"].to_numpy()
    las = _with(ref_df, [("RMED", "ohm.m", "medium", r), ("RSHA", "ohm.m", "shallow", r)], drop=("RDEP",))
    mp = resolve_mapping(las)
    assert mp.features["RDEP"].status == "not_found" and set(mp.not_deep_resistivity) == {"RMED", "RSHA"}
    for bad in ("RMED", "RSHA"):
        with pytest.raises(MappingError, match="DEEP"):
            resolve_mapping(las, {"RDEP": bad})


def test_two_deep_candidates_need_selection(ref_df):
    r = ref_df["RDEP"].to_numpy()
    las = _with(ref_df, [("ILD", "ohm.m", "deep induction", r), ("LLD", "ohm.m", "deep laterolog", r)], drop=("RDEP",))
    assert resolve_mapping(las).features["RDEP"].status == "needs_selection"


def test_description_contradiction_blocks_auto_accept(ref_df):
    r = ref_df["RDEP"].to_numpy()
    las = _with(ref_df, [("ILD", "ohm.m", "Shallow induction resistivity", r)], drop=("RDEP",))
    fm = resolve_mapping(las).features["RDEP"]
    assert fm.status == "needs_selection" and "contradicts" in fm.reasons[0]
    with pytest.raises(MappingError):                       # described as shallow: refused even if the user picks it
        resolve_mapping(las, {"RDEP": "ILD"})


def test_verified_alias_is_proposed_but_never_accepted_automatically(ref_df):
    las = _with(ref_df, [("ILD", "ohm.m", "Deep induction resistivity", ref_df["RDEP"].to_numpy())], drop=("RDEP",))
    fm = resolve_mapping(las).features["RDEP"]
    assert (fm.status, fm.selected, fm.proposed, fm.mapping_class) == ("needs_confirmation", None, "ILD", "verified_alias")


def test_alias_with_missing_unit_needs_selection(ref_df):
    las = _with(ref_df, [("RHOZ", "", "density", ref_df["RHOB"].to_numpy())], drop=("RHOB",))
    fm = resolve_mapping(las).features["RHOB"]
    assert fm.status == "needs_selection" and "unit" in fm.reasons[0]


def test_sgr_and_cgr_are_never_auto_accepted(ref_df):
    g = ref_df["GR"].to_numpy()
    only_sgr = resolve_mapping(_with(ref_df, [("SGR", "gAPI", "spectral gamma ray", g)], drop=("GR",)))
    assert only_sgr.features["GR"].status == "needs_selection"
    both = resolve_mapping(_with(ref_df, [("SGR", "gAPI", "s", g), ("CGR", "gAPI", "c", g)], drop=("GR",)))
    assert both.features["GR"].status == "needs_selection" and both.features["GR"].selected is None
    las = _with(ref_df, [("SGR", "gAPI", "s", g), ("CGR", "gAPI", "c", g)], drop=("GR",))
    chosen = resolve_mapping(las, {"GR": "CGR"})
    assert chosen.features["GR"].selected == "CGR" and chosen.features["GR"].warnings
    with_gr = resolve_mapping(_with(ref_df, [("SGR", "gAPI", "s", g), ("CGR", "gAPI", "c", g)]))
    assert with_gr.features["GR"].selected == "GR" and "SGR" in with_gr.features["GR"].warnings[0]


def test_nphi_matrix_limitation_is_always_disclosed(ref_df):
    _, mp, nf = _pipeline(build_las(1000 + np.arange(len(ref_df)) * 0.152, _curves(ref_df)))
    assert any("matrix" in w for w in mp.features["NPHI"].warnings)
    assert any("matrix" in n for d in nf.decisions if d.feature == "NPHI" for n in d.notes)


# ================= 7. recognised unit conversions =================
@pytest.mark.parametrize("feature,unit,forward", [
    ("RHOB", "kg/m3", lambda x: x * 1000.0),
    ("NPHI", "%", lambda x: x * 100.0),
    ("NPHI", "pu", lambda x: x * 100.0),
    ("DTC", "us/m", lambda x: x / 0.3048),
    ("CALI", "mm", lambda x: x * 25.4),
    ("CALI", "cm", lambda x: x * 2.54),
    ("RDEP", "mS/m", lambda x: 1000.0 / x),
])
def test_conversion_roundtrip_on_real_values(ref_df, feature, unit, forward):
    df = ref_df.copy()
    df[feature] = forward(df[feature])
    las, mp, nf = _pipeline(build_las(1000 + np.arange(len(df)) * 0.152, _curves(df, units={feature: unit})))
    d = next(x for x in nf.decisions if x.feature == feature)
    assert d.status == "converted" and d.raw_unit == unit and d.formula and d.factor
    np.testing.assert_allclose(nf.features[feature].to_numpy(), ref_df[feature].to_numpy(), rtol=1e-12, equal_nan=True)
    assert d.n_set_nan == 0
    for other in FEATURES:                                       # the other five are untouched
        if other != feature:
            pd.testing.assert_series_equal(nf.features[other], ref_df[other], check_exact=True, check_names=False)


@pytest.mark.parametrize("feature,spelling", [
    ("RHOB", "G/CC"), ("RHOB", "g/c3"), ("DTC", "US/F"), ("DTC", "usec/ft"), ("DTC", "µs/ft"), ("CALI", "IN"),
    ("CALI", "inches"), ("RDEP", "OHMM"), ("RDEP", "ohm-m"), ("RDEP", "Ω.m"), ("NPHI", "V/V"), ("NPHI", "FRAC"),
    ("GR", "GAPI"), ("GR", "API")])
def test_spelling_variants_are_identity_not_conversion(feature, spelling):
    x = pd.Series([1.0, 2.5, np.nan, 40.0])
    y, d = normalize_feature(x, feature, spelling)
    assert d.status == "verified" and d.factor is None
    pd.testing.assert_series_equal(y, x.rename(feature), check_exact=True)


@pytest.mark.parametrize("feature,unit,value,expected", [
    ("RHOB", "kg/m3", 2300.0, 2.3), ("NPHI", "%", 30.0, 0.30), ("NPHI", "pu", 12.5, 0.125),
    ("DTC", "us/m", 328.084, 100.0), ("CALI", "mm", 215.9, 8.5), ("CALI", "cm", 21.59, 8.5),
    ("RDEP", "mS/m", 10.0, 100.0), ("RDEP", "mS/m", 1000.0, 1.0)])
def test_hand_checked_conversion_values(feature, unit, value, expected):
    y, _ = normalize_feature(pd.Series([value]), feature, unit)
    assert y.iloc[0] == pytest.approx(expected, rel=1e-5)


def test_non_positive_conductivity_becomes_nan_and_is_counted():
    y, d = normalize_feature(pd.Series([10.0, 0.0, -5.0, np.nan] * 20), "RDEP", "mS/m")
    assert y.isna().sum() == 60 and d.n_set_nan == 40 and d.n_input_valid == 60 and d.n_output_valid == 20


def test_every_conversion_is_recorded_in_metadata(ref_df):
    df = ref_df.copy(); df["CALI"] = df["CALI"] * 25.4; df["RHOB"] = df["RHOB"] * 1000
    _, _, nf = _pipeline(build_las(1000 + np.arange(len(df)) * 0.152, _curves(df, units={"CALI": "mm", "RHOB": "kg/m3"})))
    rec = {m["feature"]: m for m in nf.metadata()}
    assert rec["CALI"]["status"] == "converted" and "25.4" in rec["CALI"]["formula"] and rec["CALI"]["source_mnemonic"] == "CALI"
    assert rec["RHOB"]["formula"].startswith("g/cm3 = kg/m3")
    assert rec["GR"]["status"] == "verified" and rec["GR"]["factor"] is None


# ================= 8. unknown / missing / blocked units =================
@pytest.mark.parametrize("blank", ["", "_", "UNITLESS", "none"])
def test_missing_unit_is_never_assumed(ref_df, blank):
    las, mp, nf = _pipeline(build_las(1000 + np.arange(len(ref_df)) * 0.152, _curves(ref_df, units={"CALI": blank})),
                            choices={"CALI": "CALI"})
    d = next(x for x in nf.decisions if x.feature == "CALI")
    assert d.status == "unconfirmed" and not d.usable and nf.features["CALI"].isna().all()
    assert "CALI" not in nf.usable_features


def test_units_are_not_inferred_from_the_numbers(ref_df):
    df = ref_df.copy(); df["NPHI"] = df["NPHI"] * 100          # looks exactly like percent
    _, _, nf = _pipeline(build_las(1000 + np.arange(len(df)) * 0.152, _curves(df, units={"NPHI": ""})),
                        choices={"NPHI": "NPHI"})
    assert next(d for d in nf.decisions if d.feature == "NPHI").status == "unconfirmed"
    _, _, nf2 = _pipeline(build_las(1000 + np.arange(len(df)) * 0.152, _curves(df, units={"NPHI": "v/v"})))
    d = next(d for d in nf2.decisions if d.feature == "NPHI")
    assert d.status == "verified" and d.warnings            # declared v/v is respected; the odd range only WARNS
    assert nf2.features["NPHI"].max() > 5                    # values were NOT silently rescaled


def test_user_confirmation_supplies_a_missing_unit(ref_df):
    df = ref_df.copy(); df["CALI"] = df["CALI"] * 25.4
    las, mp, nf = _pipeline(build_las(1000 + np.arange(len(df)) * 0.152, _curves(df, units={"CALI": ""})),
                            choices={"CALI": "CALI"}, confirm={"CALI": "mm"})
    d = next(x for x in nf.decisions if x.feature == "CALI")
    assert d.status == "converted" and d.user_confirmed_unit == "mm" and any("supplied by the user" in n for n in d.notes)
    np.testing.assert_allclose(nf.features["CALI"], ref_df["CALI"], rtol=1e-12, equal_nan=True)


def test_confirmation_cannot_override_declared_or_blocked_units():
    x = pd.Series([1.0] * 5)
    with pytest.raises(ValueError, match="cannot be overridden"):
        normalize_feature(x, "CALI", "mm", confirmed_unit="in")
    with pytest.raises(ValueError, match="not one of the supported"):
        normalize_feature(x, "CALI", "", confirmed_unit="furlong")
    with pytest.raises(ValueError, match="incompatible"):
        normalize_feature(x, "GR", "cps", confirmed_unit="gAPI")
    with pytest.raises(ValueError, match="incompatible"):
        normalize_feature(x, "CALI", "ohm.m", confirmed_unit="in")


def test_gr_in_unsupported_unit_is_blocked():
    for u in ("cps", "CPS", "uR/h", "weird"):
        y, d = normalize_feature(pd.Series([50.0, 60.0]), "GR", u)
        assert d.status == "blocked" and y.isna().all()


def test_unit_of_another_measurement_is_blocked():
    y, d = normalize_feature(pd.Series([5.0] * 3), "CALI", "ohm.m")
    assert d.status == "blocked" and "resistivity" not in d.reason and "RDEP" in d.reason and y.isna().all()


def test_unrecognised_unit_is_unconfirmed_not_guessed():
    y, d = normalize_feature(pd.Series([100.0]), "DTC", "fathom/day")
    assert d.status == "unconfirmed" and np.isnan(y.iloc[0])


def test_blocked_unit_excludes_only_that_feature(ref_df):
    _, mp, nf = _pipeline(build_las(1000 + np.arange(len(ref_df)) * 0.152, _curves(ref_df, units={"GR": "cps"})),
                          choices={"GR": "GR"})
    assert "GR" not in nf.usable_features and len(nf.usable_features) == 5
    assert nf.features["GR"].isna().all() and nf.features["RHOB"].notna().any()


# ================= 9. incorrect depth information =================
def _basic(ref_df, **kw):
    n = len(ref_df)
    return build_las(kw.pop("depth", 1000 + np.arange(n) * 0.152), _curves(ref_df), **kw)


def codes(las):
    return {i.code for i in las.issues}


def test_missing_depth_unit_is_flagged_not_assumed(ref_df):
    las = read_las(_basic(ref_df, depth_unit=""))
    assert "depth_unit_missing" in codes(las) and las.depth_unit is None and las.depth_m is None
    assert (las.depth.to_numpy() == 1000 + np.arange(len(ref_df)) * 0.152).all()


def test_depth_in_feet_is_preserved_and_converted_separately(ref_df):
    d = 3000 + np.arange(len(ref_df)) * 0.5
    las = read_las(_basic(ref_df, depth=d, depth_unit="ft"))
    assert las.depth_unit == "ft" and (las.depth.to_numpy() == d).all()
    np.testing.assert_allclose(las.depth_m.to_numpy(), d * 0.3048)


def test_unrecognised_depth_unit_warns(ref_df):
    las = read_las(_basic(ref_df, depth_unit="fathom"))
    assert "depth_unit_unrecognised" in codes(las) and las.depth_m is None


def test_non_monotonic_depth_is_an_error(ref_df):
    d = 1000 + np.arange(len(ref_df)) * 0.152
    d[100], d[101] = d[101], d[100]
    las = read_las(_basic(ref_df, depth=d))
    assert "depth_not_monotonic" in codes(las) and not las.usable


def test_descending_and_duplicate_depths_are_warnings_not_deletions(ref_df):
    las = read_las(_basic(ref_df, depth=5000 - np.arange(len(ref_df)) * 0.152))
    assert "depth_descending" in codes(las) and las.usable and len(las.curves) == len(ref_df)
    d = 1000 + np.arange(len(ref_df)) * 0.152; d[50] = d[49]
    las2 = read_las(_basic(ref_df, depth=d))
    assert "depth_duplicates" in codes(las2) and len(las2.depth) == len(ref_df)     # nothing removed


def test_header_depth_range_mismatch_is_flagged(ref_df):
    las = read_las(_basic(ref_df, strt=0.0, stop=9999.0))
    assert "header_depth_mismatch" in codes(las)


def test_irregular_spacing_is_reported(ref_df):
    d = 1000 + np.cumsum(np.where(np.arange(len(ref_df)) % 2, 0.152, 0.5))
    assert "depth_irregular" in codes(read_las(_basic(ref_df, depth=d)))


def test_nan_depth_is_an_error(ref_df):
    d = 1000 + np.arange(len(ref_df)) * 0.152; d[10] = np.nan
    las = read_las(_basic(ref_df, depth=d))
    assert "depth_has_null" in codes(las) and not las.usable


# ================= unsupported / broken files =================
def test_las_3_is_reported_unsupported(ref_df):
    with pytest.raises(UnsupportedLasError, match="3.0"):
        read_las(_basic(ref_df, version="3.0"))


def test_las_1_2_is_supported(ref_df):
    las = read_las(_basic(ref_df, version="1.2"))
    assert las.las_version == 1.2 and len(las.curves.columns) == 6


def test_time_indexed_log_is_unsupported(ref_df):
    txt = build_las(np.arange(len(ref_df)) * 1.0, _curves(ref_df), depth_unit="s", depth_name="TIME", depth_descr="time")
    with pytest.raises(UnsupportedLasError, match="time"):
        read_las(txt)


@pytest.mark.parametrize("junk", [b"", b"   \n", b"hello world", b"\x00\x01\x02\x03", b"A,B,C\n1,2,3\n"])
def test_non_las_content_is_rejected(junk):
    with pytest.raises(LasReadError):
        read_las(junk)


def test_las_without_data_is_rejected(ref_df):
    txt = _basic(ref_df)
    head = txt.split("~A")[0] + "~A\n"
    with pytest.raises(LasReadError):
        read_las(head)


def test_latin1_encoded_file_is_read_and_encoding_recorded(ref_df):
    txt = build_las(1000 + np.arange(len(ref_df)) * 0.152, _curves(ref_df), well="Brønnøy-1")
    las = read_las(txt.encode("cp1252"))
    assert las.encoding == "cp1252" and las.well_header["WELL"][0] == "Brønnøy-1"


def test_unit_tables_cover_exactly_the_six_features():
    assert set(U.RULES) == set(FEATURES) == set(U.TRAINING_UNITS)
