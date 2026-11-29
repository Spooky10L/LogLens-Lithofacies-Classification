"""Step 1 tests: trusted model loading, preprocessing parity, label independence, frozen v1 model.

Two groups:
* small synthetic tests (always run) prove the SAFETY CHECKS refuse bad files;
* real-model tests (skipped if the 748 MB model / FORCE LAS are not on this machine) prove
  fidelity to the frozen v1 results.
"""
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.audit_force_las import parse_las
from src.force_v1 import FEATURES, LABEL
from src.v2 import model_store as ms
from src.v2.preprocess import prepare_features

ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL, REAL_MANIFEST = ms.DEFAULT_MODEL, ms.DEFAULT_MANIFEST
LAS_DIR = ROOT / "data" / "force_las"
VAL_PRED = ROOT / "models" / "v1" / "val_predictions.csv.gz"
needs_model = pytest.mark.skipif(not (REAL_MODEL.exists() and REAL_MANIFEST.exists()),
                                 reason="frozen v1 model not present locally")
needs_las = pytest.mark.skipif(not (LAS_DIR.exists() and VAL_PRED.exists()),
                               reason="FORCE LAS files / saved predictions not present")


# ------------------------------------------------------------------ tiny model factory
def _tiny_pipeline(feature_order=None):
    rng = np.random.RandomState(0)
    cols = feature_order or FEATURES
    X = pd.DataFrame(rng.rand(60, 6), columns=cols)
    X.iloc[::7, 0] = np.nan
    y = rng.choice([65000, 30000, 70000], 60)
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("model", RandomForestClassifier(n_estimators=3, random_state=0))]).fit(X, y)


@pytest.fixture
def tiny_store(tmp_path):
    """A throw-away 'models' folder with a tiny certified model, a manifest and a metrics file."""
    import sklearn
    root = tmp_path / "models"
    (root / "v1").mkdir(parents=True)
    mp = root / "v1" / "random_forest_pipeline.joblib"
    joblib.dump(_tiny_pipeline(), mp)
    metrics = root / "v1" / "metrics.json"
    metrics.write_text(json.dumps({"features": FEATURES, "versions": {
        "python": "x", "platform": "x", "numpy": np.__version__, "pandas": pd.__version__,
        "sklearn": sklearn.__version__}}))
    man = root / "v1" / "model_manifest.json"
    ms.write_manifest(mp, man, metrics)
    return root, mp, man


# ------------------------------------------------------------------ safety checks (synthetic)
def test_good_tiny_model_loads(tiny_store):
    root, mp, man = tiny_store
    t = ms.load_trusted_pipeline(mp, man, models_root=root)
    assert t.sha256 == json.loads(man.read_text())["sha256"]
    assert list(t.pipeline.feature_names_in_) == FEATURES


def test_tampered_file_is_refused_before_unpickling(tiny_store):
    root, mp, man = tiny_store
    data = bytearray(mp.read_bytes())
    data[len(data) // 2] ^= 0xFF                      # flip one byte, size unchanged
    mp.write_bytes(bytes(data))
    with pytest.raises(ms.ModelIntegrityError, match="SHA-256 mismatch"):
        ms.load_trusted_pipeline(mp, man, models_root=root)


def test_replaced_file_with_different_size_is_refused(tiny_store):
    root, mp, man = tiny_store
    joblib.dump(_tiny_pipeline(), mp, compress=3)     # a different (e.g. uploaded) file under the same name
    with pytest.raises(ms.ModelIntegrityError):
        ms.load_trusted_pipeline(mp, man, models_root=root)


def test_path_outside_models_folder_is_refused(tiny_store, tmp_path):
    root, mp, man = tiny_store
    outside = tmp_path / "uploads" / mp.name
    outside.parent.mkdir()
    shutil.copy(mp, outside)
    with pytest.raises(ms.ModelIntegrityError, match="outside the trusted models folder"):
        ms.load_trusted_pipeline(outside, man, models_root=root)


def test_sklearn_version_mismatch_is_refused(tiny_store):
    root, mp, man = tiny_store
    m = json.loads(man.read_text()); m["required"]["sklearn"] = "0.0.1"
    man.write_text(json.dumps(m))
    with pytest.raises(ms.ModelCompatibilityError, match="scikit-learn"):
        ms.load_trusted_pipeline(mp, man, models_root=root)


def test_manifest_feature_order_mismatch_is_refused(tiny_store):
    root, mp, man = tiny_store
    m = json.loads(man.read_text()); m["features"] = list(reversed(FEATURES))
    man.write_text(json.dumps(m))
    with pytest.raises(ms.ModelCompatibilityError, match="feature order"):
        ms.load_trusted_pipeline(mp, man, models_root=root)


def test_model_with_wrong_feature_order_cannot_be_certified(tmp_path):
    import sklearn
    root = tmp_path / "models" / "v1"; root.mkdir(parents=True)
    mp = root / "random_forest_pipeline.joblib"
    joblib.dump(_tiny_pipeline(feature_order=list(reversed(FEATURES))), mp)
    (root / "metrics.json").write_text(json.dumps({"features": FEATURES, "versions": {
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}}))
    with pytest.raises(ms.ModelCompatibilityError, match="feature order"):
        ms.write_manifest(mp, root / "m.json", root / "metrics.json")


def test_missing_model_gives_clear_error(tiny_store):
    root, mp, man = tiny_store
    mp.unlink()
    with pytest.raises(ms.ModelIntegrityError, match="not found"):
        ms.load_trusted_pipeline(mp, man, models_root=root)


def test_loader_has_no_way_to_accept_uploaded_bytes():
    import inspect
    params = set(inspect.signature(ms.load_trusted_pipeline).parameters)
    assert params == {"model_path", "manifest_path", "models_root"}   # paths only; no bytes/file-object argument


# ------------------------------------------------------------------ preprocessing: structure (synthetic)
def test_prepare_features_returns_only_six_features_in_training_order():
    raw = pd.DataFrame({"DEPT": [1., 2.], "x_loc": [5., 5.], LABEL: [65000, 30000],
                        "FORCE_2020_LITHOFACIES_CONFIDENCE": [1., 2.],
                        "CALI": [12., -999.25], "DTC": [100., 0.], "GR": [50., 60.],
                        "RHOB": [2.3, -1.0], "NPHI": [0.3, -999.25], "RDEP": [1., 1.]})
    out = prepare_features(raw)
    assert list(out.columns) == FEATURES
    assert out["CALI"].isna().tolist() == [False, True]      # -999.25 -> NaN
    assert out["DTC"].isna().tolist() == [False, True]       # non-positive DTC -> NaN
    assert out["RHOB"].isna().tolist() == [False, True]      # non-positive RHOB -> NaN
    assert out["NPHI"].isna().tolist() == [False, True]


def test_prepare_features_refuses_missing_column():
    with pytest.raises(KeyError):
        prepare_features(pd.DataFrame({"GR": [1.0]}))


# ------------------------------------------------------------------ real frozen model
@needs_model
def test_real_model_matches_manifest_and_independent_checksum():
    man = json.loads(REAL_MANIFEST.read_text())
    assert ms.sha256_file(REAL_MODEL) == man["sha256"]
    assert REAL_MODEL.stat().st_size == man["size_bytes"]


@pytest.fixture(scope="module")
def real():
    return ms.load_trusted_pipeline()


@needs_model
def test_real_model_loads_with_expected_structure(real):
    assert list(real.pipeline.feature_names_in_) == FEATURES
    assert real.pipeline.named_steps["model"].n_features_in_ == 12          # 6 values + 6 missing-indicators
    assert real.manifest["classes"] == [int(c) for c in real.pipeline.named_steps["model"].classes_]


@needs_model
@needs_las
def test_exact_parity_with_saved_v1_predictions_on_all_24_heldout_wells(real):
    """Raw LAS -> features only -> frozen model must reproduce the saved v1 predictions EXACTLY."""
    saved = pd.read_csv(VAL_PRED, usecols=["WELL", "DEPT", "pred_random_forest"])
    saved["DEPT"] = saved["DEPT"].round(3)
    n_checked = n_diff = 0
    for well in sorted(saved["WELL"].unique()):
        _, _, df, nv = parse_las(LAS_DIR / f"{well}.las")
        df = df.replace(nv, np.nan)
        X = prepare_features(df)                              # label/confidence/depth/location never selected
        pred = pd.DataFrame({"DEPT": df["DEPT"].round(3), "pred": real.pipeline.predict(X)})
        m = saved[saved["WELL"] == well].merge(pred, on="DEPT", how="left")
        assert m["pred"].notna().all(), f"{well}: some saved depths were not reproduced"
        n_checked += len(m)
        n_diff += int((m["pred"] != m["pred_random_forest"]).sum())
    assert n_checked == len(saved) == 286_870
    assert n_diff == 0


@needs_model
@needs_las
def test_predictions_do_not_depend_on_label_depth_or_location(real):
    _, _, df, nv = parse_las(LAS_DIR / "15_9-13.las")
    df = df.replace(nv, np.nan)
    base = real.pipeline.predict(prepare_features(df))

    scrambled = df.copy()                                     # destroy the label and confidence curves
    rng = np.random.RandomState(1)
    scrambled[LABEL] = rng.permutation(scrambled[LABEL].to_numpy())
    scrambled["FORCE_2020_LITHOFACIES_CONFIDENCE"] = 99.0
    removed = df.drop(columns=[LABEL, "FORCE_2020_LITHOFACIES_CONFIDENCE"])
    moved = df.copy()                                         # shift depth and location
    moved["DEPT"] += 1000.0
    for c in ("DEPTH_MD", "x_loc", "y_loc", "z_loc"):
        moved[c] = moved[c] + 12345.0

    for variant in (scrambled, removed, moved):
        assert (real.pipeline.predict(prepare_features(variant)) == base).all()


@needs_model
def test_model_cannot_even_accept_extra_columns(real):
    X = prepare_features(pd.DataFrame({c: [1.0] for c in FEATURES}))
    X["DEPT"] = 5.0
    with pytest.raises(ValueError):                           # sklearn rejects unseen / extra feature names
        real.pipeline.predict(X)


@needs_model
def test_loading_does_not_modify_the_frozen_model_file():
    before = REAL_MODEL.stat()
    ms.load_trusted_pipeline()
    after = REAL_MODEL.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    assert ms.sha256_file(REAL_MODEL) == json.loads(REAL_MANIFEST.read_text())["sha256"]
