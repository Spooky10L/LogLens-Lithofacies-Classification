"""Step 4 tests: Python inference API, exports, decisions and CLI (src/v2/predict.py, export.py, cli.py)."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from las_builder import build_las

from src.force_v1 import FEATURES, LITHOLOGY_NAMES
from src.v2 import cli, export
from src.v2 import model_store as ms
from src.v2 import predict as P
from src.v2.curve_mapping import MappingError
from src.v2.decisions import Decisions, DecisionsError, template_from_actions
from src.v2.inspection import inspect_las
from src.v2.predict import PredictionRefused, UnresolvedDecisions, predict_las

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "force_las" / "15_9-13.las"
FLAGGED = ROOT / "data" / "force_las" / "31_5-4 S.las"
SAVED = ROOT / "models" / "v1" / "val_predictions.csv.gz"
STD = {"GR": "gAPI", "RHOB": "g/cm3", "NPHI": "m3/m3", "RDEP": "ohm.m", "DTC": "us/ft", "CALI": "in"}
N = 200
needs_model = pytest.mark.skipif(not (ms.DEFAULT_MODEL.exists() and ms.DEFAULT_MANIFEST.exists()), reason="frozen model not present")
pytestmark = needs_model


@pytest.fixture(scope="module")
def trusted():
    return ms.load_trusted_pipeline()


@pytest.fixture(scope="module")
def df():
    r = np.random.RandomState(7)
    return pd.DataFrame({"GR": 30 + 80 * r.rand(N), "RHOB": 2.0 + 0.7 * r.rand(N), "NPHI": 0.05 + 0.4 * r.rand(N),
                         "RDEP": 0.5 + 40 * r.rand(N), "DTC": 60 + 90 * r.rand(N), "CALI": 8 + 4 * r.rand(N)})


def assert_same_run(a: pd.DataFrame, b: pd.DataFrame):
    """Predictions, statuses and inputs are identical. Vote shares are summed over trees in parallel threads, so their
    last bits may differ between runs (about 1e-16); the predicted classes never do."""
    assert list(a.columns) == list(b.columns)
    share = [c for c in a.columns if c.startswith("rf_vote_share_")]
    pd.testing.assert_frame_equal(a.drop(columns=share), b.drop(columns=share), check_exact=True)
    np.testing.assert_allclose(a[share].to_numpy(), b[share].to_numpy(), rtol=0, atol=1e-12, equal_nan=True)


def cur(df, drop=(), units=None, descr=None, extra=()):
    u, d = {**STD, **(units or {})}, descr or {}
    return [(f, u[f], d.get(f, f"{f} curve"), df[f].to_numpy()) for f in FEATURES if f not in drop] + list(extra)


def text(df, curves, **kw):
    return build_las(kw.pop("depth", 1000 + np.arange(len(df)) * 0.152), curves, **kw)


@pytest.fixture
def no_model(monkeypatch):
    """Fails the test if anything tries to load the model."""
    def boom(*a, **k):
        raise AssertionError("the model must not be loaded here")
    monkeypatch.setattr(P, "load_trusted_pipeline", boom)


def run(df, curves, trusted, **kw):
    las_kw = kw.pop("las_kw", {})
    return predict_las(text(df, curves, **las_kw), model=trusted, **kw)


# ============ 1-3: six, five, four features ============
@pytest.mark.parametrize("drop,expected", [((), 6), (("NPHI",), 5), (("NPHI", "CALI"), 4)])
def test_successful_inference_with_six_five_and_four_features(df, trusted, drop, expected):
    res = run(df, cur(df, drop=drop), trusted)
    assert res.status == "predicted" and len(res.prepared.usable_features) == expected
    assert res.n_rows == N and res.n_predicted == N and res.n_unscored == 0
    assert res.table["pred_code"].notna().all() and set(res.table["row_status"]) == {"predicted"}
    for f in drop:
        assert res.table["input_" + f].isna().all()


# ============ 4, 19: fewer than four ============
def test_fewer_than_four_features_is_refused_and_never_loads_the_model(df, no_model):
    with pytest.raises(PredictionRefused, match="fewer_than_4_usable_features") as e:
        predict_las(text(df, cur(df, drop=("NPHI", "CALI", "DTC"))))
    r = e.value.result
    assert r.status == "skipped" and r.n_predicted == 0 and r.model_sha256 is None
    assert r.table["pred_code"].isna().all() and r.table["pred_name"].isna().all() and set(r.table["row_status"]) == {"file_skipped"}
    assert len(r.table) == N and (r.table["original_row"] == np.arange(N)).all()
    r2 = predict_las(text(df, cur(df, drop=("NPHI", "CALI", "DTC"))), refuse_skipped=False)       # the CLI's route
    assert r2.status == "skipped" and r2.table["pred_code"].isna().all()


# ============ 5, 9: zero-measurement rows ============
def test_zero_measurement_row_gets_null_prediction_and_explicit_status(df, trusted, tmp_path):
    d = df.copy(); d.loc[[10, 11], FEATURES] = np.nan
    res = run(d, cur(d), trusted)
    bad = res.table.loc[[10, 11]]
    assert set(bad["row_status"]) == {"no_usable_measurement"} and bad["pred_code"].isna().all() and bad["pred_name"].isna().all()
    assert bad[res.vote_share_columns].isna().all().all() and (bad["n_usable_measurements"] == 0).all()
    assert res.n_unscored == 2 and res.n_predicted == N - 2 and res.table.drop([10, 11])["pred_code"].notna().all()
    export.write_run(res, tmp_path / "r")
    csv = pd.read_csv(tmp_path / "r" / "predictions.csv")
    assert len(csv) == N and csv.loc[[10, 11], "pred_code"].isna().all() and csv.loc[[10, 11], "pred_name"].isna().all()
    assert (csv.loc[[10, 11], "row_status"] == "no_usable_measurement").all()
    assert csv.loc[10, "unavailable_features"].count("raw_missing") == 6


def test_single_usable_measurement_row_is_still_predicted_by_design(df, trusted):
    d = df.copy(); d.loc[5, ["GR", "RHOB", "NPHI", "RDEP", "CALI"]] = np.nan                  # only DTC left
    res = run(d, cur(d), trusted)
    assert res.table.loc[5, "row_status"] == "predicted" and res.table.loc[5, "n_usable_measurements"] == 1


# ============ 6-8: names, depth, rows ============
def test_code_to_name_mapping_and_class_order(df, trusted):
    res = run(df, cur(df), trusted)
    t = res.table
    assert (t["pred_name"] == t["pred_code"].map(LITHOLOGY_NAMES)).all()
    classes = [int(c) for c in trusted.pipeline.named_steps["model"].classes_]
    assert classes == trusted.manifest["classes"] and set(t["pred_code"].astype(int)) <= set(classes)
    assert res.model_info["classes"] == classes
    assert [c.replace(P.VOTE_SHARE_PREFIX, "") for c in res.vote_share_columns] == [LITHOLOGY_NAMES[c].replace("/", "_") for c in classes]
    top = np.array(classes)[t[res.vote_share_columns].to_numpy().argmax(axis=1)]
    assert (top == t["pred_code"].astype(int).to_numpy()).all()                                # shares agree with the predicted class


def test_depth_row_count_and_order_are_preserved(df, trusted):
    depth = 5000.0 - np.arange(N) * 0.152                                                      # descending file
    res = run(df, cur(df), trusted, las_kw={"depth": depth})
    t = res.table
    assert len(t) == N and (t["original_row"].to_numpy() == np.arange(N)).all() and (t["depth"].to_numpy() == depth).all()
    assert t.index.equals(res.prepared.las.depth.index) and (t["depth_m"].to_numpy() == depth).all()
    ft = run(df, cur(df), trusted, las_kw={"depth": 3000 + np.arange(N) * 0.5, "depth_unit": "ft"}).table
    assert (ft["depth_unit"] == "ft").all() and np.allclose(ft["depth_m"], ft["depth"] * 0.3048)
    nounit = run(df, cur(df), trusted, las_kw={"depth_unit": ""}).table
    assert nounit["depth_m"].isna().all() and nounit["depth"].notna().all()                   # metres only when reliable


def test_csv_has_exactly_one_row_per_original_depth_row(df, trusted, tmp_path):
    d = df.copy(); d.loc[3:4, FEATURES] = np.nan
    export.write_run(run(d, cur(d), trusted), tmp_path / "r")
    csv = pd.read_csv(tmp_path / "r" / "predictions.csv")
    assert len(csv) == N and csv["original_row"].tolist() == list(range(N)) and csv["original_row"].is_unique
    assert set(csv.columns) >= {"original_row", "depth", "depth_unit", "depth_m", "row_status", "pred_code", "pred_name", "unavailable_features"}
    assert list(csv[[f"input_{f}" for f in FEATURES]].columns) == [f"input_{f}" for f in FEATURES]


# ============ 10-11: decisions ============
def _alias(df):
    return cur(df, drop=("RDEP",)) + [("ILD", "ohm.m", "Deep induction resistivity", df["RDEP"].to_numpy())]


def test_alias_confirmation_is_passed_through_and_recorded(df, trusted, tmp_path):
    with pytest.raises(UnresolvedDecisions, match="confirm_alias"):
        run(df, _alias(df), trusted)
    res = run(df, _alias(df), trusted, decisions={"mapping_choices": {"RDEP": "ILD"}})
    rec = next(r for r in res.prepared.feature_records if r.feature == "RDEP")
    assert res.status == "predicted" and rec.mnemonic == "ILD" and rec.confirmation == "user_confirmed" and rec.mapping_class == "verified_alias"
    export.write_run(res, tmp_path / "r")
    man = json.loads((tmp_path / "r" / "run_manifest.json").read_text())
    assert man["decisions_applied"]["mapping_choices"] == {"RDEP": "ILD"}
    assert next(m for m in man["mapping"] if m["feature"] == "RDEP")["confirmation"] == "user_confirmed"


def test_unresolved_alias_unit_and_sentinel_stop_inference_before_the_model(df, no_model):
    unverified = cur(df, drop=("RHOB",)) + [("DEN", "g/cc", "", df["RHOB"].to_numpy())]
    with pytest.raises(UnresolvedDecisions) as e1:
        predict_las(text(df, unverified))
    assert any(a["action"] == "select_curve" for a in e1.value.actions)
    nounit = cur(df, units={"CALI": ""})
    with pytest.raises(UnresolvedDecisions) as e2:
        predict_las(text(df, nounit), decisions={"mapping_choices": {"CALI": "CALI"}})
    assert [a["action"] for a in e2.value.actions] == ["confirm_unit"] and "inspect" in str(e2.value)
    d = df.copy(); d.loc[[3, 4], "RDEP"] = 9999.0
    with pytest.raises(UnresolvedDecisions) as e3:
        predict_las(text(d, cur(d)))
    assert [a["action"] for a in e3.value.actions] == ["review_sentinel"]


def test_resolving_unit_and_sentinel_decisions_allows_inference(df, trusted):
    d = df.copy(); d["CALI"] = d["CALI"] * 25.4
    ok = run(d, cur(d, units={"CALI": ""}), trusted, decisions={"mapping_choices": {"CALI": "CALI"}, "unit_confirmations": {"CALI": "mm"}})
    assert "CALI" in ok.prepared.usable_features
    np.testing.assert_allclose(ok.table["input_CALI"], df["CALI"], rtol=1e-12)
    s = df.copy(); s.loc[[3, 4], "RDEP"] = 9999.0
    r = run(s, cur(s), trusted, decisions={"sentinel_reviews": {"RDEP": "null"}})
    assert r.table.loc[[3, 4], "input_RDEP"].isna().all() and r.status == "predicted"


def test_explicit_exclusion_acknowledges_a_pending_feature_only(df, trusted):
    res = run(df, _alias(df), trusted, decisions={"exclude_features": ["RDEP"]})
    assert res.status == "predicted" and "RDEP" not in res.prepared.usable_features and res.table["input_RDEP"].isna().all()
    assert res.decisions.exclude_features == ("RDEP",)
    with pytest.raises(ValueError, match="already usable"):
        run(df, cur(df), trusted, decisions={"exclude_features": ["GR"]})


def test_decisions_never_override_a_contradictory_unit_or_blocked_mapping(df, trusted):
    with pytest.raises(ValueError, match="incompatible"):
        run(df, cur(df, units={"GR": "cps"}), trusted, decisions={"mapping_choices": {"GR": "GR"}, "unit_confirmations": {"GR": "gAPI"}})
    c = cur(df, drop=("RHOB",)) + [("DEN", "mm", "Bulk density", df["RHOB"].to_numpy())]          # 'mm' is a caliper unit
    res = run(df, c, trusted, decisions={"mapping_choices": {"RHOB": "DEN"}})
    rec = next(r for r in res.prepared.feature_records if r.feature == "RHOB")
    assert rec.unit_status == "blocked" and not rec.usable and res.table["input_RHOB"].isna().all()
    shallow = cur(df, drop=("RDEP",)) + [("RMED", "ohm.m", "medium", df["RDEP"].to_numpy())]
    with pytest.raises(MappingError, match="DEEP"):
        run(df, shallow, trusted, decisions={"mapping_choices": {"RDEP": "RMED"}})
    lab = cur(df, extra=[("FORCE_2020_LITHOFACIES_LITHOLOGY", "_", "l", np.full(N, 65000.0))])
    with pytest.raises(MappingError, match="held back"):
        run(df, lab, trusted, decisions={"mapping_choices": {"RDEP": "FORCE_2020_LITHOFACIES_LITHOLOGY"}})


def test_decisions_file_validation_and_template_is_never_prefilled(tmp_path):
    with pytest.raises(DecisionsError, match="unknown decision keys"):
        Decisions.from_dict({"mapping_choice": {}})
    with pytest.raises(DecisionsError):
        Decisions.from_dict({"sentinel_reviews": {"RDEP": "maybe"}})
    with pytest.raises(DecisionsError):
        Decisions.from_dict({"mapping_choices": {"POROSITY": "NPHI"}})
    p = tmp_path / "bad.json"; p.write_text("{not json")
    with pytest.raises(DecisionsError, match="not valid JSON"):
        Decisions.from_json(p)
    t = template_from_actions([
        {"feature": "RDEP", "action": "confirm_alias", "detail": "prose that mentions curve WRONG: reviews=", "section": "mapping_choices", "key": "RDEP", "curve": "ILD", "choices": ["ILD"]},
        {"feature": "CALI", "action": "confirm_unit", "detail": "x", "section": "unit_confirmations", "key": "CALI", "curve": "CALI", "choices": ["MM"]},
        {"feature": "GR", "action": "review_sentinel", "detail": "curve NOT_THIS: reviews=...", "section": "sentinel_reviews", "key": "GR:1", "curve": "GR:1", "choices": ["null", "measurement"]},
        {"feature": "NPHI", "action": "unsupported_unit_cannot_be_overridden", "detail": "x", "section": None, "key": None, "curve": "NPHI", "choices": None}])
    assert t["mapping_choices"] == {"RDEP": None} and t["unit_confirmations"] == {"CALI": None}
    assert t["sentinel_reviews"] == {"GR:1": None}                                   # taken from the structured key, not from the prose
    assert Decisions.from_dict(t).is_empty                                       # an untouched template decides nothing
    assert Decisions.from_dict({"_comment": "x", "mapping_choices": {"RDEP": "ILD"}}).mapping_choices == {"RDEP": "ILD"}


# ============ 12: checksum before inference ============
def test_model_is_loaded_and_verified_before_any_prediction(df, trusted, monkeypatch):
    events = []

    class Spy:
        def __init__(self, inner): self.inner, self.named_steps = inner, inner.named_steps
        def predict(self, X): events.append("predict"); return self.inner.predict(X)
        def predict_proba(self, X): events.append("proba"); return self.inner.predict_proba(X)

    def loader(*a, **k):
        events.append("verified_and_loaded")
        return ms.TrustedModel(pipeline=Spy(trusted.pipeline), manifest=trusted.manifest, sha256=trusted.sha256)
    monkeypatch.setattr(P, "load_trusted_pipeline", loader)
    predict_las(text(df, cur(df)))
    assert events[0] == "verified_and_loaded" and events.count("verified_and_loaded") == 1 and "predict" in events


def test_a_model_failing_its_integrity_check_stops_inference(df, monkeypatch):
    def bad(*a, **k):
        raise ms.ModelIntegrityError("SHA-256 mismatch")
    monkeypatch.setattr(P, "load_trusted_pipeline", bad)
    with pytest.raises(ms.ModelIntegrityError):
        predict_las(text(df, cur(df)))


# ============ 13-14: manifest and vote-share labelling ============
def test_run_manifest_contains_input_model_hashes_versions_and_counts(df, trusted, tmp_path):
    res = run(df, cur(df, drop=("NPHI",)), trusted)
    export.write_run(res, tmp_path / "r", now=__import__("datetime").datetime(2026, 1, 2, 3, 4, 5))
    man = json.loads((tmp_path / "r" / "run_manifest.json").read_text())
    assert man["input"]["sha256"] == res.prepared.las.sha256 and man["model"]["sha256"] == trusted.sha256
    assert man["model"]["verified_before_loading"] is True and man["created_utc"] == "2026-01-02T03:04:05Z"
    assert man["counts"] == {"n_rows": N, "n_predicted": N, "n_unscored": 0} and man["rule"]["status"] == "provisional"
    assert {"python", "numpy", "pandas", "scikit-learn", "lasio"} <= set(man["software"])
    assert man["software"]["scikit-learn"] == trusted.manifest["required"]["sklearn"]
    assert set(man["exports"]) == {"predictions.csv", "qc_report.json", "run_report.md", "run_manifest.json"}
    for name in ("predictions.csv", "qc_report.json", "run_report.md"):                        # recorded hashes match the files
        assert export._sha((tmp_path / "r" / name).read_bytes()) == man["exports"][name]["sha256"]
    assert {u["feature"] for u in man["unit_decisions"]} == set(FEATURES) and man["mapping"][2]["usable"] is False
    assert man["exports"]["predictions.csv"]["rows"] == N


def test_vote_shares_are_labelled_not_calibrated_and_never_called_confidence(df, trusted, tmp_path):
    res = run(df, cur(df), trusted)
    export.write_run(res, tmp_path / "r")
    csv = pd.read_csv(tmp_path / "r" / "predictions.csv")
    share_cols = [c for c in csv.columns if "share" in c]
    assert share_cols == res.vote_share_columns and all(c.startswith("rf_vote_share_") for c in share_cols)
    assert not [c for c in csv.columns if any(w in c.lower() for w in ("prob", "confidence", "calibrated", "score"))]
    assert np.allclose(csv[share_cols].sum(axis=1), 1.0)
    man = json.loads((tmp_path / "r" / "run_manifest.json").read_text())
    assert "not calibrated probability" in man["statements"]["vote_shares"] and "not confidence" in man["statements"]["vote_shares"]
    md = (tmp_path / "r" / "run_report.md").read_text()
    assert "Random Forest model vote share (not calibrated probability)" in md
    off = run(df, cur(df), trusted, include_vote_shares=False)
    assert off.vote_share_columns == [] and not any("share" in c for c in off.table.columns)
    assert run(df, cur(df), trusted, include_inputs=False).table.filter(like="input_").shape[1] == 0


def test_exports_contain_no_absolute_local_paths(df, trusted, tmp_path):
    las = tmp_path / "well.las"; las.write_text(text(df, cur(df)))
    res = predict_las(las, source_name=las.name, model=trusted)
    export.write_run(res, tmp_path / "r")
    blob = b"".join((tmp_path / "r" / n).read_bytes() for n in export.RUN_FILES).decode()
    assert str(tmp_path) not in blob and "/Users/" not in blob and "well.las" in blob


# ============ 15-16: overwrite and atomicity ============
def test_existing_results_are_not_overwritten_without_permission(df, trusted, tmp_path):
    res = run(df, cur(df), trusted)
    export.write_run(res, tmp_path / "r")
    before = {n: (tmp_path / "r" / n).read_bytes() for n in export.RUN_FILES}
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        export.write_run(res, tmp_path / "r")
    assert before == {n: (tmp_path / "r" / n).read_bytes() for n in export.RUN_FILES}
    other = run(df, cur(df, drop=("NPHI",)), trusted)
    export.write_run(other, tmp_path / "r", overwrite=True)
    assert (tmp_path / "r" / "predictions.csv").read_bytes() != before["predictions.csv"]
    (tmp_path / "empty").mkdir()
    export.write_run(res, tmp_path / "empty")                                                  # an empty folder is fine
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_failed_export_leaves_no_apparently_complete_results(df, trusted, tmp_path, monkeypatch):
    res = run(df, cur(df), trusted)
    calls = {"n": 0}
    real = export._write_file

    def flaky(path, data):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk full (simulated)")
        real(path, data)
    monkeypatch.setattr(export, "_write_file", flaky)
    with pytest.raises(OSError):
        export.write_run(res, tmp_path / "r")
    assert not (tmp_path / "r").exists() and list(tmp_path.iterdir()) == []                     # nothing partial left behind
    monkeypatch.setattr(export, "_write_file", real)
    export.write_run(res, tmp_path / "r")                                                       # good run in place
    good = {n: (tmp_path / "r" / n).read_bytes() for n in export.RUN_FILES}
    calls["n"] = 0
    monkeypatch.setattr(export, "_write_file", flaky)
    with pytest.raises(OSError):
        export.write_run(run(df, cur(df, drop=("NPHI",)), trusted), tmp_path / "r", overwrite=True)
    assert good == {n: (tmp_path / "r" / n).read_bytes() for n in export.RUN_FILES}             # previous results intact
    assert [p.name for p in tmp_path.iterdir()] == ["r"]


# ============ 17-19: CLI ============
def _las_file(tmp_path, df, curves, name="well.las", **kw):
    p = tmp_path / name
    p.write_text(text(df, curves, **kw))
    return p


def test_cli_inspect_does_not_load_or_use_the_model(df, tmp_path, monkeypatch, capsys, no_model):
    monkeypatch.setattr(ms, "load_trusted_pipeline", lambda *a, **k: (_ for _ in ()).throw(AssertionError("model touched")))
    monkeypatch.setattr(P, "predict_las", lambda *a, **k: (_ for _ in ()).throw(AssertionError("predict_las called")))
    las = _las_file(tmp_path, df, _alias(df))
    rc = cli.main(["inspect", str(las), "--out", str(tmp_path / "insp")])
    assert rc == 0
    assert sorted(p.name for p in (tmp_path / "insp").iterdir()) == sorted(export.INSPECTION_FILES)
    rep = json.loads((tmp_path / "insp" / "inspection_report.json").read_text())
    assert rep["can_predict_now"] is False and rep["pending_decisions"][0]["action"] == "confirm_alias"
    tpl = json.loads((tmp_path / "insp" / "decisions_template.json").read_text())
    assert tpl["mapping_choices"] == {"RDEP": None}
    assert "decision needed" in capsys.readouterr().out
    assert not (tmp_path / "insp" / "predictions.csv").exists()


def test_cli_predict_uses_the_same_engine_as_the_api(df, trusted, tmp_path, monkeypatch):
    las = _las_file(tmp_path, df, cur(df))
    calls = []
    real = P.predict_las
    monkeypatch.setattr(P, "predict_las", lambda *a, **k: (calls.append(1), real(*a, model=trusted, **k))[1])
    assert cli.main(["predict", str(las), "--out", str(tmp_path / "run")]) == 0
    assert calls == [1]
    api = predict_las(las, source_name=las.name, model=trusted, refuse_skipped=False)
    assert_same_run(pd.read_csv(tmp_path / "run" / "predictions.csv"), pd.read_csv(io.StringIO(api.table.to_csv(index=False, na_rep=""))))


def test_cli_decision_flow_inspect_edit_predict(df, trusted, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(P, "load_trusted_pipeline", lambda *a, **k: trusted)
    las = _las_file(tmp_path, df, _alias(df))
    assert cli.main(["predict", str(las), "--out", str(tmp_path / "run")]) == 4                   # unresolved: stops
    err = capsys.readouterr().err
    assert "unresolved decisions" in err and "nothing was guessed" in err
    assert not (tmp_path / "run" / "predictions.csv").exists()
    tpl = json.loads((tmp_path / "run" / "decisions_template.json").read_text())
    assert Decisions.from_dict(tpl).is_empty                                                       # template decides nothing
    tpl["mapping_choices"]["RDEP"] = "ILD"
    (tmp_path / "d.json").write_text(json.dumps(tpl))
    assert cli.main(["predict", str(las), "--out", str(tmp_path / "run"), "--decisions", str(tmp_path / "d.json")]) == 6   # exists
    assert cli.main(["predict", str(las), "--out", str(tmp_path / "run"), "--decisions", str(tmp_path / "d.json"), "--overwrite"]) == 0
    man = json.loads((tmp_path / "run" / "run_manifest.json").read_text())
    assert man["decisions_applied"]["mapping_choices"] == {"RDEP": "ILD"} and man["status"] == "predicted"


def test_cli_skipped_file_exports_a_clearly_unsuccessful_result(df, tmp_path, no_model, capsys):
    las = _las_file(tmp_path, df, cur(df, drop=("NPHI", "CALI", "DTC")))
    rc = cli.main(["predict", str(las), "--out", str(tmp_path / "run")])
    assert rc == 3 and "SKIPPED" in capsys.readouterr().out
    csv = pd.read_csv(tmp_path / "run" / "predictions.csv")
    assert len(csv) == N and set(csv["row_status"]) == {"file_skipped"} and csv["pred_code"].isna().all() and csv["pred_name"].isna().all()
    assert not any(c.startswith("rf_vote_share_") for c in csv.columns)
    man = json.loads((tmp_path / "run" / "run_manifest.json").read_text())
    assert man["status"] == "skipped" and man["model"]["loaded"] is False and man["counts"]["n_predicted"] == 0 and man["model"].get("sha256") is None
    assert "SKIPPED" in (tmp_path / "run" / "run_report.md").read_text()
    qc = json.loads((tmp_path / "run" / "qc_report.json").read_text())
    assert qc["qc"]["file_status"]["status"] == "skipped" and qc["qc"]["file_status"]["reason_code"].startswith("fewer_than_4")


def test_cli_exit_codes_for_bad_inputs(df, tmp_path, monkeypatch):
    junk = tmp_path / "junk.las"; junk.write_bytes(b"not a las file")
    assert cli.main(["predict", str(junk), "--out", str(tmp_path / "a")]) == 2
    las = _las_file(tmp_path, df, cur(df))
    bad = tmp_path / "bad.json"; bad.write_text('{"mapping_choices": {"POROSITY": "NPHI"}}')
    assert cli.main(["predict", str(las), "--out", str(tmp_path / "b"), "--decisions", str(bad)]) == 4
    monkeypatch.setattr(P, "load_trusted_pipeline", lambda *a, **k: (_ for _ in ()).throw(ms.ModelIntegrityError("tampered")))
    assert cli.main(["predict", str(las), "--out", str(tmp_path / "c")]) == 5
    assert not (tmp_path / "c").exists()


# ============ 20: label / confidence / location isolation ============
def test_labels_confidence_and_location_never_reach_the_model_or_the_csv(df, trusted, tmp_path):
    lab = np.where(np.arange(N) % 3 == 0, 65000.0, np.nan)
    extra = [("FORCE_2020_LITHOFACIES_LITHOLOGY", "_", "label", lab), ("FORCE_2020_LITHOFACIES_CONFIDENCE", "_", "c", np.ones(N)),
             ("DEPTH_MD", "_", "md", np.arange(N) * 1.0), ("x_loc", "_", "x", np.full(N, 5e5)), ("z_loc", "_", "z", np.full(N, -400.0))]
    a = run(df, cur(df, extra=extra), trusted)
    scr = [(n, u, d, (np.random.RandomState(0).permutation(v) if "LITHO" in n else v * 9)) for n, u, d, v in extra]
    b = run(df, cur(df, extra=scr), trusted)
    assert_same_run(a.table, b.table)                                                          # identical regardless of those curves
    export.write_run(a, tmp_path / "r")
    header = (tmp_path / "r" / "predictions.csv").read_text().splitlines()[0].lower()
    for w in ("lithology", "confidence", "x_loc", "z_loc", "depth_md"):
        assert w not in header


# ============ end-to-end parity with the saved v1 results ============
@pytest.mark.skipif(not (REF.exists() and SAVED.exists()), reason="FORCE data / saved predictions not present")
def test_real_well_15_9_13_prediction_parity_with_saved_v1(trusted):
    res = predict_las(REF, source_name=REF.name, model=trusted)
    saved = pd.read_csv(SAVED)
    saved = saved[saved["WELL"] == "15_9-13"].assign(DEPT=lambda x: x["DEPT"].round(3))
    t = res.table.assign(DEPT=lambda x: x["depth"].round(3))
    m = saved.merge(t, on="DEPT")
    assert len(m) == len(saved) == 18_270 and res.n_rows == 21_441 and res.n_unscored == 0
    for f in FEATURES:                                                                           # same six input measurements as v1
        np.testing.assert_allclose(m[f].to_numpy(), m["input_" + f].to_numpy(), rtol=1e-8, equal_nan=True)
    assert (m["pred_random_forest"] == m["pred_code"]).all() and (m["pred_rf_name"] == m["pred_name"]).all()
    assert res.table["pred_code"].notna().sum() == 21_441                                       # unlabelled depths are predicted too


@pytest.mark.skipif(not (FLAGGED.exists() and SAVED.exists()), reason="FORCE data / saved predictions not present")
def test_real_well_with_the_all_six_missing_row_keeps_it_unscored(trusted):
    res = predict_las(FLAGGED, source_name=FLAGGED.name, model=trusted)
    t = res.table
    bad = t[t["row_status"] == "no_usable_measurement"]
    hit = bad[(bad["depth"] - 164.79).abs() < 1e-6]
    assert len(hit) == 1 and hit["pred_code"].isna().all() and hit["pred_name"].isna().all()   # the previously identified row
    saved = pd.read_csv(SAVED)
    saved = saved[saved["WELL"] == "31_5-4 S"].assign(DEPT=lambda x: x["DEPT"].round(3))
    m = saved.merge(t.assign(DEPT=lambda x: x["depth"].round(3)), on="DEPT")
    assert len(m) == len(saved)
    scored = m[m["pred_code"].notna()]
    assert len(scored) == len(saved) - 1 and (scored["pred_random_forest"] == scored["pred_code"].astype(int)).all()
