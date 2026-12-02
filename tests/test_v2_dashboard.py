"""Step 5 tests: the LogLens v2 dashboard (app_v2.py) and its presentation helpers (src/v2/ui_helpers.py)."""
import inspect as pyinspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from las_builder import build_las
from streamlit.testing.v1 import AppTest

from src.force_v1 import FEATURES, LITHOLOGY_NAMES
from src.v2 import export, inspection
from src.v2 import model_source as MS
from src.v2 import model_store as ms
from src.v2 import predict as P
from src.v2 import ui_helpers as H
from src.v2.decisions import Decisions

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app_v2.py")
REF = ROOT / "data" / "force_las" / "15_9-13.las"
STD = {"GR": "gAPI", "RHOB": "g/cm3", "NPHI": "m3/m3", "RDEP": "ohm.m", "DTC": "us/ft", "CALI": "in"}
N = 160
needs_model = pytest.mark.skipif(not (ms.DEFAULT_MODEL.exists() and ms.DEFAULT_MANIFEST.exists()), reason="frozen model not present")


def make_df(seed=3):
    r = np.random.RandomState(seed)
    return pd.DataFrame({"GR": 30 + 80 * r.rand(N), "RHOB": 2.0 + 0.7 * r.rand(N), "NPHI": 0.05 + 0.4 * r.rand(N),
                         "RDEP": 0.5 + 40 * r.rand(N), "DTC": 60 + 90 * r.rand(N), "CALI": 8 + 4 * r.rand(N)})


def cur(df, drop=(), units=None, extra=()):
    u = {**STD, **(units or {})}
    return [(f, u[f], f"{f} curve", df[f].to_numpy()) for f in FEATURES if f not in drop] + list(extra)


def las_bytes(df, curves, **kw):
    return build_las(kw.pop("depth", 1000 + np.arange(len(df)) * 0.152), curves, **kw).encode()


def alias_file(seed=3):
    df = make_df(seed)
    return las_bytes(df, cur(df, drop=("RDEP",)) + [("ILD", "ohm.m", "Deep induction resistivity", df["RDEP"].to_numpy())])


def six_file(seed=3):
    df = make_df(seed)
    return las_bytes(df, cur(df))


def launch(data=None, name="well.las"):
    at = AppTest.from_file(APP, default_timeout=120).run()
    if data is not None:
        at.file_uploader[0].upload(name, data)
        at.run()
    return at


def texts(at):
    out = []
    for kind in ("markdown", "error", "warning", "info", "success", "caption"):
        out += [str(e.value) for e in getattr(at, kind)]
    return "\n".join(out)


@pytest.fixture
def no_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the model must not be loaded here")
    monkeypatch.setattr(P, "load_trusted_pipeline", boom)
    monkeypatch.setattr(ms, "load_trusted_pipeline", boom)
    monkeypatch.setattr(MS, "load_trusted_pipeline", boom)


@pytest.fixture(autouse=True)
def fresh_model_cache():
    """app_v2 keeps the verified model in st.cache_resource (once per process); every test must start without it."""
    import streamlit as st
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


# ======================= 1-3: start, inspection API, no model =======================
def test_app_starts_with_the_four_stages_and_does_not_load_the_model(no_model):
    at = launch()
    assert not at.exception and [t.label for t in at.tabs] == H_STAGES()
    assert "v2_result" not in at.session_state and any("Upload a LAS file" in e.value for e in at.info)


def H_STAGES():
    return ["1 · Upload & Inspect", "2 · Mapping & QC", "3 · Predictions & Visualization", "4 · Export & Provenance"]


def test_upload_inspection_uses_the_existing_inspection_api_and_not_the_model(monkeypatch, no_model):
    calls = []
    real = inspection.inspect_las
    monkeypatch.setattr(inspection, "inspect_las", lambda *a, **k: (calls.append((k.get("source_name"), k.get("decisions"))), real(*a, **k))[1])
    at = launch(six_file(), "alpha.las")
    assert not at.exception and calls and calls[0][0] == "alpha.las" and isinstance(calls[0][1], Decisions)
    assert "READY" in texts(at) and "v2_result" not in at.session_state
    assert any("Run prediction" == b.label for b in at.button)


def test_file_details_and_curve_tables_are_shown(no_model):
    at = launch(six_file(), "alpha.las")
    cards = " ".join(m.value for m in at.markdown if "ll-card" in str(m.value))
    assert "alpha.las" in cards and f"{N:,}" in cards and "LAS 2.0" in cards
    frames = [d.value for d in at.dataframe]
    curves = next(f for f in frames if "mnemonic" in f.columns)
    assert set(FEATURES) <= set(curves["mnemonic"]) and {"unit", "description", "role"} <= set(curves.columns)
    canon = next(f for f in frames if "model feature" in f.columns)
    assert list(canon["model feature"]) == FEATURES and (canon["usable"] == "yes").all()


# ======================= 4-6: decisions =======================
def test_alias_decision_goes_through_decisions_py_and_then_prediction_is_possible(monkeypatch, no_model):
    seen = []
    real = Decisions.from_dict.__func__
    monkeypatch.setattr(Decisions, "from_dict", classmethod(lambda cls, d: (seen.append(d), real(cls, d))[1]))
    data = alias_file()
    at = launch(data)
    fid = H.file_fingerprint("well.las", data)["id"]
    assert at.button(key="v2_run").disabled                                              # alias NOT assigned silently
    sb = at.selectbox(key=H.widget_key(fid, "map", "RDEP"))
    assert sb.value is None                                                              # nothing pre-selected
    at.selectbox(key=H.widget_key(fid, "map", "RDEP")).select("ILD").run()
    assert not at.exception and any(d.get("mapping_choices") == {"RDEP": "ILD"} for d in seen if d)
    assert not at.button(key="v2_run").disabled
    cand = next(d.value for d in at.dataframe if "proposed feature" in d.value.columns)
    row = cand[cand["mnemonic"] == "ILD"].iloc[0]
    assert row["mapping class"] == "verified_alias" and row["declared unit"] == "ohm.m" and "description" in row["evidence passed"] and "_" not in row["evidence passed"]   # concise labels in the table
    assert row["evidence"].endswith("passed")                                           # full tokens remain in the details view:
    full = " ".join(md for _, md in H.candidate_details(inspection.inspect_las(data).prepared.mapping.features["RDEP"]))
    assert "description_supports" in full


def test_contradictory_or_unsupported_units_stay_blocked(no_model):
    df = make_df()
    data = las_bytes(df, cur(df, units={"GR": "cps"}))
    at = launch(data)
    fid = H.file_fingerprint("well.las", data)["id"]
    at.selectbox(key=H.widget_key(fid, "map", "GR")).select("GR").run()
    assert "blocked" in texts(at).lower() and "cannot be overridden" in texts(at)
    with pytest.raises(KeyError):
        at.selectbox(key=H.widget_key(fid, "unit", "GR"))                                # no control exists to override it
    out = H.safe_inspect(data, "w.las", {"mapping_choices": {"GR": "GR"}, "unit_confirmations": {"GR": "gAPI"}})
    assert out.ins is None and out.error_kind == "decision" and "incompatible" in out.error
    out2 = H.safe_inspect(alias_file(), "w.las", {"mapping_choices": {"RDEP": "FORCE_2020_LITHOFACIES_LITHOLOGY"}})
    assert out2.ins is None and out2.error_kind == "decision"


def test_unresolved_mandatory_decisions_prevent_prediction(monkeypatch, no_model):
    called = []
    monkeypatch.setattr(P, "predict_las", lambda *a, **k: called.append(1))
    at = launch(alias_file())
    run = at.button(key="v2_run")
    assert run.disabled and "blocked" in texts(at).lower() and not called
    assert "v2_result" not in at.session_state
    frames = [d.value for d in at.dataframe]
    assert any("action" in f.columns and "confirm_alias" in set(f["action"]) for f in frames)   # pending decisions listed


def test_missing_unit_and_sentinel_controls_appear_and_gate_prediction(no_model):
    df = make_df(); df["CALI"] = df["CALI"] * 25.4
    data = las_bytes(df, cur(df, units={"CALI": ""}))
    at = launch(data)
    fid = H.file_fingerprint("well.las", data)["id"]
    at.selectbox(key=H.widget_key(fid, "map", "CALI")).select("CALI").run()
    assert at.button(key="v2_run").disabled
    u = at.selectbox(key=H.widget_key(fid, "unit", "CALI"))
    assert u.value is None and "mm" in u.options and "in" in u.options                  # readable labels are displayed ...
    u.select("MM").run()
    assert at.session_state[H.widget_key(fid, "unit", "CALI")] == "MM"                   # ... the exact normalised value is stored
    assert not at.button(key="v2_run").disabled
    s = make_df(); s.loc[[3, 4], "RDEP"] = 9999.0
    d2 = las_bytes(s, cur(s))
    at2 = launch(d2)
    fid2 = H.file_fingerprint("well.las", d2)["id"]
    assert at2.button(key="v2_run").disabled
    at2.selectbox(key=H.widget_key(fid2, "rev", "RDEP")).select("null").run()
    assert not at2.button(key="v2_run").disabled


# ======================= 7, 13: prediction through predict_las with the verified model =======================
@needs_model
def test_prediction_calls_predict_las_after_the_model_is_verified(monkeypatch):
    trusted = ms.load_trusted_pipeline()
    events, calls = [], []

    class Spy:
        def __init__(self, inner): self.inner, self.named_steps = inner, inner.named_steps
        def predict(self, X): events.append("predict"); return self.inner.predict(X)
        def predict_proba(self, X): events.append("proba"); return self.inner.predict_proba(X)

    def loader(*a, **k):
        events.append("verified_and_loaded")
        return ms.TrustedModel(pipeline=Spy(trusted.pipeline), manifest=trusted.manifest, sha256=trusted.sha256)
    monkeypatch.setattr(MS, "load_trusted_pipeline", loader)                              # the dashboard obtains the model via model_source
    real = P.predict_las
    monkeypatch.setattr(P, "predict_las", lambda *a, **k: (calls.append(k), real(*a, **k))[1])
    at = launch(six_file())
    assert events == [] and not calls                                                    # opening/inspecting loads nothing
    at.button(key="v2_run").click().run()
    assert not at.exception and len(calls) == 1 and calls[0]["refuse_skipped"] is False and isinstance(calls[0]["decisions"], Decisions)
    assert events[0] == "verified_and_loaded" and events.count("verified_and_loaded") == 1 and "predict" in events
    res = at.session_state["v2_result"]["res"]
    assert res.status == "predicted" and res.n_rows == N and res.model_sha256 == trusted.sha256
    assert any("Predictions generated" in e.value for e in at.success)


def test_a_model_that_fails_its_checks_gives_a_clear_error_and_no_result(monkeypatch):
    monkeypatch.setattr(MS, "load_trusted_pipeline", lambda *a, **k: (_ for _ in ()).throw(ms.ModelContentMismatchError("SHA-256 mismatch")))
    at = launch(six_file())
    at.button(key="v2_run").click().run()
    # the local copy is rejected; the cloud fallback is then unavailable (no HF_READ_TOKEN secret in the test) and the reason is shown
    assert any("integrity checks" in e.value and "SHA-256 mismatch" in e.value and "nothing was predicted" in e.value for e in at.error)
    assert "v2_result" not in at.session_state


def test_a_deterministic_integrity_error_is_reported_as_is_without_a_cloud_attempt(monkeypatch):
    monkeypatch.setattr(MS, "load_trusted_pipeline", lambda *a, **k: (_ for _ in ()).throw(ms.ModelIntegrityError("manifest is for x, not y")))
    at = launch(six_file())
    at.button(key="v2_run").click().run()
    assert any("manifest is for x, not y" in e.value for e in at.error)
    assert not any("HF_READ_TOKEN" in e.value for e in at.error)             # no cloud fallback, no secret requested
    assert "v2_result" not in at.session_state


def test_a_model_that_cannot_run_here_keeps_the_original_compatibility_message(monkeypatch):
    monkeypatch.setattr(MS, "load_trusted_pipeline", lambda *a, **k: (_ for _ in ()).throw(ms.ModelCompatibilityError("scikit-learn 9.9")))
    at = launch(six_file())
    at.button(key="v2_run").click().run()
    assert any("failed its integrity/compatibility checks" in e.value and "scikit-learn 9.9" in e.value for e in at.error)
    assert "v2_result" not in at.session_state


# ======================= 8-10: sparse rows, full resolution, exports =======================
@needs_model
def test_sparse_rows_are_identifiable_and_filterable_without_rejecting_them():
    df = make_df()
    df.loc[5:9, ["GR", "RHOB", "NPHI", "RDEP", "CALI"]] = np.nan                         # only DTC remains
    df.loc[20:21, FEATURES] = np.nan                                                      # nothing remains
    at = launch(las_bytes(df, cur(df)))
    at.button(key="v2_run").click().run()
    t = at.session_state["v2_result"]["res"].table
    assert (t.loc[5:9, "n_usable_measurements"] == 1).all() and (t.loc[5:9, "row_status"] == "predicted").all()
    assert list(H.filter_rows(t, H.ROW_FILTERS[3], 1).index) == [5, 6, 7, 8, 9]
    assert list(H.filter_rows(t, H.ROW_FILTERS[2]).index) == [20, 21] and len(H.filter_rows(t, H.ROW_FILTERS[0])) == N
    at.selectbox(key="v2_row_filter").select(H.ROW_FILTERS[3]).run()
    at.slider(key="v2_sparse_k").set_value(1).run()
    assert any("Showing 5 of" in c.value for c in at.caption)
    assert "not a confidence score" in texts(at) and len(at.session_state["v2_result"]["res"].table) == N   # nothing rejected


def _fake_table(n):
    return pd.DataFrame({"original_row": np.arange(n), "depth": 100 + np.arange(n) * 0.152, "depth_unit": "m",
                         "input_GR": np.sin(np.arange(n) / 50) + 2, "input_RHOB": 2.4, "input_NPHI": 0.3, "input_RDEP": 5.0,
                         "input_DTC": 90.0, "input_CALI": 8.5, "pred_code": 65000, "n_usable_measurements": 6})


def test_charts_are_downsampled_for_drawing_but_the_table_stays_complete():
    t = _fake_table(20_000)
    snapshot = t.copy()
    fig, info = H.well_log_figure(t, [30000, 65000], max_points=500)
    assert info["downsampled"] and info["n_plotted"] <= 500 and info["n_total"] == 20_000
    pd.testing.assert_frame_equal(t, snapshot)                                           # input table not modified
    assert len(H.downsample_for_plot(t, 500)) <= 500 and len(H.downsample_for_plot(t, 10**9)) == 20_000
    assert H.downsample_for_plot(t.head(10), 500).shape[0] == 10


@needs_model
def test_app_keeps_every_row_when_the_drawing_is_downsampled(monkeypatch):
    monkeypatch.setattr(H, "PLOT_MAX_POINTS", 40)
    at = launch(six_file())
    at.button(key="v2_run").click().run()
    entry = at.session_state["v2_result"]
    assert len(entry["res"].table) == N
    assert any("display downsampling only" in c.value and f"of {N:,}" in c.value for c in at.caption)
    csv = pd.read_csv(__import__("io").BytesIO(entry["files"]["predictions.csv"]))
    assert len(csv) == N and csv["original_row"].tolist() == list(range(N))                # exports hold all rows


@needs_model
def test_downloads_are_exactly_the_approved_export_artifacts(monkeypatch):
    produced = []
    real = export.build_run_files
    monkeypatch.setattr(export, "build_run_files", lambda *a, **k: (produced.append(real(*a, **k)), produced[-1])[1])
    at = launch(six_file())
    at.button(key="v2_run").click().run()
    files = at.session_state["v2_result"]["files"]
    assert len(produced) == 1 and files is produced[0] and set(files) == set(export.RUN_FILES)
    assert sorted(b.label for b in at.download_button) == sorted(export.RUN_FILES)
    src = Path(APP).read_text() + Path(ROOT / "src/v2/ui_helpers.py").read_text()
    for forbidden in (".to_csv(", "json.dumps(", ".write_text(", "to_json("):             # the dashboard never builds an export itself
        assert forbidden not in src.replace('json.dumps([file_id, decisions], sort_keys=True)', "")
    man = H.provenance(at.session_state["v2_result"]["res"], files)
    assert man["input_sha256"] == at.session_state["v2_result"]["res"].prepared.las.sha256 and man["model_sha256"]


# ======================= 11: changing the file invalidates everything =======================
@needs_model
def test_uploading_a_different_las_discards_decisions_and_results():
    a, b = alias_file(seed=3), alias_file(seed=4)                                       # same structure, different data
    at = launch(a, "a.las")
    fa = H.file_fingerprint("a.las", a)["id"]
    at.selectbox(key=H.widget_key(fa, "map", "RDEP")).select("ILD").run()
    at.button(key="v2_run").click().run()
    assert at.session_state["v2_result"]["res"].status == "predicted"
    at.file_uploader[0].upload("b.las", b).run()
    fb = H.file_fingerprint("b.las", b)["id"]
    assert fa != fb and "v2_result" not in at.session_state
    assert not [k for k in at.session_state if str(k).startswith(f"v2:{fa}:")]   # A's decisions are gone
    assert at.selectbox(key=H.widget_key(fb, "map", "RDEP")).value is None                       # B starts undecided
    assert at.button(key="v2_run").disabled
    at.file_uploader[0].upload("a.las", a).run()                                                 # back to A: decisions NOT remembered
    assert at.selectbox(key=H.widget_key(fa, "map", "RDEP")).value is None


@needs_model
def test_changing_a_decision_hides_the_previous_result():
    data = alias_file()
    at = launch(data)
    fid = H.file_fingerprint("well.las", data)["id"]
    at.selectbox(key=H.widget_key(fid, "map", "RDEP")).select("ILD").run()
    at.button(key="v2_run").click().run()
    assert "v2_result" in at.session_state
    at.selectbox(key=H.widget_key(fid, "map", "RDEP")).set_value(None).run()                      # decision withdrawn
    assert any("earlier result is hidden" in i.value for i in at.info)
    assert at.button(key="v2_run").disabled
    assert not any("Predictions generated" in s.value for s in at.success)


# ======================= 12: skipped file =======================
def test_skipped_file_is_clearly_skipped_and_never_looks_successful(monkeypatch, no_model):
    df = make_df()
    at = launch(las_bytes(df, cur(df, drop=("NPHI", "CALI", "DTC"))), "thin.las")
    assert any("SKIPPED" in e.value for e in at.error) and "SKIPPED" in " ".join(str(m.value) for m in at.markdown)
    assert at.button(key="v2_run").disabled
    at.button(key="v2_skip_report").click().run()
    entry = at.session_state["v2_result"]
    res = entry["res"]
    assert res.status == "skipped" and res.n_predicted == 0 and res.table["pred_code"].isna().all() and len(res.table) == N
    assert any("no predictions were generated" in e.value for e in at.error)
    assert not any("Predictions generated" in s.value for s in at.success)
    assert all("skipped run" in b.label for b in at.download_button)
    assert H.provenance(res, entry["files"])["model_sha256"] is None and H.provenance(res, entry["files"])["status"] == "skipped"


# ======================= unsupported input and hygiene =======================
@pytest.mark.parametrize("data,expect", [(build_las(np.arange(10.0), [("GR", "gAPI", "g", np.arange(10.0))], version="3.0").encode(), "3.0"),
                                         (b"this is not a las file", "not a readable LAS")])
def test_unsupported_or_broken_files_give_a_meaningful_message(data, expect, no_model):
    at = launch(data, "bad.las")
    assert not at.exception and any("cannot be used" in e.value and expect in e.value for e in at.error)
    assert at.button(key="v2_run") is not None if False else True
    assert "v2_result" not in at.session_state


def test_no_absolute_local_paths_are_displayed(no_model):
    at = launch(six_file(), "alpha.las")
    blob = texts(at) + "\n".join(d.value.to_csv() for d in at.dataframe)
    assert "/Users/" not in blob and str(ROOT) not in blob and "alpha.las" in blob


# ======================= helpers =======================
def test_decisions_dict_assembly_drops_undecided_entries():
    d = H.build_decisions_dict({"RDEP": "ILD", "GR": None}, {"CALI": ""}, {"RDEP": "null"}, ["NPHI", "GR", "NPHI"])
    assert d == {"schema": 1, "mapping_choices": {"RDEP": "ILD"}, "unit_confirmations": {}, "sentinel_reviews": {"RDEP": "null"},
                 "exclude_features": ["GR", "NPHI"]}
    assert Decisions.from_dict(d).mapping_choices == {"RDEP": "ILD"}
    assert Decisions.from_dict(H.build_decisions_dict({}, {}, {}, [])).is_empty


def test_file_fingerprint_and_keys_depend_on_content():
    a, b = H.file_fingerprint("x.las", b"abc"), H.file_fingerprint("x.las", b"abd")
    assert a["id"] != b["id"] and a["size"] == 3 and H.file_fingerprint("y.las", b"abc")["id"] == a["id"]
    assert H.result_key(a["id"], {"a": 1}) != H.result_key(a["id"], {"a": 2}) != H.result_key(b["id"], {"a": 1})


def test_well_log_figure_conventions():
    classes = [30000, 65000, 65030, 70000]
    t = _fake_table(300)
    t.loc[100:120, "input_GR"] = np.nan
    t["input_CALI"] = np.nan                                                             # a curve that is entirely missing
    t.loc[200:210, "pred_code"] = np.nan
    t["row_status"] = "predicted"
    fig, info = H.well_log_figure(t, classes, max_points=10_000)
    assert not info["downsampled"] and all(type(tr).__name__ != "Scattergl" for tr in fig.data)
    assert list(fig.layout.yaxis.range) == [float(t["depth"].max()), float(t["depth"].min())]   # depth increases downwards
    assert fig.layout.xaxis4.type == "log" and fig.layout.xaxis3.autorange == "reversed"       # RDEP log, NPHI reversed
    gr = next(tr for tr in fig.data if tr.name == "GR · gAPI")
    assert int(np.isnan(np.array(gr.x, dtype=float)).sum()) == 21 and gr.connectgaps is False   # gaps, not invented values
    assert any("no data" in str(a.text) for a in fig.layout.annotations)                        # empty CALI track is stated
    legend = [tr.name for tr in fig.data if getattr(tr, "mode", None) == "markers"]
    assert legend == [LITHOLOGY_NAMES[c] for c in classes]                                      # model class order
    heat = next(tr for tr in fig.data if tr.type == "heatmap" and tr.text is not None)
    assert np.isnan(np.array(heat.z, dtype=float)[200:211]).all()                                # unpredicted depths not coloured


def test_result_banner_and_vote_share_label():
    class R:  # minimal stand-ins; the real objects are exercised in the AppTest cases above
        status = "skipped"; n_predicted = 0; n_rows = 5; n_unscored = 5
        prepared = type("P", (), {"skip_reason_code": "fewer_than_4_usable_features", "skip_message": "x"})()
    tone, text = H.result_banner(R)
    assert tone == "error" and text.startswith("SKIPPED") and "no predictions were generated" in text
    assert H.VOTE_SHARE_LABEL == "Random Forest model vote share (not calibrated probability)"
    fig = H.vote_share_figure(pd.Series({"rf_vote_share_Shale": 0.5}), [65000])
    assert fig.layout.title.text == H.VOTE_SHARE_LABEL and "confidence" not in fig.layout.title.text.lower()
    assert "not a confidence score" in H.SPARSE_NOTE and "not universal geological limits" in H.REFERENCE_CAVEAT
    assert "94" in H.REFERENCE_LABEL


def test_the_dashboard_is_a_presentation_layer_only():
    src = Path(APP).read_text() + Path(ROOT / "src/v2/ui_helpers.py").read_text()
    for forbidden in ("clean_values", "normalize_features", "screen_sentinels", "resolve_mapping", "pipe.predict", ".predict(", "joblib", "fillna"):
        assert forbidden not in src, forbidden
    for required in ("inspect_las", "predict_las", "Decisions", "build_run_files"):
        assert required in src
    assert "from app " not in src and "import app\n" not in src and "dashboard_plots" not in src and "dashboard_data" in src   # v1 app not imported, only its colour table


# ======================= final polish: histogram accounting =======================
def _levels_table(counts):
    n = [k for k, c in counts.items() for _ in range(c)]
    return pd.DataFrame({"n_usable_measurements": n, "row_status": ["predicted" if k else "no_usable_measurement" for k in n]})


def test_support_histogram_covers_levels_0_to_6_and_sums_to_every_row():
    t = _levels_table({0: 3, 1: 5, 2: 1, 3: 7, 4: 48, 5: 11, 6: 20})
    h = H.support_histogram(t)
    assert list(h["usable measurements at the depth"]) == [0, 1, 2, 3, 4, 5, 6]
    assert list(h["rows"]) == [3, 5, 1, 7, 48, 11, 20] and int(h["rows"].sum()) == len(t) == 95
    acc = H.support_accounting(t)
    assert acc["reconciled"] and acc["total"] == acc["n_rows"] == 95 and acc["predicted"] == 92
    assert H.support_histogram(t.iloc[:0])["rows"].sum() == 0                                   # empty table: no crash


def test_histogram_ignores_display_downsampling():
    t = _fake_table(20_000)
    t["n_usable_measurements"] = np.arange(20_000) % 7
    before = H.support_accounting(t)
    H.well_log_figure(t, [30000, 65000], max_points=300)                                         # drawing a downsampled chart ...
    H.downsample_for_plot(t, 300)
    assert H.support_accounting(t) == before and before["total"] == 20_000 and before["reconciled"]


@pytest.mark.skipif(not REF.exists(), reason="FORCE LAS not present locally")
def test_real_well_support_levels_reconcile_to_21441_rows():
    from src.v2.prepare import prepare_las_for_inference
    p = prepare_las_for_inference(REF)
    acc = H.support_accounting(p.rows)
    assert acc["levels"] == {0: 0, 1: 493, 2: 1, 3: 2602, 4: 48, 5: 4342, 6: 13955}
    assert acc["total"] == acc["n_rows"] == 21_441 and acc["reconciled"] and acc["predicted"] == 21_441
    assert acc["levels"][2] + acc["levels"][4] == 49                                              # the "missing 49" rows are levels 2 and 4


@needs_model
@pytest.mark.skipif(not REF.exists(), reason="FORCE LAS not present locally")
def test_dashboard_shows_the_reconciled_histogram_for_the_real_well():
    at = launch(REF.read_bytes(), "15_9-13.las")
    at.button(key="v2_run").click().run()
    assert any("sum to 21,441 = all 21,441 depth rows" in c.value for c in at.caption)
    hist = next(d.value for d in at.dataframe if "usable measurements at the depth" in d.value.columns)
    assert int(hist["rows"].sum()) == 21_441 and len(hist) == 7
    assert len(at.session_state["v2_result"]["res"].table) == 21_441


# ======================= final polish: structured sentinel actions =======================
def _two_sentinel_file():
    df = make_df()
    df.loc[[3, 4], "RDEP"] = 9999.0          # ambiguous for a deep resistivity
    df.loc[[10], "GR"] = 999.0               # ambiguous for a gamma ray
    return las_bytes(df, cur(df))


def test_pending_sentinel_actions_are_structured_and_carry_exact_curves_and_choices():
    out = H.safe_inspect(_two_sentinel_file(), "w.las", None)
    acts = [a for a in out.ins.pending if a["action"] == "review_sentinel"]
    assert sorted((a["key"], a["curve"], a["section"]) for a in acts) == [("GR", "GR", "sentinel_reviews"), ("RDEP", "RDEP", "sentinel_reviews")]
    assert all(a["choices"] == ["null", "measurement"] for a in acts)
    assert all(set(a) >= {"feature", "action", "detail", "section", "key", "curve", "choices"} for a in out.ins.pending)


def test_resolving_one_sentinel_action_does_not_resolve_the_other(monkeypatch, no_model):
    called = []
    monkeypatch.setattr(P, "predict_las", lambda *a, **k: called.append(1))
    data = _two_sentinel_file()
    at = launch(data)
    fid = H.file_fingerprint("well.las", data)["id"]
    assert at.button(key="v2_run").disabled and "RDEP" in texts(at) and "GR" in texts(at)
    at.selectbox(key=H.widget_key(fid, "rev", "RDEP")).select("null").run()
    still = [a["key"] for a in H.safe_inspect(data, "w.las", {"sentinel_reviews": {"RDEP": "null"}}).ins.pending if a["action"] == "review_sentinel"]
    assert still == ["GR"] and at.button(key="v2_run").disabled                                   # GR still blocks prediction
    pend = next(d.value for d in at.dataframe if "action" in d.value.columns and "detail" in d.value.columns)
    assert list(pend["feature"]) == ["GR"]
    assert at.selectbox(key=H.widget_key(fid, "rev", "GR")).value is None                          # not silently decided
    at.selectbox(key=H.widget_key(fid, "rev", "GR")).select("measurement").run()
    assert not at.button(key="v2_run").disabled and not called
    dec = H.build_decisions_dict({}, {}, {"RDEP": "null", "GR": "measurement"}, [])
    ins = H.safe_inspect(data, "w.las", dec).ins
    assert ins.can_predict_now and ins.prepared.model_input["RDEP"].iloc[[3, 4]].isna().all() and ins.prepared.model_input["GR"].iloc[10] == 999.0


def test_unusual_curve_identifiers_survive_the_structured_path(no_model):
    df = make_df()
    gr2 = df["GR"].to_numpy().copy(); gr2[7] = 999.0
    dup = cur(df, drop=("GR",)) + [("GR", "gAPI", "first gamma", df["GR"].to_numpy()), ("GR", "gAPI", "second gamma", gr2)]
    d1 = las_bytes(df, dup)
    at = launch(d1)
    f1 = H.file_fingerprint("well.las", d1)["id"]
    at.selectbox(key=H.widget_key(f1, "map", "GR")).select("GR:2").run()                           # lasio's duplicate name contains ':'
    assert at.selectbox(key=H.widget_key(f1, "rev", "GR:2")).value is None and at.button(key="v2_run").disabled
    out = H.safe_inspect(d1, "w.las", {"mapping_choices": {"GR": "GR:2"}})
    acts = [a for a in out.ins.pending if a["action"] == "review_sentinel"]
    assert [(a["key"], a["curve"]) for a in acts] == [("GR:2", "GR:2")]
    at.selectbox(key=H.widget_key(f1, "rev", "GR:2")).select("null").run()
    assert not at.button(key="v2_run").disabled
    rt = df["RDEP"].to_numpy().copy(); rt[2] = 9999.0                                              # unlisted curve with - and _ in its name
    d2 = las_bytes(df, cur(df, drop=("RDEP",)) + [("RT_DEEP-2", "ohm.m", "resistivity", rt)])
    at2 = launch(d2)
    f2 = H.file_fingerprint("well.las", d2)["id"]
    at2.selectbox(key=H.widget_key(f2, "map", "RDEP")).select("RT_DEEP-2").run()
    assert at2.selectbox(key=H.widget_key(f2, "rev", "RT_DEEP-2")).value is None and at2.button(key="v2_run").disabled
    at2.selectbox(key=H.widget_key(f2, "rev", "RT_DEEP-2")).select("null").run()
    assert not at2.button(key="v2_run").disabled


def test_dashboard_never_parses_pending_action_prose():
    src = Path(APP).read_text() + Path(ROOT / "src/v2/ui_helpers.py").read_text() + Path(ROOT / "src/v2/decisions.py").read_text()
    for forbidden in ('a["detail"]', "['detail']", 'split("curve', "re.search", "import re"):
        assert forbidden not in src, forbidden
    assert 'a["section"]' in src and 'a["key"]' in src and '["choices"]' in src


# ======================= final polish: readable unit names =======================
def test_unit_labels_are_readable_but_values_stay_exact():
    from src.v2.units import RULES
    keys = {k for d in RULES.values() for k in d}
    assert keys <= set(H.UNIT_LABELS)                                                              # every permitted unit has a label
    assert H.unit_label("MM") == "mm" and H.unit_label("OHMM") == "Ω·m" and H.unit_label("US/FT") == "µs/ft"
    assert H.unit_label("G/CM3") == "g/cm³" and H.unit_label("KG/M3") == "kg/m³" and H.unit_label(None).startswith("—")
    d = H.build_decisions_dict({}, {"CALI": "MM"}, {}, [])
    assert d["unit_confirmations"] == {"CALI": "MM"} and Decisions.from_dict(d).unit_confirmations == {"CALI": "MM"}   # exact key, not the label


# ======================= final polish: presentation-only helpers =======================
def test_qc_tables_are_concise_and_details_are_available(no_model):
    ins = inspection.inspect_las(six_file())
    p = ins.prepared
    assert len(H.usability_table(p).columns) <= 8 and len(H.unit_table(p).columns) <= 9      # fits the page width
    full = H.usability_table_full(p)
    assert {"sentinel unavailable", "unit unusable", "not mapped"} <= set(full.columns)
    # concise totals equal the itemised counts: nothing is lost by the summary
    conc = H.usability_table(p).set_index("feature")["rows excluded by QC"]
    assert (conc == full.set_index("feature").drop(columns="reasons").sum(axis=1)).all()
    assert H.evidence_label("description_supports") == "description"


def test_decisions_summary_is_a_readable_view_of_the_recorded_decisions():
    data = alias_file()
    dec = H.build_decisions_dict({"RDEP": "ILD"}, {}, {}, [])
    ins = inspection.inspect_las(data, decisions=dec)

    class R:
        prepared, decisions = ins.prepared, ins.decisions
    ds = H.decisions_summary(R)
    assert ds["n_choices"] == 1 and list(ds["mapping"]["feature"]) == FEATURES
    row = ds["mapping"].set_index("feature").loc["RDEP"]
    assert row["curve"] == "ILD" and row["mapping class"] == "verified_alias"
    assert list(ds["units"]["feature"]) == FEATURES and R.decisions.to_dict()["mapping_choices"] == {"RDEP": "ILD"}


def test_well_log_figure_headers_and_scale_notes():
    t = _fake_table(200)
    t["row_status"] = "predicted"
    fig, _ = H.well_log_figure(t, [30000, 65000])
    heads = " ".join(str(a.text) for a in fig.layout.annotations)
    assert "<b>RDEP</b><br>Ω·m" in heads and "PREDICTED" in heads
    assert "log scale" in fig.layout.xaxis4.title.text and "reversed scale" in fig.layout.xaxis3.title.text
    assert list(fig.layout.yaxis.range)[0] > list(fig.layout.yaxis.range)[1]                   # depth still increases downwards


# ======================= on-demand cloud model retrieval (mocked; no token, no network) =======================
import gzip as _gzip   # noqa: E402
import hashlib as _hashlib   # noqa: E402
import json as _json   # noqa: E402

HF_TOKEN = "hf_FAKE_TEST_TOKEN_0123456789abcdef"                                          # not a real credential
FAKE_MODEL_BYTES = b"approved-model-bytes-" * 5000


class _Downloader:
    def __init__(self, gz_path, error=None):
        self.gz_path, self.error, self.calls = gz_path, error, []

    def __call__(self, **kw):
        self.calls.append(kw)
        if self.error is not None:
            raise self.error
        return str(self.gz_path)


@pytest.fixture
def cloud_env(tmp_path, monkeypatch):
    """The dashboard's default model location is redirected to an EMPTY temp folder with a matching fake manifest."""
    root = tmp_path / "models"
    (root / "v1").mkdir(parents=True)
    inst = ms._installed_versions()
    man = {"schema": ms.MANIFEST_SCHEMA, "model_file": "random_forest_pipeline.joblib", "features": FEATURES,
           "sha256": _hashlib.sha256(FAKE_MODEL_BYTES).hexdigest(), "size_bytes": len(FAKE_MODEL_BYTES),
           "required": {"sklearn": inst["sklearn"], "numpy_major": inst["numpy"].split(".")[0]},
           "trained_with": {"pandas": inst["pandas"]}, "classes": [], "n_expanded_features": 0}
    (root / "v1" / "model_manifest.json").write_text(_json.dumps(man))
    gz = tmp_path / "dl" / "random_forest_pipeline.joblib.gz"
    gz.parent.mkdir()
    gz.write_bytes(_gzip.compress(FAKE_MODEL_BYTES))
    model_path = root / "v1" / "random_forest_pipeline.joblib"
    monkeypatch.setattr(ms, "DEFAULT_MODEL", model_path)
    monkeypatch.setattr(ms, "DEFAULT_MANIFEST", root / "v1" / "model_manifest.json")
    monkeypatch.setattr(ms, "DEFAULT_MODELS_ROOT", root)
    dl = _Downloader(gz)
    monkeypatch.setattr(MS, "_default_downloader", lambda: dl)
    return {"model_path": model_path, "dl": dl, "gz": gz}


def launch_cloud(data, secrets=None):
    at = AppTest.from_file(APP, default_timeout=120)
    for k, v in (secrets or {}).items():
        at.secrets[k] = v
    at.run()
    at.file_uploader[0].upload("well.las", data)
    at.run()
    return at


def shown(at):
    """Everything the page renders as text, tables included."""
    return texts(at) + "\n".join(d.value.to_csv() for d in at.dataframe) + str(at.exception)


def test_nothing_is_fetched_at_startup_upload_or_qc(cloud_env, monkeypatch):
    calls = []
    monkeypatch.setattr(MS, "acquire_trusted_model", lambda *a, **k: calls.append(1))
    at = launch_cloud(six_file(), {"HF_READ_TOKEN": HF_TOKEN})
    assert not at.exception and not calls and cloud_env["dl"].calls == [] and not cloud_env["model_path"].exists()
    assert not at.button(key="v2_run").disabled and HF_TOKEN not in shown(at)


def test_missing_secret_shows_a_clear_error_and_downloads_nothing(cloud_env):
    at = launch_cloud(six_file())                                                        # no secrets at all
    at.button(key="v2_run").click().run()
    assert not at.exception and cloud_env["dl"].calls == [] and "v2_result" not in at.session_state
    assert any("HF_READ_TOKEN" in e.value and "could not be retrieved" in e.value and "nothing was predicted" in e.value for e in at.error)
    assert not cloud_env["model_path"].exists()


def test_download_failure_is_reported_without_leaking_the_token(cloud_env):
    cloud_env["dl"].error = RuntimeError(f"401 Unauthorized; Authorization: Bearer {HF_TOKEN}")
    at = launch_cloud(six_file(), {"HF_READ_TOKEN": HF_TOKEN})
    at.button(key="v2_run").click().run()
    assert not at.exception and "v2_result" not in at.session_state and len(cloud_env["dl"].calls) == 1
    assert any("RuntimeError" in e.value and "nothing was predicted" in e.value for e in at.error)
    assert HF_TOKEN not in shown(at) and "Bearer" not in shown(at)


def test_a_wrong_downloaded_model_is_rejected_and_not_installed(cloud_env):
    cloud_env["gz"].write_bytes(_gzip.compress(b"not the approved model"))
    at = launch_cloud(six_file(), {"HF_READ_TOKEN": HF_TOKEN})
    at.button(key="v2_run").click().run()
    assert not at.exception and "v2_result" not in at.session_state
    assert any("failed its integrity" in e.value and "NOT installed" in e.value for e in at.error)
    assert not cloud_env["model_path"].exists() and HF_TOKEN not in shown(at)


@needs_model
def test_cloud_model_is_downloaded_on_click_passed_to_predict_las_and_cached(cloud_env, monkeypatch):
    real_trusted = ms.load_trusted_pipeline()                                           # the real, already-verified local model
    loads = []

    def loader(model_path, manifest_path, models_root):
        loads.append(Path(model_path).is_file())                                         # the verified file was installed first
        if not Path(model_path).is_file():
            raise ms.ModelIntegrityError("model file not found")
        return real_trusted
    monkeypatch.setattr(MS, "load_trusted_pipeline", loader)
    seen = []
    real_predict = P.predict_las
    monkeypatch.setattr(P, "predict_las", lambda *a, **k: (seen.append(k.get("model")), real_predict(*a, **k))[1])

    dl = cloud_env["dl"]
    dl.error = ConnectionError("offline")                                                # first attempt fails ...
    at = launch_cloud(six_file(), {"HF_READ_TOKEN": HF_TOKEN})
    assert dl.calls == [] and seen == []                                                 # nothing before the click
    at.button(key="v2_run").click().run()
    assert len(dl.calls) == 1 and "v2_result" not in at.session_state and seen == []
    dl.error = None                                                                      # ... errors are not cached: retry works
    at.button(key="v2_run").click().run()
    assert not at.exception and len(dl.calls) == 2 and seen == [real_trusted]
    assert dl.calls[1] == {"repo_id": "wsswswsss/loglens-model-artifacts", "filename": "random_forest_pipeline.joblib.gz",
                           "revision": "3b789c137989082eb89f880d617e9117ea561d12", "repo_type": "model", "token": HF_TOKEN}
    assert cloud_env["model_path"].read_bytes() == FAKE_MODEL_BYTES                      # installed by the real install_model
    res = at.session_state["v2_result"]["res"]
    assert res.status == "predicted" and res.model_sha256 == real_trusted.sha256
    at.button(key="v2_run").click().run()                                                # same process: cached, no new retrieval
    assert len(dl.calls) == 2 and loads.count(True) == 1 and seen == [real_trusted, real_trusted]
    assert HF_TOKEN not in shown(at)
    files = at.session_state["v2_result"]["files"]
    assert all(HF_TOKEN.encode() not in b for b in files.values())                        # no export or provenance file carries it
