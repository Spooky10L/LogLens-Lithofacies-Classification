"""Model acquisition: hash-verified install (never unpickles) and the inspection-only survey tool."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from las_builder import build_las

from src.force_v1 import FEATURES
from src.v2 import model_store as ms
from src.v2 import survey

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = b"this is deliberately NOT a pickle: install must treat the model as opaque bytes" * 500


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "models"
    (root / "v1").mkdir(parents=True)
    man = root / "v1" / "model_manifest.json"
    man.write_text(json.dumps({"schema": 1, "model_file": "random_forest_pipeline.joblib", "sha256": hashlib.sha256(PAYLOAD).hexdigest(),
                               "size_bytes": len(PAYLOAD)}))
    return root, root / "v1" / "random_forest_pipeline.joblib", man


def install(src, store, **kw):
    root, mp, man = store
    return ms.install_model(src, model_path=mp, manifest_path=man, models_root=root, **kw)


def leftovers(root):
    return [p.name for p in (root / "v1").iterdir() if p.name.startswith(".model-partial")]


def test_install_from_local_file_verifies_hash_and_places_the_exact_bytes(store, tmp_path):
    src = tmp_path / "download.bin"; src.write_bytes(PAYLOAD)
    info = install(str(src), store)
    assert info["status"] == "installed_verified" and store[1].read_bytes() == PAYLOAD and leftovers(store[0]) == []
    assert src.read_bytes() == PAYLOAD                                                          # the source is never modified


def test_a_file_that_does_not_match_is_refused_and_nothing_is_installed(store, tmp_path):
    bad = bytearray(PAYLOAD); bad[100] ^= 0xFF
    src = tmp_path / "tampered.bin"; src.write_bytes(bytes(bad))
    with pytest.raises(ms.ModelIntegrityError, match="does not match the approved model"):
        install(str(src), store)
    assert not store[1].exists() and leftovers(store[0]) == []
    short = tmp_path / "short.bin"; short.write_bytes(PAYLOAD[:-1])
    with pytest.raises(ms.ModelIntegrityError):
        install(str(short), store)
    assert not store[1].exists() and leftovers(store[0]) == []


def test_install_never_unpickles_the_file(store, tmp_path, monkeypatch):
    import joblib, pickle
    monkeypatch.setattr(joblib, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unpickled")))
    monkeypatch.setattr(pickle, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unpickled")))
    src = tmp_path / "m.bin"; src.write_bytes(PAYLOAD)
    assert install(str(src), store)["status"] == "installed_verified"                          # payload is not even a valid pickle


def test_existing_identical_model_is_left_untouched(store, tmp_path):
    src = tmp_path / "m.bin"; src.write_bytes(PAYLOAD)
    install(str(src), store)
    before = store[1].stat().st_mtime_ns
    assert install(str(src), store)["status"] == "already_installed_verified" and store[1].stat().st_mtime_ns == before


def test_a_different_existing_file_is_not_replaced_without_force(store, tmp_path):
    store[1].write_bytes(b"something else")
    src = tmp_path / "m.bin"; src.write_bytes(PAYLOAD)
    with pytest.raises(ms.ModelIntegrityError, match="refusing to replace"):
        install(str(src), store)
    assert store[1].read_bytes() == b"something else"
    assert install(str(src), store, force=True)["status"] == "installed_verified" and store[1].read_bytes() == PAYLOAD


def test_force_does_not_destroy_the_old_file_if_the_new_one_fails_verification(store, tmp_path):
    store[1].write_bytes(b"old file")
    bad = tmp_path / "bad.bin"; bad.write_bytes(b"wrong")
    with pytest.raises(ms.ModelIntegrityError):
        install(str(bad), store, force=True)
    assert store[1].read_bytes() == b"old file" and leftovers(store[0]) == []


def test_only_https_urls_or_local_files_are_accepted(store, tmp_path):
    for bad in ("http://example.org/m.joblib", "ftp://example.org/m", "file:///tmp/m"):
        with pytest.raises(ValueError, match="only https"):
            install(bad, store)
    with pytest.raises(FileNotFoundError):
        install(str(tmp_path / "missing.bin"), store)
    with pytest.raises(FileNotFoundError):
        install(str(tmp_path), store)                                                           # a folder is not a file
    assert not store[1].exists()


def test_https_download_is_verified_before_installation(store):
    seen = {}
    def opener(req, timeout=None):
        seen["url"], seen["ua"] = req.full_url, req.get_header("User-agent")
        return io.BytesIO(PAYLOAD)
    assert install("https://example.org/releases/random_forest_pipeline.joblib", store, opener=opener)["status"] == "installed_verified"
    assert seen["url"].startswith("https://") and seen["ua"] == "loglens-model-installer"        # generic client name, no personal details
    store[1].unlink()
    with pytest.raises(ms.ModelIntegrityError):
        install("https://example.org/x.joblib", store, opener=lambda req, timeout=None: io.BytesIO(b"nope"))
    assert not store[1].exists() and leftovers(store[0]) == []


def test_gzip_asset_is_decompressed_and_hashed_on_the_decompressed_bytes(store, tmp_path):
    gz = tmp_path / "model.joblib.gz"; gz.write_bytes(gzip.compress(PAYLOAD))
    assert install(str(gz), store)["status"] == "installed_verified" and store[1].read_bytes() == PAYLOAD
    store[1].unlink()
    gz.write_bytes(gzip.compress(PAYLOAD[:-5]))
    with pytest.raises(ms.ModelIntegrityError):
        install(str(gz), store)
    assert not store[1].exists()


def test_install_refuses_paths_outside_the_models_folder_and_foreign_manifests(store, tmp_path):
    root, mp, man = store
    with pytest.raises(ms.ModelIntegrityError, match="outside the trusted models folder"):
        ms.install_model(str(tmp_path / "x"), model_path=tmp_path / "elsewhere.joblib", manifest_path=man, models_root=root)
    m = json.loads(man.read_text()); m["model_file"] = "other.joblib"; man.write_text(json.dumps(m))
    src = tmp_path / "m.bin"; src.write_bytes(PAYLOAD)
    with pytest.raises(ms.ModelCompatibilityError):
        install(str(src), store)


def test_missing_model_message_explains_how_to_obtain_it_without_exposing_paths(tmp_path):
    root = tmp_path / "models"; (root / "v1").mkdir(parents=True)
    man = root / "v1" / "model_manifest.json"; man.write_text(json.dumps({"schema": 1, "model_file": "random_forest_pipeline.joblib",
                                                                          "features": FEATURES, "sha256": "0" * 64, "size_bytes": 1}))
    with pytest.raises(ms.ModelIntegrityError) as e:
        ms.load_trusted_pipeline(root / "v1" / "random_forest_pipeline.joblib", man, models_root=root)
    msg = str(e.value)
    assert "--install" in msg and "INSTALL_AND_MODEL" in msg and "Inspection and QC work without it" in msg and str(tmp_path) not in msg


def test_cli_install_option_calls_the_verified_installer(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(ms, "install_model", lambda src, force=False: calls.append((src, force)) or {"status": "installed_verified", "sha256": "ab", "size_bytes": 1})
    ms.main(["--install", "https://example.org/m.joblib", "--force"])
    assert calls == [("https://example.org/m.joblib", True)] and "now run --verify" in capsys.readouterr().out


@pytest.mark.skipif(not (ms.DEFAULT_MODEL.exists() and ms.DEFAULT_MANIFEST.exists()), reason="frozen model not present")
def test_installing_the_real_model_over_itself_changes_nothing():
    before = ms.DEFAULT_MODEL.stat()
    assert ms.install_model(str(ms.DEFAULT_MODEL))["status"] == "already_installed_verified"
    after = ms.DEFAULT_MODEL.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    assert ms.sha256_file(ms.DEFAULT_MODEL) == json.loads(ms.DEFAULT_MANIFEST.read_text())["sha256"]


# ---------------- inspection-only survey tool ----------------
def _las(tmp, name, drop=()):
    r = np.random.RandomState(1)
    n = 40
    base = {"GR": ("gAPI", 50 + r.rand(n)), "RHOB": ("g/cm3", 2.3 + 0.1 * r.rand(n)), "NPHI": ("v/v", 0.2 + 0.1 * r.rand(n)),
            "RDEP": ("ohm.m", 1 + r.rand(n)), "DTC": ("us/ft", 90 + r.rand(n)), "CALI": ("in", 8 + r.rand(n))}
    cur = [(k, u, f"{k} curve", v) for k, (u, v) in base.items() if k not in drop]
    (tmp / name).write_text(build_las(1000 + np.arange(n) * 0.5, cur))


def test_survey_summarises_a_folder_without_loading_the_model(tmp_path, monkeypatch):
    from src.v2 import model_store, predict
    monkeypatch.setattr(model_store, "load_trusted_pipeline", lambda *a, **k: (_ for _ in ()).throw(AssertionError("model loaded")))
    monkeypatch.setattr(predict, "load_trusted_pipeline", lambda *a, **k: (_ for _ in ()).throw(AssertionError("model loaded")))
    _las(tmp_path, "a.las"); _las(tmp_path, "b.las", drop=("NPHI", "CALI", "DTC")); (tmp_path / "junk.las").write_text("not a las")
    res = survey.run(tmp_path)
    g = res["aggregate"]
    assert g["n_files"] == 3 and g["n_parsed"] == 2 and g["n_failed"] == 1 and g["status"] == {"ready": 1, "skipped": 1}
    assert g["can_predict_now"] == 1 and g["all_rows_preserved"] and g["all_reconciled"]
    assert [r["file"] for r in res["files"]] == ["a.las", "b.las", "junk.las"]
    blob = json.dumps(res)
    assert "1000.0" not in blob and str(tmp_path) not in blob                                    # no log values, no local paths
    assert len(survey.run(tmp_path, limit=1, seed=3)["files"]) == 1
    out = tmp_path / "s.json"
    survey.main([str(tmp_path), "--out", str(out)])
    assert json.loads(out.read_text())["aggregate"]["n_files"] == 3
