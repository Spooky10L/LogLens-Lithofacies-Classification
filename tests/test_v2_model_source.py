"""On-demand model retrieval (src/v2/model_source.py). No real token and no network: the Hugging Face download is always a mock.

The REAL model_store.install_model integrity check is used everywhere (a tiny fake artifact + a matching fake manifest), so these
tests prove that the cloud path inherits the existing verification instead of re-implementing it.
"""
import errno
import gzip
import hashlib
import json
import os
import re
from pathlib import Path

import pytest
from las_builder import build_las  # noqa: F401  (keeps the tests directory on sys.path like the other v2 tests)

from src.force_v1 import FEATURES
from src.v2 import model_source as MS
from src.v2 import model_store as ms

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "hf_FAKE_TEST_TOKEN_0123456789abcdef"            # not a real credential
PAYLOAD = b"approved-model-bytes-" * 5000                 # stands in for the decompressed model (opaque bytes, never unpickled here)


# ------------------------------------------------------------------ fixtures
def _manifest(payload: bytes) -> dict:
    inst = ms._installed_versions()
    return {"schema": ms.MANIFEST_SCHEMA, "model_file": "random_forest_pipeline.joblib", "features": FEATURES,
            "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload),
            "required": {"sklearn": inst["sklearn"], "numpy_major": inst["numpy"].split(".")[0]},
            "trained_with": {"pandas": inst["pandas"]}, "classes": [], "n_expanded_features": 0}


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "models"
    (root / "v1").mkdir(parents=True)
    manifest = root / "v1" / "model_manifest.json"
    manifest.write_text(json.dumps(_manifest(PAYLOAD)))
    return {"model_path": root / "v1" / "random_forest_pipeline.joblib", "manifest_path": manifest, "models_root": root,
            "dl": tmp_path / "dl"}


def _gz(env, payload: bytes = PAYLOAD) -> Path:
    env["dl"].mkdir(exist_ok=True)
    p = env["dl"] / "random_forest_pipeline.joblib.gz"
    p.write_bytes(gzip.compress(payload))
    return p


class FakeDownloader:
    def __init__(self, path=None, error=None):
        self.path, self.error, self.calls = path, error, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return str(self.path)


def _paths(env):
    return {k: env[k] for k in ("model_path", "manifest_path", "models_root")}


@pytest.fixture
def stub_loader(monkeypatch):
    """Replace ONLY the unpickling step of the loader (the fake artifact is not a pickle); records what file it was asked to load."""
    seen = []

    def loader(model_path, manifest_path, models_root):
        seen.append(Path(model_path))
        manifest = json.loads(Path(manifest_path).read_text())
        digest = ms.sha256_file(model_path)                 # same size/hash gate as the real loader, minus the unpickling
        if Path(model_path).stat().st_size != manifest["size_bytes"] or digest != manifest["sha256"]:
            raise ms.ModelContentMismatchError("size/SHA-256 mismatch")
        return ms.TrustedModel(pipeline=object(), manifest=manifest, sha256=digest)
    monkeypatch.setattr(MS, "load_trusted_pipeline", loader)
    return seen


# ------------------------------------------------------------------ 1. local model first
def test_existing_valid_local_model_is_used_without_any_download(env, monkeypatch):
    env["model_path"].write_bytes(PAYLOAD)
    loaded = []
    monkeypatch.setattr(MS, "load_trusted_pipeline", lambda **k: (loaded.append(k), "TRUSTED")[1])
    dl = FakeDownloader(error=AssertionError("network must not be used"))
    out = MS.acquire_trusted_model({}, downloader=dl, **_paths(env))           # no secret needed either
    assert out == "TRUSTED" and dl.calls == [] and len(loaded) == 1


def test_default_downloader_is_never_even_imported_when_the_local_model_is_valid(env, monkeypatch):
    env["model_path"].write_bytes(PAYLOAD)
    monkeypatch.setattr(MS, "load_trusted_pipeline", lambda **k: "TRUSTED")
    monkeypatch.setattr(MS, "_default_downloader", lambda: (_ for _ in ()).throw(AssertionError("must not be reached")))
    assert MS.acquire_trusted_model(None, **_paths(env)) == "TRUSTED"


# ------------------------------------------------------------------ 2. download, verify, load
def test_missing_local_model_is_downloaded_verified_installed_and_loaded(env, stub_loader):
    dl = FakeDownloader(path=_gz(env))
    out = MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, **_paths(env))
    assert len(dl.calls) == 1
    assert env["model_path"].read_bytes() == PAYLOAD                            # decompressed, verified, installed
    assert stub_loader == [env["model_path"]] and out.sha256 == hashlib.sha256(PAYLOAD).hexdigest()
    assert not list(env["model_path"].parent.glob(".model-partial-*"))          # no temp leftovers


def test_a_real_secrets_like_mapping_is_accepted(env, stub_loader):
    class Secrets:                                                               # behaves like st.secrets (item access)
        def __getitem__(self, k): return {"HF_READ_TOKEN": TOKEN}[k]
    MS.acquire_trusted_model(Secrets(), downloader=FakeDownloader(path=_gz(env)), **_paths(env))
    assert env["model_path"].is_file()


# ------------------------------------------------------------------ 3. missing secret
@pytest.mark.parametrize("secrets", [{}, None, {"HF_READ_TOKEN": ""}, {"HF_READ_TOKEN": "   "}, {"HF_READ_TOKEN": 123}])
def test_missing_or_empty_secret_fails_clearly_and_downloads_nothing(env, secrets):
    dl = FakeDownloader(path=_gz(env))
    with pytest.raises(MS.ModelRetrievalError, match="HF_READ_TOKEN") as e:
        MS.acquire_trusted_model(secrets, downloader=dl, **_paths(env))
    assert isinstance(e.value, ms.ModelStoreError) and dl.calls == [] and not env["model_path"].exists()


def test_a_secrets_object_that_raises_is_reported_as_a_missing_secret(env):
    class Broken:
        def __getitem__(self, k): raise FileNotFoundError("no secrets.toml found")
    with pytest.raises(MS.ModelRetrievalError, match="HF_READ_TOKEN"):
        MS.acquire_trusted_model(Broken(), downloader=FakeDownloader(path=_gz(env)), **_paths(env))


# ------------------------------------------------------------------ 4. wrong / corrupted download rejected by the EXISTING check
def test_wrong_content_is_rejected_by_the_existing_integrity_check(env, stub_loader):
    dl = FakeDownloader(path=_gz(env, b"some other file entirely"))
    with pytest.raises(ms.ModelIntegrityError, match="NOT installed"):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, **_paths(env))
    assert not env["model_path"].exists() and stub_loader == []                  # nothing installed, nothing loaded
    assert not list(env["model_path"].parent.glob(".model-partial-*"))


def test_same_size_but_flipped_byte_is_rejected(env, stub_loader):
    bad = bytearray(PAYLOAD); bad[1000] ^= 0xFF
    with pytest.raises(ms.ModelIntegrityError, match="SHA-256"):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=FakeDownloader(path=_gz(env, bytes(bad))), **_paths(env))
    assert not env["model_path"].exists() and stub_loader == []


@pytest.mark.parametrize("make", ["truncated", "not_gzip"])
def test_truncated_or_non_gzip_download_is_rejected_cleanly(env, stub_loader, make):
    good = gzip.compress(PAYLOAD)
    p = _gz(env)
    p.write_bytes(good[: len(good) // 2] if make == "truncated" else b"this is not gzip data at all")
    with pytest.raises(ms.ModelIntegrityError, match="NOT installed"):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=FakeDownloader(path=p), **_paths(env))
    assert not env["model_path"].exists() and stub_loader == []
    assert not list(env["model_path"].parent.glob(".model-partial-*"))


def test_a_download_that_is_not_a_gz_file_is_refused_before_install(env, stub_loader):
    p = env["dl"] / "random_forest_pipeline.joblib"; env["dl"].mkdir(); p.write_bytes(PAYLOAD)
    with pytest.raises(MS.ModelRetrievalError, match="not the expected .gz"):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=FakeDownloader(path=p), **_paths(env))
    assert not env["model_path"].exists()


def test_a_corrupt_local_file_is_replaced_only_by_a_verified_download(env, stub_loader):
    env["model_path"].write_bytes(b"corrupt local copy")
    MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=FakeDownloader(path=_gz(env)), **_paths(env))
    assert env["model_path"].read_bytes() == PAYLOAD


def test_a_corrupt_local_file_is_kept_if_the_replacement_is_also_bad_or_unavailable(env, stub_loader):
    env["model_path"].write_bytes(b"corrupt local copy")
    with pytest.raises(ms.ModelIntegrityError):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=FakeDownloader(path=_gz(env, b"wrong")), **_paths(env))
    with pytest.raises(MS.ModelRetrievalError, match="integrity checks"):         # no secret: says why the local copy was rejected
        MS.acquire_trusted_model({}, downloader=FakeDownloader(), **_paths(env))
    assert env["model_path"].read_bytes() == b"corrupt local copy"               # untouched


def test_an_incompatible_local_model_is_not_papered_over_by_a_download(env, monkeypatch):
    env["model_path"].write_bytes(PAYLOAD)
    monkeypatch.setattr(MS, "load_trusted_pipeline", lambda **k: (_ for _ in ()).throw(ms.ModelCompatibilityError("scikit-learn 0.0")))
    dl = FakeDownloader(path=_gz(env))
    with pytest.raises(ms.ModelCompatibilityError):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, **_paths(env))
    assert dl.calls == []


# ------------------------------------------------------------------ 4b. error classification (gzip problem vs filesystem problem)
def _no_partials(env):
    return not list(env["model_path"].parent.glob(".model-partial-*"))


@pytest.mark.parametrize("make", ["invalid", "truncated"])
def test_invalid_or_truncated_gzip_is_classified_as_a_bad_download(env, stub_loader, make):
    good = gzip.compress(PAYLOAD)
    p = _gz(env)
    p.write_bytes(b"this is not gzip data at all" if make == "invalid" else good[: len(good) // 2])
    with pytest.raises(ms.ModelIntegrityError, match="valid .gz file") as e:
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=FakeDownloader(path=p), **_paths(env))
    assert TOKEN not in str(e.value) and not env["model_path"].exists() and _no_partials(env) and stub_loader == []


def test_permission_error_is_a_filesystem_problem_not_a_gzip_problem(env, stub_loader):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    dl = FakeDownloader(path=_gz(env))
    folder = env["model_path"].parent
    folder.chmod(0o555)                                          # read-only models folder: the temporary file cannot be created
    try:
        with pytest.raises(ms.ModelStoreError) as e:
            MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, **_paths(env))
    finally:
        folder.chmod(0o755)
    msg = str(e.value)
    assert not isinstance(e.value, ms.ModelIntegrityError)
    assert "PermissionError" in msg and "EACCES" in msg and "permissions" in msg and "NOT installed" in msg
    assert "valid .gz" not in msg and TOKEN not in msg and e.value.__cause__ is None
    assert not env["model_path"].exists() and _no_partials(env) and stub_loader == []


@pytest.mark.parametrize("code,name,exc_type", [(errno.EACCES, "EACCES", PermissionError), (errno.ENOSPC, "ENOSPC", OSError)])
def test_disk_full_and_access_errors_during_install_are_not_called_gzip_errors(env, stub_loader, monkeypatch, code, name, exc_type):
    def boom(fd):
        raise exc_type(code, os.strerror(code))
    monkeypatch.setattr(ms.os, "fsync", boom)                   # raised while the real install_model is writing its temporary file
    with pytest.raises(ms.ModelStoreError) as e:
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=FakeDownloader(path=_gz(env)), **_paths(env))
    msg = str(e.value)
    assert not isinstance(e.value, ms.ModelIntegrityError) and name in msg and "valid .gz" not in msg and "free disk space" in msg
    assert TOKEN not in msg and not env["model_path"].exists() and _no_partials(env) and stub_loader == []   # nothing partial remains


def test_successful_retry_after_a_failed_install_attempt(env, stub_loader, monkeypatch):
    dl = FakeDownloader(path=_gz(env))
    real_fsync = ms.os.fsync
    monkeypatch.setattr(ms.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")))
    with pytest.raises(ms.ModelStoreError, match="ENOSPC"):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, **_paths(env))
    assert not env["model_path"].exists() and _no_partials(env)
    monkeypatch.setattr(ms.os, "fsync", real_fsync)             # the problem is fixed
    out = MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, **_paths(env))
    assert isinstance(out, ms.TrustedModel) and env["model_path"].read_bytes() == PAYLOAD and len(dl.calls) == 2


def test_successful_retry_after_a_bad_gzip_download(env, stub_loader):
    bad = _gz(env); bad.write_bytes(b"garbage")
    with pytest.raises(ms.ModelIntegrityError):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=FakeDownloader(path=bad), **_paths(env))
    out = MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=FakeDownloader(path=_gz(env)), **_paths(env))
    assert isinstance(out, ms.TrustedModel) and env["model_path"].read_bytes() == PAYLOAD


# ------------------------------------------------------------------ 4c. no pointless 186 MB downloads for deterministic failures
def _edit_manifest(env, **changes):
    m = json.loads(env["manifest_path"].read_text()); m.update(changes); env["manifest_path"].write_text(json.dumps(m))


def test_local_hash_mismatch_is_repairable_so_it_downloads(env, stub_loader):
    env["model_path"].write_bytes(b"x" * len(PAYLOAD))             # same size, different bytes
    dl = FakeDownloader(path=_gz(env))
    MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, **_paths(env))
    assert len(dl.calls) == 1 and env["model_path"].read_bytes() == PAYLOAD


@pytest.mark.parametrize("have_local", [True, False])
@pytest.mark.parametrize("case", ["manifest_missing", "manifest_other_file", "bad_schema", "wrong_sklearn", "wrong_numpy"])
def test_deterministic_failures_never_download_or_read_the_secret(env, monkeypatch, case, have_local):
    if have_local:
        env["model_path"].write_bytes(PAYLOAD)
    if case == "manifest_missing":
        env["manifest_path"].unlink()
    elif case == "manifest_other_file":
        _edit_manifest(env, model_file="other.joblib")
    elif case == "bad_schema":
        _edit_manifest(env, schema=99)
    elif case == "wrong_sklearn":
        _edit_manifest(env, required={"sklearn": "0.0.1", "numpy_major": ms._installed_versions()["numpy"].split(".")[0]})
    else:
        _edit_manifest(env, required={"sklearn": ms._installed_versions()["sklearn"], "numpy_major": "0"})
    dl = FakeDownloader(error=AssertionError("must not download"))

    class NoSecret:
        def __getitem__(self, k):
            raise AssertionError("the secret must not be read")
    with pytest.raises(ms.ModelStoreError) as e:
        MS.acquire_trusted_model(NoSecret(), downloader=dl, **_paths(env))
    assert dl.calls == [] and not isinstance(e.value, MS.ModelRetrievalError)
    if have_local:
        assert env["model_path"].read_bytes() == PAYLOAD            # untouched


def test_model_path_outside_the_trusted_folder_does_not_download(env, tmp_path):
    dl = FakeDownloader(error=AssertionError("must not download"))
    with pytest.raises(ms.ModelIntegrityError, match="outside"):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, model_path=tmp_path / "elsewhere" / "random_forest_pipeline.joblib",
                                 manifest_path=env["manifest_path"], models_root=env["models_root"])
    assert dl.calls == []


def test_size_and_hash_mismatch_are_the_only_repairable_integrity_errors():
    assert issubclass(ms.ModelContentMismatchError, ms.ModelIntegrityError)      # existing handlers keep working
    assert not issubclass(ms.ModelCompatibilityError, ms.ModelContentMismatchError)


# ------------------------------------------------------------------ 5. download failure, no credential exposure
def test_download_failure_is_clear_and_never_exposes_the_token(env, capsys, caplog):
    dl = FakeDownloader(error=RuntimeError(f"401 Unauthorized for url https://huggingface.co/x with Authorization: Bearer {TOKEN}"))
    with pytest.raises(MS.ModelRetrievalError) as e:
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, **_paths(env))
    msg = str(e.value)
    assert "RuntimeError" in msg and "HF_READ_TOKEN" in msg and "nothing was installed" in msg
    assert TOKEN not in msg and "Bearer" not in msg
    assert e.value.__cause__ is None and e.value.__suppress_context__                 # the original exception is not chained
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err + caplog.text and not env["model_path"].exists()


def test_missing_huggingface_hub_package_is_a_clear_error(env, monkeypatch):
    import builtins
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__",
                        lambda name, *a, **k: (_ for _ in ()).throw(ImportError("no")) if name == "huggingface_hub" else real_import(name, *a, **k))
    with pytest.raises(MS.ModelRetrievalError, match="huggingface_hub"):
        MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, **_paths(env))


# ------------------------------------------------------------------ 6. pinned revision and filename
def test_exact_repository_filename_and_pinned_revision_are_passed(env, stub_loader):
    dl = FakeDownloader(path=_gz(env))
    MS.acquire_trusted_model({"HF_READ_TOKEN": TOKEN}, downloader=dl, **_paths(env))
    (call,) = dl.calls
    assert call == {"repo_id": "wsswswsss/loglens-model-artifacts", "filename": "random_forest_pipeline.joblib.gz",
                    "revision": "3b789c137989082eb89f880d617e9117ea561d12", "repo_type": "model", "token": TOKEN}
    assert re.fullmatch(r"[0-9a-f]{40}", call["revision"]) and call["revision"] not in ("main", "master", "HEAD")


def test_constants_match_the_approved_values_and_secret_name():
    assert (MS.HF_REPO_ID, MS.HF_FILENAME, MS.HF_REVISION, MS.HF_SECRET_KEY) == (
        "wsswswsss/loglens-model-artifacts", "random_forest_pipeline.joblib.gz", "3b789c137989082eb89f880d617e9117ea561d12", "HF_READ_TOKEN")


def test_the_real_download_function_accepts_exactly_the_keyword_arguments_we_pass():
    import inspect
    from huggingface_hub import hf_hub_download
    params = inspect.signature(hf_hub_download).parameters
    assert {"repo_id", "filename", "revision", "repo_type", "token"} <= set(params)
    assert MS._default_downloader() is hf_hub_download


# ------------------------------------------------------------------ static safety checks
def test_module_never_prints_or_logs_and_has_no_second_checksum():
    src = (ROOT / "src/v2/model_source.py").read_text()
    assert "print(" not in src and "logging" not in src and "st.write" not in src and "hashlib" not in src and "sha256_" not in src
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", src)                                 # no token-shaped literal


def test_secrets_file_is_git_ignored_and_no_token_shaped_string_in_tracked_sources():
    assert ".streamlit/secrets.toml" in (ROOT / ".gitignore").read_text().splitlines()
    for rel in ("app_v2.py", "src/v2/model_source.py", "requirements.txt"):
        assert not re.search(r"hf_[A-Za-z0-9]{30,}", (ROOT / rel).read_text()), rel
    assert re.search(r"^huggingface_hub==\d+\.\d+\.\d+$", (ROOT / "requirements.txt").read_text(), re.M)


def test_the_real_loader_raises_the_repairable_error_for_wrong_size_or_hash(env):
    env["model_path"].write_bytes(PAYLOAD[:-1])                                   # wrong size: rejected before any unpickling
    with pytest.raises(ms.ModelContentMismatchError, match="size"):
        ms.load_trusted_pipeline(**_paths(env))
    env["model_path"].write_bytes(b"y" * len(PAYLOAD))                            # right size, wrong hash: rejected before unpickling
    with pytest.raises(ms.ModelContentMismatchError, match="SHA-256 mismatch"):
        ms.load_trusted_pipeline(**_paths(env))
