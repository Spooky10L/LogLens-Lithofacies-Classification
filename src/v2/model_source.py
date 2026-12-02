"""On-demand retrieval of the frozen v1 model from a PRIVATE Hugging Face repository (used by the Streamlit dashboard).

Plain-language safety story
---------------------------
* A valid model that is already installed locally is always preferred: no token is read and nothing is downloaded.
* Otherwise the read-only token is taken from the Streamlit secret `HF_READ_TOKEN`; if it is missing we stop with a clear
  message. The token is passed only to `hf_hub_download`; it is never printed, logged, stored or put in an error message.
* The download is pinned to one exact repository revision (a commit hash), never to `main` or any moving branch.
* The downloaded `.gz` is handed to the EXISTING `model_store.install_model`, which streams the decompression, checks the
  decompressed size and SHA-256 against the committed manifest, and installs atomically only a verified file. There is no
  second checksum mechanism here.
* The result is loaded through the EXISTING `model_store.load_trusted_pipeline`, which re-verifies the hash before unpickling.
* This module contains no modelling, QC, mapping or unit logic. It only decides WHERE the approved bytes come from.
"""
from __future__ import annotations

import errno
import gzip
import json
import zlib
from pathlib import Path
from typing import Callable, Mapping

from . import model_store
from .model_store import (ModelCompatibilityError, ModelContentMismatchError, ModelIntegrityError, ModelStoreError,
                          TrustedModel, install_model, load_trusted_pipeline)

HF_REPO_ID = "wsswswsss/loglens-model-artifacts"
HF_FILENAME = "random_forest_pipeline.joblib.gz"
HF_REVISION = "3b789c137989082eb89f880d617e9117ea561d12"       # exact commit; NOT a branch name
HF_SECRET_KEY = "HF_READ_TOKEN"
HF_REPO_TYPE = "model"


class ModelRetrievalError(ModelStoreError):
    """The approved model could not be obtained from the cloud repository. Nothing was installed or loaded.

    Messages never contain the token or the raw text of the underlying exception (which could echo request details).
    """


def _read_token(secrets: Mapping | None, local_problem: str = "") -> str:
    try:
        token = secrets[HF_SECRET_KEY] if secrets is not None else None
    except Exception:                                  # missing key, or no secrets file at all (Streamlit raises its own errors)
        token = None
    if not isinstance(token, str) or not token.strip():
        raise ModelRetrievalError(
            f"The frozen model is not installed on this server and the cloud model cannot be retrieved: the secret "
            f"{HF_SECRET_KEY} is not set. Add a read-only Hugging Face token under that name "
            "in the app's secrets, or install the model locally with `python -m src.v2.model_store --install <SOURCE>`."
            + (f" The locally installed model file was rejected by its integrity checks: {local_problem}" if local_problem else ""))
    return token.strip()


def _preflight(model_path: Path, manifest_path: Path, models_root: Path) -> None:
    """Fail fast, BEFORE any secret is read or ~186 MB is downloaded, on problems that the pinned artifact cannot cure.

    A fresh copy of the same approved file cannot fix: a model path outside the trusted folder, a missing or mismatched
    manifest, or a scikit-learn / numpy that the model refuses to run on. (`install_model` and `load_trusted_pipeline`
    remain the authorities and re-check everything; this only avoids a pointless download.)
    """
    if not model_store._inside(model_path, models_root):
        raise ModelIntegrityError(f"{model_path.name} would be outside the trusted models folder")
    if not manifest_path.is_file():
        raise ModelIntegrityError(f"manifest not found: {manifest_path.name}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != model_store.MANIFEST_SCHEMA or manifest.get("model_file") != model_path.name:
        raise ModelCompatibilityError("manifest does not describe this model file; downloading the model cannot fix this")
    installed, required = model_store._installed_versions(), manifest.get("required", {})
    if installed["sklearn"] != required.get("sklearn"):
        raise ModelCompatibilityError(
            f"scikit-learn {installed['sklearn']} installed; model needs exactly {required.get('sklearn')} "
            "(pickles are not portable across versions); the model was not downloaded")
    if installed["numpy"].split(".")[0] != required.get("numpy_major"):
        raise ModelCompatibilityError(
            f"numpy {installed['numpy']} installed; model needs numpy {required.get('numpy_major')}.x; the model was not downloaded")


def _default_downloader() -> Callable:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ModelRetrievalError("The 'huggingface_hub' package is not installed, so the cloud model cannot be retrieved "
                                  "(pip install -r requirements.txt).") from None
    return hf_hub_download


def acquire_trusted_model(secrets: Mapping | None, *, model_path: Path | None = None, manifest_path: Path | None = None,
                          models_root: Path | None = None, downloader: Callable | None = None) -> TrustedModel:
    """Return a verified `TrustedModel`, downloading the approved artifact from the private repository only if needed."""
    model_path = Path(model_path or model_store.DEFAULT_MODEL)
    manifest_path = Path(manifest_path or model_store.DEFAULT_MANIFEST)
    models_root = Path(models_root or model_store.DEFAULT_MODELS_ROOT)
    paths = dict(model_path=model_path, manifest_path=manifest_path, models_root=models_root)

    # 1. an already-installed, valid local model wins (no secret read, no network)
    existing, local_problem = model_path.is_file(), ""
    if existing:
        try:
            return load_trusted_pipeline(**paths)
        except ModelContentMismatchError as exc:
            local_problem = str(exc)
            # ONLY a local file whose size/SHA-256 differs from the manifest is replaced below, and only by a VERIFIED download.
        # Every other failure is deterministic for the same pinned artifact, so it is re-raised unchanged with no download:
        #   ModelIntegrityError (path outside the models folder, missing or mismatched manifest) and
        #   ModelCompatibilityError (wrong scikit-learn / numpy, unsupported manifest, structure differs from the manifest).
    _preflight(model_path, manifest_path, models_root)

    # 2. cloud retrieval (pinned revision, read-only token)
    token = _read_token(secrets, local_problem)
    download = downloader or _default_downloader()
    try:
        downloaded = download(repo_id=HF_REPO_ID, filename=HF_FILENAME, revision=HF_REVISION, repo_type=HF_REPO_TYPE, token=token)
    except ModelRetrievalError:
        raise
    except Exception as exc:                           # network, authorisation, missing file ...: report the TYPE only
        raise ModelRetrievalError(
            f"The approved model could not be downloaded from the private Hugging Face repository ({type(exc).__name__}). "
            "Check that the app secret HF_READ_TOKEN is a valid read token with access to the repository and that the "
            "service is reachable; nothing was installed or loaded.") from None
    downloaded = str(downloaded)
    if not downloaded.lower().endswith(".gz"):
        raise ModelRetrievalError("The downloaded artifact is not the expected .gz file; nothing was installed or loaded.")

    # 3. the existing integrity check decides whether the bytes are installed (size + SHA-256 of the DECOMPRESSED model)
    try:
        install_model(downloaded, force=existing, **paths)
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:   # truncated / not-gzip download: rejected, nothing installed
        raise ModelIntegrityError(f"The downloaded artifact could not be read as a valid .gz file ({type(exc).__name__}); "
                                  "NOT installed") from None
    except OSError as exc:                              # permission, disk full, ...: a local filesystem problem, not a bad download
        reason = errno.errorcode.get(exc.errno, "no errno") if exc.errno else "no errno"
        raise ModelStoreError(f"The downloaded model could not be written to the models folder ({type(exc).__name__}, {reason}): "
                              "check the folder's permissions and free disk space and try again. NOT installed; "
                              "the temporary file was removed.") from None
    return load_trusted_pipeline(**paths)
