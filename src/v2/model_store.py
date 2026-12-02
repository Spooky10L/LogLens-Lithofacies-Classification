"""Trusted loading of the frozen LogLens v1 model.

Why this module exists
----------------------
A .joblib file is a Python *pickle*. Loading one can run arbitrary code, so "load whatever
file the user gives me" is a security hole. Here the rule is:

    only a file whose SHA-256 matches the committed manifest is ever unpickled,
    and the loader has no way to accept uploaded bytes.

Order of checks (every check happens BEFORE or right AFTER unpickling, and any failure stops):
    1. path is inside the allowed models folder                       (ModelIntegrityError)
    2. file size and SHA-256 equal the manifest                       (ModelIntegrityError)
    3. installed scikit-learn / numpy are compatible with the manifest (ModelCompatibilityError)
    4. unpickle (same open file handle that was hashed)
    5. object is a Pipeline with the expected steps, feature order and classes
                                                                       (ModelCompatibilityError)

Create/refresh the manifest deliberately (this is the one place that trusts the local file):
    python -m src.v2.model_store --write-manifest

Obtain the approved model on a fresh machine (hash-checked, never unpickled during install):
    python -m src.v2.model_store --install <https-URL-or-local-path>[.gz]
    python -m src.v2.model_store --verify
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from ..force_v1 import FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_ROOT = PROJECT_ROOT / "models"
DEFAULT_MODEL = DEFAULT_MODELS_ROOT / "v1" / "random_forest_pipeline.joblib"
DEFAULT_MANIFEST = DEFAULT_MODELS_ROOT / "v1" / "model_manifest.json"
DEFAULT_METRICS = DEFAULT_MODELS_ROOT / "v1" / "metrics.json"
MANIFEST_SCHEMA = 1
_CHUNK = 8 * 1024 * 1024


class ModelStoreError(Exception):
    """Base class: the model was NOT loaded."""


class ModelIntegrityError(ModelStoreError):
    """File is missing, outside the allowed folder, or differs from the manifest."""


class ModelContentMismatchError(ModelIntegrityError):
    """The installed file's size or SHA-256 differs from the manifest. Unlike a wrong path or manifest, replacing the file
    with a verified copy CAN fix this (it is what `model_source` relies on to decide whether a re-download is worthwhile)."""


class ModelCompatibilityError(ModelStoreError):
    """File is the right one but this environment/structure cannot run it safely."""


@dataclass(frozen=True)
class TrustedModel:
    pipeline: object
    manifest: dict
    sha256: str
    warnings: tuple = field(default_factory=tuple)


# ---------------------------------------------------------------- helpers
def sha256_stream(fh) -> str:
    """Hash an open binary file in chunks (a 748 MB file is never held twice in memory)."""
    h = hashlib.sha256()
    for chunk in iter(lambda: fh.read(_CHUNK), b""):
        h.update(chunk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    with open(path, "rb") as fh:
        return sha256_stream(fh)


def _installed_versions() -> dict:
    import numpy
    import pandas
    import sklearn
    return {"sklearn": sklearn.__version__, "numpy": numpy.__version__, "pandas": pandas.__version__}


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _inspect_pipeline(pipe) -> dict:
    """Structural facts about a fitted pipeline; raises ModelCompatibilityError if it is not ours."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    if not isinstance(pipe, Pipeline):
        raise ModelCompatibilityError(f"expected sklearn Pipeline, got {type(pipe).__name__}")
    steps = list(pipe.named_steps)
    if steps != ["impute", "model"]:
        raise ModelCompatibilityError(f"unexpected pipeline steps {steps}; expected ['impute', 'model']")
    imp, rf = pipe.named_steps["impute"], pipe.named_steps["model"]
    if not isinstance(imp, SimpleImputer) or not isinstance(rf, RandomForestClassifier):
        raise ModelCompatibilityError("pipeline steps are not SimpleImputer + RandomForestClassifier")
    names = list(getattr(imp, "feature_names_in_", []))
    if names != FEATURES:
        raise ModelCompatibilityError(f"model feature order {names} != required {FEATURES}")
    return {"features": names, "classes": [int(c) for c in rf.classes_],
            "n_expanded_features": int(rf.n_features_in_)}


# ---------------------------------------------------------------- manifest (deliberate trust step)
def write_manifest(model_path: Path = DEFAULT_MODEL, manifest_path: Path = DEFAULT_MANIFEST,
                   metrics_path: Path = DEFAULT_METRICS) -> dict:
    """Record the identity of the local frozen model. Run once, review, commit the JSON.

    This unpickles the local file you produced yourself with src.force_v1, which is the one
    explicit act of trust. It refuses to run if the installed scikit-learn differs from the one
    that trained the model (the recorded `versions` in metrics.json).
    """
    import joblib

    trained = json.loads(Path(metrics_path).read_text())
    installed = _installed_versions()
    if trained["versions"]["sklearn"] != installed["sklearn"]:
        raise ModelCompatibilityError(
            f"trained with scikit-learn {trained['versions']['sklearn']} but {installed['sklearn']} is "
            "installed; refusing to certify the model in this environment")
    if trained["features"] != FEATURES:
        raise ModelCompatibilityError("metrics.json features differ from force_v1.FEATURES")
    model_path = Path(model_path)
    with open(model_path, "rb") as fh:
        digest = sha256_stream(fh)
        fh.seek(0)
        pipe = joblib.load(fh)
    facts = _inspect_pipeline(pipe)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "model_file": model_path.name,
        "sha256": digest,
        "size_bytes": model_path.stat().st_size,
        "trained_with": trained["versions"],
        "required": {"sklearn": trained["versions"]["sklearn"], "numpy_major": trained["versions"]["numpy"].split(".")[0]},
        **facts,
        "training_units": {"GR": "gAPI", "RHOB": "g/cm3", "NPHI": "v/v", "RDEP": "ohm.m",
                           "DTC": "us/ft", "CALI": "inch"},
        "notes": "Frozen LogLens v1.0 Random Forest. Distribute as a GitHub Release asset, never in Git. "
                 "Never load a model file that does not match this SHA-256.",
    }
    Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# ---------------------------------------------------------------- the trusted loader
def load_trusted_pipeline(model_path: Path = DEFAULT_MODEL, manifest_path: Path = DEFAULT_MANIFEST,
                          models_root: Path = DEFAULT_MODELS_ROOT) -> TrustedModel:
    import joblib

    model_path, manifest_path = Path(model_path), Path(manifest_path)
    if not _inside(model_path, models_root):
        raise ModelIntegrityError(f"{model_path} is outside the trusted models folder {models_root}")
    if not model_path.is_file():
        raise ModelIntegrityError(
            f"model file not found: {model_path.name}. Inspection and QC work without it, but prediction needs the approved model. "
            "Obtain it with `python -m src.v2.model_store --install <SOURCE>` (see docs/INSTALL_AND_MODEL.md); "
            "the file is checked against the committed SHA-256 before it is used")
    if not manifest_path.is_file():
        raise ModelIntegrityError(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ModelCompatibilityError(f"unsupported manifest schema {manifest.get('schema')}")
    if manifest.get("model_file") != model_path.name:
        raise ModelIntegrityError(f"manifest is for {manifest.get('model_file')}, not {model_path.name}")
    if manifest["features"] != FEATURES:
        raise ModelCompatibilityError("manifest feature order differs from force_v1.FEATURES")

    size = model_path.stat().st_size
    if size != manifest["size_bytes"]:
        raise ModelContentMismatchError(f"size {size} != manifest {manifest['size_bytes']}")

    installed = _installed_versions()
    warns = []
    if installed["sklearn"] != manifest["required"]["sklearn"]:
        raise ModelCompatibilityError(
            f"scikit-learn {installed['sklearn']} installed; model needs exactly "
            f"{manifest['required']['sklearn']} (pickles are not portable across versions)")
    if installed["numpy"].split(".")[0] != manifest["required"]["numpy_major"]:
        raise ModelCompatibilityError(f"numpy major {installed['numpy']} != required {manifest['required']['numpy_major']}.x")
    if installed["pandas"] != manifest["trained_with"]["pandas"]:
        warns.append(f"pandas {installed['pandas']} differs from training {manifest['trained_with']['pandas']}")

    with open(model_path, "rb") as fh:          # hash and unpickle the SAME open file
        digest = sha256_stream(fh)
        if digest != manifest["sha256"]:
            raise ModelContentMismatchError(f"SHA-256 mismatch: file {digest} != manifest {manifest['sha256']}; NOT loaded")
        fh.seek(0)
        pipe = joblib.load(fh)

    facts = _inspect_pipeline(pipe)
    if facts["classes"] != manifest["classes"] or facts["n_expanded_features"] != manifest["n_expanded_features"]:
        raise ModelCompatibilityError("loaded model classes/feature count differ from the manifest")
    return TrustedModel(pipeline=pipe, manifest=manifest, sha256=digest, warnings=tuple(warns))


# ---------------------------------------------------------------- obtaining the approved model on a fresh machine
def install_model(source: str, *, model_path: Path = DEFAULT_MODEL, manifest_path: Path = DEFAULT_MANIFEST,
                  models_root: Path = DEFAULT_MODELS_ROOT, force: bool = False, opener=None) -> dict:
    """Copy/download the approved model into place, but only if its SHA-256 and size match the committed manifest.

    Plain-language safety story
    ---------------------------
    * The bytes are streamed into a hidden temporary file next to the destination and hashed on the way.
    * Only if the hash AND size equal the manifest is the temporary file renamed to the real name. Otherwise it is
      deleted and nothing is installed.
    * Nothing is unpickled here: the file is treated as opaque bytes until `load_trusted_pipeline` has re-verified it.
    * Only https:// URLs or local files are accepted (no plain http, no ftp), and nothing is ever downloaded unless
      the person explicitly passes a source.
    * A `.gz` source is decompressed while streaming; the hash is computed on the DECOMPRESSED bytes, so a compressed
      release asset still yields exactly the approved file.
    """
    model_path, manifest_path = Path(model_path), Path(manifest_path)
    if not _inside(model_path, models_root):
        raise ModelIntegrityError(f"{model_path.name} would be outside the trusted models folder")
    if not manifest_path.is_file():
        raise ModelIntegrityError(f"manifest not found: {manifest_path.name}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("model_file") != model_path.name:
        raise ModelCompatibilityError("manifest does not describe this model file")
    want_sha, want_size = manifest["sha256"], manifest["size_bytes"]

    if model_path.exists():
        if sha256_file(model_path) == want_sha:
            return {"status": "already_installed_verified", "sha256": want_sha, "size_bytes": model_path.stat().st_size}
        if not force:
            raise ModelIntegrityError(f"a different file already exists at {model_path.name}; refusing to replace it "
                                      "(use --force to replace it after the new file has been verified)")
    src = str(source)
    if src.lower().startswith("https://"):
        req = urllib.request.Request(src, headers={"User-Agent": "loglens-model-installer"})
        stream = (opener or urllib.request.urlopen)(req, timeout=60)
    elif "://" in src:
        raise ValueError("only https:// URLs or local file paths are accepted")
    else:
        sp = Path(src)
        if not sp.is_file():
            raise FileNotFoundError(f"source is not a file: {sp.name}")
        stream = open(sp, "rb")
    if src.lower().split("?")[0].endswith(".gz"):
        stream = gzip.GzipFile(fileobj=stream)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".model-partial-", dir=model_path.parent)
    tmp = Path(tmp_name)
    h, n = hashlib.sha256(), 0
    try:
        with os.fdopen(fd, "wb") as out, stream:
            for chunk in iter(lambda: stream.read(_CHUNK), b""):
                h.update(chunk)
                n += len(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if h.hexdigest() != want_sha or n != want_size:
            raise ModelIntegrityError(f"downloaded/copied file does not match the approved model (SHA-256 {h.hexdigest()[:16]}... "
                                      f"size {n}, expected {want_sha[:16]}... size {want_size}); NOT installed")
        os.replace(tmp, model_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"status": "installed_verified", "sha256": want_sha, "size_bytes": n}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Trusted model manifest tools")
    ap.add_argument("--write-manifest", action="store_true", help="certify the local v1 model (reviewed, then committed)")
    ap.add_argument("--verify", action="store_true", help="verify the local model against the manifest and load it")
    ap.add_argument("--install", metavar="SOURCE", help="https URL or local path (optionally .gz) of the approved model; "
                                                        "installed only if its SHA-256 matches the manifest")
    ap.add_argument("--force", action="store_true", help="with --install: replace a different existing file (after verification)")
    a = ap.parse_args(argv)
    if a.install:
        info = install_model(a.install, force=a.force)
        print(f"{info['status']}: sha256 {info['sha256']} size {info['size_bytes']:,}; now run --verify")
        if not (a.verify or a.write_manifest):
            return
    if a.write_manifest:
        m = write_manifest()
        print("manifest written:", DEFAULT_MANIFEST, "\nsha256:", m["sha256"], "\nsize:", m["size_bytes"])
    if a.verify or not a.write_manifest:
        t = load_trusted_pipeline()
        print("OK: verified and loaded. sha256", t.sha256, "| warnings:", list(t.warnings) or "none")


if __name__ == "__main__":
    main()
