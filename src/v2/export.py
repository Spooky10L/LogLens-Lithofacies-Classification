"""Write run results to disk: complete-or-nothing, never silently overwriting, no absolute local paths.

How "atomic" works here (plain-language)
-----------------------------------------
Every file's content is first built in memory (so a rendering error cannot leave half a run behind). The files
are then written into a hidden temporary folder next to the destination, and that folder is renamed to the final
name in ONE step. A rename is atomic on the same disk: a reader sees either no folder or the complete folder, never
a half-written one. With --overwrite the old folder is moved aside first and restored if the swap fails.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..force_v1 import FEATURES
from .inspection import Inspection
from .predict import VOTE_SHARE_LABEL, PredictionResult

SCHEMA = 1
DISCLAIMER = ("Decision support only: a machine-learning lithofacies interpretation trained on the public FORCE 2020 (Norwegian Sea) "
              "benchmark. It does not replace petrophysical interpretation or geoscientist review.")
VOTE_SHARE_STATEMENT = (f"{VOTE_SHARE_LABEL}. The shares are the averaged votes of the Random Forest trees; they are not calibrated "
                        "probabilities and not confidence scores.")
RUN_FILES = ("predictions.csv", "qc_report.json", "run_report.md", "run_manifest.json")
INSPECTION_FILES = ("inspection_report.json", "inspection_report.md", "decisions_template.json")
MAX_LISTED_ROWS = 1000


# ------------------------------------------------------------------ helpers
def to_jsonable(o):
    """Recursively convert numpy/pandas objects to plain JSON types (NaN -> null, no absolute paths)."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in (sorted(o) if isinstance(o, set) else o)]
    if isinstance(o, pd.DataFrame):
        return to_jsonable(o.to_dict("records"))
    if isinstance(o, pd.Series):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, Path):
        return o.name
    if o is pd.NA or o is None:
        return None
    return o


def _dumps(obj) -> bytes:
    return (json.dumps(to_jsonable(obj), indent=2, allow_nan=False) + "\n").encode("utf-8")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_file(path: Path, data: bytes) -> None:
    with open(path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def publish_directory(out_dir: Path, files: dict[str, bytes], overwrite: bool = False) -> None:
    out_dir = Path(out_dir)
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"{out_dir.name} exists and is not a folder")
        if any(out_dir.iterdir()) and not overwrite:
            raise FileExistsError(f"output folder {out_dir.name!r} already contains files; refusing to overwrite (use overwrite=True / --overwrite)")
    parent = out_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.partial-", dir=parent))
    old = None
    try:
        um = os.umask(0); os.umask(um)
        os.chmod(tmp, 0o777 & ~um)                           # mkdtemp makes a private 0700 folder; use the normal permissions
        for name, data in files.items():
            _write_file(tmp / name, data)
        if out_dir.exists():
            old = parent / f".{out_dir.name}.old-{uuid.uuid4().hex[:8]}"
            os.replace(out_dir, old)
        os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        if old is not None and not out_dir.exists():
            os.replace(old, out_dir)                          # restore the previous results
            old = None
        raise
    finally:
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)


def _versions() -> dict:
    import joblib
    import lasio
    import sklearn
    return {"python": sys.version.split()[0], "platform": platform.system(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "lasio": lasio.__version__, "joblib": joblib.__version__}


# ------------------------------------------------------------------ QC report
def qc_document(prepared, decisions: dict, rows_note: bool = True) -> dict:
    qc = prepared.qc.to_dict()
    no_use = prepared.rows[prepared.rows["no_usable_measurements"]]
    listed = [{"original_row": int(r), "depth": float(d), "cell_status": prepared.cell_status.loc[i].to_dict()}
              for i, r, d in zip(no_use.index[:MAX_LISTED_ROWS], no_use["original_row"][:MAX_LISTED_ROWS], no_use["depth"][:MAX_LISTED_ROWS])]
    return {"schema": SCHEMA, "qc": qc,
            "mapping": prepared.mapping.metadata(), "unit_decisions": prepared.normalized.metadata(),
            "sentinels": prepared.screen.metadata(), "decisions_applied": decisions,
            "las": prepared.las.metadata(),
            "rows_with_no_usable_measurement": {"count": int(len(no_use)), "listed": listed,
                                                "truncated": bool(len(no_use) > MAX_LISTED_ROWS),
                                                "note": "per-row reasons for every row are in predictions.csv (unavailable_features)"}}


# ------------------------------------------------------------------ run export
def _run_report_md(res: PredictionResult, manifest: dict) -> str:
    p, q = res.prepared, res.prepared.qc
    fs = q.file_status
    L = [f"# LogLens v2 run report: {p.las.source_name}", "", f"> {DISCLAIMER}", "",
         f"- **File-level status:** {'READY - predictions generated' if res.status == 'predicted' else 'SKIPPED - no predictions'}"]
    if res.status != "predicted":
        L.append(f"- **Skip reason:** `{p.skip_reason_code}`: {p.skip_message}")
    L += [f"- Input file: `{p.las.source_name}` (SHA-256 `{p.las.sha256[:16]}...`), LAS {p.las.las_version}, "
          f"depth unit {p.las.depth_unit_raw or 'not declared'}",
          f"- Total depth rows: **{res.n_rows:,}**; predicted: **{res.n_predicted:,}**; unscored: **{res.n_unscored:,}**",
          f"- Usable features ({fs['n_usable_features']} of 6, provisional minimum {fs['min_usable_features_required']}): "
          f"{', '.join(fs['usable_features']) or 'none'}"]
    if res.status == "predicted":
        L.append(f"- Model: frozen LogLens v1 Random Forest, SHA-256 `{res.model_sha256[:16]}...` (verified before loading)")
    else:
        L.append("- Model: not loaded (file refused before inference)")
    L += ["", "## Features", "", "| Feature | Curve | Mapping class | Confirmation | Unit (as declared) | Unit status | Usable | Reason |",
          "|---|---|---|---|---|---|---|---|"]
    for r in p.feature_records:
        L.append(f"| {r.feature} | {r.mnemonic or '-'} | {r.mapping_class or '-'} | {r.confirmation} | {r.raw_unit or '(none)'} | "
                 f"{r.unit_status} | {'yes' if r.usable else 'no'} | {'; '.join(r.reason_codes) or '-'} |")
    L += ["", "## Key QC warnings", ""]
    warn = []
    for d in q.distribution.to_dict("records"):
        if d["warning_crossed"]:
            warn.append(f"{d['feature']}: {d['fraction_outside']:.0%} of values outside the training-wells P1-P99 "
                        f"({d['p01']:g}..{d['p99']:g} {d['unit']}); distribution warning only, values were not changed")
    for f in p.feature_records:
        fm = p.mapping.features[f.feature]
        warn += [f"{f.feature}: {w}" for w in fm.warnings]
    if len(q.sentinel_flags):
        warn.append(f"{len(q.sentinel_flags)} suspected-sentinel samples flagged (see qc_report.json)")
    if q.row_summary["n_rows_no_usable_measurements"]:
        warn.append(f"{q.row_summary['n_rows_no_usable_measurements']} depth rows have no usable measurement and were not predicted")
    warn += [f"LAS {i['severity']}: {i['code']}: {i['message']}" for i in q.issues]
    L += [f"- {w}" for w in warn] or ["- none"]
    L += ["", "## Notes", ""] + [f"- {n}" for n in q.notes]
    if res.vote_share_columns:
        L += [f"- Columns `rf_vote_share_*` are the **{VOTE_SHARE_LABEL}**; do not read them as probabilities or confidence."]
    L += ["", "## Files", ""] + [f"- `{n}`" for n in manifest["exports"]] + ["- `run_manifest.json`", ""]
    return "\n".join(L)


def build_run_files(res: PredictionResult, now: datetime | None = None) -> dict[str, bytes]:
    p = res.prepared
    csv = res.table.to_csv(index=False, na_rep="").encode("utf-8")
    qc = _dumps(qc_document(p, res.decisions.to_dict()))
    manifest = {
        "schema": SCHEMA, "created_utc": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"), "pipeline": "LogLens v2 step 4",
        "status": res.status,
        "input": {"name": p.las.source_name, "sha256": p.las.sha256, "las_version": p.las.las_version,
                  "n_rows": res.n_rows, "depth_unit": p.las.depth_unit_raw or None},
        "model": ({"file": res.model_info["model_file"], "sha256": res.model_sha256, "classes": res.model_info["classes"],
                   "trained_with": res.model_info["trained_with"], "training_units": res.model_info["training_units"],
                   "verified_before_loading": True} if res.status == "predicted"
                  else {"loaded": False, "reason": "file refused before inference"}),
        "software": _versions(),
        "counts": {"n_rows": res.n_rows, "n_predicted": res.n_predicted, "n_unscored": res.n_unscored},
        "rule": {"min_usable_features": p.qc.file_status["min_usable_features_required"], "status": "provisional",
                 "usable_features": p.usable_features},
        "decisions_applied": res.decisions.to_dict(),
        "mapping": [{"feature": r.feature, "mnemonic": r.mnemonic, "mapping_class": r.mapping_class, "source": r.mapping_source,
                     "confirmation": r.confirmation, "evidence": r.evidence, "usable": r.usable, "reason_codes": r.reason_codes}
                    for r in p.feature_records],
        "unit_decisions": p.normalized.metadata(),
        "statements": {"disclaimer": DISCLAIMER,
                       "vote_shares": VOTE_SHARE_STATEMENT if res.vote_share_columns else "not exported"},
        "exports": {"predictions.csv": {"sha256": _sha(csv), "rows": int(len(res.table))},
                    "qc_report.json": {"sha256": _sha(qc)},
                    "run_report.md": {"sha256": None}},
    }
    report = _run_report_md(res, manifest).encode("utf-8")
    manifest["exports"]["run_report.md"]["sha256"] = _sha(report)
    manifest["exports"]["run_manifest.json"] = {"note": "this file; its own hash cannot be stored inside it"}
    return {"predictions.csv": csv, "qc_report.json": qc, "run_report.md": report, "run_manifest.json": _dumps(manifest)}


def write_run(res: PredictionResult, out_dir: Path, *, overwrite: bool = False, now: datetime | None = None) -> list[str]:
    files = build_run_files(res, now)
    publish_directory(out_dir, files, overwrite)
    return list(files)


# ------------------------------------------------------------------ inspection export
def _inspection_md(ins: Inspection) -> str:
    p, q = ins.prepared, ins.prepared.qc
    fs = q.file_status
    L = [f"# LogLens v2 inspection: {p.las.source_name}", "", f"> {DISCLAIMER}", "",
         f"- Would prediction run now? **{'yes' if ins.can_predict_now else 'no'}**",
         f"- File-level status: **{fs['status']}**" + (f" (`{p.skip_reason_code}`: {p.skip_message})" if p.skip_reason_code else ""),
         f"- Rows: {fs['n_rows']:,}; usable features {fs['n_usable_features']} of 6 (provisional minimum {fs['min_usable_features_required']}): "
         f"{', '.join(fs['usable_features']) or 'none'}",
         "- No model was loaded and no prediction was made.", "", "## Features", "",
         "| Feature | Curve | Mapping class | Unit as declared | Unit status | Usable | Reason |", "|---|---|---|---|---|---|---|"]
    for r in p.feature_records:
        L.append(f"| {r.feature} | {r.mnemonic or '-'} | {r.mapping_class or '-'} | {r.raw_unit or '(none)'} | {r.unit_status} | "
                 f"{'yes' if r.usable else 'no'} | {'; '.join(r.reason_codes) or '-'} |")
    L += ["", "## Decisions still required", ""]
    L += [f"- **{a['feature']}** `{a['action']}`: {a['detail']}" for a in ins.pending] or ["- none"]
    cant = [a for a in q.required_actions if a["action"] not in ("confirm_alias", "select_curve", "confirm_unit", "review_sentinel")]
    if cant:
        L += ["", "## Cannot be fixed by a decision", ""] + [f"- **{a['feature']}** {a['action']}: {a['detail']}" for a in cant]
    L += ["", "## Held back (never model inputs)", "", ", ".join(p.mapping.held_back) or "none", "",
          "Edit `decisions_template.json`, then run `predict --decisions <file>`.", ""]
    return "\n".join(L)


def write_inspection(ins: Inspection, out_dir: Path, *, overwrite: bool = False) -> list[str]:
    doc = {"schema": SCHEMA, "can_predict_now": ins.can_predict_now, "pending_decisions": ins.pending,
           "decisions_applied": ins.decisions.to_dict(),
           **qc_document(ins.prepared, ins.decisions.to_dict())}
    files = {"inspection_report.json": _dumps(doc), "inspection_report.md": _inspection_md(ins).encode("utf-8"),
             "decisions_template.json": _dumps(ins.template)}
    publish_directory(out_dir, files, overwrite)
    return list(files)
