"""Inspection-only survey of a folder of LAS files (no model is loaded, no file is modified).

Use it to learn how a collection of unseen wells behaves BEFORE predicting: which mnemonics/units occur, how many files
would be skipped under the provisional four-of-six rule, and which decisions people would have to make.

    python -m src.v2.survey /path/to/las_folder --out survey.json [--limit N] [--seed 1]

The output contains per-file facts and aggregate counts only. It never contains log values. Keep the LAS files themselves
out of Git and respect their licence.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

from .inspection import inspect_las
from .las_io import LasReadError


def survey_file(path: Path) -> dict:
    r = {"file": path.name, "size_kb": round(path.stat().st_size / 1024)}
    try:
        ins = inspect_las(path, source_name=path.name)
    except LasReadError as e:
        return {**r, "ok": False, "error": f"{type(e).__name__}: {str(e)[:160]}"}
    pr = ins.prepared
    fs = pr.qc.file_status
    return {**r, "ok": True, "las_version": pr.las.las_version, "wrapped": pr.las.wrapped, "rows": int(len(pr.rows)),
            "depth_unit": pr.las.depth_unit_raw, "status": fs["status"], "skip_reason": pr.skip_reason_code,
            "usable_features": pr.usable_features, "pending": [[a["feature"], a["action"]] for a in ins.pending],
            "can_predict_now": ins.can_predict_now, "curves": [[c.original_mnemonic, c.unit, c.role] for c in pr.las.curve_info],
            "mapping": {f: [m.status, m.mapping_class] for f, m in pr.mapping.features.items()},
            "rows_preserved": bool(pr.qc.row_summary["rows_preserved"]), "reconciled": bool(pr.qc.reconciliation["reconciled"].all())}


def aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["ok"]]
    mn, units = collections.Counter(), collections.defaultdict(collections.Counter)
    for r in ok:
        for m, u, role in r["curves"][1:]:
            mn[m] += 1
            units[m][u] += 1
    return {"n_files": len(rows), "n_parsed": len(ok), "n_failed": len(rows) - len(ok),
            "errors": dict(collections.Counter(r["error"][:80] for r in rows if not r["ok"])),
            "las_versions": dict(collections.Counter(str(r["las_version"]) for r in ok)),
            "depth_units": dict(collections.Counter(r["depth_unit"] or "(none)" for r in ok)),
            "status": dict(collections.Counter(r["status"] for r in ok)),
            "can_predict_now": int(sum(r["can_predict_now"] for r in ok)),
            "usable_feature_counts": {str(k): v for k, v in sorted(collections.Counter(len(r["usable_features"]) for r in ok).items())},
            "pending_actions": dict(collections.Counter(a for r in ok for _, a in r["pending"])),
            "mapping_status_by_feature": {f: dict(collections.Counter(r["mapping"][f][0] for r in ok)) for f in (ok[0]["mapping"] if ok else [])},
            "all_rows_preserved": all(r["rows_preserved"] for r in ok), "all_reconciled": all(r["reconciled"] for r in ok),
            "top_mnemonics": mn.most_common(30), "units_of_top_mnemonics": {m: dict(units[m].most_common(5)) for m, _ in mn.most_common(30)}}


def run(folder: Path, limit: int | None = None, seed: int = 1) -> dict:
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".las")
    if limit:
        random.Random(seed).shuffle(files)
        files = sorted(files[:limit])
    rows = [survey_file(p) for p in files]
    return {"aggregate": aggregate(rows), "files": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Inspection-only survey of a LAS folder (no model)")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    res = run(a.folder, a.limit, a.seed)
    a.out.write_text(json.dumps(res, indent=1))
    g = res["aggregate"]
    print(f"{g['n_parsed']}/{g['n_files']} files parsed; status {g['status']}; can predict now: {g['can_predict_now']}")


if __name__ == "__main__":
    sys.exit(main())
