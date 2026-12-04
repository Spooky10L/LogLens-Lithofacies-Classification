"""Command-line interface for LogLens v2.

    python -m src.v2 inspect  well.las --out runs/well_inspection [--decisions decisions.json] [--overwrite]
    python -m src.v2 predict  well.las --out runs/well_run [--decisions decisions.json] [--overwrite]
                              [--no-vote-shares] [--no-inputs]

`inspect` runs the approved preparation/QC and writes an inspection report plus a decisions template. It never
loads the model. `predict` uses the very same Python API (predict.predict_las); it refuses unresolved decisions
instead of guessing. There is deliberately no interactive "yes, continue" option.

Exit codes: 0 success | 2 unreadable/unsupported LAS | 3 file skipped (report exported, no predictions)
            4 unresolved or invalid decisions | 5 model failed integrity/compatibility checks | 6 output exists
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import export, inspection, predict as predict_mod
from .curve_mapping import MappingError
from .decisions import Decisions, DecisionsError, template_from_actions
from .las_io import LasReadError
from .model_store import ModelStoreError


def _load_decisions(path):
    return Decisions.from_json(Path(path)) if path else Decisions.empty()


def cmd_inspect(a) -> int:
    las = Path(a.las)
    try:
        dec = _load_decisions(a.decisions)
        ins = inspection.inspect_las(las, source_name=las.name, decisions=dec)
        files = export.write_inspection(ins, Path(a.out), overwrite=a.overwrite)
    except FileExistsError as e:
        print(f"error: {e}", file=sys.stderr); return 6
    except LasReadError as e:
        print(f"error: cannot read LAS: {e}", file=sys.stderr); return 2
    except (MappingError, DecisionsError, ValueError) as e:
        print(f"error: invalid decisions: {e}", file=sys.stderr); return 4
    fs = ins.prepared.qc.file_status
    print(f"inspected {las.name}: {fs['n_rows']:,} rows, {fs['n_usable_features']} of 6 features usable, status={fs['status']}")
    for a_ in ins.pending:
        print(f"  decision needed: {a_['feature']} {a_['action']}: {a_['detail']}")
    print("prediction can run now" if ins.can_predict_now else "prediction cannot run yet (see report)")
    print("wrote:", ", ".join(files), "(no model was loaded)")
    return 0


def cmd_predict(a) -> int:
    las = Path(a.las)
    out = Path(a.out)
    try:
        dec = _load_decisions(a.decisions)
        res = predict_mod.predict_las(las, source_name=las.name, decisions=dec, include_vote_shares=not a.no_vote_shares,
                                      include_inputs=not a.no_inputs, refuse_skipped=False)
        files = export.write_run(res, out, overwrite=a.overwrite)
    except FileExistsError as e:
        print(f"error: {e}", file=sys.stderr); return 6
    except predict_mod.UnresolvedDecisions as e:
        try:
            export.write_inspection(inspection.Inspection(e.prepared, dec, e.actions, template_from_actions(e.actions)),
                                    out, overwrite=a.overwrite)
            note = f"\ninspection report and decisions template written to {out.name}/"
        except FileExistsError:
            note = f"\n(output folder {out.name!r} exists; no inspection report written - use --overwrite)"
        print(f"error: {e}{note}", file=sys.stderr); return 4
    except LasReadError as e:
        print(f"error: cannot read LAS: {e}", file=sys.stderr); return 2
    except (MappingError, DecisionsError, ValueError) as e:
        print(f"error: invalid decisions: {e}", file=sys.stderr); return 4
    except ModelStoreError as e:
        print(f"error: model failed its checks, nothing was predicted: {e}", file=sys.stderr); return 5
    if res.status == "skipped":
        print(f"SKIPPED {las.name}: {res.prepared.skip_reason_code}: {res.prepared.skip_message}")
        print("wrote (no predictions):", ", ".join(files))
        return 3
    print(f"predicted {las.name}: {res.n_predicted:,} of {res.n_rows:,} rows ({res.n_unscored:,} unscored)")
    print("wrote:", ", ".join(files))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="loglens", description="LogLens v2: LAS lithofacies prediction (decision support only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("inspect", cmd_inspect), ("predict", cmd_predict)):
        sp = sub.add_parser(name)
        sp.add_argument("las", help="path to the LAS file (read only)")
        sp.add_argument("--out", required=True, help="output folder to create (must not already hold files)")
        sp.add_argument("--decisions", help="decisions JSON (see inspect's decisions_template.json)")
        sp.add_argument("--overwrite", action="store_true", help="replace an existing output folder")
        if name == "predict":
            sp.add_argument("--no-vote-shares", action="store_true", help="omit rf_vote_share_* columns")
            sp.add_argument("--no-inputs", action="store_true", help="omit the six normalised input columns")
        sp.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
