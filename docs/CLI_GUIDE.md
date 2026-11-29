# Command-line guide

All commands run from the repository root with the project virtual environment active (see `docs/INSTALL_AND_MODEL.md`).
LogLens output is decision support only and does not replace petrophysical interpretation.

## 1. Inspect a LAS file (no model needed)

```bash
python -m src.v2 inspect well.las --out runs/well_inspect
```

Reads the file, maps curves, checks units and sentinels, computes the QC report, and writes three files into the new folder
`runs/well_inspect/`: `inspection_report.json`, `inspection_report.md` and `decisions_template.json`. It never loads the model.
It prints what decisions are still needed, for example:

```
inspected well.las: 1,041 rows, 3 of 6 features usable, status=skipped
  decision needed: RDEP confirm_alias: confirm ILD via mapping_choices={'RDEP': 'ILD'}
prediction cannot run yet (see report)
```

## 2. Record decisions (only where needed)

`decisions_template.json` lists each pending item as `null`; it is never pre-filled, so an untouched template decides nothing.
Edit it, for example:

```json
{
  "schema": 1,
  "mapping_choices":    {"RDEP": "ILD"},
  "unit_confirmations": {"CALI": "MM"},
  "sentinel_reviews":   {"RDEP": "null"},
  "exclude_features":   ["NPHI"]
}
```

- `mapping_choices`: feature -> curve mnemonic in the file (an alias is only ever used after you confirm it).
- `unit_confirmations`: feature -> unit, allowed **only** where the file declared no usable unit. A decision can never override a declared, recognised or contradictory unit.
- `sentinel_reviews`: curve mnemonic -> `null` (treat the suspicious values as NULL) or `measurement` (keep them).
- `exclude_features`: acknowledge that a pending feature stays unavailable (the model then treats it as missing). Refused for a feature that is already usable.
- Keys starting with `_` are comments. Unknown keys are rejected.

Re-run `inspect --decisions decisions.json` to see what remains.

## 3. Predict (needs the verified model)

```bash
python -m src.v2 predict well.las --out runs/well_run --decisions decisions.json
```

Options: `--overwrite` (replace an existing output folder; without it a folder that already holds files is refused), `--no-vote-shares`, `--no-inputs`.
The model is loaded only after preparation succeeds and all decisions are resolved, and its SHA-256 is checked before it is loaded.
Prediction **stops** (exit 4) instead of guessing if a mapping, unit or sentinel decision is unresolved, and writes an inspection report and template.

Outputs in `runs/well_run/` (written atomically: complete folder or nothing):

| File | Content |
|---|---|
| `predictions.csv` | exactly one row per original depth row: `original_row, depth, depth_unit, depth_m, row_status, pred_code, pred_name, rf_vote_share_<class> (x12), n_usable_measurements, unavailable_features, input_GR ... input_CALI` |
| `qc_report.json` | full QC: mapping and evidence, unit decisions, sentinel flags, distribution checks, file-level status, rows with no usable measurement |
| `run_report.md` | readable summary |
| `run_manifest.json` | input and model SHA-256, software versions, UTC time, counts, decisions applied, export hashes, disclaimers |

`row_status` is `predicted`, `no_usable_measurement` (null prediction) or `file_skipped` (null prediction). Empty cells mean "no value".
`rf_vote_share_*` are the **Random Forest model vote share (not calibrated probability)**.
`n_usable_measurements` counts how many of the six inputs exist at a depth; it is not a confidence score. A depth with one usable measurement can still be
predicted; filter on `n_usable_measurements` to find thinly supported rows.

## 4. Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 2 | LAS unreadable or unsupported (LAS 3.0, time-indexed, not a LAS file) |
| 3 | file **skipped** (fewer than four usable features): a full-row CSV of nulls and the QC report are still written; there are **no** predictions |
| 4 | unresolved or invalid decisions |
| 5 | the model is missing or failed its integrity/compatibility checks |
| 6 | output folder already holds files (use `--overwrite`) |

## 5. Survey a folder of LAS files (no model)

```bash
python -m src.v2.survey path/to/las_folder --out survey.json [--limit N --seed 1]
```

Inspection-only summary of a collection: parse success, mnemonics and units seen, how many files would be skipped, which decisions people would face.
The output has no log values.

## 6. Model commands

```bash
python -m src.v2.model_store --verify                    # check the local model against the committed SHA-256 and load it
python -m src.v2.model_store --install <SOURCE>          # https URL or local path (.gz allowed); installed only if the hash matches
python -m src.v2.model_store --install <SOURCE> --force  # replace a different existing file, after the new one is verified
```

## 7. Python API

```python
from src.v2.predict import predict_las
res = predict_las("well.las", decisions={"mapping_choices": {"RDEP": "ILD"}})
res.status, res.n_rows, res.n_predicted, res.n_unscored
res.table      # one row per original depth row
res.prepared.qc  # QC report
```

`predict_las` raises `UnresolvedDecisions` or `PredictionRefused` (skipped file) rather than guessing.
