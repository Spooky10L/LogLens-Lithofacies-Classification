# Dashboard guide (LogLens v2)

```bash
streamlit run app_v2.py
```

The v1 dashboard (`streamlit run app.py`) is a separate, unchanged application that shows the saved FORCE 2020 validation results.
The v2 dashboard is a presentation layer over the same code as the command-line tool: it contains no mapping, unit, QC or model logic of its own.
The uploaded file is read in memory and is not written to disk by the dashboard. Streamlit's default upload limit (200 MB) applies.

**What needs the model.** Stages 1 and 2 (upload, inspection, decisions, QC) never load the model. Only the **Run prediction** button in Stage 3 does,
and only after the file is prepared and every mandatory decision is resolved; the model's SHA-256 is checked before it is loaded. If the model is not
installed the button reports that nothing was predicted and how to obtain it.

## The four stages

1. **Upload & Inspect.** File name and size, LAS version, depth range and unit, number of depth rows, detected curves with units and descriptions (label,
   confidence and depth/location curves are shown as *held back*), the six model features and how many are usable, and a file-level status:
   `READY`, `DECISIONS REQUIRED`, `INVALID DECISION` or `SKIPPED`. A file needs at least four safely mapped, usable features (provisional rule).
2. **Mapping & QC.** For every feature that needs a decision you see the candidate curve(s) with mnemonic, description, declared unit, proposed
   feature, mapping class, evidence passed or missing and conflicts, plus controls to select a curve, confirm a permitted missing unit, review
   ambiguous sentinel values as `null` or `measurement`, or acknowledge that a feature stays unavailable. Nothing is pre-selected. A blocked unit has no
   control: it cannot be overridden. Prediction is disabled while decisions are pending. QC tables show per-feature usability and missing percentages,
   sentinel counts and review state, unit conversions, the distribution check against the **FORCE 2020 reference distribution (94 training wells)**
   (not universal geological limits; warnings never clip or change values), and depth rows with no usable measurement.
3. **Predictions & Visualization.** Counts of depth rows, predicted rows and unscored rows; a depth-aligned log display (GR, RHOB, NPHI, RDEP on a log axis,
   DTC, CALI) beside the predicted lithofacies and an *input support* strip; missing measurements are gaps. A histogram shows how many rows have 0 to 6 usable measurements
   (it always sums to the total row count), and display filters let you find thinly supported rows. The chart may be downsampled for drawing; the prediction table and
   exports always hold every row. A viewer shows the **Random Forest model vote share (not calibrated probability)** for one depth.
4. **Export & Provenance.** Input and model SHA-256, counts, the decisions applied, software versions, and download buttons for `predictions.csv`, `qc_report.json`,
   `run_report.md` and `run_manifest.json`, exactly the files produced by the export layer used by the command line. A skipped file shows a clear red
   banner, its downloads are labelled as a skipped run, and it is never presented as a successful prediction.

## Behaviour to know

- Uploading a different file discards every decision and result of the previous one; decisions are never carried from one well to another (going back to the first file
  starts undecided again).
- Changing a decision hides the earlier result until you run again.
- Unsupported or unreadable files (LAS 3.0, time-indexed, not LAS) give a plain error message and nothing proceeds.
- `n_usable_measurements` / "input support" describes how many inputs exist at a depth. It is not a confidence score, and no row is rejected because of it.

Screenshots: `docs/screenshots/v2/`.
