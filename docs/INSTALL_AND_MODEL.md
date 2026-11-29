# Installation and model acquisition

## 1. Install

Tested with **Python 3.13.7**. Package versions are pinned to exactly the versions the project was tested with (`requirements.txt`); other versions are untested, and the model
loader refuses any scikit-learn other than the one that built the model (1.9.1) because pickled models are not portable across versions.

```bash
git clone https://github.com/Spooky10L/LogLens-Lithofacies-Classification LogLens_AI
cd LogLens_AI
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate (untested)
pip install -r requirements.txt
pip check                          # expect: No broken requirements found.
```

## 2. What works without the model

The repository is usable for inspection and QC straight after installation:

| Works without the model | Needs the model |
|---|---|
| `python -m src.v2 inspect ...` (mapping, units, sentinels, QC, decisions template) | `python -m src.v2 predict ...` |
| `python -m src.v2.survey ...` | dashboard **Run prediction** (Stage 3) and the downloads of a predicted run |
| dashboard Stages 1 and 2 (`streamlit run app_v2.py`) | `python -m src.v2.dropout_experiment` and `dropout_audit` |
| the v1 results dashboard (`streamlit run app.py`) uses the committed validation results only if `models/v1/val_predictions.csv.gz` is present (it is generated, not committed) | tests marked as needing the model |
| `pytest -q` (tests that need the model, or the FORCE data, are skipped) | |

If you try to predict without the model you get a clear message (CLI exit code 5; the dashboard shows an error) and nothing is predicted.

## 3. The approved model

| Item | Value |
|---|---|
| File | `models/v1/random_forest_pipeline.joblib` (frozen LogLens v1.0 Random Forest pipeline) |
| Size | 784,452,786 bytes (about 748 MB) |
| SHA-256 | `042d926c26ef2fa1c57edd251abfd0479d285bab2f51a36164472ddfdde124b3` |
| Required scikit-learn | exactly 1.9.1 (numpy 2.x) |
| Identity record | `models/v1/model_manifest.json` (committed) |

The file is intentionally **not** in Git (a pickle can run code when loaded, and it is large). Dataset attribution applies to it; see `THIRD_PARTY_NOTICES.md` (no separate model licence has been chosen yet). Safety rules, enforced in code:

- The SHA-256 and size are checked **before** the file is unpickled; any mismatch stops the load.
- Nothing is ever downloaded unless you explicitly pass a source, and only `https://` URLs or local paths are accepted.
- A model file supplied through the dashboard or any upload is never loaded; only the file at the fixed path above, matching the manifest.

## 4. Obtaining the model

**A. From a release asset (planned, not available yet).** The intention is to attach `random_forest_pipeline.joblib` (and a `.joblib.gz` of about 186 MB) to a GitHub release and state the SHA-256 above in the release notes.
**No release asset has been published yet, so no download address is documented here, and a real release download has not been tested.** Once a release exists, pass its https address to `python -m src.v2.model_store --install`. The download goes to a temporary file, is hashed, and is renamed into place only if it matches the manifest. For a `.gz` asset the hash is computed on the decompressed bytes, so the result is exactly the approved file.
Compressing the real model with `gzip -6` gives about 186 MB (instead of 748 MB); installing that archive from a **local** file was tested end to end and produced the identical SHA-256.
Only the https path with a simulated connection (unit tests) has been tested; nothing was downloaded from the internet.

**B. From a local copy** (the route that works today: a file supplied by the project owner, or copied from the machine that trained it):

```bash
python -m src.v2.model_store --install path/to/random_forest_pipeline.joblib
```

A different file already in place is never replaced unless you add `--force`, and then only after the new file has been verified.

**C. Retrain** (needs the FORCE 2020 data; see the README). This produces a **different** file. Train into a separate folder so the frozen v1 results are not overwritten:

```bash
python -m src.force_v1 --data data/force_las --output models/v1_retrain
```

A retrained model is not the approved model unless its SHA-256 equals the manifest, which was **not** tested (it depends on library versions and threading). To adopt a new model deliberately,
regenerate the manifest with `python -m src.v2.model_store --write-manifest` and review the change; all committed v1 metrics then refer to the old file.

## 5. Check the installation

```bash
python -m src.v2.model_store --verify     # expect: OK: verified and loaded. sha256 042d926c...124b3
pytest -q                                  # expect: all tests pass (model/data tests skip if those are absent)
streamlit run app_v2.py                    # dashboard at http://localhost:8501
```

## 6. Troubleshooting

| Message | Cause and fix |
|---|---|
| `model file not found ... Inspection and QC work without it` | install the model (section 4) |
| `SHA-256 mismatch` / `does not match the approved model` | the file is not the approved one (corrupt, different, or tampered); nothing was loaded or installed |
| `scikit-learn X installed; model needs exactly 1.9.1` | `pip install -r requirements.txt` in a clean environment |
| `training well list changed since the QC reference was computed` | `models/v1/train_wells.txt` was edited; restore it from Git |
| a test is skipped | it needs the model or the FORCE LAS files, which are not in the repository |

## 7. Clean-environment test status

Tested **once** (2026-11-29), on one macOS machine with Python 3.13.7:

- **Fresh working tree:** a copy of exactly the files that would be committed (115 files, about 6.6 MB; no `.venv`, no FORCE data, no model, no caches), in a new folder.
- **Fresh virtual environment:** `python3 -m venv .venv` and `pip install -r requirements.txt` (about 20 seconds); `pip check` reported no broken requirements and the installed
  versions equal the pins.
- **Results**
  - Inspection without the model: `python -m src.v2 inspect synthetic_well.las` worked (exit 0, no model loaded).
  - Prediction without the model: refused with the message in section 6 (CLI exit code 5), nothing predicted.
  - `python -m src.v2.model_store --install <local copy>`: hash and size matched the manifest, installed; `--verify` then reported `OK: verified and loaded`.
  - `python -m src.v2 predict ...`: exit 0; all four export files written.
  - `streamlit run app_v2.py`: started and answered its health check; no errors in its log.
  - `pytest -q` with the model installed but **without** the FORCE data: all tests passed except the 19 that need the FORCE LAS files, saved predictions or trained results, which were
    skipped (before the model was installed, the model-dependent tests were skipped as well).
- **A defect found by this test and fixed:** the first fresh run had 85 test errors, because two test modules read a real FORCE well in a fixture and errored when it was absent. They now fall back to
  a deterministic synthetic window; no test was removed.

**Not tested** (so not claimed): a real `git clone` from GitHub (nothing has been pushed); downloading the model from a release-asset URL (none exists yet; the https path was
tested in unit tests with a simulated connection only); Windows or Linux; other Python or package versions; running the FORCE-dependent tests (they need the FORCE data); the v1 results dashboard
(`app.py`) on a fresh clone, which also needs `models/v1/val_predictions.csv.gz`, a file that is generated by training and not committed.
