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

If you try to predict without the model you get a clear message (CLI exit code 5; the dashboard shows an error, unless the private cloud route in section 5 is configured) and nothing is predicted.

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
- The installer downloads nothing unless you explicitly pass a source, and only `https://` URLs or local paths are accepted. The one automatic download is the dashboard's private cloud route (section 5), which runs only when no valid local model exists and the owner has configured a token.
- A model file supplied through the dashboard or any upload is never loaded; only the file at the fixed path above, matching the manifest.

## 4. Obtaining the model

**A. From a release asset (planned, not available yet).** The intention is to attach `random_forest_pipeline.joblib` (and a `.joblib.gz` of about 186 MB) to a GitHub release and state the SHA-256 above in the release notes.
**No release asset has been published yet, so no download address is documented here, and a real release download has not been tested.** Once a release exists, pass its https address to `python -m src.v2.model_store --install`. The download goes to a temporary file, is hashed, and is renamed into place only if it matches the manifest. For a `.gz` asset the hash is computed on the decompressed bytes, so the result is exactly the approved file.
Compressing the real model with `gzip -6` gives about 186 MB (instead of 748 MB); installing that archive from a **local** file was tested end to end and produced the identical SHA-256.
Only the https path with a simulated connection (unit tests) has been tested; nothing was downloaded from the internet.

**B. From a local copy** (the route for anyone without the owner's private-repository token: a file supplied by the project owner, or copied from the machine that trained it):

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

## 5. Streamlit Cloud: on-demand download from a private Hugging Face repository

Local installation (section 4, routes A to C) **remains fully supported and always wins**: if a valid model is already installed at `models/v1/random_forest_pipeline.joblib`, the dashboard uses it, reads no secret and makes no network call.
The cloud route exists for a hosted dashboard (for example Streamlit Community Cloud), where the 748 MB model cannot be committed to Git. It is used only by `app_v2.py`; the CLI and Python API never download anything.

| Item | Value |
|---|---|
| Repository | `wsswswsss/loglens-model-artifacts` (private Hugging Face model repository) |
| File | `random_forest_pipeline.joblib.gz` (about 186 MB; decompresses to the approved model) |
| Pinned revision | `3b789c137989082eb89f880d617e9117ea561d12` (an exact commit, never `main` or another moving branch) |
| Secret | `HF_READ_TOKEN` (Streamlit secret) |

**Setup (project owner).** In the app's *Settings, Secrets* page (or locally in `.streamlit/secrets.toml`, which is git-ignored) add one line, replacing the placeholder with a real token:

```toml
HF_READ_TOKEN = "<your read-only Hugging Face token>"
```

- Create a **fine-grained, read-only** token limited to that one repository. A token with write access must not be used.
- The token must **never be committed**, pasted into an issue, a screenshot or a log, or shared. The code passes it only to the download call; it is never printed, logged, stored, or included in an error message.
- If the secret is missing or empty, the dashboard says so and predicts nothing. Inspection and QC (Stages 1 and 2) never need it.

**When it downloads.**

- Only when someone presses **Run prediction** and no valid local model exists. Page load, file upload, mapping, QC and the skipped-file report never download anything.
- Before downloading, the app fails fast, without reading the secret, if the failure could not be cured by the same artifact: the model path or manifest is wrong, or the installed scikit-learn or numpy is not the version the model requires (1.9.1 and numpy 2.x).
  A local file whose size or SHA-256 differs from the manifest is the one case that is replaced, and only by a verified download.

**How the download is verified.** The downloaded `.gz` is passed to the same `install_model` used for local installs. It decompresses while streaming and checks the **decompressed size and SHA-256** against the committed `models/v1/model_manifest.json` (SHA-256 `042d926c...124b3`, section 3). Only a file that matches is renamed into place; otherwise the temporary file is deleted and nothing is installed. `load_trusted_pipeline` then re-verifies the hash before unpickling and checks the scikit-learn version and pipeline structure. There is no second checksum mechanism.

**Caching.** After the first successful retrieval the verified model is kept in memory for the life of the app process (`st.cache_resource`), so later predictions, from any session of that process, reuse it without another download or re-hash. A failed attempt is not cached, so pressing **Run prediction** again retries.
Streamlit Cloud servers can be rebooted, rebuilt or put to sleep and their disk is not guaranteed to persist, so **a fresh server may download the artifact again** on its first prediction.

**What this does not change.** The frozen model, manifest, predictions, QC logic and export formats are unchanged; the cloud route only decides where the approved bytes come from. It has been tested with a mocked download only; a real download from the private repository has not been exercised in the test suite.

## 6. Check the installation

```bash
python -m src.v2.model_store --verify     # expect: OK: verified and loaded. sha256 042d926c...124b3
pytest -q                                  # expect: all tests pass (model/data tests skip if those are absent)
streamlit run app_v2.py                    # dashboard at http://localhost:8501
```

## 7. Troubleshooting

| Message | Cause and fix |
|---|---|
| `model file not found ... Inspection and QC work without it` | install the model (section 4) |
| `SHA-256 mismatch` / `does not match the approved model` | the file is not the approved one (corrupt, different, or tampered); nothing was loaded or installed |
| `the secret HF_READ_TOKEN is not set` | cloud route only: add the read-only token as a Streamlit secret (section 5), or install the model locally (section 4) |
| `could not be downloaded from the private Hugging Face repository (ErrorType)` | the token is invalid or lacks access to the repository, or the service is unreachable; nothing was installed. Only the exception type is shown, never the token |
| `could not be read as a valid .gz file` | the download was truncated or is not gzip; nothing was installed. Retry |
| `could not be written to the models folder (PermissionError/OSError, EACCES/ENOSPC ...)` | a server-side filesystem problem (permissions or full disk), not a bad download; free space or fix permissions and retry |
| `scikit-learn X installed; model needs exactly 1.9.1` | `pip install -r requirements.txt` in a clean environment |
| `training well list changed since the QC reference was computed` | `models/v1/train_wells.txt` was edited; restore it from Git |
| a test is skipped | it needs the model or the FORCE LAS files, which are not in the repository |

## 8. Clean-environment test status

Tested **once** (2026-11-29), on one macOS machine with Python 3.13.7:

- **Fresh working tree:** a copy of exactly the files that would be committed (115 files, about 6.6 MB; no `.venv`, no FORCE data, no model, no caches), in a new folder.
- **Fresh virtual environment:** `python3 -m venv .venv` and `pip install -r requirements.txt` (about 20 seconds); `pip check` reported no broken requirements and the installed
  versions equal the pins.
- **Results**
  - Inspection without the model: `python -m src.v2 inspect synthetic_well.las` worked (exit 0, no model loaded).
  - Prediction without the model: refused with the message in section 7 (CLI exit code 5), nothing predicted.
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
