# Third-party notices

The LogLens source code and documentation are released under the MIT License (see `LICENSE`). That licence does **not** override the terms below.
Nothing in this file is legal advice.

## 1. FORCE 2020 well log and lithofacies dataset (training and evaluation data)

- **Title:** FORCE 2020 Well well log and lithofacies dataset for machine learning competition
- **Authors:** Bormann, Peter; Aursand, Peder; Dilib, Fahad; Manral, Surrender; Dischington, Peter
- **Published:** Zenodo, 18 December 2020, version v1. DOI: https://doi.org/10.5281/zenodo.4351156 (record: https://zenodo.org/records/4351156)
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/. The Zenodo record also states that the original well log data come from the
  Norwegian government under a Norwegian Licence for Open Government Data (NOLD 2.0).
- **Competition repository** (documentation, starter notebook, lithology code names): https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition. The record asks that this repository be referred to when citing, in addition to the DOI.
- **How it is used here:** the dataset is **not** redistributed in this repository. LogLens reads the LAS files locally.
- **Changes made (as CC BY 4.0 asks to indicate):** the LAS files are read and cleaned (declared null values and non-positive values removed; depths without a lithology label excluded from training and scoring), split by well into 94 training and 24 validation wells, and used to train and evaluate a
  Random Forest. Derived tables in this repository (dataset audit, metrics, QC reference ranges, per-well lists) are summaries computed from the data. Lithology class names follow the competition's own mapping.
- **No endorsement:** the dataset authors, the Norwegian government and the FORCE consortium have not endorsed LogLens or its results. The reported metrics are LogLens' own results on its own well-wise split, not official FORCE 2020 competition scores.

## 2. The trained model file

`random_forest_pipeline.joblib` (SHA-256 `042d926c26ef2fa1c57edd251abfd0479d285bab2f51a36164472ddfdde124b3`) is a model **derived from the FORCE 2020 dataset**. It is not included in this repository and is not publicly distributed; the project owner keeps a copy in a private Hugging Face repository so that the hosted dashboard can retrieve it. Keep the dataset attribution in section 1 with any redistribution of the model.
**No separate licence has been chosen for the model file yet; this is an open decision for the repository owner** and should be settled before a release asset is published.

## 3. Software dependencies

These are installed from their own distributions (`requirements.txt`); LogLens does not bundle or modify them. Licences as declared in the installed package metadata for the pinned versions:

| Package | Version | Declared licence |
|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| pandas | 3.1.1 | BSD-3-Clause |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| streamlit | 1.67.0 | Apache-2.0 |
| plotly | 7.2.0 | MIT |
| matplotlib | 3.11.2 | Matplotlib licence (Python Software Foundation-style licence) |
| joblib | 1.6.0 | BSD-3-Clause |
| lasio | 0.34 | MIT |
| pytest | 9.2.0 | MIT |
| huggingface_hub | 2.5.0 | Apache-2.0 |

Their transitive dependencies carry their own licences, which `pip` installs with them.

## 4. Other material

LAS files from other sources used for local compatibility testing are **not** part of this repository and are not redistributed; the terms of any such source are the responsibility of whoever uses it.
