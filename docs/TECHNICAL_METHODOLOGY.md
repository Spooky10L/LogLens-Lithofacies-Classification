# LogLens technical methodology

This document explains what was built, why, and how far the evidence goes. Numbers come from files in this repository
(`models/v1/`, `results/`); nothing here is estimated by hand. LogLens is an independent student research prototype and
decision-support tool, not a petrophysical interpretation system.

## 1. The petroleum engineering problem

Wireline logs measure physical properties along a borehole: natural gamma radiation (GR), bulk density (RHOB), neutron
porosity (NPHI), deep resistivity (RDEP), compressional slowness (DTC) and hole diameter (CALI). A petrophysicist or
geologist interprets these into **lithofacies** (sandstone, shale, limestone, ...). Doing this by hand for hundreds of wells is slow
and subjective. LogLens learns the mapping from the six logs to the interpreted lithofacies on a public benchmark and applies it
depth by depth. The result is a fast first-pass interpretation that must be reviewed by a person: the logs are indirect measurements,
the same log response can come from different rocks, and the training labels are themselves expert interpretations rather than
core-verified truth.

## 2. Data and attribution

- **FORCE 2020 well-log and lithofacies dataset**, 118 wells from the Norwegian Sea, a public benchmark
  (Bormann, Aursand, Dilib, Manral, Dischington; Zenodo, DOI 10.5281/zenodo.4351156; CC BY 4.0). The data are not redistributed here.
- 2,337,639 depth samples, 1,431,383 with an interpreted lithology label, 12 lithofacies classes (names from the competition's
  own `lithology_keys`).
- The six model inputs are present in all 118 wells. Well name, depth, x/y/z location and the label-confidence curve are **not** inputs.

## 3. The frozen v1 model

- `Pipeline(SimpleImputer(strategy="median", add_indicator=True), RandomForestClassifier(n_estimators=150, max_depth=24,
  min_samples_leaf=3, class_weight="balanced_subsample", random_state=42))`.
- Missing values are replaced by the training median **and** flagged with a missing-indicator column, so the forest can learn that
  "missing" is itself informative. The imputer is a statistical convenience, not a petrophysical estimate.
- Training used 300,002 rows sampled per (well, class) from the 1,144,513 labelled rows of the 94 training wells, so no well-class
  combination disappears. Evaluation uses **all** labelled rows of the 24 held-out wells (286,870).
- The model file is never edited. Its SHA-256 and size are committed in `models/v1/model_manifest.json` and checked before every load.

## 4. Group-wise validation

Depth samples 0.152 m apart inside one well are almost duplicates. A random row split would put near-copies of the same interval in
training and test and overstate performance. LogLens therefore holds out **whole wells**: `GroupShuffleSplit(test_size=0.2,
random_state=42)` with the well as the group gives **94 training and 24 validation wells** with no overlap (lists in
`models/v1/train_wells.txt` and `val_wells.txt`). This is **one** split: the reported numbers are a single estimate with unknown spread.
Repeated grouped cross-validation is future work. The numbers are LogLens' own split, **not** official FORCE 2020 competition scores.

## 5. Class imbalance and metrics

Shale is about 66 % of the validation samples, so always predicting Shale already reaches accuracy 0.6662. Accuracy alone is therefore
misleading. Reported metrics, on the 24 held-out wells:

| Model | Accuracy | Balanced accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|
| Baseline: most frequent class | 0.6662 | 0.0909 | 0.0727 | 0.5327 |
| Baseline: stratified random | 0.4345 | 0.0910 | 0.0901 | 0.4508 |
| **Random Forest (v1)** | **0.6786** | **0.4346** | **0.4220** | **0.6924** |

- *Balanced accuracy* is the mean recall over classes; *macro-F1* is the mean F1 over classes (every class counts equally);
  *weighted-F1* weights classes by frequency.
- Macro averages cover the 11 classes present in the validation wells. **Basement** occurs in one training well and none of the validation
  wells, so it is reported as *not scorable*, never as a score of 0.
- Weak classes remain: Dolomite F1 0.00, Halite 0.07, Tuff 0.20, Marl 0.24, Sandstone/Shale 0.31 (full table in
  `models/v1/PER_CLASS_REPORT.md`). Class weights during training reduce, but do not remove, the imbalance problem.

## 6. The v2 inference pipeline

An uploaded LAS file passes through, in order: parsing (lasio 0.34, in memory) → curve mapping with evidence → explicit user decisions →
sentinel screening (before unit conversion) → exact unit conversion to training units → the v1 cleaning rules → the six-column model
input → the frozen pipeline's own imputer and forest. Details of mapping and units: `docs/CURVE_MAPPING_AND_UNITS.md`. Every original depth
row is kept, in order, with its original depth; a row with no usable measurement at all is flagged and receives **no** prediction.
Depth, location, label and confidence curves can never enter the model input.

### Prediction vote shares

The exported `rf_vote_share_*` columns are the **Random Forest model vote share (not calibrated probability)**: the averaged votes of the
trees. They were never calibrated against observed frequencies, and the model was trained with class re-weighting, so they are not
probabilities and not confidence scores. Likewise, `n_usable_measurements` describes input support only.

## 7. The provisional four-of-six rule and the dropout sensitivity analysis

A file needs at least **four** safely mapped, usable features (of six) to be predicted; otherwise it is *skipped* with a reason code and
its rows are still exported with null predictions. The rule is **provisional**: it is a judgement, not a scientifically established cutoff, and it applies to
the whole file, not to individual depths.

To see how the frozen model behaves when inputs are missing, all 22 configurations (all six curves; each curve removed; every pair
removed) were run on the 24 held-out wells, without retraining (`results/v2_dropout/`). Baseline macro-F1 is 0.4220; removing one curve
gives, for example, 0.2835 without GR, 0.2568 without RHOB, 0.3467 without NPHI, 0.3917 without RDEP, 0.3400 without DTC and 0.3745 without
CALI; the 15 two-curve configurations range from 0.1155 (without GR and RHOB) to 0.3230 (without NPHI and RDEP).

How to read it:
- This is a **sensitivity analysis, not an independent validation.** The 24 wells are the v1 held-out wells whose metrics were already
  reported, and the four-of-six rule was fixed before these numbers existed. Nothing (rule, threshold or model) was tuned or confirmed with them.
- The metrics are computed on labelled rows that **received a prediction**; coverage is predicted/labelled. Because coverage differs
  slightly between configurations, `results/v2_dropout/DROPOUT_AUDIT.md` repeats the comparison on the 268,755 labelled rows (93.69 %) that were
  predicted in **all 22** configurations.
- No cutoff of "acceptable" performance is defined: that needs a criterion fixed in advance and independent data.

## 8. QC reference construction

To warn about curves that look unlike the training data, `models/v1/qc_reference_thresholds.json` holds the 1st and 99th percentiles (in
training units) of **all usable depth samples of the 94 training wells**, labelled or not (1,880,198 depth rows), computed from the original
LAS files with the same null, sentinel and unit conventions as model inputs. The 24 validation wells are never opened, the lithology
curve is never read, and the SHA-256 of the training-well list is stored. See `docs/V2_QC_REFERENCE.md` for the values.

A warning appears when at least **30 %** of a curve's valid values (minimum 50 samples) lie outside [P1, P99]. This criterion is **provisional**
and unvalidated. The ranges describe 94 Norwegian Sea wells, **not universal geological limits**: a legitimate well from another basin may lie
outside them. A warning never clips a value, never changes a unit and never rejects a feature.

## 9. Sentinel handling

LAS files declare one NULL value, but real files sometimes contain other NULL-like numbers (for example -9999). Only the declared NULL
becomes NaN on reading. Other known markers are screened **before** unit conversion, in a copy of the data: markers that are physically
impossible become unavailable automatically; markers that a real reading could equal make the whole curve unavailable until a person
reviews them as `null` or `measurement`. Raw values are never modified, no row is deleted, and every flagged sample is recorded with
its curve, row, depth, value and reason.

## 10. Reproducibility artefacts

Random seed 42 for the split and the forest; package versions pinned in `requirements.txt`; model SHA-256 in the manifest; training and
validation well lists; QC reference with the training-list hash; every run exports a manifest with the input hash, model hash, software
versions, decisions applied and the hashes of the other exports.

## 11. External compatibility test (not validation)

The v2 workflow was exercised, locally, on a collection of LAS files from outside FORCE 2020 to check **compatibility** (parsing, mapping, units, QC, refusals, row preservation).
Those logs have no labels in the LogLens class scheme, so this is **not** model validation and **no external accuracy has been measured**. The external files and the statistics
derived from them are kept out of this repository until the redistribution terms of their source are clarified.
