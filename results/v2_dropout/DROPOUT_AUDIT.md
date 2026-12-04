# LogLens v2: dropout experiment, denominator audit

Sensitivity analysis on the v1 held-out wells; it tunes nothing and does not validate the provisional four-of-six rule. Existing predictions, metrics and files are unchanged; this audit only adds accounting and a common-rows comparison.

## 1. Which rows the original metrics use

**Yes: the original table's accuracy, balanced accuracy, macro-F1 and weighted-F1 are computed only on labelled rows that received a prediction.** A labelled row without a prediction (a depth with no usable measurement, or a row in a skipped well) is excluded from those four metrics and lowers *coverage* instead. Because the excluded rows differ between configurations, the original 22 rows were not scored on exactly identical rows. Coverage formula: `prediction_coverage = rows_predicted / labelled_rows_total (labelled rows over all 24 wells)`.

## 2. Row and well accounting (all 22 configurations)

Labelled validation rows available: **286,870** in every configuration.

| Config | Curves | Predicted | Unscored | (skipped wells) | (no usable meas.) | Coverage | Wells parsed / eligible / skipped | Metric denominator |
|---|---|---|---|---|---|---|---|---|
| all6 | 6 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -GR | 5 | 285,078 | 1,792 | 0 | 1,792 | 0.993753 | 24 / 24 / 0 | 285,078 |
| -RHOB | 5 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -NPHI | 5 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -RDEP | 5 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -DTC | 5 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -CALI | 5 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -GR-RHOB | 4 | 285,078 | 1,792 | 0 | 1,792 | 0.993753 | 24 / 24 / 0 | 285,078 |
| -GR-NPHI | 4 | 285,078 | 1,792 | 0 | 1,792 | 0.993753 | 24 / 24 / 0 | 285,078 |
| -GR-RDEP | 4 | 269,127 | 17,743 | 0 | 17,743 | 0.938150 | 24 / 24 / 0 | 269,127 |
| -GR-DTC | 4 | 285,078 | 1,792 | 0 | 1,792 | 0.993753 | 24 / 24 / 0 | 285,078 |
| -GR-CALI | 4 | 284,875 | 1,995 | 0 | 1,995 | 0.993046 | 24 / 24 / 0 | 284,875 |
| -RHOB-NPHI | 4 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -RHOB-RDEP | 4 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -RHOB-DTC | 4 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -RHOB-CALI | 4 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -NPHI-RDEP | 4 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -NPHI-DTC | 4 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -NPHI-CALI | 4 | 286,869 | 1 | 0 | 1 | 0.999997 | 24 / 24 / 0 | 286,869 |
| -RDEP-DTC | 4 | 286,704 | 166 | 0 | 166 | 0.999421 | 24 / 24 / 0 | 286,704 |
| -RDEP-CALI | 4 | 286,866 | 4 | 0 | 4 | 0.999986 | 24 / 24 / 0 | 286,866 |
| -DTC-CALI | 4 | 286,868 | 2 | 0 | 2 | 0.999993 | 24 / 24 / 0 | 286,868 |

## 3. Paired comparison on common rows

Common rows = labelled rows that received a prediction in **all 22** configurations: **268,755** (93.6853% of 286,870). Every configuration below is scored on exactly these rows.

| Config | Curves | Acc (common) | Bal. acc (common) | Macro-F1 (common) | Weighted-F1 (common) | Macro-F1 original | Change |
|---|---|---|---|---|---|---|---|
| all6 | 6 | 0.7170 | 0.4445 | 0.4343 | 0.7202 | 0.4220 | +0.0123 |
| -GR | 5 | 0.6021 | 0.2848 | 0.2849 | 0.5998 | 0.2835 | +0.0014 |
| -RHOB | 5 | 0.6849 | 0.2514 | 0.2638 | 0.6743 | 0.2568 | +0.0070 |
| -NPHI | 5 | 0.6870 | 0.3579 | 0.3570 | 0.6897 | 0.3467 | +0.0103 |
| -RDEP | 5 | 0.7081 | 0.3880 | 0.3980 | 0.7031 | 0.3917 | +0.0062 |
| -DTC | 5 | 0.6719 | 0.3553 | 0.3454 | 0.6599 | 0.3400 | +0.0054 |
| -CALI | 5 | 0.6701 | 0.3820 | 0.3824 | 0.6737 | 0.3745 | +0.0079 |
| -GR-RHOB | 4 | 0.5716 | 0.1359 | 0.1127 | 0.5597 | 0.1155 | -0.0028 |
| -GR-NPHI | 4 | 0.5448 | 0.1814 | 0.1882 | 0.5617 | 0.1880 | +0.0002 |
| -GR-RDEP | 4 | 0.5554 | 0.2429 | 0.2439 | 0.5707 | 0.2438 | +0.0002 |
| -GR-DTC | 4 | 0.6010 | 0.2394 | 0.2285 | 0.5783 | 0.2300 | -0.0015 |
| -GR-CALI | 4 | 0.4844 | 0.3077 | 0.2925 | 0.5407 | 0.2881 | +0.0044 |
| -RHOB-NPHI | 4 | 0.6674 | 0.1928 | 0.1816 | 0.6473 | 0.1753 | +0.0063 |
| -RHOB-RDEP | 4 | 0.6672 | 0.1990 | 0.2005 | 0.6518 | 0.1982 | +0.0022 |
| -RHOB-DTC | 4 | 0.6590 | 0.2464 | 0.2282 | 0.6280 | 0.2244 | +0.0039 |
| -RHOB-CALI | 4 | 0.6440 | 0.2140 | 0.2088 | 0.6345 | 0.2053 | +0.0035 |
| -NPHI-RDEP | 4 | 0.6608 | 0.3164 | 0.3283 | 0.6693 | 0.3230 | +0.0053 |
| -NPHI-DTC | 4 | 0.5787 | 0.3011 | 0.2986 | 0.6042 | 0.2924 | +0.0062 |
| -NPHI-CALI | 4 | 0.5429 | 0.2938 | 0.2419 | 0.5821 | 0.2373 | +0.0046 |
| -RDEP-DTC | 4 | 0.6233 | 0.2865 | 0.2311 | 0.6240 | 0.2290 | +0.0022 |
| -RDEP-CALI | 4 | 0.6678 | 0.3260 | 0.3141 | 0.6579 | 0.3110 | +0.0031 |
| -DTC-CALI | 4 | 0.5677 | 0.2710 | 0.2849 | 0.5806 | 0.2810 | +0.0039 |

Files: `dropout_accounting.csv`, `dropout_common_rows_metrics.csv` (also holds original values and changes for all four metrics), `dropout_audit_metadata.json`. The original `dropout_summary.csv`, `dropout_per_class.csv` and report are unchanged.
