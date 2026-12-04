# LogLens v2: curve-dropout sensitivity analysis (frozen v1 model)

**This is a sensitivity analysis, not an independent validation.** It uses the 24 v1 held-out wells whose results were already reported. The provisional four-of-six rule was fixed beforehand and was **not** tuned, confirmed or adjusted using these numbers. The model was not retrained. Data: FORCE 2020 public benchmark (own well-wise split, not official FORCE scoring).

- Model SHA-256: `042d926c26ef2fa1...` (frozen, verified before loading)
- Evaluation rows: 286,870 labelled depth samples in 24 wells, identical in all 22 configurations.
- Dropout = the curve(s) made unavailable (NaN) in the prepared input; labels are reattached only after prediction.
- Baseline parity with the saved v1 predictions: 286,869 scored rows identical = True; 1 labelled row(s) have no usable measurement and are flagged instead of predicted (v1 gave them a median-imputed guess), so the baseline differs from the published v1 metrics only at the 6th decimal.
- Scores are over predicted labelled rows; coverage is the share of labelled rows that received a prediction. Macro metrics average the classes present in the truth of the evaluated rows (Basement is *not scorable*, never 0).

## Summary (22 configurations)

| Config | Curves | Wells | Coverage | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 | Macro-F1 vs all6 |
|---|---|---|---|---|---|---|---|---|
| all6 | 6 | 24/24 | 1.0000 | 0.6786 | 0.4346 | 0.4220 | 0.6924 | +0.0000 |
| -GR | 5 | 24/24 | 0.9938 | 0.5744 | 0.2832 | 0.2835 | 0.5859 | -0.1385 |
| -RHOB | 5 | 24/24 | 1.0000 | 0.6486 | 0.2465 | 0.2568 | 0.6517 | -0.1652 |
| -NPHI | 5 | 24/24 | 1.0000 | 0.6505 | 0.3500 | 0.3467 | 0.6645 | -0.0753 |
| -RDEP | 5 | 24/24 | 1.0000 | 0.6879 | 0.3812 | 0.3917 | 0.6901 | -0.0303 |
| -DTC | 5 | 24/24 | 1.0000 | 0.6363 | 0.3509 | 0.3400 | 0.6386 | -0.0820 |
| -CALI | 5 | 24/24 | 1.0000 | 0.6347 | 0.3736 | 0.3745 | 0.6500 | -0.0475 |
| -GR-RHOB | 4 | 24/24 | 0.9938 | 0.5456 | 0.1359 | 0.1155 | 0.5501 | -0.3065 |
| -GR-NPHI | 4 | 24/24 | 0.9938 | 0.5203 | 0.1812 | 0.1880 | 0.5483 | -0.2340 |
| -GR-RDEP | 4 | 24/24 | 0.9381 | 0.5547 | 0.2425 | 0.2438 | 0.5703 | -0.1782 |
| -GR-DTC | 4 | 24/24 | 0.9938 | 0.5733 | 0.2391 | 0.2300 | 0.5675 | -0.1920 |
| -GR-CALI | 4 | 24/24 | 0.9930 | 0.4638 | 0.3024 | 0.2881 | 0.5223 | -0.1339 |
| -RHOB-NPHI | 4 | 24/24 | 1.0000 | 0.6321 | 0.1882 | 0.1753 | 0.6265 | -0.2467 |
| -RHOB-RDEP | 4 | 24/24 | 1.0000 | 0.6496 | 0.1965 | 0.1982 | 0.6428 | -0.2238 |
| -RHOB-DTC | 4 | 24/24 | 1.0000 | 0.6243 | 0.2426 | 0.2244 | 0.6101 | -0.1977 |
| -RHOB-CALI | 4 | 24/24 | 1.0000 | 0.6102 | 0.2105 | 0.2053 | 0.6156 | -0.2167 |
| -NPHI-RDEP | 4 | 24/24 | 1.0000 | 0.6436 | 0.3108 | 0.3230 | 0.6581 | -0.0990 |
| -NPHI-DTC | 4 | 24/24 | 1.0000 | 0.5491 | 0.2965 | 0.2924 | 0.5828 | -0.1296 |
| -NPHI-CALI | 4 | 24/24 | 1.0000 | 0.5155 | 0.2872 | 0.2373 | 0.5623 | -0.1847 |
| -RDEP-DTC | 4 | 24/24 | 0.9994 | 0.6088 | 0.2841 | 0.2290 | 0.6160 | -0.1931 |
| -RDEP-CALI | 4 | 24/24 | 1.0000 | 0.6501 | 0.3201 | 0.3110 | 0.6490 | -0.1110 |
| -DTC-CALI | 4 | 24/24 | 1.0000 | 0.5387 | 0.2676 | 0.2810 | 0.5627 | -0.1411 |

## Largest and smallest changes in macro-F1 (descriptive only)

Largest drops: -GR-RHOB (-0.307); -RHOB-NPHI (-0.247); -GR-NPHI (-0.234); -RHOB-RDEP (-0.224); -RHOB-CALI (-0.217).
Smallest drops: -NPHI-RDEP (-0.099); -DTC (-0.082); -NPHI (-0.075); -CALI (-0.048); -RDEP (-0.030).
No acceptability cutoff is defined here. Judging a combination 'unacceptable' needs a criterion fixed in advance and an independent evaluation; this table cannot set the four-of-six rule.

## Per-class F1 (rows = configuration; `n/a` = not scorable)

| Config | Sandstone | Sandstone/Shale | Shale | Marl | Dolomite | Limestone | Chalk | Halite | Anhydrite | Tuff | Coal | Basement |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all6 | 0.6232 | 0.3083 | 0.8237 | 0.2391 | 0.0000 | 0.4149 | 0.5244 | 0.0679 | 0.9033 | 0.2043 | 0.5331 | n/a |
| -GR | 0.3845 | 0.1435 | 0.7718 | 0.1320 | 0.0000 | 0.1392 | 0.0017 | 0.0000 | 0.9082 | 0.0607 | 0.5773 | n/a |
| -RHOB | 0.4993 | 0.1912 | 0.8136 | 0.0837 | 0.0000 | 0.4567 | 0.3692 | 0.0000 | 0.0000 | 0.0244 | 0.3873 | n/a |
| -NPHI | 0.5522 | 0.2849 | 0.8093 | 0.2207 | 0.0041 | 0.4580 | 0.0870 | 0.0000 | 0.9038 | 0.1300 | 0.3641 | n/a |
| -RDEP | 0.6152 | 0.2006 | 0.8394 | 0.2697 | 0.0208 | 0.4063 | 0.4438 | 0.0679 | 0.8553 | 0.1754 | 0.4146 | n/a |
| -DTC | 0.5365 | 0.1605 | 0.7924 | 0.1020 | 0.0000 | 0.4501 | 0.2446 | 0.0000 | 0.8918 | 0.0016 | 0.5603 | n/a |
| -CALI | 0.5444 | 0.2092 | 0.7957 | 0.0931 | 0.0000 | 0.4157 | 0.5091 | 0.0343 | 0.9272 | 0.1264 | 0.4645 | n/a |
| -GR-RHOB | 0.3500 | 0.0965 | 0.7488 | 0.0482 | 0.0000 | 0.0238 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0033 | n/a |
| -GR-NPHI | 0.3411 | 0.1156 | 0.7178 | 0.1003 | 0.0054 | 0.3021 | 0.0656 | 0.0000 | 0.1292 | 0.0018 | 0.2893 | n/a |
| -GR-RDEP | 0.3837 | 0.0961 | 0.7602 | 0.1007 | 0.0000 | 0.1733 | 0.0000 | 0.0000 | 0.9207 | 0.0710 | 0.1760 | n/a |
| -GR-DTC | 0.3798 | 0.0962 | 0.7570 | 0.0780 | 0.0000 | 0.1342 | 0.0000 | 0.0000 | 0.7971 | 0.0000 | 0.2877 | n/a |
| -GR-CALI | 0.5010 | 0.2508 | 0.6228 | 0.0560 | 0.0000 | 0.4163 | 0.0000 | 0.0000 | 0.9402 | 0.0769 | 0.3055 | n/a |
| -RHOB-NPHI | 0.4393 | 0.2020 | 0.7979 | 0.0094 | 0.0000 | 0.4730 | 0.0000 | 0.0000 | 0.0000 | 0.0068 | 0.0000 | n/a |
| -RHOB-RDEP | 0.4686 | 0.1231 | 0.8235 | 0.0964 | 0.0000 | 0.4164 | 0.2505 | 0.0000 | 0.0000 | 0.0019 | 0.0000 | n/a |
| -RHOB-DTC | 0.4230 | 0.1332 | 0.7953 | 0.0018 | 0.0000 | 0.3339 | 0.0000 | 0.0000 | 0.7158 | 0.0000 | 0.0648 | n/a |
| -RHOB-CALI | 0.4509 | 0.1123 | 0.7834 | 0.0240 | 0.0000 | 0.4452 | 0.4289 | 0.0000 | 0.0000 | 0.0006 | 0.0131 | n/a |
| -NPHI-RDEP | 0.5040 | 0.2188 | 0.8190 | 0.1796 | 0.1577 | 0.4745 | 0.0954 | 0.0000 | 0.9159 | 0.1212 | 0.0666 | n/a |
| -NPHI-DTC | 0.4268 | 0.2339 | 0.7324 | 0.1726 | 0.0012 | 0.3066 | 0.0257 | 0.0000 | 0.9007 | 0.0000 | 0.4169 | n/a |
| -NPHI-CALI | 0.4406 | 0.1343 | 0.7175 | 0.1087 | 0.0000 | 0.3006 | 0.0178 | 0.0000 | 0.8006 | 0.0745 | 0.0163 | n/a |
| -RDEP-DTC | 0.5396 | 0.1279 | 0.7780 | 0.0326 | 0.0198 | 0.3324 | 0.2221 | 0.0000 | 0.2744 | 0.0000 | 0.1918 | n/a |
| -RDEP-CALI | 0.5278 | 0.0906 | 0.8208 | 0.0780 | 0.0000 | 0.3888 | 0.4085 | 0.0343 | 0.8943 | 0.1780 | 0.0000 | n/a |
| -DTC-CALI | 0.4825 | 0.0950 | 0.7063 | 0.0000 | 0.0000 | 0.4195 | 0.1611 | 0.0000 | 0.9205 | 0.0370 | 0.2687 | n/a |

Full per-class precision, recall, F1, support and predicted counts: `dropout_per_class.csv`; all summary columns: `dropout_summary.csv`; run record: `dropout_metadata.json`.
