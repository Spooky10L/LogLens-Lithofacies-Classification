# LogLens v2: QC reference thresholds

Descriptive ranges used **only to raise warnings** about uploaded curves. They never change a value or a unit.

- Computed from the **94 v1 training wells only**; the 24 held-out validation wells are excluded (never opened, and the code refuses to run if the lists overlap).
- Scope: ALL usable depth samples (labelled or not) of the v1 TRAINING wells, read from the original LAS files; lithology/confidence curves are never read.
- **1,880,198 depth rows** were considered in total. The lithology target is not used to filter samples.
- Cleaning: declared NULL -> NaN; units verified as identity with training units; suspected sentinels screened (src.v2.sentinels); then force_v1.clean_values (non-positive RHOB/RDEP/DTC/CALI -> NaN).
- Method: numpy.percentile, linear interpolation, over valid samples pooled across wells; NaN ignored.
- Interpretation: descriptive ranges of these 94 FORCE 2020 wells (Norwegian Sea, public benchmark); NOT universal geological or physical limits. Wells from other basins may legitimately fall outside these ranges.
- Reference data type: **public benchmark** (FORCE 2020; CC BY 4.0, see README).

| Feature | Unit | P1 | P99 | min | max | valid samples |
|---|---|---|---|---|---|---|
| GR | gAPI | 9.3663 | 192.5508 | -15.6282 | 1141.2921 | 1,846,322 |
| RHOB | g/cm3 | 1.5549 | 2.6988 | 0.0032 | 3.4578 | 1,127,705 |
| NPHI | v/v | 0.0437 | 0.6122 | -0.0567 | 0.9876 | 812,095 |
| RDEP | ohm.m | 0.4124 | 79.4739 | 0.0001 | 1999.9971 | 1,787,513 |
| DTC | us/ft | 60.0577 | 180.4136 | 0.0937 | 320.4789 | 1,456,722 |
| CALI | inch | 7.9261 | 22.6184 | 2.3408 | 32.1111 | 1,174,117 |

Where the other depth rows went (per feature):

| Feature | depth rows | null / absent | sentinel set unavailable | non-positive removed | valid |
|---|---|---|---|---|---|
| GR | 1,880,198 | 33,876 | 0 | 0 | 1,846,322 |
| RHOB | 1,880,198 | 730,583 | 0 | 21,910 | 1,127,705 |
| NPHI | 1,880,198 | 1,068,103 | 0 | 0 | 812,095 |
| RDEP | 1,880,198 | 92,685 | 0 | 0 | 1,787,513 |
| DTC | 1,880,198 | 414,437 | 0 | 9,039 | 1,456,722 |
| CALI | 1,880,198 | 706,081 | 0 | 0 | 1,174,117 |

## Warning criterion (provisional)

A curve gets a warning when at least **30%** of its converted valid values (minimum 50 samples) fall outside [P1, P99]. PROVISIONAL: chosen by judgement, not validated or calibrated; a clean in-distribution well has about 2 % outside by construction.

Machine-readable copy: `models/v1/qc_reference_thresholds.json`. Regenerate with `python -m src.v2.reference_stats`.
