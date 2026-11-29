# Curve mapping and supported units

_Generated from the code by `python -m src.v2.reference_docs`; a test fails if this file is out of date._

LogLens v2 predicts from six inputs, always in the units the frozen v1 model was trained in. A curve in an uploaded LAS file is used only if its **identity** (mapping), its **unit** and its **values** are all trustworthy. Nothing is guessed: a unit is never inferred from the numbers, and an alias is never accepted without evidence and an explicit confirmation.

## 1. Mapping classes

| Class | Meaning | Used automatically? |
|---|---|---|
| `canonical` | The mnemonic is the training name (GR, RHOB, NPHI, RDEP, DTC, CALI) and the description does not contradict it | Yes, only if there is exactly one candidate **and** its unit is recognised |
| `verified_alias` | An approved alias with all evidence present: recognised unit, a description that positively names the measurement, no contradiction | **No**: proposed with its evidence; you confirm it |
| `unverified_alias` | An approved alias (or a curve you pick yourself) with missing evidence | **No**: needs an explicit selection and is accepted with a recorded warning |
| `ambiguous_or_different` | Several candidates, a different measurement (for example SGR/CGR), or a contradicting description | **No**: needs an explicit selection |

A confirmed alias can never override a contradictory declared unit, a refused resistivity, or a held-back curve.

## 2. Candidate mnemonics (matching ignores case and lasio's `:1` duplicate suffix)

| Feature | Training unit | Canonical | Approved aliases | Needs explicit confirmation only | Description must support (any of) | Description must not contain |
|---|---|---|---|---|---|---|
| GR | gAPI | `GR` | `GRC`, `GAMMA` | `SGR`, `CGR` | gamma | spectral, sgr, cgr, no uranium, uranium free, thorium, potassium |
| RHOB | g/cm3 | `RHOB` | `RHOZ`, `DEN` | - | density | correction, drho, delta |
| NPHI | v/v | `NPHI` | `NPOR`, `TNPH` | - | neutron, porosity | count, ratio |
| RDEP | ohm.m | `RDEP` | `ILD`, `LLD`, `AT90` | - | deep | shallow, medium, micro, flushed, invaded |
| DTC | us/ft | `DTC` | `DT`, `AC` | - | sonic, slowness, compressional, transit | shear, dts, stoneley |
| CALI | inch | `CALI` | `CAL`, `HCAL` | - | caliper, hole diameter, hole size | bit size, bitsize |

**Never RDEP (shallow or medium resistivity):** `AT10`, `AT20`, `AT30`, `AT60`, `ILM`, `LLS`, `MSFL`, `RLL3`, `RM`, `RMED`, `RS`, `RSHA`, `RXO`. These are listed, refused as a selection for RDEP, and never offered.

**Never model inputs (held back):** the lithology/facies label, the label confidence, and depth/location curves (for example `DEPTH_MD`, `TVD`, `X_LOC`, `Y_LOC`, `Z_LOC`).

## 3. Supported unit conversions

Units are compared after normalising the spelling (case, spaces, dots, hyphens, µ/μ, ³). Anything not listed is not converted: an unrecognised unit must be confirmed (only where the file declared no usable unit), a unit that belongs to another measurement is blocked, and for GR every unit other than gAPI/API is blocked.

| Feature | Accepted unit spelling (normalised key) | Shown as | Rule |
|---|---|---|---|
| GR | `GAPI` | gAPI | identity (spelling only) |
| GR | `API` | API (treated as gAPI) | identity (API gamma-ray unit; 'g' only marks gamma) |
| RHOB | `G/CM3` | g/cm³ | identity (spelling only) |
| RHOB | `G/CC` | g/cc | identity (spelling only) |
| RHOB | `G/C3` | g/c3 | identity (spelling only) |
| RHOB | `GM/CC` | gm/cc | identity (spelling only) |
| RHOB | `GM/CM3` | gm/cm³ | identity (spelling only) |
| RHOB | `GM/C3` | gm/c3 | identity (spelling only) |
| RHOB | `KG/M3` | kg/m³ | g/cm3 = kg/m3 / 1000 |
| NPHI | `V/V` | v/v | identity (spelling only) |
| NPHI | `M3/M3` | m³/m³ | identity (spelling only) |
| NPHI | `CM3/CM3` | cm³/cm³ | identity (spelling only) |
| NPHI | `CC/CC` | cc/cc | identity (spelling only) |
| NPHI | `FRAC` | fraction | identity (spelling only) |
| NPHI | `DEC` | decimal | identity (spelling only) |
| NPHI | `FRACTION` | fraction | identity (spelling only) |
| NPHI | `DECIMAL` | decimal | identity (spelling only) |
| NPHI | `%` | % (percent) | v/v = % / 100 |
| NPHI | `PU` | pu (porosity units) | v/v = pu / 100 |
| NPHI | `PERCENT` | percent | v/v = % / 100 |
| NPHI | `PCT` | pct (percent) | v/v = % / 100 |
| NPHI | `V/V%` | v/v % (percent) | v/v = % / 100 |
| RDEP | `OHMM` | Ω·m | identity (spelling only) |
| RDEP | `OHM/M` | ohm/m | identity (written ohm/m) |
| RDEP | `MS/M` | mS/m (conductivity) | ohm.m = 1000 / (mS/m), conductivity > 0 only |
| RDEP | `MMHO/M` | mmho/m (conductivity) | ohm.m = 1000 / (mmho/m), conductivity > 0 only |
| DTC | `US/FT` | µs/ft | identity (spelling only) |
| DTC | `USEC/FT` | µsec/ft | identity (spelling only) |
| DTC | `US/F` | µs/ft (written US/F) | identity (spelling only) |
| DTC | `USFT` | µs/ft (written USFT) | identity (spelling only) |
| DTC | `MICROSEC/FT` | microsec/ft | identity (spelling only) |
| DTC | `US/M` | µs/m | us/ft = us/m * 0.3048 |
| DTC | `USEC/M` | µsec/m | us/ft = us/m * 0.3048 |
| DTC | `MICROSEC/M` | microsec/m | us/ft = us/m * 0.3048 |
| CALI | `IN` | in | identity (spelling only) |
| CALI | `INCH` | inch | identity (spelling only) |
| CALI | `INCHES` | inches | identity (spelling only) |
| CALI | `"` | inch (") | identity (spelling only) |
| CALI | `MM` | mm | in = mm / 25.4 |
| CALI | `CM` | cm | in = cm / 2.54 |

### Notes

- **GR:** `API` is treated as gAPI (same unit). Counts per second and other tool-specific units are blocked: there is no physically justified conversion.
- **RDEP:** conductivity (`MS/M`, `MMHO/M`) is converted with 1000 / conductivity for positive values; zero or negative conductivity becomes NaN. A conductivity curve is accepted for RDEP only because its unit says it is conductivity.
- **NPHI:** NPHI matrix scale (limestone/sandstone/dolomite) is not harmonised: unit conversion does not change it and the training data does not state it in the curve header.
- **Missing or placeholder units** (`''`, `_`, `UNITLESS`, ...) are never assumed to equal the training unit. You may confirm one of the accepted units for that curve; the confirmation is recorded in the run manifest.

## 4. Suspected NULL values (sentinels)

The LAS header declares the NULL value, and only that value becomes NaN when a file is read. Other numbers that look like NULL markers (-99999, -9999.25, -9999, -999.25, -999, 999, 999.25, 9999, 9999.25, 99999) are screened **before** unit conversion, in a copy of the data (the raw values are never modified and no row is deleted):

- **Confident** (value <= -999, or a positive marker above the largest credible reading below): set unavailable in the model input.
- **Ambiguous** (a real reading could equal it): the whole curve is unavailable until you review it as `null` or `measurement`.

| Feature | Largest credible raw value (any accepted unit) |
|---|---|
| GR | 1500 |
| RHOB | 5000 |
| NPHI | 100 |
| RDEP | 100000 |
| DTC | 2000 |
| CALI | 1000 |

These limits are provisional engineering margins, not fitted to data.
