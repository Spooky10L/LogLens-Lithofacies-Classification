"""Generate docs/CURVE_MAPPING_AND_UNITS.md from the code tables, so the documentation cannot drift from the software.

    python -m src.v2.reference_docs        # rewrites the file; a test fails if the committed file is stale
"""
from __future__ import annotations

from pathlib import Path

from ..force_v1 import FEATURES
from .curve_mapping import CANDIDATES, CONFIRM_ONLY, CONFLICT_WORDS, NOT_DEEP, SUPPORT_WORDS
from .sentinels import KNOWN_SENTINELS, MAX_CREDIBLE
from .units import NPHI_MATRIX_NOTE, RULES, TRAINING_UNITS

OUT = Path(__file__).resolve().parents[2] / "docs" / "CURVE_MAPPING_AND_UNITS.md"


def render() -> str:
    from .ui_helpers import UNIT_LABELS      # display names only (imports plotly)

    L = ["# Curve mapping and supported units", "",
         "_Generated from the code by `python -m src.v2.reference_docs`; a test fails if this file is out of date._", "",
         "LogLens v2 predicts from six inputs, always in the units the frozen v1 model was trained in. A curve in an uploaded LAS "
         "file is used only if its **identity** (mapping), its **unit** and its **values** are all trustworthy. Nothing is guessed: "
         "a unit is never inferred from the numbers, and an alias is never accepted without evidence and an explicit confirmation.", "",
         "## 1. Mapping classes", "",
         "| Class | Meaning | Used automatically? |", "|---|---|---|",
         "| `canonical` | The mnemonic is the training name (GR, RHOB, NPHI, RDEP, DTC, CALI) and the description does not contradict it | Yes, only if there is exactly one candidate **and** its unit is recognised |",
         "| `verified_alias` | An approved alias with all evidence present: recognised unit, a description that positively names the measurement, no contradiction | **No**: proposed with its evidence; you confirm it |",
         "| `unverified_alias` | An approved alias (or a curve you pick yourself) with missing evidence | **No**: needs an explicit selection and is accepted with a recorded warning |",
         "| `ambiguous_or_different` | Several candidates, a different measurement (for example SGR/CGR), or a contradicting description | **No**: needs an explicit selection |", "",
         "A confirmed alias can never override a contradictory declared unit, a refused resistivity, or a held-back curve.", "",
         "## 2. Candidate mnemonics (matching ignores case and lasio's `:1` duplicate suffix)", "",
         "| Feature | Training unit | Canonical | Approved aliases | Needs explicit confirmation only | Description must support (any of) | Description must not contain |",
         "|---|---|---|---|---|---|---|"]
    for f in FEATURES:
        c = CANDIDATES[f]
        L.append(f"| {f} | {TRAINING_UNITS[f]} | `{c[0]}` | {', '.join(f'`{x}`' for x in c[1:]) or '-'} | "
                 f"{', '.join(f'`{x}`' for x in CONFIRM_ONLY.get(f, [])) or '-'} | {', '.join(SUPPORT_WORDS[f]).lower()} | "
                 f"{', '.join(CONFLICT_WORDS[f]).lower()} |")
    L += ["", f"**Never RDEP (shallow or medium resistivity):** {', '.join(f'`{x}`' for x in sorted(NOT_DEEP))}. These are listed, refused as a "
          "selection for RDEP, and never offered.", "",
          "**Never model inputs (held back):** the lithology/facies label, the label confidence, and depth/location curves "
          "(for example `DEPTH_MD`, `TVD`, `X_LOC`, `Y_LOC`, `Z_LOC`).", "",
          "## 3. Supported unit conversions", "",
          "Units are compared after normalising the spelling (case, spaces, dots, hyphens, µ/μ, ³). Anything not listed is not converted: "
          "an unrecognised unit must be confirmed (only where the file declared no usable unit), a unit that belongs to another measurement is "
          "blocked, and for GR every unit other than gAPI/API is blocked.", "",
          "| Feature | Accepted unit spelling (normalised key) | Shown as | Rule |", "|---|---|---|---|"]
    for f in FEATURES:
        for key, rule in RULES[f].items():
            L.append(f"| {f} | `{key}` | {UNIT_LABELS.get(key, key.lower())} | {rule.formula} |")
    L += ["", "### Notes", "",
          "- **GR:** `API` is treated as gAPI (same unit). Counts per second and other tool-specific units are blocked: there is no "
          "physically justified conversion.",
          "- **RDEP:** conductivity (`MS/M`, `MMHO/M`) is converted with 1000 / conductivity for positive values; zero or negative "
          "conductivity becomes NaN. A conductivity curve is accepted for RDEP only because its unit says it is conductivity.",
          f"- **NPHI:** {NPHI_MATRIX_NOTE}",
          "- **Missing or placeholder units** (`''`, `_`, `UNITLESS`, ...) are never assumed to equal the training unit. You may confirm one "
          "of the accepted units for that curve; the confirmation is recorded in the run manifest.", "",
          "## 4. Suspected NULL values (sentinels)", "",
          "The LAS header declares the NULL value, and only that value becomes NaN when a file is read. Other numbers that look like NULL markers "
          f"({', '.join(f'{s:g}' for s in KNOWN_SENTINELS)}) are screened **before** unit conversion, in a copy of the data (the raw values are "
          "never modified and no row is deleted):", "",
          "- **Confident** (value <= -999, or a positive marker above the largest credible reading below): set unavailable in the model input.",
          "- **Ambiguous** (a real reading could equal it): the whole curve is unavailable until you review it as `null` or `measurement`.", "",
          "| Feature | Largest credible raw value (any accepted unit) |", "|---|---|"]
    for f in FEATURES:
        L.append(f"| {f} | {MAX_CREDIBLE[f]:g} |")
    L += ["", "These limits are provisional engineering margins, not fitted to data.", ""]
    return "\n".join(L)


def main():
    OUT.write_text(render())
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
