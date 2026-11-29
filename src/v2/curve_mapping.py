"""Curve mapping: which curve in an uploaded LAS plays the role of GR, RHOB, NPHI, RDEP, DTC, CALI?

Petroleum-engineering background
--------------------------------
Vendors name the same measurement differently (RHOB/RHOZ/DEN), and similar-looking names can be
physically different measurements. The model was trained on a specific meaning for each input:
    GR   total gamma ray                      RDEP  DEEP resistivity (deep investigation)
    RHOB bulk density                         DTC   compressional sonic slowness
    NPHI neutron porosity                     CALI  caliper (borehole diameter)
Using a shallow resistivity as RDEP, or a uranium-free CGR as GR, changes the input silently.
So an alias is only a CANDIDATE, never an equivalence.

Mapping classes (every candidate gets exactly one, with its evidence)
----------------------------------------------------------------------
* canonical             mnemonic is the training name (GR, RHOB, NPHI, RDEP, DTC, CALI), description does not
                        contradict it. ONLY this class can be accepted automatically, and only when exactly one
                        candidate exists AND its unit is recognised for the feature (units.py).
* verified_alias        approved alias AND all three evidence checks pass: unit recognised, description positively
                        names the measurement, no contradiction. NOT automatic: status `needs_confirmation`,
                        the evidence is shown and the user confirms by selecting it.
* unverified_alias      approved alias (or a curve the user picks) with missing evidence (unit not recognised,
                        description silent). Needs explicit selection; accepted with a recorded warning.
* ambiguous_or_different  several candidates, SGR/CGR-type "different measurement", or a contradicting
                        description. Needs explicit selection.
Mnemonic or description similarity alone never makes two measurements equivalent.

Other rules
-----------
* Deep vs shallow resistivity: RMED, RSHA, RXO, LLS, ILM, AT10.. etc. are recognised as
  NOT deep. They are never offered for RDEP and a user selection of them is refused.
* SGR (spectral total) and CGR (computed, uranium-free) are never auto-accepted for GR: they are
  offered only as options that need explicit confirmation.
* Curves held back by las_io (lithology/facies, confidence, depth/location proxies) can never be mapped.
* One curve cannot serve two features.
* Every curve is accounted for: mapped, held back, or reported as unused/unmapped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..force_v1 import FEATURES
from .las_io import LasFile, base_mnemonic
from .units import decide_unit, is_recognised_for

# Approved candidate mnemonics (the project owner's initial list). "first" = the training name.
CANDIDATES = {
    "GR": ["GR", "GRC", "GAMMA"],
    "RHOB": ["RHOB", "RHOZ", "DEN"],
    "NPHI": ["NPHI", "NPOR", "TNPH"],
    "RDEP": ["RDEP", "ILD", "LLD", "AT90"],
    "DTC": ["DTC", "DT", "AC"],
    "CALI": ["CALI", "CAL", "HCAL"],
}
# Offered only with explicit user confirmation, never automatically.
CONFIRM_ONLY = {"GR": ["SGR", "CGR"]}
# Resistivities that are NOT deep: refused for RDEP.
NOT_DEEP = {"RMED", "RSHA", "RXO", "LLS", "ILM", "MSFL", "AT10", "AT20", "AT30", "AT60", "RLL3", "RS", "RM"}

# Words that POSITIVELY support a feature in a curve description (one needed; RDEP also needs "DEEP").
SUPPORT_WORDS = {
    "GR": ["GAMMA"], "RHOB": ["DENSITY"], "NPHI": ["NEUTRON", "POROSITY"],
    "RDEP": ["DEEP"], "DTC": ["SONIC", "SLOWNESS", "COMPRESSIONAL", "TRANSIT"], "CALI": ["CALIPER", "HOLE DIAMETER", "HOLE SIZE"],
}

# Description words that contradict a feature (upper-case substring match).
CONFLICT_WORDS = {
    "GR": ["SPECTRAL", "SGR", "CGR", "NO URANIUM", "URANIUM FREE", "THORIUM", "POTASSIUM"],
    "RHOB": ["CORRECTION", "DRHO", "DELTA"],
    "NPHI": ["COUNT", "RATIO"],
    "RDEP": ["SHALLOW", "MEDIUM", "MICRO", "FLUSHED", "INVADED"],
    "DTC": ["SHEAR", "DTS", "STONELEY"],
    "CALI": ["BIT SIZE", "BITSIZE"],
}
NPHI_MATRIX_WORDS = {"SANDSTONE": "sandstone", "LIMESTONE": "limestone", "DOLOMITE": "dolomite",
                     " SS": "sandstone", " LS": "limestone", " DOL": "dolomite"}


class MappingError(ValueError):
    """A selection is not allowed (held-back curve, known-shallow resistivity, duplicate use)."""


@dataclass
class Candidate:
    mnemonic: str
    unit: str
    description: str
    tier: str                    # "canonical" | "alias" | "confirm_only" (how the mnemonic was listed)
    conflicts: list[str] = field(default_factory=list)
    unit_recognised: bool = False
    matrix_hint: str | None = None
    mapping_class: str = ""      # canonical | verified_alias | unverified_alias | ambiguous_or_different
    evidence: dict = field(default_factory=dict)          # check name -> passed?
    missing_evidence: list[str] = field(default_factory=list)


@dataclass
class FeatureMapping:
    feature: str
    status: str                  # accepted | needs_confirmation | needs_selection | not_found
    selected: str | None = None
    source: str = ""             # "auto" | "user"
    mapping_class: str = ""      # class of the accepted/proposed curve
    evidence: dict = field(default_factory=dict)
    proposed: str | None = None  # verified alias waiting for the user's confirmation
    candidates: list[Candidate] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class MappingResult:
    features: dict[str, FeatureMapping]
    unmapped_curves: list[str]       # measurement curves not used as any feature
    held_back: list[str]             # never inputs (target / confidence / depth-location proxies)
    not_deep_resistivity: list[str]  # resistivity-like curves explicitly refused for RDEP

    @property
    def selected(self) -> dict[str, str]:
        return {f: m.selected for f, m in self.features.items() if m.selected}

    @property
    def needs_confirmation(self) -> list[str]:
        return [f for f, m in self.features.items() if m.status == "needs_confirmation"]

    @property
    def pending(self) -> list[str]:
        return [f for f, m in self.features.items() if m.status in ("needs_selection", "needs_confirmation")]

    @property
    def needs_selection(self) -> list[str]:
        return [f for f, m in self.features.items() if m.status == "needs_selection"]

    @property
    def not_found(self) -> list[str]:
        return [f for f, m in self.features.items() if m.status == "not_found"]

    def metadata(self) -> dict:
        return {"features": {f: {"status": m.status, "selected": m.selected, "source": m.source,
                                 "mapping_class": m.mapping_class, "evidence": m.evidence, "proposed": m.proposed,
                                 "reasons": m.reasons, "warnings": m.warnings,
                                 "candidates": [c.__dict__ for c in m.candidates]} for f, m in self.features.items()},
                "unmapped_curves": self.unmapped_curves, "held_back": self.held_back,
                "not_deep_resistivity": self.not_deep_resistivity}


def _conflicts(feature: str, descr: str) -> list[str]:
    d = descr.upper()
    return [w for w in CONFLICT_WORDS[feature] if w in d]


def _matrix_hint(descr: str) -> str | None:
    d = " " + descr.upper()
    hits = sorted({v for k, v in NPHI_MATRIX_WORDS.items() if k in d})
    return "/".join(hits) if hits else None


def classify_curve(feature: str, mnemonic: str, unit: str, description: str) -> Candidate:
    """Assign one mapping class with its evidence. Works for any curve (also user-picked, unlisted ones)."""
    b = base_mnemonic(mnemonic)
    approved = CANDIDATES[feature]
    tier = ("canonical" if b == approved[0] else "alias") if b in approved else \
           ("confirm_only" if b in CONFIRM_ONLY.get(feature, []) else "unlisted")
    c = Candidate(mnemonic=mnemonic, unit=unit, description=description, tier=tier,
                  conflicts=_conflicts(feature, description), unit_recognised=is_recognised_for(feature, unit))
    if feature == "NPHI":
        c.matrix_hint = _matrix_hint(description)
    d = description.upper()
    support = [w for w in SUPPORT_WORDS[feature] if w in d]
    c.evidence = {"mnemonic_in_approved_list": tier in ("canonical", "alias"), "unit_recognised": c.unit_recognised,
                  "description_supports": bool(support), "description_has_no_contradiction": not c.conflicts}
    if tier == "confirm_only" or c.conflicts:
        c.mapping_class = "ambiguous_or_different"
    elif tier == "canonical":
        c.mapping_class = "canonical"
    elif tier == "alias" and c.unit_recognised and support:
        c.mapping_class = "verified_alias"
    else:
        c.mapping_class = "unverified_alias"
    c.missing_evidence = [k for k, v in c.evidence.items() if not v]
    return c


def find_candidates(las: LasFile, feature: str) -> list[Candidate]:
    units, descr = las.units(), las.descriptions()
    approved = CANDIDATES[feature] + CONFIRM_ONLY.get(feature, [])
    return [classify_curve(feature, n, units.get(n, ""), descr.get(n, ""))
            for n in las.curves.columns if base_mnemonic(n) in approved]


def _decide(feature: str, cands: list[Candidate]) -> FeatureMapping:
    fm = FeatureMapping(feature=feature, status="not_found", candidates=cands)
    if not cands:
        fm.reasons.append(f"no curve with an approved {feature} mnemonic ({', '.join(CANDIDATES[feature])})")
        return fm
    fm.status = "needs_selection"
    plain = [c for c in cands if c.tier != "confirm_only"]
    extra = [c.mnemonic for c in cands if c.tier == "confirm_only"]
    if len(plain) > 1 or (len(cands) > 1 and not plain):
        fm.mapping_class = "ambiguous_or_different"
        fm.reasons.append("several candidate curves: " + ", ".join(c.mnemonic for c in cands) + "; choose one explicitly")
        return fm
    c = plain[0] if plain else cands[0]
    fm.mapping_class, fm.evidence = c.mapping_class, c.evidence
    if plain and extra:   # e.g. GR plus SGR/CGR: the plain GR is used, the others are reported, never swapped in
        fm.warnings.append(f"also present but NOT used: {', '.join(extra)} (different gamma-ray measurement; select explicitly to use)")
    if c.mapping_class == "ambiguous_or_different":
        why = (f"{c.mnemonic} is a different {feature}-type measurement; explicit confirmation required" if c.tier == "confirm_only"
               else f"description {c.description!r} contradicts {feature} (matched: {', '.join(c.conflicts)})")
        fm.reasons.append(why)
    elif c.mapping_class == "canonical":
        if c.unit_recognised:
            fm.status, fm.selected, fm.source = "accepted", c.mnemonic, "auto"
            fm.reasons.append(f"canonical mnemonic {c.mnemonic}, single candidate, unit {c.unit!r} recognised, no contradiction")
        else:
            why = decide_unit(feature, c.unit)[0]
            fm.reasons.append(f"canonical {c.mnemonic} but unit {c.unit!r}: {why.reason} [{why.status}]; select the curve explicitly to continue")
    elif c.mapping_class == "verified_alias":
        fm.status, fm.proposed = "needs_confirmation", c.mnemonic
        fm.reasons.append(f"verified alias {c.mnemonic} (all evidence passed) - aliases are never automatic; confirm by selecting it")
    else:
        fm.reasons.append(f"unverified alias {c.mnemonic}; missing evidence: {', '.join(c.missing_evidence)}; explicit confirmation required")
    return fm


def resolve_mapping(las: LasFile, user_choices: dict[str, str] | None = None) -> MappingResult:
    """Propose mappings; apply explicit user choices (feature -> mnemonic) after validating them."""
    user_choices = user_choices or {}
    feats = {f: _decide(f, find_candidates(las, f)) for f in FEATURES}

    for f, m in user_choices.items():
        if f not in FEATURES:
            raise MappingError(f"unknown feature {f!r}")
        if m in las.held_back.columns:
            raise MappingError(f"{m!r} is held back (lithology/facies, confidence or depth/location) and can never be a model input")
        if m not in las.curves.columns:
            raise MappingError(f"{m!r} is not a measurement curve in this file (available: {list(las.curves.columns)})")
        b = base_mnemonic(m)
        if f == "RDEP" and (b in NOT_DEEP or _conflicts("RDEP", las.descriptions().get(m, ""))):
            raise MappingError(f"{m!r} is a shallow/medium resistivity (or described as such); RDEP must be DEEP resistivity")
        fm = feats[f]
        chosen = classify_curve(f, m, las.units().get(m, ""), las.descriptions().get(m, ""))
        fm.status, fm.selected, fm.source, fm.proposed = "accepted", m, "user", None
        fm.mapping_class, fm.evidence = chosen.mapping_class, chosen.evidence
        fm.reasons.append(f"selected by the user: {m} (class {chosen.mapping_class})")
        if chosen.mapping_class != "canonical" and chosen.mapping_class != "verified_alias":
            fm.warnings.append(f"{m} accepted on explicit user confirmation although evidence is incomplete "
                               f"({chosen.mapping_class}; missing: {', '.join(chosen.missing_evidence) or 'n/a'})")
        if chosen.conflicts:
            fm.warnings.append(f"user-selected {m} has a description that suggests a different measurement ({', '.join(chosen.conflicts)})")
        if b in CONFIRM_ONLY.get(f, []):
            fm.warnings.append(f"{m} is not the plain {f} measurement; accepted on explicit user confirmation")
        if f == "NPHI":
            fm.warnings.append("NPHI matrix scale (limestone/sandstone/dolomite) is not harmonised by v2")
    used = [fm.selected for fm in feats.values() if fm.selected]
    dup = {m for m in used if used.count(m) > 1}
    if dup:
        raise MappingError(f"the same curve is mapped to more than one feature: {sorted(dup)}")

    # NPHI disclosure even when auto-accepted
    n = feats["NPHI"]
    if n.selected and not any("matrix" in w for w in n.warnings):
        n.warnings.append("NPHI matrix scale (limestone/sandstone/dolomite) is not harmonised by v2")

    held = list(las.held_back.columns)
    not_deep = [c for c in las.curves.columns if base_mnemonic(c) in NOT_DEEP]
    unused = [c for c in las.curves.columns if c not in used]
    return MappingResult(features=feats, unmapped_curves=unused, held_back=held, not_deep_resistivity=not_deep)
