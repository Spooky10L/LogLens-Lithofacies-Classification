"""LAS ingestion for LogLens v2 (uploaded files, in memory).

Petroleum-engineering background
--------------------------------
A LAS file is the industry text format for wireline/LWD logs. It has sections:
  ~Version (LAS version, WRAP yes/no)   ~Well (STRT/STOP/STEP depth, NULL value, well names)
  ~Curve (mnemonic, UNIT, description)  ~Ascii (the numbers).
The NULL value (-999.25 by convention, but -9999, 9999 ... occur) marks "no measurement",
and the first curve is the depth index. Units live ONLY in the ~Curve section, which is why
this module keeps them exactly as written: later steps must never guess a unit.

What this module does
---------------------
* parses LAS 1.2 / 2.0 (wrapped or not) with lasio 0.34, from bytes / text / file object;
* never writes the uploaded content to disk (it is parsed from an in-memory buffer);
* keeps depth values and depth unit exactly as in the file;
* keeps mnemonics, units, descriptions and the NULL value as metadata;
* replaces ONLY the NULL declared in the header with NaN (other suspicious sentinels are
  reported, not silently altered);
* separates curves that must NEVER be model inputs (lithology/facies target, confidence,
  depth/location proxies) into `held_back`, so later code cannot pick them up by accident;
* reports problems as Issue objects instead of deleting data.
"""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SUPPORTED_VERSIONS = (1.2, 2.0)
FORCE_TARGET = "FORCE_2020_LITHOFACIES_LITHOLOGY"
FORCE_CONFIDENCE = "FORCE_2020_LITHOFACIES_CONFIDENCE"

# Mnemonic patterns held back from the model inputs (matched on the base mnemonic, upper-case).
_TARGET_RE = re.compile(r"LITH|FACIES")
_CONFIDENCE_RE = re.compile(r"CONFIDENCE")
_FORBIDDEN_NAMES = {  # depth / position proxies: v2 never uses depth or location as a feature
    "DEPTH_MD", "MD", "TVD", "TVDSS", "TVDSS_M", "X_LOC", "Y_LOC", "Z_LOC", "XLOC", "YLOC", "ZLOC",
    "EASTING", "NORTHING", "LAT", "LATITUDE", "LON", "LONGITUDE",
}
_COMMON_SENTINELS = (-999.25, -999.0, -9999.0, -99999.0, 9999.0, 99999.0)
_DEPTH_UNITS = {"M": "m", "METRE": "m", "METRES": "m", "METER": "m", "METERS": "m",
                "F": "ft", "FT": "ft", "FEET": "ft", "FOOT": "ft", "FT.": "ft"}
FT_TO_M = 0.3048


class LasReadError(Exception):
    """The content could not be parsed as a LAS file at all."""


class UnsupportedLasError(LasReadError):
    """Parsed, but a format LogLens v2 deliberately does not support (e.g. LAS 3.0, time index)."""


@dataclass(frozen=True)
class Issue:
    severity: str   # "error" blocks use of the file, "warning" needs a human look, "info" is FYI
    code: str
    message: str


@dataclass(frozen=True)
class CurveInfo:
    mnemonic: str            # as lasio names it (duplicates become GR:1, GR:2 ...)
    original_mnemonic: str   # exactly as written in the file
    unit: str                # exactly as written ("" if absent)
    description: str
    role: str                # "depth" | "measurement" | "target" | "confidence" | "forbidden_input"
    role_reason: str = ""
    n_values: int = 0
    n_null: int = 0


@dataclass
class LasFile:
    source_name: str
    sha256: str
    encoding: str
    las_version: float
    wrapped: bool
    null_value: float
    well_header: dict                 # mnemonic -> (value, unit, description) as written
    depth_name: str
    depth: pd.Series                  # ORIGINAL depth values, untouched (could be metres or feet)
    depth_unit_raw: str               # exactly as written
    depth_unit: str | None            # "m" / "ft" if recognised, else None (never guessed)
    curve_info: list[CurveInfo]
    curves: pd.DataFrame              # candidate measurement curves only (NULL -> NaN)
    held_back: pd.DataFrame           # target / confidence / depth-location proxies: never inputs
    issues: list[Issue] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    @property
    def depth_m(self) -> pd.Series | None:
        """Derived metres, only when the unit is recognised; the original `depth` is never modified."""
        if self.depth_unit == "m":
            return self.depth.copy()
        if self.depth_unit == "ft":
            return self.depth * FT_TO_M
        return None

    def units(self) -> dict[str, str]:
        return {c.mnemonic: c.unit for c in self.curve_info if c.role == "measurement"}

    def descriptions(self) -> dict[str, str]:
        return {c.mnemonic: c.description for c in self.curve_info if c.role == "measurement"}

    def metadata(self) -> dict:
        """JSON-friendly record for the later run manifest."""
        return {
            "source_name": self.source_name, "sha256": self.sha256, "encoding": self.encoding,
            "las_version": self.las_version, "wrapped": self.wrapped, "null_value": self.null_value,
            "depth": {"name": self.depth_name, "unit_raw": self.depth_unit_raw, "unit": self.depth_unit,
                      "start": float(self.depth.iloc[0]) if len(self.depth) else None,
                      "stop": float(self.depth.iloc[-1]) if len(self.depth) else None,
                      "n_samples": int(len(self.depth))},
            "curves": [c.__dict__ for c in self.curve_info],
            "issues": [i.__dict__ for i in self.issues],
        }


# ----------------------------------------------------------------- helpers
def base_mnemonic(name: str) -> str:
    """'GR:1' (lasio's duplicate renaming) -> 'GR'; upper-case, stripped."""
    return re.sub(r":\d+$", "", str(name).strip()).upper()


def _decode(raw: bytes) -> tuple[str, str]:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):   # LAS is often Windows-1252; latin-1 never fails
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise LasReadError("cannot decode file")  # pragma: no cover


def _to_bytes(source) -> tuple[bytes, str]:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "<bytes>"
    if isinstance(source, str):
        return source.encode("utf-8"), "<text>"
    if isinstance(source, Path):  # explicit local path: read-only, for tests and the FORCE controlled files
        return source.read_bytes(), source.name
    if hasattr(source, "read"):   # Streamlit UploadedFile, BytesIO, StringIO, open file
        raw = source.read()
        name = getattr(source, "name", "<upload>")
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        return raw, str(name)
    raise TypeError(f"unsupported source type {type(source).__name__}")


def _role_for(name: str, unit: str, descr: str, is_index: bool) -> tuple[str, str]:
    if is_index:
        return "depth", "first curve = index"
    b = base_mnemonic(name)
    d = descr.upper()
    if _CONFIDENCE_RE.search(b):
        return "confidence", "mnemonic contains CONFIDENCE"
    if _TARGET_RE.search(b):
        return "target", "mnemonic contains LITH/FACIES"
    if "LITHOLOGY" in d or "LITHOFACIES" in d or "FACIES" in d:
        return "target", "description mentions lithology/facies"
    if b in _FORBIDDEN_NAMES:
        return "forbidden_input", "depth/location proxy: v2 never uses it as a feature"
    return "measurement", ""


# ----------------------------------------------------------------- main entry
def read_las(source, *, source_name: str | None = None) -> LasFile:
    """Parse LAS content held in memory. See module docstring for guarantees."""
    import lasio

    raw, default_name = _to_bytes(source)
    if not raw.strip():
        raise LasReadError("empty file")
    text, enc = _decode(raw)
    issues: list[Issue] = []
    try:
        las = lasio.read(io.StringIO(text), mnemonic_case="preserve")  # in-memory only; keep mnemonics as written
    except Exception as e:                          # lasio raises several exception types
        raise LasReadError(f"not a readable LAS file: {type(e).__name__}: {e}") from e

    try:
        version = float(las.version.VERS.value)
    except Exception as e:
        raise UnsupportedLasError("LAS version (VERS) missing or unreadable in ~Version section") from e
    if version not in SUPPORTED_VERSIONS:
        raise UnsupportedLasError(f"LAS {version} is not supported (supported: 1.2 and 2.0)")
    wrapped = str(las.version.WRAP.value).strip().upper() == "YES" if "WRAP" in las.version else False

    if len(las.curves) < 2:
        raise LasReadError("LAS has fewer than two curves (a depth index and at least one log)")
    n = len(las.curves[0].data)
    if n == 0:
        raise LasReadError("LAS ~Ascii data section is empty")

    try:
        null_value = float(las.well.NULL.value)
    except Exception:
        null_value = -999.25
        issues.append(Issue("warning", "null_missing", "NULL not declared in ~Well; -999.25 assumed (LAS default)"))

    # depth index -------------------------------------------------------
    idx = las.curves[0]
    depth_unit_raw = str(idx.unit or "").strip()
    depth_unit = _DEPTH_UNITS.get(depth_unit_raw.upper())
    if base_mnemonic(idx.mnemonic) in ("TIME", "TIM") or depth_unit_raw.upper() in ("S", "SEC", "MS", "MIN"):
        raise UnsupportedLasError("index curve is time, not depth; time-indexed logs are not supported")
    depth = pd.Series(np.asarray(idx.data, dtype=float), name=idx.mnemonic)
    issues += _depth_issues(depth, depth_unit_raw, depth_unit, las)

    # curves -------------------------------------------------------------
    info, meas, held = [], {}, {}
    for k, c in enumerate(las.curves):
        arr = np.asarray(c.data, dtype=float)
        if len(arr) != n:
            raise LasReadError(f"curve {c.mnemonic} has {len(arr)} values but depth has {n}")
        role, why = _role_for(c.mnemonic, str(c.unit or ""), str(c.descr or ""), k == 0)
        info.append(CurveInfo(mnemonic=c.mnemonic, original_mnemonic=getattr(c, "original_mnemonic", c.mnemonic),
                              unit=str(c.unit or "").strip(), description=str(c.descr or "").strip(),
                              role=role, role_reason=why, n_values=n, n_null=int(np.isnan(arr).sum())))
        if role == "measurement":
            meas[c.mnemonic] = arr
        elif role != "depth":
            held[c.mnemonic] = arr
    curves = pd.DataFrame(meas)
    held_back = pd.DataFrame(held)

    # other sentinels: report, never silently change ------------------------
    for name, arr in meas.items():
        for s in _COMMON_SENTINELS:
            if s != null_value and np.isfinite(arr).any() and (arr == s).any():
                issues.append(Issue("warning", "unexpected_sentinel",
                                    f"{name}: contains {s:g} but the header NULL is {null_value:g}; raw value kept, "
                                    "see sentinels.screen_sentinels() for the model-input handling"))
    if not meas:
        issues.append(Issue("error", "no_measurement_curves", "no usable measurement curves after separating depth and held-back curves"))

    well_hdr = {i.mnemonic: (str(i.value), str(i.unit), str(i.descr)) for i in las.well}
    return LasFile(
        source_name=source_name or default_name, sha256=hashlib.sha256(raw).hexdigest(), encoding=enc,
        las_version=version, wrapped=wrapped, null_value=null_value, well_header=well_hdr,
        depth_name=idx.mnemonic, depth=depth, depth_unit_raw=depth_unit_raw, depth_unit=depth_unit,
        curve_info=info, curves=curves, held_back=held_back, issues=issues)


# ----------------------------------------------------------------- depth checks
def _depth_issues(depth: pd.Series, unit_raw: str, unit: str | None, las) -> list[Issue]:
    out: list[Issue] = []
    d = depth.to_numpy()
    if not unit_raw:
        out.append(Issue("warning", "depth_unit_missing", "depth curve has no unit; depth unit is NOT assumed (metres vs feet unknown)"))
    elif unit is None:
        out.append(Issue("warning", "depth_unit_unrecognised", f"depth unit {unit_raw!r} is not m or ft; kept as written, no metre conversion"))
    nan = int(np.isnan(d).sum())
    if nan == len(d):
        out.append(Issue("error", "depth_all_null", "depth index contains no valid values"))
        return out
    if nan:
        out.append(Issue("error", "depth_has_null", f"{nan} depth values are null/NaN"))
        return out
    step = np.diff(d)
    if len(d) > 1:
        if (step > 0).all():
            pass
        elif (step < 0).all():
            out.append(Issue("warning", "depth_descending", "depth decreases down the file; order kept as written"))
        else:
            out.append(Issue("error", "depth_not_monotonic", f"depth is not monotonic ({int((step<=0).sum())} non-increasing steps)"))
        dup = int((step == 0).sum())
        if dup:
            out.append(Issue("warning", "depth_duplicates", f"{dup} duplicate depth values"))
        nz = np.abs(step[step != 0])
        if len(nz) and np.ptp(nz) > 1e-6 + 0.01 * np.median(nz):
            out.append(Issue("info", "depth_irregular", f"sample spacing varies ({nz.min():.4g}..{nz.max():.4g} {unit_raw or '?'})"))
    # header STRT/STOP/STEP versus the data -----------------------------------
    try:
        strt, stop = float(las.well.STRT.value), float(las.well.STOP.value)
        tol = max(1e-6, 1.5 * float(np.median(np.abs(step))) if len(step) else 1e-6)
        if abs(strt - d[0]) > tol or abs(stop - d[-1]) > tol:
            out.append(Issue("warning", "header_depth_mismatch",
                             f"header STRT/STOP {strt:g}/{stop:g} differ from data {d[0]:g}/{d[-1]:g}"))
        hu = str(las.well.STRT.unit or "").strip()
        if hu and unit_raw and hu.upper() != unit_raw.upper():
            out.append(Issue("warning", "depth_unit_conflict", f"header depth unit {hu!r} != index curve unit {unit_raw!r}"))
    except Exception:
        out.append(Issue("warning", "header_depth_missing", "STRT/STOP not readable in ~Well"))
    return out
