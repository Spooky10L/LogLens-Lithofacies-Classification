"""Presentation helpers for the LogLens v2 dashboard (NO Streamlit import, so they are unit-testable).

Rule: this module formats and draws; it never maps curves, converts units, screens sentinels, computes QC or predicts.
Everything of that kind comes from the approved APIs (inspection.inspect_las, decisions.Decisions, predict.predict_las,
export.build_run_files). The only "logic" here is display logic: tables, charts, display-only downsampling and filters.
"""
from __future__ import annotations

import hashlib
import html
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..dashboard_data import LITHOLOGY_COLOURS          # v1 module, read-only: same colours as the v1 dashboard
from ..force_v1 import FEATURES, LITHOLOGY_NAMES
from . import export, inspection as inspection_mod
from .curve_mapping import MappingError
from .decisions import Decisions, DecisionsError
from .las_io import LasReadError
from .predict import VOTE_SHARE_LABEL, VOTE_SHARE_PREFIX

DISCLAIMER = ("LogLens is an independent student research prototype developed for educational and research purposes. It is a "
              "machine-learning-based lithofacies classification and decision-support application, not a commercial-grade "
              "petrophysical interpretation system.")
REFERENCE_LABEL = "FORCE 2020 reference distribution (94 training wells)"
REFERENCE_CAVEAT = ("P1-P99 ranges describe the 94 FORCE 2020 training wells (Norwegian Sea, public benchmark). They are not universal "
                    "geological limits: a genuine well from another basin may lie outside them. Warnings never clip or alter values.")
SPARSE_NOTE = ("'Usable measurements' counts how many of the six model inputs exist at a depth. It describes input support only; it "
               "is not a confidence score, and no row is rejected because of it.")
PLOT_MAX_POINTS = 6000
BG, PANEL, GRID, TEXT = "#0f1720", "#131c26", "#2a3745", "#d5dde5"
ROW_FILTERS = ["All rows", "Predicted rows", "Unscored rows (no usable measurement)", "Sparse input (few usable measurements)"]
MIME = {"predictions.csv": "text/csv", "qc_report.json": "application/json", "run_report.md": "text/markdown",
        "run_manifest.json": "application/json"}


# ---------------------------------------------------------------- identity and keys
def file_fingerprint(name: str, data: bytes) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    return {"id": sha[:16], "name": name, "size": len(data), "sha256": sha}


def result_key(file_id: str, decisions: dict) -> str:
    return hashlib.sha256(json.dumps([file_id, decisions], sort_keys=True).encode()).hexdigest()[:16]


def widget_key(file_id: str, kind: str, name: str) -> str:
    return f"v2:{file_id}:{kind}:{name}"


# ---------------------------------------------------------------- decisions (assembled for decisions.py, never interpreted here)
def build_decisions_dict(mapping: dict, units: dict, reviews: dict, excluded: list) -> dict:
    """Widget values -> the dict that decisions.Decisions.from_dict accepts. Undecided (None/'') entries are dropped."""
    keep = lambda d: {k: v for k, v in d.items() if v not in (None, "")}
    return {"schema": 1, "mapping_choices": keep(mapping), "unit_confirmations": keep(units),
            "sentinel_reviews": keep(reviews), "exclude_features": sorted(set(excluded), key=FEATURES.index)}


@dataclass
class InspectOutcome:
    ins: object | None
    error_kind: str | None        # "file" | "decision" | None
    error: str | None


def safe_inspect(data: bytes, name: str, decisions_dict: dict | None) -> InspectOutcome:
    """Call the approved inspection API and turn its exceptions into display messages (no logic of its own)."""
    try:
        dec = Decisions.from_dict(decisions_dict) if decisions_dict else Decisions.empty()
        return InspectOutcome(inspection_mod.inspect_las(data, source_name=name, decisions=dec), None, None)
    except LasReadError as e:                                  # includes UnsupportedLasError (LAS 3.0, time index, junk)
        return InspectOutcome(None, "file", str(e))
    except (MappingError, DecisionsError, ValueError) as e:
        return InspectOutcome(None, "decision", str(e))


# ---------------------------------------------------------------- stage 1 tables
def file_state(ins, decision_error: str | None = None) -> tuple[str, str]:
    """(label, tone) for the file-level banner. 'ready' is shown only when prediction is genuinely possible."""
    if decision_error:
        return "INVALID DECISION", "bad"
    if ins.pending:
        return "DECISIONS REQUIRED", "warn"
    if not ins.prepared.ready:
        return "SKIPPED - no predictions possible", "bad"
    return "READY", "good"


def curves_table(prepared) -> pd.DataFrame:
    las = prepared.las
    role_text = {"depth": "depth index", "measurement": "measurement", "target": "held back: lithology label (never an input)",
                 "confidence": "held back: label confidence (never an input)",
                 "forbidden_input": "held back: depth/location (never an input)"}
    return pd.DataFrame([{"mnemonic": c.original_mnemonic, "unit": c.unit or "(none)", "description": c.description,
                          "role": role_text.get(c.role, c.role), "null values": c.n_null} for c in las.curve_info])


def canonical_table(prepared) -> pd.DataFrame:
    rows = []
    for r in prepared.feature_records:
        rows.append({"model feature": r.feature, "training unit": r.training_unit, "curve": r.mnemonic or "-",
                     "mapping class": r.mapping_class or "-", "mapping": r.mapping_status, "declared unit": r.raw_unit or "(none)",
                     "unit status": r.unit_status, "usable": "yes" if r.usable else "no",
                     "why not": "; ".join(r.reason_codes) or "-"})
    return pd.DataFrame(rows)


def depth_summary(prepared) -> dict:
    las = prepared.las
    d = las.depth
    return {"n_rows": int(len(d)), "unit": las.depth_unit_raw or "not declared",
            "range": (float(d.min()), float(d.max())) if len(d) else (np.nan, np.nan)}


def rule_explanation(prepared) -> str:
    fs = prepared.qc.file_status
    use = ", ".join(fs["usable_features"]) or "none"
    return (f"{fs['n_usable_features']} of 6 model features are currently safely mapped and usable ({use}). A file needs at least "
            f"{fs['min_usable_features_required']} (provisional rule, not a scientifically established cutoff; it applies to the whole "
            "file, not to single depths). A feature counts only if its curve identity, unit and values are all trustworthy.")


# ---------------------------------------------------------------- stage 2 tables
def _short(text, n: int = 44) -> str:
    text = str(text)
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def evidence_label(token: str) -> str:
    """Short human label for an evidence check name (DISPLAY ONLY; the full token is kept in the details view)."""
    short = {"mnemonic_in_approved_list": "name", "unit_recognised": "unit", "description_supports": "description",
             "description_has_no_contradiction": "no conflict"}
    return short.get(token, token.replace("_supports", "").replace("_", " "))


def candidate_table(feature_mapping) -> pd.DataFrame:
    """Concise one-line-per-candidate table (fits the page width). Full evidence text: candidate_details()."""
    rows = []
    for c in feature_mapping.candidates:
        passed = [k for k, v in c.evidence.items() if v]
        rows.append({"mnemonic": c.mnemonic, "description": _short(c.description or "(none)"), "declared unit": c.unit or "(none)",
                     "proposed feature": feature_mapping.feature, "mapping class": c.mapping_class,
                     "evidence passed": ", ".join(evidence_label(k) for k in passed) or "-",
                     "evidence": f"{len(passed)} of {len(c.evidence)} passed",
                     "missing / conflicts": f"{len(c.missing_evidence)} / {len(c.conflicts)}"})
    return pd.DataFrame(rows)


def candidate_details(feature_mapping) -> list[tuple[str, str]]:
    """(title, markdown) per candidate with the complete, untruncated evidence (for an expander)."""
    out = []
    for c in feature_mapping.candidates:
        passed = [k for k, v in c.evidence.items() if v]
        lines = [f"- **Description:** {c.description or '(none)'}", f"- **Declared unit:** {c.unit or '(none)'}",
                 f"- **Mapping class:** `{c.mapping_class}`",
                 f"- **Evidence passed:** {', '.join(f'`{k}`' for k in passed) or '-'}",
                 f"- **Evidence missing:** {', '.join(f'`{k}`' for k in c.missing_evidence) or '-'}",
                 f"- **Conflicts:** {', '.join(f'`{k}`' for k in c.conflicts) or '-'}"]
        out.append((f"{c.mnemonic} -> {feature_mapping.feature}", "\n".join(lines)))
    return out


_EXCLUSION_COLS = ["sentinel_unavailable", "curve_blocked_sentinel_review", "curve_unit_unusable", "conversion_invalid",
                   "nonpositive_removed", "curve_not_mapped"]


def usability_table(prepared) -> pd.DataFrame:
    """Concise per-feature table. The itemised row counts are in usability_table_full() (expander)."""
    rec = prepared.qc.reconciliation
    n = int(rec["n_rows"].iloc[0]) if len(rec) else 0
    rows = []
    for r in prepared.feature_records:
        c = rec.loc[r.feature]
        pct = lambda k: round(100 * int(c[k]) / n, 2) if n else 0.0
        rows.append({"feature": r.feature, "curve": r.mnemonic or "-", "usable": "yes" if r.usable else "no",
                     "valid %": pct("valid"), "missing %": pct("raw_missing"),
                     "rows excluded by QC": int(sum(int(c[k]) for k in _EXCLUSION_COLS)),
                     "reasons": _short("; ".join(r.reason_codes) or "-", 48)})
    return pd.DataFrame(rows)


def usability_table_full(prepared) -> pd.DataFrame:
    rec = prepared.qc.reconciliation
    n = int(rec["n_rows"].iloc[0]) if len(rec) else 0
    rows = []
    for r in prepared.feature_records:
        c = rec.loc[r.feature]
        rows.append({"feature": r.feature, "sentinel unavailable": int(c["sentinel_unavailable"]),
                     "blocked by sentinel review": int(c["curve_blocked_sentinel_review"]), "unit unusable": int(c["curve_unit_unusable"]),
                     "conversion invalid": int(c["conversion_invalid"]), "non-positive removed": int(c["nonpositive_removed"]),
                     "not mapped": int(c["curve_not_mapped"]), "reasons": "; ".join(r.reason_codes) or "-"})
    return pd.DataFrame(rows)


def unit_table(prepared) -> pd.DataFrame:
    """Concise unit/conversion table; long notes and the user-supplied unit are in unit_notes() (expander)."""
    rows = []
    for d in prepared.normalized.decisions:
        rows.append({"feature": d.feature, "curve": d.source_mnemonic or "-", "declared unit": d.raw_unit or "(none)",
                     "status": d.status, "rule": _short(d.formula or "-", 34), "valid in": d.n_input_valid,
                     "valid out": d.n_output_valid, "set to NaN": d.n_set_nan,
                     "notes": "see details" if (d.notes or d.warnings or d.reason or d.user_confirmed_unit) else "-"})
    return pd.DataFrame(rows)


def unit_notes(prepared) -> list[tuple[str, str]]:
    out = []
    for d in prepared.normalized.decisions:
        notes = d.notes + d.warnings + ([d.reason] if d.reason else [])
        if not (notes or d.user_confirmed_unit or d.factor is not None):
            continue
        lines = [f"- **Rule:** {d.formula or '-'}" + (f" (factor {d.factor})" if d.factor is not None else ""),
                 f"- **User-supplied unit:** {d.user_confirmed_unit or '-'}"] + [f"- {x}" for x in notes]
        out.append((f"{d.feature} ({d.source_mnemonic or 'not mapped'}, declared {d.raw_unit or 'no unit'})", "\n".join(lines)))
    return out


def distribution_table(prepared) -> pd.DataFrame:
    rows = []
    for d in prepared.qc.distribution.to_dict("records"):
        used = d["p01"] is not None and not (isinstance(d["p01"], float) and np.isnan(d["p01"]))
        rows.append({"feature": d["feature"], "unit": d["unit"], "reference P1": d["p01"] if used else None,
                     "reference P99": d["p99"] if used else None, "valid samples": d["n_valid"], "outside (n)": d["n_outside"],
                     "outside %": round(100 * d["fraction_outside"], 2),
                     "provisional criterion": (f">= {int(100 * d['criterion_fraction'])} % outside (min {d['criterion_min_samples']})"
                                               if used else "not evaluated"),
                     "warning": "CROSSED" if d["warning_crossed"] else ("no" if used else "n/a")})
    return pd.DataFrame(rows)


def sentinel_table(prepared) -> pd.DataFrame:
    s = prepared.screen.summary
    if s is None or len(s) == 0:
        return pd.DataFrame(columns=["curve", "feature", "sentinel", "n_samples", "first_depth", "last_depth", "class", "action"])
    return s.copy()


def zero_measurement_rows(prepared) -> pd.DataFrame:
    r = prepared.rows
    z = r[r["no_usable_measurements"]]
    return z[["original_row", "depth", "depth_unit"]].reset_index(drop=True)


# ---------------------------------------------------------------- stage 3: filtering, downsampling, figures
def downsample_for_plot(df: pd.DataFrame, max_points: int = PLOT_MAX_POINTS) -> pd.DataFrame:
    """DISPLAY ONLY: evenly spaced rows for drawing. Returns a new frame; the caller's table is never modified."""
    n = len(df)
    if max_points <= 0 or n <= max_points:
        return df.copy()
    idx = np.unique(np.linspace(0, n - 1, int(max_points)).round().astype(int))
    return df.iloc[idx].copy()


def filter_rows(table: pd.DataFrame, mode: str, max_measurements: int = 2) -> pd.DataFrame:
    """Display filter only (a view); it neither rejects rows nor changes any prediction."""
    if mode == ROW_FILTERS[1]:
        return table[table["row_status"] == "predicted"]
    if mode == ROW_FILTERS[2]:
        return table[table["row_status"] == "no_usable_measurement"]
    if mode == ROW_FILTERS[3]:
        return table[(table["row_status"] == "predicted") & (table["n_usable_measurements"] <= max_measurements)]
    return table


def support_histogram(table: pd.DataFrame) -> pd.DataFrame:
    """Rows per number of usable measurements, levels 0..6, from the COMPLETE prediction table (never chart data).

    Level 0 = rows with no usable measurement (not predicted). The counts always sum to len(table).
    """
    vc = table["n_usable_measurements"].value_counts().reindex(range(0, 7), fill_value=0)
    n = max(len(table), 1)
    return pd.DataFrame({"usable measurements at the depth": vc.index, "rows": vc.values, "share %": (100 * vc.values / n).round(2),
                         "prediction": ["none" if i == 0 else "predicted" for i in vc.index]})


def support_accounting(table: pd.DataFrame) -> dict:
    h = support_histogram(table)
    total = int(h["rows"].sum())
    return {"levels": dict(zip(h["usable measurements at the depth"].astype(int), h["rows"].astype(int))), "total": total,
            "n_rows": int(len(table)), "reconciled": total == len(table),
            "predicted": int(h.loc[h["usable measurements at the depth"] > 0, "rows"].sum())}


# Readable names for the exact (normalised) unit keys used by units.RULES / the decisions API. DISPLAY ONLY: the value
# passed on is always the exact key.
UNIT_LABELS = {
    "GAPI": "gAPI", "API": "API (treated as gAPI)",
    "G/CM3": "g/cm³", "G/CC": "g/cc", "G/C3": "g/c3", "GM/CC": "gm/cc", "GM/CM3": "gm/cm³", "GM/C3": "gm/c3", "KG/M3": "kg/m³",
    "V/V": "v/v", "M3/M3": "m³/m³", "CM3/CM3": "cm³/cm³", "CC/CC": "cc/cc", "FRAC": "fraction", "DEC": "decimal",
    "FRACTION": "fraction", "DECIMAL": "decimal", "%": "% (percent)", "PU": "pu (porosity units)", "PERCENT": "percent",
    "PCT": "pct (percent)", "V/V%": "v/v % (percent)",
    "OHMM": "Ω·m", "OHM/M": "ohm/m", "MS/M": "mS/m (conductivity)", "MMHO/M": "mmho/m (conductivity)",
    "US/FT": "µs/ft", "USEC/FT": "µsec/ft", "US/F": "µs/ft (written US/F)", "USFT": "µs/ft (written USFT)",
    "MICROSEC/FT": "microsec/ft", "US/M": "µs/m", "USEC/M": "µsec/m", "MICROSEC/M": "microsec/m",
    "IN": "in", "INCH": "inch", "INCHES": "inches", '"': 'inch (")', "MM": "mm", "CM": "cm",
}
SENTINEL_CHOICES = ("null", "measurement")
SENTINEL_LABELS = {"null": "treat as NULL (unavailable)", "measurement": "real measurements (keep)"}


def unit_label(key: str | None) -> str:
    if key is None:
        return "— undecided —"
    return UNIT_LABELS.get(key, str(key).lower())


def lithology_colour_scale(classes: list[int]):
    k = len(classes)
    scale = []
    for i, code in enumerate(classes):
        c = LITHOLOGY_COLOURS[LITHOLOGY_NAMES[code]]
        scale += [[i / k, c], [(i + 1) / k, c]]
    return scale


TRACKS = [("input_GR", "GR · gAPI", "#7bd88f", {}), ("input_RHOB", "RHOB · g/cm³", "#ff6b6b", {}),
          ("input_NPHI", "NPHI · v/v", "#5aa9ff", {"autorange": "reversed"}),          # neutron: increases to the left
          ("input_RDEP", "RDEP · Ω·m", "#f2a93b", {"type": "log"}),
          ("input_DTC", "DTC · µs/ft", "#c792ea", {}), ("input_CALI", "CALI · in", "#9aa7b4", {})]
# Two-line track headers and a bottom axis title that states the scale (DISPLAY ONLY).
TRACK_SCALE_NOTE = {"input_NPHI": "reversed scale", "input_RDEP": "log scale"}


def well_log_figure(table: pd.DataFrame, classes: list[int], max_points: int = PLOT_MAX_POINTS, height: int = 900):
    """Depth-aligned tracks of the NORMALISED model inputs plus the predicted lithofacies. Returns (figure, info).

    Missing values are NaN and drawn as gaps (connectgaps=False). SVG traces only (WebGL does not render in
    some embedded browsers/PDF export). Only the drawing is downsampled: `table` is not modified.
    """
    t = table.sort_values("depth")                                       # depth increases downwards on the plot
    s = downsample_for_plot(t, max_points)
    depth = s["depth"]
    unit = (table["depth_unit"].dropna().iloc[0] if table["depth_unit"].notna().any() and table["depth_unit"].iloc[0] else "depth unit not declared")
    def head(title: str) -> str:
        name, _, unit_ = title.partition(" · ")
        return f"<b>{name}</b><br>{unit_}"
    titles = [head(x[1]) for x in TRACKS] + ["<b>PREDICTED</b><br>lithofacies", "<b>INPUT</b><br>support"]
    fig = make_subplots(rows=1, cols=len(TRACKS) + 2, shared_yaxes=True, horizontal_spacing=0.008,
                        column_widths=[1] * len(TRACKS) + [0.55, 0.4], subplot_titles=titles)
    for i, (col, title, colour, axis) in enumerate(TRACKS, start=1):
        has = s[col].notna().any() if col in s else False
        if has:
            fig.add_trace(go.Scatter(x=s[col], y=depth, mode="lines", line=dict(color=colour, width=1.1), connectgaps=False,
                                     name=title, showlegend=False, customdata=s["original_row"],
                                     hovertemplate=f"{title.split(' ·')[0]} %{{x:.4g}}<br>depth %{{y:.2f}}<br>row %{{customdata}}<extra></extra>"),
                          row=1, col=i)
        else:
            fig.add_annotation(text="no data", xref=f"x{i if i > 1 else ''} domain", yref="y domain", x=0.5, y=0.5, showarrow=False,
                               font=dict(color="#8b98a5", size=11))
        note = TRACK_SCALE_NOTE.get(col)
        fig.update_xaxes(row=1, col=i, showgrid=True, gridcolor=GRID, showline=True, linecolor=GRID, mirror=True,
                         ticks="outside", tickfont=dict(size=10), nticks=4,
                         title_text=f"{title.partition(' · ')[2]}" + (f" ({note})" if note else ""), title_font=dict(size=11, color=colour),
                         title_standoff=6, **axis)
    code_pos = {c: i for i, c in enumerate(classes)}
    idx = s["pred_code"].map(lambda c: code_pos.get(int(c), np.nan) if pd.notna(c) else np.nan).to_numpy(dtype=float)
    z = np.repeat((idx + 0.5)[:, None], 2, axis=1)
    names = np.array([[LITHOLOGY_NAMES[classes[int(i)]] if np.isfinite(i) else "not predicted"] * 2 for i in idx], dtype=object)
    k = len(TRACKS) + 1
    fig.add_trace(go.Heatmap(z=z, x=[0, 1], y=depth, colorscale=lithology_colour_scale(classes), zmin=0, zmax=len(classes),
                             showscale=False, text=names, hovertemplate="%{text}<br>depth %{y:.2f}<extra></extra>"), row=1, col=k)
    sup = np.repeat(s["n_usable_measurements"].to_numpy(dtype=float)[:, None], 2, axis=1)
    fig.add_trace(go.Heatmap(z=sup, x=[0, 1], y=depth, zmin=0, zmax=6, showscale=False,
                             colorscale=[[0, "#8c2f39"], [1 / 6, "#b5651d"], [2 / 6, "#caa84a"], [1, "#3fb27f"]],
                             hovertemplate="usable measurements: %{z}<br>depth %{y:.2f}<extra></extra>"), row=1, col=k + 1)
    for c, lab in ((k, "class"), (k + 1, "0-6 inputs")):
        fig.update_xaxes(row=1, col=c, range=[-0.5, 1.5], showticklabels=False, showgrid=False, showline=True, linecolor=GRID, mirror=True,
                         title_text=lab, title_font=dict(size=11, color=TEXT), title_standoff=6)
    for code in classes:                                                # legend in the model's class order
        nm = LITHOLOGY_NAMES[code]
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm,
                                 marker=dict(size=11, color=LITHOLOGY_COLOURS[nm], symbol="square", line=dict(color="#000", width=0.5))),
                      row=1, col=k)
    d0, d1 = float(table["depth"].min()), float(table["depth"].max())
    fig.update_yaxes(range=[d1, d0], showgrid=True, gridcolor=GRID, showline=True, linecolor=GRID, mirror=True, ticks="outside")
    fig.update_yaxes(title_text=f"Depth ({unit})", row=1, col=1)
    for c in range(2, k + 2):
        fig.update_yaxes(showticklabels=False, row=1, col=c)
    for a in fig.layout.annotations:
        if a.text in titles:
            a.font = dict(size=12, color=TEXT)
            a.y = a.y + 0.004
    fig.update_layout(height=height, template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=PANEL,
                      margin=dict(t=95, b=170, l=80, r=15), font=dict(color=TEXT, size=11),
                      legend=dict(orientation="h", yanchor="top", y=-0.115, xanchor="left", x=0.0, entrywidth=105, entrywidthmode="pixels",
                                  font=dict(size=12), title=dict(text="Predicted lithofacies:  ", font=dict(size=12)),
                                  bgcolor="rgba(0,0,0,0)"), hovermode="closest")
    return fig, {"n_total": int(len(table)), "n_plotted": int(len(s)), "downsampled": bool(len(s) < len(t))}


def vote_share_figure(row: pd.Series, classes: list[int]) -> go.Figure:
    cols = [VOTE_SHARE_PREFIX + LITHOLOGY_NAMES[c].replace("/", "_") for c in classes]
    vals = [row.get(c, np.nan) for c in cols]
    fig = go.Figure(go.Bar(x=[LITHOLOGY_NAMES[c] for c in classes], y=vals,
                           marker_color=[LITHOLOGY_COLOURS[LITHOLOGY_NAMES[c]] for c in classes]))
    fig.update_layout(title=VOTE_SHARE_LABEL, height=340, template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=PANEL,
                      margin=dict(t=50, b=10, l=10, r=10), yaxis_title="share of tree votes")
    return fig


# ---------------------------------------------------------------- stage 4: exports (the approved export layer only)
def build_downloads(res) -> dict:
    """The exact bytes produced by export.build_run_files(); the dashboard never reconstructs an export itself."""
    return export.build_run_files(res)


def provenance(res, files: dict) -> dict:
    man = json.loads(files["run_manifest.json"].decode())
    return {"input_name": man["input"]["name"], "input_sha256": man["input"]["sha256"],
            "model_sha256": man["model"].get("sha256"), "status": man["status"], "counts": man["counts"],
            "software": man["software"], "created_utc": man["created_utc"], "decisions": man["decisions_applied"],
            "statements": man["statements"], "sizes": {k: len(v) for k, v in files.items()},
            "export_hashes": {k: v.get("sha256") for k, v in man["exports"].items() if isinstance(v, dict)}}


def decisions_summary(res) -> dict:
    """Readable summary of every decision that shaped the run (DISPLAY ONLY; the raw decisions JSON stays in provenance)."""
    p, dec = res.prepared, res.decisions
    mapping = pd.DataFrame([{"feature": r.feature, "curve": r.mnemonic or "-", "mapping class": r.mapping_class or "-",
                             "how it was chosen": r.mapping_source or "-", "confirmation": r.confirmation or "-",
                             "usable": "yes" if r.usable else "no"} for r in p.feature_records])
    units = pd.DataFrame([{"feature": d.feature, "curve": d.source_mnemonic or "-", "declared unit": d.raw_unit or "(none)",
                           "unit you supplied": unit_label(d.user_confirmed_unit) if d.user_confirmed_unit else "-",
                           "conversion": d.formula or "-", "status": d.status} for d in p.normalized.decisions])
    s = sentinel_table(p)
    reviews = []
    for curve, choice in dec.sentinel_reviews.items():
        sub = s[s["curve"] == curve] if len(s) else s
        reviews.append({"curve": curve, "your decision": SENTINEL_LABELS.get(choice, choice),
                        "samples flagged": int(sub["n_samples"].sum()) if len(sub) else 0})
    auto = (s[~s["curve"].isin(dec.sentinel_reviews)][["curve", "sentinel", "n_samples", "class", "action"]]
            if len(s) else pd.DataFrame(columns=["curve", "sentinel", "n_samples", "class", "action"]))
    return {"mapping": mapping, "units": units, "sentinel_reviews": pd.DataFrame(reviews),
            "sentinel_automatic": auto.reset_index(drop=True), "excluded": list(dec.exclude_features),
            "n_choices": len(dec.mapping_choices) + len(dec.unit_confirmations) + len(dec.sentinel_reviews) + len(dec.exclude_features)}


def result_banner(res) -> tuple[str, str]:
    """(tone, text). A skipped file never reads like a success."""
    if res.status == "skipped":
        return "error", (f"SKIPPED: no predictions were generated. {res.prepared.skip_reason_code}: {res.prepared.skip_message}")
    return "success", (f"Predictions generated for {res.n_predicted:,} of {res.n_rows:,} depth rows "
                       f"({res.n_unscored:,} unscored). Decision support only.")


def cards_html(items: list[tuple]) -> str:
    out = ['<div class="ll-grid">']
    for it in items:
        label, value, sub, tone = (list(it) + ["", ""])[:4]
        out.append(f'<div class="ll-card {tone}"><div class="lab">{html.escape(str(label))}</div>'
                   f'<div class="val">{html.escape(str(value))}</div><div class="sub">{html.escape(str(sub))}&nbsp;</div></div>')
    out.append("</div>")
    return "".join(out)
