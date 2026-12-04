"""LogLens v2 dashboard: upload an unseen LAS file, inspect it, resolve decisions, predict lithofacies, export.

Launch (from LogLens_AI/, project venv active):
    streamlit run app_v2.py

This file is a PRESENTATION layer. It contains no curve mapping, unit conversion, sentinel screening, QC or model code.
Every real operation is delegated to the approved v2 interfaces:
    inspection.inspect_las  ->  decisions.Decisions  ->  predict.predict_las  ->  export.build_run_files
The v1 dashboard (app.py) is untouched. The model is NOT loaded when the app opens or while inspecting; it is obtained (an installed local copy, else a pinned download
from the private Hugging Face repository) and verified only when the user presses "Run prediction", then handed to predict_las.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.force_v1 import FEATURES, LITHOLOGY_NAMES  # noqa: E402
from src.v2 import predict as predict_mod  # noqa: E402
from src.v2 import ui_helpers as H  # noqa: E402
from src.v2.curve_mapping import MappingError  # noqa: E402
from src.v2.decisions import Decisions, DecisionsError  # noqa: E402
from src.v2.las_io import LasReadError  # noqa: E402
from src.v2 import model_source  # noqa: E402
from src.v2.model_store import ModelStoreError  # noqa: E402
from src.v2.units import RULES  # noqa: E402

PLOT_CFG = {"displaylogo": False, "toImageButtonOptions": {"scale": 2}}
STAGES = ["1 · Upload & Inspect", "2 · Mapping & QC", "3 · Predictions & Visualization", "4 · Export & Provenance"]
UNDECIDED = "— undecided —"


def page_setup() -> None:
    st.set_page_config(page_title="LogLens v2 | LAS lithofacies", page_icon="🪨", layout="wide", initial_sidebar_state="collapsed")
    st.markdown("""
<style>
 #MainMenu, footer {visibility: hidden;}
 .block-container {padding-top: 1.1rem; max-width: 1500px;}
 .ll-hero {border-left: 4px solid #f2a93b; padding: 4px 0 4px 16px; margin-bottom: 8px;}
 .ll-hero h1 {margin: 0; font-size: 1.9rem;} .ll-hero p {margin: 2px 0 0 0; color: #9fb0c0; font-size: .92rem;}
 .ll-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 8px 0 14px 0;}
 .ll-card {background: #151f2a; border: 1px solid #263544; border-radius: 8px; padding: 10px 14px;}
 .ll-card .lab {font-size: .74rem; text-transform: uppercase; letter-spacing: .07em; color: #8fa1b3; white-space: nowrap;}
 .ll-card .val {font-size: 1.5rem; font-weight: 600; color: #f3f6f9; line-height: 1.25;}
 .ll-card .sub {font-size: .78rem; color: #8fa1b3;}
 .ll-card.good .val {color: #7bd88f;} .ll-card.warn .val {color: #f2a93b;} .ll-card.bad .val {color: #ff7b72;}
 .stTabs [data-baseweb="tab-list"] {gap: 6px; border-bottom: 1px solid #263544;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ per-file state (never shared between wells)
def reset_if_new_file(file_id: str | None) -> None:
    """Different (or removed) upload => forget every decision, inspection and result of the previous file."""
    if st.session_state.get("v2_file_id") == file_id:
        return
    for k in [k for k in list(st.session_state) if str(k).startswith("v2:")]:
        if file_id is None or not str(k).startswith(f"v2:{file_id}:"):
            del st.session_state[k]
    for k in ("v2_result", "v2_insp"):
        st.session_state.pop(k, None)
    st.session_state["v2_file_id"] = file_id


def gather_decisions(file_id: str) -> dict:
    """Read this file's decision widgets (keys carry the file id) and assemble the decisions.py dictionary."""
    mapping, units, reviews, excluded = {}, {}, {}, []
    for k, v in list(st.session_state.items()):
        if not str(k).startswith(f"v2:{file_id}:"):
            continue
        _, _, kind, name = str(k).split(":", 3)
        if kind == "map":
            mapping[name] = v
        elif kind == "unit":
            units[name] = v
        elif kind == "rev":
            reviews[name] = v
        elif kind == "exc" and v:
            excluded.append(name)
    return H.build_decisions_dict(mapping, units, reviews, excluded)


def cached_inspect(fp: dict, data: bytes, dec: dict) -> H.InspectOutcome:
    key = H.result_key(fp["id"], dec)
    cache = st.session_state.setdefault("v2_insp", {})
    if key not in cache:
        if len(cache) > 8:
            cache.clear()
        with st.spinner("Reading and checking the LAS file (the model is not loaded)..."):
            cache[key] = H.safe_inspect(data, fp["name"], dec)
    return cache[key]


def show_table(df: pd.DataFrame, height: int | None = None) -> None:
    st.dataframe(df, hide_index=True, width="stretch", height=height or min(40 + 35 * len(df), 520))


# ------------------------------------------------------------------ stage 1
def stage_upload(fp, base_out, cur_out) -> None:
    if fp is None:
        st.info("Upload a LAS file to begin. Supported: LAS 1.2 and 2.0, wrapped or not. Not supported: LAS 3.0, time-indexed logs. "
                "The file is read in memory and is never written to disk by this dashboard.")
        return
    if base_out.error:
        st.error(f"This file cannot be used: {base_out.error}")
        return
    p = base_out.ins.prepared
    ds = H.depth_summary(p)
    ins = cur_out.ins
    label, tone = H.file_state(ins, cur_out.error) if ins else ("INVALID DECISION", "bad")
    st.markdown(H.cards_html([
        ("File", fp["name"], f"{fp['size'] / 1024:,.0f} KB · LAS {p.las.las_version}" + (" · wrapped" if p.las.wrapped else ""), ""),
        ("Depth rows", f"{ds['n_rows']:,}", f"original row count kept", ""),
        ("Depth range", f"{ds['range'][0]:,.1f} - {ds['range'][1]:,.1f}", f"unit: {ds['unit']}", ""),
        ("File-level status", label, "see Stage 2 for decisions", tone)]), unsafe_allow_html=True)
    st.subheader("Detected curves")
    ct = H.curves_table(p)
    show_table(ct, height=min(40 + 35 * len(ct), 900))
    for i in p.qc.issues:
        (st.warning if i["severity"] != "info" else st.info)(f"LAS {i['severity']}: {i['message']}")
    st.subheader("Model features and the four-of-six rule")
    src = ins.prepared if ins else p
    st.write(H.rule_explanation(src))
    show_table(H.canonical_table(src))
    if ins and not ins.prepared.ready and not ins.pending:
        st.error(f"SKIPPED: {ins.prepared.skip_reason_code}: {ins.prepared.skip_message}")
    st.caption("Held-back curves (lithology label, label confidence, depth/location) are shown for transparency but can never be model inputs.")


# ------------------------------------------------------------------ stage 2
def decisions_ui(fp, base_ins, cur_ins, cur_error, dec: dict) -> None:
    st.subheader("Decisions")
    st.caption("Nothing is assigned silently. Aliases, unlisted curves, undeclared units and ambiguous sentinels need an explicit choice. "
               "A choice can never override a contradictory declared unit, a shallow/medium resistivity for RDEP, or a held-back curve.")
    if cur_error:
        st.error(f"A decision was refused by the safety rules: {cur_error}")
    p = base_ins.prepared
    las = p.las
    options = list(las.curves.columns)
    cur_pending = cur_ins.pending if cur_ins else []
    pending_feats = {a["feature"] for a in base_ins.pending} | {a["feature"] for a in cur_pending}
    any_control = False
    for f in FEATURES:
        fm = p.mapping.features[f]
        rec = next(r for r in (cur_ins.prepared if cur_ins else p).feature_records if r.feature == f)
        needs_map = fm.status in ("needs_confirmation", "needs_selection")
        manual = fm.status == "not_found"
        blocked = rec.unit_status == "blocked"
        if not (needs_map or manual or blocked or f in pending_feats):
            continue
        any_control = True
        title = {"needs_confirmation": "alias proposed, confirmation required", "needs_selection": "selection required",
                 "not_found": "no candidate curve found (optional manual choice)", "accepted": "mapped"}[fm.status]
        with st.expander(f"{f}: {title}", expanded=needs_map or f in pending_feats):
            if fm.candidates:
                show_table(H.candidate_table(fm))
                with st.popover("Full evidence details", help="Complete description, evidence checks and conflicts for each candidate curve"):
                    for title_, md_ in H.candidate_details(fm):
                        st.markdown(f"**{title_}**")
                        st.markdown(md_)
            for r_ in fm.reasons:
                st.caption(f"Reason: {r_}")
            for w in fm.warnings:
                st.warning(w)
            if blocked:
                st.error(f"Declared unit {rec.raw_unit!r} is blocked for {f}: {'; '.join(rec.reasons) or rec.unit_status}. "
                         "This cannot be overridden by a decision; the feature stays unavailable.")
            if needs_map or manual:
                def fmt(x, _p=p):
                    if x is None:
                        return UNDECIDED
                    c = next(c for c in _p.las.curve_info if c.mnemonic == x)
                    return f"{c.original_mnemonic} [{c.unit or 'no unit'}] {c.description}"
                st.selectbox(f"Use which curve for {f}?" if not manual else f"Optionally map a curve to {f} (unverified)",
                             [None] + options, format_func=fmt, key=H.widget_key(fp["id"], "map", f))
            unit_actions = [a for a in cur_pending if a["section"] == "unit_confirmations" and a["key"] == f]
            if unit_actions or dec["unit_confirmations"].get(f):
                unit_choices = unit_actions[0]["choices"] if unit_actions else sorted(RULES[f])      # structured permitted choices
                st.warning(f"The file declares no usable unit for {rec.mnemonic}. Choose the unit the data are really in "
                           f"(allowed: {', '.join(H.unit_label(u) for u in unit_choices)}). The unit is never inferred from the values.")
                st.selectbox(f"Unit of {rec.mnemonic}", [None] + unit_choices, format_func=H.unit_label,
                             key=H.widget_key(fp["id"], "unit", f))
            if f in pending_feats:
                st.checkbox(f"Exclude {f}: I accept that it stays unavailable (the model will treat it as missing)",
                            key=H.widget_key(fp["id"], "exc", f))
    sent_actions = {a["key"]: a for a in cur_pending if a["section"] == "sentinel_reviews"}   # structured: exact curve mnemonic
    sentinel_curves = set(sent_actions) | set(dec["sentinel_reviews"])
    for c in sorted(sentinel_curves):
        any_control = True
        choices = sent_actions[c]["choices"] if c in sent_actions else list(H.SENTINEL_CHOICES)
        with st.expander(f"Ambiguous sentinel values in {c}", expanded=True):
            if cur_ins is not None:
                s = H.sentinel_table(cur_ins.prepared)
                show_table(s[s["curve"] == c] if len(s) else s)
            st.caption("These values equal a known NULL marker but are also physically possible. Until reviewed the whole curve is unavailable.")
            st.selectbox(f"Are these values NULL markers or real measurements in {c}?", [None] + choices,
                         format_func=lambda x: UNDECIDED if x is None else H.SENTINEL_LABELS.get(x, x),
                         key=H.widget_key(fp["id"], "rev", c))
    if not any_control:
        st.success("No decisions are required for this file.")
    if cur_ins is not None and cur_ins.pending:
        st.warning("Prediction is blocked until these decisions are resolved:")
        show_table(pd.DataFrame(cur_ins.pending)[["feature", "action", "detail"]])


def stage_qc(base_out, cur_out, fp, dec) -> None:
    if base_out.error:
        st.error(base_out.error)
        return
    decisions_ui(fp, base_out.ins, cur_out.ins, cur_out.error, dec)
    shown = cur_out.ins or base_out.ins
    p = shown.prepared
    if cur_out.ins is None:
        st.info("QC below shows the file WITHOUT your last decisions, because they were refused.")
    st.subheader("Quality control")
    st.markdown("**Per-feature usability and missing data**")
    show_table(H.usability_table(p))
    st.caption("Ordinary missing values are left to the trained imputer. No depth row is ever deleted.")
    with st.expander("Itemised QC exclusions per feature (rows)"):
        show_table(H.usability_table_full(p))
    st.markdown("**Unit information and conversions**")
    show_table(H.unit_table(p))
    notes = H.unit_notes(p)
    if notes:
        with st.expander("Unit conversion details and notes"):
            for title_, md_ in notes:
                st.markdown(f"**{title_}**")
                st.markdown(md_)
    st.markdown("**Suspected sentinel values**")
    s = H.sentinel_table(p)
    if len(s):
        show_table(s)
    else:
        st.caption("No suspected sentinel values found in the mapped curves.")
    if p.qc.blocked_sentinel_curves:
        st.error(f"Ambiguous sentinel review pending for: {', '.join(p.qc.blocked_sentinel_curves)} (curve unavailable until reviewed).")
    st.markdown(f"**Distribution check against the {H.REFERENCE_LABEL}**")
    show_table(H.distribution_table(p))
    st.caption(H.REFERENCE_CAVEAT + " The 30 % criterion is provisional and was not validated.")
    z = H.zero_measurement_rows(p)
    st.markdown("**Depth rows with zero usable measurements**")
    if len(z):
        st.warning(f"{len(z):,} depth rows have no usable measurement. They are kept and will NOT be predicted.")
        show_table(z.head(200))
    else:
        st.caption("None.")
    with st.expander("Row-count reconciliation (every original row accounted for)"):
        show_table(p.qc.reconciliation.reset_index().rename(columns={"index": "feature"}))


# ------------------------------------------------------------------ stage 3
@st.cache_resource(show_spinner=False)
def get_trusted_model():
    """Verified frozen model, obtained once per app process: installed local copy first, else the pinned private download.

    Only ever called from run_prediction (the user pressed the button). Exceptions are not cached, so a failure can be retried.
    """
    return model_source.acquire_trusted_model(st.secrets)


def run_prediction(fp, data: bytes, dec: dict, key: str, needs_model: bool = True) -> None:
    try:
        with st.spinner("Preparing the file and obtaining the verified model (the first run on a fresh server downloads it)..."
                        if needs_model else "Preparing the file..."):
            trusted = get_trusted_model() if needs_model else None          # a skipped-file report never loads the model
            res = predict_mod.predict_las(data, source_name=fp["name"], decisions=Decisions.from_dict(dec),
                                          include_vote_shares=True, include_inputs=True, refuse_skipped=False, model=trusted)
            files = H.build_downloads(res)
    except predict_mod.UnresolvedDecisions as e:
        st.error(str(e))
    except model_source.ModelRetrievalError as e:
        st.error(f"The frozen model could not be retrieved from the cloud repository; nothing was predicted: {e}")
    except ModelStoreError as e:
        st.error(f"The frozen model could not be used (it is missing, or it failed its integrity/compatibility checks); nothing was predicted: {e}")
    except (MappingError, DecisionsError, LasReadError, ValueError) as e:
        st.error(f"Cannot run: {e}")
    else:
        st.session_state["v2_result"] = {"key": key, "res": res, "files": files}


def stage_predict(fp, data, cur_out, dec, key) -> None:
    ins = cur_out.ins
    if ins is None:
        st.error("Prediction is not possible: the file or the decisions are invalid (see Stages 1-2).")
        return
    can_run = ins.can_predict_now
    skipped_only = (not ins.pending) and (not ins.prepared.ready)
    if can_run:
        st.caption("The model is obtained and its SHA-256 verified only when you press the button "
                   "(an installed copy is used if present; otherwise it is downloaded once from the private model repository).")
        if st.button("Run prediction", type="primary", key="v2_run"):
            run_prediction(fp, data, dec, key)
    elif skipped_only:
        st.error(f"SKIPPED: {ins.prepared.skip_reason_code}: {ins.prepared.skip_message}")
        st.button("Run prediction", disabled=True, key="v2_run")
        if st.button("Create skipped-file report (no predictions)", key="v2_skip_report"):
            run_prediction(fp, data, dec, key, needs_model=False)
    else:
        st.button("Run prediction", disabled=True, key="v2_run")
        st.warning("Prediction is blocked: resolve the pending decisions in Stage 2 first.")
    entry = st.session_state.get("v2_result")
    if entry and entry["key"] != key:
        st.info("The file or decisions changed since the last run, so the earlier result is hidden. Run again.")
        return
    if not entry:
        return
    res = entry["res"]
    tone, text = H.result_banner(res)
    (st.success if tone == "success" else st.error)(text)
    if res.status != "predicted":
        st.caption("A skipped file has no predictions. Its QC report and a full-row table of nulls can be downloaded in Stage 4.")
        return
    t = res.table
    st.markdown(H.cards_html([
        ("Depth rows", f"{res.n_rows:,}", "one output row per original row", ""),
        ("Predicted", f"{res.n_predicted:,}", "rows with >= 1 usable measurement", "good"),
        ("Unscored", f"{res.n_unscored:,}", "no usable measurement", "warn" if res.n_unscored else ""),
        ("Usable features", f"{len(res.prepared.usable_features)} of 6", ", ".join(res.prepared.usable_features), "")]), unsafe_allow_html=True)
    st.info(H.SPARSE_NOTE)
    classes = res.model_info["classes"]
    d0, d1 = float(t["depth"].min()), float(t["depth"].max())
    sel = (d0, d1)
    if d1 > d0:
        sel = st.slider("Depth window to draw (display only)", d0, d1, (d0, d1), key="v2_depth_window")
    view = t[(t["depth"] >= sel[0]) & (t["depth"] <= sel[1])]
    fig, info = H.well_log_figure(view, classes, max_points=H.PLOT_MAX_POINTS)
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    st.caption(f"Normalised model inputs (training units) beside the predicted lithofacies; gaps = missing measurements. "
               f"Drawing {info['n_plotted']:,} of {info['n_total']:,} rows in this window" +
               (" (display downsampling only: the model input, the prediction table and the exports always hold all rows)." if info["downsampled"] else "."))
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Input support (all rows)**")
        show_table(H.support_histogram(t))
        acc = H.support_accounting(t)
        st.caption(f"Levels 0-6 sum to {acc['total']:,} = all {acc['n_rows']:,} depth rows ({acc['predicted']:,} predicted). "
                   "Computed from the complete prediction table.")
    with c2:
        mode = st.selectbox("Show rows", H.ROW_FILTERS, key="v2_row_filter")
        k = st.slider("Sparse input: at most this many usable measurements", 1, 5, 2, key="v2_sparse_k")
        sub = H.filter_rows(t, mode, k)
        st.caption(f"Showing {len(sub):,} of {len(t):,} rows (display filter only; nothing is rejected or changed).")
    cols = ["original_row", "depth", "depth_unit", "row_status", "pred_code", "pred_name", "n_usable_measurements", "unavailable_features"]
    st.dataframe(sub[cols], hide_index=True, width="stretch", height=340)
    with st.expander(H.VOTE_SHARE_LABEL):
        st.caption("Averaged tree votes of the Random Forest. Not probabilities, not confidence.")
        row = st.number_input("Original row number", 0, int(len(t) - 1), 0, key="v2_vote_row")
        r = t.iloc[int(row)]
        if r["row_status"] == "predicted":
            st.plotly_chart(H.vote_share_figure(r, classes), width="stretch", config=PLOT_CFG)
        else:
            st.warning(f"Row {int(row)} was not predicted ({r['row_status']}).")


# ------------------------------------------------------------------ stage 4
def stage_export(key) -> None:
    entry = st.session_state.get("v2_result")
    if not entry or entry["key"] != key:
        st.info("No current result. Run a prediction (or create the skipped-file report) in Stage 3 first.")
        return
    res, files = entry["res"], entry["files"]
    tone, text = H.result_banner(res)
    (st.success if tone == "success" else st.error)(text)
    pv = H.provenance(res, files)
    st.subheader("Provenance")
    st.markdown(H.cards_html([("Rows", f"{pv['counts']['n_rows']:,}", "one per original depth row", ""),
                              ("Predicted", f"{pv['counts']['n_predicted']:,}", "", "good" if res.status == "predicted" else "bad"),
                              ("Unscored", f"{pv['counts']['n_unscored']:,}", "", ""), ("Run status", pv["status"].upper(), "", "good" if res.status == "predicted" else "bad")]),
                unsafe_allow_html=True)
    st.write(f"**Input file:** {pv['input_name']}  \n**Input SHA-256:** `{pv['input_sha256']}`  \n**Model SHA-256:** "
             f"`{pv['model_sha256'] or 'not loaded (file skipped before inference)'}`  \n**Created (UTC):** {pv['created_utc']}")
    st.subheader("Decisions applied")
    ds = H.decisions_summary(res)
    st.caption(f"{ds['n_choices']} explicit user choice(s) recorded. Nothing below was assigned silently." if ds["n_choices"]
               else "No explicit user choices were needed: every mapping and unit was accepted automatically by the safety rules.")
    st.markdown("**Curve mapping**")
    show_table(ds["mapping"])
    st.markdown("**Unit conversions**")
    show_table(ds["units"])
    st.markdown("**Sentinel reviews**")
    if len(ds["sentinel_reviews"]):
        show_table(ds["sentinel_reviews"])
    else:
        st.caption("No sentinel reviews were required.")
    if len(ds["sentinel_automatic"]):
        st.caption("Sentinel values handled automatically (physically impossible NULL markers):")
        show_table(ds["sentinel_automatic"])
    if ds["excluded"]:
        st.caption("Features you chose to exclude: " + ", ".join(ds["excluded"]))
    with st.expander("Raw decisions JSON (exactly as recorded in run_manifest.json)"):
        st.json(pv["decisions"])
    st.write("**Software:** " + ", ".join(f"{k} {v}" for k, v in pv["software"].items()))
    st.caption(pv["statements"]["disclaimer"])
    if res.vote_share_columns:
        st.caption(pv["statements"]["vote_shares"])
    st.subheader("Downloads (exact files produced by the approved export layer)")
    suffix = "" if res.status == "predicted" else " (skipped run: no predictions)"
    cols = st.columns(len(files))
    for c, (name, data) in zip(cols, files.items()):
        with c:
            st.download_button(f"{name}{suffix}", data=data, file_name=name, mime=H.MIME[name], key=f"v2_dl_{name}")
            st.caption(f"{len(data) / 1024:,.1f} KB" + (f" · SHA-256 {pv['export_hashes'].get(name, '')[:12]}..." if pv["export_hashes"].get(name) else ""))


# ------------------------------------------------------------------ main
def main() -> None:
    page_setup()
    st.markdown('<div class="ll-hero"><h1>LogLens v2</h1><p>Unseen-well LAS interpretation: lithofacies from wireline logs '
                '(frozen v1 Random Forest, trained on the public FORCE 2020 benchmark)</p></div>', unsafe_allow_html=True)
    st.caption(H.DISCLAIMER)
    tabs = st.tabs(STAGES)
    with tabs[0]:
        up = st.file_uploader("Upload a LAS file", type=["las", "LAS"], key="v2_upload")
    if up is None:
        reset_if_new_file(None)
        with tabs[0]:
            stage_upload(None, None, None)
        for t in tabs[1:]:
            with t:
                st.info("Upload a LAS file in Stage 1 first.")
        return
    data = up.getvalue()
    fp = H.file_fingerprint(up.name, data)
    reset_if_new_file(fp["id"])
    dec = gather_decisions(fp["id"])
    key = H.result_key(fp["id"], dec)
    base_out = cached_inspect(fp, data, H.build_decisions_dict({}, {}, {}, []))
    cur_out = cached_inspect(fp, data, dec) if base_out.ins is not None else base_out
    with tabs[0]:
        stage_upload(fp, base_out, cur_out)
    with tabs[1]:
        stage_qc(base_out, cur_out, fp, dec)
    with tabs[2]:
        if base_out.ins is None:
            st.error("Prediction is not possible for this file.")
        else:
            stage_predict(fp, data, cur_out, dec, key)
    with tabs[3]:
        stage_export(key)


main()
