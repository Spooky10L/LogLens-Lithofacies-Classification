"""Documentation consistency: generated reference is current, links resolve, numbers match the saved results, no local paths."""
import io
import json
import re
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd
import pytest

from src.v2 import cli, reference_docs

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ("INTERVIEW_NOTES", "NEXT_STEPS", "CV_ENTRY", "app_legacy")
LOCAL_ONLY_RESTRICTED = ("EXTERNAL_LAS_TEST",)          # derived from a third-party dataset whose redistribution terms are unclarified
PUBLIC_DOCS = [ROOT / "README.md", ROOT / "THIRD_PARTY_NOTICES.md",
               *sorted(p for p in (ROOT / "docs").glob("*.md") if not any(n in p.name for n in PRIVATE + LOCAL_ONLY_RESTRICTED))]


def read(rel):
    return (ROOT / rel).read_text()


def test_units_and_mapping_reference_is_generated_from_the_code_and_current():
    assert read("docs/CURVE_MAPPING_AND_UNITS.md") == reference_docs.render()


def test_all_expected_documents_exist():
    for name in ("INSTALL_AND_MODEL", "CLI_GUIDE", "DASHBOARD_GUIDE", "CURVE_MAPPING_AND_UNITS", "TECHNICAL_METHODOLOGY",
                 "KNOWN_LIMITATIONS", "V2_QC_REFERENCE"):
        assert (ROOT / "docs" / f"{name}.md").is_file(), name


@pytest.mark.parametrize("doc", PUBLIC_DOCS, ids=lambda p: p.name)
def test_relative_links_resolve(doc):
    for target in re.findall(r"\]\(((?!https?:)[^)#\s]+)\)", doc.read_text()):
        assert (doc.parent / target).resolve().exists(), f"{doc.name}: broken link {target}"


def test_public_documents_expose_no_local_paths_or_private_files():
    results = [f for f in sorted((ROOT / "results").rglob("*")) if f.suffix in (".json", ".md") and "v2_external" not in f.parts]
    files = PUBLIC_DOCS + results + [ROOT / "models/v1/model_manifest.json", ROOT / "models/v1/qc_reference_thresholds.json", ROOT / "LICENSE"]
    for f in files:
        t = f.read_text()
        for bad in ("/Users/", "/home/", "C:\\Users", "Downloads/", "/private/tmp", "/tmp/claude"):
            assert bad not in t, f"{f.name} contains {bad!r}"
    for doc in PUBLIC_DOCS:
        for name in PRIVATE:
            assert name not in doc.read_text(), f"{doc.name} mentions a local-only file ({name})"


def test_readme_documents_the_pinned_versions_and_core_caveats():
    readme = read("README.md")
    for line in read("requirements.txt").splitlines():
        if "==" in line and not line.startswith("#"):
            pkg, ver = line.split("==")
            assert ver in readme, f"README does not mention {pkg} {ver}"
    for must in ("MIT License", "CC BY 4.0", "10.5281/zenodo.4351156", "not calibrated probability", "provisional", "Known limitations",
                 "No external-basin accuracy has been measured", "SHA-256", "is not in Git", "THIRD_PARTY_NOTICES.md", "Changes made",
                 "does **not** override", "real release download has not been tested", "real `git clone` from GitHub has not been tested",
                 "042d926c26ef2fa1c57edd251abfd0479d285bab2f51a36164472ddfdde124b3"):
        assert must in readme, must
    assert "<URL" not in readme and "https://<" not in readme                                  # no placeholder addresses
    lic = read("LICENSE")                                                                       # explicit holder, scope, third-party carve-out
    assert "LogLens authors" not in lic and re.search(r"^Copyright \(c\) 2026 \S+( \S+)+$", lic, re.M)
    assert "does not override" in lic and "THIRD_PARTY_NOTICES.md" in lic and "NOLD 2.0" in lic
    tp = read("THIRD_PARTY_NOTICES.md")
    for must in ("CC BY 4.0", "NOLD 2.0", "10.5281/zenodo.4351156", "Changes made", "not endorsed", "042d926c26ef2fa1c57edd251abfd0479d285bab2f51a36164472ddfdde124b3",
                 "Bormann", "Aursand", "Dilib", "Manral", "Dischington", "No separate licence has been chosen for the model file"):
        assert must in tp, must
    for line in read("requirements.txt").splitlines():
        if "==" in line and not line.startswith("#"):
            pkg, ver = line.split("==")
            assert re.search(rf"\| {re.escape(pkg)} \| {re.escape(ver)} \|", tp), f"THIRD_PARTY_NOTICES missing {pkg} {ver}"
    for author in ("Bormann", "Aursand", "Dilib", "Manral", "Dischington"):
        assert author in readme


def test_methodology_numbers_match_the_saved_results():
    doc = read("docs/TECHNICAL_METHODOLOGY.md")
    m = json.loads(read("models/v1/metrics.json"))["metrics_validation"]["random_forest"]
    for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
        assert f"{m[k]:.4f}" in doc
    ref = json.loads(read("models/v1/qc_reference_thresholds.json"))
    assert f"{ref['n_depth_rows_total']:,}" in doc and ref["warning_criterion"]["fraction_outside"] == 0.30 and "30 %" in doc
    S = pd.read_csv(ROOT / "results/v2_dropout/dropout_summary.csv").set_index("config")
    for cfg in ("all6", "-GR", "-RHOB", "-NPHI", "-RDEP", "-DTC", "-CALI", "-GR-RHOB", "-NPHI-RDEP"):
        assert f"{S.loc[cfg, 'macro_f1']:.4f}" in doc, cfg
    meta = json.loads(read("results/v2_dropout/dropout_audit_metadata.json"))
    assert f"{meta['n_common_rows']:,}" in doc and f"{100 * meta['common_fraction']:.2f} %" in doc
    for must in ("94 training and 24 validation", "not calibrated probability", "provisional", "not universal geological limits",
                 "sensitivity analysis, not an independent validation", "Basement", "not scorable"):
        assert must in doc, must


def test_limitations_cover_every_required_caveat():
    t = read("docs/KNOWN_LIMITATIONS.md")
    for must in ("Norwegian Sea", "No external-basin validation", "single held-out group split", "Class imbalance", "Uncalibrated Random Forest vote shares",
                 "Four-of-six", "30 % QC warning criterion", "not calibrated probability", "does not replace petrophysical interpretation"):
        assert must.lower() in t.lower(), must


def test_install_guide_matches_the_committed_model_manifest():
    man = json.loads(read("models/v1/model_manifest.json"))
    doc = read("docs/INSTALL_AND_MODEL.md")
    assert man["sha256"] in doc and f"{man['size_bytes']:,}" in doc and man["required"]["sklearn"] in doc
    assert "--install" in doc and "--verify" in doc and "No release asset has been published yet" in doc
    assert "a real release download has not been tested" in doc and "real `git clone` from GitHub" in doc and "Not tested" in doc
    assert not re.search(r"https://<|<the-release|<address|<URL", doc)                               # no placeholder addresses
    assert "STATUS_PLACEHOLDER" not in doc and "Clean-environment test status" in doc


def test_cli_guide_flags_and_exit_codes_match_the_parser():
    guide = read("docs/CLI_GUIDE.md")
    helps = ""
    for sub in ("inspect", "predict"):
        buf = io.StringIO()
        with pytest.raises(SystemExit), redirect_stdout(buf):
            cli.main([sub, "--help"])
        helps += buf.getvalue()
    for flag in ("--out", "--decisions", "--overwrite", "--no-vote-shares", "--no-inputs"):
        assert flag in helps and flag in guide, flag
    for code, phrase in {"0": "0 success", "2": "2 unreadable", "3": "3 file skipped", "4": "4 unresolved", "5": "5 model failed", "6": "6 output exists"}.items():
        assert re.search(rf"^\| {code} \|", guide, re.M), code
        assert phrase in cli.__doc__, phrase
    for must in ("python -m src.v2 inspect", "python -m src.v2 predict", "--install", "--verify", "src.v2.survey", "not calibrated probability"):
        assert must in guide, must


def test_restricted_external_material_stays_out_of_the_public_files():
    gi = read(".gitignore").splitlines()
    assert "results/v2_external/" in gi and "docs/EXTERNAL_LAS_TEST.md" in gi                   # kept local, not deleted
    public = PUBLIC_DOCS + [ROOT / "app_v2.py"] + sorted((ROOT / "src").rglob("*.py")) + [ROOT / "docs/V2_QC_REFERENCE.md"]
    banned = ["v2_external", "EXTERNAL_LAS_TEST"]
    local_meta = ROOT / "results" / "v2_external" / "survey_aggregate.json"
    if local_meta.exists():                              # also guard the source's own name and statistics, read from the local file (not hard-coded here)
        agg = json.loads(local_meta.read_text())
        banned += [agg["originator"], agg["dataset"].split(",")[0], f"{agg['aggregate']['n_files']:,}"]
    for f in public:
        t = f.read_text()
        for bad in banned:
            assert bad not in t, f"{f.name} mentions restricted material"
    claims = " ".join((read("README.md") + read("docs/KNOWN_LIMITATIONS.md") + read("docs/TECHNICAL_METHODOLOGY.md")).split())
    for must in ("compatibility", "not model validation", "no accuracy has been measured", "No external-basin accuracy has been measured"):
        assert must in claims, must
    assert "validated on external" not in claims.lower() and "external validation" not in claims.lower().replace("no external-basin validation", "")
    local = ROOT / "results" / "v2_external"
    if local.exists():                                                                          # local research results are preserved, and must stay unpublished-safe
        agg = json.loads((local / "survey_aggregate.json").read_text())
        assert agg["labels_available_for_scoring"] is False and "Commercial reproduction not allowed" in agg["terms_as_stated_in_the_dataset_metadata"]
        assert all("class_counts" not in c for c in json.loads((local / "workflow_cases.json").read_text())["cases"])
