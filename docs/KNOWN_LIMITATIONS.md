# Known limitations

Read these before relying on any LogLens output. LogLens is an independent student research prototype for educational and research
purposes and a decision-support tool; its output does not replace petrophysical interpretation or geoscientist review.

## Scope of the evidence
1. **One region, one benchmark.** The model was trained and validated only on FORCE 2020 wells from the Norwegian Sea. Performance on
   other basins, tools, vintages or hole conditions is **unknown**.
2. **No external-basin validation yet.** The v2 workflow was exercised, locally, on a collection of LAS files from outside FORCE 2020 to check **compatibility** (parsing,
   curve mapping, units, QC, refusals, row preservation). That is **not model validation**: those logs carry no labels in the LogLens class scheme, so **no accuracy
   on external data has been measured**, and nothing about the quality of predictions outside the Norwegian Sea can be concluded. The external files and everything derived from them
   are not published with this repository. Expect domain shift (hole size, lithology, neutron matrix scale, tool vintage) on any new basin; the QC distribution warning is the only
   built-in signal of it.
3. **A single held-out group split.** 94 training / 24 validation wells, one random seed. The reported metrics are a single estimate without
   a confidence interval; repeated grouped cross-validation has not been done. The numbers are not official FORCE 2020 scores.
4. **Labels are interpretations.** Training and scoring labels come from expert interpretation, not core, and some wells are noisier than others.

## The model
5. **Class imbalance and rare classes.** Shale is about 66 % of validation samples. Dolomite (F1 0.00), Halite (0.07), Tuff (0.20), Marl (0.24)
   and Sandstone/Shale (0.31) are weak; Basement is present in one training well and cannot be scored.
6. **Each depth is classified on its own.** There is no bed continuity, no depth context and no geological sequence logic, so output can flicker
   between classes over thin intervals.
7. **Uncalibrated Random Forest vote shares.** They are the **Random Forest model vote share (not calibrated probability)**. They are not probabilities
   or confidence scores and must not be thresholded as if they were.
8. **Missing logs hurt.** The dropout sensitivity analysis shows large drops when curves are unavailable (removing RHOB or GR is worst). Rows
   predicted from only one or two curves are weakly supported; they are not rejected, but `n_usable_measurements` shows how thin the support is.
9. **Median imputation is not a petrophysical estimate.** A missing curve is filled by a training median plus an indicator flag.

## Thresholds that are provisional
10. **Four-of-six feature-availability rule** is a judgement, not an established cutoff, and was not tuned or validated.
11. **The 30 % QC warning criterion** is provisional and unvalidated. The P1-P99 reference ranges describe 94 FORCE wells and are not universal limits.
12. **Sentinel markers and "credible maximum" values** are provisional engineering margins, not fitted to data.

## Inputs and conversions
13. **Only six curves.** No PEF, SP, photoelectric, spectral GR or NMR information is used.
14. **NPHI matrix scale is not harmonised.** Limestone, sandstone and dolomite neutron scales differ; unit conversion does not change that, and the FORCE
    curve header does not state the matrix.
15. **GR is tool- and calibration-dependent.** Only the unit is checked.
16. **Curve identity is a heuristic.** Mnemonics and descriptions provide evidence, not proof; that is why aliases require confirmation. Vendor
    mnemonics outside the approved list need a manual selection.
17. **Supported formats:** LAS 1.2 and 2.0 (wrapped or not), depth-indexed. LAS 3.0 and time-indexed logs are refused. Encodings other than UTF-8, cp1252
    and latin-1 were not tested.

## Engineering status
18. **Clean-install reproducibility** was tested only as described in `docs/INSTALL_AND_MODEL.md` (a fresh working tree and fresh virtual
    environment on one macOS machine, Python 3.13.7). Other operating systems and Python versions are untested.
19. **The model is not publicly distributed** (about 748 MB; not in Git, and no release asset has been published). A new user must obtain the file from the
    project owner or retrain. A hosted (Streamlit Cloud) dashboard can instead retrieve it from a **private** Hugging Face repository, pinned to one revision,
    on the first prediction request when no valid local model exists. That needs the project owner's read-only token as the `HF_READ_TOKEN` secret, so it is
    not a public download route; the CLI and Python API never download anything. The download is checked against the committed SHA-256 and size before loading.
    The project's tests use a mocked download only, memory use on a hosted server has not been measured, and a fresh server may need to download the file again.
    See `docs/INSTALL_AND_MODEL.md` (section 5).
20. **Vote-share digits** can differ in the last bits between runs (parallel tree summation); predicted classes do not.
21. **Not production software.** No authentication, multi-user handling, audit database or performance guarantees; very large uploads are bounded by Streamlit's upload limit.
