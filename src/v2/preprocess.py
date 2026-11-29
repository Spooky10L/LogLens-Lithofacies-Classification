"""Turn a table of curves (already in TRAINING UNITS) into the model's input table.

Step 1 scope only: it reuses v1's own cleaning code so training and inference cannot drift apart.
Mnemonic matching and unit conversion come in later steps; this function assumes the six
columns already carry the training names and units (GR gAPI, RHOB g/cm3, NPHI v/v,
RDEP ohm.m, DTC us/ft, CALI inch).

Structural safety rule: the output contains ONLY the six FEATURES, in the training order.
Label, confidence, depth and location columns can be present in the input; they are never
copied across, so the model cannot see them.
"""
from __future__ import annotations

import pandas as pd

from ..force_v1 import FEATURES, clean_values


def prepare_features(curves: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in curves.columns]
    if missing:
        raise KeyError(f"prepare_features: missing feature columns {missing}")
    picked = curves[FEATURES].copy()            # selection BY NAME: nothing else gets through
    cleaned = clean_values(picked)              # -999.25 / inf / <=0 (RHOB,RDEP,DTC,CALI) -> NaN, as in training
    out = cleaned[FEATURES].astype("float64")   # training order, float64
    assert list(out.columns) == FEATURES
    return out
