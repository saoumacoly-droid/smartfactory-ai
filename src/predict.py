"""Shared validation and scoring for batch and single-record inference."""
import numpy as np
import pandas as pd
from .data import FEATURES, BOUNDS, TYPES

def validate(frame):
    if len(frame)==0:
        raise ValueError("Upload at least one row.")
    missing = sorted(set(FEATURES)-set(frame.columns))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    X = frame[FEATURES].copy()
    if not X.machine_type.isin(TYPES).all():
        raise ValueError("machine_type must be Assembly, Press or Conveyor.")
    for col,(low,high) in BOUNDS.items():
        X[col] = pd.to_numeric(X[col], errors="coerce")
        if not np.isfinite(X[col]).all() or not X[col].between(low,high).all():
            raise ValueError(f"{col} must be numeric and between {low} and {high}.")
    return X

def score(frame, bundle):
    X = validate(frame)
    p = bundle["model"].predict_proba(X)[:,1]
    threshold = bundle["threshold"]
    result = frame.drop(columns=["failure_next_24h"],errors="ignore").copy()
    result["model_risk_score"] = p.round(4)
    result["review_flag"] = np.where(p>=threshold, "Review", "Routine")
    return result
