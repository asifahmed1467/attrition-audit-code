"""Shared preprocessing and helpers for the attrition audit experiments."""
import numpy as np
import pandas as pd

DROP = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
NOMINAL = ["BusinessTravel", "Department", "EducationField", "JobRole", "MaritalStatus"]
GENDERS = ["Female", "Male"]
MARITAL = ["Divorced", "Married", "Single"]
GROUPS = [f"{g}-{m}" for g in GENDERS for m in MARITAL]
SEED = 42


def load(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    y = (d["Attrition"] == "Yes").astype(int).to_numpy()
    raw = d.drop(columns=DROP + ["Attrition"]).reset_index(drop=True)
    return raw, y


def encode(raw, columns=None, unaware=False):
    """One-hot encode nominal features; binary-encode Gender and OverTime.
    If `columns` is given, reindex to those columns (for counterfactual copies)."""
    X = raw.copy()
    X["Gender"] = (X["Gender"] == "Male").astype(int)
    X["OverTime"] = (X["OverTime"] == "Yes").astype(int)
    for c in NOMINAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=sorted(raw_categories[c]))
    X = pd.get_dummies(X, columns=NOMINAL, dtype=float)
    if unaware:
        X = X.drop(columns=["Gender"] + [c for c in X.columns if c.startswith("MaritalStatus_")])
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X.astype(float)


raw_categories = {}


def init_categories(raw):
    for c in NOMINAL:
        raw_categories[c] = sorted(raw[c].astype(str).unique())


def group_labels(raw):
    return (raw["Gender"].astype(str) + "-" + raw["MaritalStatus"].astype(str)).to_numpy()


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def best_f1_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    best, bt = -1, 0.5
    for t in grid:
        pr = p >= t
        tp = (pr & (y == 1)).sum()
        fp = (pr & (y == 0)).sum()
        fn = (~pr & (y == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best:
            best, bt = f1, t
    return bt


# ---------- DeLong test (fast version, Sun and Xu 2014) ----------
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def delong(y, p1, p2):
    order = np.argsort(-y)
    y = y[order]
    preds = np.vstack([p1, p2])[:, order]
    m = int(y.sum())
    n = len(y) - m
    k = 2
    tx = np.array([_midrank(preds[r, :m]) for r in range(k)])
    ty = np.array([_midrank(preds[r, m:]) for r in range(k)])
    tz = np.array([_midrank(preds[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    S = sx / m + sy / n
    diff = aucs[0] - aucs[1]
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    from scipy.stats import norm
    z = diff / np.sqrt(var)
    return aucs, diff, 2 * norm.sf(abs(z))
