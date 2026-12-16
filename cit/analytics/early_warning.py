"""Early-warning models: does today's data signal tomorrow's credit deterioration?

Two targets (both look 12 months ahead):
  * ``recession_12m``   - any NBER recession month in t+1..t+12 (rows already in a
                          recession are dropped: we want onset warnings).
  * ``delinquency_up``  - business-loan delinquency rises by >= 0.5pp over t..t+12.

Features come from the *as-known* panel so the model only sees published data.
Honest caveat: since 1990 there are only four US recessions. Treat outputs as a
structured view of the evidence, not a forecast with tight error bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = {
    "T10Y3M": "Yield curve 10Y-3M",
    "BAA10Y": "Baa corporate spread",
    "ff_chg12": "Fed funds, 12m change",
    "unrate_chg12": "Unemployment, 12m change",
    "DRTSCILM": "Banks tightening C&I standards",
}
HORIZON = 12
DELINQ_THRESHOLD = 0.5


def make_targets(actual: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame(index=actual.index)
    rec = actual["USREC"]
    fwd = pd.concat([rec.shift(-h) for h in range(1, HORIZON + 1)], axis=1)
    t["recession_12m"] = fwd.max(axis=1).where(fwd.notna().all(axis=1))
    t["in_recession"] = rec
    d = actual["DRBLACBS"]
    t["delinquency_up"] = ((d.shift(-HORIZON) - d) >= DELINQ_THRESHOLD).astype(float).where(d.shift(-HORIZON).notna() & d.notna())
    return t


def model_frame(known: pd.DataFrame, actual: pd.DataFrame, target: str) -> pd.DataFrame:
    X = known[list(FEATURES)].copy()
    y = make_targets(actual)
    df = X.join(y, how="left")
    if target == "recession_12m":
        df = df[df["in_recession"] == 0]
    return df.dropna(subset=list(FEATURES))


def fit_logit(df: pd.DataFrame, target: str):
    d = df.dropna(subset=[target])
    X = sm.add_constant(d[list(FEATURES)])
    model = sm.Logit(d[target], X).fit(disp=False, maxiter=200)
    # Newey-West style robustness is not available for Logit; report plain SEs but
    # remember overlapping 12m targets make them optimistic.
    return model


def coef_table(model) -> pd.DataFrame:
    tab = pd.DataFrame({
        "coef": model.params, "std_err": model.bse, "p_value": model.pvalues,
    })
    tab.index = [FEATURES.get(i, "Intercept" if i == "const" else i) for i in tab.index]
    return tab


def latest_probability(model, df: pd.DataFrame) -> tuple[pd.Timestamp, float]:
    row = df[list(FEATURES)].dropna().iloc[[-1]]
    p = float(model.predict(sm.add_constant(row, has_constant="add"))[0])
    return row.index[0], p


def in_sample_probability(model, df: pd.DataFrame) -> pd.Series:
    X = sm.add_constant(df[list(FEATURES)], has_constant="add")
    return pd.Series(model.predict(X), index=df.index, name="probability")


MODELS = {
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
    "Random forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=12, random_state=0),
    "Gradient boosting": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0),
}


def backtest(df: pd.DataFrame, target: str, start: str = "2000-01-01", refit_every: int = 12) -> pd.DataFrame:
    """Expanding-window pseudo out-of-sample predictions.

    At month t a model may only train on rows whose 12m target is already resolved,
    i.e. dated t-HORIZON or earlier.
    """
    d = df.dropna(subset=[target])
    dates = d.index[d.index >= pd.Timestamp(start)]
    preds = {name: pd.Series(np.nan, index=dates) for name in MODELS}
    for i in range(0, len(dates), refit_every):
        block = dates[i:i + refit_every]    # predicted in one call: month-by-month calls are far slower
        train = d[d.index <= block[0] - pd.DateOffset(months=HORIZON)]
        if train[target].nunique() < 2:
            continue
        for n, f in MODELS.items():
            m = f().fit(train[list(FEATURES)], train[target])
            preds[n].loc[block] = m.predict_proba(d.loc[block, list(FEATURES)])[:, 1]
    out = pd.DataFrame(preds)
    out["actual"] = d.loc[dates, target]
    return out


def score_backtest(bt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n in MODELS:
        m = bt[[n, "actual"]].dropna()
        if m["actual"].nunique() < 2:
            continue
        rows.append({
            "model": n,
            "AUC": roc_auc_score(m["actual"], m[n]),
            "Brier score": brier_score_loss(m["actual"], m[n]),
            "Base-rate Brier": brier_score_loss(m["actual"], np.full(len(m), m["actual"].mean())),
            "months": len(m),
            "positive months": int(m["actual"].sum()),
        })
    return pd.DataFrame(rows).set_index("model")


def lead_lag(known: pd.DataFrame, actual: pd.DataFrame, max_lead: int = 24) -> pd.DataFrame:
    """Correlation of each indicator at t with the change in business-loan
    delinquency over t..t+h. Shows *how far ahead* each signal carries information."""
    d = actual["DRBLACBS"]
    rows = {}
    for col, label in FEATURES.items():
        x = known[col]
        rows[label] = [x.corr(d.shift(-h) - d) for h in range(3, max_lead + 1, 3)]
    return pd.DataFrame(rows, index=list(range(3, max_lead + 1, 3))).rename_axis("lead (months)")
