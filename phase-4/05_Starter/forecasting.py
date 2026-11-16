"""Forecasting helpers for Task 16: headcount and exits, six months ahead, with an 80% range.

Model: I forecast a monthly flow (net change in headcount, or exits) with a small statsmodels SARIMAX regression:
AR(1) errors, a constant, two yearly seasonal harmonics and event columns (hiring freeze, hiring drive, appraisal
cycle, financial year end). Headcount is the last known headcount plus the cumulative sum of the simulated net changes,
so the range widens with the horizon.
Baseline: same month last year plus the yearly drift (the seasonal baseline from the task)."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

Z80 = 1.2815515655446004                      # the 10% to 90% points of a normal distribution
FLAGS = {"hiring_drive_flag": "drive", "appraisal_cycle_flag": "appraisal", "financial_year_end_flag": "fy_end"}
METHOD = "SARIMAX: AR(1), 2 seasonal harmonics, event columns; headcount = last value + cumulative net change"


def series_for(hist, dept):
    d = hist[hist["department_id"] == dept].copy()
    d["month"] = pd.to_datetime(d["month"])
    d = d.sort_values("month").set_index("month").asfreq("MS")
    assert d["headcount_end"].notna().all(), f"missing months for {dept}"
    return d


def fourier(index, k=2):
    m = np.asarray(index.month)
    cols = {}
    for j in range(1, k + 1):
        cols[f"sin{j}"] = np.sin(2 * np.pi * j * m / 12)
        cols[f"cos{j}"] = np.cos(2 * np.pi * j * m / 12)
    return pd.DataFrame(cols, index=index)


def freeze_dummy(events, dept, index):
    out = pd.Series(0.0, index=index)
    for r in events.itertuples():
        if r.department_id in ("ALL", dept) and "freeze" in str(r.event_name).lower():
            mask = (index >= pd.to_datetime(r.start_date)) & (index <= pd.to_datetime(r.end_date))
            out.loc[mask] = 1.0
    return out


def build_exog(d, events, dept, H):
    """Event columns for the history and for the next H months. No hiring drive is assumed in the future."""
    idx = d.index
    fut = pd.date_range(idx[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS")
    full = idx.append(fut)
    X = fourier(full)
    X["freeze"] = freeze_dummy(events, dept, full).values
    for col, name in FLAGS.items():
        vals = list(d[col].astype(float).values)
        for _ in range(H):
            vals.append(0.0 if col == "hiring_drive_flag" else vals[-12])   # same calendar month last year
        X[name] = vals
    Xtr, Xf = X.iloc[: len(idx)], X.iloc[len(idx):]
    keep = [c for c in Xtr.columns if Xtr[c].std() > 0]                      # drop columns that never change
    return Xtr[keep], Xf[keep]


def fit_flow(y, X):
    if X is not None and X.shape[1] == 0:
        X = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(y, exog=X, order=(1, 0, 0), trend="c").fit(disp=False, maxiter=300)


def simulate(res, Xf, H, n, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            s = res.simulate(nsimulations=H, repetitions=n, anchor="end", exog=Xf, random_state=seed)
        except TypeError:
            np.random.seed(seed)
            s = res.simulate(nsimulations=H, repetitions=n, anchor="end", exog=Xf)
    return np.asarray(s, dtype=float).reshape(H, -1)

def baseline(level, H, metric):
    y = level.astype(float)
    drift = y.iloc[-12:].mean() - y.iloc[-24:-12].mean()
    point = np.array([y.iloc[len(y) - 12 + h] for h in range(H)]) + drift
    sdiff = (y - y.shift(12)).dropna()
    sd = float((sdiff - sdiff.mean()).std())
    lo, hi = point - Z80 * sd, point + Z80 * sd
    if metric != "headcount_end":
        point, lo, hi = np.clip(point, 0, None), np.clip(lo, 0, None), np.clip(hi, 0, None)
    return {"point": point, "lo": lo, "hi": hi}


def forecast_series(d, events, dept, metric, H=6, n=1000, seed=0):
    level = d["headcount_end"].astype(float) if metric == "headcount_end" else d[metric].astype(float)
    y = (d["headcount_end"] - d["headcount_start"]).astype(float) if metric == "headcount_end" else level
    b = baseline(level, H, metric)
    if float(y.std()) == 0.0:                              # nothing ever changes (a one-person department)
        pt = np.full(H, float(level.iloc[-1]) if metric == "headcount_end" else float(y.iloc[-1]))
        return {"point": pt, "lo": pt.copy(), "hi": pt.copy(), "used": "constant", "base": b}
    Xtr, Xf = build_exog(d, events, dept, H)
    try:
        res = fit_flow(y, Xtr)
        paths = simulate(res, Xf.values if Xf.shape[1] else None, H, n, seed)
        used = "exog"
    except Exception:
        res = fit_flow(y, None)
        paths = simulate(res, None, H, n, seed)
        used = "simple"
    if metric == "headcount_end":
        paths = float(level.iloc[-1]) + np.cumsum(paths, axis=0)
    else:
        paths = np.clip(paths, 0.0, None)
    return {"point": paths.mean(axis=1), "lo": np.quantile(paths, 0.10, axis=1),
            "hi": np.quantile(paths, 0.90, axis=1), "used": used, "base": b}


def backtest(hist, events, combos, backs=(24, 18, 12, 6), H=6, n=500):
    """Hide the last `back` months, forecast H months, compare with what really happened. back=6 is the task's backtest."""
    rows = []
    for metric, dept in combos:
        d = series_for(hist, dept)
        truth = d["headcount_end"] if metric == "headcount_end" else d[metric]
        for back in backs:
            cut = len(d) - back
            r = forecast_series(d.iloc[:cut], events, dept, metric, H, n)
            actual = truth.iloc[cut: cut + H].astype(float).values
            for h in range(H):
                rows.append({"metric": metric, "department_id": dept, "window": back, "horizon": h + 1,
                             "month": truth.index[cut + h], "actual": actual[h],
                             "model": r["point"][h], "model_lo": r["lo"][h], "model_hi": r["hi"][h],
                             "base": r["base"]["point"][h], "base_lo": r["base"]["lo"][h],
                             "base_hi": r["base"]["hi"][h], "fit": r["used"]})
    return pd.DataFrame(rows)


def summarise(bt):
    g = bt.assign(
        err_model=(bt["actual"] - bt["model"]).abs(), err_base=(bt["actual"] - bt["base"]).abs(),
        in_model=((bt["actual"] >= bt["model_lo"] - 1e-9) & (bt["actual"] <= bt["model_hi"] + 1e-9)).astype(float),
        in_base=((bt["actual"] >= bt["base_lo"] - 1e-9) & (bt["actual"] <= bt["base_hi"] + 1e-9)).astype(float))
    out = g.groupby(["metric", "department_id"]).agg(
        mae_baseline=("err_base", "mean"), mae_model=("err_model", "mean"),
        range_hit_baseline=("in_base", "mean"), range_hit_model=("in_model", "mean"),
        mean_actual=("actual", "mean")).reset_index()
    out["model_vs_baseline"] = out["mae_model"] / out["mae_baseline"].replace(0, np.nan)
    return out.round(3)


def final_forecast(hist, events, sample, model_version, n=4000):
    combos = list(sample[["metric", "department_id"]].drop_duplicates().itertuples(index=False, name=None))
    out = []
    for metric, dept in combos:
        d = series_for(hist, dept)
        r = forecast_series(d, events, dept, metric, 6, n)
        months = pd.date_range(d.index[-1] + pd.offsets.MonthBegin(1), periods=6, freq="MS")
        for h in range(6):
            out.append({"metric": metric, "department_id": dept,
                        "forecast_month": months[h].strftime("%Y-%m-%d"),
                        "forecast_value": round(float(r["point"][h]), 1),
                        "lower_80": round(float(r["lo"][h]), 1), "upper_80": round(float(r["hi"][h]), 1),
                        "method": METHOD, "trained_through": d.index[-1].strftime("%Y-%m"),
                        "model_version": model_version})
    df = pd.DataFrame(out)
    df.insert(0, "forecast_id", [f"FC-{i + 1:04d}" for i in range(len(df))])
    return df