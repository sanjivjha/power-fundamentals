"""Companion script for Chapter 3, The machine learning toolkit (Power Fundamentals).

Every number quoted in Chapter 3 is printed by this script. Run it from the repository root:

    python companion/ch03_ml_toolkit.py

Requirements: Python 3.10+, NumPy, pandas, scikit-learn, Matplotlib. XGBoost is optional;
without it the script uses scikit-learn's HistGradientBoosting models instead and says so.

All data is synthetic and generated here with a fixed seed (SEED below), so the results are
reproducible. Three datasets are built:

  A. Three years of hourly load and temperature for a synthetic regional system with a
     hot-season peak, with realistic defects injected (gaps, unit errors, stale values,
     and a weather file stamped in UTC while the load is in local time, UTC+5:30).
  B. Fault records on a distribution feeder: three-phase current and voltage magnitudes
     and zero-sequence current for normal events and LG, LL, LLG, and LLL faults.
  C. AC power-flow samples on a small 5-bus network solved by Newton-Raphson.

Figures are written to images/ch03/ (300 DPI PNG and SVG) with the book style.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit, train_test_split
from sklearn.compose import TransformedTargetRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.calibration import calibration_curve

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAVE_XGB = True
except ImportError:  # fall back to scikit-learn's histogram gradient boosting
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    HAVE_XGB = False

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))
try:
    from bookstyle import apply, save, COLORS, FULL
except ImportError:  # minimal stand-in so the script runs outside the book repository
    COLORS = {"dark": "#1F3864", "accent": "#C00000", "mid": "#5B7DB1",
              "gray1": "#7F7F7F", "gray2": "#BFBFBF", "fill": "#F2F2F2"}
    FULL = (6.0, 3.6)

    def apply():
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, fig_id, chapter):
        out = Path("images") / f"ch{chapter:02d}"
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{fig_id}.png", dpi=300)
        plt.close(fig)

SEED = 2026
ZMAX = 8          # robust z-score limit for the weekly-residual check
DARK, ACCENT, MID, G1, G2, FILL = (COLORS[k] for k in ("dark", "accent", "mid", "gray1", "gray2", "fill"))
apply()


def gb_regressor(**kw):
    if HAVE_XGB:
        return XGBRegressor(n_estimators=kw.get("n", 300), max_depth=kw.get("depth", 6),
                            learning_rate=kw.get("lr", 0.08), subsample=0.8, colsample_bytree=0.8,
                            max_bin=64, random_state=SEED, n_jobs=1)
    return HistGradientBoostingRegressor(max_iter=kw.get("n", 300), max_depth=kw.get("depth", 6),
                                         learning_rate=kw.get("lr", 0.08), random_state=SEED)


def gb_classifier(**kw):
    if HAVE_XGB:
        return XGBClassifier(n_estimators=kw.get("n", 300), max_depth=kw.get("depth", 4),
                             learning_rate=kw.get("lr", 0.1), subsample=0.8, colsample_bytree=0.8,
                             max_bin=64, random_state=SEED, n_jobs=1)
    return HistGradientBoostingClassifier(max_iter=kw.get("n", 300), max_depth=kw.get("depth", 4),
                                          learning_rate=kw.get("lr", 0.1), random_state=SEED)


GB_NAME = "XGBoost" if HAVE_XGB else "Gradient boosting (scikit-learn)"


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def mape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(np.abs((y - p) / y)) * 100)


def reg_metrics(y, p):
    return {"RMSE": rmse(y, p), "MAE": float(mean_absolute_error(y, p)),
            "MAPE": mape(y, p), "R2": float(r2_score(y, p))}


def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# =============================================================================
# A. Hourly load and temperature with defects
# =============================================================================
def make_temperature(rng, idx_half):
    """Temperature in deg C on a 30-minute local-time grid (hot season peaking in May)."""
    doy = idx_half.dayofyear.values + idx_half.hour.values / 24 + idx_half.minute.values / 1440
    hod = idx_half.hour.values + idx_half.minute.values / 60
    seasonal = 26 + 7 * np.cos(2 * np.pi * (doy - 140) / 365.25) - 3 * np.exp(-((doy - 205) / 30) ** 2)
    diurnal_amp = 5.5 - 2.0 * np.exp(-((doy - 205) / 35) ** 2)          # smaller swing in the monsoon
    diurnal = diurnal_amp * np.cos(2 * np.pi * (hod - 15) / 24)
    ndays = len(idx_half) // 48 + 2
    anom = np.zeros(ndays)
    for d in range(1, ndays):                                              # day-to-day weather anomaly
        anom[d] = 0.75 * anom[d - 1] + rng.normal(0, 1.8)
    day = (np.arange(len(idx_half)) // 48)
    frac = (np.arange(len(idx_half)) % 48) / 48
    anom_s = anom[day] * (1 - frac) + anom[day + 1] * frac                 # smooth between days
    noise = rng.normal(0, 0.35, len(idx_half))
    return seasonal + diurnal + anom_s + noise


def make_load(rng, idx, temp_local, holidays):
    """Hourly system load in MW, driven by calendar, temperature, and growth."""
    h = idx.hour.values
    dow = idx.dayofweek.values
    years = (idx - idx[0]).days.values / 365.25
    base = 5200 * (1.045 ** years)                                         # 4.5% annual growth
    shape = (0.80 + 0.10 * np.exp(-((h - 10) / 3.0) ** 2) + 0.20 * np.exp(-((h - 20) / 2.2) ** 2)
             - 0.08 * np.exp(-((h - 3) / 2.5) ** 2))
    weekend = np.where(dow == 6, 0.90, np.where(dow == 5, 0.95, 1.0))
    hol = np.isin(idx.normalize(), holidays)
    holiday_factor = np.where(hol, 0.88, 1.0)
    t3 = pd.Series(temp_local, index=idx).rolling(3, min_periods=1).mean().values  # thermal lag
    cooling = 45 * np.maximum(t3 - 26, 0) + 1.5 * np.maximum(t3 - 26, 0) ** 2
    heating = 25 * np.maximum(16 - t3, 0)
    ar = np.zeros(len(idx))
    eps = rng.normal(0, 15, len(idx))
    for i in range(1, len(idx)):
        ar[i] = 0.92 * ar[i - 1] + eps[i]
    load = (base * shape + cooling * (base / 5200) + heating) * weekend * holiday_factor + ar
    return load, hol


def inject_defects(rng, load):
    """Return a raw copy of the load with SCADA/historian defects and a log of what was injected."""
    raw = load.copy()
    n = len(raw)
    log = {"gap_hours": 0, "unit_errors": [], "zeros": [], "stale_hours": 0}
    gap_mask = np.zeros(n, bool)
    for _ in range(40):                                                    # communication losses
        s, L = rng.integers(200, n - 200), rng.integers(1, 13)
        gap_mask[s:s + L] = True
    s = int(n * 0.43)
    gap_mask[s:s + 72] = True                                             # one 3-day historian outage
    stale_mask = np.zeros(n, bool)
    for _ in range(12):                                                    # frozen (stale) values
        s, L = rng.integers(200, n - 200), rng.integers(6, 25)
        raw[s:s + L] = raw[s]
        stale_mask[s + 1:s + L] = True
    ue = rng.choice(np.where(~gap_mask)[0], 15, replace=False)            # MW written as kW
    raw[ue] = raw[ue] * 1000
    zz = rng.choice(np.where(~gap_mask)[0], 10, replace=False)            # meter resets to zero
    raw[zz] = 0.0
    raw[gap_mask] = np.nan
    log["gap_hours"] = int(gap_mask.sum())
    log["unit_errors"] = ue
    log["zeros"] = zz
    log["stale_hours"] = int(stale_mask.sum())
    return raw, log, gap_mask, stale_mask


def clean_series(raw, idx, train, hol):
    """Rule-based cleaning, split first.

    Fixed physical rules (range and stale runs) run on every year. The range limit and the
    learned median-based z-score come from the training years only, the z-score rule is applied
    to the training years only, and holidays (and the week after them, whose weekly residual
    compares against a holiday) are never flagged by it, because the calendar explains them."""
    s = pd.Series(raw, index=idx)
    flags = pd.DataFrame(index=idx)
    flags["missing"] = s.isna()
    limit = 3 * np.nanmedian(raw[train])                                   # from training years only
    flags["range"] = (s <= 0) | (s > limit)
    s1 = s.mask(flags["range"])
    weekly = s1.shift(168)
    resid = (s1 - weekly).where(train)                                     # training years only
    med = resid.rolling(24 * 28, min_periods=200, center=True).median()
    mad = (resid - med).abs().rolling(24 * 28, min_periods=200, center=True).median()
    z = 0.6745 * (resid - med) / mad
    hol_s = pd.Series(hol, index=idx)
    near_hol = hol_s | hol_s.shift(168, fill_value=False)
    flags.attrs["z"] = z
    flags.attrs["near_hol"] = near_hol
    flags["zscore"] = (z.abs() > ZMAX) & ~near_hol
    same = s1.diff().eq(0)
    run_id = (~same).cumsum()
    run_len = same.groupby(run_id).transform("sum")
    flags["stale"] = same & (run_len >= 3)                                 # 4+ identical values
    bad = flags[["range", "zscore", "stale"]].any(axis=1)
    clean = s.mask(bad)
    return clean, flags, bad


def impute(series, method):
    s = series.copy()
    if method == "forward fill":
        return s.ffill()
    if method == "linear interpolation":
        return s.interpolate(limit_direction="both")
    if method == "same hour last week":
        out = s.copy()
        for _ in range(6):
            out = out.fillna(out.shift(168))
        return out.ffill()
    if method == "hybrid":                                                  # short gaps linear, long seasonal
        gap = s.isna()
        run = gap.groupby((~gap).cumsum()).transform("sum")
        lin = s.interpolate(limit_direction="both")
        sea = impute(s, "same hour last week")
        return lin.where(~gap | (run <= 3), sea)
    raise ValueError(method)


def build_features(df, temp_col, one_hot=True):
    """24-hour-ahead feature matrix: only inputs known 24 hours before the target hour.

    one_hot=True gives hour and weekday as 31 indicator columns (for linear models);
    one_hot=False keeps them as two integer columns (trees split on them directly)."""
    X = pd.DataFrame(index=df.index)
    X["lag24"] = df["load_filled"].shift(24)
    X["lag48"] = df["load_filled"].shift(48)
    X["lag168"] = df["load_filled"].shift(168)
    X["level7d"] = df["load_filled"].shift(24).rolling(168).mean()          # recent level, tracks growth
    X["lag24_imputed"] = df["imputed"].shift(24).astype(float)
    X["temp_fc"] = df[temp_col]
    X["cdd"] = np.maximum(df[temp_col] - 26, 0)
    X["hdd"] = np.maximum(16 - df[temp_col], 0)
    X["temp_fc_3h"] = df[temp_col].rolling(3, min_periods=1).mean()
    X["holiday"] = df["holiday"].astype(float)
    X["doy_sin"] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
    if not one_hot:
        X["hour"] = df.index.hour.astype(float)
        X["weekday"] = df.index.dayofweek.astype(float)
        return X
    for k in range(24):
        X[f"h{k:02d}"] = (df.index.hour == k).astype(float)
    for k in range(7):
        X[f"d{k}"] = (df.index.dayofweek == k).astype(float)
    return X


def part_a(results):
    header("A. Load forecasting data: defects, cleaning, imputation, features")
    rng = np.random.default_rng(SEED)
    idx_half = pd.date_range("2023-01-01", "2025-12-31 23:30", freq="30min")
    temp_half = make_temperature(rng, idx_half)
    idx = pd.date_range("2023-01-01", "2025-12-31 23:00", freq="h")
    temp_local = pd.Series(temp_half, index=idx_half).reindex(idx).values
    holidays = pd.to_datetime([f"{y}-{md}" for y in (2023, 2024, 2025)
                               for md in ("01-26", "03-08", "04-14", "08-15", "10-02", "10-24",
                                          "11-12", "12-25")])
    load, hol = make_load(rng, idx, temp_local, holidays)
    print(f"Hours: {len(idx)}; load mean {load.mean():.0f} MW, min {load.min():.0f} MW, "
          f"max {load.max():.0f} MW; 2025 peak {load[idx.year == 2025].max():.0f} MW")
    print(f"Temperature: min {temp_local.min():.1f} C, max {temp_local.max():.1f} C")
    results["load_peak_2025"] = load[idx.year == 2025].max()
    results["load_mean"] = load.mean()
    results["load_peak_2023"] = load[idx.year == 2023].max()

    # Weather file from a provider stamped in UTC. Local time is UTC+5:30, so the reading
    # stamped 00:00 UTC belongs to 05:30 local. Build it, then join it right and wrong.
    temp_at_local_half = pd.Series(temp_half, index=idx_half)
    weather_utc = pd.Series(temp_at_local_half.reindex(idx + pd.Timedelta(minutes=30)).values,
                            index=idx + pd.Timedelta(minutes=30) - pd.Timedelta(hours=5, minutes=30))
    # wrong join: treat the UTC stamp as local time (5.5 h error)
    wrong = weather_utc.reindex(idx).ffill().bfill()
    # right join: shift UTC to local, then interpolate to the local hour
    local_times = weather_utc.index + pd.Timedelta(hours=5, minutes=30)
    right = (pd.Series(weather_utc.values, index=local_times)
             .reindex(local_times.union(idx)).interpolate(method="time").reindex(idx).bfill())
    fc_err = rng.normal(0, 1.0, len(idx))                                  # day-ahead temperature forecast error
    print(f"Weather join check: mean |right - true| = {np.nanmean(np.abs(right.values - temp_local)):.2f} C; "
          f"mean |wrong - true| = {np.nanmean(np.abs(wrong.values - temp_local)):.2f} C")
    results["wrong_join_temp_err"] = np.nanmean(np.abs(wrong.values - temp_local))

    raw, log, gap_mask, stale_mask = inject_defects(rng, load)
    train_mask = np.asarray(idx.year <= 2024)
    clean, flags, bad = clean_series(raw, idx, train_mask, hol)
    ue, zz = log["unit_errors"], log["zeros"]
    det_ue = int(bad.iloc[ue].sum())
    det_zz = int(bad.iloc[zz].sum())
    stale_true = stale_mask
    det_stale = int((bad.values & stale_true).sum())
    false_flags = int((bad.values & ~stale_true & ~np.isin(np.arange(len(idx)), np.r_[ue, zz])).sum())
    z = flags.attrs["z"]
    other = ~stale_mask & ~np.isin(np.arange(len(idx)), np.r_[ue, zz]) & ~np.isnan(raw)
    nh = flags.attrs["near_hol"].values
    for zl in (4, 6, 8):
        hit = (z.abs() > zl).values & other
        print(f"  median-based z-score above {zl} (training years): {int(hit.sum())} good hours flagged, "
              f"{int((hit & nh).sum())} of them on a holiday or the week after")
        results[f"zflag_{zl}"] = int(hit.sum())
    zf = flags["zscore"].values & other
    print(f"  z-score rule as applied (limit {ZMAX}, holidays exempt): {int(zf.sum())} good training hours removed")
    results["zflag_applied"] = int(zf.sum())
    print(f"Injected: {log['gap_hours']} missing hours ({100 * log['gap_hours'] / len(idx):.2f}%), "
          f"{len(ue)} unit errors, {len(zz)} zero readings, {log['stale_hours']} stale hours")
    print(f"Detected: unit errors {det_ue}/{len(ue)}, zeros {det_zz}/{len(zz)}, "
          f"stale {det_stale}/{log['stale_hours']}, false flags on good data {false_flags}")
    results.update(gap_hours=log["gap_hours"], gap_pct=100 * log["gap_hours"] / len(idx), n_ue=len(ue),
                   n_zero=len(zz), stale_hours=log["stale_hours"], det_ue=det_ue, det_zz=det_zz,
                   det_stale=det_stale, false_flags=false_flags)

    # Imputation test: hide known good values, fill them, compare with the truth.
    test_mask = np.zeros(len(idx), bool)
    ok = np.where(~bad.values & ~np.isnan(raw))[0]
    for s in rng.choice(ok[(ok > 400) & (ok < len(idx) - 400)], 120, replace=False):
        test_mask[s:s + rng.choice([1, 2, 3, 6, 12, 24])] = True
    test_mask &= ~bad.values & ~np.isnan(raw)
    hidden = clean.copy()
    hidden[test_mask] = np.nan
    print(f"Imputation test: {test_mask.sum()} known hours hidden in gaps of 1 to 24 hours")
    imp_res = {}
    for m in ("forward fill", "linear interpolation", "same hour last week", "hybrid"):
        f = impute(hidden, m)
        imp_res[m] = float(mean_absolute_error(load[test_mask], f.values[test_mask]))
        print(f"  {m:22s} MAE {imp_res[m]:6.1f} MW")
    results["impute"] = imp_res
    results["impute_hidden"] = int(test_mask.sum())

    df = pd.DataFrame(index=idx)
    df["load_true"] = load
    df["load_raw"] = raw
    df["load_clean"] = clean
    df["imputed"] = clean.isna()
    df["load_filled"] = impute(clean, "hybrid")
    df["holiday"] = hol
    df["temp_true"] = temp_local
    df["temp_fc"] = right.values + fc_err                                  # forecast = truth + error
    df["temp_fc_wrong"] = wrong.values + fc_err
    df["inj_stale"] = stale_mask
    df["inj_bad"] = np.isin(np.arange(len(idx)), np.r_[ue, zz])
    df["inj_gap"] = gap_mask
    df["temp_fc_right_raw"] = right.values                                 # joined file before forecast error
    df["temp_fc_wrong_raw"] = wrong.values
    return df, flags, bad, log


def fit_eval_load(df, results):
    header("A2. 24-hour-ahead load forecasting: baselines, models, splits")
    X = build_features(df, "temp_fc")                                      # one-hot calendar (linear models)
    Xc = build_features(df, "temp_fc", one_hot=False)                      # compact calendar (kNN and trees)
    y = df["load_clean"]                                                   # targets are never imputed
    valid = y.notna() & X.notna().all(axis=1)
    X, Xc, y = X[valid], Xc[valid], y[valid]
    train = X.index.year <= 2024
    test = X.index.year == 2025
    Xtr, Xte, ytr, yte = X[train], X[test], y[train], y[test]
    Xctr, Xcte = Xc[train], Xc[test]
    print(f"Rows: train {len(ytr)} (2023-2024), test {len(yte)} (2025); "
          f"features {X.shape[1]} one-hot, {Xc.shape[1]} compact")
    results["n_train"], results["n_test"] = len(ytr), len(yte)
    results["n_feat"], results["n_feat_compact"] = X.shape[1], Xc.shape[1]
    # Relative features: lags and target divided by the recent 7-day level, so that a tree
    # learns load shape and weather response, not absolute MW levels it may never have seen.
    L = Xc["level7d"]
    Xn = Xc.drop(columns="level7d").copy()
    for c in ("lag24", "lag48", "lag168"):
        Xn[c] = Xc[c] / L
    Xntr, Xnte, yntr = Xn[train], Xn[test], ytr / L[train]

    # 1. Tune on the training years only, with rolling-origin cross-validation
    tscv = TimeSeriesSplit(n_splits=4, test_size=24 * 60, gap=24)
    cv = {}
    for a in (0.1, 10, 1000):
        sc = []
        for tr_i, va_i in tscv.split(Xtr):
            m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Xtr.iloc[tr_i], ytr.iloc[tr_i])
            sc.append(mean_absolute_error(ytr.iloc[va_i], m.predict(Xtr.iloc[va_i])))
        cv[("ridge", a)] = sc
    for depth in (3, 6):
        sc = []
        for tr_i, va_i in tscv.split(Xctr):
            m = gb_regressor(depth=depth).fit(Xctr.iloc[tr_i], ytr.iloc[tr_i])
            sc.append(mean_absolute_error(ytr.iloc[va_i], m.predict(Xctr.iloc[va_i])))
        cv[("gb", depth)] = sc
    for depth in (3, 6):
        sc = []
        for tr_i, va_i in tscv.split(Xntr):
            m = gb_regressor(depth=depth).fit(Xntr.iloc[tr_i], yntr.iloc[tr_i])
            pv = m.predict(Xntr.iloc[va_i]) * L[train].iloc[va_i].values
            sc.append(mean_absolute_error(ytr.iloc[va_i], pv))
        cv[("gb relative", depth)] = sc
    print("Rolling-origin CV on 2023-2024 (4 folds of 60 days, 24 h gap), MAE in MW per fold:")
    for k, v in cv.items():
        print(f"  {str(k):20s} " + " ".join(f"{x:6.1f}" for x in v) + f"  mean {np.mean(v):6.1f}")
    best_alpha = min((k for k in cv if k[0] == "ridge"), key=lambda k: np.mean(cv[k]))[1]
    best_depth = min((k for k in cv if k[0] == "gb"), key=lambda k: np.mean(cv[k]))[1]
    best_depth_rel = min((k for k in cv if k[0] == "gb relative"), key=lambda k: np.mean(cv[k]))[1]
    print(f"Chosen by CV: ridge alpha {best_alpha}, {GB_NAME} depth {best_depth}, "
          f"relative-feature {GB_NAME} depth {best_depth_rel}")
    results["cv"], results["best_alpha"], results["best_depth"] = cv, best_alpha, best_depth
    results["best_depth_rel"] = best_depth_rel

    # 1b. Underfitting and overfitting: one decision tree on relative features, depth swept.
    # Training error keeps falling with depth; rolling-origin validation error turns back up.
    print("Decision tree on relative features, MAE in MW (mean of the 4 folds): depth, training, validation")
    sweep = {}
    for depth in (2, 4, 6, 8, 10, 14, 20, None):
        tr_e, va_e = [], []
        for tr_i, va_i in tscv.split(Xntr):
            m = DecisionTreeRegressor(max_depth=depth, random_state=SEED).fit(Xntr.iloc[tr_i], yntr.iloc[tr_i])
            tr_e.append(mean_absolute_error(ytr.iloc[tr_i], m.predict(Xntr.iloc[tr_i]) * L[train].iloc[tr_i].values))
            va_e.append(mean_absolute_error(ytr.iloc[va_i], m.predict(Xntr.iloc[va_i]) * L[train].iloc[va_i].values))
        sweep[depth] = (float(np.mean(tr_e)), float(np.mean(va_e)))
        print(f"  depth {str(depth):>4s}: training {sweep[depth][0]:6.1f}, validation {sweep[depth][1]:6.1f}")
    results["depth_sweep"] = sweep

    # 2. Fit each candidate on 2023-2024 and test once on 2025
    rows = {}
    rows["Persistence (same hour yesterday)"] = reg_metrics(yte, Xte["lag24"])
    rows["Persistence (same hour last week)"] = reg_metrics(yte, Xte["lag168"])
    for k, c in (("Persistence (same hour yesterday)", "lag24"), ("Persistence (same hour last week)", "lag168")):
        rows[k]["bias"] = float(np.mean(Xte[c].values - yte.values))
    models = {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        f"Ridge (alpha={best_alpha:g})": make_pipeline(StandardScaler(), Ridge(alpha=best_alpha)),
        "Lasso (alpha=2)": make_pipeline(StandardScaler(), Lasso(alpha=2, max_iter=20000)),
        "k-nearest neighbors (k=10)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10)),
        "Decision tree (depth 10)": DecisionTreeRegressor(max_depth=10, random_state=SEED),
        "Random forest (100 trees)": RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                                           max_features=0.5, n_jobs=1, random_state=SEED),
        f"{GB_NAME} (depth {best_depth})": gb_regressor(depth=best_depth),
    }
    preds = {}
    for name, m in models.items():
        t0 = time.time()
        linear = name.startswith(("Linear", "Ridge", "Lasso"))
        A, B = (Xtr, Xte) if linear else (Xctr, Xcte)
        m.fit(A, ytr)
        p = m.predict(B)
        preds[name] = p
        rows[name] = reg_metrics(yte, p)
        rows[name]["fit_s"] = time.time() - t0
        rows[name]["bias"] = float(np.mean(p - yte.values))
    for name, m in ((f"Random forest, relative features", RandomForestRegressor(
                        n_estimators=100, min_samples_leaf=5, max_features=0.5, n_jobs=1, random_state=SEED)),
                    (f"{GB_NAME}, relative features (depth {best_depth_rel})", gb_regressor(depth=best_depth_rel))):
        t0 = time.time()
        m.fit(Xntr, yntr)
        p = m.predict(Xnte) * L[test].values
        preds[name] = p
        rows[name] = reg_metrics(yte, p)
        rows[name]["fit_s"] = time.time() - t0
        rows[name]["bias"] = float(np.mean(p - yte.values))
    gbn = f"{GB_NAME} (depth {best_depth})"
    hi = (Xcte["level7d"] > Xctr["level7d"].max()).values
    err = preds[gbn] - yte.values
    print(f"{gbn} bias: {err[hi].mean():.1f} MW in the {100 * hi.mean():.1f}% of hours with the 7-day level above "
          f"its training maximum, {err[~hi].mean():.1f} MW in the other hours; "
          f"test targets above the training maximum load: {100 * np.mean(yte.values > ytr.max()):.2f}%")
    results["bias_split"] = (err[hi].mean(), err[~hi].mean(), 100 * hi.mean())
    tab = pd.DataFrame(rows).T
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200,
                           "display.max_columns", 10):
        print(tab)
    results["load_table"] = tab
    results["load_preds"] = preds
    results["best_name"] = tab["MAPE"].idxmin()
    results["yte"] = yte
    results["Xte"] = Xte
    lv = Xctr["level7d"]
    print(f"7-day level: training max {lv.max():.0f} MW; share of 2025 hours above it "
          f"{100 * np.mean(Xcte['level7d'] > lv.max()):.1f}%")
    results["level_above"] = 100 * np.mean(Xcte["level7d"] > lv.max())
    lin = models["Linear regression"]
    w = dict(zip(Xtr.columns, lin[-1].coef_ / lin[0].scale_))              # weights in MW per MW
    lvl = sum(w[c] for c in ("lag24", "lag48", "lag168", "level7d"))
    print(f"Linear regression: weights on the three lags and the 7-day level sum to {lvl:.2f}")
    results["lin_level_sum"] = lvl
    lasso = models["Lasso (alpha=2)"][-1]
    nz = int(np.sum(np.abs(lasso.coef_) > 1e-6))
    print(f"Lasso keeps {nz} of {Xtr.shape[1]} features; zeroed: "
          f"{[c for c, w in zip(Xtr.columns, lasso.coef_) if abs(w) < 1e-6]}")
    results["lasso_nz"] = nz

    # Simple linear regression worked example: hot-season 15:00 load against temperature
    sel = (ytr.index.hour == 15) & (ytr.index.month.isin([4, 5, 6])) & (Xtr["holiday"] == 0) & \
          (ytr.index.dayofweek < 5) & (ytr.index.year == 2024)
    lr = LinearRegression().fit(Xtr.loc[sel, ["temp_fc"]], ytr[sel])
    r2 = lr.score(Xtr.loc[sel, ["temp_fc"]], ytr[sel])
    print(f"Worked example: weekday 15:00 load, Apr-Jun 2024, n={sel.sum()}: "
          f"slope {lr.coef_[0]:.0f} MW per C, intercept {lr.intercept_:.0f} MW, R2 {r2:.2f}")
    results["slr"] = (int(sel.sum()), lr.coef_[0], lr.intercept_, r2)

    # Weather-join sanity check: hour of the daily maximum temperature
    for col, lab in (("temp_fc_right_raw", "joined correctly"), ("temp_fc_wrong_raw", "UTC joined as local")):
        t = df[col]
        hmax = t.groupby(t.index.date).idxmax().map(lambda ts: ts.hour)
        mode = int(hmax.mode().iloc[0])
        print(f"Hottest hour of the day, {lab}: most often {mode:02d}:00 local")
        results[f"hmax_{col}"] = mode
    return Xc, y


def mlp_demo(df, results):
    """A2b. A first neural network: an MLP as one more regressor on the same forecast task.

    Same one-hot features, split, and test year as the linear models in A2. Inputs and target
    are standardized on the training years only. The result is printed, not added to Table 3.3.
    """
    header("A2b. A first neural network (MLP) on the load forecast")
    X = build_features(df, "temp_fc")
    y = df["load_clean"]
    valid = y.notna() & X.notna().all(axis=1)
    X, y = X[valid], y[valid]
    train, test = X.index.year <= 2024, X.index.year == 2025
    net = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=300, early_stopping=True, random_state=SEED)
    model = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), net), transformer=StandardScaler())
    model.fit(X[train], y[train])
    p = model.predict(X[test])
    m = reg_metrics(y[test], p)
    bias = float(np.mean(p - y[test].values))
    n_w = sum(w.size for w in model.regressor_[-1].coefs_) + sum(b.size for b in model.regressor_[-1].intercepts_)
    print(f"MLP, two hidden layers of 64 units, {X.shape[1]} inputs, {n_w} weights and biases, "
          f"{model.regressor_[-1].n_iter_} epochs (early stopping)")
    print(f"Test 2025: RMSE {m['RMSE']:.1f} MW, MAE {m['MAE']:.1f} MW, MAPE {m['MAPE']:.2f}%, "
          f"R2 {m['R2']:.3f}, bias {bias:+.1f} MW")
    results["mlp_load"] = dict(m, bias=bias, n_weights=n_w)
    # The same network without any scaling, quoted in the chapter (1.56% MAPE).
    raw = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=300, early_stopping=True, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw.fit(X[train], y[train])
    pr = raw.predict(X[test])
    mr = reg_metrics(y[test], pr)
    print(f"Same MLP without scaling: {raw.n_iter_} epochs, RMSE {mr['RMSE']:.1f} MW, MAE {mr['MAE']:.1f} MW, "
          f"MAPE {mr['MAPE']:.2f}%, bias {float(np.mean(pr - y[test].values)):+.1f} MW")
    results["mlp_load_raw"] = mr


def leakage_demo(X, y, results):
    header("A3. Honest failure: random split versus time split")
    Xl = X.copy()
    Xl["year_frac"] = (Xl.index - Xl.index[0]).days / 365.25                # a tempting 'trend' input
    out = {}
    for name, mk in (("Random forest", lambda: RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                                                     max_features=0.5, n_jobs=1,
                                                                     random_state=SEED)),
                     (GB_NAME, gb_regressor)):
        Xtr, Xte, ytr, yte = train_test_split(Xl, y, test_size=0.33, random_state=SEED, shuffle=True)
        r = reg_metrics(yte, mk().fit(Xtr, ytr).predict(Xte))
        tr = Xl.index.year <= 2024
        t = reg_metrics(y[~tr], mk().fit(Xl[tr], y[tr]).predict(Xl[~tr]))
        out[name] = {"random": r, "time": t}
        print(f"{name:34s} random split MAPE {r['MAPE']:.2f}% (R2 {r['R2']:.3f}); "
              f"time split MAPE {t['MAPE']:.2f}% (R2 {t['R2']:.3f})")
    results["leak"] = out


def pca_demo(df, results):
    header("A4. PCA of daily load shapes")
    s = df["load_filled"]
    days = s.groupby(s.index.date).apply(lambda v: v.values if len(v) == 24 else None).dropna()
    M = np.vstack(days.values)
    train_days = np.array([d.year <= 2024 for d in days.index])
    sc = StandardScaler().fit(M[train_days])
    p = PCA(n_components=6).fit(sc.transform(M[train_days]))
    ev = p.explained_variance_ratio_ * 100
    print("Explained variance by component (%): " + ", ".join(f"{v:.1f}" for v in ev))
    k95 = int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), 0.95) + 1)
    full = PCA().fit(sc.transform(M[train_days]))
    k95 = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), 0.95) + 1)
    print(f"First 3 components: {ev[:3].sum():.1f}%; components for 95%: {k95}; days: {len(M)}")
    Z = p.transform(sc.transform(M[~train_days]))[:, :3]
    rec = sc.inverse_transform(Z @ p.components_[:3] + p.mean_)
    err = float(np.mean(np.abs(rec - M[~train_days])))
    print(f"Reconstruction of 2025 days from 3 scores: MAE {err:.1f} MW")
    results["pca"] = (ev, k95, err, len(M))


def mape_trap(results):
    header("A5. MAPE near zero: net load at midday")
    actual = np.array([820.0, 140.0, 35.0, 12.0, 60.0, 900.0])
    fc = actual + np.array([30.0, -30.0, 30.0, -30.0, 30.0, -30.0])
    ape = np.abs(fc - actual) / np.abs(actual) * 100
    print("Hourly net load (MW):", actual, "forecast:", fc)
    print("APE (%):", np.round(ape, 1), f"MAE {np.mean(np.abs(fc - actual)):.1f} MW, MAPE {ape.mean():.1f}%")
    results["mape_trap"] = (actual, fc, ape)


# =============================================================================
# B. Fault classification
# =============================================================================
CLASSES = ["Normal", "LG", "LL", "LLG", "LLL"]


def make_faults(rng, n_events=2400, snaps=3):
    """Relay-point snapshots on a radial feeder, currents in pu of rated, voltages in pu.

    Fault current and voltage follow a simple source-plus-line divider: If = 1 / (Zs + Zl d + Rf)
    and the faulted-phase voltage at the relay is (Zl d + Rf) / (Zs + Zl d + Rf). Residual current
    3I0 equals the ground current. Hard cases are built in on purpose: motor starts look like
    distant three-phase faults, heavy single-phase loads look like high-impedance ground faults,
    and line-to-line-to-ground faults through high ground resistance look like line-to-line faults."""
    Zs, Zl = 0.12, 0.55
    rows = []
    for ev in range(n_events):
        u = rng.random()
        cls = "Normal" if u < 0.80 else rng.choice(["LG", "LL", "LLG", "LLL"], p=[0.6, 0.15, 0.15, 0.10])
        load = rng.uniform(0.3, 1.1)
        I = np.full(3, load) * (1 + rng.normal(0, 0.04, 3))
        V = 1.0 - 0.03 * load + rng.normal(0, 0.008, 3)
        I0 = abs(rng.normal(0.02, 0.01))
        kind = cls
        if cls == "Normal":
            sub = rng.random()
            if sub < 0.08:                                                  # motor start: all phases up, sag
                I = I + rng.uniform(1.0, 4.0) * (1 + rng.normal(0, 0.03, 3))
                V = V - rng.uniform(0.05, 0.22)
                kind = "Normal (motor start)"
            elif sub < 0.16:                                                # heavy single-phase load
                ph = rng.integers(3)
                extra = rng.uniform(0.3, 1.4)
                I[ph] += extra
                V[ph] -= rng.uniform(0.01, 0.05)
                I0 = extra * rng.uniform(0.8, 1.0)
                kind = "Normal (unbalance)"
        else:
            d = rng.uniform(0.05, 1.0)                                      # fault location, fraction of feeder
            high_z = cls == "LG" and rng.random() < 0.25
            rf = rng.uniform(0.6, 3.0) if high_z else rng.uniform(0.0, 0.08)
            z = Zs + Zl * d + rf
            If = 1.0 / z
            vf = (Zl * d + rf) / z
            n_ph = {"LG": 1, "LL": 2, "LLG": 2, "LLL": 3}[cls]
            ph = rng.permutation(3)[:n_ph]
            for p_ in ph:
                I[p_] = load + If * rng.uniform(0.9, 1.1)
                V[p_] = vf * rng.uniform(0.95, 1.05)
            if cls == "LG":
                healthy = [p_ for p_ in range(3) if p_ not in ph]
                V[healthy] += rng.uniform(0.0, 0.10)
                I0 = If * rng.uniform(0.9, 1.1)
            elif cls == "LLG":
                I0 = If * rng.uniform(0.05, 0.8)                            # depends on ground resistance
            else:
                I0 = abs(rng.normal(0.03, 0.02))
            if high_z:
                kind = "LG (high impedance)"
        for s_ in range(snaps):                                             # consecutive cycles of one event
            jitter_i = 1 + rng.normal(0, 0.02, 3)
            jitter_v = rng.normal(0, 0.005, 3)
            rows.append([ev, cls, kind, *(I * jitter_i), *(V + jitter_v), I0 * (1 + rng.normal(0, 0.03))])
    cols = ["event", "cls", "kind", "Ia", "Ib", "Ic", "Va", "Vb", "Vc", "I0"]
    out = pd.DataFrame(rows, columns=cols)
    out["kind"] = out["kind"].astype(str)
    return out


def sorted_features(df):
    """Phase-invariant features: sort currents high to low and voltages low to high."""
    I = np.sort(df[["Ia", "Ib", "Ic"]].values, axis=1)[:, ::-1]
    V = np.sort(df[["Va", "Vb", "Vc"]].values, axis=1)
    out = pd.DataFrame(np.c_[I, V, df["I0"].values], columns=["I1st", "I2nd", "I3rd", "V1st", "V2nd", "V3rd", "I0"],
                       index=df.index)
    out["I0_ratio"] = df["I0"] / out["I1st"]
    return out


def part_b(results):
    header("B. Fault classification")
    rng = np.random.default_rng(SEED + 1)
    df = make_faults(rng)
    print(f"Events {df.event.nunique()}, snapshots {len(df)}; class shares (snapshots): " +
          ", ".join(f"{c} {100 * (df.cls == c).mean():.1f}%" for c in CLASSES))
    print("Sub-kinds:", df.drop_duplicates("event").kind.value_counts().to_dict())
    results["fault_counts"] = df.drop_duplicates("event").kind.value_counts().to_dict()
    results["fault_share"] = {c: 100 * (df.cls == c).mean() for c in CLASSES}
    y = df["cls"].map({c: i for i, c in enumerate(CLASSES)}).values
    raw_cols = ["Ia", "Ib", "Ic", "Va", "Vb", "Vc", "I0"]
    Xraw = df[raw_cols]
    Xs = sorted_features(df)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
    tr, te = next(gss.split(Xraw, y, groups=df.event))
    print(f"Group split by event: train {len(tr)} snapshots, test {len(te)} snapshots")

    def evaluate(name, model, X):
        model.fit(X.iloc[tr], y[tr])
        p = model.predict(X.iloc[te])
        return {"Accuracy": accuracy_score(y[te], p) * 100,
                "Macro F1": f1_score(y[te], p, average="macro") * 100}, model

    rows, fitted = {}, {}
    specs = [
        ("Majority class (always Normal)", None, Xraw),
        ("Logistic regression, raw phases", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)), Xraw),
        ("Logistic regression, sorted phases", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)), Xs),
        ("SVM (RBF), sorted phases", make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", random_state=SEED)), Xs),
        ("k-NN (k=15), sorted phases", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)), Xs),
        ("Decision tree (depth 6), raw", DecisionTreeClassifier(max_depth=6, random_state=SEED), Xraw),
        ("Random forest, raw phases", RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=SEED), Xraw),
        (f"{GB_NAME}, raw phases", gb_classifier(), Xraw),
        (f"{GB_NAME}, sorted phases", gb_classifier(), Xs),
    ]
    for name, model, X in specs:
        if model is None:
            p = np.zeros(len(te), int)
            rows[name] = {"Accuracy": accuracy_score(y[te], p) * 100,
                          "Macro F1": f1_score(y[te], p, average="macro") * 100}
            continue
        rows[name], fitted[name] = evaluate(name, model, X)
    tab = pd.DataFrame(rows).T
    with pd.option_context("display.float_format", "{:.1f}".format, "display.width", 120):
        print(tab)
    results["fault_table"] = tab

    best = fitted[f"{GB_NAME}, sorted phases"]
    p = best.predict(Xs.iloc[te])
    cm = confusion_matrix(y[te], p)
    print("Confusion matrix (rows actual, columns predicted):", CLASSES)
    print(cm)
    results["cm"] = cm
    kinds_te = df["kind"].values[te]
    for k in ("LG (high impedance)", "Normal (unbalance)", "Normal (motor start)"):
        m = kinds_te == k
        if m.any():
            print(f"  {k:22s} n={m.sum():4d}, correct {100 * np.mean(p[m] == y[te][m]):.1f}%")
    results["kind_acc"] = {k: (int((kinds_te == k).sum()), 100 * np.mean(p[kinds_te == k] == y[te][kinds_te == k]))
                           for k in ("LG (high impedance)", "Normal (unbalance)", "Normal (motor start)")}

    # Binary detection: fault versus normal
    yb = (y != 0).astype(int)
    det = {}
    probs = {}
    for name, model, X in (
            ("Logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), Xs),
            ("Random forest", RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=SEED), Xs),
            (GB_NAME, gb_classifier(), Xs)):
        model.fit(X.iloc[tr], yb[tr])
        pr = model.predict_proba(X.iloc[te])[:, 1]
        pb = (pr >= 0.5).astype(int)
        probs[name] = pr
        det[name] = {"Precision": precision_score(yb[te], pb) * 100, "Recall": recall_score(yb[te], pb) * 100,
                     "F1": f1_score(yb[te], pb) * 100, "Brier": brier_score_loss(yb[te], pr)}
    det["Always Normal"] = {"Precision": float("nan"), "Recall": 0.0, "F1": 0.0,
                            "Brier": brier_score_loss(yb[te], np.zeros(len(te)))}
    acc_always = 100 * np.mean(yb[te] == 0)
    dtab = pd.DataFrame(det).T
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(dtab)
    print(f"'Always normal' accuracy on the test set: {acc_always:.1f}%")
    results["det"] = dtab
    results["acc_always"] = acc_always
    results["probs"] = probs
    results["yb_te"] = yb[te]
    # Threshold trade-off for logistic regression
    pr = probs["Logistic regression"]
    for th in (0.2, 0.5, 0.8):
        pb = (pr >= th).astype(int)
        print(f"  logistic threshold {th}: precision {100 * precision_score(yb[te], pb):.1f}%, "
              f"recall {100 * recall_score(yb[te], pb):.1f}%")
    results["thresholds"] = {th: (100 * precision_score(yb[te], (pr >= th).astype(int)),
                                  100 * recall_score(yb[te], (pr >= th).astype(int))) for th in (0.2, 0.5, 0.8)}

    # Second honest failure: snapshots of one event leak across a random split
    for name, mk in (("1-nearest neighbor", lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1))),
                     ("Decision tree (unpruned)", lambda: DecisionTreeClassifier(random_state=SEED))):
        Xtr, Xte, ytr, yte = train_test_split(Xraw, y, test_size=0.3, random_state=SEED, stratify=y)
        r = f1_score(yte, mk().fit(Xtr, ytr).predict(Xte), average="macro") * 100
        g = f1_score(y[te], mk().fit(Xraw.iloc[tr], y[tr]).predict(Xraw.iloc[te]), average="macro") * 100
        print(f"{name:26s} macro F1: random snapshot split {r:.1f}%, split by event {g:.1f}%")
        results.setdefault("group_leak", {})[name] = (r, g)


# =============================================================================
# C. Power-flow regression on a 5-bus network
# =============================================================================
LINES = [  # from, to, r, x, b (per unit on 100 MVA)
    (0, 1, 0.02, 0.06, 0.06), (0, 2, 0.08, 0.24, 0.05), (1, 2, 0.06, 0.18, 0.04),
    (1, 3, 0.06, 0.18, 0.04), (2, 3, 0.01, 0.03, 0.02), (3, 4, 0.03, 0.09, 0.02)]
BASE_P = np.array([0.0, 0.20, 0.45, 0.40, 0.50])                            # load at each bus (pu on 100 MVA)
BASE_Q = np.array([0.0, 0.10, 0.15, 0.05, 0.15])
PG2, V1, V2 = 0.80, 1.05, 1.02


def ybus():
    Y = np.zeros((5, 5), complex)
    for f, t, r, x, b in LINES:
        y = 1 / complex(r, x)
        Y[f, f] += y + 1j * b / 2
        Y[t, t] += y + 1j * b / 2
        Y[f, t] -= y
        Y[t, f] -= y
    return Y


Y = ybus()


def newton(Pd, Qd):
    """Solve AC power flow: bus 0 slack, bus 1 PV, buses 2-4 PQ. Returns V (complex)."""
    Vm = np.array([V1, V2, 1.0, 1.0, 1.0])
    Va = np.zeros(5)
    Psp = -Pd.copy()
    Psp[1] += PG2
    Qsp = -Qd.copy()
    pv, pq = [1], [2, 3, 4]
    nonslack = [1, 2, 3, 4]
    for it in range(30):
        V = Vm * np.exp(1j * Va)
        S = V * np.conj(Y @ V)
        dP = Psp[nonslack] - S.real[nonslack]
        dQ = Qsp[pq] - S.imag[pq]
        mis = np.r_[dP, dQ]
        if np.max(np.abs(mis)) < 1e-9:
            return V, it
        # numerical Jacobian (small network; clarity over speed)
        x0 = np.r_[Va[nonslack], Vm[pq]]
        J = np.zeros((len(mis), len(x0)))

        def f(x):
            a, m = Va.copy(), Vm.copy()
            a[nonslack] = x[:4]
            m[pq] = x[4:]
            Vx = m * np.exp(1j * a)
            Sx = Vx * np.conj(Y @ Vx)
            return np.r_[Sx.real[nonslack], Sx.imag[pq]]
        f0 = f(x0)
        for j in range(len(x0)):
            dx = np.zeros(len(x0))
            dx[j] = 1e-7
            J[:, j] = (f(x0 + dx) - f0) / 1e-7
        step = np.linalg.solve(J, mis)
        Va[nonslack] += step[:4]
        Vm[pq] += step[4:]
    raise RuntimeError("power flow did not converge")


def line_flow(V, f, t):
    for ff, tt, r, x, b in LINES:
        if (ff, tt) == (f, t):
            y = 1 / complex(r, x)
            I = (V[f] - V[t]) * y + V[f] * 1j * b / 2
            return (V[f] * np.conj(I)).real
    raise KeyError


def part_c(results):
    header("C. Power-flow regression and extrapolation")
    rng = np.random.default_rng(SEED + 2)

    def sample(n, lo, hi):
        X, yv, yf = [], [], []
        for _ in range(n):
            lam = rng.uniform(lo, hi)
            Pd = BASE_P * lam * (1 + rng.normal(0, 0.10, 5))
            Pd[1] = BASE_P[1] * lam                                         # local load at the PV bus
            Qd = BASE_Q * lam * (1 + rng.normal(0, 0.10, 5))
            Pd[0], Qd[0] = 0, 0
            V, _ = newton(Pd, Qd)
            X.append(np.r_[Pd[2:], Qd[2:]] * 100)                           # MW and Mvar
            yv.append(abs(V[4]))
            yf.append(line_flow(V, 3, 4) * 100)
        return np.array(X), np.array(yv), np.array(yf)
    Xtr, vtr, ftr = sample(1500, 0.5, 1.5)
    Xin, vin, fin = sample(500, 0.5, 1.5)
    Xout, vout, fout = sample(500, 1.5, 2.2)
    print(f"Bus 5 voltage: train range {vtr.min():.3f}-{vtr.max():.3f} pu; "
          f"extrapolation range {vout.min():.3f}-{vout.max():.3f} pu")
    results["pf_ranges"] = (vtr.min(), vtr.max(), vout.min(), vout.max())
    models = {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Quadratic ridge": make_pipeline(PolynomialFeatures(2), StandardScaler(), Ridge(alpha=1e-3)),
        "Random forest": RandomForestRegressor(n_estimators=300, n_jobs=1, random_state=SEED),
        GB_NAME: gb_regressor(n=600, depth=4, lr=0.05),
    }
    rows = {}
    curves = {}
    for name, m in models.items():
        m.fit(Xtr, vtr)
        pin, pout = m.predict(Xin), m.predict(Xout)
        rows[name] = {"V RMSE in range (pu x1000)": 1000 * rmse(vin, pin),
                      "V RMSE beyond range (pu x1000)": 1000 * rmse(vout, pout),
                      "V max error beyond (pu x1000)": 1000 * np.max(np.abs(vout - pout))}
        curves[name] = m
        mf = type(m)(**m.get_params()) if not hasattr(m, "steps") else make_pipeline(*[type(s)(**s.get_params()) for _, s in m.steps])
        mf.fit(Xtr, ftr)
        rows[name]["Flow RMSE in range (MW)"] = rmse(fin, mf.predict(Xin))
        rows[name]["Flow RMSE beyond range (MW)"] = rmse(fout, mf.predict(Xout))
    tab = pd.DataFrame(rows).T
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 250,
                           "display.max_columns", 10):
        print(tab)
    results["pf_table"] = tab
    # Sweep: scale the base case from 0.6 to 2.1 and record truth and predictions
    lams = np.linspace(0.5, 2.3, 73)
    sweepX, sweepV = [], []
    for lam in lams:
        Pd, Qd = BASE_P * lam, BASE_Q * lam
        Pd[0] = Qd[0] = 0
        V, _ = newton(Pd, Qd)
        sweepX.append(np.r_[Pd[2:], Qd[2:]] * 100)
        sweepV.append(abs(V[4]))
    sweepX = np.array(sweepX)
    results["pf_sweep"] = (lams, np.array(sweepV), {k: m.predict(sweepX) for k, m in curves.items()})
    results["pf_base_total"] = (BASE_P[2:].sum() * 100)


# =============================================================================
# Figures
# =============================================================================
def fig_defects(df, flags, bad):
    # pick a 10-day window that shows a stale run, a bad reading, and a short gap, but not the long outage
    n = 24 * 10
    st = df["inj_stale"].astype(int).rolling(n).sum()
    bd = df["inj_bad"].astype(int).rolling(n).sum()
    gp = df["inj_gap"].astype(int).rolling(n).sum()
    ok = (st > 0) & (bd > 0) & (gp >= 4) & (gp < 30)
    end = (st + 10 * bd + gp).where(ok).idxmax()
    start = end - pd.Timedelta(hours=n - 1)
    d = df.loc[start:end]
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 4.4), gridspec_kw={"height_ratios": [1.3, 1]})
    ax = axes[0]
    top = d["load_true"].max() * 1.25
    raw = d["load_raw"]
    ax.plot(d.index, d["load_true"], color=G2, lw=2.4, ls="-", label="True load")
    ax.plot(d.index, raw.where(raw < top), color=DARK, lw=0.9, ls="-", label="Recorded in the historian")
    fl = bad.loc[start:end].values
    yv = raw.where(raw < top, np.nan).values
    ax.scatter(d.index[fl], yv[fl], s=12, color=ACCENT, zorder=5, label="Flagged by the cleaning rules")
    miss = raw.isna().values
    for t in d.index[miss]:
        ax.axvspan(t - pd.Timedelta(minutes=30), t + pd.Timedelta(minutes=30), color=G1, alpha=0.30, lw=0)
    ax.plot([], [], color=G1, alpha=0.30, lw=6, label="Missing hours")
    for t, v in zip(d.index[fl], raw.values[fl]):
        if v >= top:
            ax.annotate("", xy=(t, top * 0.99), xytext=(t, top * 0.86),
                        arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.2))
            ax.annotate(f"unit error, {v / 1e6:.1f} million MW (off scale)", (t, top * 0.90), xytext=(6, 0),
                        textcoords="offset points", fontsize=7, color=ACCENT, va="center")
        elif v == 0:
            ax.annotate("zero reading", (t, 0), xytext=(6, 4), textcoords="offset points", fontsize=7,
                        color=ACCENT)
    ax.set_ylabel("Load (MW)")
    ax.set_ylim(0, top)
    ax.set_title("Ten days of recorded load with a gap, a stale run, and bad readings", loc="left")
    ax.legend(ncol=2, loc="lower left", fontsize=7, frameon=True, facecolor="white", edgecolor="white")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax = axes[1]
    day = df.loc["2024-05-14":"2024-05-16"]
    ax.plot(day.index, day["temp_true"], color=DARK, ls="-", label="True local temperature")
    ax.plot(day.index, day["temp_fc_wrong_raw"], color=ACCENT, ls="--", label="UTC file joined as local time")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Weather stamped in UTC, joined without the +5:30 shift", loc="left")
    ax.legend(loc="lower right", fontsize=7)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b %H:%M"))
    save(fig, "fig_03_01", chapter=3)
    return start, end


def fig_splits(results):
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.set_xlim(0, 39.5)
    ax.set_ylim(-0.6, 5.4)
    ax.axis("off")
    rng = np.random.default_rng(3)
    ax.text(0, 5.05, "Random split (leaks the future)", fontsize=8, color=DARK, weight="bold")
    cols = np.where(rng.random(36) < 0.33, ACCENT, DARK)
    for i in range(36):
        ax.add_patch(plt.Rectangle((i, 4.2), 0.9, 0.55, color=cols[i]))
    ax.text(0, 3.55, "Rolling-origin time split (four folds)", fontsize=8, color=DARK, weight="bold")
    for k in range(4):
        y0 = 2.75 - k * 0.8
        trn = 16 + 4 * k
        ax.add_patch(plt.Rectangle((0, y0), trn - 0.1, 0.55, color=DARK))
        ax.add_patch(plt.Rectangle((trn + 0.4, y0), 3.5, 0.55, color=MID))
    ax.add_patch(plt.Rectangle((0, -0.5), 1.2, 0.35, color=DARK))
    ax.text(1.5, -0.42, "train", fontsize=7)
    ax.add_patch(plt.Rectangle((7, -0.5), 1.2, 0.35, color=MID))
    ax.text(8.5, -0.42, "validate", fontsize=7)
    ax.add_patch(plt.Rectangle((16, -0.5), 1.2, 0.35, color=ACCENT))
    ax.text(17.5, -0.42, "test (random)", fontsize=7)
    ax.annotate("", xy=(36, 0.15), xytext=(0, 0.15), arrowprops=dict(arrowstyle="->", color=G1, lw=1))
    ax.text(36.4, 0.15, "time", fontsize=7, color=G1, va="center")
    ax = axes[1]
    leak = results["leak"]
    names = list(leak)
    x = np.arange(len(names))
    r = [leak[n]["random"]["MAPE"] for n in names]
    t = [leak[n]["time"]["MAPE"] for n in names]
    b1 = ax.bar(x - 0.18, r, 0.34, color=G2, edgecolor=DARK, label="Random split")
    b2 = ax.bar(x + 0.18, t, 0.34, color=DARK, label="Time split (2025 held out)")
    for bars in (b1, b2):
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.05, f"{bb.get_height():.2f}",
                    ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" (scikit-learn)", "") for n in names], fontsize=7)
    ax.set_ylabel("Test MAPE (%)")
    ax.set_ylim(0, max(t) * 1.3)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_03_05", chapter=3)


def fig_models(results):
    tab = results["load_table"].sort_values("MAPE", ascending=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    y = np.arange(len(tab))
    colors = [ACCENT if n.startswith("Persistence (same hour last week)") else
              (G1 if n.startswith("Persistence") else DARK) for n in tab.index]
    ax.barh(y, tab["MAPE"], color=colors, height=0.6)
    for i, v in enumerate(tab["MAPE"]):
        ax.text(v + 0.05, i, f"{v:.2f}%  (MAE {tab['MAE'].iloc[i]:.0f} MW)", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace("alpha=", "λ = ").replace("k=", "k = ") for n in tab.index], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Test MAPE on 2025 (%)")
    ax.set_xlim(0, tab["MAPE"].max() * 1.45)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_03_02", chapter=3)


def fig_week(results):
    yte = results["yte"]
    preds = results["load_preds"]
    best = results["best_name"]
    p = pd.Series(preds[best], index=yte.index)
    pers = results["Xte"]["lag24"]
    err = (p - yte).abs()
    wk_start = pd.Timestamp("2025-05-12")
    sl = slice(wk_start, wk_start + pd.Timedelta(days=7) - pd.Timedelta(hours=1))
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.plot(yte[sl].index, yte[sl], color=G2, lw=2.4, label="Actual")
    ax.plot(p[sl].index, p[sl], color=DARK, lw=1.1, label="Best model forecast")
    ax.plot(pers[sl].index, pers[sl], color=ACCENT, lw=0.9, ls="--", label="Persistence (yesterday)")
    ax.set_ylabel("Load (MW)")
    ax.legend(fontsize=7, loc="lower left", ncol=3)
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a\n%d %b"))
    ax.tick_params(axis="x", labelsize=7)
    lo = min(yte[sl].min(), pers[sl].min()) * 0.85
    ax.set_ylim(lo, yte[sl].max() * 1.05)
    save(fig, "fig_03_03", chapter=3)
    mae_w = float(mean_absolute_error(yte[sl], p[sl]))
    mae_pw = float(mean_absolute_error(yte[sl], pers[sl]))
    print(f"Figure 3.3 week from {wk_start.date()}: model MAE {mae_w:.0f} MW, persistence MAE {mae_pw:.0f} MW")
    return mae_w, mae_pw


def fig_faults(results):
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.9), gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    cm = results["cm"]
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#FFFFFF", DARK]), vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks(range(5))
    ax.set_xticklabels(CLASSES, fontsize=7)
    ax.set_yticks(range(5))
    ax.set_yticklabels(CLASSES, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.grid(False)
    ax.set_title(f"{GB_NAME}, sorted phases: test snapshots", loc="left")
    ax = axes[1]
    yb = results["yb_te"]
    styles = {"Logistic regression": (G1, ":", "s"), "Random forest": (MID, "--", "^"),
              GB_NAME: (DARK, "-", "o")}
    ax.plot([0, 1], [0, 1], color=G2, lw=0.8)
    for name, pr in results["probs"].items():
        fy, fx = calibration_curve(yb, pr, n_bins=5, strategy="uniform")
        cnt = np.histogram(pr, bins=np.linspace(0, 1, 6))[0]
        print(f"  {name}: predictions per probability bin (0-0.2 ... 0.8-1): {cnt.tolist()}")
        c, ls, mk = styles[name]
        ax.plot(fx, fy, color=c, ls=ls, marker=mk, ms=3, label=f"{name.replace(' (scikit-learn)', '')} "
                f"(Brier {results['det'].loc[name, 'Brier']:.3f})")
    ax.set_xlabel("Predicted fault probability")
    ax.set_ylabel("Observed fault frequency")
    ax.set_title("Reliability, fault versus normal (5 bins)", loc="left")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig_03_06", chapter=3)


def fig_pf(results):
    lams, true_v, preds = results["pf_sweep"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    tot = results["pf_base_total"] * lams
    ax.axvspan(tot[0], results["pf_base_total"] * 1.5, color=FILL, label="Training range")
    ax.plot(tot, true_v, color=G2, lw=2.6, label="AC power flow (truth)")
    st = {"Linear regression": (G1, ":"), "Quadratic ridge": (MID, "--"), "Random forest": (DARK, "-."),
          GB_NAME: (ACCENT, "-")}
    for k, v in preds.items():
        c, ls = st[k]
        ax.plot(tot, v, color=c, ls=ls, lw=1.1, label=k.replace(" (scikit-learn)", ""))
    ax.set_xlabel("Total load at buses 3, 4, and 5 (MW)")
    ax.set_ylabel("Voltage at bus 5 (pu)")
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    save(fig, "fig_03_04", chapter=3)


def fig_workflow():
    fig, ax = plt.subplots(figsize=(6.0, 1.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")
    steps = [("1  Frame", "question and\nhorizon; inputs\nat decision time"),
             ("2  Split", "by time or by\nevent; lock the\ntest period"),
             ("3  Clean", "flag, impute,\nalign clocks;\nfit on train only"),
             ("4  Baseline", "persistence or\nmajority class:\nthe bar to beat"),
             ("5  Fit, tune", "rolling-origin\ncross-validation\non training data"),
             ("6  Test once", "metrics tied to\nthe decision;\nthen monitor")]
    w, gap = 14.2, 2.6
    for i, (t, d) in enumerate(steps):
        x = 0.8 + i * (w + gap)
        edge = ACCENT if i == 1 else DARK
        ax.add_patch(FancyBboxPatch((x, 9), w, 23, boxstyle="round,pad=0.2,rounding_size=1.0",
                                    fc=FILL, ec=edge, lw=1.0))
        ax.text(x + w / 2, 28, t, ha="center", va="center", fontsize=7.5, weight="bold", color=DARK)
        ax.text(x + w / 2, 17.5, d, ha="center", va="center", fontsize=7, color="black", linespacing=1.25)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.1, 20.5), xytext=(x + w + 0.3, 20.5),
                        arrowprops=dict(arrowstyle="-|>", color=G1, lw=1.2, mutation_scale=8))
    clean_x = 0.8 + 2 * (w + gap) + w / 2                                 # centre of the Clean box
    last_x = 0.8 + 5 * (w + gap) + w / 2
    ax.plot([last_x, last_x, clean_x], [8.6, 4.5, 4.5], color=G1, lw=1.0)
    ax.annotate("", xy=(clean_x, 8.7), xytext=(clean_x, 4.5), arrowprops=dict(arrowstyle="-|>", color=G1,
                                                                            lw=1.0, mutation_scale=8))
    ax.text((clean_x + last_x) / 2, 1.0, "monitoring finds drift: refit or redesign", ha="center", fontsize=7, color=G1)
    save(fig, "fig_03_07", chapter=3)


def main():
    t0 = time.time()
    print(f"Seed {SEED}; gradient boosting implementation: {GB_NAME}")
    results = {}
    df, flags, bad, log = part_a(results)
    X, y = fit_eval_load(df, results)
    mlp_demo(df, results)
    leakage_demo(X, y, results)
    pca_demo(df, results)
    mape_trap(results)
    part_b(results)
    part_c(results)
    header("Figures")
    s, e = fig_defects(df, flags, bad)
    print(f"Figure 3.1 window: {s} to {e}")
    fig_splits(results)
    fig_models(results)
    fig_week(results)
    fig_faults(results)
    fig_pf(results)
    fig_workflow()
    print(f"Done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
