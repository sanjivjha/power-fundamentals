"""Companion code for Chapter 14, Deep learning for grids (Power Fundamentals).

Reproduces every number and figure in the chapter. Run from the book-manuscript folder:

    python3 companion/ch14_deep_learning.py            # all sections, about 3-6 minutes on a laptop
    python3 companion/ch14_deep_learning.py --quick    # one MLP seed instead of three
    python3 companion/ch14_deep_learning.py --only 6,9 # selected sections only

Requires Python 3.10+, NumPy, pandas, scikit-learn, NetworkX and Matplotlib. No GPU and no
deep-learning framework are needed: the neural networks use scikit-learn's MLPRegressor,
trained epoch by epoch with partial_fit so that early stopping uses a chronological
validation set.

Sections
  1  Activation functions and the vanishing-gradient arithmetic          (Figure 14.1)
  2  One training step by hand: forward pass, backpropagation, update
  3  Synthetic net-load data set (fixed seed): load, solar, wind
  4  Learning-rate sweep and early stopping                             (Figure 14.2)
  5  Message passing and one GCN layer by hand on a 4-bus system
  6  Network science on the IEEE 24-bus Reliability Test System          (Figure 14.3)
  7  K-means clustering of daily net-load shapes                        (Figure 14.4)
  8  Autoregressive (ARIMA-family) baselines fitted by least squares
  9  LSTM cell, one step by hand; recurrent parameter counts
 10  Forecasting experiment: persistence, seasonal naive, linear ARX,
     gradient boosting, MLP; full and data-poor training sets           (Figures 14.5, 14.6)
 11  Published foundation-model benchmark results, redrawn               (Figure 14.7)

All randomness uses fixed seeds, so the printed numbers match the chapter.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # single-threaded: identical results, no thread contention
import copy
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import silhouette_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))
try:
    from bookstyle import apply, save, COLORS, FULL  # book figure style
except ImportError:  # running outside the manuscript repo: plain Matplotlib, figures to ./figures
    COLORS = {"dark": "#1F3864", "accent": "#C00000", "mid": "#5B7DB1",
              "gray1": "#7F7F7F", "gray2": "#BFBFBF", "fill": "#F2F2F2"}
    FULL = (6.0, 3.6)

    def apply():
        pass

    def save(fig, fig_id, chapter):
        out = Path("figures"); out.mkdir(exist_ok=True)
        fig.savefig(out / f"{fig_id}.png", dpi=300); plt.close(fig)
        return out / f"{fig_id}.png"

QUICK = "--quick" in sys.argv
SEED = 14
apply()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal"})
DARK, ACCENT, MID, GRAY1, GRAY2 = (COLORS[k] for k in ("dark", "accent", "mid", "gray1", "gray2"))


def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ---------------------------------------------------------------------------------------
# 1  Activation functions
# ---------------------------------------------------------------------------------------
def section1():
    header("1  Activation functions and vanishing gradients")
    z = np.linspace(-5, 5, 401)
    sig = 1 / (1 + np.exp(-z))
    tanh = np.tanh(z)
    relu = np.maximum(0, z)
    leaky = np.where(z > 0, z, 0.1 * z)
    d_sig, d_tanh = sig * (1 - sig), 1 - tanh ** 2
    d_relu = (z > 0).astype(float)
    print(f"max sigmoid'(z) = {d_sig.max():.3f}; max tanh'(z) = {d_tanh.max():.3f}")
    print(f"sigmoid'(4) = {(1/(1+np.exp(-4)))*(1-1/(1+np.exp(-4))):.4f}")
    for layers in (5, 10, 20):
        print(f"  best case product of sigmoid derivatives over {layers} layers: 0.25^{layers} = {0.25**layers:.2e}")
    print(f"  0.9^50 = {0.9**50:.4f};  1.1^50 = {1.1**50:.1f}")
    # gradient clipping by norm, worked example
    g = np.array([3.0, 4.0]); c = 2.0
    gn = np.linalg.norm(g)
    print(f"clip by norm: g={g}, |g|={gn:.1f}, c={c} -> {g * c / gn}")
    print(f"clip by value: -> {np.clip(g, -c, c)}")

    fig, axes = plt.subplots(1, 2, figsize=FULL)
    ax = axes[0]
    ax.plot(z, sig, color=DARK, ls="-", label="sigmoid")
    ax.plot(z, tanh, color=MID, ls="--", label="tanh")
    ax.plot(z, relu, color=ACCENT, ls="-", label="ReLU")
    ax.plot(z, leaky, color=GRAY1, ls=":", label="leaky ReLU (0.1)")
    ax.set_ylim(-1.3, 3.0); ax.set_xlabel("pre-activation z"); ax.set_ylabel("activation a")
    ax.set_title("Activation functions"); ax.legend(loc="upper left")
    ax = axes[1]
    ax.plot(z, d_sig, color=DARK, ls="-", label="sigmoid' (max 0.25)")
    ax.plot(z, d_tanh, color=MID, ls="--", label="tanh' (max 1)")
    ax.plot(z, d_relu, color=ACCENT, ls="-", label="ReLU' (0 or 1)")
    ax.plot(z, np.where(z > 0, 1.0, 0.1), color=GRAY1, ls=":", label="leaky ReLU' (0.1 or 1)")
    ax.set_ylim(-0.05, 1.6); ax.set_xlabel("pre-activation z"); ax.set_ylabel("derivative da/dz")
    ax.set_title("Their derivatives"); ax.legend(loc="upper left")
    print("saved", save(fig, "fig_14_01", 14))


# ---------------------------------------------------------------------------------------
# 2  One training step by hand
# ---------------------------------------------------------------------------------------
def section2():
    header("2  One training step by hand (2 inputs, 2 ReLU hidden neurons, 1 linear output)")
    x = np.array([0.8, 0.5])          # scaled temperature and scaled hour-of-day feature
    y = 1.0                            # scaled target load
    W1 = np.array([[0.5, -0.3], [0.2, 0.8]])   # rows = hidden neurons
    b1 = np.array([0.1, 0.0])
    W2 = np.array([0.7, 0.4]); b2 = 0.05
    eta = 0.1

    def forward(W1, b1, W2, b2):
        z1 = W1 @ x + b1
        a1 = np.maximum(0, z1)
        yhat = W2 @ a1 + b2
        loss = 0.5 * (yhat - y) ** 2
        return z1, a1, yhat, loss

    z1, a1, yhat, loss = forward(W1, b1, W2, b2)
    print(f"z1 = {z1}, a1 = {a1}, yhat = {yhat:.4f}, loss = 0.5*(yhat-y)^2 = {loss:.5f}")
    d_yhat = yhat - y
    gW2 = d_yhat * a1; gb2 = d_yhat
    d_a1 = d_yhat * W2
    d_z1 = d_a1 * (z1 > 0)
    gW1 = np.outer(d_z1, x); gb1 = d_z1
    print(f"dL/dyhat = {d_yhat:.4f}")
    print(f"dL/dW2 = {gW2}, dL/db2 = {gb2:.4f}")
    print(f"dL/dz1 = {d_z1}")
    print(f"dL/dW1 =\n{gW1}\ndL/db1 = {gb1}")
    # finite-difference check of one weight
    eps = 1e-6
    W1p = W1.copy(); W1p[0, 0] += eps
    num = (forward(W1p, b1, W2, b2)[3] - loss) / eps
    print(f"finite-difference check dL/dW1[0,0]: analytic {gW1[0,0]:.6f}, numeric {num:.6f}")
    W1n, b1n, W2n, b2n = W1 - eta * gW1, b1 - eta * gb1, W2 - eta * gW2, b2 - eta * gb2
    _, _, yhat2, loss2 = forward(W1n, b1n, W2n, b2n)
    print(f"after one step (eta={eta}): yhat = {yhat2:.4f}, loss = {loss2:.5f} "
          f"({100*(1-loss2/loss):.1f}% lower)")
    # Try-it variants: a lower target, and a bias that switches the second neuron off
    for y_alt, b1_alt in ((0.2, b1), (1.0, np.array([0.1, -0.6]))):
        z = W1 @ x + b1_alt; a = np.maximum(0, z); yh = W2 @ a + b2; d = yh - y_alt
        dz = d * W2 * (z > 0)
        W1a, b1a = W1 - eta * np.outer(dz, x), b1_alt - eta * dz
        W2a, b2a = W2 - eta * d * a, b2 - eta * d
        z2 = W1a @ x + b1a; yh2 = W2a @ np.maximum(0, z2) + b2a
        print(f"variant y={y_alt}, b1={b1_alt}: z1={np.round(z,3)}, yhat {yh:.3f} -> {yh2:.3f} after one step; "
              f"dL/dz1={np.round(dz,4)}; z1 after step={np.round(z2,3)}")
    # updates per epoch
    N, M = 17_520, 256
    print(f"mini-batches per epoch for N={N}, batch {M}: ceil = {int(np.ceil(N/M))}")


# ---------------------------------------------------------------------------------------
# 3  Synthetic net-load data
# ---------------------------------------------------------------------------------------
def make_data(seed=SEED):
    """Three years of hourly synthetic data for a mid-size regional system (MW)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", "2025-12-31 23:00", freq="h")
    n = len(idx)
    doy = idx.dayofyear.values; hour = idx.hour.values; dow = idx.dayofweek.values
    # temperature (deg C): seasonal + diurnal + persistent weather anomaly
    seasonal = 27 + 6 * np.sin(2 * np.pi * (doy - 80) / 365)
    diurnal = 4 * np.sin(2 * np.pi * (hour - 9) / 24)
    anom = np.zeros(n); e = rng.normal(0, 0.35, n)
    for t in range(1, n):
        anom[t] = 0.985 * anom[t - 1] + e[t]
    temp = seasonal + diurnal + anom
    # load: daily shape with morning and evening peaks, weekly effect, cooling load, noise
    shape = (0.82 + 0.10 * np.exp(-((hour - 10) / 3.0) ** 2) + 0.16 * np.exp(-((hour - 20) / 2.5) ** 2)
             - 0.06 * np.exp(-((hour - 3.5) / 2.5) ** 2))
    weekly = np.where(dow == 6, 0.92, np.where(dow == 5, 0.96, 1.0))
    growth = 1 + 0.04 * (np.arange(n) / (365 * 24))          # 4% a year
    cooling = 70 * np.clip(temp - 24, 0, None)
    eps = np.zeros(n); e2 = rng.normal(0, 25, n)
    for t in range(1, n):
        eps[t] = 0.9 * eps[t - 1] + e2[t]
    load = (5000 * shape * weekly + cooling) * growth + eps
    # solar (1,500 MW): clear-sky shape with seasonal day length, multiplied by a cloud factor
    daylen = 12 + 1.3 * np.sin(2 * np.pi * (doy - 80) / 365)
    sunrise = 12 - daylen / 2
    cs = np.clip(np.sin(np.pi * (hour + 0.5 - sunrise) / daylen), 0, None) ** 1.2
    cloud_day = np.zeros(n // 24 + 1); ed = rng.normal(0, 0.12, len(cloud_day))
    monsoon = 0.25 * np.exp(-((np.arange(len(cloud_day)) % 365 - 200) / 35.0) ** 2)
    for d in range(1, len(cloud_day)):
        cloud_day[d] = 0.6 * cloud_day[d - 1] + ed[d]
    cloud = np.clip(0.85 - monsoon[np.arange(n) // 24] + cloud_day[np.arange(n) // 24]
                    + rng.normal(0, 0.05, n), 0.15, 1.0)
    solar = 1500 * cs * cloud
    # wind (800 MW): AR(1) wind speed through a simple power curve
    ws = np.zeros(n); ws[0] = 7; e3 = rng.normal(0, 0.55, n)
    wmean = 7 + 1.5 * np.sin(2 * np.pi * (doy - 120) / 365)
    for t in range(1, n):
        ws[t] = wmean[t] + 0.97 * (ws[t - 1] - wmean[t - 1]) + e3[t]
    ws = np.clip(ws, 0, None)
    pc = np.clip((ws - 3) / (12 - 3), 0, 1) ** 3
    pc[ws > 25] = 0
    wind = 800 * pc
    net = load - solar - wind
    df = pd.DataFrame({"temp": temp, "load": load, "solar": solar, "wind": wind,
                       "net": net, "clear_sky": cs, "wind_speed": ws}, index=idx)
    # weather "forecasts" issued at the forecast origin: truth plus noise that grows with lead time
    df["temp_err"] = rng.normal(0, 1.0, n)
    df["cloud_err"] = rng.normal(0, 0.10, n)
    df["ws_err"] = rng.normal(0, 1.0, n)
    df["cloud"] = cloud
    return df


def section3(df):
    header("3  Synthetic net-load data")
    print(f"hours: {len(df)}, from {df.index[0]} to {df.index[-1]}")
    for c in ("load", "solar", "wind", "net"):
        print(f"  {c:5s}: mean {df[c].mean():7.0f} MW, min {df[c].min():7.0f}, max {df[c].max():7.0f}")
    print(f"  solar energy share of load: {100*df.solar.sum()/df.load.sum():.1f}%; "
          f"wind: {100*df.wind.sum()/df.load.sum():.1f}%")
    ac = [df.net.autocorr(lag) for lag in (1, 24, 168)]
    print(f"  net-load autocorrelation: lag 1 h {ac[0]:.3f}, lag 24 h {ac[1]:.3f}, lag 168 h {ac[2]:.3f}")
    T, L, H = len(df), 168, 24
    print(f"  windows for T={T}, L={L}, H={H}: N = T-L-H+1 = {T-L-H+1}")


# ---------------------------------------------------------------------------------------
# Feature construction (shared by sections 4 and 10)
# ---------------------------------------------------------------------------------------
LAGS = list(range(0, 24)) + [47, 71, 167]           # lags relative to the forecast origin t


def build_features(df, H):
    """Inputs known at origin t; target is net load at t+H. Weather inputs are noisy forecasts."""
    y = df.net.values; n = len(y)
    tgt = df.index
    X = {}
    for k in LAGS:
        X[f"net_lag{k}"] = pd.Series(y).shift(k).values
    X["net_same_hour_yday"] = pd.Series(y).shift(24 - H).values if H <= 24 else np.nan
    X["net_same_hour_lastwk"] = pd.Series(y).shift(168 - H).values
    lead = np.sqrt(H / 24)                                   # forecast error grows with lead time
    shift = lambda a: pd.Series(a).shift(-H).values
    X["temp_fc"] = shift(df.temp.values + lead * df.temp_err.values)
    X["clear_sky"] = shift(df.clear_sky.values)               # astronomy: known exactly
    X["cloud_fc"] = shift(np.clip(df.cloud.values + lead * df.cloud_err.values, 0, 1))
    X["ws_fc"] = shift(np.clip(df.wind_speed.values + (0.5 + 1.5 * lead) * df.ws_err.values, 0, None))
    th = (tgt.hour.values + H) % 24
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * th / 24), np.cos(2 * np.pi * th / 24)
    tdow = pd.Series(tgt + pd.Timedelta(hours=H)).dt.dayofweek.values
    X["dow_sat"], X["dow_sun"] = (tdow == 5).astype(float), (tdow == 6).astype(float)
    X = pd.DataFrame(X, index=df.index)
    target = pd.Series(shift(y), index=df.index, name="target")
    ok = X.notna().all(axis=1) & target.notna()
    return X[ok], target[ok]


def splits(index):
    tr = index < "2025-01-01"
    va = (index >= "2025-01-01") & (index < "2025-07-01")
    te = index >= "2025-07-01"
    return tr, va, te


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def train_mlp(Xtr, ytr, Xva, yva, hidden=(64, 32), lr=1e-3, alpha=1e-4, epochs=100,
              patience=10, seed=0, batch=256, record=False):
    """Adam + mini-batches; early stopping on a chronological validation set (scaled targets)."""
    m = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                     learning_rate_init=lr, alpha=alpha, batch_size=batch,
                     random_state=seed, shuffle=True)
    best, best_val, wait, hist = None, np.inf, 0, []
    for ep in range(epochs):
        m.partial_fit(Xtr, ytr)
        tr_loss = float(np.mean((m.predict(Xtr) - ytr) ** 2)) if record else np.nan
        va_loss = float(np.mean((m.predict(Xva) - yva) ** 2))
        if not np.isfinite(va_loss):
            va_loss = np.inf
        hist.append((ep + 1, tr_loss, va_loss))
        if va_loss < best_val - 1e-6:
            best_val, best, wait = va_loss, copy.deepcopy(m), 0
        else:
            wait += 1
            if wait >= patience:
                break
    return (best if best is not None else m), hist


# ---------------------------------------------------------------------------------------
# 4  Learning-rate sweep and early stopping
# ---------------------------------------------------------------------------------------
def section4(df):
    header("4  Learning-rate sweep and early stopping (H = 24 task, MLP 64-32)")
    X, y = build_features(df, 24)
    tr, va, _ = splits(X.index)
    sx = StandardScaler().fit(X[tr]); sy = StandardScaler().fit(y[tr].values.reshape(-1, 1))
    Xtr, Xva = sx.transform(X[tr]), sx.transform(X[va])
    ytr = sy.transform(y[tr].values.reshape(-1, 1)).ravel(); yva = sy.transform(y[va].values.reshape(-1, 1)).ravel()
    curves = {}
    for lr in (1e-4, 1e-3, 1e-2, 1e-1):
        t0 = time.time()
        m, hist = train_mlp(Xtr, ytr, Xva, yva, lr=lr, epochs=80, patience=80, record=True, seed=SEED)
        h = np.array(hist)
        best_ep = int(h[np.nanargmin(h[:, 2]), 0])
        mae_mw = mae(sy.inverse_transform(m.predict(Xva).reshape(-1, 1)).ravel(), y[va].values)
        curves[lr] = h
        print(f"  lr={lr:g}: best validation MSE {np.nanmin(h[:,2]):.4f} at epoch {best_ep}; "
              f"final train MSE {h[-1,1]:.4f}, final val MSE {h[-1,2]:.4f}; "
              f"val MAE at best epoch {mae_mw:.0f} MW ({time.time()-t0:.0f} s)")
    fig, axes = plt.subplots(1, 2, figsize=FULL)
    ax = axes[0]
    styles = {1e-4: (MID, ":"), 1e-3: (DARK, "-"), 1e-2: (GRAY1, "--"), 1e-1: ("#A0A0A0", "-.")}
    for lr, h in curves.items():
        c, ls = styles[lr]
        ax.plot(h[:, 0], h[:, 2], color=c, ls=ls, label=f"learning rate {lr:g}",
                marker="^" if lr == 1e-1 else None, markevery=8, ms=3.5)
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("validation MSE (scaled units)")
    ax.set_title("Learning-rate sweep"); ax.legend(loc="upper right")
    ax = axes[1]
    h = curves[1e-3]
    ax.plot(h[:, 0], h[:, 1], color=DARK, ls="-", label="training")
    ax.plot(h[:, 0], h[:, 2], color=MID, ls="--", label="validation")
    be = int(h[np.nanargmin(h[:, 2]), 0])
    ax.axvline(be, color=ACCENT, lw=1.0)
    ax.annotate(f"best validation\nepoch {be}: stop here", xy=(be, np.nanmin(h[:, 2])),
                xytext=(be + 14, 0.5 * (np.nanmin(h[:, 1]) + np.nanmin(h[:, 2]))),
                color=ACCENT, fontsize=7, arrowprops=dict(arrowstyle="->", color=ACCENT, lw=0.8))
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE (scaled units)")
    ax.set_title("Early stopping, learning rate 0.001"); ax.legend(loc="lower left")
    print("saved", save(fig, "fig_14_02", 14))


# ---------------------------------------------------------------------------------------
# 5  Message passing and GCN by hand
# ---------------------------------------------------------------------------------------
def section5():
    header("5  Message passing and one GCN layer by hand (4-bus system)")
    # lines 1-2, 1-3, 2-3, 3-4 ; feature = net injection in per unit (generation positive)
    edges = [(1, 2), (1, 3), (2, 3), (3, 4)]
    x = np.array([1.2, -0.5, -0.4, -0.3])
    A = np.zeros((4, 4))
    for i, j in edges:
        A[i - 1, j - 1] = A[j - 1, i - 1] = 1
    deg = A.sum(1)
    print(f"degrees: {deg}")
    s = A @ x
    print("neighbor sum:", s, " mean:", np.round(s / deg, 3), " max:",
          [max(x[A[i] > 0]) for i in range(4)])
    w_self, w_nbr = 1.0, 0.5
    z = w_self * x + w_nbr * s
    print("one message-passing layer z = 1.0*x + 0.5*sum:", np.round(z, 3), " ReLU:", np.round(np.maximum(z, 0), 3))
    At = A + np.eye(4); kt = At.sum(1)
    Ahat = At / np.sqrt(np.outer(kt, kt))
    ax = Ahat @ x
    print("k~ (degree incl. self):", kt)
    print("A_hat =\n", np.round(Ahat, 3))
    print("A_hat x:", np.round(ax, 3))
    W = np.array([1.0, -1.0])
    H1 = np.maximum(0, np.outer(ax, W))
    print("GCN layer output (W=[1,-1], b=0, ReLU):\n", np.round(H1, 3))
    # renumbering check: permute buses and confirm permuted outputs
    P = np.eye(4)[[2, 0, 3, 1]]
    Ap, xp = P @ A @ P.T, P @ x
    Atp = Ap + np.eye(4); ktp = Atp.sum(1)
    out_p = (Atp / np.sqrt(np.outer(ktp, ktp))) @ xp
    print("permutation equivariance holds:", np.allclose(out_p, P @ ax))
    # parameter counts: per-bus GCN layer vs dense layer on the stacked vector
    for name, nb in (("4-bus", 4), ("IEEE 24-bus RTS", 24), ("2,000-bus system", 2000)):
        fin, fout = 2, 3
        print(f"  {name}: GCN layer 2->3 per bus = {fin*fout+fout} params; "
              f"dense layer {nb*fin}->{nb*fout} = {(nb*fin+1)*nb*fout:,} params")


# ---------------------------------------------------------------------------------------
# 6  Network science on the IEEE 24-bus RTS
# ---------------------------------------------------------------------------------------
RTS24_BRANCHES = [  # from bus, to bus, series reactance (per unit, 100 MVA base); IEEE RTS-1979
    (1, 2, 0.0139), (1, 3, 0.2112), (1, 5, 0.0845), (2, 4, 0.1267), (2, 6, 0.1920),
    (3, 9, 0.1190), (3, 24, 0.0839), (4, 9, 0.1037), (5, 10, 0.0883), (6, 10, 0.0605),
    (7, 8, 0.0614), (8, 9, 0.1651), (8, 10, 0.1651), (9, 11, 0.0839), (9, 12, 0.0839),
    (10, 11, 0.0839), (10, 12, 0.0839), (11, 13, 0.0476), (11, 14, 0.0418), (12, 13, 0.0476),
    (12, 23, 0.0966), (13, 23, 0.0865), (14, 16, 0.0389), (15, 16, 0.0173), (15, 21, 0.0490),
    (15, 21, 0.0490), (15, 24, 0.0519), (16, 17, 0.0259), (16, 19, 0.0231), (17, 18, 0.0144),
    (17, 22, 0.1053), (18, 21, 0.0259), (18, 21, 0.0259), (19, 20, 0.0396), (19, 20, 0.0396),
    (20, 23, 0.0216), (20, 23, 0.0216), (21, 22, 0.0678),
]


def rts24_graph():
    G = nx.Graph()
    for i, j, x in RTS24_BRANCHES:
        if G.has_edge(i, j):                      # parallel circuits: combine reactances
            x0 = G[i][j]["x"]; G[i][j]["x"] = x0 * x / (x0 + x); G[i][j]["circuits"] += 1
        else:
            G.add_edge(i, j, x=x, circuits=1)
    return G


def section6():
    header("6  Network science on the IEEE 24-bus Reliability Test System")
    G = rts24_graph()
    n, m = G.number_of_nodes(), G.number_of_edges()
    print(f"buses {n}, branches {len(RTS24_BRANCHES)} ({m} distinct corridors), mean degree 2m/n = {2*m/n:.2f}")
    deg = dict(G.degree())
    print("degree distribution:", dict(sorted(pd.Series(deg).value_counts().items())))
    C = nx.clustering(G)
    print(f"average clustering {nx.average_clustering(G):.3f}; buses with C>0:",
          {k: round(v, 2) for k, v in C.items() if v > 0})
    L = nx.average_shortest_path_length(G); D = nx.diameter(G)
    print(f"average shortest path {L:.2f} hops, diameter {D} hops")
    rng = np.random.default_rng(SEED)
    Ls, Cs = [], []
    while len(Ls) < 200:
        R = nx.gnm_random_graph(n, m, seed=int(rng.integers(1e9)))
        if nx.is_connected(R):
            Ls.append(nx.average_shortest_path_length(R)); Cs.append(nx.average_clustering(R))
    print(f"random G(n,m), 200 connected draws: path {np.mean(Ls):.2f} hops, clustering {np.mean(Cs):.3f}")
    bh = nx.betweenness_centrality(G, normalized=True)
    bx = nx.betweenness_centrality(G, normalized=True, weight="x")
    top_h = sorted(bh.items(), key=lambda kv: -kv[1])[:5]
    top_x = sorted(bx.items(), key=lambda kv: -kv[1])[:5]
    print("top betweenness (hops):     ", [(k, round(v, 3)) for k, v in top_h])
    print("top betweenness (reactance):", [(k, round(v, 3)) for k, v in top_x])
    bridges = list(nx.bridges(G))
    print("bridges (single-corridor cut edges):", bridges)
    comms = nx.community.louvain_communities(G, seed=SEED)
    comms = sorted([sorted(c) for c in comms], key=lambda c: c[0])
    Q = nx.community.modularity(G, comms)
    print(f"Louvain communities ({len(comms)}), modularity {Q:.3f}:", comms)
    split = [set(range(1, 11)) | {24} - {24}, set(range(11, 25))]
    split = [set(range(1, 11)), set(range(11, 25))]
    print(f"modularity of the 138 kV / 230 kV split (buses 1-10 vs 11-24): {nx.community.modularity(G, split):.3f}")
    cut = [(i, j) for i, j in G.edges() if (i <= 10) != (j <= 10)]
    print("corridors between the two voltage levels:", cut)

    # Figure 14.3: layout with the 138 kV area on the left and the 230 kV area on the right
    def clearance(pos):  # smallest distance from a bus to a line it is not on (bigger = more legible)
        best = np.inf
        for u, v in G.edges():
            a, b = np.array(pos[u]), np.array(pos[v])
            for k in G.nodes():
                if k in (u, v):
                    continue
                p_ = np.array(pos[k]); t = np.clip(np.dot(p_ - a, b - a) / np.dot(b - a, b - a), 0, 1)
                best = min(best, np.linalg.norm(p_ - (a + t * (b - a))))
        return best
    cands = [nx.kamada_kawai_layout(G, weight=None)]
    cands += [nx.kamada_kawai_layout(G, weight=None, pos=nx.spring_layout(G, seed=s_)) for s_ in range(40)]
    pos = max(cands, key=clearance)
    # orient so that bus 1 sits bottom-left
    p = np.array([pos[k] for k in G.nodes()])
    if pos[1][0] > np.median(p[:, 0]):
        pos = {k: (-v[0], v[1]) for k, v in pos.items()}
    if pos[1][1] > np.median(p[:, 1]):
        pos = {k: (v[0], -v[1]) for k, v in pos.items()}
    # A leaf bus on a bridge (bus 7) can land where its line crosses others. Swing it around its
    # neighbor to the angle where the bridge crosses no line and stays farthest from other buses.
    def crosses(a, b, c, d):
        o = lambda p_, q_, r_: np.sign((q_[0] - p_[0]) * (r_[1] - p_[1]) - (q_[1] - p_[1]) * (r_[0] - p_[0]))
        return o(a, b, c) != o(a, b, d) and o(c, d, a) != o(c, d, b)
    for u, v in bridges:
        leaf, hub = (u, v) if G.degree(u) == 1 else (v, u)
        if G.degree(leaf) != 1:
            continue
        h = np.array(pos[hub]); r_len = np.linalg.norm(np.array(pos[leaf]) - h)
        others = [(np.array(pos[i]), np.array(pos[j])) for i, j in G.edges() if leaf not in (i, j) and hub not in (i, j)]
        best_c = (-np.inf, None)
        def seg_dist(p_, a, b):
            t = np.clip(np.dot(p_ - a, b - a) / np.dot(b - a, b - a), 0, 1)
            return np.linalg.norm(p_ - (a + t * (b - a)))
        for frac in (1.0, 0.8, 0.6, 0.45):             # shorten the bridge if no full-length slot is free
            for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
                c_ = h + frac * r_len * np.array([np.cos(ang), np.sin(ang)])
                if any(crosses(h, c_, a, b) for a, b in others):
                    continue
                gap = min(min(np.linalg.norm(c_ - np.array(pos[k])) for k in G.nodes() if k not in (leaf, hub)),
                          min(seg_dist(c_, a, b) for a, b in others))
                if gap > best_c[0]:
                    best_c = (gap, c_)
        if best_c[1] is not None:
            pos[leaf] = tuple(best_c[1])
    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    shades = ["#D9D9D9", "#9DB0CE", "#5B7DB1"]
    node_comm = {b: k for k, c in enumerate(comms) for b in c}
    bset = {frozenset(e) for e in bridges}
    solid = [(u, v) for u, v in G.edges() if frozenset((u, v)) not in bset]
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=solid, edge_color=GRAY1,
                           width=[0.8 + 1.4 * (G[u][v]["circuits"] - 1) for u, v in solid])
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=bridges, edge_color=DARK, style=(0, (4, 3)), width=1.4)
    top = top_x[0][0]
    sizes = [180 + 1400 * bx[b] for b in G.nodes()]
    colors = [shades[node_comm[b] % len(shades)] for b in G.nodes()]
    edgec = [ACCENT if b == top else DARK for b in G.nodes()]
    lw = [2.0 if b == top else 0.8 for b in G.nodes()]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=colors, edgecolors=edgec, linewidths=lw)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_color="black")
    ax.set_axis_off()
    ax.margins(0.06)
    fig.set_layout_engine("none"); ax.set_position([0.02, 0.15, 0.96, 0.83])   # room for the note below
    fig.text(0.01, 0.0, f"Node area = reactance-weighted betweenness; fill = Louvain community "
            f"({len(comms)} communities,\nmodularity {Q:.2f}); thick edges = double circuits; dashed = bridge;\n"
            f"red outline = bus {top}, highest betweenness ({bx[top]:.2f})",
            fontsize=8.4, color=DARK, va="bottom")
    print("saved", save(fig, "fig_14_03", 14))
    return G


# ---------------------------------------------------------------------------------------
# 7  K-means on daily net-load shapes
# ---------------------------------------------------------------------------------------
def section7(df):
    header("7  K-means clustering of daily net-load shapes (2023-2025)")
    days = df.net.values.reshape(-1, 24)
    shape = days / days.max(axis=1, keepdims=True)
    temps = df.temp.values.reshape(-1, 24).mean(1)
    solar = df.solar.values.reshape(-1, 24).sum(1) / df.load.values.reshape(-1, 24).sum(1)
    dts = df.index[::24]
    sils, inert = {}, {}
    for K in range(2, 7):
        km = KMeans(K, n_init=50, random_state=SEED).fit(shape)
        sils[K] = silhouette_score(shape, km.labels_); inert[K] = km.inertia_
        print(f"  K={K}: WCSS {km.inertia_:.2f}, silhouette {sils[K]:.3f}")
    K = 3
    km = KMeans(K, n_init=50, random_state=SEED).fit(shape)
    order = np.argsort([km.cluster_centers_[k].argmin() for k in range(K)])
    labels = km.labels_
    info = []
    for k in range(K):
        sel = labels == k
        cen = km.cluster_centers_[k]
        months = pd.Series(dts[sel].month).value_counts().sort_index()
        top_months = list(months.sort_values(ascending=False).index[:3])
        info.append(dict(k=k, days=int(sel.sum()), temp=temps[sel].mean(), solar=100 * solar[sel].mean(),
                         trough_hour=int(cen.argmin()), trough=cen.min(), peak_hour=int(cen.argmax()),
                         top_months=top_months, weekend=100 * np.isin(dts[sel].dayofweek, [5, 6]).mean()))
        print(f"  cluster {k}: {sel.sum()} days, mean temp {temps[sel].mean():.1f} C, solar share {100*solar[sel].mean():.1f}%, "
              f"min at {cen.argmin()}:00 ({cen.min():.2f} of peak), peak at {cen.argmax()}:00, "
              f"top months {top_months}, weekend share {info[-1]['weekend']:.0f}%")
    # representative-day caution: centroid peak vs actual peak (in MW, clustering raw MW)
    km_mw = KMeans(K, n_init=50, random_state=SEED).fit(days)
    print(f"  clustering in MW: highest centroid peak {km_mw.cluster_centers_.max():.0f} MW vs actual peak {days.max():.0f} MW")
    agree = None
    fig, axes = plt.subplots(1, 2, figsize=FULL, gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    sty = [(DARK, "-"), (MID, "--"), (GRAY1, ":")]
    for rank, k in enumerate(np.argsort([-i["solar"] for i in info])):
        c, ls = sty[rank]
        d = info[k]
        ax.plot(range(24), km.cluster_centers_[k], color=c, ls=ls, lw=1.6,
                label=f"{d['days']} days, {d['temp']:.0f} °C, solar {d['solar']:.0f}%")
    ax.set_xlabel("hour of day"); ax.set_ylabel("net load / daily peak")
    ax.set_xticks(range(0, 24, 3)); ax.set_title("Cluster centroids (K = 3)")
    ax.set_ylim(0.62, 1.12)
    ax.legend(loc="upper left")
    ax = axes[1]
    ks = list(sils.keys())
    ax.plot(ks, [sils[k] for k in ks], color=DARK, marker="o")
    ax.plot([K], [sils[K]], marker="o", color=ACCENT, ms=7, ls="none")
    ax.set_xlabel("number of clusters K"); ax.set_ylabel("silhouette score"); ax.set_title("Choosing K")
    ax.set_xticks(ks)
    print("saved", save(fig, "fig_14_04", 14))


# ---------------------------------------------------------------------------------------
# 8  AR / ARIMA-family baselines by least squares
# ---------------------------------------------------------------------------------------
def fit_ar(series, lags):
    """Least-squares AR fit with intercept on the given lags (conditional least squares)."""
    s = np.asarray(series); p = max(lags)
    X = np.column_stack([s[p - l: len(s) - l] for l in lags] + [np.ones(len(s) - p)])
    y = s[p:]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def ar_forecast(hist, coef, lags, H):
    """Recursive forecast H steps ahead from the end of hist."""
    h = list(hist[-(max(lags) + 1):])
    out = []
    for _ in range(H):
        val = sum(c * h[-l] for c, l in zip(coef[:-1], lags)) + coef[-1]
        out.append(val); h.append(val)
    return np.array(out)


def section8(df):
    header("8  ARIMA-family baselines, fitted by least squares on 2023-2024, tested Jul-Dec 2025")
    y = df.net.values; idx = df.index
    tr_end = np.searchsorted(idx, pd.Timestamp("2025-01-01"))
    te_start = np.searchsorted(idx, pd.Timestamp("2025-07-01"))
    ys = y[24:] - y[:-24]                                   # seasonal difference (D = 1, s = 24)
    models = {
        "AR(2) on levels": ("lev", [1, 2]),
        "AR(24) on levels": ("lev", list(range(1, 25))),
        "AR(2) on seasonal difference": ("sd", [1, 2]),
        "AR(2)+lag 24 on seasonal difference": ("sd", [1, 2, 24]),
    }
    coefs = {}
    for name, (kind, lags) in models.items():
        s = y[:tr_end] if kind == "lev" else ys[:tr_end - 24]
        coefs[name] = fit_ar(s, lags)
    # evaluate: H=1 at every test hour; H=24 from daily origins at 23:00 (one forecast per day)
    res = {}
    origins1 = range(te_start - 1, len(y) - 1)
    origins24 = [t for t in range(te_start - 1, len(y) - 24) if idx[t].hour == 23]
    for name, (kind, lags) in models.items():
        c = coefs[name]
        e1, e24 = [], []
        for t in origins1:
            if kind == "lev":
                f = ar_forecast(y[: t + 1], c, lags, 1)[0]
            else:
                f = y[t + 1 - 24] + ar_forecast(ys[: t + 1 - 24], c, lags, 1)[0]
            e1.append(abs(f - y[t + 1]))
        for t in origins24:
            if kind == "lev":
                f = ar_forecast(y[: t + 1], c, lags, 24)
            else:
                fd = ar_forecast(ys[: t + 1 - 24], c, lags, 24)
                f = y[t + 1 - 24: t + 1] + fd
            e24.append(np.mean(np.abs(f - y[t + 1: t + 25])))
        res[name] = (np.mean(e1), np.mean(e24), len(c))
    p1 = np.mean([abs(y[t] - y[t + 1]) for t in origins1])
    s1 = np.mean([abs(y[t + 1 - 24] - y[t + 1]) for t in origins1])
    p24 = np.mean([np.mean(np.abs(y[t] - y[t + 1: t + 25])) for t in origins24])
    s24 = np.mean([np.mean(np.abs(y[t + 1 - 24: t + 1] - y[t + 1: t + 25])) for t in origins24])
    print(f"  {'model':40s} {'coef':>5s} {'MAE H=1':>9s} {'MAE H=1..24':>12s}")
    print(f"  {'persistence':40s} {'-':>5s} {p1:9.0f} {p24:12.0f}")
    print(f"  {'seasonal naive (s=24)':40s} {'-':>5s} {s1:9.0f} {s24:12.0f}")
    for name, (a, b, k) in res.items():
        print(f"  {name:40s} {k:5d} {a:9.0f} {b:12.0f}")
    print(f"  ({len(origins1)} hourly origins; {len(origins24)} daily origins at 23:00)")
    return dict(p1=p1, s1=s1, p24=p24, s24=s24, res=res)


# ---------------------------------------------------------------------------------------
# 9  LSTM by hand and parameter counts
# ---------------------------------------------------------------------------------------
def section9():
    header("9  One LSTM step by hand (scalar state) and recurrent parameter counts")
    sg = lambda v: 1 / (1 + np.exp(-v))
    x, h_prev, c_prev = 0.9, 0.4, 1.0
    # (w_x, w_h, b) for forget, input, candidate, output
    pf, pi, pg, po = (0.6, 0.5, 1.0), (0.8, -0.4, 0.0), (1.2, 0.3, -0.2), (0.5, 0.7, 0.3)
    f = sg(pf[0] * x + pf[1] * h_prev + pf[2])
    i = sg(pi[0] * x + pi[1] * h_prev + pi[2])
    g = np.tanh(pg[0] * x + pg[1] * h_prev + pg[2])
    o = sg(po[0] * x + po[1] * h_prev + po[2])
    c = f * c_prev + i * g
    h = o * np.tanh(c)
    print(f"x={x}, h_prev={h_prev}, c_prev={c_prev}")
    print(f"weights (w_x, w_h, b): forget {pf}, input {pi}, candidate {pg}, output {po}")
    print(f"forget f={f:.3f}, input i={i:.3f}, candidate g={g:.3f}, output o={o:.3f}")
    print(f"c = f*c_prev + i*g = {f*c_prev:.4f} + {i*g:.4f} = {c:.4f};  h = o*tanh(c) = {h:.3f}")
    print(f"if forget gate closed (f=0): c = {i*g:.3f}")
    F, dh, H, O = 8, 32, 24, 1
    block = dh * F + dh * dh + dh
    print(f"F={F}, dh={dh}: one weight block dh*F + dh^2 + dh = {block}")
    print(f"  vanilla RNN 1 block = {block:,}; GRU 3 blocks = {3*block:,}; LSTM 4 blocks = {4*block:,}")
    head = dh * H * O + H * O
    print(f"  dense head {dh} -> {H*O}: {head} parameters; LSTM total {4*block+head:,} "
          f"(head = {100*head/(4*block+head):.1f}%)")
    print(f"  Bi-LSTM doubles the recurrent part: {8*block:,} + head {2*dh*H*O+H*O}")
    print(f"  a 24-step window has 23 transitions; 0.8^23 = {0.8**23:.4f}, 1.2^23 = {1.2**23:.1f}")


# ---------------------------------------------------------------------------------------
# 10  Forecasting experiment
# ---------------------------------------------------------------------------------------
def run_task(df, H, n_seeds, train_hours=None, label="full"):
    X, y = build_features(df, H)
    tr, va, te = splits(X.index)
    if train_hours is not None:                       # data-poor: only the last weeks before validation
        tr_idx = np.where(tr)[0][-train_hours:]
        tr = np.zeros(len(tr), bool); tr[tr_idx] = True
    Xtr, Xva, Xte = X[tr], X[va], X[te]
    ytr, yva, yte = y[tr], y[va], y[te]
    out = {}
    out["persistence"] = mae(Xte["net_lag0"], yte)
    out["seasonal naive"] = mae(Xte["net_same_hour_yday"], yte)
    sx = StandardScaler().fit(Xtr)
    lin = Ridge(alpha=1.0).fit(sx.transform(Xtr), ytr)
    out["linear ARX"] = mae(lin.predict(sx.transform(Xte)), yte)
    # gradient boosting: number of trees chosen on the validation period
    lr_ = 0.1
    gb_full = HistGradientBoostingRegressor(max_iter=400, learning_rate=lr_, max_leaf_nodes=31,
                                            early_stopping=False, random_state=SEED).fit(Xtr, ytr)
    best = (np.inf, None)
    for k, pred in enumerate(gb_full.staged_predict(Xva)):   # trees chosen on the validation period
        if (k + 1) % 25 == 0:
            v = mae(pred, yva)
            if v < best[0]:
                best = (v, k + 1)
    it = best[1]
    gb = HistGradientBoostingRegressor(max_iter=it, learning_rate=lr_, max_leaf_nodes=31,
                                       early_stopping=False, random_state=SEED).fit(Xtr, ytr)
    out["gradient boosting"] = mae(gb.predict(Xte), yte)
    out["_gb_cfg"] = (lr_, it)
    sy = StandardScaler().fit(ytr.values.reshape(-1, 1))
    t = lambda v: sy.transform(v.values.reshape(-1, 1)).ravel()
    maes, preds = [], []
    for s in range(n_seeds):
        m, hist = train_mlp(sx.transform(Xtr), t(ytr), sx.transform(Xva), t(yva), seed=SEED + s)
        p = sy.inverse_transform(m.predict(sx.transform(Xte)).reshape(-1, 1)).ravel()
        maes.append(mae(p, yte)); preds.append(p)
    out["MLP"] = float(np.mean(maes)); out["_mlp_runs"] = maes
    out["_pred"] = dict(index=yte.index, actual=yte.values, persistence=Xte["net_lag0"].values,
                        gb=gb.predict(Xte), mlp=preds[int(np.argsort(maes)[len(maes) // 2])],
                        lin=lin.predict(sx.transform(Xte)))
    out["_n"] = (int(tr.sum()), int(va.sum()), int(te.sum()))
    return out


def weather_ablation(df):
    """Gradient boosting and linear ARX with and without the weather-forecast inputs."""
    print("\nAblation: remove the weather-forecast inputs (temp_fc, cloud_fc, ws_fc)")
    for H in (1, 24):
        X, y = build_features(df, H)
        tr, va, te = splits(X.index)
        for drop in ([], ["temp_fc", "cloud_fc", "ws_fc"]):
            Xd = X.drop(columns=drop)
            gbf = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.1, max_leaf_nodes=31,
                                                early_stopping=False, random_state=SEED).fit(Xd[tr], y[tr])
            best = min((mae(p, y[va]), k + 1) for k, p in enumerate(gbf.staged_predict(Xd[va])) if (k + 1) % 25 == 0)
            gb = HistGradientBoostingRegressor(max_iter=best[1], learning_rate=0.1, max_leaf_nodes=31,
                                               early_stopping=False, random_state=SEED).fit(Xd[tr], y[tr])
            sx = StandardScaler().fit(Xd[tr]); lin = Ridge(alpha=1.0).fit(sx.transform(Xd[tr]), y[tr])
            print(f"  H={H:2d} {'without' if drop else 'with   '} weather: gradient boosting "
                  f"{mae(gb.predict(Xd[te]), y[te]):5.0f} MW, linear ARX {mae(lin.predict(sx.transform(Xd[te])), y[te]):5.0f} MW")


def pinball(y, q_pred, q):
    """Pinball (quantile) loss: q*(y - q_pred) when the outcome is above the forecast,
    (1 - q)*(q_pred - y) when it is below."""
    d = np.asarray(y) - np.asarray(q_pred)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def quantile_forecast(df):
    """Day-ahead quantile forecasts with gradient boosting trained on the pinball loss."""
    print("\nQuantile forecasts, H = 24, gradient boosting with pinball loss (100 trees)")
    print(f"  hand check: outcome 5,200 MW, 95% quantile forecast 5,000 MW -> pinball {pinball([5200], [5000], 0.95):.0f} MW; "
          f"forecast 5,400 MW -> {pinball([5200], [5400], 0.95):.0f} MW")
    X, y = build_features(df, 24)
    tr, va, te = splits(X.index)
    q_pred = {}
    for q in (0.05, 0.5, 0.95):
        g = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=100, learning_rate=0.1,
                                          max_leaf_nodes=31, early_stopping=False, random_state=SEED).fit(X[tr], y[tr])
        q_pred[q] = g.predict(X[te])
        print(f"  q = {q:.2f}: pinball loss {pinball(y[te], q_pred[q], q):5.1f} MW; "
              f"share of test hours below the forecast {100 * np.mean(y[te].values < q_pred[q]):.1f}%")
    inside = (y[te].values >= q_pred[0.05]) & (y[te].values <= q_pred[0.95])
    print(f"  5-95% interval: nominal coverage 90%, test coverage {100 * inside.mean():.1f}%, "
          f"mean width {np.mean(q_pred[0.95] - q_pred[0.05]):.0f} MW; median forecast MAE {mae(q_pred[0.5], y[te]):.0f} MW")
    # the same check by half of the test period (season)
    idx = y[te].index
    for lab, m in (("Jul-Sep", idx.month <= 9), ("Oct-Dec", idx.month >= 10)):
        print(f"    {lab}: coverage {100 * inside[m].mean():.1f}%, mean width {np.mean((q_pred[0.95] - q_pred[0.05])[m]):.0f} MW")
    # naive interval: point forecast plus the 5% and 95% quantiles of its validation errors
    gp = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                       early_stopping=False, random_state=SEED).fit(X[tr], y[tr])
    ev = y[va].values - gp.predict(X[va]); lo, hi = np.quantile(ev, [0.05, 0.95])
    pt = gp.predict(X[te]); ins2 = (y[te].values >= pt + lo) & (y[te].values <= pt + hi)
    print(f"  fixed band from validation errors ({lo:+.0f} / {hi:+.0f} MW): test coverage {100 * ins2.mean():.1f}%, width {hi - lo:.0f} MW; "
          f"pinball at 0.95: {pinball(y[te], pt + hi, 0.95):.1f} MW")


def section10(df):
    header("10  Forecasting experiment: test period Jul-Dec 2025")
    n_seeds = 1 if QUICK else 3
    results = {}
    for H in (1, 24):
        for label, hours in (("full", None), ("4 weeks", 4 * 7 * 24)):
            t0 = time.time()
            r = run_task(df, H, n_seeds, train_hours=hours, label=label)
            results[(H, label)] = r
            ntr, nva, nte = r["_n"]
            print(f"\nH={H}, training data: {label} ({ntr} samples; validation {nva}; test {nte}); "
                  f"GBM lr={r['_gb_cfg'][0]}, trees={r['_gb_cfg'][1]}  [{time.time()-t0:.0f} s]")
            base = r["persistence"]
            for k in ("persistence", "seasonal naive", "linear ARX", "gradient boosting", "MLP"):
                extra = f"  runs {[round(v) for v in r['_mlp_runs']]}" if k == "MLP" else ""
                print(f"  {k:18s} MAE {r[k]:6.0f} MW   skill vs persistence {100*(1-r[k]/base):6.1f}%{extra}")
    mean_net = df.net[df.index >= "2025-07-01"].mean()
    print(f"\nmean test-period net load {mean_net:.0f} MW (for percentage errors)")

    # Figure 14.5: MAE bars, H = 1 and H = 24, full vs 4-week training
    models = ["persistence", "seasonal naive", "linear ARX", "gradient boosting", "MLP"]
    short = ["Persist.", "Seas.\nnaive", "Linear\nARX", "Gradient\nboosting", "MLP"]
    fig, axes = plt.subplots(1, 2, figsize=FULL, sharey=False)
    for ax, H in zip(axes, (1, 24)):
        xs = np.arange(len(models)); w = 0.38
        full = [results[(H, "full")][m] for m in models]
        poor = [results[(H, "4 weeks")][m] for m in models]
        best = int(np.argmin(full))
        cols = [ACCENT if k == best else DARK for k in range(len(models))]
        ax.bar(xs - w / 2, full, w, color=cols, label="trained on 2 years")
        ax.bar(xs + w / 2, poor, w, color="white", edgecolor=GRAY1, hatch="///", label="trained on 4 weeks")
        for k, v in enumerate(full):
            ax.text(k - w / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=DARK)
        ax.set_xticks(xs); ax.set_xticklabels(short, fontsize=6.5)
        ax.set_title(f"{'One hour' if H == 1 else 'Day'} ahead (H = {H})"); ax.set_ylabel("test MAE (MW)")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(max(full), max(poor)) * 1.15)
    axes[0].legend(loc="upper right", fontsize=6.5)
    print("saved", save(fig, "fig_14_05", 14))

    # Figure 14.6: one test week, day-ahead
    p = results[(24, "full")]["_pred"]
    sel = (p["index"] >= "2025-08-04") & (p["index"] < "2025-08-11")
    tt = p["index"][sel] + pd.Timedelta(hours=24)
    fig, ax = plt.subplots(figsize=FULL)
    ax.plot(tt, p["actual"][sel], color=DARK, lw=1.8, label="actual net load")
    ax.plot(tt, p["persistence"][sel], color=GRAY1, ls=":", label="persistence (same hour yesterday)")
    ax.plot(tt, p["gb"][sel], color=ACCENT, ls="-", lw=1.1, label="gradient boosting")
    ax.plot(tt, p["mlp"][sel], color=MID, ls="--", lw=1.1, label="MLP")
    ax.set_ylabel("net load (MW)"); ax.set_title("Day-ahead forecasts, test week 5 to 11 August 2025")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=6.5)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    wk = sel
    for k in ("persistence", "gb", "mlp"):
        print(f"  week 5-11 Aug 2025, H=24, {k}: MAE {mae(p[k][wk], p['actual'][wk]):.0f} MW")
    a = pd.Series(p["actual"][sel], index=tt); pe = pd.Series(p["persistence"][sel], index=tt)
    for day, name in (("2025-08-09", "Saturday 9 Aug"), ("2025-08-10", "Sunday 10 Aug")):
        ev = a[f"{day} 17:00":f"{day} 22:00"]
        print(f"  {name} evening peak: actual {ev.max():.0f} MW, persistence {pe[ev.index].max():.0f} MW "
              f"(difference {pe[ev.index].max() - ev.max():.0f} MW)")
    morn = slice("2025-08-05 06:00", "2025-08-05 10:00")
    for k, lab in (("persistence", "persistence"), ("gb", "gradient boosting"), ("mlp", "MLP")):
        f = pd.Series(p[k][sel], index=tt)
        print(f"  Tuesday 5 Aug 06-10 h: largest under-forecast by {lab}: {(a[morn] - f[morn]).max():.0f} MW")
    print("saved", save(fig, "fig_14_06", 14))
    weather_ablation(df)
    quantile_forecast(df)
    return results


# ---------------------------------------------------------------------------------------
# 11  Published benchmark evidence, redrawn
# ---------------------------------------------------------------------------------------
def section11():
    header("11  Published foundation-model results (values from the cited papers)")
    fets = [("Chronos-2 + covariates", 0.472), ("TiRex-2 + covariates", 0.474),
            ("Chronos-2 fine-tuned", 0.599), ("XGBoost", 0.611), ("Random forest", 0.696)]
    bb = [("Commercial", 13.31, 16.68), ("Residential", 79.34, 77.88)]
    print("FETS (Obermeier and colleagues, 2026), median NRMSE over 54 energy series:", fets)
    print(f"  Chronos-2+cov vs XGBoost: {100*(1-0.472/0.611):.1f}% lower")
    print("BuildingsBench (Emami and colleagues, 2023), zero-shot median NRMSE %, transformer vs persistence:", bb)
    fig, axes = plt.subplots(1, 2, figsize=FULL, gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    names = [n for n, _ in fets][::-1]; vals = [v for _, v in fets][::-1]
    cols = [ACCENT if "Chronos-2 +" in n else (DARK if ("TiRex" in n or "Chronos" in n) else GRAY1) for n in names]
    ax.barh(names, vals, color=cols)
    for k, v in enumerate(vals):
        ax.text(v + 0.01, k, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlim(0, 0.82); ax.set_xlabel("median NRMSE (lower is better)")
    ax.set_title("FETS: 54 energy data sets"); ax.grid(axis="y", visible=False)
    ax = axes[1]
    xs = np.arange(2); w = 0.36
    ax.bar(xs - w / 2, [b[1] for b in bb], w, color=DARK, label="pretrained transformer")
    ax.bar(xs + w / 2, [b[2] for b in bb], w, color="white", edgecolor=GRAY1, hatch="///", label="7-day persistence average")
    for k, b in enumerate(bb):
        ax.text(k - w / 2, b[1] + 1.5, f"{b[1]:.1f}", ha="center", fontsize=7)
        ax.text(k + w / 2, b[2] + 1.5, f"{b[2]:.1f}", ha="center", fontsize=7)
    ax.set_xticks(xs); ax.set_xticklabels([b[0] for b in bb]); ax.set_ylim(0, 100)
    ax.set_ylabel("zero-shot median NRMSE (%)"); ax.set_title("BuildingsBench")
    ax.legend(loc="upper left", fontsize=6.5); ax.grid(axis="x", visible=False)
    print("saved", save(fig, "fig_14_07", 14))


def main():
    t0 = time.time()
    only = None                                   # e.g. --only 10,11 runs those sections only
    if "--only" in sys.argv:
        only = {int(v) for v in sys.argv[sys.argv.index("--only") + 1].split(",")}
    run = lambda k: only is None or k in only
    df = make_data()
    steps = [(1, section1), (2, section2), (3, lambda: section3(df)), (4, lambda: section4(df)),
             (5, section5), (6, section6), (7, lambda: section7(df)), (8, lambda: section8(df)),
             (9, section9), (10, lambda: section10(df)), (11, section11)]
    for k, fn in steps:
        if run(k):
            fn()
    print(f"\ndone in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
