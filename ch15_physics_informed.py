"""Chapter 15, Physics-informed grid models: companion script.

Rerun:  python3 companion/ch15_physics_informed.py            (all parts, about 2-4 minutes)
        python3 companion/ch15_physics_informed.py --no-figs  (numbers only)

Needs NumPy, SciPy and Matplotlib only. No deep learning framework is required: the
small networks below are trained with a short Levenberg-Marquardt nonlinear least-squares
routine (defined below), using exact derivatives of the network with
respect to time and to its weights.

Part A  Single-machine infinite-bus (SMIB) swing equation after a line trip.
        A1 data-only network vs physics-informed network (PINN) with few measurements.
        A2 sweep over the number of measurements (several random seeds).
        A3 inverse problem: estimate inertia H and damping D from noisy samples.
        A4 honest failure: a PINN with no data over a long window.
Part B  Learning DC optimal power flow (OPF) on a 3-bus network.
        Data-only proxy, physics-penalty proxy, and a projection repair (feasibility) layer,
        tested in distribution, under heavier load, and after a line outage.
All data are synthetic. Every number quoted in Chapter 15 is printed by this script.
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog, minimize

MAKE_FIGS = "--no-figs" not in sys.argv
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "images" / "ch15"

# ============================================================ Part A: swing equation
# Per-unit SMIB model:  M d2(delta)/dt2 + Dd d(delta)/dt = Pm - Pmax sin(delta)
# M = 2H/omega_s (pu s^2/rad), Dd = D/omega_s (pu s/rad), delta in rad, t in s.
F0 = 50.0
WS = 2 * np.pi * F0
H_TRUE, D_TRUE = 5.0, 15.0        # inertia constant (s); damping (pu power per pu speed)
PM = 1.0                          # mechanical power (pu)
PMAX_PRE, PMAX_POST = 2.5, 2.0    # two parallel lines in service, then one trips
T_END = 2.0                       # simulation window (s)
LAM_IC = 100.0                    # weight on the initial-state residuals (see A1)

def m_of(H): return 2 * H / WS
def d_of(D): return D / WS

DELTA0 = np.arcsin(PM / PMAX_PRE)        # pre-trip equilibrium
DELTA_EQ = np.arcsin(PM / PMAX_POST)     # post-trip equilibrium


def simulate(H=H_TRUE, D=D_TRUE, t_end=T_END, n=2001):
    M, Dd = m_of(H), d_of(D)
    f = lambda t, y: [y[1], (PM - PMAX_POST * np.sin(y[0]) - Dd * y[1]) / M]
    t = np.linspace(0, t_end, n)
    sol = solve_ivp(f, (0, t_end), [DELTA0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12, method="DOP853")
    return t, sol.y[0], sol.y[1]


class TanhNet:
    """delta(t) = c + sum_k v_k tanh(a_k s + b_k), s = t / T. One hidden layer, width W.
    Returns the value and its first and second time derivatives, and their Jacobians
    with respect to the weights (exact, not finite differences)."""
    def __init__(self, width, T):
        self.W, self.T = width, T
        self.n = 3 * width + 1

    def init(self, rng):
        W = self.W
        a = rng.normal(0, 4.0, W)
        b = rng.uniform(-4, 4, W)
        v = rng.normal(0, 0.1, W)
        return np.concatenate([[0.5], v, a, b])

    def split(self, p):
        W = self.W
        return p[0], p[1:1 + W], p[1 + W:1 + 2 * W], p[1 + 2 * W:]

    def forward(self, p, t, jac=False):
        c, v, a, b = self.split(p)
        s = (t / self.T)[:, None]
        z = a * s + b
        th = np.tanh(z); se = 1 - th ** 2
        g = -2 * th * se                    # d sech^2 / dz
        gp = -2 * se * (1 - 3 * th ** 2)    # d g / dz
        y = c + th @ v
        ys = (v * a * se).sum(1) / self.T
        yss = (v * a ** 2 * g).sum(1) / self.T ** 2
        if not jac:
            return y, ys, yss
        N = len(t); one = np.ones((N, 1))
        Jy = np.hstack([one, th, v * se * s, v * se])
        Jys = np.hstack([0 * one, a * se, v * se + v * a * g * s, v * a * g]) / self.T
        Jyss = np.hstack([0 * one, a ** 2 * g, 2 * v * a * g + v * a ** 2 * gp * s, v * a ** 2 * gp]) / self.T ** 2
        return (y, ys, yss), (Jy, Jys, Jyss)


class _Result:
    def __init__(self, x, cost, nfev): self.x, self.cost, self.nfev = x, cost, nfev


def levenberg_marquardt(res_jac, p0, max_iter=1500, tol=1e-12):
    """Plain Levenberg-Marquardt on the normal equations (J'J + mu diag(J'J)) dp = -J'r.
    Small and dependency-free; adequate for the few hundred weights used here."""
    p = p0.copy(); r, J = res_jac(p); cost = 0.5 * r @ r; mu = 1e-3; nfev = 1
    for _ in range(max_iter):
        A = J.T @ J; g = J.T @ r
        dA = np.diag(A).copy() + 1e-12
        while True:
            try:
                dp = -np.linalg.solve(A + mu * np.diag(dA), g)
            except np.linalg.LinAlgError:
                mu *= 10; continue
            p_new = p + dp; r_new, J_new = res_jac(p_new); nfev += 1
            c_new = 0.5 * r_new @ r_new
            if np.isfinite(c_new) and c_new < cost:
                rel = (cost - c_new) / max(cost, 1e-30)
                p, r, J, cost = p_new, r_new, J_new, c_new
                mu = max(mu / 3, 1e-12)
                break
            mu *= 4
            if mu > 1e12:
                return _Result(p, cost, nfev)
        if rel < tol:
            break
    return _Result(p, cost, nfev)


def fit(net, t_data, y_data, t_col=None, lam_phys=0.0, lam_ic=0.0, ridge=1e-4, seed=0,
        learn_params=False, H0=3.0, D0=5.0):
    """Nonlinear least squares over network weights (and optionally log H, log D).
    Residuals: data misfit (rad), physics residual of the swing equation (pu), initial
    conditions (rad and rad/s), and a small ridge on the weights."""
    rng = np.random.default_rng(seed)
    p0 = net.init(rng)
    if learn_params:
        p0 = np.concatenate([p0, [np.log(H0), np.log(D0)]])
    nw = net.n

    def unpack(p):
        if learn_params:
            return p[:nw], np.exp(np.clip(p[nw], -3, 4)), np.exp(np.clip(p[nw + 1], -3, 6))
        return p, H_TRUE, D_TRUE

    def res_jac(p):
        w, H, D = unpack(p)
        M, Dd = m_of(H), d_of(D)
        R, J = [], []
        (y, _, _), (Jy, _, _) = net.forward(w, t_data, jac=True)
        R.append(y - y_data); J.append(np.hstack([Jy, np.zeros((len(t_data), len(p) - nw))]))
        if lam_phys > 0:
            sq = np.sqrt(lam_phys)
            (y, ys, yss), (Jy, Jys, Jyss) = net.forward(w, t_col, jac=True)
            r = M * yss + Dd * ys + PMAX_POST * np.sin(y) - PM
            Jw = M * Jyss + Dd * Jys + PMAX_POST * np.cos(y)[:, None] * Jy
            extra = np.zeros((len(t_col), len(p) - nw))
            if learn_params:
                extra[:, 0] = M * yss       # d r / d log H
                extra[:, 1] = Dd * ys       # d r / d log D
            R.append(sq * r); J.append(sq * np.hstack([Jw, extra]))
        if lam_ic > 0:
            sq = np.sqrt(lam_ic)
            (y, ys, _), (Jy, Jys, _) = net.forward(w, np.array([0.0]), jac=True)
            R.append(sq * np.array([y[0] - DELTA0, ys[0] - 0.0]))
            J.append(sq * np.hstack([np.vstack([Jy, Jys]), np.zeros((2, len(p) - nw))]))
        sr = np.sqrt(ridge)
        R.append(sr * p[1:nw]); Jr = np.zeros((nw - 1, len(p))); Jr[:, 1:nw] = sr * np.eye(nw - 1); J.append(Jr)
        return np.concatenate(R), np.vstack(J)

    sol = levenberg_marquardt(res_jac, p0, max_iter=1500, tol=1e-10)
    w, H, D = unpack(sol.x)
    return w, H, D, sol


def phys_residual(net, w, t, H=H_TRUE, D=D_TRUE):
    y, ys, yss = net.forward(w, t)
    return m_of(H) * yss + d_of(D) * ys + PMAX_POST * np.sin(y) - PM


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))


def part_a(figs):
    print("=" * 70); print("PART A  SMIB swing equation after a line trip"); print("=" * 70)
    t, d_true, w_true = simulate()
    M, Dd = m_of(H_TRUE), d_of(D_TRUE)
    wn = np.sqrt(PMAX_POST * np.cos(DELTA_EQ) / M)
    zeta = Dd / (2 * np.sqrt(M * PMAX_POST * np.cos(DELTA_EQ)))
    print(f"H = {H_TRUE} s, D = {D_TRUE} pu, M = 2H/ws = {M:.5f} pu s^2/rad, Dd = {Dd:.5f} pu s/rad")
    print(f"Pm = {PM} pu, Pmax {PMAX_PRE} -> {PMAX_POST} pu")
    print(f"delta0 = {np.degrees(DELTA0):.2f} deg, new equilibrium = {np.degrees(DELTA_EQ):.2f} deg")
    print(f"Linearized swing mode: {wn:.2f} rad/s = {wn / 2 / np.pi:.2f} Hz, damping ratio {zeta:.3f}")
    print(f"Peak angle {np.degrees(d_true.max()):.2f} deg at t = {t[d_true.argmax()]:.3f} s; "
          f"peak speed deviation {w_true.max():.3f} rad/s = {w_true.max() / WS * F0 * 1000:.1f} mHz")

    net = TanhNet(width=20, T=T_END)
    t_col = np.linspace(0, T_END, 201)
    rng = np.random.default_rng(42)
    sigma = np.radians(0.1)                          # 0.1 degree measurement noise

    # ---- A1: six samples in the first 0.5 s (a PMU stream that drops after the event)
    n_meas, t_obs_end = 6, 0.5
    t_d = np.linspace(0, t_obs_end, n_meas)
    y_d = np.interp(t_d, t, d_true) + rng.normal(0, sigma, n_meas)
    res = {}
    # Equal weights first: shows the trivial-solution failure (rotor parked at the new equilibrium).
    eq = []
    for seed in range(5):
        w, _, _, sol = fit(net, t_d, y_d, t_col=t_col, seed=seed, lam_phys=1.0, lam_ic=1.0)
        eq.append((sol.cost, np.degrees(rmse(net.forward(w, t)[0], d_true))))
    print("A1 PINN, equal loss weights (lam_ic = 1): RMSE by seed (deg) "
          + ", ".join(f"{e:.2f}" for _, e in eq)
          + f"; {sum(e > 1.0 for _, e in eq)} of 5 seeds collapse to a near-flat curve; "
          + f"lowest-training-loss seed has RMSE {min(eq)[1]:.2f} deg")
    for name, kw in [("data-only", dict(lam_phys=0.0)), ("physics-informed", dict(lam_phys=1.0, lam_ic=LAM_IC))]:
        errs, best = [], None
        for seed in range(5):
            w, _, _, sol = fit(net, t_d, y_d, t_col=t_col, seed=seed, **kw)
            yhat = net.forward(w, t)[0]
            e = rmse(yhat, d_true)
            errs.append(e)
            if best is None or e < best[0]:
                best = (e, w)
        med_seed = int(np.argsort(errs)[len(errs) // 2])
        w_med, _, _, _ = fit(net, t_d, y_d, t_col=t_col, seed=med_seed, **kw)
        yhat = net.forward(w_med, t)[0]
        m_in = t <= t_obs_end
        r = phys_residual(net, w_med, t)
        res[name] = dict(w=w_med, yhat=yhat)
        print(f"A1 {name:17s}: RMSE over 0-{t_obs_end} s = {np.degrees(rmse(yhat[m_in], d_true[m_in])):.3f} deg, "
              f"over {t_obs_end}-{T_END} s = {np.degrees(rmse(yhat[~m_in], d_true[~m_in])):.2f} deg, "
              f"max |error| = {np.degrees(np.abs(yhat - d_true).max()):.2f} deg, "
              f"RMS swing-equation residual = {np.sqrt(np.mean(r ** 2)):.4f} pu "
              f"(median of 5 seeds; seed RMSEs deg: {', '.join(f'{np.degrees(e):.2f}' for e in errs)})")

    # timing: one forward pass of the trained PINN vs one ODE solve
    t0 = time.perf_counter()
    for _ in range(200): net.forward(res["physics-informed"]["w"], t)
    t_net = (time.perf_counter() - t0) / 200
    t0 = time.perf_counter()
    for _ in range(20):
        solve_ivp(lambda tt, y: [y[1], (PM - PMAX_POST * np.sin(y[0]) - Dd * y[1]) / M], (0, T_END),
                  [DELTA0, 0.0], t_eval=t, rtol=1e-6, atol=1e-8)
    t_ode = (time.perf_counter() - t0) / 20
    print(f"A1 timing on this machine: network evaluation {t_net * 1e3:.3f} ms, ODE solve (rtol 1e-6) {t_ode * 1e3:.2f} ms")

    # ---- A2: sweep over the number of measurements in the first 0.5 s
    counts = [3, 4, 6, 10, 20]
    seeds = range(5)
    sweep = {"data-only": [], "physics-informed": []}
    for n in counts:
        for name, kw in [("data-only", dict(lam_phys=0.0)), ("physics-informed", dict(lam_phys=1.0, lam_ic=LAM_IC))]:
            errs = []
            for s in seeds:
                r2 = np.random.default_rng(100 + s)
                td = np.linspace(0, t_obs_end, n)
                yd = np.interp(td, t, d_true) + r2.normal(0, sigma, n)
                w, _, _, _ = fit(net, td, yd, t_col=t_col, seed=s, **kw)
                errs.append(np.degrees(rmse(net.forward(w, t)[0], d_true)))
            sweep[name].append(errs)
    print("A2 RMSE over the full 0-2 s window (deg), median [min-max] over 5 noise/seed draws")
    for i, n in enumerate(counts):
        a, b = np.array(sweep["data-only"][i]), np.array(sweep["physics-informed"][i])
        print(f"   n = {n:2d}: data-only {np.median(a):6.2f} [{a.min():.2f}-{a.max():.2f}]   "
              f"physics-informed {np.median(b):6.3f} [{b.min():.3f}-{b.max():.3f}]")

    # ---- A3: inverse problem, unknown H and D, 41 noisy samples over 0-2 s (20 frames/s)
    print("A3 inverse problem: estimate H and D (true H = 5 s, D = 15 pu)")
    inv = []
    for sig_deg in [0.1, 0.5]:
        r3 = np.random.default_rng(7)
        td = np.linspace(0, T_END, 41)
        yd = np.interp(td, t, d_true) + r3.normal(0, np.radians(sig_deg), len(td))
        best = None
        for s in range(3):
            w, H, D, sol = fit(net, td, yd, t_col=t_col, lam_phys=1.0, lam_ic=0.0, seed=s,
                               learn_params=True, H0=3.0, D0=5.0)
            if best is None or sol.cost < best[3].cost:
                best = (w, H, D, sol)
        w, H, D, sol = best
        inv.append((sig_deg, H, D))
        print(f"   noise {sig_deg} deg: H = {H:.2f} s ({100 * (H - H_TRUE) / H_TRUE:+.1f}%), "
              f"D = {D:.1f} pu ({100 * (D - D_TRUE) / D_TRUE:+.1f}%), start guess H = 3, D = 5")

    # ---- A4: honest failure, physics only (no data beyond the initial state), long window
    print("A4 physics-only PINN (initial state + swing equation, no measurements)")
    fail = {}
    for t_end, width, ncol, lic in [(2.0, 20, 201, LAM_IC), (8.0, 20, 201, 1.0), (8.0, 20, 201, LAM_IC), (8.0, 40, 801, LAM_IC)]:
        net2 = TanhNet(width=width, T=t_end)
        tt, dd, _ = simulate(t_end=t_end, n=4001)
        tc = np.linspace(0, t_end, ncol)
        runs = []
        for s in range(3):
            w, _, _, sol = fit(net2, np.array([0.0]), np.array([DELTA0]), t_col=tc, lam_phys=1.0, lam_ic=lic, seed=s)
            yh = net2.forward(w, tt)[0]
            runs.append((sol.cost, np.degrees(rmse(yh, dd)), np.degrees(yh.max() - yh.min()), w))
        best = min(runs, key=lambda r: r[0])
        fail[(t_end, width, ncol, lic)] = (best, net2, tt, dd)
        print(f"   window {t_end:.0f} s, width {width}, {ncol} collocation points, lam_ic {lic:g}: RMSE (deg) by seed "
              f"{', '.join(f'{r[1]:.2f}' for r in runs)}; lowest-loss run: RMSE {best[1]:.2f} deg, predicted swing "
              f"{best[2]:.1f} deg vs true {np.degrees(dd.max() - dd.min()):.1f} deg")

    if figs:
        fig_swing(t, d_true, t_d, y_d, res, t_obs_end)
        fig_sweep(counts, sweep)
        fig_fail(fail)
    return dict(t=t, d=d_true)


# ============================================================ Part B: learning DC OPF
# The three-bus network of Chapter 7 (companion/ch07_opf_markets.py), reused for continuity.
BUSES = 3
LINES = [(0, 1), (0, 2), (1, 2)]          # L1 = 1-2, L2 = 1-3, L3 = 2-3 (zero-based buses)
X = np.array([0.1, 0.1, 0.1])             # pu reactance on 100 MVA
FMAX = np.array([150.0, 100.0, 160.0])    # MW ratings of L1, L2, L3
GEN_BUS = np.array([0, 1, 2])
PMIN = np.array([0.0, 0.0, 0.0]); PMAXG = np.array([200.0, 200.0, 100.0])
COST = np.array([10.0, 30.0, 80.0])       # $/MWh offers of G1, G2, G3
LOAD_BUS = np.array([1, 2])
LOAD_LO, LOAD_HI = np.array([0.0, 60.0]), np.array([80.0, 220.0])   # bus 2 and bus 3 load ranges (MW)
OUTAGE = 0                                # index of the line taken out in the topology test (L1, bus 1-2)


def ptdf(in_service):
    """DC PTDF with bus 1 as slack, for the lines in service (boolean mask)."""
    idx = [k for k in range(len(LINES)) if in_service[k]]
    Bbus = np.zeros((BUSES, BUSES)); Bf = np.zeros((len(LINES), BUSES))
    for k in idx:
        i, j = LINES[k]; b = 1 / X[k]
        Bbus[i, i] += b; Bbus[j, j] += b; Bbus[i, j] -= b; Bbus[j, i] -= b
        Bf[k, i] = b; Bf[k, j] = -b
    red = Bbus[1:, 1:]
    Pt = np.zeros((len(LINES), BUSES))
    Pt[:, 1:] = Bf[:, 1:] @ np.linalg.inv(red)
    return Pt


def flows(P, L, Pt):
    inj = np.zeros((P.shape[0], BUSES))
    inj[:, GEN_BUS] += P; inj[:, LOAD_BUS] -= L
    return inj @ Pt.T


def solve_dcopf(L, Pt):
    A_eq = np.ones((1, 3)); b_eq = [L.sum()]
    G = np.zeros((BUSES, 3)); G[GEN_BUS, range(3)] = 1
    Ld = np.zeros(BUSES); Ld[LOAD_BUS] = L
    A_f = Pt @ G; c_f = -Pt @ Ld
    A_ub = np.vstack([A_f, -A_f]); b_ub = np.concatenate([FMAX - c_f, FMAX + c_f])
    r = linprog(COST, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=list(zip(PMIN, PMAXG)), method="highs")
    return r.x if r.status == 0 else None


def make_set(n, scale, mask, rng):
    Pt = ptdf(mask)
    Ls, Ps = [], []
    while len(Ls) < n:
        L = rng.uniform(LOAD_LO, LOAD_HI) * rng.uniform(*scale)
        P = solve_dcopf(L, Pt)
        if P is not None:
            Ls.append(L); Ps.append(P)
    return np.array(Ls), np.array(Ps), Pt


X_MU = X_SD = Y_MU = Y_SD = None          # input and output scaling, set from the training data


class OPFNet:
    """2 loads -> tanh hidden layer -> 3 dispatches (MW). Inputs and outputs scaled."""
    def __init__(self, width=16): self.W = width; self.n = 2 * width + width + 3 * width + 3
    def split(self, p):
        W = self.W; i = 0
        W1 = p[i:i + 2 * W].reshape(2, W); i += 2 * W
        b1 = p[i:i + W]; i += W
        W2 = p[i:i + 3 * W].reshape(W, 3); i += 3 * W
        return W1, b1, W2, p[i:i + 3]
    def __call__(self, p, L):
        W1, b1, W2, b2 = self.split(p)
        h = np.tanh(((L - X_MU) / X_SD) @ W1 + b1)
        return Y_SD * (h @ W2 + b2) + Y_MU


def net_and_jac(net, p, L):
    """Dispatch Ph (N, 3) and its exact Jacobian d Ph / d p (N, 3, n)."""
    W = net.W; N = len(L); xs = (L - X_MU) / X_SD
    W1, b1, W2, b2 = net.split(p)
    h = np.tanh(xs @ W1 + b1); se = 1 - h ** 2
    Ph = Y_SD * (h @ W2 + b2) + Y_MU
    JP = np.zeros((N, 3, net.n))
    for j in range(3):
        g = Y_SD[j] * W2[:, j] * se
        JP[:, j, 0:2 * W] = (xs[:, :, None] * g[:, None, :]).reshape(N, 2 * W)
        JP[:, j, 2 * W:3 * W] = g
        JW2 = np.zeros((N, W, 3)); JW2[:, :, j] = Y_SD[j] * h
        JP[:, j, 3 * W:6 * W] = JW2.reshape(N, 3 * W)
        JP[:, j, 6 * W + j] = Y_SD[j]
    return Ph, JP


def penalty_terms(Ph, JP, L, Pt, sq):
    """Residuals and Jacobians of the physics penalty: balance, line overloads, generator limits."""
    G = np.zeros((BUSES, 3)); G[GEN_BUS, range(3)] = 1
    A_f = Pt @ G
    R, J = [sq * (Ph.sum(1) - L.sum(1))], [sq * JP.sum(1)]
    F = flows(Ph, L, Pt)
    over = np.abs(F) - FMAX; act = (over > 0) * np.sign(F)
    R.append(sq * np.maximum(over, 0).ravel())
    J.append(sq * (act[:, :, None] * np.einsum("lj,njp->nlp", A_f, JP)).reshape(-1, JP.shape[2]))
    hi = Ph - PMAXG; lo = PMIN - Ph
    R.append(sq * (np.maximum(hi, 0) + np.maximum(lo, 0)).ravel())
    J.append(sq * (((hi > 0) * 1.0 - (lo > 0) * 1.0)[:, :, None] * JP).reshape(-1, JP.shape[2]))
    return R, J


def train_opf(net, L, P, Pt, lam=0.0, L_unlabeled=None, seed=0):
    """Least-squares training with an exact Jacobian. lam = 0 is the data-only proxy.
    lam > 0 adds the physics penalty on the labeled loads and, if given, on unlabeled
    loads (no OPF solution needed there: the penalty is the only training signal)."""
    rng = np.random.default_rng(seed)
    p0 = rng.normal(0, 0.3, net.n)
    N = len(L)

    def res_jac(p):
        Ph, JP = net_and_jac(net, p, L)
        R = [((Ph - P) / 10).ravel()]; J = [JP.reshape(N * 3, net.n) / 10]
        if lam > 0:
            sq = np.sqrt(lam) / 10
            r, j = penalty_terms(Ph, JP, L, Pt, sq); R += r; J += j
            if L_unlabeled is not None:
                Pu, JPu = net_and_jac(net, p, L_unlabeled)
                r, j = penalty_terms(Pu, JPu, L_unlabeled, Pt, sq); R += r; J += j
        R.append(1e-3 * p); J.append(1e-3 * np.eye(net.n))
        return np.concatenate(R), np.vstack(J)

    sol = levenberg_marquardt(res_jac, p0, max_iter=400, tol=1e-9)
    return sol.x


def repair(Ph, L, Pt):
    """Feasibility (repair) layer: closest dispatch, in the least-squares sense, that meets
    power balance, generator limits and line limits for the topology actually in service."""
    out = np.empty_like(Ph); G = np.zeros((BUSES, 3)); G[GEN_BUS, range(3)] = 1
    for k in range(len(Ph)):
        Ld = np.zeros(BUSES); Ld[LOAD_BUS] = L[k]
        A_f = Pt @ G; c_f = -Pt @ Ld
        cons = [{"type": "eq", "fun": lambda x, s=L[k].sum(): x.sum() - s, "jac": lambda x: np.ones((1, 3))},
                {"type": "ineq", "fun": lambda x: FMAX - (A_f @ x + c_f), "jac": lambda x: -A_f},
                {"type": "ineq", "fun": lambda x: FMAX + (A_f @ x + c_f), "jac": lambda x: A_f}]
        r = minimize(lambda x: 0.5 * np.sum((x - Ph[k]) ** 2), np.clip(Ph[k], PMIN, PMAXG),
                     jac=lambda x: x - Ph[k], bounds=list(zip(PMIN, PMAXG)), constraints=cons, method="SLSQP",
                     options={"ftol": 1e-10, "maxiter": 200})
        out[k] = r.x
    return out


def metrics(Ph, P, L, Pt, tol=1.0):
    F = flows(Ph, L, Pt)
    bal = np.abs(Ph.sum(1) - L.sum(1))
    over = np.maximum(np.abs(F) - FMAX, 0).max(1)
    genv = (np.maximum(Ph - PMAXG, 0) + np.maximum(PMIN - Ph, 0)).max(1)
    viol = (bal > tol) | (over > tol) | (genv > tol)
    cost_gap = 100 * ((Ph @ COST) - (P @ COST)) / (P @ COST)
    return dict(mae=float(np.mean(np.abs(Ph - P))), bal=float(bal.mean()), over_rate=100 * float((over > tol).mean()),
                max_over=float(over.max()), viol=100 * float(viol.mean()), gap=float(np.mean(cost_gap)),
                gen_rate=100 * float((genv > tol).mean()), bal_rate=100 * float((bal > tol).mean()),
                max_gen=float(genv.max()), max_bal=float(bal.max()))


def part_b(figs):
    print("=" * 70); print("PART B  Learning DC-OPF on a 3-bus network"); print("=" * 70)
    rng = np.random.default_rng(1)
    global X_MU, X_SD, Y_MU, Y_SD
    full = np.array([True, True, True]); outage = full.copy(); outage[OUTAGE] = False
    Ltr, Ptr, Pt = make_set(800, (1.0, 1.0), full, rng)
    X_MU, X_SD = Ltr.mean(0), Ltr.std(0); Y_MU, Y_SD = Ptr.mean(0), Ptr.std(0) + 1.0
    sets = {"in distribution": make_set(300, (1.0, 1.0), full, rng),
            "load +20-30%": make_set(300, (1.2, 1.3), full, rng),
            "line out": make_set(300, (1.0, 1.0), outage, rng)}
    print("PTDF, all lines in service (rows: lines 1-2, 1-3, 2-3; columns: buses 1-3; slack bus 1):")
    print(np.round(Pt, 3))
    binding = (np.abs(flows(Ptr, Ltr, Pt)) >= FMAX - 1e-6).any(1).mean()
    print(f"Training set: {len(Ltr)} solved OPFs; a line limit binds in {100 * binding:.0f}% of them")
    print(f"Topology test: line L{OUTAGE + 1} (buses {LINES[OUTAGE][0] + 1}-{LINES[OUTAGE][1] + 1}) out of service; "
          f"its PTDF matrix:"); print(np.round(sets["line out"][2], 3))
    net = OPFNet(16)
    t0 = time.perf_counter(); p_data = train_opf(net, Ltr, Ptr, Pt, lam=0.0); t1 = time.perf_counter()
    p_pen = train_opf(net, Ltr, Ptr, Pt, lam=10.0)
    r_u = np.random.default_rng(5)
    Lu = r_u.uniform(LOAD_LO, LOAD_HI, (800, 2)) * r_u.uniform(1.0, 1.35, (800, 1))
    p_pu = train_opf(net, Ltr, Ptr, Pt, lam=10.0, L_unlabeled=Lu)
    print(f"Training time (data-only) {t1 - t0:.1f} s")
    rows = []
    for name, (L, P, Ptc) in sets.items():
        Pd = net(p_data, L); Pp = net(p_pen, L); Pu = net(p_pu, L)
        Pr = repair(Pd, L, Ptc)
        for meth, Ph in [("data-only", Pd), ("physics-penalty", Pp), ("penalty + unlabeled", Pu),
                         ("data-only + repair", Pr)]:
            m = metrics(Ph, P, L, Ptc)
            rows.append((name, meth, m))
            print(f"{name:16s} {meth:20s} MAE {m['mae']:6.2f} MW | balance err {m['bal']:5.2f} MW | "
                  f"overload rate {m['over_rate']:5.1f}% (max {m['max_over']:5.1f} MW) | "
                  f"any violation {m['viol']:5.1f}% | cost gap {m['gap']:+.2f}%")
            print(f"{'':37s} by type: line {m['over_rate']:.1f}%, generator {m['gen_rate']:.1f}% (max {m['max_gen']:.1f} MW), "
                  f"balance {m['bal_rate']:.1f}% (max {m['max_bal']:.1f} MW)")
    t0 = time.perf_counter(); net(p_data, sets["in distribution"][0]); t_net = time.perf_counter() - t0
    t0 = time.perf_counter()
    for L in sets["in distribution"][0]: solve_dcopf(L, Pt)
    t_lp = time.perf_counter() - t0
    t0 = time.perf_counter(); repair(net(p_data, sets["in distribution"][0]), sets["in distribution"][0], Pt)
    t_rep = time.perf_counter() - t0
    print(f"Timing for 300 cases: network {t_net * 1e3:.2f} ms total, LP solver {t_lp * 1e3:.0f} ms total, "
          f"SLSQP repair {t_rep * 1e3:.0f} ms total")
    # Seed study: the table above is one training run (seed 0). Penalty training is sensitive
    # to the starting weights, so repeat the three unrepaired proxies from five starts and
    # report the spread on the heavier-load test set. Seed 0 is the run above.
    L, P, Ptc = sets["load +20-30%"]
    study = {"data-only": [m_ for n_, k_, m_ in rows if n_ == "load +20-30%" and k_ == "data-only"],
             "physics-penalty": [m_ for n_, k_, m_ in rows if n_ == "load +20-30%" and k_ == "physics-penalty"],
             "penalty + unlabeled": [m_ for n_, k_, m_ in rows if n_ == "load +20-30%" and k_ == "penalty + unlabeled"]}
    for seed in range(1, 5):
        study["data-only"].append(metrics(net(train_opf(net, Ltr, Ptr, Pt, lam=0.0, seed=seed), L), P, L, Ptc))
        study["physics-penalty"].append(metrics(net(train_opf(net, Ltr, Ptr, Pt, lam=10.0, seed=seed), L), P, L, Ptc))
        study["penalty + unlabeled"].append(
            metrics(net(train_opf(net, Ltr, Ptr, Pt, lam=10.0, L_unlabeled=Lu, seed=seed), L), P, L, Ptc))
    print("Seed study, load +20-30% test set, five training starts (min to max):")
    for meth, ms in study.items():
        v = [m_["viol"] for m_ in ms]; g = [m_["gap"] for m_ in ms]; e = [m_["mae"] for m_ in ms]
        print(f"   {meth:20s} any violation {min(v):4.1f}% to {max(v):4.1f}% | MAE {min(e):5.2f} to {max(e):5.2f} MW | "
              f"cost gap {min(g):+.2f}% to {max(g):+.2f}%")
    if figs:
        fig_opf(rows)
    return rows


# ============================================================ Part C: physics residual as a check
def part_c():
    """AC power flow on the same three-bus network with r = 0.01 pu per line. A DC estimate of the
    state (flat voltages, DC angles), standing in for any fast learned estimate, is checked by its AC
    power mismatch; Newton-Raphson started from it then removes the mismatch."""
    print("=" * 70); print("PART C  Physics residual of a fast power flow estimate"); print("=" * 70)
    base = 100.0
    y = 1 / complex(0.01, 0.1)
    Y = np.zeros((3, 3), complex)
    for i, j in LINES:
        Y[i, i] += y; Y[j, j] += y; Y[i, j] -= y; Y[j, i] -= y
    L = np.array([40.0, 180.0])                       # MW at buses 2 and 3
    P = solve_dcopf(L, ptdf(np.array([True, True, True])))
    Pinj = np.zeros(3); Pinj[GEN_BUS] += P; Pinj[LOAD_BUS] -= L
    Qinj = np.zeros(3); Qinj[LOAD_BUS] -= 0.33 * L    # loads at about 0.95 power factor; no generator Q at PQ buses
    Pinj /= base; Qinj /= base
    # DC estimate: angles from B' with bus 1 as reference, |V| = 1
    B = np.imag(Y)
    th = np.zeros(3); th[1:] = np.linalg.solve(-B[1:, 1:], Pinj[1:])
    V = np.ones(3)

    def mismatch(th, V):
        Vc = V * np.exp(1j * th); S = Vc * np.conj(Y @ Vc)
        return (Pinj - S.real)[1:], (Qinj - S.imag)[1:]

    dP, dQ = mismatch(th, V)
    print(f"Dispatch from DC OPF at loads {L} MW: G = {np.round(P, 1)} MW")
    print(f"DC estimate: angles {np.round(np.degrees(th), 2)} deg, |V| = 1.0 pu")
    print(f"AC mismatch of the DC estimate: dP = {np.round(dP * base, 2)} MW, dQ = {np.round(dQ * base, 2)} Mvar "
          f"(buses 2, 3); largest |mismatch| {np.abs(np.concatenate([dP, dQ])).max() * base:.2f} MW or Mvar")
    # Newton-Raphson with numerical Jacobian from the DC estimate
    x = np.concatenate([th[1:], V[1:]])
    for it in range(1, 10):
        def f(x):
            t = np.concatenate([[0.0], x[:2]]); v = np.concatenate([[1.0], x[2:]])
            a, b = mismatch(t, v); return np.concatenate([a, b])
        F = f(x)
        J = np.zeros((4, 4)); h = 1e-7
        for k in range(4):
            xp = x.copy(); xp[k] += h; J[:, k] = (f(xp) - F) / h
        x = x - np.linalg.solve(J, F)
        m = np.abs(f(x)).max() * base
        print(f"Newton iteration {it}: largest mismatch {m:.6f} MW or Mvar")
        if m < 1e-4:
            break
    print(f"AC solution: angles {np.round(np.degrees(x[:2]), 2)} deg, |V| {np.round(x[2:], 4)} pu at buses 2, 3")


# ============================================================ Figures
def style():
    sys.path.insert(0, str(REPO / "build" / "figures"))
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bookstyle import apply, save, COLORS, FULL
    apply()
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal"})   # avoids a light-weight fallback
    return plt, save, COLORS, FULL


def fig_hybrid_spectrum():
    plt, save, C, FULL = style()
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.set_xlim(0, 10); ax.set_ylim(0.1, 5.8); ax.axis("off")
    items = [("Physics-guided\nfeatures", "DC flows, PTDF\nterms as inputs", "Soft"),
             ("Physics-informed\nloss", "Equation residual\nadded to the loss", "Soft"),
             ("Residual\nlearning", "Network corrects\na physics model", "Close to the base\nmodel; not assured"),
             ("Constrained\narchitecture", "Topology or Kirchhoff\nbuilt into layers", "Hard\n(by design)"),
             ("Feasibility\nrepair layer", "Project output\nonto limits", "Hard\n(checked)")]
    for k, (title, sub, how) in enumerate(items):
        x = 0.15 + k * 1.97
        shade = [C["fill"], C["fill"], C["fill"], "#D9E1F2", "#D9E1F2"][k]
        ax.add_patch(FancyBboxPatch((x, 2.3), 1.75, 2.6, boxstyle="round,pad=0.03", fc=shade,
                                    ec=C["accent"] if k == 4 else C["dark"], lw=1.4 if k == 4 else 0.8))
        ax.text(x + 0.875, 4.35, title, ha="center", va="center", fontsize=7.5, weight="bold", color=C["dark"])
        ax.text(x + 0.875, 3.25, sub, ha="center", va="center", fontsize=6.5, color="#333333")
        ax.text(x + 0.875, 1.75, how, ha="center", va="center", fontsize=6.5, color=C["gray1"])
    ax.annotate("", xy=(9.85, 0.85), xytext=(0.15, 0.85),
                arrowprops=dict(arrowstyle="-|>", color=C["dark"], lw=1.2))
    ax.text(0.15, 0.35, "Physics nudges the model", fontsize=7, color=C["dark"], ha="left")
    ax.text(9.85, 0.35, "Physics bounds the output", fontsize=7, color=C["accent"], ha="right")
    ax.text(5.0, 5.5, "How constraint satisfaction is obtained", ha="center", fontsize=8, color=C["gray1"])
    ax.text(0.1, 1.75, "", fontsize=1)
    save(fig, "fig_15_01", chapter=15)


def fig_pinn_loss():
    plt, save, C, FULL = style()
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
    def box(x, y, w, h, text, ec, fc="#FFFFFF", bold=False, fs=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else None,
                color=C["dark"])
    box(0.1, 2.0, 1.3, 1.0, "time t", C["gray1"])
    box(1.9, 1.6, 1.9, 1.8, "Network\n" + r"$\hat\delta(t;\theta)$" + "\n(tanh layer)", C["dark"], "#D9E1F2", True)
    box(4.4, 1.6, 1.9, 1.8, "Exact time\nderivatives\n" + r"$\hat\delta'$, $\hat\delta''$", C["dark"])
    box(7.0, 3.6, 2.9, 1.1, "Data loss: " + r"$\hat\delta(t_i)-\delta_i$" + "\nat a few measured instants", C["mid"])
    box(7.0, 2.0, 2.9, 1.3, "Physics loss at many\ncollocation instants:\n" + r"$M\hat\delta''+D_d\hat\delta'+P_{max}\sin\hat\delta-P_m$", C["accent"])
    box(7.0, 0.3, 2.9, 1.1, "Initial-state loss:\n" + r"$\hat\delta(0)-\delta_0$, $\hat\delta'(0)$", C["gray1"])
    for (x0, y0, x1, y1) in [(1.4, 2.5, 1.9, 2.5), (3.8, 2.5, 4.4, 2.5), (6.3, 2.9, 7.0, 4.1), (6.3, 2.5, 7.0, 2.6), (6.3, 2.1, 7.0, 0.85)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=C["gray1"], lw=0.8))
    ax.text(2.85, 0.75, "Weights " + r"$\theta$" + " minimize the weighted\nsum of squares of all three terms",
            ha="center", fontsize=6.8, color=C["gray1"])
    save(fig, "fig_15_02", chapter=15)


def fig_swing(t, d_true, t_d, y_d, res, t_obs_end):
    plt, save, C, FULL = style()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.0, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax.axvspan(0, t_obs_end, color=C["fill"], zorder=0)
    ax.text(0.02, 21.5, "measured window", fontsize=6.5, color=C["gray1"])
    ax.plot(t, np.degrees(d_true), color=C["gray2"], lw=3.0, label="Reference (numerical integration)", linestyle="-")
    ax.plot(t, np.degrees(res["data-only"]["yhat"]), color=C["gray1"], lw=1.2, linestyle="--", label="Data-only network")
    ax.plot(t, np.degrees(res["physics-informed"]["yhat"]), color=C["accent"], lw=1.2, linestyle="-", label="Physics-informed network")
    ax.plot(t_d, np.degrees(y_d), "o", color=C["dark"], ms=4, label="Six noisy measurements", linestyle="none")
    ax.set_ylabel("Rotor angle (deg)")
    lo = np.degrees(d_true).min() - 3; hi = np.degrees(d_true).max() + 4
    ax.set_ylim(lo, hi)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax2.plot(t, np.degrees(np.abs(res["data-only"]["yhat"] - d_true)), color=C["gray1"], linestyle="--", lw=1.0, label="Data-only")
    ax2.plot(t, np.degrees(np.abs(res["physics-informed"]["yhat"] - d_true)), color=C["accent"], lw=1.0, label="Physics-informed")
    ax2.set_yscale("log"); ax2.set_ylabel("|Error| (deg)"); ax2.set_xlabel("Time after line trip (s)")
    ax2.set_ylim(1e-4, 1e2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig_15_03", chapter=15)


def fig_sweep(counts, sweep):
    plt, save, C, FULL = style()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for name, col, ls, mk in [("data-only", C["gray1"], "--", "s"), ("physics-informed", C["accent"], "-", "o")]:
        arr = np.array(sweep[name])
        med = np.median(arr, 1)
        ax.plot(counts, med, color=col, linestyle=ls, marker=mk, ms=4, label=name.capitalize() + " (median)")
        ax.fill_between(counts, arr.min(1), arr.max(1), color=col, alpha=0.15, lw=0)
    ax.set_yscale("log"); ax.set_xscale("log")
    ax.set_xticks(counts); ax.set_xticklabels([str(c) for c in counts]); ax.minorticks_off()
    ax.set_xlabel("Measurements in the first 0.5 s"); ax.set_ylabel("RMSE over 0-2 s (deg)")
    ax.legend(loc="center right")
    save(fig, "fig_15_04", chapter=15)


def fig_fail(fail):
    plt, save, C, FULL = style()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.7), sharey=True)
    panels = [(axes[0], [(2.0, 20, 201, LAM_IC)], "2 s window"),
              (axes[1], [(8.0, 20, 201, 1.0), (8.0, 40, 801, LAM_IC)], "8 s window")]
    for ax, keys, title in panels:
        _, net2, tt, dd = fail[keys[0]]
        ax.plot(tt, np.degrees(dd), color=C["gray2"], lw=3.0, label="Reference")
        for key, col, ls in zip(keys, [C["accent"], C["dark"]], ["-", "--"]):
            best, net2, tt, dd = fail[key]
            lab = f"Equal weights, {best[1]:.2f} deg" if key[3] == 1.0 else f"Initial state x100, {best[1]:.2f} deg"
            if key[1] == 40: lab = f"Wider net, x100, {best[1]:.2f} deg"
            ax.plot(tt, np.degrees(net2.forward(best[3], tt)[0]), color=col, linestyle=ls, lw=1.1, label=lab)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Time after line trip (s)")
        ax.legend(loc="lower right", fontsize=6)
    axes[0].set_ylabel("Rotor angle (deg)")
    save(fig, "fig_15_05", chapter=15)


def fig_opf(rows):
    plt, save, C, FULL = style()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    sets = ["in distribution", "load +20-30%", "line out"]
    meths = [("data-only", C["gray1"], ""), ("physics-penalty", C["mid"], "//"),
             ("penalty + unlabeled", C["dark"], ".."), ("data-only + repair", C["accent"], "")]
    x = np.arange(len(sets)); w = 0.2
    for k, (m, col, hatch) in enumerate(meths):
        vals = [next(r[2]["viol"] for r in rows if r[0] == s and r[1] == m) for s in sets]
        bars = ax.bar(x + (k - 1.5) * w, vals, w, color=col, hatch=hatch, edgecolor="white", lw=0.5, label=m.capitalize())
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=6.5, color=C["dark"])
    ax.set_xticks(x); ax.set_xticklabels(["In distribution", "Load +20-30%", f"Line L{OUTAGE + 1} out"])
    ax.set_ylabel("Test cases with a violation (%)"); ax.set_ylim(0, 110)
    ax.legend(loc="upper left", ncol=2)
    save(fig, "fig_15_06", chapter=15)


if __name__ == "__main__":
    t0 = time.perf_counter()
    if MAKE_FIGS:
        fig_hybrid_spectrum(); fig_pinn_loss()
    part_a(MAKE_FIGS)
    part_b(MAKE_FIGS)
    part_c()
    print(f"Done in {time.perf_counter() - t0:.0f} s")
