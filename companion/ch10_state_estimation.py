"""Companion code for Chapter 10, State estimation and security (Power Fundamentals).

Every number quoted in the chapter's worked examples is printed by this script, and every
figure in images/ch10/ is drawn by it. Run from the repository root:

    python3 companion/ch10_state_estimation.py            # numbers and figures
    python3 companion/ch10_state_estimation.py --no-figs  # numbers only

Requires NumPy, SciPy, Matplotlib and scikit-learn. All networks and data are synthetic and
defined in this file, so the results are reproducible (fixed random seeds).

Sections
  A. N-1 contingency screening with PTDF and LODF on a five-bus DC network
  B. Weighted least squares (WLS) DC state estimation on a three-bus network
  C. Bad data detection: chi-square test and largest normalized residual
  D. Observability: rank of the gain matrix for different meter sets
  E. PMU-based linear state estimation (one-shot, no iterations)
  F. False data injection (FDI): a stealthy attack a = H c passes the residual test
  G. Machine learning detection of FDI, and how an adaptive attacker defeats it
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
MAKE_FIGS = "--no-figs" not in sys.argv
BASE = 100.0  # MVA base

# ---------------------------------------------------------------------------------------------
# Shared DC network helpers
# ---------------------------------------------------------------------------------------------

def dc_matrices(nbus, lines):
    """Return incidence A (lines x buses), branch matrix Bf = diag(1/x) A, bus matrix B."""
    A = np.zeros((len(lines), nbus))
    b = np.zeros(len(lines))
    for k, (f, t, x) in enumerate(lines):
        A[k, f - 1], A[k, t - 1], b[k] = 1.0, -1.0, 1.0 / x
    Bf = np.diag(b) @ A
    return A, Bf, A.T @ Bf


def dc_flow(nbus, lines, p_pu, slack=1):
    """DC power flow. Returns angles (rad) and branch flows (pu)."""
    _, Bf, B = dc_matrices(nbus, lines)
    keep = [i for i in range(nbus) if i != slack - 1]
    th = np.zeros(nbus)
    th[keep] = np.linalg.solve(B[np.ix_(keep, keep)], p_pu[keep])
    return th, Bf @ th


def ptdf_matrix(nbus, lines, slack=1):
    """PTDF[l, i]: change in flow on line l per unit injected at bus i, withdrawn at the slack."""
    _, Bf, B = dc_matrices(nbus, lines)
    keep = [i for i in range(nbus) if i != slack - 1]
    X = np.zeros((nbus, nbus))
    X[np.ix_(keep, keep)] = np.linalg.inv(B[np.ix_(keep, keep)])
    return Bf @ X


def lodf_matrix(nbus, lines, slack=1):
    """LODF[l, k]: share of the pre-outage flow on line k that moves onto line l when k trips."""
    ptdf = ptdf_matrix(nbus, lines, slack)
    nl = len(lines)
    lodf = np.zeros((nl, nl))
    for k, (f, t, _) in enumerate(lines):
        ptdf_k = ptdf[:, f - 1] - ptdf[:, t - 1]          # flow on each line for a 1 pu f->t transfer
        denom = 1.0 - ptdf_k[k]
        lodf[:, k] = np.nan if abs(denom) < 1e-9 else ptdf_k / denom
        lodf[k, k] = -1.0
    return lodf

# ---------------------------------------------------------------------------------------------
# A. Contingency screening on a five-bus network
# ---------------------------------------------------------------------------------------------
NB5 = 5
LINES5 = [(1, 2, 0.06), (1, 3, 0.24), (2, 3, 0.18), (2, 4, 0.18), (2, 5, 0.12), (3, 4, 0.03), (4, 5, 0.24)]
NAMES5 = [f"{f}-{t}" for f, t, _ in LINES5]
RATE5 = np.array([120, 110, 60, 70, 80, 70, 65], dtype=float)   # MW thermal ratings
# Net injections in MW: bus 1 is the slack; bus 2 has 40 MW generation and 20 MW load.
P5_MW = np.array([0.0, 20.0, -45.0, -40.0, -60.0])
P5_MW[0] = -P5_MW[1:].sum()


def section_a():
    print("\n=== A. N-1 contingency screening (five-bus DC network) ===")
    p = P5_MW / BASE
    _, f0 = dc_flow(NB5, LINES5, p)
    f0_mw = f0 * BASE
    print("Slack generation (MW):", round(P5_MW[0], 1))
    for n, fl, r in zip(NAMES5, f0_mw, RATE5):
        print(f"  base flow {n}: {fl:7.2f} MW  rating {r:5.0f}  loading {100*abs(fl)/r:5.1f}%")
    ptdf = ptdf_matrix(NB5, LINES5)
    lodf = lodf_matrix(NB5, LINES5)
    print("PTDF (rows lines, cols buses 1..5), slack bus 1:")
    print(np.round(ptdf, 3))
    post = np.zeros((len(LINES5), len(LINES5)))   # post[l, k]: flow on l after outage of k (MW)
    max_err = 0.0
    for k in range(len(LINES5)):
        post[:, k] = f0_mw + lodf[:, k] * f0_mw[k]
        post[k, k] = 0.0
        # check against a full DC re-solve with line k removed
        lines_k = [ln for i, ln in enumerate(LINES5) if i != k]
        _, fk = dc_flow(NB5, lines_k, p)
        exact = np.insert(fk * BASE, k, 0.0)
        max_err = max(max_err, np.max(np.abs(exact - post[:, k])))
    print(f"Max |LODF estimate - full DC re-solve| over all N-1 cases: {max_err:.2e} MW")
    loading = 100 * np.abs(post) / RATE5[:, None]
    pi = ((post / RATE5[:, None]) ** 2).sum(axis=0)  # performance index, n = 1, unit weights
    order = np.argsort(-pi)
    print("Contingency ranking by performance index PI = sum (f/fmax)^2:")
    for k in order:
        worst = np.argmax(loading[:, k])
        viol = [NAMES5[l] for l in range(len(LINES5)) if loading[l, k] > 100]
        print(f"  outage {NAMES5[k]}: PI {pi[k]:5.2f}; worst {NAMES5[worst]} at {loading[worst, k]:6.1f}%;"
              f" overloads: {viol if viol else 'none'}")
    # Preventive redispatch for the worst violation: shift generation from bus 1 (slack) to bus 2.
    ptdf_shift = ptdf[:, 1] - ptdf[:, 0]                      # +1 pu at bus 2, -1 pu at bus 1
    shift = 0.0
    for l, k in zip(*np.where(loading > 100)):
        sens = ptdf_shift[l] + lodf[l, k] * ptdf_shift[k]    # post-contingency sensitivity of line l
        excess = abs(post[l, k]) - RATE5[l]
        need = -np.sign(post[l, k]) * excess / sens
        print(f"Violation: outage {NAMES5[k]} loads {NAMES5[l]} to {post[l, k]:.2f} MW (rating {RATE5[l]:.0f});"
              f" sensitivity to a bus1->bus2 shift {sens:.3f} MW/MW; shift needed {need:.1f} MW")
        shift = max(shift, need)
    print(f"  Preventive redispatch: move at least {shift:.1f} MW from bus 1 to bus 2")
    for s_mw in (shift, shift + 5.0):
        p2 = P5_MW.copy(); p2[1] += s_mw; p2[0] -= s_mw
        _, f_new = dc_flow(NB5, LINES5, p2 / BASE)
        f_new_mw = f_new * BASE
        post2 = f_new_mw[:, None] + lodf * f_new_mw[None, :]
        for kk in range(len(LINES5)):
            post2[kk, kk] = 0.0
        load2 = 100 * np.abs(post2) / RATE5[:, None]
        print(f"  Shift {s_mw:.0f} MW: max post-contingency loading {load2.max():.1f}%;"
              f" max base loading {100*np.max(np.abs(f_new_mw)/RATE5):.1f}%")
    return dict(f0=f0_mw, post=post, loading=loading, pi=pi, order=order, shift=shift, load2=load2)

# ---------------------------------------------------------------------------------------------
# B. WLS DC state estimation on a three-bus network
# ---------------------------------------------------------------------------------------------
NB3 = 3
LINES3 = [(1, 2, 0.10), (1, 3, 0.25), (2, 3, 0.20)]
# True operating point (unknown to the estimator): injections in MW, bus 3 is the reference.
P3_TRUE_MW = np.array([60.0, 40.0, -100.0])
# Meter list: (kind, element, sigma MW). Flow meters at the from-end; injection meters at buses.
METERS3 = [("flow", 0, 1.0), ("flow", 1, 1.0), ("flow", 2, 1.0), ("inj", 0, 2.0), ("inj", 1, 2.0)]
METER_NAMES3 = ["P12", "P13", "P23", "P1", "P2"]
# Fixed meter errors (MW), small and random-looking, so readers can reproduce the example by hand.
ERR3 = np.array([0.9, -1.1, 0.6, -1.5, 1.8])


def h_matrix_dc(nbus, lines, meters, ref):
    """Rows of H (pu flow or injection per rad) for the given meters, reference column removed."""
    _, Bf, B = dc_matrices(nbus, lines)
    rows = [Bf[e] if kind == "flow" else B[e] for kind, e, _ in meters]
    H = np.array(rows)
    return np.delete(H, ref - 1, axis=1)


def wls(H, z, sig):
    """Weighted least squares: returns estimate, residuals, J, gain matrix, residual covariance."""
    W = np.diag(1.0 / sig ** 2)
    G = H.T @ W @ H
    x = np.linalg.solve(G, H.T @ W @ z)
    r = z - H @ x
    J = float(r @ W @ r)
    R = np.diag(sig ** 2)
    Omega = R - H @ np.linalg.solve(G, H.T)   # residual covariance
    return x, r, J, G, Omega


def section_b():
    print("\n=== B. WLS DC state estimation (three-bus network, bus 3 reference) ===")
    th, f = dc_flow(NB3, LINES3, P3_TRUE_MW / BASE, slack=3)
    true_vals = np.array([f[0], f[1], f[2], P3_TRUE_MW[0] / BASE, P3_TRUE_MW[1] / BASE]) * BASE
    z_mw = true_vals + ERR3
    print("True angles (deg):", np.round(np.degrees(th), 3))
    for n, t, z in zip(METER_NAMES3, true_vals, z_mw):
        print(f"  {n}: true {t:7.2f} MW, measured {z:7.2f} MW")
    # Three flow meters only: solving any two exactly gives different answers.
    H3 = h_matrix_dc(NB3, LINES3, METERS3[:3], ref=3)
    zf = z_mw[:3] / BASE
    print("Exact solves with two of the three flow meters (predicted third meter, MW):")
    pairs = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
    for i, j, k in pairs:
        x = np.linalg.solve(H3[[i, j]], zf[[i, j]])
        pred = (H3[k] @ x) * BASE
        print(f"  use {METER_NAMES3[i]},{METER_NAMES3[j]}: predicts {METER_NAMES3[k]} = {pred:7.2f} MW"
              f" vs measured {z_mw[k]:7.2f}")
    sig3 = np.array([m[2] for m in METERS3[:3]]) / BASE
    x, r, J, G, _ = wls(H3, zf, sig3)
    print("WLS with three flow meters: theta1, theta2 (deg) =", np.round(np.degrees(x), 3))
    est = H3 @ x * BASE
    for n, zz, e in zip(METER_NAMES3[:3], z_mw[:3], est):
        print(f"  {n}: measured {zz:7.2f}, estimated {e:7.2f}, residual {zz - e:6.2f} MW")
    print(f"  J(x) = {J:.3f}")
    # Five meters
    H5 = h_matrix_dc(NB3, LINES3, METERS3, ref=3)
    sig5 = np.array([m[2] for m in METERS3]) / BASE
    x5, r5, J5, G5, _ = wls(H5, z_mw / BASE, sig5)
    est5 = H5 @ x5 * BASE
    print("WLS with five meters: theta (deg) =", np.round(np.degrees(x5), 3), f"J = {J5:.3f}")
    err_true = np.abs(est5 - true_vals)
    print("  Estimated values (MW):", np.round(est5, 2))
    print(f"  Mean |error| vs truth: estimate {err_true.mean():.2f} MW; raw meters {np.abs(ERR3).mean():.2f} MW")
    # Expected mean |error| over many random draws (Gaussian errors): E|e| = sqrt(2/pi) * sd
    cov_est = H5 @ np.linalg.inv(H5.T @ np.diag(1 / sig5 ** 2) @ H5) @ H5.T
    exp_est = np.sqrt(2 / np.pi) * np.sqrt(np.diag(cov_est)).mean() * BASE
    exp_raw = np.sqrt(2 / np.pi) * sig5.mean() * BASE
    print(f"  Expected mean |error| over many draws: estimate {exp_est:.2f} MW; raw meters {exp_raw:.2f} MW;"
          f" reduction {100*(1-exp_est/exp_raw):.0f}% (this draw: {100*(1-err_true.mean()/np.abs(ERR3).mean()):.0f}%)")
    return dict(true=true_vals, z=z_mw, est3=est, est5=est5, x5=x5)

# ---------------------------------------------------------------------------------------------
# C. Bad data detection
# ---------------------------------------------------------------------------------------------

def bad_data_tests(H, z, sig, names, alpha=0.01, label=""):
    x, r, J, G, Om = wls(H, z, sig)
    m, n = H.shape
    thr = stats.chi2.ppf(1 - alpha, m - n)
    rn = np.abs(r) / np.sqrt(np.clip(np.diag(Om), 1e-18, None))
    print(f"  {label}: m={m}, n={n}, dof={m-n}, J={J:.2f}, chi2 threshold (99%)={thr:.2f},"
          f" {'BAD DATA SUSPECTED' if J > thr else 'pass'}")
    print("   normalized residuals:", ", ".join(f"{nm} {v:.2f}" for nm, v in zip(names, rn)))
    return x, J, thr, rn


def section_c():
    print("\n=== C. Bad data detection (three-bus network) ===")
    th, f = dc_flow(NB3, LINES3, P3_TRUE_MW / BASE, slack=3)
    true_vals = np.array([f[0], f[1], f[2], P3_TRUE_MW[0] / BASE, P3_TRUE_MW[1] / BASE]) * BASE
    gross = np.zeros(5); gross[1] = 20.0      # a 20 MW gross error on meter P13
    z_bad = true_vals + ERR3 + gross
    sig = np.array([m[2] for m in METERS3]) / BASE
    H5 = h_matrix_dc(NB3, LINES3, METERS3, ref=3)
    H3 = H5[:3]
    print("Clean data:")
    _, J_clean, _, _ = bad_data_tests(H5, (true_vals + ERR3) / BASE, sig, METER_NAMES3, label="five meters, clean")
    print("Meter P13 carries a +20 MW gross error:")
    _, J3, thr3, rn3 = bad_data_tests(H3, z_bad[:3] / BASE, sig[:3], METER_NAMES3[:3],
                                      label="three flow meters")
    print("   -> redundancy of one: every normalized residual is equal, so the bad meter cannot be named.")
    x5, J5, thr5, rn5 = bad_data_tests(H5, z_bad / BASE, sig, METER_NAMES3, label="five meters")
    worst = int(np.argmax(rn5))
    print(f"   -> largest normalized residual: {METER_NAMES3[worst]} ({rn5[worst]:.2f} > 3.0)")
    keep = [i for i in range(5) if i != worst]
    x_fix, J_fix, thr_fix, rn_fix = bad_data_tests(H5[keep], z_bad[keep] / BASE, sig[keep],
                                                   [METER_NAMES3[i] for i in keep],
                                                   label=f"after removing {METER_NAMES3[worst]}")
    est_bad = H5 @ x5 * BASE
    est_fix = H5 @ x_fix * BASE
    print("  Estimated P13 with bad meter kept: %.2f MW; after removal: %.2f MW; truth %.2f MW"
          % (est_bad[1], est_fix[1], true_vals[1]))
    return dict(J_clean=J_clean, J3=J3, thr3=thr3, rn3=rn3, J5=J5, thr5=thr5, rn5=rn5, J_fix=J_fix, thr_fix=thr_fix,
                rn_fix=rn_fix, keep=keep)

# ---------------------------------------------------------------------------------------------
# D. Observability
# ---------------------------------------------------------------------------------------------

def section_d():
    print("\n=== D. Observability (three-bus network, two unknown angles) ===")
    sets = {
        "P12 only": [0],
        "P12, P13": [0, 1],
        "P1, P2": [3, 4],
        "P12, P1": [0, 3],
        "all five": [0, 1, 2, 3, 4],
    }
    out = {}
    for label, idx in sets.items():
        H = h_matrix_dc(NB3, LINES3, [METERS3[i] for i in idx], ref=3)
        G = H.T @ H
        rank = np.linalg.matrix_rank(G)
        out[label] = (len(idx), rank)
        print(f"  {label:10s}: meters {len(idx)}, rank(G) {rank} of 2 ->"
              f" {'observable' if rank == 2 else 'NOT observable'}")
    return out

# ---------------------------------------------------------------------------------------------
# E. PMU linear state estimation (AC, rectangular coordinates)
# ---------------------------------------------------------------------------------------------

def section_e():
    print("\n=== E. PMU-based linear state estimation (three-bus AC network) ===")
    rng = np.random.default_rng(7)
    zser = {(0, 1): 0.02 + 0.10j, (0, 2): 0.05 + 0.25j, (1, 2): 0.04 + 0.20j}
    V_true = np.array([1.02 * np.exp(1j * 0.0), 1.00 * np.exp(-1j * np.radians(3.5)),
                       0.98 * np.exp(-1j * np.radians(7.2))])
    # PMUs at buses 1 and 2: voltage phasors there plus current phasors on every line leaving them.
    rows, z, sig = [], [], []
    for b in (0, 1):
        row = np.zeros(3, complex); row[b] = 1.0
        rows.append(row); z.append(V_true[b]); sig.append(0.002)
    for (i, j), zz in zser.items():
        y = 1 / zz
        for a, c in ((i, j), (j, i)):
            if a in (0, 1):
                row = np.zeros(3, complex); row[a] = y; row[c] = -y
                rows.append(row); z.append(y * (V_true[a] - V_true[c])); sig.append(0.005)
    H = np.array(rows); z = np.array(z); sig = np.array(sig)
    noise = (rng.normal(0, 1, len(z)) + 1j * rng.normal(0, 1, len(z))) * sig / np.sqrt(2)
    zm = z + noise
    W = np.diag(1 / sig ** 2)
    x = np.linalg.solve(H.conj().T @ W @ H, H.conj().T @ W @ zm)   # one linear solve, no iterations
    print(f"  measurements: {len(z)} complex (2 voltage, {len(z)-2} current); states: 3 complex voltages")
    for k in range(3):
        print(f"  bus {k+1}: true {abs(V_true[k]):.4f} pu at {np.degrees(np.angle(V_true[k])):7.3f} deg;"
              f" estimate {abs(x[k]):.4f} pu at {np.degrees(np.angle(x[k])):7.3f} deg")
    err_mag = np.max(np.abs(np.abs(x) - np.abs(V_true)))
    err_ang = np.max(np.abs(np.degrees(np.angle(x) - np.angle(V_true))))
    print(f"  max error: {err_mag:.4f} pu magnitude, {err_ang:.3f} deg angle (bus 3 has no PMU)")
    return dict(err_mag=err_mag, err_ang=err_ang)

# ---------------------------------------------------------------------------------------------
# F. False data injection against DC state estimation (five-bus network)
# ---------------------------------------------------------------------------------------------
# Full meter set on the five-bus network: all seven line flows and the four non-slack injections,
# plus the slack injection. Sigma 1 MW for flows, 2 MW for injections.
METERS5 = [("flow", k, 1.0) for k in range(7)] + [("inj", b, 2.0) for b in range(5)]
METER_NAMES5 = [f"P{f}{t}" for f, t, _ in LINES5] + [f"P{b+1}" for b in range(5)]
TARGET = 4   # line 2-5


def meters5_values(p_mw):
    th, f = dc_flow(NB5, LINES5, p_mw / BASE)
    _, _, B = dc_matrices(NB5, LINES5)
    return np.concatenate([f, B @ th]) * BASE, th


def section_f():
    print("\n=== F. False data injection (five-bus network) ===")
    rng = np.random.default_rng(10)
    H = h_matrix_dc(NB5, LINES5, METERS5, ref=1)          # 12 meters x 4 states (bus 1 reference)
    sig = np.array([m[2] for m in METERS5]) / BASE
    true_mw, th = meters5_values(P5_MW)
    noise = rng.normal(0, 1, len(sig)) * sig * BASE
    z = (true_mw + noise) / BASE
    x0, r0, J0, _, Om = wls(H, z, sig)
    m, n = H.shape
    thr = stats.chi2.ppf(0.99, m - n)
    print(f"  meters m={m}, states n={n}; chi2 threshold (99%, dof {m-n}) = {thr:.2f}")
    print(f"  clean: J = {J0:.2f}; estimated flow on 2-5 = {(H[TARGET] @ x0)*BASE:.2f} MW"
          f" (true {true_mw[TARGET]:.2f})")
    # Attacker shifts the estimated angle of bus 5 so the perceived flow on line 2-5 falls by 20 MW.
    c = np.zeros(n)
    c[3] = 20.0 / BASE / (1 / LINES5[TARGET][2])           # d(theta5) raising theta5 reduces P25
    a = H @ c
    touched = [METER_NAMES5[i] for i in range(m) if abs(a[i]) > 1e-9]
    xa, ra, Ja, _, Om_a = wls(H, z + a, sig)
    rn_a = np.abs(ra) / np.sqrt(np.diag(Om_a))
    print(f"  stealth attack a = H c alters {len(touched)} meters: {touched}")
    print("   changes (MW):", ", ".join(f"{METER_NAMES5[i]} {a[i]*BASE:+.2f}" for i in range(m) if abs(a[i]) > 1e-9))
    print(f"  attacked: J = {Ja:.2f} (unchanged), max normalized residual {rn_a.max():.2f};"
          f" perceived flow on 2-5 = {(H[TARGET] @ xa)*BASE:.2f} MW")
    # Same meters, same sizes, but signs scrambled: not consistent with the physics
    a_rand = a.copy()
    idx = [i for i in range(m) if abs(a[i]) > 1e-9]
    a_rand[idx[0]] *= -1
    xr, rr, Jr, _, Om_r = wls(H, z + a_rand, sig)
    rn_r = np.abs(rr) / np.sqrt(np.diag(Om_r))
    print(f"  clumsy attack (one sign flipped): J = {Jr:.2f} -> {'detected' if Jr > thr else 'missed'};"
          f" largest normalized residual {METER_NAMES5[int(np.argmax(rn_r))]} {rn_r.max():.2f}")
    # Operator's reaction: thinks 2-5 has 20 MW more headroom than it really has.
    rating = RATE5[TARGET]
    print(f"  true 2-5 loading {100*true_mw[TARGET]/rating:.1f}%; perceived {100*(H[TARGET]@xa)*BASE/rating:.1f}%")
    return dict(J0=J0, Ja=Ja, Jr=Jr, thr=thr, n_touched=len(touched), touched=touched,
                perceived=(H[TARGET] @ xa) * BASE, true=true_mw[TARGET])

# ---------------------------------------------------------------------------------------------
# G. Machine learning detection of FDI and adaptive attackers
# ---------------------------------------------------------------------------------------------

def simulate_snapshots(n, rng):
    """Load snapshots: a daily shape times bus-level noise. Returns MW injections (n x 5)."""
    hours = rng.uniform(0, 24, n)
    shape = 0.75 + 0.25 * np.sin((hours - 9) / 24 * 2 * np.pi)       # 0.5 to 1.0 of peak
    base_load = np.array([0, 20, 45, 40, 60.0])
    gen2 = 40.0 * (0.8 + 0.4 * rng.uniform(size=n))
    loads = shape[:, None] * base_load[None, :] * (1 + rng.normal(0, 0.05, (n, 5)))
    p = -loads
    p[:, 1] += gen2
    p[:, 0] = -p[:, 1:].sum(axis=1)
    return p


def section_g():
    print("\n=== G. Machine learning detection of FDI ===")
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, roc_curve

    rng = np.random.default_rng(42)
    H = h_matrix_dc(NB5, LINES5, METERS5, ref=1)
    sig = np.array([m[2] for m in METERS5]) / BASE
    m, n = H.shape
    thr = stats.chi2.ppf(0.99, m - n)

    def measure(p_mw):
        vals = np.array([meters5_values(p)[0] for p in p_mw]) / BASE
        return vals + rng.normal(0, 1, vals.shape) * sig

    def naive_attacks(k):
        """Random stealthy attacks: random state shift on 1-2 buses, 5 to 25 MW equivalent."""
        a = np.zeros((k, m))
        for i in range(k):
            c = np.zeros(n)
            buses = rng.choice(n, size=rng.integers(1, 3), replace=False)
            c[buses] = rng.uniform(0.05, 0.25, len(buses)) * rng.choice([-1, 1], len(buses)) * 0.1
            a[i] = H @ c
        return a

    def adaptive_attacks(k):
        """Attacks shaped like a normal load change that lowers the perceived flow on line 2-5."""
        a = np.zeros((k, m))
        i = 0
        _, _, B = dc_matrices(NB5, LINES5)
        Br = B[1:, 1:]
        while i < k:
            p1 = simulate_snapshots(2, rng)
            dp = (p1[0] - p1[1]) / BASE                      # difference of two plausible states
            c = np.linalg.solve(Br, dp[1:]) * 0.5
            a_i = H @ c
            if a_i[TARGET] < -0.03:                          # keep only those that hide >3 MW on 2-5
                a[i] = a_i
                i += 1
        return a

    N = 4000
    p_train = simulate_snapshots(N, rng)
    z_train = measure(p_train)
    y_train = np.zeros(N, int)
    att = rng.uniform(size=N) < 0.5
    z_train[att] += naive_attacks(att.sum())
    y_train[att] = 1
    # Features: the raw measurement vector in MW
    clf = GradientBoostingClassifier(random_state=0).fit(z_train * BASE, y_train)

    def evaluate(attack_fn, label):
        Nt = 2000
        p_t = simulate_snapshots(Nt, rng)
        z_t = measure(p_t)
        y_t = np.zeros(Nt, int)
        at = rng.uniform(size=Nt) < 0.5
        z_t[at] += attack_fn(at.sum())
        y_t[at] = 1
        score = clf.predict_proba(z_t * BASE)[:, 1]
        pred = score > 0.5
        auc = roc_auc_score(y_t, score)
        det = pred[y_t == 1].mean()
        fa = pred[y_t == 0].mean()
        # residual (chi-square) test on the same data
        Jvals = []
        for zz in z_t:
            Jvals.append(wls(H, zz, sig)[2])
        Jvals = np.array(Jvals)
        chi_det = (Jvals[y_t == 1] > thr).mean()
        chi_fa = (Jvals[y_t == 0] > thr).mean()
        print(f"  {label}: ML detection {100*det:.1f}%, ML false alarms {100*fa:.1f}%, AUC {auc:.3f};"
              f" chi-square detection {100*chi_det:.1f}%, false alarms {100*chi_fa:.1f}%")
        fpr, tpr, _ = roc_curve(y_t, score)
        return dict(det=det, fa=fa, auc=auc, chi_det=chi_det, chi_fa=chi_fa, fpr=fpr, tpr=tpr)

    res_naive = evaluate(naive_attacks, "naive stealthy attacks (same family as training)")
    norm_naive = np.linalg.norm(naive_attacks(2000), axis=1).mean() * BASE
    norm_adapt = np.linalg.norm(adaptive_attacks(2000), axis=1).mean() * BASE
    scale = norm_adapt / norm_naive
    print(f"  mean attack vector norm: naive {norm_naive:.0f} MW, adaptive {norm_adapt:.0f} MW (scale {scale:.2f})")
    res_small = evaluate(lambda k: naive_attacks(k) * scale,
                         "naive family scaled to the adaptive size (size-matched control)")
    res_adapt = evaluate(adaptive_attacks, "adaptive attacks shaped like load changes")
    # Mean perceived reduction on 2-5 for adaptive attacks
    a_ad = adaptive_attacks(500)
    print(f"  adaptive attacks hide on average {-a_ad[:, TARGET].mean()*BASE:.1f} MW on line 2-5")
    return dict(naive=res_naive, small=res_small, adapt=res_adapt, thr=thr)

# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

def figures(A, B, C, F, G):
    sys.path.insert(0, str(REPO / "build" / "figures"))
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from bookstyle import apply, save, COLORS, FULL

    apply()
    import matplotlib as mpl
    # The installed Source Sans 3 is a variable font that Matplotlib renders at ExtraLight weight;
    # use the style guide's fallback face so labels stay legible at print size.
    mpl.rcParams["font.family"] = "DejaVu Sans"
    mpl.rcParams["font.weight"] = "normal"
    D, AC, MID, G1, G2, FILL = (COLORS[k] for k in ("dark", "accent", "mid", "gray1", "gray2", "fill"))

    # Figure 10.2: EMS pipeline
    fig, ax = plt.subplots(figsize=(6.0, 1.9))
    ax.set_xlim(0, 100); ax.set_ylim(3.5, 30.5); ax.axis("off")
    boxes = [("SCADA and\nPMU\ntelemetry", "seconds"), ("Topology\nprocessor", "on change"),
             ("State\nestimator\n+ bad data", "1 to 5 min"), ("Contingency\nanalysis", "1 to 5 min"),
             ("Security-\nconstrained\ndispatch", "5 min"), ("AGC to\ngenerators", "seconds")]
    w, h, y = 14.0, 15, 9
    xs = [1 + i * 16.6 for i in range(len(boxes))]
    for i, ((lab, cad), x) in enumerate(zip(boxes, xs)):
        ec = AC if i == 2 else D
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=FILL, ec=ec, lw=1.4 if i == 2 else 0.9))
        ax.text(x + w / 2, y + h / 2, lab, ha="center", va="center", fontsize=6.8, color=D)
        ax.text(x + w / 2, y - 3.2, cad, ha="center", va="center", fontsize=6.5, color=G1)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.4, y + h / 2), xytext=(x + w + 0.4, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=D, lw=1.0))
    ax.text(50, 28, "Typical cadence under each stage; the state estimate is the base case for every stage to its right",
            ha="center", fontsize=6.5, color=G1)
    save(fig, "fig_10_02", chapter=10)

    # Figure 10.1: N-1 loading heat map
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    L = A["loading"].copy()
    for k in range(L.shape[1]):
        L[k, k] = np.nan
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("bk", ["#FFFFFF", "#9DB1D6", D])
    im = ax.imshow(np.minimum(L, 100), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for l in range(L.shape[0]):
        for k in range(L.shape[1]):
            if np.isnan(L[l, k]):
                ax.text(k, l, "out", ha="center", va="center", fontsize=6.5, color=G1)
                continue
            over = L[l, k] > 100
            ax.text(k, l, f"{L[l, k]:.0f}%" if over else f"{L[l, k]:.0f}", ha="center", va="center",
                    fontsize=7, color="white" if L[l, k] > 60 else D,
                    fontweight="bold" if over else "normal")
            if over:
                ax.add_patch(plt.Rectangle((k - 0.46, l - 0.46), 0.92, 0.92, fill=False, ec=AC, lw=2.0))
    ax.set_xticks(range(7)); ax.set_xticklabels(NAMES5)
    ax.set_yticks(range(7)); ax.set_yticklabels(NAMES5)
    ax.set_xlabel("Line taken out (contingency)"); ax.set_ylabel("Monitored line")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("Post-contingency loading (% of rating)", fontsize=7)
    save(fig, "fig_10_01", chapter=10)

    # Figure 10.3: WLS three-bus: measured vs estimated vs true
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    xpos = np.arange(5)
    wbar = 0.26
    ax.bar(xpos - wbar, B["z"], wbar, color=G2, edgecolor=G1, label="Measured")
    ax.bar(xpos, B["est5"], wbar, color=D, label="WLS estimate")
    ax.bar(xpos + wbar, B["true"], wbar, color="white", edgecolor=D, hatch="///", label="True (unknown)")
    ax.set_xticks(xpos); ax.set_xticklabels(METER_NAMES3)
    ax.set_ylabel("MW"); ax.axhline(0, color=G1, lw=0.6)
    ax.set_ylim(0, 72)
    ax.legend(ncol=3, loc="upper left")
    save(fig, "fig_10_03", chapter=10)

    # Figure 10.4: chi-square threshold and normalized residuals
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.7))
    labs = ["Clean data", "P13 has a\n+20 MW error", "After removing\nP13"]
    Js = [C["J_clean"], C["J5"], C["J_fix"]]
    thrs = [C["thr5"], C["thr5"], C["thr_fix"]]
    a1.bar(labs, Js, color=[G2, AC, MID], width=0.55)
    for i, (j, t) in enumerate(zip(Js, thrs)):
        a1.plot([i - 0.38, i + 0.38], [t, t], color=G1, ls="--", lw=1.0)
        a1.text(i, j * 1.15, f"J = {j:.1f}", ha="center", fontsize=6.8, color=D)
    a1.text(-0.4, 400, "Dashed: 99% threshold for each case", fontsize=6.5, color=G1, ha="left")
    a1.set_yscale("log"); a1.set_ylim(1, 600)
    a1.set_ylabel("J(x), log scale"); a1.set_title("Detection: chi-square test")
    cols = [AC if v == C["rn5"].max() else D for v in C["rn5"]]
    a2.bar(METER_NAMES3, C["rn5"], color=cols)
    a2.axhline(3.0, color=G1, ls="--", lw=0.9)
    a2.text(4.4, 3.2, "3.0", fontsize=6.5, color=G1, ha="right")
    a2.set_ylabel("Normalized residual"); a2.set_title("Identification")
    save(fig, "fig_10_04", chapter=10)

    # Figure 10.5: FDI: J for clean, stealth, clumsy
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    labs = ["Clean", "Stealthy\na = Hc", "Clumsy\n(one sign\nflipped)"]
    vals = [F["J0"], F["Ja"], F["Jr"]]
    a1.bar(labs, vals, color=[G2, AC, D], width=0.55)
    a1.axhline(F["thr"], color=G1, ls="--", lw=0.9)
    a1.text(-0.4, F["thr"] * 1.25, f"99% threshold {F['thr']:.1f}", fontsize=6.5, color=G1, ha="left")
    for i, v in enumerate(vals):
        a1.text(i, v * 1.2, f"{v:.1f}", ha="center", fontsize=7, color=D)
    a1.set_yscale("log"); a1.set_ylim(1, 3000)
    a1.set_ylabel("J(x), log scale"); a1.set_title("What the residual test sees")
    a2.bar(["True flow", "Operator sees"], [F["true"], F["perceived"]], color=[D, AC])
    a2.axhline(RATE5[TARGET], color=G1, ls="--", lw=0.9)
    a2.text(1.45, RATE5[TARGET] + 1.5, f"rating {RATE5[TARGET]:.0f} MW", fontsize=6.5, color=G1, ha="right")
    for i, v in enumerate([F["true"], F["perceived"]]):
        a2.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=7, color=D)
    a2.set_ylabel("Flow on line 2-5 (MW)"); a2.set_title("What the operator sees")
    a2.set_ylim(0, 95)
    save(fig, "fig_10_05", chapter=10)

    # Figure 10.7: ROC curves
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(G["naive"]["fpr"], G["naive"]["tpr"], color=D, label=f"Attacks like training (AUC {G['naive']['auc']:.2f})")
    ax.plot(G["small"]["fpr"], G["small"]["tpr"], color=MID, ls=":",
            label=f"Same family, size-matched (AUC {G['small']['auc']:.2f})")
    ax.plot(G["adapt"]["fpr"], G["adapt"]["tpr"], color=AC, ls="--",
            label=f"Adaptive attacks (AUC {G['adapt']['auc']:.2f})")
    ax.plot([0, 1], [0, 1], color=G2, lw=0.8, ls="-")
    ax.set_xlabel("False alarm rate"); ax.set_ylabel("Detection rate")
    ax.legend(loc="lower right")
    save(fig, "fig_10_07", chapter=10)

    # Figure 10.6: zones and conduits
    fig, ax = plt.subplots(figsize=(6.0, 2.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
    labels = ["Corporate IT\n(email, ERP)", "Operations DMZ\n(historian copy,\npatch server)",
              "Control-center\ncore (SCADA,\nEMS, estimator)", "Substations\nand plants\n(RTUs, IEDs, PMUs)"]
    bw, gap = 18.5, 7.5
    xs = [1 + i * (bw + gap) for i in range(4)]
    for i, (lab, x) in enumerate(zip(labels, xs)):
        ec = AC if i == 2 else D
        ax.add_patch(FancyBboxPatch((x, 8), bw, 17, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc=FILL, ec=ec, lw=1.4 if i == 2 else 0.9))
        ax.text(x + bw / 2, 16.5, lab, ha="center", va="center", fontsize=6.8, color=D)
    conduits = ["one-way or\nbrokered", "firewall and\nmonitoring", "IEC 62351\nsecured links"]
    for i, lab in enumerate(conduits):
        x0, x1 = xs[i] + bw, xs[i + 1]
        style = "<|-" if i == 0 else "<|-|>"     # first conduit: one-way, from the DMZ out to IT
        ax.annotate("", xy=(x1 - 0.4, 16.5), xytext=(x0 + 0.4, 16.5),
                    arrowprops=dict(arrowstyle=style, color=G1, lw=1.0))
        ax.text((x0 + x1) / 2, 31, lab, ha="center", va="center", fontsize=6.2, color=G1)
    ax.text(50, 3, "Zones group assets; conduits are the only permitted paths between them (IEC 62443)",
            ha="center", fontsize=6.8, color=D, style="italic")
    save(fig, "fig_10_06", chapter=10)
    print("\nFigures written to images/ch10/")


if __name__ == "__main__":
    A = section_a()
    B = section_b()
    C = section_c()
    section_d()
    section_e()
    F = section_f()
    G = section_g()
    if MAKE_FIGS:
        figures(A, B, C, F, G)
