"""Chapter 6 companion: dispatch and unit commitment.

Every number quoted in Chapter 6, *Dispatch and unit commitment*, comes from this script.
All unit data are synthetic (made up for teaching); they are not any real plant's data.

Run:   python3 companion/ch06_dispatch_uc.py            (all sections, about 2-4 minutes)
       python3 companion/ch06_dispatch_uc.py --quick    (skips the machine learning study)
Needs: numpy, scipy, matplotlib, scikit-learn, pulp, highspy
       pip install --break-system-packages pulp highspy scikit-learn

Sections
  1  Heat-rate curves and incremental cost of three thermal units      (Figure 6.1)
  2  Economic dispatch by lambda iteration (bisection)                 (Figure 6.2, Table 6.2)
  3  Economic dispatch with losses and penalty factors                 (Table 6.3)
  4  Economic dispatch as a linear program (piecewise-linear costs)
  5  Unit commitment on a six-unit, 24-hour system:
     priority list, dynamic programming, Lagrangian relaxation, MILP    (Figures 6.3, 6.5, Table 6.6)
  6  Branch and bound on a one-hour commitment problem                  (Figure 6.4)
  7  Machine-learning-assisted unit commitment with a repair step        (Figure 6.6, Table 6.7)
  8  Hydro-thermal coordination with an energy budget
"""
import itertools
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pulp
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build" / "figures"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from bookstyle import apply, save, COLORS, FULL  # noqa: E402

apply()
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import warnings  # noqa: E402
# scikit-learn 1.10 deprecates LogisticRegression(C=...); the old spelling still runs on every supported version.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
CH = 6
QUICK = "--quick" in sys.argv
SOLVER = pulp.HiGHS(msg=False, threads=1)  # one thread: avoids a ~0.7 s thread start-up per solve
SOLVER_WARM = pulp.HiGHS(msg=False, threads=1, warmStart=True)


def hdr(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


# ---------------------------------------------------------------------------
# 1. Heat-rate curves and cost curves
# ---------------------------------------------------------------------------
hdr("1. Heat rate and incremental cost")
# Input-output curve H(P) = h0 + h1 P + h2 P^2  [GJ/h], P in MW; fuel price in $/GJ.
UNITS3 = {
    "G1 coal 600 MW": dict(h=(520.0, 8.2, 0.0008), fuel=2.5, pmin=240.0, pmax=600.0),
    "G2 coal 400 MW": dict(h=(400.0, 8.6, 0.0012), fuel=2.5, pmin=160.0, pmax=400.0),
    "G3 gas 200 MW": dict(h=(160.0, 6.4, 0.0020), fuel=8.0, pmin=60.0, pmax=200.0),
}
names3 = list(UNITS3)
a = np.array([UNITS3[n]["fuel"] * UNITS3[n]["h"][0] for n in names3])
b = np.array([UNITS3[n]["fuel"] * UNITS3[n]["h"][1] for n in names3])
c = np.array([UNITS3[n]["fuel"] * UNITS3[n]["h"][2] for n in names3])
pmin3 = np.array([UNITS3[n]["pmin"] for n in names3])
pmax3 = np.array([UNITS3[n]["pmax"] for n in names3])
for i, n in enumerate(names3):
    h0, h1, h2 = UNITS3[n]["h"]
    hr = lambda p: (h0 + h1 * p + h2 * p * p) / p  # GJ/MWh
    print(f"{n}: cost = {a[i]:.0f} + {b[i]:.2f} P + {c[i]:.4f} P^2 $/h; "
          f"heat rate {hr(pmin3[i]):.2f} GJ/MWh at Pmin, {hr(pmax3[i]):.2f} at Pmax "
          f"(efficiency {3.6 / hr(pmin3[i]) * 100:.1f}% -> {3.6 / hr(pmax3[i]) * 100:.1f}%); "
          f"incremental cost {b[i] + 2 * c[i] * pmin3[i]:.2f} -> {b[i] + 2 * c[i] * pmax3[i]:.2f} $/MWh")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FULL)
styles = [(COLORS["dark"], "-"), (COLORS["mid"], "--"), (COLORS["accent"], ":")]
for i, n in enumerate(names3):
    h0, h1, h2 = UNITS3[n]["h"]
    p = np.linspace(pmin3[i], pmax3[i], 100)
    ax1.plot(p, (h0 + h1 * p + h2 * p * p) / p, color=styles[i][0], ls=styles[i][1], label=n)
    ax2.plot(p, b[i] + 2 * c[i] * p, color=styles[i][0], ls=styles[i][1], label=n)
ax1.set_xlabel("Output P (MW)")
ax1.set_ylabel("Average heat rate (GJ/MWh)")
ax1.set_title("Heat rate falls with loading")
ax2.set_xlabel("Output P (MW)")
ax2.set_ylabel("Incremental cost dC/dP ($/MWh)")
ax2.set_title("Incremental cost rises with loading")
ax1.legend(loc="upper right")
save(fig, "fig_06_01", CH)


# ---------------------------------------------------------------------------
# 2. Economic dispatch by lambda iteration
# ---------------------------------------------------------------------------
hdr("2. Economic dispatch, lambda iteration (bisection)")


def dispatch_at(lam, a_, b_, c_, lo, hi, pf=None):
    """Unit outputs that make incremental cost (times penalty factor) equal lambda, clipped to limits."""
    pf = np.ones_like(b_) if pf is None else pf
    return np.clip((lam / pf - b_) / (2 * c_), lo, hi)


def lambda_iteration(load, a_, b_, c_, lo, hi, pf=None, loss=0.0, tol=0.01, log=None):
    lam_lo, lam_hi = 0.0, 80.0
    for k in range(100):
        lam = 0.5 * (lam_lo + lam_hi)
        p = dispatch_at(lam, a_, b_, c_, lo, hi, pf)
        mismatch = p.sum() - load - loss
        if log is not None:
            log.append((k + 1, lam, p.sum(), mismatch))
        if abs(mismatch) < tol:
            return lam, p, k + 1
        if mismatch > 0:
            lam_hi = lam
        else:
            lam_lo = lam
    return lam, p, k + 1


LOAD_ED = 850.0
log = []
lam, p_ed, its = lambda_iteration(LOAD_ED, a, b, c, pmin3, pmax3, log=log)
_, p_ed, _ = lambda_iteration(LOAD_ED, a, b, c, pmin3, pmax3, tol=1e-6)  # tight answer for costs
cost_ed = float(np.sum(a + b * p_ed + c * p_ed ** 2))
print(f"Load {LOAD_ED:.0f} MW: lambda = {lam:.3f} $/MWh after {its} bisection steps")
for k, l, tot, mm in log[:8]:
    print(f"   step {k}: lambda {l:7.3f}  total {tot:7.1f} MW  mismatch {mm:+8.1f} MW")
for i, n in enumerate(names3):
    ic = b[i] + 2 * c[i] * p_ed[i]
    print(f"   {n}: P = {p_ed[i]:.1f} MW, incremental cost {ic:.3f} $/MWh"
          + ("  (held at Pmin)" if np.isclose(p_ed[i], pmin3[i]) else "")
          + ("  (held at Pmax)" if np.isclose(p_ed[i], pmax3[i]) else ""))
print(f"   total cost {cost_ed:,.0f} $/h")
# Equal split for comparison (same three units on, gas at Pmin)
p_naive = np.array([(LOAD_ED - 60) * 600 / 1000, (LOAD_ED - 60) * 400 / 1000, 60.0])
cost_naive = float(np.sum(a + b * p_naive + c * p_naive ** 2))
print(f"   pro-rata split by rating (gas at 60 MW): P = {np.round(p_naive, 1)}, cost {cost_naive:,.0f} $/h, "
      f"extra {cost_naive - cost_ed:,.1f} $/h")

# System lambda curve
lams = np.linspace(21.0, 58, 800)
tot = np.array([dispatch_at(l, a, b, c, pmin3, pmax3).sum() for l in lams])
fig, ax = plt.subplots(figsize=FULL)
ax.plot(tot, lams, color=COLORS["dark"], label="System lambda curve (all three units on)")
ax.axvline(LOAD_ED, color=COLORS["gray1"], ls="--", lw=0.9)
ax.text(LOAD_ED + 8, 66, f"Load {LOAD_ED:.0f} MW", fontsize=7, color=COLORS["gray1"])
ax.annotate("G3 leaves its minimum\nat 53.1 $/MWh", xy=(1062, 53.2), xytext=(880, 47), fontsize=6.5,
            color=COLORS["dark"], arrowprops=dict(arrowstyle="->", color=COLORS["gray1"], lw=0.6))
ax.annotate("All units at minimum\n(460 MW) below 21.5 $/MWh", xy=(462, 21.6), xytext=(480, 35), fontsize=6.5,
            color=COLORS["dark"], arrowprops=dict(arrowstyle="->", color=COLORS["gray1"], lw=0.6))
for k, l, t, mm in log[:7]:
    ax.plot(t, l, "o", ms=4, color=COLORS["accent"], mfc="white" if k < 7 else COLORS["accent"])
    ax.annotate(str(k), (t, l), textcoords="offset points", xytext=(5, -9) if k == 2 else (5, 2), fontsize=6.5,
                color=COLORS["accent"])
ax.plot([], [], "o", ms=4, color=COLORS["accent"], mfc="white", label="Bisection steps 1 to 7 (7 filled)")
ax.set_xlabel("Total output of committed units (MW)")
ax.set_ylabel("Lambda ($/MWh)")
ax.set_xlim(440, 1220)
ax.set_ylim(0, 82)
ax.legend(loc="upper left")
save(fig, "fig_06_02", CH)

# Loads where each unit hits a limit
for L in (700.0, 1000.0, 1150.0):
    l2, p2, _ = lambda_iteration(L, a, b, c, pmin3, pmax3)
    print(f"   load {L:.0f}: lambda {l2:.2f}, P = {np.round(p2, 1)}")


# ---------------------------------------------------------------------------
# 3. Economic dispatch with losses (B-coefficient loss formula, diagonal)
# ---------------------------------------------------------------------------
hdr("3. Economic dispatch with losses and penalty factors")
B = np.array([0.00008, 0.00012, 0.00010])  # 1/MW, synthetic: P_loss = sum B_i P_i^2
# First, plain substitution (no damping): it flips between two dispatches and never settles
p = p_ed.copy()
hist_g1 = []
for it in range(1, 3001):
    loss = float(np.sum(B * p ** 2))
    pf = 1.0 / (1.0 - 2 * B * p)
    _, p, _ = lambda_iteration(LOAD_ED, a, b, c, pmin3, pmax3, pf=pf, loss=loss, tol=1e-6)
    hist_g1.append(p[0])
    if it <= 4:
        print(f"   undamped iteration {it}: P = {np.round(p, 1)}")
h = np.array(hist_g1)
print(f"   undamped: G1 swing between rounds 199 and 200 = {abs(h[199] - h[198]):.1f} MW")
settle = next((k + 1 for k in range(1, len(h)) if abs(h[k] - h[k - 1]) < 0.1), None)
print(f"   undamped: first round with G1 change below 0.1 MW = {settle}")
# Then damped substitution: average the new and old outputs each round
p = p_ed.copy()
for it in range(1, 60):
    loss = float(np.sum(B * p ** 2))
    pf = 1.0 / (1.0 - 2 * B * p)
    lam_l, p_new, _ = lambda_iteration(LOAD_ED, a, b, c, pmin3, pmax3, pf=pf, loss=loss)
    p_new = 0.5 * (p + p_new)  # damping: plain substitution oscillates for these data
    print(f"   iteration {it}: loss {loss:6.2f} MW, penalty factors {np.round(pf, 4)}, "
          f"lambda {lam_l:.3f}, P = {np.round(p_new, 1)}")
    if np.max(np.abs(p_new - p)) < 0.05:
        p = p_new
        break
    p = p_new
loss = float(np.sum(B * p ** 2))
cost_l = float(np.sum(a + b * p + c * p ** 2))
print(f"Converged: generation {p.sum():.1f} MW = load {LOAD_ED:.0f} + loss {loss:.1f} MW; cost {cost_l:,.0f} $/h")
# Compare: lossless dispatch shape, scaled to cover the same loss (ignores where loss arises)
pl_naive = p_ed.copy()
for _ in range(50):
    lossn = float(np.sum(B * pl_naive ** 2))
    lam_n, pl_naive, _ = lambda_iteration(LOAD_ED + lossn, a, b, c, pmin3, pmax3)
lossn = float(np.sum(B * pl_naive ** 2))
cost_n = float(np.sum(a + b * pl_naive + c * pl_naive ** 2))
print(f"Loss-blind dispatch that still covers its own loss: P = {np.round(pl_naive, 1)}, loss {lossn:.1f} MW, "
      f"cost {cost_n:,.0f} $/h; penalty factors save {cost_n - cost_l:,.1f} $/h")


# ---------------------------------------------------------------------------
# 4. ED as a linear program (piecewise-linear segments)
# ---------------------------------------------------------------------------
hdr("4. Economic dispatch as a linear program")
# Each unit's cost above Pmin split into two equal-width segments; slope = average incremental cost
seg_cost, seg_mw, seg_unit = [], [], []
for i in range(3):
    edges = np.linspace(pmin3[i], pmax3[i], 3)
    for k in range(2):
        p0, p1 = edges[k], edges[k + 1]
        slope = ((a[i] + b[i] * p1 + c[i] * p1 ** 2) - (a[i] + b[i] * p0 + c[i] * p0 ** 2)) / (p1 - p0)
        seg_cost.append(slope)
        seg_mw.append(p1 - p0)
        seg_unit.append(i)
seg_cost, seg_mw = np.array(seg_cost), np.array(seg_mw)
res = linprog(seg_cost, A_eq=np.ones((1, len(seg_cost))), b_eq=[LOAD_ED - pmin3.sum()],
              bounds=list(zip([0] * len(seg_mw), seg_mw)), method="highs")
fixed_cost = float(np.sum(a + b * pmin3 + c * pmin3 ** 2))
print("Segments ($/MWh, MW): " + ", ".join(f"({s_:.2f}, {m_:.0f})" for s_, m_ in zip(seg_cost, seg_mw)))
print(f"LP status {res.status}; segment MW {np.round(res.x, 1)}; cost {fixed_cost + res.fun:,.0f} $/h "
      f"(quadratic optimum {cost_ed:,.0f}); dual of the balance = {res.eqlin.marginals[0]:.3f} $/MWh")
pu = np.array([pmin3[i] + sum(res.x[j] for j in range(len(seg_unit)) if seg_unit[j] == i) for i in range(3)])
print(f"   unit outputs from LP: {np.round(pu, 1)}")


# ---------------------------------------------------------------------------
# 5. Unit commitment: six units, 24 hours
# ---------------------------------------------------------------------------
hdr("5. Unit commitment on a six-unit system")
UC = [  # name, Pmin, Pmax, marginal cost $/MWh, no-load $/h, start-up $, min up h, min down h, ramp MW/h
    ("U1 coal", 200, 500, 22.0, 1500, 9000, 8, 8, 150),
    ("U2 coal", 150, 400, 24.0, 1200, 7000, 6, 6, 120),
    ("U3 coal", 80, 250, 28.0, 800, 4000, 5, 4, 90),
    ("U4 CCGT", 100, 300, 38.0, 900, 3000, 6, 4, 150),
    ("U5 CCGT", 80, 200, 42.0, 700, 2000, 4, 3, 120),
    ("U6 OCGT", 20, 100, 70.0, 300, 300, 1, 1, 100),
]
G = len(UC)
NAME = [u[0] for u in UC]
PMIN = np.array([u[1] for u in UC], float)
PMAX = np.array([u[2] for u in UC], float)
MC = np.array([u[3] for u in UC])
NL = np.array([u[4] for u in UC], float)
SU = np.array([u[5] for u in UC], float)
UT = np.array([u[6] for u in UC])
DT = np.array([u[7] for u in UC])
RAMP = np.array([u[8] for u in UC], float)
U0 = np.array([1, 1, 1, 0, 0, 0])          # initial status: U1-U3 on (long enough), rest off (long enough)
P0 = np.array([420.0, 300.0, 100.0, 0, 0, 0])  # initial outputs, MW
RES = 0.10                                   # spinning reserve = 10% of load
# Net load (demand minus solar), with a midday solar dip and an evening peak
BASE = np.array([820, 780, 760, 760, 790, 880, 1020, 1150, 1120, 1000, 860, 760,
                 720, 740, 820, 960, 1150, 1330, 1400, 1380, 1260, 1110, 980, 880], float)
T = len(BASE)
print(f"Capacity {PMAX.sum():.0f} MW; load {BASE.min():.0f}-{BASE.max():.0f} MW; reserve {RES:.0%} of load")
flac = (NL + MC * PMAX) / PMAX
order = np.argsort(flac)
print("Full-load average cost ($/MWh): " + ", ".join(f"{NAME[g]} {flac[g]:.2f}" for g in range(G)))


def ed_linear(on, load):
    """ED for linear costs with Pmin: all on units at Pmin, then fill cheapest first. Returns (cost, p) or None."""
    on = np.asarray(on, bool)
    if PMIN[on].sum() > load + 1e-6 or PMAX[on].sum() < load * (1 + RES) - 1e-6:
        return None
    p = np.where(on, PMIN, 0.0)
    rest = load - p.sum()
    for g in np.argsort(MC):
        if on[g] and rest > 0:
            add = min(PMAX[g] - PMIN[g], rest)
            p[g] += add
            rest -= add
    return float(np.sum(NL[on]) + np.sum(MC * p)), p


# 5a. Priority list (full-load average cost), commit until capacity covers load + reserve
def priority_list(load_profile):
    sched = np.zeros((G, len(load_profile)), int)
    for t, L in enumerate(load_profile):
        on = np.zeros(G, bool)
        for g in order:
            if PMAX[on].sum() >= L * (1 + RES):
                break
            on[g] = True
        # drop the most expensive committed units while minimum outputs exceed load
        for g in order[::-1]:
            if on[g] and PMIN[on].sum() > L:
                on[g] = False
        sched[:, t] = on
    return sched


def schedule_cost(sched, load_profile):
    total, prev = 0.0, U0.copy()
    for t, L in enumerate(load_profile):
        r = ed_linear(sched[:, t], L)
        if r is None:
            return None
        total += r[0] + float(np.sum(SU * ((sched[:, t] == 1) & (prev == 0))))
        prev = sched[:, t]
    return total


def updown_violations(sched):
    """Count runs that break minimum up or down time (runs touching the horizon end are not counted)."""
    bad = 0
    for g in range(G):
        s = np.concatenate([[U0[g]], sched[g]])
        t = 1
        while t <= T:
            st = s[t]
            k = t
            while k <= T and s[k] == st:
                k += 1
            run = k - t
            started_here = s[t - 1] != st
            if started_here and k <= T:
                if st == 1 and run < UT[g]:
                    bad += 1
                if st == 0 and run < DT[g]:
                    bad += 1
            t = k
    return bad


pl = priority_list(BASE)
cost_pl = schedule_cost(pl, BASE)
print(f"5a priority list: cost {cost_pl:,.0f} $; min up/down violations {updown_violations(pl)}")

# 5b. Forward dynamic programming over all 2^6 = 64 combinations (no min up/down, no ramps)
STATES = np.array(list(itertools.product([0, 1], repeat=G)))
S = len(STATES)
start_cost = np.array([[float(np.sum(SU * ((STATES[j] == 1) & (STATES[i] == 0)))) for j in range(S)] for i in range(S)])


def dp_uc(load_profile):
    t0 = time.perf_counter()
    INF = 1e18
    prod = np.full((len(load_profile), S), INF)
    for t, L in enumerate(load_profile):
        for j in range(S):
            r = ed_linear(STATES[j], L)
            if r is not None:
                prod[t, j] = r[0]
    i0 = int(np.where((STATES == U0).all(axis=1))[0][0])
    F = start_cost[i0] + prod[0]
    back = []
    for t in range(1, len(load_profile)):
        tot = F[:, None] + start_cost
        arg = tot.argmin(axis=0)
        back.append(arg)
        F = tot[arg, np.arange(S)] + prod[t]
    j = int(F.argmin())
    best = float(F[j])
    path = [j]
    for arg in reversed(back):
        j = int(arg[j])
        path.append(j)
    path = path[::-1]
    return best, STATES[path].T, time.perf_counter() - t0


cost_dp, sched_dp, t_dp = dp_uc(BASE)
print(f"5b dynamic programming (64 states x 24 h): cost {cost_dp:,.0f} $ in {t_dp:.2f} s; "
      f"min up/down violations {updown_violations(sched_dp)}; "
      f"priority list costs {cost_pl - cost_dp:,.0f} $ ({(cost_pl / cost_dp - 1) * 100:.2f}%) more")


# 5c/5d. MILP (PuLP + HiGHS)
def build_milp(load_profile, updown=True, ramps=True, fix=None, warm=None, relax=False):
    """Day-ahead UC as a MILP (PuLP 4 API). relax=True makes u continuous (used for prices)."""
    m = pulp.LpProblem("uc", pulp.LpMinimize)
    TT = range(len(load_profile))
    u = m.add_variable_dicts("u", (range(G), TT), lowBound=0, upBound=1,
                             cat="Continuous" if relax else "Binary")
    v = m.add_variable_dicts("v", (range(G), TT), lowBound=0, upBound=1)
    w = m.add_variable_dicts("w", (range(G), TT), lowBound=0, upBound=1)
    p = m.add_variable_dicts("p", (range(G), TT), lowBound=0)
    f_ = float  # PuLP 4 accepts Python numbers, not NumPy scalars
    L_ = [f_(x) for x in load_profile]
    m += pulp.lpSum(f_(MC[g]) * p[g][t] + f_(NL[g]) * u[g][t] + f_(SU[g]) * v[g][t] for g in range(G) for t in TT)
    for t in TT:
        m += pulp.lpSum(p[g][t] for g in range(G)) == L_[t], f"balance_{t}"
        m += pulp.lpSum(f_(PMAX[g]) * u[g][t] for g in range(G)) >= (1 + RES) * L_[t], f"reserve_{t}"
        for g in range(G):
            m += p[g][t] >= f_(PMIN[g]) * u[g][t]
            m += p[g][t] <= f_(PMAX[g]) * u[g][t]
            prev = int(U0[g]) if t == 0 else u[g][t - 1]
            m += u[g][t] - prev == v[g][t] - w[g][t]
            if updown:
                m += pulp.lpSum(v[g][k] for k in range(max(0, t - int(UT[g]) + 1), t + 1)) <= u[g][t]
                m += pulp.lpSum(w[g][k] for k in range(max(0, t - int(DT[g]) + 1), t + 1)) <= 1 - u[g][t]
            if ramps:
                pprev = f_(P0[g]) if t == 0 else p[g][t - 1]
                uprev = int(U0[g]) if t == 0 else u[g][t - 1]
                sr = f_(max(PMIN[g], RAMP[g]))
                m += p[g][t] - pprev <= f_(RAMP[g]) * uprev + sr * v[g][t]
                m += pprev - p[g][t] <= f_(RAMP[g]) * u[g][t] + sr * w[g][t]
    if fix is not None:
        for (g, t), val in fix.items():
            u[g][t].lowBound = float(val)
            u[g][t].upBound = float(val)
    if warm is not None:
        for (g, t), val in warm.items():
            u[g][t].setInitialValue(float(val))
    return m, u, p


def solve_milp(load_profile, **kw):
    m, u, p = build_milp(load_profile, **kw)
    t0 = time.perf_counter()
    r = m.solve(SOLVER_WARM if kw.get("warm") else SOLVER)
    dt = time.perf_counter() - t0
    if r.status != pulp.LpSolveStatus.Optimal:
        return None, None, None, dt
    sched = np.array([[round(u[g][t].value()) for t in range(len(load_profile))] for g in range(G)])
    pp = np.array([[p[g][t].value() for t in range(len(load_profile))] for g in range(G)])
    return pulp.value(m.objective), sched, pp, dt


cost_m0, sched_m0, _, t_m0 = solve_milp(BASE, updown=False, ramps=False)
print(f"5c MILP, same constraints as DP: cost {cost_m0:,.0f} $ ({t_m0:.2f} s); "
      f"difference from DP {cost_m0 - cost_dp:,.2f} $")
cost_m, sched_m, p_m, t_m = solve_milp(BASE)
print(f"5d MILP with min up/down and ramps: cost {cost_m:,.0f} $ ({t_m:.2f} s); "
      f"{(cost_m / cost_dp - 1) * 100:.2f}% above the unconstrained DP; violations {updown_violations(sched_m)}")
nbin = G * T
print(f"   binaries {nbin}; enumeration would face 2^{nbin} = {2.0 ** nbin:.2e} schedules")
for g in range(G):
    print(f"   {NAME[g]:8s} " + "".join("#" if x else "." for x in sched_m[g]) +
          f"   DP: " + "".join("#" if x else "." for x in sched_dp[g]))
print(f"   priority list starts: {int(np.sum((pl[:, 1:] == 1) & (pl[:, :-1] == 0)) + np.sum((pl[:, 0] == 1) & (U0 == 0)))}, "
      f"DP starts: {int(np.sum((sched_dp[:, 1:] == 1) & (sched_dp[:, :-1] == 0)) + np.sum((sched_dp[:, 0] == 1) & (U0 == 0)))}, "
      f"MILP starts: {int(np.sum((sched_m[:, 1:] == 1) & (sched_m[:, :-1] == 0)) + np.sum((sched_m[:, 0] == 1) & (U0 == 0)))}")
# Marginal price from the LP with commitments fixed (for the forward reference to Chapter 7)
fixall = {(g, t): int(sched_m[g, t]) for g in range(G) for t in range(T)}
mf, uf, pf_ = build_milp(BASE, fix=fixall, relax=True)
mf.solve(SOLVER)
lam_t = [mf.get_constraint_by_name(f"balance_{t}").pi for t in range(T)]
print(f"   hourly marginal energy price with commitment fixed: min {min(lam_t):.1f}, max {max(lam_t):.1f} $/MWh")
_pk = G - 1  # the peaker: is it ever paid its marginal cost?
_on = [t for t in range(T) if sched_m[_pk, t]]
print(f"   {NAME[_pk]} (marginal cost {MC[_pk]:.0f} $/MWh) is on in hours {[t + 1 for t in _on]} at "
      f"{[round(pf_[_pk][t].value()) for t in _on]} MW; price in those hours {[round(lam_t[t], 1) for t in _on]} $/MWh")

# Figure 6.5: load, dispatch stack, and commitment
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 4.4), height_ratios=[2.2, 1.0], sharex=True)
hours = np.arange(1, T + 1)
fills = [COLORS["dark"], COLORS["mid"], "#9DB3D6", COLORS["gray1"], COLORS["gray2"], COLORS["accent"]]
hatches = [None, None, "///", None, "...", None]
bottom = np.zeros(T)
for g in range(G):
    ax1.bar(hours, p_m[g], bottom=bottom, color=fills[g], hatch=hatches[g], edgecolor="white", lw=0.3,
            width=0.85, label=NAME[g])
    bottom += p_m[g]
ax1.step(hours, BASE * (1 + RES), where="mid", color=COLORS["accent"], ls="--", lw=1.0, label="Load + 10% reserve")
ax1.step(hours, (PMAX[:, None] * sched_m).sum(axis=0), where="mid", color=COLORS["dark"], ls=":", lw=1.0,
         label="Committed capacity")
ax1.set_ylabel("Output (MW)")
ax1.legend(ncol=4, loc="upper left", fontsize=6.5)
ax1.set_ylim(0, 2050)
for g in range(G):
    on = sched_m[g] == 1
    ax2.scatter(hours[on], np.full(on.sum(), G - g), marker="s", s=14, color=fills[g], edgecolor=COLORS["dark"], lw=0.3)
    ax2.scatter(hours[~on], np.full((~on).sum(), G - g), marker="s", s=14, facecolor="white", edgecolor=COLORS["gray2"], lw=0.5)
ax2.set_yticks(range(1, G + 1))
ax2.set_yticklabels(NAME[::-1], fontsize=6.5)
ax2.set_xlabel("Hour")
ax2.set_xticks([1, 4, 8, 12, 16, 20, 24])
ax2.grid(False)
ax2.set_title("Commitment (filled = on)", fontsize=8)
save(fig, "fig_06_05", CH)

# 5e. Lagrangian relaxation of balance and reserve (problem of 5b: no min up/down, no ramps)
hdr("5e. Lagrangian relaxation")


def lr_uc(load_profile, iters=150, step0=0.02):
    L = np.asarray(load_profile)
    R = RES * L
    lam = np.full(T, float(np.median(MC)))
    mu = np.zeros(T)
    hist, best_ub, best_s = [], np.inf, None
    for k in range(1, iters + 1):
        # per-unit subproblem: two-state DP with start-up cost
        u_rel = np.zeros((G, T), int)
        p_rel = np.zeros((G, T))
        q = float(np.sum(lam * L) + np.sum(mu * (L + R)))
        for g in range(G):
            pon = np.where(lam > MC[g], PMAX[g], PMIN[g])
            on_cost = NL[g] + (MC[g] - lam) * pon - mu * PMAX[g]
            # forward DP over off(0)/on(1)
            V = np.array([0.0 if U0[g] == 0 else np.inf, 0.0 if U0[g] == 1 else np.inf])
            bk = []
            for t in range(T):
                c_off = min(V[0], V[1])
                a_off = int(np.argmin(V))
                c_on_from_off = V[0] + SU[g]
                c_on_from_on = V[1]
                a_on = 0 if c_on_from_off < c_on_from_on else 1
                V = np.array([c_off, min(c_on_from_off, c_on_from_on) + on_cost[t]])
                bk.append((a_off, a_on))
            s = int(np.argmin(V))
            q += float(V[s])
            for t in range(T - 1, -1, -1):
                u_rel[g, t] = s
                s = bk[t][0] if s == 0 else bk[t][1]
            p_rel[g] = np.where(u_rel[g] == 1, pon, 0)
        # primal recovery: repair capacity shortfall in priority order, then ED
        sched = u_rel.copy()
        for t in range(T):
            for g in order:
                if PMAX[sched[:, t] == 1].sum() >= L[t] * (1 + RES):
                    break
                sched[g, t] = 1
            for g in order[::-1]:
                if sched[g, t] and PMIN[sched[:, t] == 1].sum() > L[t]:
                    sched[g, t] = 0
        ub = schedule_cost(sched, L)
        if ub is not None and ub < best_ub:
            best_ub, best_s = ub, sched
        hist.append((k, q, best_ub))
        # subgradient step (diminishing)
        g_lam = L - p_rel.sum(axis=0)
        g_mu = (L + R) - (PMAX[:, None] * u_rel).sum(axis=0)
        alpha = step0 / np.sqrt(k)
        lam = lam + alpha * g_lam
        mu = np.maximum(0.0, mu + alpha * g_mu)
    return hist, best_ub, best_s


hist, ub_lr, s_lr = lr_uc(BASE)
qs = np.array([h[1] for h in hist])
ubs = np.array([h[2] for h in hist])
best_q = float(qs.max())
print(f"LR after {len(hist)} iterations: best dual bound {best_q:,.0f} $, best feasible {ub_lr:,.0f} $, "
      f"duality gap {(ub_lr - best_q) / ub_lr * 100:.2f}%; DP optimum {cost_dp:,.0f} $ "
      f"(LR schedule {(ub_lr / cost_dp - 1) * 100:.2f}% above it)")
for k in (1, 5, 10, 25, 50, 100, 150):
    print(f"   iter {k:3d}: dual {qs[k - 1]:12,.0f}   best feasible {ubs[k - 1]:12,.0f}")

print(f"   true duality gap vs DP optimum {(cost_dp - best_q) / cost_dp * 100:.2f}%; "
      f"repair-heuristic share {(ub_lr - cost_dp) / ub_lr * 100:.2f}%")


def cost_with_ramps(sched):
    """Cost of a fixed commitment once ramp limits are enforced in the dispatch (None if infeasible)."""
    fx = {(g, t): int(sched[g, t]) for g in range(G) for t in range(T)}
    c_, _, _, _ = solve_milp(BASE, updown=False, ramps=True, fix=fx)
    return c_


print("Like-for-like comparison (same ramp-limited dispatch for every schedule):")
for name, sch in (("priority list", pl), ("DP", sched_dp), ("LR", s_lr), ("MILP", sched_m)):
    print(f"   {name:13s} cost with ramps {cost_with_ramps(sch):,.0f} $; min up/down violations {updown_violations(sch)}")
mg, _, _ = build_milp(BASE)
rg = mg.solve(SOLVER)
print(f"   full MILP: objective {rg.objective:,.1f}, best bound {rg.best_bound:,.1f}, "
      f"relative gap {(rg.objective - rg.best_bound) / rg.objective * 100:.4f}%")

fig, ax = plt.subplots(figsize=FULL)
it = np.arange(1, len(hist) + 1)
ax.plot(it, np.maximum.accumulate(qs) / 1e3, color=COLORS["dark"], label="Best dual bound (lower bound)")
ax.plot(it, qs / 1e3, color=COLORS["gray2"], lw=0.8, label="Dual value at each iteration")
ax.plot(it, ubs / 1e3, color=COLORS["accent"], ls="--", label="Best feasible schedule (upper bound)")
ax.axhline(cost_dp / 1e3, color=COLORS["gray1"], ls=":", lw=1.0, label="True optimum (from DP)")
ax.set_ylim(cost_dp / 1e3 * 0.90, cost_dp / 1e3 * 1.025)
ax.annotate("", xy=(125, best_q / 1e3), xytext=(125, ub_lr / 1e3),
            arrowprops=dict(arrowstyle="<->", color=COLORS["gray1"], lw=0.8))
ax.text(122, (best_q + ub_lr) / 2e3 - 1.5, f"Duality gap\n{(ub_lr - best_q) / ub_lr * 100:.1f}%", fontsize=7,
        color=COLORS["dark"], ha="right", va="center")
ax.set_xlabel("Subgradient iteration")
ax.set_ylabel("Total daily cost (thousand $)")
ax.legend(loc="lower right")
save(fig, "fig_06_03", CH)


# ---------------------------------------------------------------------------
# 6. Branch and bound on a one-hour commitment problem
# ---------------------------------------------------------------------------
hdr("6. Branch and bound")
BB_UNITS = [1, 2, 3, 4]  # U2..U5
BB_LOAD = 640.0


def bb_lp(fixed):
    """LP relaxation: vars [u_1..u_n, p_1..p_n]; returns (obj, u, p) or None."""
    n = len(BB_UNITS)
    cvec = np.concatenate([NL[BB_UNITS], MC[BB_UNITS]])
    A_ub, b_ub = [], []
    for k, g in enumerate(BB_UNITS):
        row = np.zeros(2 * n); row[k] = PMIN[g]; row[n + k] = -1; A_ub.append(row); b_ub.append(0)
        row = np.zeros(2 * n); row[k] = -PMAX[g]; row[n + k] = 1; A_ub.append(row); b_ub.append(0)
    row = np.zeros(2 * n); row[:n] = -PMAX[BB_UNITS]; A_ub.append(row); b_ub.append(-(1 + RES) * BB_LOAD)
    A_eq = np.zeros((1, 2 * n)); A_eq[0, n:] = 1
    bounds = [(fixed.get(k, 0), fixed.get(k, 1)) for k in range(n)] + [(0, None)] * n
    r = linprog(cvec, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=[BB_LOAD], bounds=bounds, method="highs")
    if r.status != 0:
        return None
    return r.fun, r.x[:n], r.x[n:]


nodes = []  # id, parent, label, bound, status, depth


def bb(fixed, parent, label, depth, incumbent):
    nid = len(nodes)
    r = bb_lp(fixed)
    if r is None:
        nodes.append([nid, parent, label, None, "infeasible", depth])
        return incumbent
    obj, uu, _ = r
    if obj >= incumbent[0] - 1e-6:
        nodes.append([nid, parent, label, obj, "pruned", depth])
        return incumbent
    frac = [k for k in range(len(uu)) if 1e-6 < uu[k] < 1 - 1e-6]
    if not frac:
        nodes.append([nid, parent, label, obj, "integer", depth])
        return (obj, uu.round())
    nodes.append([nid, parent, label, obj, "branch", depth])
    k = max(frac, key=lambda j: min(uu[j], 1 - uu[j]))  # most fractional
    for val in (1, 0):
        f2 = dict(fixed); f2[k] = val
        incumbent = bb(f2, nid, f"{NAME[BB_UNITS[k]].split()[0]}={val}", depth + 1, incumbent)
    return incumbent


inc = bb({}, None, "root", 0, (np.inf, None))
# Mark which integer node is the final optimum
for n_ in nodes:
    if n_[4] == "integer" and abs(n_[3] - inc[0]) < 1e-6:
        n_[4] = "optimal"
print(f"Load {BB_LOAD:.0f} MW, units {[NAME[g] for g in BB_UNITS]}; optimum {inc[0]:,.1f} $/h with on = {[int(abs(x)) for x in inc[1]]}")
print(f"Nodes explored {len(nodes)} (full enumeration has {2 ** len(BB_UNITS)} leaf combinations)")
for n_ in nodes:
    print(f"   node {n_[0]:2d} parent {str(n_[1]):>4} {n_[2]:8s} depth {n_[5]} "
          f"bound {('%.1f' % n_[3]) if n_[3] is not None else '-':>8} {n_[4]}")
root_bound = nodes[0][3]
print(f"   root LP bound {root_bound:,.1f}; gap at root {(inc[0] - root_bound) / inc[0] * 100:.2f}%")

# Tree figure (layout by depth-first leaf order)
children = {n_[0]: [] for n_ in nodes}
for n_ in nodes:
    if n_[1] is not None:
        children[n_[1]].append(n_[0])
xpos, counter = {}, [0]


def layout(nid):
    if not children[nid]:
        xpos[nid] = counter[0]; counter[0] += 1
    else:
        for ch in children[nid]:
            layout(ch)
        xpos[nid] = np.mean([xpos[ch] for ch in children[nid]])


layout(0)
fig, ax = plt.subplots(figsize=(6.0, 3.2))
ax.axis("off")
ax.grid(False)
maxd = max(n_[5] for n_ in nodes)
sty = {"branch": ("white", COLORS["dark"]), "pruned": (COLORS["fill"], COLORS["gray1"]),
       "infeasible": (COLORS["fill"], COLORS["gray1"]), "integer": ("white", COLORS["mid"]),
       "optimal": ("white", COLORS["accent"])}
for n_ in nodes:
    nid, par, lab, bound, st, d = n_
    x, y = xpos[nid], maxd - d
    if par is not None:
        ax.plot([xpos[par], x], [maxd - d + 1 - 0.22, y + 0.22], color=COLORS["gray2"], lw=0.8, ls="-", zorder=1)
        ax.text((xpos[par] + x) / 2, y + 0.5, lab, fontsize=6, ha="center", va="center", color=COLORS["dark"],
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    fc, ec = sty[st]
    word = {"pruned": "\npruned", "integer": "\ninteger", "optimal": "\noptimal", "branch": ""}
    txt = "infeasible" if st == "infeasible" else f"${bound:,.0f}" + word[st]
    ax.text(x, y, txt, ha="center", va="center", fontsize=6.2, color=ec if st != "branch" else COLORS["dark"],
            fontweight="bold" if st == "optimal" else "normal",
            bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec=ec, lw=1.2 if st == "optimal" else 0.7), zorder=2)
ax.set_xlim(-0.6, counter[0] - 0.4)
ax.set_ylim(-0.5, maxd + 0.5)
save(fig, "fig_06_04", CH)


# ---------------------------------------------------------------------------
# 7. Machine-learning-assisted unit commitment
# ---------------------------------------------------------------------------
def _solve_full(L):
    cst, sch, _, dt = solve_milp(L)
    return cst, sch, dt


def ml_study():
    hdr("7. ML-assisted unit commitment")
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(6)

    def draw(n, a_amp, b_amp):
        alpha = rng.uniform(-a_amp, a_amp, size=(n, 1))
        beta = rng.uniform(-b_amp, b_amp, size=(n, T))
        return BASE[None, :] * (1 + alpha) * (1 + beta)

    def label(loads):
        import multiprocessing as mp
        with mp.get_context("fork").Pool(2) as pool:
            out = pool.map(_solve_full, list(loads))
        X, Y, C, TM = [], [], [], []
        for L, (cst, sch, dt) in zip(loads, out):
            if cst is None:
                continue
            X.append(L); Y.append(sch.reshape(-1)); C.append(cst); TM.append(dt)
        return np.array(X), np.array(Y), np.array(C), np.array(TM)

    t0 = time.perf_counter()
    n_ood_drawn = 100
    cache = HERE / "data" / "ch06_uc_labels.npz"
    if cache.exists():
        d = np.load(cache)
        Xtr, Ytr, Xte, Yte, Cte, Tte, Xod, Yod, Cod, Tod = (d[k] for k in
            ("Xtr", "Ytr", "Xte", "Yte", "Cte", "Tte", "Xod", "Yod", "Cod", "Tod"))
        print(f"Loaded labels from {cache.name} (delete it to re-solve all days)")
    else:
        Xtr, Ytr, _, _ = label(draw(400, 0.10, 0.04))
        Xte, Yte, Cte, Tte = label(draw(100, 0.10, 0.04))
        Xod, Yod, Cod, Tod = label(draw(n_ood_drawn, 0.20, 0.08))
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte, Cte=Cte, Tte=Tte,
                            Xod=Xod, Yod=Yod, Cod=Cod, Tod=Tod)
    print(f"Labeled with full MILP: train {len(Xtr)}, test {len(Xte)}, out-of-range {len(Xod)} of {n_ood_drawn} "
          f"(the rest have no feasible schedule even for the full model); {time.perf_counter() - t0:.0f} s")

    mu_, sd_ = Xtr.mean(0), Xtr.std(0)
    models = []
    for j in range(G * T):
        yj = Ytr[:, j]
        if yj.min() == yj.max():
            models.append(float(yj[0]))
        else:
            models.append(LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu_) / sd_, yj))

    def predict(X):
        Z = (X - mu_) / sd_
        return np.column_stack([np.full(len(X), m) if isinstance(m, float) else m.predict_proba(Z)[:, 1]
                                for m in models])

    def feasibility_layer(pred, L):
        """Small commitment-only MILP: flip as few predicted values as possible so that minimum
        up/down times, reserve capacity, and minimum output limits can all be met (after Ramesh and Li, 2024).
        Returns the repaired 0/1 schedule, or None if even that fails."""
        m = pulp.LpProblem("fl", pulp.LpMinimize)
        u = m.add_variable_dicts("u", (range(G), range(T)), lowBound=0, upBound=1, cat="Binary")
        v = m.add_variable_dicts("v", (range(G), range(T)), lowBound=0, upBound=1)
        w = m.add_variable_dicts("w", (range(G), range(T)), lowBound=0, upBound=1)
        m += pulp.lpSum((1 - u[g][t]) if pred[g, t] == 1 else u[g][t] for g in range(G) for t in range(T))
        for t in range(T):
            m += pulp.lpSum(float(PMAX[g]) * u[g][t] for g in range(G)) >= (1 + RES) * float(L[t])
            m += pulp.lpSum(float(PMIN[g]) * u[g][t] for g in range(G)) <= float(L[t])
            for g in range(G):
                prev = int(U0[g]) if t == 0 else u[g][t - 1]
                m += u[g][t] - prev == v[g][t] - w[g][t]
                m += pulp.lpSum(v[g][k] for k in range(max(0, t - int(UT[g]) + 1), t + 1)) <= u[g][t]
                m += pulp.lpSum(w[g][k] for k in range(max(0, t - int(DT[g]) + 1), t + 1)) <= 1 - u[g][t]
        r = m.solve(SOLVER)
        if r.status != pulp.LpSolveStatus.Optimal:
            return None
        return np.array([[round(u[g][t].value()) for t in range(T)] for g in range(G)])

    def evaluate(X, Y, Cfull, Tfull, tag):
        P = predict(X)
        acc = float(((P >= 0.5) == (Y == 1)).mean())
        stats = dict(fixed=[], flips=[], infeas_raw=0, infeas_rep=0, fallback=0, gap=[], t_red=[], t_full=[])
        for i in range(len(X)):
            fix = {(j // T, j % T): int(P[i, j] >= 0.5) for j in range(G * T) if P[i, j] >= 0.9 or P[i, j] <= 0.1}
            warm = {(j // T, j % T): int(P[i, j] >= 0.5) for j in range(G * T)}
            stats["fixed"].append(len(fix) / (G * T))
            c0, _, _, dt0 = solve_milp(X[i], fix=fix, warm=warm)
            if c0 is None:
                stats["infeas_raw"] += 1
            pred = (P[i] >= 0.5).astype(int).reshape(G, T)
            t_fl = time.perf_counter()
            fl = feasibility_layer(pred, X[i])
            t_fl = time.perf_counter() - t_fl
            fix2 = {k: val for k, val in fix.items() if fl is not None and fl[k] == val}
            stats["flips"].append(0 if fl is None else int((fl != pred).sum()))
            warm2 = {(g, t): int(fl[g, t]) for g in range(G) for t in range(T)} if fl is not None else warm
            c1, _, _, dt1 = solve_milp(X[i], fix=fix2, warm=warm2)
            if c1 is None:
                stats["infeas_rep"] += 1
                c_nr = solve_milp(X[i], fix=fix2, warm=warm2, ramps=False)[0]
                stats.setdefault("ok_without_ramps", 0)
                stats["ok_without_ramps"] += int(c_nr is not None)
                stats["fallback"] += 1
                c1, _, _, dt_fb = solve_milp(X[i])
                dt1 += dt_fb
            stats["gap"].append((c1 - Cfull[i]) / Cfull[i] * 100)
            stats["t_red"].append(dt1 + t_fl)
            stats["t_full"].append(solve_milp(X[i])[3])  # re-timed here, one process, same machine
        print(f"[{tag}] {len(X)} days: label accuracy {acc * 100:.2f}%; binaries fixed {np.mean(stats['fixed']) * 100:.1f}%; "
              f"infeasible without repair {stats['infeas_raw']}; infeasible after the feasibility layer {stats['infeas_rep']} "
              f"(mean {np.mean(stats['flips']):.2f} flips per day; solved by falling back to the full model); mean cost gap {np.mean(stats['gap']):.3f}% "
              f"(max {np.max(stats['gap']):.3f}%); mean solve time full {np.mean(stats['t_full']):.3f} s, "
              f"reduced with feasibility layer {np.mean(stats['t_red']):.3f} s "
              f"(speedup {np.mean(stats['t_full']) / np.mean(stats['t_red']):.1f}x)")
        if stats["infeas_rep"]:
            print(f"   of the {stats['infeas_rep']} days still infeasible, {stats.get('ok_without_ramps', 0)} become "
                  f"feasible if ramp limits are dropped (the layer checks commitment rules, not ramps)")
        return acc, stats

    rng_chk = np.random.default_rng(6)
    _ = rng_chk.uniform(size=(400, 1)); _ = rng_chk.uniform(size=(400, T))
    _ = rng_chk.uniform(size=(100, 1)); _ = rng_chk.uniform(size=(100, T))
    al = rng_chk.uniform(-0.20, 0.20, size=(n_ood_drawn, 1)); be = rng_chk.uniform(-0.08, 0.08, size=(n_ood_drawn, T))
    Lod_all = BASE[None, :] * (1 + al) * (1 + be)
    over = int(((Lod_all * (1 + RES)).max(axis=1) > PMAX.sum()).sum())
    print(f"   out-of-range days whose peak load plus reserve exceeds the {PMAX.sum():.0f} MW fleet: {over} of {n_ood_drawn}")
    acc_te, st_te = evaluate(Xte, Yte, Cte, Tte, "in range")
    acc_od, st_od = evaluate(Xod, Yod, Cod, Tod, "out of range")

    fig, axs = plt.subplots(1, 3, figsize=FULL)
    labels = ["Test days\n(±10%, ±4%)", "Wider days\n(±20%, ±8%)"]
    xs = np.arange(2)
    axs[0].bar(xs, [acc_te * 100, acc_od * 100], color=[COLORS["dark"], COLORS["mid"]], width=0.6)
    axs[0].set_ylim(0, 100)
    for x_, v_ in zip(xs, [acc_te * 100, acc_od * 100]):
        axs[0].text(x_, v_ + 1.5, f"{v_:.1f}", ha="center", fontsize=6.5)
    axs[0].set_title("Accuracy (%)")
    raw = [st_te["infeas_raw"] / len(Xte) * 100, st_od["infeas_raw"] / len(Xod) * 100]
    rep = [st_te["infeas_rep"] / len(Xte) * 100, st_od["infeas_rep"] / len(Xod) * 100]
    axs[1].bar(xs - 0.18, raw, width=0.36, color=COLORS["accent"], label="Fix, no repair")
    axs[1].bar(xs + 0.18, rep, width=0.36, color=COLORS["gray1"], hatch="///", edgecolor="white", label="With feasibility layer")
    axs[1].set_title("Infeasible days (%)")
    axs[1].legend(loc="upper left", fontsize=6)
    axs[1].set_ylim(0, 62)
    axs[2].bar(xs, [np.mean(st_te["gap"]), np.mean(st_od["gap"])], color=[COLORS["dark"], COLORS["mid"]], width=0.6)
    axs[2].set_title("Cost above optimum (%)")
    for ax in axs:
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=6.5)
    for k, vals in enumerate([raw, rep]):
        for x_, v_ in zip(xs + (-0.18 if k == 0 else 0.18), vals):
            axs[1].text(x_, v_ + 0.8, f"{v_:.0f}", ha="center", fontsize=6.5)
    save(fig, "fig_06_06", CH)


if not QUICK:
    ml_study()


# ---------------------------------------------------------------------------
# 8. Hydro-thermal coordination with an energy budget
# ---------------------------------------------------------------------------
hdr("8. Hydro-thermal coordination")
# Composite thermal system C(Ps) = 1500 + 20 Ps + 0.01 Ps^2 $/h; two 12-hour periods; hydro energy 7,200 MWh
loads = np.array([1000.0, 1300.0])
hrs = np.array([12.0, 12.0])
E_h = 7200.0
ct = lambda ps: 1500 + 20 * ps + 0.01 * ps ** 2
ps_opt = (np.sum(loads * hrs) - E_h) / hrs.sum()
ph_opt = loads - ps_opt
ph_flat = np.full(2, E_h / hrs.sum())
ps_flat = loads - ph_flat
cost_opt = float(np.sum(hrs * ct(np.full(2, ps_opt))))
cost_flat = float(np.sum(hrs * ct(ps_flat)))
print(f"Optimal: thermal flat at {ps_opt:.0f} MW, hydro {ph_opt} MW; cost {cost_opt:,.0f} $; "
      f"incremental cost {20 + 0.02 * ps_opt:.1f} $/MWh in both periods (the water value)")
print(f"Flat hydro {ph_flat} MW: thermal {ps_flat} MW; cost {cost_flat:,.0f} $; extra {cost_flat - cost_opt:,.0f} $/day")
