"""Companion script for Chapter 7, Optimal power flow and markets.

Every number quoted in the chapter comes from this script. Run it with
    python3 companion/ch07_opf_markets.py            # prints results, writes figures
    python3 companion/ch07_opf_markets.py --no-figs  # results only

Requires numpy, scipy (HiGHS through linprog), scikit-learn, matplotlib, and
pandapower (for the small AC OPF in section 5). All data are synthetic.

Sections
  1  The 3-bus network, PTDF and LODF
  2  DC OPF, angle form and PTDF form, with LMPs from the duals
  3  LMP against load: three price regimes (Figure 7.2)
  4  Settlement, congestion rent, FTR and CfD (Figure 7.5)
  5  AC OPF with losses: loss component of LMP
  6  Security-constrained OPF (preventive N-1)
  7  Real-time SCED with ramping and reserves: myopic against look-ahead (Figure 7.3)
  8  Machine learning proxy for DC OPF: accuracy against feasibility (Figure 7.6)
  9  Figures 7.1 and 7.4 (network and market timeline)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))
MAKE_FIGS = "--no-figs" not in sys.argv

# ---------------------------------------------------------------------------
# 1. Network data: three buses, three identical lines, 100 MVA base
# ---------------------------------------------------------------------------
BASE = 100.0                       # MVA
LINES = [(0, 1), (0, 2), (1, 2)]   # L1: 1-2, L2: 1-3, L3: 2-3 (zero-based buses)
X = np.array([0.1, 0.1, 0.1])      # per-unit reactance
RATE = np.array([150.0, 100.0, 160.0])     # normal (long-term) rating, MW
EMERG = np.array([180.0, 120.0, 192.0])    # emergency (short-term) rating, MW, 1.2 x normal
REF = 2                            # bus 3 is the reference (slack) bus
NB, NL = 3, 3

# Generators: bus, offer ($/MWh), Pmin, Pmax (MW)
GENS = [
    dict(name="G1", bus=0, cost=10.0, pmin=0.0, pmax=200.0),
    dict(name="G2", bus=1, cost=30.0, pmin=0.0, pmax=200.0),
    dict(name="G3", bus=2, cost=80.0, pmin=0.0, pmax=100.0),
]
NG = len(GENS)


def incidence(lines=LINES, nb=NB):
    A = np.zeros((len(lines), nb))
    for k, (i, j) in enumerate(lines):
        A[k, i], A[k, j] = 1.0, -1.0
    return A


def ptdf_matrix(x=X, lines=LINES, ref=REF):
    """PTDF[l, n]: MW change on line l per MW injected at bus n and withdrawn at ref."""
    A = incidence(lines)
    Bd = np.diag(1.0 / x)
    B = A.T @ Bd @ A
    keep = [n for n in range(NB) if n != ref]
    Xr = np.zeros((NB, NB))
    Xr[np.ix_(keep, keep)] = np.linalg.inv(B[np.ix_(keep, keep)])
    return Bd @ A @ Xr


def lodf_matrix(ptdf, lines=LINES):
    """LODF[l, k]: share of the pre-outage flow on line k that moves to line l when k trips."""
    nl = len(lines)
    L = np.zeros((nl, nl))
    for k, (i, j) in enumerate(lines):
        ptdf_k = ptdf[:, i] - ptdf[:, j]          # line sensitivities to a transfer i->j
        for l in range(nl):
            L[l, k] = -1.0 if l == k else ptdf_k[l] / (1.0 - ptdf_k[k])
    return L


PTDF = ptdf_matrix()
LODF = lodf_matrix(PTDF)

# ---------------------------------------------------------------------------
# 2. DC OPF in two forms
# ---------------------------------------------------------------------------


def dcopf_ptdf(load, rate=RATE, gens=GENS, extra_rows=None):
    """PTDF-form DC OPF. load: array of bus loads (MW). Returns dict with dispatch, flows, LMPs.

    One system-wide balance (equality) and two inequalities per line. The LMP at bus n is
    lambda - sum_l PTDF[l, n] * (mu_plus[l] - mu_minus[l]).
    """
    load = np.asarray(load, float)
    c = np.array([g["cost"] for g in gens])
    Gmap = np.zeros((NB, len(gens)))
    for gi, g in enumerate(gens):
        Gmap[g["bus"], gi] = 1.0
    S = PTDF @ Gmap                            # line flow per MW of each generator
    f0 = -PTDF @ load                          # flow caused by loads
    A_ub = np.vstack([S, -S])
    b_ub = np.concatenate([rate - f0, rate + f0])
    if extra_rows is not None:
        A_ub = np.vstack([A_ub, extra_rows[0]])
        b_ub = np.concatenate([b_ub, extra_rows[1]])
    A_eq = np.ones((1, len(gens)))
    b_eq = [load.sum()]
    bounds = [(g["pmin"], g["pmax"]) for g in gens]
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status != 0:
        return None
    p = r.x
    flow = S @ p + f0
    lam = r.eqlin.marginals[0]                 # d cost / d total load
    mu = -r.ineqlin.marginals                  # >= 0 shadow prices of the line rows
    mu_net = mu[:NL] - mu[NL:2 * NL]
    lmp = lam - PTDF.T @ mu_net
    mu_extra = None
    if extra_rows is not None and len(extra_rows) > 2:
        # Each extra row has a bus-injection sensitivity (e.g. PTDF[l] + LODF[l,c] * PTDF[c]);
        # its dual adds its own congestion term to the LMP.
        mu_extra = mu[2 * NL:]
        lmp = lmp - np.asarray(extra_rows[2]).T @ mu_extra
    return dict(p=p, flow=flow, lmp=lmp, lam=lam, mu=mu_net, mu_extra=mu_extra, cost=r.fun, res=r)


def dcopf_angle(load, rate=RATE, gens=GENS):
    """Angle (B-theta) form DC OPF. Variables: P_g, theta_n. Nodal balance rows give LMPs."""
    load = np.asarray(load, float)
    ng = len(gens)
    A = incidence()
    Bd = np.diag(BASE / X)                     # MW per radian
    Bbus = A.T @ Bd @ A
    c = np.concatenate([[g["cost"] for g in gens], np.zeros(NB)])
    # nodal balance: sum gens at n - sum_m Bbus[n, m] theta_m = load_n
    A_eq = np.zeros((NB + 1, ng + NB))
    for gi, g in enumerate(gens):
        A_eq[g["bus"], gi] = 1.0
    A_eq[:NB, ng:] = -Bbus
    A_eq[NB, ng + REF] = 1.0                   # reference angle = 0
    b_eq = np.concatenate([load, [0.0]])
    Fl = Bd @ A                                # line flow = Fl @ theta
    A_ub = np.vstack([np.hstack([np.zeros((NL, ng)), Fl]), np.hstack([np.zeros((NL, ng)), -Fl])])
    b_ub = np.concatenate([rate, rate])
    bounds = [(g["pmin"], g["pmax"]) for g in gens] + [(None, None)] * NB
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    p, th = r.x[:ng], r.x[ng:]
    return dict(p=p, theta=th, flow=Fl @ th, lmp=r.eqlin.marginals[:NB], cost=r.fun)


def show(title, d):
    print(f"\n== {title}")
    print("  dispatch MW :", np.round(d["p"], 2))
    print("  flows MW    :", np.round(d["flow"], 2), " ratings", RATE)
    print("  LMP $/MWh   :", np.round(d["lmp"], 2))
    print("  cost $/h    :", round(d["cost"], 2))


BASE_LOAD = np.array([0.0, 0.0, 180.0])

print("PTDF (rows L1..L3, columns bus 1..3, ref bus 3):\n", np.round(PTDF, 4))
print("LODF (rows monitored line, columns outaged line):\n", np.round(LODF, 4))

a = dcopf_angle(BASE_LOAD)
b = dcopf_ptdf(BASE_LOAD)
show("Example 7.1: DC OPF, angle form, load 180 MW at bus 3", a)
show("Example 7.1: DC OPF, PTDF form, load 180 MW at bus 3", b)
print("  angles (deg):", np.round(np.degrees(a["theta"]), 3))
print("  line shadow prices mu ($/MWh per MW):", np.round(b["mu"], 2), " lambda:", round(b["lam"], 2))
cong = -PTDF.T @ b["mu"]
print("  LMP decomposition (energy + congestion):",
      [f"bus{n+1}: {b['lam']:.2f} + ({cong[n]:.2f})" for n in range(NB)])
# finite-difference check: add 1 MW at each bus and re-solve
fd = []
for n in range(NB):
    l2 = BASE_LOAD.copy(); l2[n] += 1.0
    fd.append(dcopf_ptdf(l2)["cost"] - b["cost"])
print("  LMP by +1 MW re-solve:", np.round(fd, 2))

# Unconstrained reference: copper plate (ratings very large)
cp = dcopf_ptdf(BASE_LOAD, rate=np.full(NL, 1e4))
show("Copper plate (no line limits), load 180 MW at bus 3", cp)

# ---------------------------------------------------------------------------
# 3. LMP against load at bus 3
# ---------------------------------------------------------------------------
loads = np.arange(10, 351, 1.0)
sweep = []
for D in loads:
    s = dcopf_ptdf([0, 0, D])
    sweep.append((D, *s["lmp"], *s["p"]) if s else (D, *[np.nan] * 6))
sweep = np.array(sweep)
print("\n== LMP against load at bus 3 (regime boundaries)")
for D in [100, 150, 151, 200, 250, 251, 300, 350]:
    row = sweep[sweep[:, 0] == D][0]
    print(f"  D={D:5.0f}  LMP={np.round(row[1:4], 2)}  P={np.round(row[4:7], 1)}")
feas_max = sweep[~np.isnan(sweep[:, 1]), 0].max()
print("  largest feasible load in sweep:", feas_max)

# ---------------------------------------------------------------------------
# 4. Settlement, congestion rent, FTR, CfD
# ---------------------------------------------------------------------------
print("\n== Example 7.2: settlement at load 180 MW")
lmp, p = b["lmp"], b["p"]
load_pay = (lmp * BASE_LOAD).sum()
gen_rev = sum(lmp[g["bus"]] * p[i] for i, g in enumerate(GENS))
gen_cost = sum(g["cost"] * p[i] for i, g in enumerate(GENS))
rent = load_pay - gen_rev
rent_check = (b["mu"] * b["flow"]).sum()
print(f"  load payment ${load_pay:,.0f}/h, generator revenue ${gen_rev:,.0f}/h, "
      f"generator cost ${gen_cost:,.0f}/h")
print(f"  congestion rent ${rent:,.0f}/h; sum(mu x flow) ${rent_check:,.0f}/h")
for i, g in enumerate(GENS):
    print(f"  {g['name']}: {p[i]:.0f} MW at LMP {lmp[g['bus']]:.2f} -> revenue "
          f"${lmp[g['bus']] * p[i]:,.0f}, margin ${(lmp[g['bus']] - g['cost']) * p[i]:,.0f}")
# FTR obligation bus 1 -> bus 3, 100 MW
ftr = 100 * (lmp[2] - lmp[0])
print(f"  FTR obligation 100 MW bus1->bus3 pays ${ftr:,.0f}/h")
# CfD: G1 sells 100 MW to the load at strike $20/MWh
strike, q = 20.0, 100.0
g1_spot = lmp[0] * q                      # G1 receives LMP1 from the ISO
load_spot = lmp[2] * q                    # load pays LMP3 to the ISO
cfd_to_g1_from_load = (strike - lmp[0]) * q   # difference paid against the seller's price
print(f"  CfD 100 MW at ${strike:.0f}: G1 gets ${g1_spot:,.0f} from ISO, load pays ${load_spot:,.0f} to ISO")
print(f"  settling the CfD against LMP1, load pays G1 ${cfd_to_g1_from_load:,.0f}; "
      f"load's all-in cost ${load_spot + cfd_to_g1_from_load:,.0f} vs expected ${strike * q:,.0f}")
print(f"  with the FTR 100 MW 1->3 held by the load, all-in cost "
      f"${load_spot + cfd_to_g1_from_load - ftr:,.0f}")

# Strong duality: the dual objective equals the primal cost
dual_obj = b["lam"] * BASE_LOAD.sum() - (b["mu"] * RATE).sum()
print(f"  dual objective lambda*D - sum(mu*rating) = ${dual_obj:,.0f}/h (primal ${b['cost']:,.0f}/h)")

# Two-settlement examples (hypothetical prices)
da_q, da_p, rt_q, rt_p = 100.0, 30.0, 80.0, 50.0
two = da_q * da_p + (rt_q - da_q) * rt_p
print(f"  two-settlement: sell {da_q:.0f} MW DA at ${da_p:.0f}, deliver {rt_q:.0f} MW, RT ${rt_p:.0f} "
      f"-> net ${two:,.0f}")
v_da, v_rt = 30.0, 20.0
print(f"  virtual supply 100 MW: DA ${v_da:.0f}, RT ${v_rt:.0f} -> profit ${100 * (v_da - v_rt):,.0f}")
# FTR revenue adequacy: the feasible set test. 100 MW 1->3 FTR flows on lines:
ftr_flows = PTDF[:, 0] * 100 - PTDF[:, 2] * 100
print("  line flows from 100 MW FTR 1->3:", np.round(ftr_flows, 1))

# Market power: at 300 MW, G3 is pivotal. Raising its offer changes the price, not the dispatch.
import copy
for offer in (80.0, 200.0):
    gens_mp = copy.deepcopy(GENS)
    gens_mp[2]["cost"] = offer
    mp = dcopf_ptdf(np.array([0.0, 0.0, 300.0]), gens=gens_mp)
    print(f"  pivotal supplier, load 300 MW, G3 offer ${offer:.0f}: dispatch {np.round(mp['p'], 1)}, "
          f"LMP {np.round(mp['lmp'], 1)}, load pays ${300.0 * mp['lmp'][2]:,.0f}/h")

# ---------------------------------------------------------------------------
# 5. AC OPF with losses (pandapower, interior point)
# ---------------------------------------------------------------------------
print("\n== Example 7.3: AC OPF with resistance (pandapower)")
ac_results = {}
try:
    import pandapower as pp
    import warnings
    warnings.filterwarnings("ignore")

    def build_ac(load_mw, l2_limit_mw):
        net = pp.create_empty_network(sn_mva=BASE)
        kv = 230.0
        zb = kv ** 2 / BASE
        buses = [pp.create_bus(net, vn_kv=kv, min_vm_pu=0.95, max_vm_pu=1.05) for _ in range(3)]
        for k, (i, j) in enumerate(LINES):
            lim = RATE[k] if k != 1 else l2_limit_mw
            imax = lim / (np.sqrt(3) * kv)          # kA at 1.0 pu voltage
            pp.create_line_from_parameters(net, buses[i], buses[j], length_km=1.0,
                                           r_ohm_per_km=0.01 * zb, x_ohm_per_km=0.1 * zb,
                                           c_nf_per_km=0.0, max_i_ka=imax, max_loading_percent=100)
        pp.create_load(net, buses[2], p_mw=load_mw, q_mvar=0.2 * load_mw)
        g1 = pp.create_gen(net, buses[0], p_mw=50, vm_pu=1.0, min_p_mw=0, max_p_mw=200,
                           min_q_mvar=-100, max_q_mvar=100, controllable=True)
        g2 = pp.create_gen(net, buses[1], p_mw=50, vm_pu=1.0, min_p_mw=0, max_p_mw=200,
                           min_q_mvar=-100, max_q_mvar=100, controllable=True)
        eg = pp.create_ext_grid(net, buses[2], vm_pu=1.0, min_p_mw=0, max_p_mw=100,
                                min_q_mvar=-100, max_q_mvar=100)
        pp.create_poly_cost(net, g1, "gen", cp1_eur_per_mw=10.0)
        pp.create_poly_cost(net, g2, "gen", cp1_eur_per_mw=30.0)
        pp.create_poly_cost(net, eg, "ext_grid", cp1_eur_per_mw=80.0)
        return net

    for label, D, lim in [("uncongested", 120.0, 1e3), ("congested", 180.0, 100.0)]:
        net = build_ac(D, lim)
        pp.runopp(net, verbose=False)
        lam = net.res_bus.lam_p.values
        pg = list(net.res_gen.p_mw.values) + list(net.res_ext_grid.p_mw.values)
        loss = net.res_line.pl_mw.sum()
        ac_results[label] = dict(lmp=lam, p=np.array(pg), loss=loss, cost=net.res_cost,
                                 flows=net.res_line.p_from_mw.values, vm=net.res_bus.vm_pu.values)
        print(f"  {label}: load {D:.0f} MW, dispatch {np.round(pg, 2)}, losses {loss:.2f} MW")
        print(f"    LMP {np.round(lam, 2)}  V {np.round(net.res_bus.vm_pu.values, 4)}")
        print(f"    line P_from {np.round(net.res_line.p_from_mw.values, 2)}  cost {net.res_cost:.1f}")
    u = ac_results["uncongested"]["lmp"]
    print("  loss component relative to bus 1 (uncongested):", np.round(u - u[0], 2))
except Exception as exc:  # pandapower missing or solver failure
    print("  AC OPF skipped:", exc)

# ---------------------------------------------------------------------------
# 6. Security-constrained OPF: preventive N-1
# ---------------------------------------------------------------------------
print("\n== Example 7.4: preventive SCOPF at load 180 MW")
base_flows = b["flow"]
for k in range(NL):
    post = base_flows + LODF[:, k] * base_flows[k]
    post[k] = 0.0
    viol = [f"L{l+1} {post[l]:.0f}>{EMERG[l]:.0f}" for l in range(NL) if l != k and abs(post[l]) > EMERG[l] + 1e-6]
    print(f"  outage L{k+1}: post-flows {np.round(post, 1)}  violations: {viol or 'none'}")

# Post-contingency constraints: flow_l + LODF[l,k] * flow_k within emergency rating
Gmap = np.zeros((NB, NG))
for gi, g in enumerate(GENS):
    Gmap[g["bus"], gi] = 1.0
S = PTDF @ Gmap
f0 = -PTDF @ BASE_LOAD
def contingency_rows(load):
    """Post-contingency limits: flow_l + LODF[l,k] * flow_k within the emergency rating.
    Returns generator coefficients, right-hand sides, bus sensitivities, and labels."""
    f0b = -PTDF @ np.asarray(load, float)
    rows, rhs, bsens, labels = [], [], [], []
    for k in range(NL):
        for l in range(NL):
            if l == k:
                continue
            sens = S[l] + LODF[l, k] * S[k]
            bus = PTDF[l] + LODF[l, k] * PTDF[k]       # PTDF(l,n) + LODF(l,c) PTDF(c,n)
            off = f0b[l] + LODF[l, k] * f0b[k]
            rows += [sens, -sens]; bsens += [bus, -bus]
            rhs += [EMERG[l] - off, EMERG[l] + off]
            labels += [f"L{l+1} after loss of L{k+1} (+)", f"L{l+1} after loss of L{k+1} (-)"]
    return np.array(rows), np.array(rhs), np.array(bsens), labels


rows, rhs, bsens, clabels = contingency_rows(BASE_LOAD)
sc = dcopf_ptdf(BASE_LOAD, extra_rows=(rows, rhs, bsens))
show("SCOPF (preventive N-1, emergency ratings 1.2 x normal)", sc)
for j, m in enumerate(sc["mu_extra"]):
    if m > 1e-6:
        print(f"  binding contingency row: {clabels[j]}, dual ${m:.2f}/MWh per MW, "
              f"bus sensitivities {np.round(bsens[j], 3)}")
print("  base-case line duals:", np.round(sc["mu"], 2), " lambda:", round(sc["lam"], 2))
sc_up, sc_dn = [], []
for n in range(NB):
    for sign, store in ((1.0, sc_up), (-1.0, sc_dn)):
        l2 = BASE_LOAD.copy(); l2[n] += sign
        r2 = dcopf_ptdf(l2, extra_rows=contingency_rows(l2)[:3])
        store.append(sign * (r2["cost"] - sc["cost"]))
print("  SCOPF price check, +1 MW re-solve:", np.round(sc_up, 2))
print("  SCOPF price check, -1 MW re-solve:", np.round(sc_dn, 2),
      "(differs where a marginal unit sits at a limit: the price is not unique)")
print(f"  cost of security: ${sc['cost'] - b['cost']:,.0f}/h ({(sc['cost'] / b['cost'] - 1) * 100:.0f}% above DC OPF)")

# ---------------------------------------------------------------------------
# 7. Real-time SCED with ramping and reserves
# ---------------------------------------------------------------------------
print("\n== Example 7.5: SCED, 5-minute intervals, ramping and 10-minute reserve")
SG = [  # name, cost $/MWh, pmin, pmax, ramp MW/min, reserve offer $/MW-h
    ("Coal", 20.0, 100.0, 300.0, 4.0, 2.0),
    ("CCGT", 35.0, 50.0, 250.0, 8.0, 3.0),
    ("Peaker", 90.0, 0.0, 100.0, 20.0, 5.0),
]
T = 12                               # one hour of 5-minute intervals
DT = 5.0                             # minutes
t_min = np.arange(T) * DT
# Flat for 20 minutes, then a 120 MW rise in 10 minutes (12 MW/min), then flat
DEMAND = np.array([420.0] * 4 + [480.0, 540.0] + [540.0] * 6)
RESREQ = 60.0                         # MW of 10-minute reserve each interval
P0 = np.array([300.0, 120.0, 0.0])    # economic start: coal at maximum, CCGT marginal


def sced(demand, p_init, horizon, resreq=RESREQ):
    """Multi-interval SCED with energy-reserve co-optimization. Variables p[g,t], r[g,t].
    Returns dispatch, reserve, energy price and reserve price for each interval."""
    ng, H = len(SG), horizon
    nv = 2 * ng * H
    iP = lambda g, t: g * H + t
    iR = lambda g, t: ng * H + g * H + t
    c = np.zeros(nv)
    for g, (_, cost, *_rest) in enumerate(SG):
        for t in range(H):
            c[iP(g, t)] = cost * DT / 60.0              # $ per interval
            c[iR(g, t)] = SG[g][5] * DT / 60.0
    A_eq, b_eq, A_ub, b_ub = [], [], [], []
    for t in range(H):                                   # energy balance
        row = np.zeros(nv)
        for g in range(ng):
            row[iP(g, t)] = 1.0
        A_eq.append(row); b_eq.append(demand[t])
    for t in range(H):                                   # reserve requirement (>=)
        row = np.zeros(nv)
        for g in range(ng):
            row[iR(g, t)] = -1.0
        A_ub.append(row); b_ub.append(-resreq)
    for g, (_, _, pmin, pmax, ramp, _) in enumerate(SG):
        for t in range(H):
            row = np.zeros(nv); row[iP(g, t)] = 1; row[iR(g, t)] = 1
            A_ub.append(row); b_ub.append(pmax)              # p + r <= pmax
            row = np.zeros(nv); row[iR(g, t)] = 1
            A_ub.append(row); b_ub.append(10.0 * ramp)       # 10-minute deliverability
            prev = p_init[g] if t == 0 else None
            row = np.zeros(nv); row[iP(g, t)] = 1
            if t > 0:
                row[iP(g, t - 1)] = -1
            A_ub.append(row); b_ub.append(ramp * DT + (prev if prev is not None else 0))
            row = np.zeros(nv); row[iP(g, t)] = -1
            if t > 0:
                row[iP(g, t - 1)] = 1
            A_ub.append(row); b_ub.append(ramp * DT - (prev if prev is not None else 0))
    bounds = []
    for g, (_, _, pmin, pmax, _, _) in enumerate(SG):
        bounds += [(pmin, pmax)] * H
    bounds += [(0, None)] * (ng * H)
    r = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq,
                bounds=bounds, method="highs")
    if r.status != 0:
        return None
    x = r.x
    P = np.array([[x[iP(g, t)] for t in range(H)] for g in range(ng)])
    R = np.array([[x[iR(g, t)] for t in range(H)] for g in range(ng)])
    eprice = r.eqlin.marginals * 60.0 / DT              # $/MWh
    rprice = -r.ineqlin.marginals[:H] * 60.0 / DT       # $/MW-h
    return P, R, eprice, rprice, r.fun


# Myopic: solve one interval at a time, carry the dispatch forward
myo_P, myo_E, myo_R, myo_cost = [], [], [], 0.0
p_prev = P0.copy()
for t in range(T):
    out = sced(DEMAND[t:t + 1], p_prev, 1)
    if out is None:
        print(f"  myopic SCED infeasible at interval {t}")
        break
    P, R, e, rp, cost = out
    myo_P.append(P[:, 0]); myo_E.append(e[0]); myo_R.append(rp[0]); myo_cost += cost
    p_prev = P[:, 0]
myo_P = np.array(myo_P).T
# Look-ahead: one solve over the hour (perfect foresight of the demand forecast)
la_P, la_R, la_E, la_RP, la_cost = sced(DEMAND, P0, T)
print("  demand MW      :", np.round(DEMAND, 0))
print("  myopic price   :", np.round(myo_E, 1))
print("  myopic res pr  :", np.round(myo_R, 1))
print("  lookahead price:", np.round(la_E, 1))
print("  lookahead r pr :", np.round(la_RP, 1))
print("  myopic coal    :", np.round(myo_P[0], 1))
print("  lookahead coal :", np.round(la_P[0], 1))
print("  myopic peaker  :", np.round(myo_P[2], 1))
print("  lookahead peak :", np.round(la_P[2], 1))
print(f"  hour cost: myopic ${myo_cost:,.0f}, look-ahead ${la_cost:,.0f}, "
      f"saving ${myo_cost - la_cost:,.0f} ({(1 - la_cost / myo_cost) * 100:.1f}%)")
print(f"  peaker energy: myopic {myo_P[2].sum() * DT / 60:.1f} MWh, look-ahead {la_P[2].sum() * DT / 60:.1f} MWh")
print(f"  max price: myopic {max(myo_E):.1f}, look-ahead {max(la_E):.1f}")

# ---------------------------------------------------------------------------
# 8. ML proxy for DC OPF
# ---------------------------------------------------------------------------
print("\n== Example 7.6: neural network proxy for DC OPF")
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(7)
N = 3000
L2s = rng.uniform(0, 80, N)       # load at bus 2
L3s = rng.uniform(60, 220, N)     # load at bus 3
Xs, Ys, LMPs = [], [], []
for l2, l3 in zip(L2s, L3s):
    s = dcopf_ptdf([0.0, l2, l3])
    if s is None:
        continue
    Xs.append([l2, l3]); Ys.append(s["p"]); LMPs.append(s["lmp"])
Xs, Ys, LMPs = np.array(Xs), np.array(Ys), np.array(LMPs)
print(f"  solved {len(Xs)} feasible OPF samples of {N}")
ntr = int(0.8 * len(Xs))
sx = StandardScaler().fit(Xs[:ntr])
mlp = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=3000, random_state=0, tol=1e-6)
mlp.fit(sx.transform(Xs[:ntr]), Ys[:ntr])
Xt, Yt = Xs[ntr:], Ys[ntr:]
Yp = mlp.predict(sx.transform(Xt))
mae = np.abs(Yp - Yt).mean()
print(f"  test MAE on dispatch: {mae:.2f} MW (mean dispatch {Yt.mean():.1f} MW)")


def check(pvec, loads):
    """Return power-balance mismatch and worst line overload (MW) of a dispatch."""
    inj = Gmap @ pvec - np.array([0.0, loads[0], loads[1]])
    mism = inj.sum()
    flow = PTDF @ inj
    over = np.max(np.abs(flow) - RATE)
    lim = [pvec[i] - GENS[i]["pmax"] for i in range(NG)] + [GENS[i]["pmin"] - pvec[i] for i in range(NG)]
    return mism, over, max(lim)


raw = np.array([check(Yp[i], Xt[i]) for i in range(len(Xt))])
for tol_ in (1.0, 0.1, 0.01):
    v_ = np.mean((np.abs(raw[:, 0]) > tol_) | (raw[:, 1] > tol_) | (raw[:, 2] > tol_)) * 100
    print(f"  raw predictions violating a limit by more than {tol_} MW: {v_:.1f}%")
tol = 0.1
raw_bal = np.mean(np.abs(raw[:, 0]) > tol) * 100
raw_line = np.mean(raw[:, 1] > tol) * 100
raw_any = np.mean((np.abs(raw[:, 0]) > tol) | (raw[:, 1] > tol) | (raw[:, 2] > tol)) * 100
print(f"  raw predictions: balance error >0.1 MW in {raw_bal:.1f}%, line overload >0.1 MW in {raw_line:.1f}%,"
      f" any violation in {raw_any:.1f}%")

# Repair 1: naive. Put the whole mismatch on the slack generator (G3 at bus 3)
naive = Yp.copy()
for i in range(len(Xt)):
    mism = check(naive[i], Xt[i])[0]
    naive[i, 2] -= mism
rn = np.array([check(naive[i], Xt[i]) for i in range(len(Xt))])
naive_line = np.mean(rn[:, 1] > tol) * 100
naive_any = np.mean((np.abs(rn[:, 0]) > tol) | (rn[:, 1] > tol) | (rn[:, 2] > tol)) * 100
print(f"  slack repair: line overload >0.1 MW in {naive_line:.1f}%, any violation {naive_any:.1f}%")


# Repair 2: projection. Minimise |p - p_hat|_1 subject to the OPF constraints (a small LP)
def project(phat, loads):
    ng = NG
    # variables p (ng), d+ (ng), d- (ng); p - phat = d+ - d-
    c = np.concatenate([np.zeros(ng), np.ones(ng), np.ones(ng)])
    A_eq = np.zeros((1 + ng, 3 * ng)); b_eq = np.zeros(1 + ng)
    A_eq[0, :ng] = 1.0; b_eq[0] = loads.sum()
    for g in range(ng):
        A_eq[1 + g, g] = 1.0; A_eq[1 + g, ng + g] = -1.0; A_eq[1 + g, 2 * ng + g] = 1.0
        b_eq[1 + g] = phat[g]
    lb = np.array([0.0, loads[0], loads[1]])
    f0_ = -PTDF @ lb
    A_ub = np.vstack([np.hstack([S, np.zeros((NL, 2 * ng))]), np.hstack([-S, np.zeros((NL, 2 * ng))])])
    b_ub = np.concatenate([RATE - f0_, RATE + f0_])
    bounds = [(g["pmin"], g["pmax"]) for g in GENS] + [(0, None)] * (2 * ng)
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    return r.x[:ng]


proj = np.array([project(Yp[i], Xt[i]) for i in range(len(Xt))])
rp_ = np.array([check(proj[i], Xt[i]) for i in range(len(Xt))])
proj_any = np.mean((np.abs(rp_[:, 0]) > 1e-3) | (rp_[:, 1] > 1e-3) | (rp_[:, 2] > 1e-3)) * 100
costs = np.array([g["cost"] for g in GENS])
opt_cost = Yt @ costs
proj_gap = (proj @ costs - opt_cost) / opt_cost * 100
naive_gap = (naive @ costs - opt_cost) / opt_cost * 100
print(f"  projection repair: any violation {proj_any:.2f}%; cost gap mean {proj_gap.mean():.3f}%, "
      f"95th pct {np.percentile(proj_gap, 95):.3f}%, max {proj_gap.max():.3f}%")
print(f"  slack repair cost gap: mean {naive_gap.mean():.3f}%")
# Where do the violations sit? fraction of test cases with a binding line at the optimum
opt_flows = np.array([PTDF @ (Gmap @ Yt[i] - np.array([0, Xt[i][0], Xt[i][1]])) for i in range(len(Xt))])
binding = np.mean(np.any(np.abs(np.abs(opt_flows) - RATE) < 1e-3, axis=1)) * 100
print(f"  test cases with a binding line at the true optimum: {binding:.1f}%")

# LMP regime classification from the price data: how many distinct price vectors?
uniq = np.unique(np.round(LMPs, 2), axis=0)
print(f"  distinct LMP vectors across {len(LMPs)} samples: {len(uniq)}")
for u_ in uniq:
    share = np.mean(np.all(np.round(LMPs, 2) == u_, axis=1)) * 100
    print(f"    {u_}  {share:.1f}%")

# ---------------------------------------------------------------------------
# 9. Figures
# ---------------------------------------------------------------------------
if MAKE_FIGS:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
    from bookstyle import apply, save, COLORS, FULL
    apply()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal"})
    D_, A_, M_, G1, G2, F_ = (COLORS[k] for k in ["dark", "accent", "mid", "gray1", "gray2", "fill"])

    # Figure 7.1: 3-bus network with dispatch, flows, and LMPs
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off"); ax.grid(False)
    pos = {0: (1.6, 4.6), 1: (8.4, 4.6), 2: (5.0, 1.0)}
    names = ["Bus 1", "Bus 2", "Bus 3"]
    for k, (i, j) in enumerate(LINES):
        (x1, y1), (x2, y2) = pos[i], pos[j]
        col = A_ if k == 1 else D_
        lw = 2.6 if k == 1 else 1.4
        ax.plot([x1, x2], [y1, y2], color=col, lw=lw, ls="-", solid_capstyle="round", zorder=1)
        fl = b["flow"][k]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if fl < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
        ax.add_patch(FancyArrowPatch((mx - (x2 - x1) * 0.06, my - (y2 - y1) * 0.06),
                                     (mx + (x2 - x1) * 0.06, my + (y2 - y1) * 0.06),
                                     arrowstyle="-|>", mutation_scale=12, color=col, zorder=3))
        off = {0: (0, 0.35), 1: (-1.35, -0.1), 2: (1.35, -0.1)}[k]
        tag = f"L{k+1}: {abs(fl):.0f} / {RATE[k]:.0f} MW"
        if k == 1:
            tag += "\n(binding)"
        ax.text(mx + off[0], my + off[1], tag, ha="center", va="center", fontsize=7.5,
                color=col, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    info = {0: f"G1: {b['p'][0]:.0f} MW at \\$10\nLMP \\${b['lmp'][0]:.0f}/MWh",
            1: f"G2: {b['p'][1]:.0f} MW at \\$30\nLMP \\${b['lmp'][1]:.0f}/MWh",
            2: f"Load 180 MW; G3 idle (\\$80)\nLMP \\${b['lmp'][2]:.0f}/MWh"}
    for n, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), 0.32, fc=F_, ec=D_, lw=1.2, zorder=4))
        ax.text(x, y, str(n + 1), ha="center", va="center", fontsize=9, fontweight="bold", color=D_, zorder=5)
        dy = 0.75 if n < 2 else -0.75
        ax.text(x, y + dy, info[n], ha="center", va="center", fontsize=7.5, color=D_)
    ax.text(5.0, 5.75, "Equal line reactances (0.1 pu); reference bus 3", ha="center", fontsize=7, color=D_)
    save(fig, "fig_07_01", chapter=7)

    # Figure 7.2: LMP against load
    fig, ax = plt.subplots(figsize=FULL)
    ok = ~np.isnan(sweep[:, 1])
    ax.plot(sweep[ok, 0], sweep[ok, 3], color=A_, ls="-", lw=1.8, label="Bus 3 (load)")
    ax.plot(sweep[ok, 0], sweep[ok, 2], color=D_, ls="--", label="Bus 2 (G2)")
    ax.plot(sweep[ok, 0], sweep[ok, 1], color=G1, ls=":", lw=1.8, label="Bus 1 (G1)")
    for xv in (150, 250):
        ax.axvline(xv, color=G2, lw=0.8)
    ymax = 95
    ax.text(75, ymax - 8, "Uncongested\none price", ha="center", fontsize=7, color=D_)
    ax.text(200, ymax - 8, "L2 binding\nG1 and G2 marginal", ha="center", fontsize=7, color=D_)
    ax.text(300, ymax - 8, "G2 at limit\nG3 marginal", ha="center", fontsize=7, color=D_)
    ax.set_xlim(10, sweep[ok, 0].max()); ax.set_ylim(0, ymax)
    ax.set_xlabel("Load at bus 3 (MW)"); ax.set_ylabel("LMP ($/MWh)")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.55))
    save(fig, "fig_07_02", chapter=7)

    # Figure 7.5: settlement and hedging
    fig, (a1, a2) = plt.subplots(1, 2, figsize=FULL, gridspec_kw=dict(width_ratios=[1, 1.2]))
    bars = [load_pay, gen_rev, gen_cost, rent]
    labels = ["Load\npayment", "Generator\nrevenue", "Generator\ncost", "Congestion\nrent"]
    cols = [D_, M_, G2, A_]
    a1.bar(labels, bars, color=cols, edgecolor=D_, lw=0.6)
    for i, v in enumerate(bars):
        a1.text(i, v + 150, f"${v:,.0f}", ha="center", fontsize=7)
    a1.set_ylabel("$ per hour"); a1.set_ylim(0, 10500); a1.set_title("Settlement at 180 MW")
    a1.tick_params(axis="x", labelsize=6.5)
    exp = strike * q
    cases = ["Expected", "CfD only", "CfD + FTR"]
    vals = [exp, load_spot + cfd_to_g1_from_load, load_spot + cfd_to_g1_from_load - ftr]
    a2.bar(cases, vals, color=[G2, A_, D_], edgecolor=D_, lw=0.6)
    for i, v in enumerate(vals):
        a2.text(i, v + 80, f"${v:,.0f}", ha="center", fontsize=7)
    a2.set_ylabel("Load's cost for 100 MWh ($)"); a2.set_ylim(0, 6800)
    a2.set_title("Hedging 100 MW at a \\$20 strike")
    a2.tick_params(axis="x", labelsize=6.5)
    save(fig, "fig_07_05", chapter=7)

    # Figure 7.4: market timeline (two settlements)
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    ax.set_xlim(0, 12); ax.set_ylim(0.1, 5.35); ax.axis("off"); ax.grid(False)
    boxes = [
        (0.2, 3.4, 2.6, 1.8, "Day-ahead market\nOffers, bids, virtuals\nSCUC + SCED\nHourly or 15-min LMPs", D_),
        (3.2, 3.4, 2.6, 1.8, "Reliability\ncommitment (RUC)\nForecast load,\nextra units only", M_),
        (6.2, 3.4, 2.6, 1.8, "Real-time market\nSCED every 5 min\nEnergy + reserves\nReal-time LMPs", D_),
        (9.2, 3.4, 2.6, 1.8, "Control\nAGC every few s\nRegulation\nreserve", G1),
    ]
    for x, y, w, h, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=F_, ec=col, lw=1.2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.2, color=D_)
    for x in (2.8, 5.8, 8.8):
        ax.add_patch(FancyArrowPatch((x + 0.02, 4.3), (x + 0.38, 4.3), arrowstyle="-|>",
                                     mutation_scale=10, color=G1, lw=1.2))
    ax.text(1.5, 2.95, "Day before (D-1)", ha="center", fontsize=7, color=G1)
    ax.text(4.5, 2.95, "D-1 evening", ha="center", fontsize=7, color=G1)
    ax.text(7.5, 2.95, "Operating day", ha="center", fontsize=7, color=G1)
    ax.text(10.5, 2.95, "Seconds", ha="center", fontsize=7, color=G1)
    ax.add_patch(FancyBboxPatch((0.2, 0.3), 11.6, 1.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=A_, lw=1.2))
    ax.text(6.0, 1.75, "Two-settlement rule", ha="center", fontsize=8, color=A_, fontweight="bold")
    ax.text(6.0, 0.95, "Settlement = DA quantity x DA LMP  +  (actual - DA quantity) x RT LMP\n"
            "A forward position is paid at the DA price; only the deviation meets the RT price.",
            ha="center", va="center", fontsize=7.2, color=D_)
    save(fig, "fig_07_04", chapter=7)

    # Figure 7.3: SCED myopic against look-ahead
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 4.0), sharex=True)
    tt = np.append(t_min, 60.0)                     # interval starts plus the closing point
    ext = lambda v: np.append(v, v[-1])
    a1.step(tt, ext(DEMAND), where="post", color=G1, lw=1.2, label="Demand")
    a1.step(tt, ext(myo_P[0]), where="post", color=A_, ls="-", lw=1.4, label="Coal, myopic")
    a1.step(tt, ext(la_P[0]), where="post", color=D_, ls="--", lw=1.4, label="Coal, look-ahead")
    a1.step(tt, ext(myo_P[2]), where="post", color=A_, ls=":", lw=1.4, label="Peaker, myopic")
    a1.step(tt, ext(la_P[2]), where="post", color=D_, ls="-.", lw=1.2, label="Peaker, look-ahead")
    a1.set_ylabel("MW"); a1.legend(ncol=3, loc="upper left", fontsize=6.3, bbox_to_anchor=(0, 1.25))
    a2.step(tt, ext(np.array(myo_E)), where="post", color=A_, lw=1.6, label="Energy price, myopic")
    a2.step(tt, ext(np.array(la_E)), where="post", color=D_, ls="--", lw=1.6, label="Energy price, look-ahead")
    a2.set_ylabel("$/MWh"); a2.set_xlabel("Minutes into the hour")
    a2.legend(loc="upper left", fontsize=6.5)
    a2.set_xticks(np.arange(0, 61, 10)); a2.set_xlim(0, 60)
    save(fig, "fig_07_03", chapter=7)

    # Figure 7.6: ML proxy feasibility
    fig, (a1, a2) = plt.subplots(1, 2, figsize=FULL)
    a1.scatter(Yt[:, 0], Yp[:, 0], s=4, color=D_, alpha=0.5, label="G1")
    a1.scatter(Yt[:, 1], Yp[:, 1], s=4, color=G1, alpha=0.5, marker="^", label="G2")
    lim_ = [0, 210]
    a1.plot(lim_, lim_, color=A_, lw=0.8)
    a1.set_xlim(lim_); a1.set_ylim(lim_)
    a1.set_xlabel("Optimal dispatch (MW)"); a1.set_ylabel("Network prediction (MW)")
    a1.set_title(f"Prediction error: MAE {mae:.2f} MW"); a1.legend(loc="upper left")
    cats = ["Raw\nprediction", "Slack\nrepair", "Projection\nrepair"]
    vals = [raw_any, naive_any, proj_any]
    a2.bar(cats, vals, color=[A_, M_, D_], edgecolor=D_, lw=0.6)
    for i, v in enumerate(vals):
        a2.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=7)
    a2.set_ylabel("Test cases violating balance or a limit (%)"); a2.set_ylim(0, 105)
    a2.set_title("Balance or limit violations (tolerance 0.1 MW)")
    save(fig, "fig_07_06", chapter=7)
    print("\nFigures written to images/ch07/")
