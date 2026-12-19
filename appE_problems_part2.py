"""Companion script for the online instructor pack (online/instructor-pack.md), practice problems with answers (part 2).

Computes every answer to problems E.7.1 to E.10.8 (Chapters 7, 8, 9 and 10).
One function per problem; each prints its final answers. Run with
    python3 companion/appE_problems_part2.py

Requires numpy and scipy. All data are synthetic.
"""
from math import comb

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, linprog
from scipy.stats import chi2


def hdr(t):
    print("\n" + t)
    print("-" * len(t))


# ===========================================================================
# Shared helpers
# ===========================================================================
def ptdf(lines, x, nb, ref):
    """PTDF[l, n]: MW on line l per MW injected at bus n, withdrawn at ref (zero-based)."""
    A = np.zeros((len(lines), nb))
    for k, (i, j) in enumerate(lines):
        A[k, i], A[k, j] = 1.0, -1.0
    Bd = np.diag(1.0 / np.asarray(x))
    B = A.T @ Bd @ A
    keep = [n for n in range(nb) if n != ref]
    Xr = np.zeros((nb, nb))
    Xr[np.ix_(keep, keep)] = np.linalg.inv(B[np.ix_(keep, keep)])
    return Bd @ A @ Xr


def lodf(P, lines):
    """LODF[l, c]: share of pre-outage flow on line c that moves to line l."""
    nl = len(lines)
    L = np.zeros((nl, nl))
    for c, (i, j) in enumerate(lines):
        pc = P[:, i] - P[:, j]
        L[:, c] = pc / (1.0 - pc[c])
        L[c, c] = -1.0
    return L


def dcopf(P, gens, load, rate, extra_A=None, extra_b=None):
    """PTDF-form DC OPF. gens: list of (bus, cost, pmin, pmax). Returns p, flows, cost, lmp."""
    ng, nl = len(gens), P.shape[0]
    c = np.array([g[1] for g in gens])
    Gm = np.zeros((P.shape[1], ng))
    for k, g in enumerate(gens):
        Gm[g[0], k] = 1.0
    A_flow = P @ Gm
    base = P @ load
    A_ub = np.vstack([A_flow, -A_flow])
    b_ub = np.concatenate([rate + base, rate - base])
    if extra_A is not None:
        A_ub = np.vstack([A_ub, extra_A])
        b_ub = np.concatenate([b_ub, extra_b])
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, ng)), b_eq=[load.sum()],
                bounds=[(g[2], g[3]) for g in gens], method="highs")
    assert r.status == 0, r.message
    flows = A_flow @ r.x - base
    return r.x, flows, r.fun, r


def lmp_by_perturbation(solve, load, eps=1e-3):
    """LMP at each bus as the cost of 1 MW more load there (finite difference)."""
    c0 = solve(load)
    out = []
    for n in range(len(load)):
        d = load.copy()
        d[n] += eps
        out.append((solve(d) - c0) / eps)
    return np.array(out)


def binom_copt(n, size, q):
    """Capacity states of n identical units: dict available MW -> probability."""
    return {size * (n - k): comb(n, k) * q**k * (1 - q) ** (n - k) for k in range(n + 1)}


def convolve(table, size, q):
    out = {}
    for cap, p in table.items():
        out[cap + size] = out.get(cap + size, 0.0) + p * (1 - q)
        out[cap] = out.get(cap, 0.0) + p * q
    return out


def lolp_eu(table, load):
    lolp = sum(p for cap, p in table.items() if cap < load - 1e-9)
    eu = sum(p * (load - cap) for cap, p in table.items() if cap < load - 1e-9)
    return lolp, eu


# ===========================================================================
# Chapter 7
# ===========================================================================
def e7_1():
    hdr("E.7.1 Two-settlement")
    da_q, da_p, rt_q, rt_p = 120.0, 36.0, 95.0, 58.0
    rev = da_q * da_p + (rt_q - da_q) * rt_p
    print(f"(a) wind farm revenue = {da_q*da_p:.0f} + ({rt_q-da_q:.0f})({rt_p:.0f}) = ${rev:,.0f}")
    v = 40.0
    print(f"(b) virtual buy 40 MW: profit = ${v*(rt_p-da_p):,.0f}")
    print(f"(c) with RT at $29: profit = ${v*(29.0-da_p):,.0f}")


def e7_2():
    hdr("E.7.2 LMP from duals")
    lam = 58.0
    mu = np.array([40.0, 25.0])
    PT = np.array([[0.55, 0.20, -0.15, 0.0],
                   [0.10, 0.40, 0.30, 0.0]])
    lmp_a = lam - PT[0] * mu[0]
    lmp_ab = lam - PT.T @ mu
    print("(a) line A only :", np.round(lmp_a, 2))
    print("(b) lines A and B:", np.round(lmp_ab, 2))
    print("    congestion components (b):", np.round(lmp_ab - lam, 2))


def e7_3():
    hdr("E.7.3 CfD and FTR")
    q, strike = 150.0, 48.0
    for name, la, lb in [("hour 1", 30.0, 72.0), ("hour 2", 55.0, 41.0)]:
        market = q * lb
        cfd = q * (strike - la)           # load pays generator (negative: generator pays load)
        ftr_obl = q * (lb - la)
        ftr_opt = max(0.0, ftr_obl)
        print(f"{name}: market {market:,.0f}, CfD {cfd:+,.0f}, cost without FTR {market+cfd:,.0f}; "
              f"FTR obligation pays {ftr_obl:+,.0f} -> {market+cfd-ftr_obl:,.0f}; "
              f"FTR option pays {ftr_opt:,.0f} -> {market+cfd-ftr_opt:,.0f}")
    print(f"intended cost = {q*strike:,.0f} $/h")


TRI_LINES = [(0, 1), (0, 2), (1, 2)]       # L1: 1-2, L2: 1-3, L3: 2-3
TRI_X = [0.2, 0.1, 0.1]


def e7_4():
    hdr("E.7.4 Three-bus DC OPF, unequal reactances")
    P = ptdf(TRI_LINES, TRI_X, 3, 2)
    print("PTDF (rows L1, L2, L3; columns bus 1, 2, 3):\n", np.round(P, 4))
    gens = [(0, 15.0, 0, 300), (1, 40.0, 0, 250)]
    rate = np.array([150.0, 120.0, 250.0])
    load = np.array([0.0, 0.0, 220.0])
    p, f, cost, r = dcopf(P, gens, load, rate)
    lmp = lmp_by_perturbation(lambda d: dcopf(P, gens, d, rate)[2], load)
    print(f"dispatch G1 {p[0]:.1f}, G2 {p[1]:.1f} MW; flows L1 {f[0]:.1f}, L2 {f[1]:.1f}, L3 {f[2]:.1f} MW")
    print(f"cost {cost:,.0f} $/h; copper plate {220*15:,.0f} $/h")
    print("LMPs:", np.round(lmp, 2))
    mu = (lmp[2] - lmp[0]) / P[1, 0]
    print(f"lambda {lmp[2]:.2f}, L2 dual {mu:.2f} $/MWh")


def e7_5():
    hdr("E.7.5 Settlement, congestion rent, FTR feasibility")
    lmp = np.array([15.0, 40.0, 52.5])
    g1, g2, d3, f2, mu = 130.0, 90.0, 220.0, 120.0, 50.0
    pay, rev = d3 * lmp[2], g1 * lmp[0] + g2 * lmp[1]
    print(f"(a) load pays {pay:,.0f}, generators receive {rev:,.0f}, rent {pay-rev:,.0f} $/h; "
          f"dual x flow = {mu*f2:,.0f}")
    ftr13 = f2 / 0.75
    print(f"(b) largest 1->3 FTR = {ftr13:.0f} MW, payout {ftr13*(lmp[2]-lmp[0]):,.0f} $/h")
    ftr23 = 60.0
    ftr13b = (f2 - 0.25 * ftr23) / 0.75
    payout = ftr13b * (lmp[2] - lmp[0]) + ftr23 * (lmp[2] - lmp[1])
    print(f"(c) with 60 MW 2->3 FTR: 1->3 limit {ftr13b:.0f} MW, total payout {payout:,.0f} $/h")


def e7_6():
    hdr("E.7.6 Myopic and look-ahead dispatch, 15-minute blocks")
    D = np.array([450.0, 450.0, 640.0, 640.0])
    cost = np.array([25.0, 60.0, 120.0])
    pmin = np.array([200.0, 0.0, 0.0])
    pmax = np.array([500.0, 300.0, 150.0])
    ramp = np.array([75.0, 120.0, 150.0])     # MW per 15-minute block
    T, G, h = 4, 3, 0.25

    def idx(t, g):
        return t * G + g

    # myopic: block by block
    prev, tot_m, rows = None, 0.0, []
    for t in range(T):
        b = []
        for g in range(G):
            lo, hi = pmin[g], pmax[g]
            if prev is not None:
                lo, hi = max(lo, prev[g] - ramp[g]), min(hi, prev[g] + ramp[g])
            b.append((lo, hi))
        r = linprog(cost, A_eq=np.ones((1, G)), b_eq=[D[t]], bounds=b, method="highs")
        assert r.status == 0
        prev = r.x
        rows.append(r.x.copy())
        tot_m += r.fun * h
    print("myopic dispatch (coal, gas, peaker) by block:")
    for t, x in enumerate(rows):
        print(f"  block {t+1}: {np.round(x, 1)}  {cost @ x * h:,.1f} $")
    print(f"myopic cost = ${tot_m:,.1f}")

    # look-ahead: one LP
    c = np.tile(cost * h, T)
    A_eq = np.zeros((T, T * G))
    for t in range(T):
        for g in range(G):
            A_eq[t, idx(t, g)] = 1.0
    A_ub, b_ub = [], []
    for t in range(1, T):
        for g in range(G):
            a = np.zeros(T * G)
            a[idx(t, g)], a[idx(t - 1, g)] = 1.0, -1.0
            A_ub += [a, -a]
            b_ub += [ramp[g], ramp[g]]
    r = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=D,
                bounds=[(pmin[g], pmax[g]) for _ in range(T) for g in range(G)], method="highs")
    assert r.status == 0
    X = r.x.reshape(T, G)
    print("look-ahead dispatch:")
    for t in range(T):
        print(f"  block {t+1}: {np.round(X[t], 1)}  {cost @ X[t] * h:,.1f} $")
    print(f"look-ahead cost = ${r.fun:,.1f}; saving ${tot_m - r.fun:,.1f} ({100*(tot_m-r.fun)/tot_m:.2f}%)")


def e7_7():
    hdr("E.7.7 Price regimes against load")
    P = ptdf(TRI_LINES, TRI_X, 3, 2)
    gens = [(0, 15.0, 0, 300), (1, 40.0, 0, 250), (2, 95.0, 0, 100)]
    rate = np.array([150.0, 120.0, 250.0])
    d_a = 120.0 / P[1, 0]
    p1_b = (120.0 - P[1, 1] * 250.0) / P[1, 0]
    d_b = p1_b + 250.0
    d_max = d_b + 100.0
    print(f"L2 binds from D = {d_a:.1f} MW; G2 at maximum from D = {d_b:.2f} MW (G1 = {p1_b:.2f}); "
          f"largest load {d_max:.2f} MW")
    for d in [100.0, 250.0, 400.0]:
        load = np.array([0.0, 0.0, d])
        p, f, cost, _ = dcopf(P, gens, load, rate)
        lmp = lmp_by_perturbation(lambda dd: dcopf(P, gens, dd, rate)[2], load)
        mu = (lmp[2] - lmp[0]) / P[1, 0]
        print(f"D = {d:.0f}: dispatch {np.round(p, 2)}, LMP {np.round(lmp, 2)}, L2 dual {mu:.2f}, "
              f"cost {cost:,.1f}")
    # checks either side of the breakpoints, and infeasibility above the maximum
    for d in [d_a - 1, d_a + 1, d_b - 1, d_b + 1]:
        load = np.array([0.0, 0.0, d])
        lmp = lmp_by_perturbation(lambda dd: dcopf(P, gens, dd, rate)[2], load)
        print(f"  check D = {d:.2f}: LMP {np.round(lmp, 2)}")


def e7_8():
    hdr("E.7.8 Preventive SCOPF")
    P = ptdf(TRI_LINES, TRI_X, 3, 2)
    L = lodf(P, TRI_LINES)
    print("LODF:\n", np.round(L, 3))
    gens = [(0, 15.0, 0, 300), (1, 40.0, 0, 250), (2, 95.0, 0, 100)]
    rate = np.array([150.0, 120.0, 250.0])

    def solve(load, emerg, secure=True, full=False):
        ng = len(gens)
        Gm = np.zeros((3, ng))
        for k, g in enumerate(gens):
            Gm[g[0], k] = 1.0
        A0, base0 = P @ Gm, P @ load
        eA, eb = [], []
        if secure:
            for c in range(3):
                for l in range(3):
                    if l == c:
                        continue
                    a = A0[l] + L[l, c] * A0[c]
                    b0 = base0[l] + L[l, c] * base0[c]
                    eA += [a, -a]
                    eb += [emerg[l] + b0, emerg[l] - b0]
        res = dcopf(P, gens, load, rate, np.array(eA) if eA else None, np.array(eb) if eA else None)
        return res if full else res[2]

    load = np.array([0.0, 60.0, 200.0])
    emerg = 1.2 * rate
    p0, f0, c0, _ = solve(load, emerg, secure=False, full=True)
    print(f"(a) base-case OPF: dispatch {np.round(p0, 1)}, flows {np.round(f0, 1)}, cost {c0:,.0f} $/h")
    for c in range(3):
        post = f0 + L[:, c] * f0[c]
        post[c] = 0.0
        print(f"    loss of L{c+1}: post flows {np.round(post, 1)}, loading % {np.round(100*np.abs(post)/emerg, 1)}")
    p, f, c1, _ = solve(load, emerg, full=True)
    print(f"(b) SCOPF: dispatch {np.round(p, 1)}, base flows {np.round(f, 1)}, cost {c1:,.0f} $/h, "
          f"security cost {c1-c0:,.0f} $/h")
    for c in range(3):
        post = f + L[:, c] * f[c]
        post[c] = 0.0
        print(f"    loss of L{c+1}: post flows {np.round(post, 1)}")
    lmp = lmp_by_perturbation(lambda d: solve(d, emerg), load)
    lmp_dn = -lmp_by_perturbation(lambda d: solve(d, emerg), load, eps=-1e-3) * -1
    print("(c) LMPs (1 MW more):", np.round(lmp, 2), " (1 MW less):", np.round(lmp_dn, 2))
    # (d) smallest L2 emergency rating with no peaker
    def g3_out(e2):
        em = emerg.copy()
        em[1] = e2
        return solve(load, em, full=True)[0][2]
    e2 = brentq(lambda e: g3_out(e) - 1e-6, 144.0, 260.0)
    em = emerg.copy()
    em[1] = 200.0
    pd, fd, cd, _ = solve(load, em, full=True)
    print(f"(d) G3 reaches zero at L2 emergency rating {e2:.1f} MW; at 200 MW: dispatch {np.round(pd, 1)}, "
          f"cost {cd:,.0f} $/h")


# ===========================================================================
# Chapter 8
# ===========================================================================
def e8_1():
    hdr("E.8.1 COPT of four 250 MW units")
    t = binom_copt(4, 250, 0.04)
    cum = 0.0
    for cap in sorted(t):
        cum += t[cap]
    c = 1.0
    for cap in sorted(t, reverse=True):
        print(f"  {cap:5d} MW  p = {t[cap]:.6f}  P(at or below) = {c:.6f}")
        c -= t[cap]
    lolp, eu = lolp_eu(t, 700.0)
    print(f"LOLP at 700 MW = {lolp:.6f} ({100*lolp:.3f}%), EU = {eu:.3f} MWh")


def e8_2():
    hdr("E.8.2 Distribution indices")
    n = 6500
    ev = [(6500, 48), (1300, 135), (240, 300), (2100, 62)]
    ci = sum(c for c, _ in ev)
    cm = sum(c * d for c, d in ev)
    saifi, saidi = ci / n, cm / n
    print(f"customer interruptions {ci}, customer-minutes {cm}")
    print(f"SAIFI {saifi:.3f}, SAIDI {saidi:.1f} min, CAIDI {saidi/saifi:.1f} min, "
          f"ASAI {1 - saidi/(8760*60):.6f}")
    print(f"MAIFI = {15600/n:.2f}")


def e8_3():
    hdr("E.8.3 Optimal LOLE from VoLL")
    fc, voll = 84000.0, 12000.0
    lole = fc / voll
    print(f"(a) optimal LOLE = {lole:.1f} h/yr, LOLP = {100*lole/8760:.4f}%")
    print(f"(b) India 0.2% = {0.002*8760:.2f} h/yr; implied VoLL = {fc/(0.002*8760):,.0f} $/MWh")
    print(f"(c) VoLL for 2.4 h/yr = {fc/2.4:,.0f} $/MWh")


def e8_4():
    hdr("E.8.4 COPT by convolution, unequal units")
    t = {0: 1.0}
    for _ in range(2):
        t = convolve(t, 500, 0.06)
    for _ in range(3):
        t = convolve(t, 200, 0.03)
    c = 1.0
    for cap in sorted(t, reverse=True):
        print(f"  {cap:5d} MW  p = {t[cap]:.6f}  P(at or below) = {c:.6f}")
        c -= t[cap]
    blocks = [(1250.0, 5), (1050.0, 9), (800.0, 10)]
    lole = eens = energy = 0.0
    for load, hrs in blocks:
        lp, eu = lolp_eu(t, load)
        print(f"  load {load:.0f} MW x {hrs} h: LOLP {lp:.6f}, EU {eu:.3f} MWh/h")
        lole += hrs * lp
        eens += hrs * eu
        energy += hrs * load
    print(f"LOLE {lole:.4f} h/day, EENS {eens:.1f} MWh, energy {energy:.0f} MWh, NENS {100*eens/energy:.3f}%")
    print(f"reserve margin {100*(1600-1250)/1250:.1f}%")


def e8_5():
    hdr("E.8.5 Major event day")
    n = 8000
    ev = [("cable joint", 2400, 150), ("transformer", 180, 320), ("cyclone", 8000, 540),
          ("tree contact", 3100, 70), ("planned overrun", 600, 95)]
    alpha, beta = 0.6, 1.6
    tmed = np.exp(alpha + 2.5 * beta)
    print(f"T_MED = exp({alpha} + 2.5 x {beta}) = {tmed:.1f} min")
    for name, c, d in ev:
        print(f"  {name}: daily SAIDI {c*d/n:.2f} min -> {'MED' if c*d/n > tmed else 'normal'}")
    def idx(events):
        ci = sum(c for _, c, _ in events)
        cm = sum(c * d for _, c, d in events)
        return ci, cm, ci / n, cm / n, cm / ci
    for label, events in [("all", ev), ("without MED", [e for e in ev if e[1] * e[2] / n <= tmed])]:
        ci, cm, saifi, saidi, caidi = idx(events)
        print(f"{label}: CI {ci}, CMI {cm}, SAIFI {saifi:.3f}, SAIDI {saidi:.1f} min, CAIDI {caidi:.1f} min")
    cm_all = idx(ev)[1]
    print(f"cyclone share of customer-minutes = {100*8000*540/cm_all:.1f}%")


def e8_6():
    hdr("E.8.6 One candidate line")
    r, n = 0.08, 40
    crf = r * (1 + r) ** n / ((1 + r) ** n - 1)
    capex = 120e6
    annual = capex * (crf + 0.04)
    print(f"CRF = {crf:.5f}; annual charge = ${annual/1e6:.3f} M")
    blocks = [(600.0, 1500), (450.0, 4000), (280.0, 3260)]
    cheap, dear = 20.0, 32.0

    def op_cost(limit):
        tot = moved = 0.0
        for load, hrs in blocks:
            imp = min(load, limit)
            tot += hrs * (imp * cheap + (load - imp) * dear)
            moved += hrs * imp
        return tot, moved
    c0, m0 = op_cost(300.0)
    c1, m1 = op_cost(600.0)
    print(f"operating cost without {c0/1e6:.2f} M, with {c1/1e6:.2f} M, saving {(c0-c1)/1e6:.2f} M "
          f"on {m1-m0:,.0f} MWh")
    print(f"net benefit = {(c0-c1-annual)/1e6:.3f} M per year")
    print(f"break-even spread = {annual/(m1-m0):.2f} $/MWh")


def e8_7():
    hdr("E.8.7 Equivalent firm capacity of solar")
    t = binom_copt(10, 100, 0.05)
    blocks = [("night", 540.0, 8, 0.0), ("morning", 700.0, 5, 0.45),
              ("afternoon", 880.0, 5, 0.60), ("evening", 790.0, 6, 0.0)]

    def lole(solar=0.0, firm=0.0, show=False):
        tot = 0.0
        for name, load, hrs, cf in blocks:
            net = load - solar * cf - firm
            lp = lolp_eu(t, net)[0]
            if show:
                print(f"    {name}: net {net:.1f} MW, LOLP {lp:.6f}")
            tot += hrs * lp
        return tot
    for k in range(6):
        tail = sum(p for cap, p in t.items() if cap <= 1000 - 100 * k)
        print(f"  P({k} or more units out) = {tail:.6f}")
    base = lole(show=True)
    print(f"base LOLE = {base:.4f} h/day")
    prev_f = 0
    for s in [150.0, 300.0]:
        ls = lole(solar=s, show=True)
        f = next(f for f in range(0, 400) if lole(firm=float(f)) <= ls + 1e-12)
        for ff in (f - 1, f):
            print(f"    firm {ff} MW: LOLE {lole(firm=float(ff)):.4f} h/day")
        print(f"solar {s:.0f} MW: LOLE {ls:.4f} h/day; smallest firm capacity {f} MW "
              f"(LOLE {lole(firm=float(f)):.4f}); average ELCC {100*f/s:.1f}%; "
              f"increment {f - prev_f} MW = {100*(f-prev_f)/150:.1f}% of the 150 MW added")
        prev_f = f


def e8_8():
    hdr("E.8.8 Fleet sizing against India's criteria")
    peak = 2000.0
    blocks = [(1.00, 400), (0.85, 2360), (0.70, 3500), (0.55, 2500)]
    assert sum(h for _, h in blocks) == 8760
    energy = sum(f * peak * h for f, h in blocks)
    print(f"annual energy {energy/1e6:.3f} TWh")
    for size in [250, 125]:
        n = int(np.ceil(peak / size))
        while True:
            t = binom_copt(n, size, 0.05)
            lole = sum(h * lolp_eu(t, f * peak)[0] for f, h in blocks)
            eens = sum(h * lolp_eu(t, f * peak)[1] for f, h in blocks)
            lolp, nens = lole / 8760, eens / energy
            ok = lolp <= 0.002 and nens <= 0.0005
            print(f"  {size} MW x {n} = {n*size} MW, margin {100*(n*size-peak)/peak:.2f}%: "
                  f"LOLE {lole:.2f} h, LOLP {100*lolp:.4f}%, EENS {eens:,.0f} MWh, NENS {100*nens:.5f}% "
                  f"{'PASS' if ok else 'fail'}")
            if ok:
                break
            n += 1


# ===========================================================================
# Chapter 9
# ===========================================================================
def e9_1():
    hdr("E.9.1 RoCoF")
    dP, S, H, f0 = 660.0, 42000.0, 4.2, 50.0
    rocof = -dP * f0 / (2 * H * S)
    print(f"(a) kinetic energy = {H*S/1000:.1f} GW.s")
    print(f"(b) RoCoF = {rocof:.4f} Hz/s")
    print(f"(c) time to 49.4 Hz at that slope = {0.6/abs(rocof):.2f} s")


def e9_2():
    hdr("E.9.2 Capacitor and STATCOM")
    q, scl, v = 150.0, 12500.0, 0.92
    print(f"(a) dV = {100*q/scl:.2f}% = {400*q/scl:.2f} kV")
    print(f"(b) capacitor at {v} pu = {q*v*v:.1f} Mvar; STATCOM = {q*v:.1f} Mvar; gap {q*v-q*v*v:.1f} Mvar")
    v = 0.80
    print(f"(c) at 0.80 pu: capacitor {q*v*v:.1f}, STATCOM {q*v:.1f} Mvar")


def e9_3():
    hdr("E.9.3 ZIP load")
    P0, Q0 = 180.0, 70.0
    a, b = (0.5, 0.2, 0.3), (0.7, 0.2, 0.1)
    f = lambda V, k: k[0] * V * V + k[1] * V + k[2]
    V = 0.93
    print(f"(a) at 0.93 pu: P = {P0*f(V,a):.2f} MW, Q = {Q0*f(V,b):.2f} Mvar")
    print(f"    constant impedance P = {P0*V*V:.2f} MW, constant power P = {P0:.1f} MW")
    print(f"(b) sensitivities: P {2*a[0]+a[1]:.2f}, Q {2*b[0]+b[1]:.2f}")
    V = 0.975
    print(f"(c) at 0.975 pu: P = {P0*f(V,a):.2f} MW, saving {P0*(1-f(V,a)):.2f} MW "
          f"({100*(1-f(V,a)):.2f}%); linear estimate {P0*0.025*(2*a[0]+a[1]):.2f} MW")


def e9_4():
    hdr("E.9.4 Settling frequency on a 60 Hz grid")
    S, dP, H, D, K, R, f0 = 25000.0, 1200.0, 4.0, 1.5, 0.6, 0.04, 60.0
    dp = dP / S
    rocof = -dp * f0 / (2 * H)
    dfss = -dp / (D + K / R)
    beta = dP / (abs(dfss) * f0 / 0.1)
    gov = (K / R) / (D + K / R) * dP
    print(f"dP = {dp:.3f} pu; RoCoF = {rocof:.3f} Hz/s")
    print(f"df_ss = {dfss:.6f} pu = {dfss*f0:.4f} Hz -> settles at {f0+dfss*f0:.3f} Hz")
    print(f"beta = {beta:.1f} MW per 0.1 Hz; governors {gov:.1f} MW, load damping {dP-gov:.1f} MW")
    K2 = 0.35
    dfss2 = -dp / (D + K2 / R)
    print(f"with 35% on governors: df = {dfss2*f0:.4f} Hz -> {f0+dfss2*f0:.3f} Hz, "
          f"beta {dP/(abs(dfss2)*f0/0.1):.1f} MW per 0.1 Hz")


def eac(H, Xd, Xt, Xl, E, V, Pm, f0=50.0):
    w0 = 2 * np.pi * f0
    x1 = Xd + Xt + Xl / 2
    x3 = Xd + Xt + Xl
    pm1, pm3 = E * V / x1, E * V / x3
    d0 = np.arcsin(Pm / pm1)
    ds = np.arcsin(Pm / pm3)
    dmax = np.pi - ds
    cosd = (Pm * (dmax - d0) + pm3 * np.cos(dmax)) / pm3
    out = dict(x1=x1, x3=x3, pm1=pm1, pm3=pm3, d0=d0, ds=ds, dmax=dmax, cosd=cosd, w0=w0)
    if abs(cosd) <= 1 and np.arccos(cosd) > d0:
        dcr = np.arccos(cosd)
        out.update(dcr=dcr, tcr=np.sqrt(4 * H * (dcr - d0) / (w0 * Pm)), area=Pm * (dcr - d0))
    return out


def sim_stable(tc, H, Pm, r, t_end=4.0):
    """Time-domain check: fault (Pe = 0) until tc, then the post-fault network."""
    def rhs(t, y):
        pe = 0.0 if t < tc else r["pm3"] * np.sin(y[0])
        return [y[1], r["w0"] * (Pm - pe) / (2 * H)]
    s1 = solve_ivp(rhs, [0, tc], [r["d0"], 0.0], rtol=1e-10, atol=1e-12)
    s2 = solve_ivp(rhs, [tc, t_end], s1.y[:, -1], rtol=1e-9, atol=1e-11, max_step=0.002)
    return s2.y[0].max() < np.pi


def cct_sim(H, Pm, r):
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if sim_stable(mid, H, Pm, r) else (lo, mid)
    return lo


def e9_5():
    hdr("E.9.5 Critical clearing time")
    H, Pm = 4.5, 0.9
    r = eac(H, 0.25, 0.12, 0.4, 1.15, 1.0, Pm)
    deg = np.degrees
    print(f"X pre {r['x1']:.2f}, post {r['x3']:.2f}; Pmax pre {r['pm1']:.4f}, post {r['pm3']:.4f} pu")
    print(f"delta0 {deg(r['d0']):.2f}, post equilibrium {deg(r['ds']):.2f}, delta_max {deg(r['dmax']):.2f} deg")
    print(f"delta_cr {deg(r['dcr']):.2f} deg, t_cr {1000*r['tcr']:.1f} ms = {r['tcr']*50:.1f} cycles; "
          f"area {r['area']:.4f} pu.rad")
    print(f"time-domain bisection: {1000*cct_sim(H, Pm, r):.1f} ms")


def e9_6():
    hdr("E.9.6 P-V nose and margin")
    E, base = 1.04, 1000.0

    def v_upper(P, X, Q=0.0):
        bq = 2 * Q * X - E * E
        disc = bq * bq - 4 * X * X * (P * P + Q * Q)
        return np.sqrt((-bq + np.sqrt(disc)) / 2)
    for label, X in [("two circuits", 0.12), ("one circuit", 0.20)]:
        pmax = E * E / (2 * X)
        V = v_upper(2.4, X)
        print(f"{label}: X = {X}, nose {pmax:.4f} pu = {pmax*base:,.0f} MW at V = {E/np.sqrt(2):.4f} pu; "
              f"V at 2,400 MW = {V:.4f} pu = {400*V:.1f} kV; margin {(pmax-2.4)*base:,.0f} MW "
              f"({100*(pmax-2.4)/2.4:.1f}%)")
    # largest load with one circuit and a 20% margin
    pmax = E * E / 0.4
    print(f"load with a margin of 20% of load on one circuit = {pmax/1.2*base:,.0f} MW")


def e9_7():
    hdr("E.9.7 Minimum inertia and governor share")
    dP, f0, lim, H, load = 1000.0, 50.0, 0.5, 4.0, 30000.0
    ke = dP * f0 / (2 * lim)
    S = ke / H
    print(f"(a) kinetic energy >= {ke:,.0f} MW.s = {ke/1000:.0f} GW.s")
    print(f"(b) synchronous capacity >= {S:,.0f} MW; inverter share <= {100*(1-S/load):.1f}%")
    dp = dP / S
    dfss = -0.30 / f0
    need = dp / abs(dfss)
    D, R = 1.0, 0.05
    K = (need - D) * R
    print(f"(c) dP = {dp:.3f} pu; D + K/R >= {need:.3f}; K >= {K:.4f} ({100*K:.1f}% = {K*S:,.0f} MW)")
    print(f"(d) beta = {dP/3:.1f} MW per 0.1 Hz; governors {(K/R)/need*dP:.0f} MW, load {D/need*dP:.0f} MW")
    # (e) twice the inertia limit is not needed: with H = 3 s
    print(f"(e) with H = 3 s: capacity >= {ke/3:,.0f} MW, inverter share <= {100*(1-ke/3/load):.1f}%")


def e9_8():
    hdr("E.9.8 Output cap for a six-cycle clearing time")
    H, args = 3.5, (0.28, 0.12, 0.6, 1.12, 1.0)
    target = 0.120

    def tcr(pm):
        return eac(H, *args[:], Pm=pm)["tcr"]
    for pm in [0.6, 0.7, 0.8]:
        print(f"  Pm = {pm}: t_cr = {1000*tcr(pm):.1f} ms")
    pm = brentq(lambda p: tcr(p) - target, 0.5, 0.95)
    r = eac(H, *args, Pm=pm)
    deg = np.degrees
    print(f"Pm cap = {pm:.4f} pu (t_cr = {1000*r['tcr']:.1f} ms); Pmax pre {r['pm1']:.3f}, post {r['pm3']:.3f}")
    print(f"delta0 {deg(r['d0']):.2f}, delta_max {deg(r['dmax']):.2f}, delta_cr {deg(r['dcr']):.2f} deg")
    print(f"time-domain CCT at the cap: {1000*cct_sim(H, pm, r):.1f} ms")
    ps = r["pm3"] * np.cos(r["ds"])
    wn = np.sqrt(r["w0"] * ps / (2 * H))
    print(f"post-fault equilibrium {deg(r['ds']):.2f} deg, Ps = {ps:.4f} pu/rad, "
          f"wn = {wn:.3f} rad/s = {wn/2/np.pi:.3f} Hz")
    print(f"at 600 MVA: cap = {pm*600:.0f} MW")


# ===========================================================================
# Chapter 10
# ===========================================================================
def e10_1():
    hdr("E.10.1 LODF screening")
    fc = 75.0
    for name, f, l, rating in [("2-4", 62.0, 0.46, 90.0), ("4-5", -12.0, -0.54, 65.0), ("1-2", 88.0, 0.21, 130.0)]:
        post = f + l * fc
        print(f"line {name}: post flow {post:.2f} MW, loading {100*abs(post)/rating:.1f}% "
              f"(base {100*abs(f)/rating:.1f}%)")


def e10_2():
    hdr("E.10.2 Performance index and masking")
    A = np.array([0.88, 0.86, 0.84, 0.80, 0.78])
    B = np.array([1.12, 0.45, 0.40, 0.35, 0.30])
    for n in [1, 4]:
        print(f"n = {n}: PI(A) = {np.sum(A**(2*n)):.3f}, PI(B) = {np.sum(B**(2*n)):.3f}")


def e10_3():
    hdr("E.10.3 Chi-square test")
    sig = np.array([1.0, 1.0, 1.0, 2.0])
    thr = chi2.ppf(0.99, 2)
    for label, z, zh in [("snapshot 1", [61.8, 38.9, 52.4, 99.0], [60.9, 39.6, 51.8, 100.5]),
                         ("snapshot 2", [71.8, 38.9, 52.4, 99.0], [66.3, 42.1, 50.2, 108.4])]:
        r = (np.array(z) - np.array(zh)) / sig
        print(f"{label}: weighted residuals {np.round(r, 2)}, J = {r @ r:.3f}, threshold {thr:.2f} -> "
              f"{'bad data suspected' if r @ r > thr else 'passes'}")


# three-bus estimation network for E.10.4, E.10.6 and E.10.8 (bus 3 reference, 100 MVA base)
X12, X13, X23 = 0.08, 0.16, 0.10
ROWS = {
    "P12": np.array([1 / X12, -1 / X12]),
    "P13": np.array([1 / X13, 0.0]),
    "P23": np.array([0.0, 1 / X23]),
    "P1": np.array([1 / X12 + 1 / X13, -1 / X12]),
    "P2": np.array([-1 / X12, 1 / X12 + 1 / X23]),
}


def wls(names, z_mw, sig_mw):
    H = np.array([ROWS[n] for n in names])
    z, sig = np.asarray(z_mw) / 100.0, np.asarray(sig_mw) / 100.0
    W = np.diag(1 / sig**2)
    G = H.T @ W @ H
    x = np.linalg.solve(G, H.T @ W @ z)
    r = z - H @ x
    J = float(r @ W @ r)
    Om = np.diag(sig**2) - H @ np.linalg.inv(G) @ H.T
    return dict(H=H, G=G, x=x, r=r * 100, J=J, Om=Om, zhat=H @ x * 100)


def e10_4():
    hdr("E.10.4 WLS on three buses")
    B = np.array([[1 / X12 + 1 / X13, -1 / X12], [-1 / X12, 1 / X12 + 1 / X23]])
    th = np.linalg.solve(B, np.array([0.90, -0.30]))
    true = {n: ROWS[n] @ th * 100 for n in ROWS}
    print("true angles (deg):", np.round(np.degrees(th), 3), " true values:", {k: round(v, 2) for k, v in true.items()})
    names = ["P12", "P13", "P23", "P2"]
    z = [51.9, 37.8, 21.7, -28.6]
    sig = [1.0, 1.0, 1.0, 2.0]
    s = wls(names, z, sig)
    print("H =\n", np.round(s["H"], 3))
    print("G = H'WH =\n", np.round(s["G"], 1))
    print("H'Wz =", np.round(s["H"].T @ np.diag(1 / (np.array(sig) / 100) ** 2) @ (np.array(z) / 100), 1))
    print(f"theta1 = {s['x'][0]:.5f} rad = {np.degrees(s['x'][0]):.3f} deg, "
          f"theta2 = {s['x'][1]:.5f} rad = {np.degrees(s['x'][1]):.3f} deg")
    print("estimates (MW):", dict(zip(names, np.round(s["zhat"], 2))))
    print("residuals (MW):", np.round(s["r"], 2), f" J = {s['J']:.3f}; threshold (2 dof) {chi2.ppf(0.99, 2):.2f}")
    print(f"estimated P1 = {ROWS['P1'] @ s['x'] * 100:.2f} MW")
    # exact-fit pair for comparison
    x2 = np.linalg.solve(np.array([ROWS['P12'], ROWS['P13']]), np.array([0.519, 0.378]))
    print(f"using P12 and P13 alone predicts P23 = {ROWS['P23'] @ x2 * 100:.2f} MW")


def e10_5():
    hdr("E.10.5 N-1 screen and preventive redispatch on a triangle")
    lines = [(0, 1), (0, 2), (1, 2)]
    x = [0.06, 0.12, 0.06]
    rate = np.array([160.0, 150.0, 120.0])
    P = ptdf(lines, x, 3, 0)
    L = lodf(P, lines)
    inj = np.array([180.0, -100.0, -80.0])
    f = P @ inj
    print("PTDF (slack bus 1):\n", np.round(P, 3))
    print("base flows 1-2, 1-3, 2-3:", np.round(f, 1), " loading %:", np.round(100 * np.abs(f) / rate, 1))
    print("LODF:\n", np.round(L, 3))
    names = ["1-2", "1-3", "2-3"]
    for c in range(3):
        post = f + L[:, c] * f[c]
        post[c] = 0.0
        print(f"  loss of {names[c]}: flows {np.round(post, 1)}, loading % {np.round(100*np.abs(post)/rate, 1)}")
    for target, lab in [(1.0, "100%"), (0.95, "95%")]:
        s12 = max(0.0, 180.0 - target * rate[0])
        s13 = max(0.0, 180.0 - target * rate[1])
        s = max(s12, s13)
        inj2 = inj + np.array([-s, s, 0.0])
        f2 = P @ inj2
        worst = 0.0
        for c in range(3):
            post = f2 + L[:, c] * f2[c]
            post[c] = 0.0
            worst = max(worst, np.max(np.abs(post) / rate))
        print(f"shift for {lab}: {s:.1f} MW (1-3 needs {s13:.1f}, 1-2 needs {s12:.1f}); new base flows "
              f"{np.round(f2, 2)}; worst post-contingency loading {100*worst:.1f}%; cost {s*(48-22):,.0f} $/h")


def e10_6():
    hdr("E.10.6 Bad data identification")
    names = ["P12", "P13", "P23", "P1", "P2"]
    sig = [1.0, 1.0, 1.0, 2.0, 2.0]
    z_clean = [51.9, 37.8, 21.7, 91.4, -28.6]
    s = wls(names, z_clean, sig)
    print(f"clean: J = {s['J']:.3f} (threshold 3 dof {chi2.ppf(0.99, 3):.2f})")
    z = list(z_clean)
    z[2] += 15.0
    s = wls(names, z, sig)
    rn = np.abs(s["r"] / 100) / np.sqrt(np.diag(s["Om"]))
    print(f"with +15 MW on P23 (reads {z[2]:.1f}): J = {s['J']:.2f}")
    print("  estimates:", dict(zip(names, np.round(s["zhat"], 2))))
    print("  residuals (MW):", dict(zip(names, np.round(s["r"], 2))))
    print("  residual std (MW):", dict(zip(names, np.round(100 * np.sqrt(np.diag(s["Om"])), 3))))
    print("  normalized residuals:", dict(zip(names, np.round(rn, 2))))
    keep = [i for i in range(5) if i != int(np.argmax(rn))]
    s2 = wls([names[i] for i in keep], [z[i] for i in keep], [sig[i] for i in keep])
    rn2 = np.abs(s2["r"] / 100) / np.sqrt(np.diag(s2["Om"]))
    print(f"after removing {names[int(np.argmax(rn))]}: J = {s2['J']:.3f} (threshold 2 dof "
          f"{chi2.ppf(0.99, 2):.2f}); estimated P23 = {ROWS['P23'] @ s2['x'] * 100:.2f} MW; "
          f"largest normalized residual {rn2.max():.2f}")


def e10_7():
    hdr("E.10.7 Stealthy false data injection on four buses")
    lines = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
    names = ["1-2", "1-3", "2-3", "2-4", "3-4"]
    x = np.array([0.05, 0.10, 0.08, 0.10, 0.125])
    rate = np.array([150.0, 100.0, 60.0, 80.0, 70.0])
    inj = np.array([160.0, 20.0, -70.0, -110.0])     # bus 1 slack
    nb = 4
    A = np.zeros((5, nb))
    for k, (i, j) in enumerate(lines):
        A[k, i], A[k, j] = 1.0, -1.0
    Hf = np.diag(1 / x) @ A            # flows from angles
    Hi = A.T @ Hf                      # injections from angles
    Hfull = np.vstack([Hf, Hi])[:, 1:]  # drop slack column (theta1 = 0)
    th = np.zeros(nb)
    th[1:] = np.linalg.solve(Hi[1:, 1:], inj[1:] / 100)
    f = Hf @ th * 100
    print("base flows:", dict(zip(names, np.round(f, 2))), " loading %:", np.round(100 * np.abs(f) / rate, 1))
    # attack: raise theta4 so that line 2-4 reads 15 MW less
    c = np.zeros(3)
    c[2] = 0.15 * x[3]
    a = Hfull @ c * 100
    mnames = ["P12", "P13", "P23", "P24", "P34", "P1", "P2", "P3", "P4"]
    print(f"c4 = {c[2]:.4f} rad = {np.degrees(c[2]):.3f} deg")
    print("attack vector (MW):", dict(zip(mnames, np.round(a, 2))))
    print(f"meters changed: {int(np.sum(np.abs(a) > 1e-9))}; sum of injection changes {a[5:].sum():.2f}")
    sig = np.array([1.0] * 5 + [2.0] * 4) / 100
    W = np.diag(1 / sig**2)
    noise = np.array([0.6, -0.9, 0.4, 1.1, -0.7, 1.8, -1.2, 2.2, -1.5])
    z = np.concatenate([f, inj]) + noise

    def est(zmw):
        zz = zmw / 100
        G = Hfull.T @ W @ Hfull
        xh = np.linalg.solve(G, Hfull.T @ W @ zz)
        r = zz - Hfull @ xh
        return xh, float(r @ W @ r)
    x0, J0 = est(z)
    x1, J1 = est(z + a)
    a_bad = a.copy()
    a_bad[8] = -a_bad[8]
    x2, J2 = est(z + a_bad)
    f24 = lambda xh: (xh[0] - xh[2]) / x[3] * 100
    f34 = lambda xh: (xh[1] - xh[2]) / x[4] * 100
    print(f"J clean {J0:.3f}, J attacked {J1:.3f}, J with the P4 sign flipped {J2:.1f}; "
          f"threshold (6 dof) {chi2.ppf(0.99, 6):.2f}")
    print(f"estimated 2-4 flow: clean {f24(x0):.2f}, attacked {f24(x1):.2f} MW "
          f"({100*f24(x0)/80:.1f}% -> {100*f24(x1)/80:.1f}% of rating; true {100*f[3]/80:.1f}%)")
    print(f"estimated 3-4 flow: clean {f34(x0):.2f}, attacked {f34(x1):.2f} MW")


def e10_8():
    hdr("E.10.8 Choosing one more meter")
    base = (["P12", "P1"], [1.0, 2.0])
    cands = {"A (add P13, sigma 1 MW)": ("P13", 1.0), "B (add P2, sigma 2 MW)": ("P2", 2.0),
             "C (add P23, sigma 1 MW)": ("P23", 1.0)}

    def report(label, names, sig):
        H = np.array([ROWS[n] for n in names])
        s = np.array(sig) / 100
        G = H.T @ np.diag(1 / s**2) @ H
        rank = np.linalg.matrix_rank(G)
        Gi = np.linalg.inv(G)
        sd = {n: 100 * np.sqrt(ROWS[n] @ Gi @ ROWS[n]) for n in ["P12", "P13", "P23"]}
        Om = np.diag(s**2) - H @ Gi @ H.T
        rs = 100 * np.sqrt(np.clip(np.diag(Om), 0, None))
        crit = [n for n, v in zip(names, rs) if v < 1e-6]
        print(f"{label}: meters {names}, rank {rank}, dof {len(names)-2}")
        print("   std of estimated flows (MW):", {k: round(v, 3) for k, v in sd.items()},
              f" worst {max(sd.values()):.3f}")
        print("   residual std (MW):", dict(zip(names, np.round(rs, 3))), " critical:", crit or "none")
    report("existing", *base)
    for label, (m, sg) in cands.items():
        report(label, base[0] + [m], base[1] + [sg])


if __name__ == "__main__":
    for fn in [e7_1, e7_2, e7_3, e7_4, e7_5, e7_6, e7_7, e7_8,
               e8_1, e8_2, e8_3, e8_4, e8_5, e8_6, e8_7, e8_8,
               e9_1, e9_2, e9_3, e9_4, e9_5, e9_6, e9_7, e9_8,
               e10_1, e10_2, e10_3, e10_4, e10_5, e10_6, e10_7, e10_8]:
        fn()
