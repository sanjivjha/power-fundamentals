"""Companion script for Chapter 4, Power flow (Power Fundamentals).

Every number quoted in the chapter comes from this script. Run it from the repository root:

    pip install numpy scipy matplotlib scikit-learn pandapower
    python companion/ch04_power_flow.py            # prints all results, writes figures
    python companion/ch04_power_flow.py --no-figs  # results only

Sections
  1. A 3-bus textbook network (the chapter's running example), MATPOWER-style arrays
  2. Newton-Raphson (NR) from scratch, with the iteration table and first Jacobian
  3. Fast decoupled load flow (FDLF, XB version) and convergence comparison
  4. Off-nominal tap transformer and phase shifter sweeps
  5. DC power flow, PTDF, LODF, OTDF worked examples on the 3-bus network
  6. IEEE 24-bus Reliability Test System (RTS): NR checked against pandapower, DC vs AC,
     LAC (linearized AC) and DLAC (data-driven LAC) on held-out load scenarios
  7. Distribution: backward/forward sweep (BFS) 3-node example, IEEE 33-bus feeder with
     BFS, DistFlow residual check and LinDistFlow, with and without rooftop PV
  8. N-1 screening on the RTS: LODF-based DC screening against full AC contingency runs
  9. Machine learning surrogate: an MLP trained on intact-topology power flows, tested on
     intact and N-1 topologies (seen and unseen outages)

Data: the 3-bus network is defined below (book's own numbers). The IEEE 24-bus RTS and the
IEEE 33-bus (Baran and Wu) feeder come with pandapower (pandapower.networks).
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))

# MATPOWER column indices
PQ, PV, REF = 1, 2, 3
BUS_I, BUS_TYPE, PD, QD, GS, BS, VM, VA = 0, 1, 2, 3, 4, 5, 7, 8
F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, TAP, SHIFT, BR_STATUS = 0, 1, 2, 3, 4, 5, 8, 9, 10
GEN_BUS, PG, QG, VG, GEN_STATUS = 0, 1, 2, 5, 7

RNG = np.random.default_rng(42)


# ----------------------------------------------------------------------------- 1. data
def case3():
    """Three-bus network used throughout the chapter. Base 100 MVA.

    Bus 1: slack, |V| = 1.02 pu.  Bus 2: PV, generator 50 MW, |V| = 1.01 pu.
    Bus 3: PQ, load 120 MW + 50 Mvar.  Lines: (R, X, total charging B) in pu.
    """
    bus = np.zeros((3, 13))
    bus[:, BUS_I] = [0, 1, 2]
    bus[:, BUS_TYPE] = [REF, PV, PQ]
    bus[2, PD], bus[2, QD] = 120.0, 50.0
    bus[:, VM] = [1.02, 1.01, 1.0]
    branch = np.zeros((3, 13))
    branch[:, F_BUS] = [0, 0, 1]
    branch[:, T_BUS] = [1, 2, 2]
    branch[:, BR_R] = [0.02, 0.08, 0.06]
    branch[:, BR_X] = [0.06, 0.24, 0.18]
    branch[:, BR_B] = [0.06, 0.05, 0.04]
    branch[:, RATE_A] = [150, 80, 80]
    branch[:, BR_STATUS] = 1
    gen = np.zeros((2, 10))
    gen[:, GEN_BUS] = [0, 1]
    gen[:, PG] = [0.0, 50.0]
    gen[:, VG] = [1.02, 1.01]
    gen[:, GEN_STATUS] = 1
    return dict(baseMVA=100.0, bus=bus, branch=branch, gen=gen)


def from_pandapower(net):
    """Pull MATPOWER-style arrays out of a solved pandapower net (internal ppc)."""
    import pandapower as pp
    pp.runpp(net, numba=False)
    ppc = net._ppc
    return dict(baseMVA=float(ppc["baseMVA"]), bus=ppc["bus"].real.copy(),
                branch=ppc["branch"].copy(), gen=ppc["gen"].real.copy())


# ----------------------------------------------------------------------------- helpers
def branch_admittances(case, on=None):
    br = case["branch"]
    on = br[:, BR_STATUS].real > 0 if on is None else on
    r, x, b = br[:, BR_R].real, br[:, BR_X].real, br[:, BR_B].real
    ys = on / (r + 1j * x)
    tap = br[:, TAP].real.copy()
    tap[tap == 0] = 1.0
    T = tap * np.exp(1j * np.deg2rad(br[:, SHIFT].real))
    Ytt = ys + 1j * on * b / 2
    Yff = Ytt / (T * np.conj(T))
    Yft = -ys / np.conj(T)
    Ytf = -ys / T
    return Yff, Yft, Ytf, Ytt


def make_ybus(case, on=None):
    """Standard Ybus build (Chapter 2 owns the derivation); MATPOWER conventions."""
    bus, br = case["bus"], case["branch"]
    n, base = bus.shape[0], case["baseMVA"]
    f, t = br[:, F_BUS].real.astype(int), br[:, T_BUS].real.astype(int)
    Yff, Yft, Ytf, Ytt = branch_admittances(case, on)
    Ysh = (bus[:, GS] + 1j * bus[:, BS]) / base
    Y = np.zeros((n, n), dtype=complex)
    np.add.at(Y, (f, f), Yff)
    np.add.at(Y, (f, t), Yft)
    np.add.at(Y, (t, f), Ytf)
    np.add.at(Y, (t, t), Ytt)
    Y[np.diag_indices(n)] += Ysh
    return Y


def bus_sets(case):
    bt = case["bus"][:, BUS_TYPE].astype(int)
    ref = np.where(bt == REF)[0]
    pv = np.where(bt == PV)[0]
    pq = np.where(bt == PQ)[0]
    return ref, pv, pq


def sbus(case):
    bus, gen, base = case["bus"], case["gen"], case["baseMVA"]
    S = -(bus[:, PD] + 1j * bus[:, QD]) / base
    on = gen[:, GEN_STATUS] > 0
    np.add.at(S, gen[on, GEN_BUS].astype(int), (gen[on, PG] + 1j * gen[on, QG]) / base)
    return S


def v_init(case, flat=True):
    bus, gen = case["bus"], case["gen"]
    Vm = np.ones(bus.shape[0]) if flat else bus[:, VM].copy()
    Va = np.zeros(bus.shape[0]) if flat else np.deg2rad(bus[:, VA])
    on = gen[:, GEN_STATUS] > 0
    Vm[gen[on, GEN_BUS].astype(int)] = gen[on, VG]
    return Vm * np.exp(1j * Va)


def dS_dV(Y, V):
    I = Y @ V
    Vn = V / np.abs(V)
    dS_dVm = np.diag(V) @ np.conj(Y @ np.diag(Vn)) + np.conj(np.diag(I)) @ np.diag(Vn)
    dS_dVa = 1j * np.diag(V) @ np.conj(np.diag(I) - Y @ np.diag(V))
    return dS_dVm, dS_dVa


def mismatch(Y, V, S, pvpq, pq):
    mis = V * np.conj(Y @ V) - S
    return np.r_[mis[pvpq].real, mis[pq].imag]


# ----------------------------------------------------------------------------- 2. NR
def newton(case, V0=None, tol=1e-8, maxit=20, Y=None, record=False):
    Y = make_ybus(case) if Y is None else Y
    S = sbus(case)
    ref, pv, pq = bus_sets(case)
    pvpq = np.r_[pv, pq]
    V = v_init(case) if V0 is None else V0.copy()
    Va, Vm = np.angle(V), np.abs(V)
    hist, J1 = [], None
    for it in range(maxit + 1):
        F = mismatch(Y, V, S, pvpq, pq)
        nF = np.max(np.abs(F))
        if record:
            hist.append((it, np.rad2deg(Va.copy()), Vm.copy(), nF))
        if nF < tol:
            return V, True, it, hist, J1
        dVm, dVa = dS_dV(Y, V)
        J = np.block([[dVa[np.ix_(pvpq, pvpq)].real, dVm[np.ix_(pvpq, pq)].real],
                      [dVa[np.ix_(pq, pvpq)].imag, dVm[np.ix_(pq, pq)].imag]])
        if J1 is None:
            J1 = J.copy()
        dx = -np.linalg.solve(J, F)
        Va[pvpq] += dx[:len(pvpq)]
        Vm[pq] += dx[len(pvpq):]
        V = Vm * np.exp(1j * Va)
        if not np.all(np.isfinite(V)):
            break
    return V, False, it, hist, J1


def branch_flows(case, V, on=None):
    br = case["branch"]
    f, t = br[:, F_BUS].real.astype(int), br[:, T_BUS].real.astype(int)
    Yff, Yft, Ytf, Ytt = branch_admittances(case, on)
    If = Yff * V[f] + Yft * V[t]
    It = Ytf * V[f] + Ytt * V[t]
    return V[f] * np.conj(If) * case["baseMVA"], V[t] * np.conj(It) * case["baseMVA"]


# ----------------------------------------------------------------------------- 3. FDLF
def fdlf(case, tol=1e-8, maxit=50, record=False):
    """Fast decoupled load flow, XB version (Stott and Alsac 1974; van Amerongen 1989)."""
    import copy
    S = sbus(case)
    ref, pv, pq = bus_sets(case)
    pvpq = np.r_[pv, pq]
    Y = make_ybus(case)
    c1 = copy.deepcopy(case)               # B': no shunts, no charging, no R, no taps
    c1["bus"][:, [GS, BS]] = 0
    c1["branch"][:, [BR_B, BR_R, SHIFT]] = 0
    c1["branch"][:, TAP] = 1
    Bp = -make_ybus(c1).imag[np.ix_(pvpq, pvpq)]
    c2 = copy.deepcopy(case)               # B'': no phase shift, keep R
    c2["branch"][:, SHIFT] = 0
    Bpp = -make_ybus(c2).imag[np.ix_(pq, pq)]
    V = v_init(case)
    Va, Vm = np.angle(V), np.abs(V)
    hist = []
    for it in range(maxit + 1):
        mis = V * np.conj(Y @ V) - S
        nF = max(np.max(np.abs(mis[pvpq].real)), np.max(np.abs(mis[pq].imag)) if len(pq) else 0)
        if record:
            hist.append((it, nF))
        if nF < tol:
            return V, True, it, hist
        Va[pvpq] -= np.linalg.solve(Bp, mis[pvpq].real / Vm[pvpq])
        V = Vm * np.exp(1j * Va)
        mis = V * np.conj(Y @ V) - S
        Vm[pq] -= np.linalg.solve(Bpp, mis[pq].imag / Vm[pq])
        V = Vm * np.exp(1j * Va)
    return V, False, it, hist


# ----------------------------------------------------------------------------- 5. DC, PTDF
def dc_matrices(case, on=None):
    br, bus = case["branch"], case["bus"]
    on = br[:, BR_STATUS].real > 0 if on is None else on
    n, m = bus.shape[0], br.shape[0]
    f, t = br[:, F_BUS].real.astype(int), br[:, T_BUS].real.astype(int)
    tap = br[:, TAP].real.copy()
    tap[tap == 0] = 1
    b = on / (br[:, BR_X].real * tap)
    A = np.zeros((m, n))
    A[np.arange(m), f] = 1
    A[np.arange(m), t] = -1
    Bf = np.diag(b) @ A
    Bbus = A.T @ Bf
    Pfinj = b * (-np.deg2rad(br[:, SHIFT].real))
    Pbusinj = A.T @ Pfinj
    return Bbus, Bf, Pfinj, Pbusinj, A


def dc_pf(case, on=None, P=None):
    """Returns angles (rad) and from-end MW flows of the DC power flow."""
    Bbus, Bf, Pfinj, Pbusinj, A = dc_matrices(case, on)
    ref, pv, pq = bus_sets(case)
    nr = np.r_[pv, pq]
    P = sbus(case).real if P is None else P
    th = np.zeros(case["bus"].shape[0])
    rhs = P - Pbusinj - case["bus"][:, GS] / case["baseMVA"]
    th[nr] = np.linalg.solve(Bbus[np.ix_(nr, nr)], rhs[nr] - Bbus[np.ix_(nr, ref)] @ th[ref])
    return th, (Bf @ th + Pfinj) * case["baseMVA"]


def ptdf(case, on=None):
    Bbus, Bf, *_ = dc_matrices(case, on)
    ref, pv, pq = bus_sets(case)
    nr = np.r_[pv, pq]
    H = np.zeros((case["branch"].shape[0], case["bus"].shape[0]))
    H[:, nr] = Bf[:, nr] @ np.linalg.inv(Bbus[np.ix_(nr, nr)])
    return H


def lodf(H, A):
    """LODF[l, c]: share of the pre-outage flow on c that moves to l. Bridges give NaN."""
    Hb = H @ A.T                     # PTDF of each branch for a transfer across branch c
    den = 1 - np.diag(Hb)
    L = np.where(np.abs(den) > 1e-6, Hb / np.where(np.abs(den) > 1e-6, den, 1), np.nan)
    np.fill_diagonal(L, -1.0)
    L[:, np.abs(den) <= 1e-6] = np.nan
    return L, den


# ----------------------------------------------------------------------------- 6. LAC / DLAC
def lac_terms(case):
    """Linearization of each branch end flow at V = 1, theta = 0.

    For flow F (Pf, Qf, Pt, Qt):  F ~ F0 + aVf dVf + aVt dVt + ath (th_f - th_t)
    """
    Yff, Yft, Ytf, Ytt = branch_admittances(case)
    cf, cft, ctf, ctt = np.conj(Yff), np.conj(Yft), np.conj(Ytf), np.conj(Ytt)
    Sf0, St0 = cf + cft, ctt + ctf
    dSf = dict(Vf=2 * cf + cft, Vt=cft, th=1j * cft)          # d/d(th_f - th_t)
    dSt = dict(Vf=ctf, Vt=2 * ctt + ctf, th=-1j * ctf)
    terms = {}
    for name, S0, d, part in (("Pf", Sf0, dSf, np.real), ("Qf", Sf0, dSf, np.imag),
                              ("Pt", St0, dSt, np.real), ("Qt", St0, dSt, np.imag)):
        terms[name] = dict(F0=part(S0), aVf=part(d["Vf"]), aVt=part(d["Vt"]), ath=part(d["th"]))
    return terms


def lac_solve(case, terms, k=None):
    """Solve the (D)LAC network equations. k[name] = (k1, k2) per branch multiplies the
    voltage terms and the angle term (DLAC); k=None gives the plain LAC model."""
    bus, br, base = case["bus"], case["branch"], case["baseMVA"]
    n, m = bus.shape[0], br.shape[0]
    f, t = br[:, F_BUS].real.astype(int), br[:, T_BUS].real.astype(int)
    ref, pv, pq = bus_sets(case)
    pvpq = np.r_[pv, pq]
    Vset = np.abs(v_init(case))
    S = sbus(case)
    gs, bs = bus[:, GS] / base, bus[:, BS] / base
    # unknown vector: [theta (all n), dV (all n)]; fix theta_ref and dV at ref/pv afterwards
    rowsP, rowsQ = np.zeros((n, 2 * n)), np.zeros((n, 2 * n))
    cP, cQ = np.zeros(n), np.zeros(n)
    for end, (Pn, Qn), bidx in (("f", ("Pf", "Qf"), f), ("t", ("Pt", "Qt"), t)):
        for name, rows, c in ((Pn, rowsP, cP), (Qn, rowsQ, cQ)):
            T = terms[name]
            k1 = np.ones(m) if k is None else k[name][:, 0]
            k2 = np.ones(m) if k is None else k[name][:, 1]
            np.add.at(c, bidx, T["F0"])
            np.add.at(rows, (bidx, n + f), k1 * T["aVf"])
            np.add.at(rows, (bidx, n + t), k1 * T["aVt"])
            np.add.at(rows, (bidx, f), k2 * T["ath"])
            np.add.at(rows, (bidx, t), -k2 * T["ath"])
    # bus shunts: P = gs V^2 ~ gs (1 + 2 dV); Q = -bs V^2
    cP += gs
    cQ += -bs
    rowsP[np.arange(n), n + np.arange(n)] += 2 * gs
    rowsQ[np.arange(n), n + np.arange(n)] += -2 * bs
    unk = np.r_[pvpq, n + pq]
    known = np.r_[ref, n + ref, n + pv]
    xk = np.r_[np.zeros(len(ref)), Vset[ref] - 1, Vset[pv] - 1]
    Aeq = np.r_[rowsP[pvpq], rowsQ[pq]]
    beq = np.r_[S.real[pvpq] - cP[pvpq], S.imag[pq] - cQ[pq]] - Aeq[:, known] @ xk
    x = np.zeros(2 * n)
    x[known] = xk
    x[unk] = np.linalg.solve(Aeq[:, unk], beq)
    th, Vm = x[:n], 1 + x[n:]
    flows = {}
    for name in ("Pf", "Qf", "Pt", "Qt"):
        T = terms[name]
        k1 = np.ones(m) if k is None else k[name][:, 0]
        k2 = np.ones(m) if k is None else k[name][:, 1]
        flows[name] = (T["F0"] + k1 * (T["aVf"] * (Vm[f] - 1) + T["aVt"] * (Vm[t] - 1))
                       + k2 * T["ath"] * (th[f] - th[t])) * base
    return th, Vm, flows


def dlac_fit(case, terms, samples):
    """Least-squares fit of (k1, k2) per branch-end flow from solved AC samples.
    samples: list of (V complex vector, Sf MVA, St MVA). No intercept: F0 is known physics."""
    br, base = case["branch"], case["baseMVA"]
    m = br.shape[0]
    f, t = br[:, F_BUS].real.astype(int), br[:, T_BUS].real.astype(int)
    k = {}
    for name in ("Pf", "Qf", "Pt", "Qt"):
        T = terms[name]
        kk = np.ones((m, 2))
        for l in range(m):
            X, yv = [], []
            for V, Sf, St in samples:
                Vm, th = np.abs(V), np.angle(V)
                F = {"Pf": Sf.real, "Qf": Sf.imag, "Pt": St.real, "Qt": St.imag}[name][l] / base
                X.append([T["aVf"][l] * (Vm[f[l]] - 1) + T["aVt"][l] * (Vm[t[l]] - 1),
                          T["ath"][l] * (th[f[l]] - th[t[l]])])
                yv.append(F - T["F0"][l])
            X, yv = np.array(X), np.array(yv)
            if np.linalg.matrix_rank(X) == 2:
                kk[l] = np.linalg.lstsq(X, yv, rcond=None)[0]
        k[name] = kk
    return k


def perturbed(case, lo=0.8, hi=1.05, sd=0.05, rng=RNG):
    """Random load scenario: system factor U(lo, hi) times per-bus noise N(1, sd).
    Generators (non-slack) are scaled by the system factor."""
    import copy
    c = copy.deepcopy(case)
    s = rng.uniform(lo, hi)
    noise = rng.normal(1, sd, c["bus"].shape[0])
    c["bus"][:, PD] *= s * noise
    c["bus"][:, QD] *= s * noise
    ref, *_ = bus_sets(c)
    g = ~np.isin(c["gen"][:, GEN_BUS].astype(int), ref)
    c["gen"][g, PG] *= s
    return c


# ----------------------------------------------------------------------------- 7. distribution
def bfs(z, parent, S_load, V0=1.0 + 0j, tol=1e-4, maxit=50, record=False):
    """Backward/forward sweep on a radial feeder. Node 0 is the substation.
    z[k], parent[k]: impedance and parent of node k (k >= 1). S_load in pu (load positive)."""
    n = len(S_load)
    V = np.full(n, V0, dtype=complex)
    order = np.arange(1, n)              # nodes numbered so parent < child
    hist = []
    for it in range(1, maxit + 1):
        I_load = np.conj(S_load / V)
        J = I_load.copy()                # branch current into node k (from its parent)
        for k in order[::-1]:            # backward sweep: leaves to root
            if parent[k] > 0:
                J[parent[k]] += J[k]
        Vold = V.copy()
        for k in order:                  # forward sweep: root to leaves
            V[k] = V[parent[k]] - z[k] * J[k]
        dV = np.max(np.abs(V - Vold))
        hist.append((it, np.abs(V).copy(), dV))
        if dV < tol:
            break
    return V, J, it, hist


def lindistflow(r, x, parent, S_load, V0sq=1.0):
    """LinDistFlow: P_k = sum of downstream loads, v_k = v_parent - 2 (r P + x Q)."""
    n = len(S_load)
    P, Q = S_load.real.copy(), S_load.imag.copy()
    for k in range(n - 1, 0, -1):
        if parent[k] > 0:
            P[parent[k]] += P[k]
            Q[parent[k]] += Q[k]
    v = np.full(n, V0sq)
    for k in range(1, n):
        v[k] = v[parent[k]] - 2 * (r[k] * P[k] + x[k] * Q[k])
    return np.sqrt(v)


# ----------------------------------------------------------------------------- main
def main(make_figs=True):
    out = {}
    np.set_printoptions(precision=4, suppress=True)
    print("=" * 78)
    print("1-2. Three-bus network, Newton-Raphson from a flat start")
    c3 = case3()
    Y3 = make_ybus(c3)
    print("Ybus (pu):\n", np.round(Y3, 3))
    V, ok, it, hist, J1 = newton(c3, tol=1e-8, record=True)
    print(f"converged={ok} in {it} iterations")
    print(" it   theta2(deg)  theta3(deg)   |V3|      max mismatch (pu)")
    for h in hist:
        print(f"{h[0]:3d}  {h[1][1]:10.4f}  {h[1][2]:10.4f}  {h[2][2]:8.5f}   {h[3]:.3e}")
    print("Jacobian at flat start (rows dP2, dP3, dQ3; cols th2, th3, V3):\n", np.round(J1, 3))
    Sf, St = branch_flows(c3, V)
    Sinj = V * np.conj(Y3 @ V) * 100
    print("Slack injection P, Q (MW, Mvar):", np.round(Sinj[0].real, 2), np.round(Sinj[0].imag, 2))
    print("Bus 2 generator Q (Mvar):", np.round(Sinj[1].imag, 2))
    names3 = ["1-2", "1-3", "2-3"]
    for l in range(3):
        print(f"line {names3[l]}: Pf={Sf[l].real:7.2f} MW Qf={Sf[l].imag:7.2f} Mvar  "
              f"Pt={St[l].real:7.2f}  loss={(Sf[l] + St[l]).real:5.2f} MW")
    print("total loss MW:", round(float((Sf + St).real.sum()), 3))
    print("V (pu, deg):", np.round(np.abs(V), 4), np.round(np.rad2deg(np.angle(V)), 3))
    out["V3"], out["hist3"], out["Sf3"], out["St3"] = V, hist, Sf, St
    print("Loadability sweep (bus 3 load at constant power factor, flat start):")
    import copy
    for Pl in range(120, 300, 20):
        c = copy.deepcopy(c3)
        c["bus"][2, PD], c["bus"][2, QD] = Pl, 50.0 * Pl / 120
        Vl, okl, itl, *_ = newton(c, maxit=30)
        print(f"  {Pl} MW: converged={okl} iterations={itl}" + (f" |V3|={abs(Vl[2]):.3f}" if okl else ""))
    # check with pandapower
    try:
        import pandapower as pp
        net = pp.create_empty_network(sn_mva=100)
        b = [pp.create_bus(net, vn_kv=230) for _ in range(3)]
        zb = 230 ** 2 / 100
        for (i, j), (r, x, bc) in zip([(0, 1), (0, 2), (1, 2)], c3["branch"][:, [BR_R, BR_X, BR_B]]):
            pp.create_line_from_parameters(net, b[i], b[j], 1, r * zb, x * zb,
                                           bc / zb / (2 * np.pi * 50) * 1e9, 10)
        pp.create_ext_grid(net, b[0], vm_pu=1.02)
        pp.create_gen(net, b[1], p_mw=50, vm_pu=1.01)
        pp.create_load(net, b[2], p_mw=120, q_mvar=50)
        pp.runpp(net, numba=False, tolerance_mva=1e-9)
        print("pandapower check |V|:", net.res_bus.vm_pu.values.round(5),
              "angle:", net.res_bus.va_degree.values.round(4),
              "slack P:", round(float(net.res_ext_grid.p_mw[0]), 3))
    except Exception as e:  # pragma: no cover
        print("pandapower check skipped:", e)

    print("=" * 78)
    print("3. Fast decoupled (XB) vs Newton-Raphson")
    Vf, okf, itf, histf = fdlf(c3, tol=1e-8, record=True)
    print(f"3-bus: NR {it} iterations, FDLF {itf} iterations, max |V| diff "
          f"{np.max(np.abs(Vf - V)):.2e}")
    out["histf3"] = histf

    print("=" * 78)
    print("4. Transformer tap and phase shifter on the 3-bus network")
    import copy
    taps = np.round(np.arange(0.90, 1.101, 0.025), 3)
    tap_res = []
    for a in taps:                        # tap on branch 2-3 (from bus 2 side)
        c = copy.deepcopy(c3)
        c["branch"][2, TAP] = a
        Vt, okt, *_ = newton(c)
        Sft, Stt = branch_flows(c, Vt)
        tap_res.append((a, np.abs(Vt[2]), Sft[2].imag, (Sft + Stt).real.sum()))
        print(f"tap {a:.3f}: |V3|={np.abs(Vt[2]):.4f}  Q(2-3)={Sft[2].imag:7.2f} Mvar  P(2-3)={Sft[2].real:6.2f}")
    shifts = np.arange(-10, 10.01, 1.0)
    ps_res = []
    for phi in shifts:                    # phase shifter in series with line 1-3, at bus 1
        c = copy.deepcopy(c3)
        c["branch"][1, SHIFT] = phi
        Vp, okp, *_ = newton(c)
        Sfp, _ = branch_flows(c, Vp)
        _, Pdc = dc_pf(c)
        ps_res.append((phi, Sfp[1].real, Pdc[1], Sfp[0].real, Sfp[2].real))
    ps_res = np.array(ps_res)
    slope = np.polyfit(ps_res[:, 0], ps_res[:, 1], 1)[0]
    print("phase shift (deg) vs P(1-3) AC MW, DC MW:")
    for row in ps_res[::5]:
        print(f"  {row[0]:5.1f}  AC {row[1]:7.2f}  DC {row[2]:7.2f}  P(1-2) {row[3]:7.2f}  P(2-3) {row[4]:7.2f}")
    print(f"AC slope dP(1-3)/dphi = {slope:.2f} MW per degree")
    out["tap_res"], out["ps_res"] = np.array(tap_res), ps_res

    print("=" * 78)
    print("5. DC power flow, PTDF, LODF and OTDF on the 3-bus network (slack = bus 1)")
    th_dc, Pdc3 = dc_pf(c3)
    print("DC angles (deg):", np.round(np.rad2deg(th_dc), 3))
    print("DC flows (MW):", np.round(Pdc3, 2), " AC from-end P:", np.round(Sf.real, 2))
    H3 = ptdf(c3)
    print("PTDF (rows lines 1-2, 1-3, 2-3; cols buses 1, 2, 3):\n", np.round(H3, 4))
    _, _, _, _, A3 = dc_matrices(c3)
    L3, den3 = lodf(H3, A3)
    print("LODF (rows monitored, cols outaged):\n", np.round(L3, 4))
    # outage of line 1-3 (index 1)
    post = Pdc3 + L3[:, 1] * Pdc3[1]
    post[1] = 0
    c_out = copy.deepcopy(c3)
    c_out["branch"][1, BR_STATUS] = 0
    _, Pdc_out = dc_pf(c_out)
    Vout, *_ = newton(c_out, V0=V)
    Sf_out, _ = branch_flows(c_out, Vout)
    print("Outage of 1-3: LODF post flows", np.round(post, 2), " DC rerun", np.round(Pdc_out, 2),
          " AC rerun P", np.round(Sf_out.real, 2))
    # OTDF: transfer of 10 MW from bus 2 to bus 3 after outage of 1-3
    ptdf_23 = H3[:, 1] - H3[:, 2]
    otdf = ptdf_23 + L3[:, 1] * ptdf_23[1]
    otdf[1] = 0
    print("PTDF for a bus 2 -> bus 3 transfer:", np.round(ptdf_23, 4))
    print("OTDF for the same transfer with 1-3 out:", np.round(otdf, 4))
    print("Post-outage flows with an extra 10 MW from bus 2 to 3:", np.round(post + 10 * otdf, 2))
    c_x = copy.deepcopy(c_out)
    c_x["gen"][1, PG] += 10
    c_x["bus"][2, PD] += 10
    _, Pchk = dc_pf(c_x)
    print("  check by DC rerun:", np.round(Pchk, 2))
    out["H3"], out["L3"] = H3, L3

    print("=" * 78)
    print("6. IEEE 24-bus RTS")
    import pandapower as pp
    import pandapower.networks as pn
    net = pn.case24_ieee_rts()
    rts = from_pandapower(net)
    Vrts, okr, itr, histr, _ = newton(rts, record=True)
    pp_vm, pp_va = net.res_bus.vm_pu.values, net.res_bus.va_degree.values
    print(f"NR converged={okr} in {itr} iterations; max |Vm diff| vs pandapower "
          f"{np.max(np.abs(np.abs(Vrts) - pp_vm)):.2e} pu, max angle diff "
          f"{np.max(np.abs(np.rad2deg(np.angle(Vrts)) - pp_va)):.2e} deg")
    Vfr, okfr, itfr, histfr = fdlf(rts, record=True)
    print(f"FDLF converged={okfr} in {itfr} iterations")
    out["histr"], out["histfr"] = histr, histfr
    nb, nl = rts["bus"].shape[0], rts["branch"].shape[0]
    print(f"buses {nb}, branches {nl}, gross load {net.load.p_mw.sum():.0f} MW "
          f"(net bus demand {rts['bus'][:, PD].sum():.0f} MW: pandapower models "
          f"{len(net.sgen)} fixed-output units, {net.sgen.p_mw.sum():.0f} MW, as negative demand)")
    Sfr, Str = branch_flows(rts, Vrts)
    _, Pdcr = dc_pf(rts)
    err = Pdcr - Sfr.real
    big = np.abs(Sfr.real) >= 10
    print(f"DC vs AC from-end P: mean |err| {np.mean(np.abs(err)):.2f} MW, max |err| "
          f"{np.max(np.abs(err)):.2f} MW (branch {np.argmax(np.abs(err))}), mean rel err "
          f"(|P|>=10 MW) {100 * np.mean(np.abs(err[big]) / np.abs(Sfr.real[big])):.2f}%")
    loss_ac = (Sfr + Str).real.sum()
    print(f"AC losses {loss_ac:.2f} MW (DC model has none)")
    out["dc_ac"] = (Sfr.real, Pdcr)

    # LAC and DLAC on held-out scenarios
    terms = lac_terms(rts)
    train, test = [], []
    for i in range(160):
        c = perturbed(rts)
        Vi, oki, *_ = newton(c, V0=Vrts)
        if oki:
            sf, st = branch_flows(c, Vi)
            (train if i < 120 else test).append((c, Vi, sf, st))
    f_, t_ = rts["branch"][:, F_BUS].real.astype(int), rts["branch"][:, T_BUS].real.astype(int)
    k = dlac_fit(rts, terms, [(V_, sf, st) for _, V_, sf, st in train])
    print(f"DLAC fitted on {len(train)} AC solutions, tested on {len(test)} held-out scenarios")
    print("median |Vf||Vt| over RTS branches:", round(float(np.median(np.abs(Vrts[f_]) * np.abs(Vrts[t_]))), 4))
    print("median fitted k2 (angle term) for Pf:", np.round(np.median(k["Pf"][:, 1]), 4),
          " for Qf voltage term k1:", np.round(np.median(k["Qf"][:, 0]), 4))
    met = {"LAC": [], "DLAC": [], "DC": []}
    br = rts["branch"]
    f, t = br[:, F_BUS].real.astype(int), br[:, T_BUS].real.astype(int)
    for c, Vi, sf, st in test:
        ttrue, vtrue = np.angle(Vi), np.abs(Vi)
        dtrue = ttrue[f] - ttrue[t]
        bigP = np.abs(sf.real) >= 10
        bigQ = np.abs(sf.imag) >= 10
        for name, kk in (("LAC", None), ("DLAC", k)):
            th, Vm, fl = lac_solve(c, terms, kk)
            d = th[f] - th[t]
            met[name].append([
                100 * np.mean(np.abs(Vm - vtrue) / vtrue),
                100 * np.mean(np.abs(fl["Qf"][bigQ] - sf.imag[bigQ]) / np.abs(sf.imag[bigQ])),
                100 * np.mean(np.abs(d[bigP] - dtrue[bigP]) / np.abs(dtrue[bigP])),
                100 * np.mean(np.abs(fl["Pf"][bigP] - sf.real[bigP]) / np.abs(sf.real[bigP]))])
        thd, Pd = dc_pf(c)
        d = thd[f] - thd[t]
        met["DC"].append([np.nan, np.nan,
                          100 * np.mean(np.abs(d[bigP] - dtrue[bigP]) / np.abs(dtrue[bigP])),
                          100 * np.mean(np.abs(Pd[bigP] - sf.real[bigP]) / np.abs(sf.real[bigP]))])
    print("Mean relative error vs full AC on held-out scenarios (%):")
    print("model   |V| all buses   Qf (|Q|>=10)   angle diff (|P|>=10)   Pf (|P|>=10)")
    for name in ("DC", "LAC", "DLAC"):
        mm = np.nanmean(np.array(met[name]), axis=0)
        print(f"{name:5s}  {mm[0]:12.3f}  {mm[1]:13.2f}  {mm[2]:18.2f}  {mm[3]:14.2f}")
    out["lac"] = {n_: np.nanmean(np.array(v), axis=0) for n_, v in met.items()}

    print("=" * 78)
    print("7. Distribution power flow")
    # 7a. course-style 3-node feeder: 0 (substation) - 1 - 2
    z = np.array([0, 0.02 + 0.04j, 0.03 + 0.03j])
    par = np.array([-1, 0, 1])
    Sl = np.array([0, 0.4 + 0.2j, 0.3 + 0.1j])
    Vb, Jb, itb, hb = bfs(z, par, Sl, tol=1e-4)
    for h in hb:
        print(f"  BFS iter {h[0]}: |V1|={h[1][1]:.4f} |V2|={h[1][2]:.4f} max dV={h[2]:.1e}")
    loss = np.sum(z[1:] * np.abs(Jb[1:]) ** 2)
    print(f"  V1={np.abs(Vb[1]):.4f} at {np.rad2deg(np.angle(Vb[1])):.2f} deg, "
          f"V2={np.abs(Vb[2]):.4f} at {np.rad2deg(np.angle(Vb[2])):.2f} deg; losses {loss:.4f} pu; "
          f"substation S0={Vb[0] * np.conj(Jb[1]):.4f}")
    Vlin = lindistflow(z.real, z.imag, par, Sl)
    print(f"  LinDistFlow |V1|={Vlin[1]:.4f} |V2|={Vlin[2]:.4f}")
    out["bfs3"] = hb

    # 7b. IEEE 33-bus feeder (Baran and Wu)
    n33 = pn.case33bw()
    pp.runpp(n33, numba=False)
    f33 = from_pandapower(n33)
    base = f33["baseMVA"]
    brs = f33["branch"][f33["branch"][:, BR_STATUS].real > 0]
    nb33 = f33["bus"].shape[0]
    parent = np.full(nb33, -1)
    zz = np.zeros(nb33, dtype=complex)
    for row in brs:
        a_, b_ = int(row[F_BUS].real), int(row[T_BUS].real)
        parent[b_] = a_
        zz[b_] = row[BR_R].real + 1j * row[BR_X].real
    assert np.all(parent[1:] < np.arange(1, nb33))
    Sl33 = (f33["bus"][:, PD] + 1j * f33["bus"][:, QD]) / base
    V0 = f33["gen"][0, VG]
    V33, J33, it33, _ = bfs(zz, parent, Sl33, V0=V0, tol=1e-8)
    v_pp = n33.res_bus.vm_pu.values
    print(f"33-bus: {nb33} buses, load {Sl33.real.sum() * base:.3f} MW + {Sl33.imag.sum() * base:.2f} Mvar, "
          f"BFS {it33} iterations (tol 1e-8), min |V| {np.abs(V33).min():.4f} at bus "
          f"{np.argmin(np.abs(V33)) + 1}, max diff vs pandapower NR {np.max(np.abs(np.abs(V33) - v_pp)):.1e}")
    loss33 = np.sum(zz * np.abs(J33) ** 2) * base
    print(f"  losses {loss33.real * 1000:.1f} kW, {loss33.imag * 1000:.1f} kvar")
    # DistFlow residual check on the BFS solution: v_k = v_i - 2(rP + xQ) + (r^2 + x^2) l
    Sbr = np.zeros(nb33, dtype=complex)
    for k_ in range(1, nb33):
        Sbr[k_] = V33[parent[k_]] * np.conj(J33[k_])
    res = []
    for k_ in range(1, nb33):
        i_ = parent[k_]
        l_ = np.abs(J33[k_]) ** 2
        lhs = np.abs(V33[k_]) ** 2
        rhs = np.abs(V33[i_]) ** 2 - 2 * (zz[k_].real * Sbr[k_].real + zz[k_].imag * Sbr[k_].imag) \
            + np.abs(zz[k_]) ** 2 * l_
        res.append(abs(lhs - rhs))
    print(f"  DistFlow voltage equation residual on BFS solution: max {max(res):.1e}")
    Vl33 = lindistflow(zz.real, zz.imag, parent, Sl33, V0sq=V0 ** 2)
    print(f"  LinDistFlow min |V| {Vl33.min():.4f}; max |V| error vs BFS {np.max(np.abs(Vl33 - np.abs(V33))):.4f} pu")
    # with rooftop PV: 0.25 MW at each of buses 13-17 and 28-32 (1-based 14-18, 29-33), unity pf
    pv_buses = list(range(13, 18)) + list(range(28, 33))
    Spv = Sl33.copy()
    Spv[pv_buses] -= 0.25 / base
    Spv_heavy = Sl33.copy()
    Spv_heavy[pv_buses] -= 0.6 / base
    Vpv, Jpv, *_ = bfs(zz, parent, Spv, V0=V0, tol=1e-8)
    Vpv2, Jpv2, *_ = bfs(zz, parent, Spv_heavy, V0=V0, tol=1e-8)
    Vl_pv2 = lindistflow(zz.real, zz.imag, parent, Spv_heavy, V0sq=V0 ** 2)
    loss_pv = np.sum(zz * np.abs(Jpv) ** 2).real * base * 1000
    loss_pv2 = np.sum(zz * np.abs(Jpv2) ** 2).real * base * 1000
    print(f"  PV 2.5 MW total: min |V| {np.abs(Vpv).min():.4f}, max |V| {np.abs(Vpv).max():.4f}, losses {loss_pv:.1f} kW")
    print(f"  PV 6.0 MW total: min |V| {np.abs(Vpv2).min():.4f}, max |V| {np.abs(Vpv2).max():.4f} at bus "
          f"{np.argmax(np.abs(Vpv2)) + 1}, losses {loss_pv2:.1f} kW")
    Ssub = sum(Vpv2[0] * np.conj(Jpv2[k_]) for k_ in range(1, nb33) if parent[k_] == 0) * base
    print(f"  PV 6.0 MW: substation import {Ssub.real:.3f} MW (negative = export), LinDistFlow max err "
          f"{np.max(np.abs(Vl_pv2 - np.abs(Vpv2))):.4f} pu")
    out["feeder"] = dict(base=np.abs(V33), lin=Vl33, pv=np.abs(Vpv2), linpv=Vl_pv2, parent=parent)

    print("=" * 78)
    print("8. N-1 screening on the IEEE 24-bus RTS")
    stress = copy.deepcopy(rts)
    sf_ = 1.15
    stress["bus"][:, PD] *= sf_
    stress["bus"][:, QD] *= sf_
    gi = ~np.isin(stress["gen"][:, GEN_BUS].astype(int), bus_sets(stress)[0])
    stress["gen"][gi, PG] *= sf_
    Vs, oks, *_ = newton(stress, V0=Vrts)
    Sfs, Sts = branch_flows(stress, Vs)
    rate = stress["branch"][:, RATE_A].real
    load_base = np.maximum(np.abs(Sfs), np.abs(Sts)) / rate * 100
    print(f"Load scaled x{sf_}: {stress['bus'][:, PD].sum():.0f} MW, base-case max loading {load_base.max():.1f}%")
    Hs = ptdf(stress)
    _, _, _, _, As = dc_matrices(stress)
    Ls, dens = lodf(Hs, As)
    _, Pdcs = dc_pf(stress)
    bridges = np.where(np.abs(dens) <= 1e-6)[0]
    print("radial branches (outage islands a bus, LODF undefined):",
          [(int(stress['branch'][b_, F_BUS].real) + 1, int(stress['branch'][b_, T_BUS].real) + 1) for b_ in bridges])
    pairs = []
    n_ac_fail = 0
    import time
    t_lodf0 = time.perf_counter()
    PostL = Pdcs[:, None] + Ls * Pdcs[None, :]
    t_lodf = time.perf_counter() - t_lodf0
    t_ac = 0.0
    for c_ in range(nl):
        if c_ in bridges:
            continue
        on = np.ones(nl, bool)
        on[c_] = False
        cc = copy.deepcopy(stress)
        cc["branch"][c_, BR_STATUS] = 0
        t1 = time.perf_counter()
        Vc, okc, *_ = newton(cc, V0=Vs)
        t_ac += time.perf_counter() - t1
        if not okc:
            n_ac_fail += 1
            continue
        sfc, stc = branch_flows(cc, Vc, on)
        ac_load = np.maximum(np.abs(sfc), np.abs(stc)) / rate * 100
        dc_load = np.abs(PostL[:, c_]) / rate * 100
        for l in range(nl):
            if l == c_:
                continue
            pairs.append((c_, l, dc_load[l], ac_load[l], sfc[l].real))
    pairs = np.array(pairs)
    n_c = nl - len(bridges)
    ac_viol = pairs[:, 3] > 100
    dc_viol = pairs[:, 2] > 100
    print(f"contingencies screened {n_c}; AC failures {n_ac_fail}; monitored pairs {len(pairs)}")
    print(f"AC overloads (>100% of rating): {ac_viol.sum()} pairs in "
          f"{len(set(pairs[ac_viol, 0].astype(int)))} contingencies")
    print(f"DC/LODF flags at 100%: {dc_viol.sum()}; missed AC overloads {np.sum(ac_viol & ~dc_viol)}; "
          f"false alarms {np.sum(dc_viol & ~ac_viol)}")
    for thr in (90, 80):
        flag = pairs[:, 2] > thr
        print(f"  screen threshold {thr}%: flagged {flag.sum()}, missed {np.sum(ac_viol & ~flag)}, "
              f"AC re-runs needed {len(set(pairs[flag, 0].astype(int)))} of {n_c}")
    for row in pairs[ac_viol]:
        c_, l = int(row[0]), int(row[1])
        b = stress["branch"]
        print(f"  outage {int(b[c_, F_BUS].real) + 1}-{int(b[c_, T_BUS].real) + 1} -> branch "
              f"{int(b[l, F_BUS].real) + 1}-{int(b[l, T_BUS].real) + 1}: AC {row[3]:.1f}%  DC/LODF {row[2]:.1f}%")
    w = np.argmax(pairs[:, 3] - pairs[:, 2])
    c_, l = int(pairs[w, 0]), int(pairs[w, 1])
    cc = copy.deepcopy(stress)
    cc["branch"][c_, BR_STATUS] = 0
    on = np.ones(nl, bool)
    on[c_] = False
    Vc, okc_, itc_, *_ = newton(cc, V0=Vs)
    sfc, stc = branch_flows(cc, Vc, on)
    b = stress["branch"]
    fb, tb = int(b[l, F_BUS].real), int(b[l, T_BUS].real)
    print(f"  NR iterations for this contingency from the base case: {itc_}; DC+LODF predicted flow on the "
          f"branch {PostL[l, c_]:.1f} MW; AC branch loss {(sfc[l] + stc[l]).real:.1f} MW")
    print("  note: generator reactive limits are not enforced in this script")
    Vlow0 = Vs.copy()
    Vlow0[tb] = 0.35 * np.exp(1j * np.angle(Vs[tb]))
    Vlo, oklo, *_ = newton(cc, V0=Vlow0, maxit=40)
    print(f"  low-voltage root from a 0.35 pu start: converged={oklo}, |V{tb + 1}|={abs(Vlo[tb]):.3f}")
    cr = copy.deepcopy(cc)
    cr["bus"][tb, BS] = 0
    Vr_, okr_, *_ = newton(cr, V0=Vs)
    sfr, str_ = branch_flows(cr, Vr_, on)
    print(f"  reactor at bus {tb + 1} switched out: converged={okr_}, |V{tb + 1}|={abs(Vr_[tb]):.3f}, branch "
          f"{fb + 1}-{tb + 1} loading {max(abs(sfr[l]), abs(str_[l])) / rate[l] * 100:.1f}%")
    print(f"largest DC miss: outage {int(b[c_, F_BUS].real) + 1}-{int(b[c_, T_BUS].real) + 1}, branch "
          f"{fb + 1}-{tb + 1}: from-end P {sfc[l].real:.1f} MW Q {sfc[l].imag:.1f} Mvar, to-end P "
          f"{stc[l].real:.1f} Q {stc[l].imag:.1f}; rating {rate[l]:.0f} MVA; |V| bus {fb + 1} "
          f"{abs(Vc[fb]):.3f} bus {tb + 1} {abs(Vc[tb]):.3f} (pre-outage {abs(Vs[tb]):.3f}); "
          f"bus {tb + 1} shunt Bs {stress['bus'][tb, BS]:.0f} Mvar; min |V| post {np.abs(Vc).min():.3f}")
    dP = pairs[:, 2] - pairs[:, 3]
    print(f"DC-LODF loading minus AC loading: mean {np.mean(dP):.2f} pts, 5th pct {np.percentile(dP, 5):.1f}, "
          f"95th pct {np.percentile(dP, 95):.1f}")
    print(f"time: LODF all contingencies {t_lodf * 1e3:.2f} ms vs AC NR runs {t_ac * 1e3:.0f} ms (this machine)")
    out["n1"] = pairs

    print("=" * 78)
    print("9. ML surrogate: MLP trained on intact topology")
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    def sample(case_, on=None, n=1):
        X, Yv = [], []
        while len(X) < n:
            c = perturbed(case_, lo=0.75, hi=1.1)
            if on is not None:
                c["branch"][~on, BR_STATUS] = 0
            Vi, oki, *_ = newton(c, V0=Vrts)
            if not oki:
                continue
            Sinj = sbus(c)                # net injections at every bus (generation minus load)
            X.append(np.r_[Sinj.real, Sinj.imag])
            Yv.append(np.r_[np.rad2deg(np.angle(Vi)), np.abs(Vi)])
        return np.array(X), np.array(Yv)

    Xtr, Ytr = sample(rts, n=3000)
    Xte, Yte = sample(rts, n=300)
    sx, sy = StandardScaler().fit(Xtr), StandardScaler().fit(Ytr)
    mlp = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=400, random_state=0,
                       early_stopping=True, tol=1e-7, n_iter_no_change=20)
    mlp.fit(sx.transform(Xtr), sy.transform(Ytr))

    def evaluate(X, Yv):
        Yp = sy.inverse_transform(mlp.predict(sx.transform(X)))
        return (np.mean(np.abs(Yp[:, :nb] - Yv[:, :nb])), np.mean(np.abs(Yp[:, nb:] - Yv[:, nb:])),
                np.max(np.abs(Yp[:, :nb] - Yv[:, :nb])))

    e_in = evaluate(Xte, Yte)
    import time as _t
    x1 = sx.transform(Xte[:1])
    t1 = _t.perf_counter()
    for _ in range(1000):
        mlp.predict(x1)
    t_pred = (_t.perf_counter() - t1) / 1000
    t1 = _t.perf_counter()
    for _ in range(20):
        newton(rts, V0=Vrts)
    t_nr = (_t.perf_counter() - t1) / 20
    print(f"one MLP prediction {t_pred * 1e6:.0f} microseconds; one NR solve (warm start) {t_nr * 1e3:.2f} ms (this machine)")
    print(f"intact topology (seen): angle MAE {e_in[0]:.3f} deg, |V| MAE {e_in[1]:.5f} pu, max angle err {e_in[2]:.2f} deg")
    _, _, _, _, Ar = dc_matrices(rts)
    Hr = ptdf(rts)
    _, denr = lodf(Hr, Ar)
    outages = [c_ for c_ in range(nl) if abs(denr[c_]) > 1e-6]
    per_out = []
    for c_ in outages:
        on = np.ones(nl, bool)
        on[c_] = False
        Xo, Yo = sample(rts, on=on, n=30)
        e = evaluate(Xo, Yo)
        per_out.append((c_, e[0], e[1], e[2]))
    per_out = np.array(per_out)
    print(f"N-1 topologies (never seen, {len(outages)} outages x 30 scenarios): angle MAE mean "
          f"{per_out[:, 1].mean():.3f} deg, worst outage {per_out[:, 1].max():.3f} deg (branch "
          f"{int(rts['branch'][int(per_out[np.argmax(per_out[:, 1]), 0]), F_BUS].real) + 1}-"
          f"{int(rts['branch'][int(per_out[np.argmax(per_out[:, 1]), 0]), T_BUS].real) + 1}), "
          f"max single-bus angle err {per_out[:, 3].max():.2f} deg")
    print(f"ratio of mean N-1 angle MAE to intact MAE: {per_out[:, 1].mean() / e_in[0]:.1f}x")
    # Model B: topology as input (branch status), half of outages in training
    rng2 = np.random.default_rng(7)
    perm = rng2.permutation(outages)
    seen, unseen = perm[: len(perm) // 2], perm[len(perm) // 2:]

    def sample_topo(c_list, n_each):
        X, Yv = [], []
        for c_ in c_list:
            on = np.ones(nl, bool)
            if c_ is not None:
                on[c_] = False
            Xo, Yo = sample(rts, on=on if c_ is not None else None, n=n_each)
            X.append(np.c_[Xo, np.tile(on.astype(float), (len(Xo), 1))])
            Yv.append(Yo)
        return np.vstack(X), np.vstack(Yv)

    XtrB, YtrB = sample_topo([None] + list(seen), 150)
    sxB, syB = StandardScaler().fit(XtrB), StandardScaler().fit(YtrB)
    mlpB = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=400, random_state=0,
                        early_stopping=True, tol=1e-7, n_iter_no_change=20)
    mlpB.fit(sxB.transform(XtrB), syB.transform(YtrB))

    def evalB(c_list):
        res_ = []
        for c_ in c_list:
            Xo, Yo = sample_topo([c_], 30)
            Yp = syB.inverse_transform(mlpB.predict(sxB.transform(Xo)))
            res_.append(np.mean(np.abs(Yp[:, :nb] - Yo[:, :nb])))
        return np.array(res_)

    eB_int = evalB([None])
    eB_seen = evalB(seen)
    eB_unseen = evalB(unseen)
    print(f"Topology-aware MLP ({len(XtrB)} training samples): angle MAE intact {eB_int.mean():.3f}, "
          f"seen outages {eB_seen.mean():.3f}, unseen outages {eB_unseen.mean():.3f} deg "
          f"(worst unseen {eB_unseen.max():.3f})")
    out["ml"] = dict(intact=e_in, per_out=per_out, B=(eB_int.mean(), eB_seen.mean(), eB_unseen.mean(),
                                                     eB_seen, eB_unseen))

    import pickle
    with open(Path("/tmp") / "ch04_results.pkl", "wb") as fh:
        pickle.dump((out, c3), fh)
    if make_figs:
        figures(out, c3)
    return out


# ----------------------------------------------------------------------------- figures
def figures(out, c3):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    from bookstyle import apply, save, COLORS, FULL
    apply()
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal"})
    D, A, M, G1, G2, FI = (COLORS[k] for k in ("dark", "accent", "mid", "gray1", "gray2", "fill"))

    # Figure 4.1: solved 3-bus network
    V, Sf, St = out["V3"], out["Sf3"], out["St3"]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.set_axis_off()
    pos = {0: (0.0, 1.0), 1: (2.0, 1.0), 2: (1.0, 0.0)}
    lab = {0: "Bus 1 (slack)", 1: "Bus 2 (PV)", 2: "Bus 3 (PQ)"}
    for i, (x, y) in pos.items():
        ax.plot([x - 0.32, x + 0.32], [y, y], color=D, lw=4, ls="-", solid_capstyle="butt")
        txt = f"{lab[i]}\n|V| = {abs(V[i]):.4f} pu, {np.rad2deg(np.angle(V[i])):.2f}°"
        if y > 0.5:
            ax.text(x, y + 0.08, txt, ha="center", va="bottom", fontsize=7.5, color=D)
        else:
            ax.text(x + 0.4, y, txt, ha="left", va="center", fontsize=7.5, color=D)
    for l, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
        (x1, y1), (x2, y2) = pos[i], pos[j]
        ax.plot([x1, x2], [y1, y2], color=G1, lw=1.2, ls="-", zorder=0)
        xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
        txt = f"{Sf[l].real:.1f} MW\n{Sf[l].imag:+.1f} Mvar"
        off = {(0, 1): (0, 0.1), (0, 2): (-0.38, -0.02), (1, 2): (0.38, -0.02)}[(i, j)]
        ax.text(xm + off[0], ym + off[1], txt, ha="center", va="center", fontsize=7, color=D,
                bbox=dict(boxstyle="round,pad=0.2", fc=FI, ec=G2, lw=0.5))
        dx, dy = x2 - x1, y2 - y1
        a0 = 0.70 if (i, j) == (0, 1) else 0.42
        ax.add_patch(FancyArrowPatch((x1 + a0 * dx, y1 + a0 * dy), (x1 + (a0 + 0.16) * dx, y1 + (a0 + 0.16) * dy),
                                     arrowstyle="-|>", mutation_scale=10, color=D, lw=1.2))
    Sinj = V * np.conj(make_ybus(c3) @ V) * 100
    ax.annotate(f"Slack gen.\n{Sinj[0].real:.1f} MW, {Sinj[0].imag:.1f} Mvar", xy=(-0.32, 1.0),
                xytext=(-0.95, 0.55), fontsize=7, color=D, ha="center",
                arrowprops=dict(arrowstyle="-", color=G2, lw=0.6))
    ax.annotate(f"Gen. 50.0 MW\n{Sinj[1].imag:.1f} Mvar", xy=(2.32, 1.0), xytext=(2.95, 0.55),
                fontsize=7, color=D, ha="center", arrowprops=dict(arrowstyle="-", color=G2, lw=0.6))
    ax.annotate("", xy=(1.0, -0.5), xytext=(1.0, -0.02),
                arrowprops=dict(arrowstyle="-|>", color=A, lw=1.2))
    ax.text(1.0, -0.56, "Load 120 MW, 50 Mvar", color=A, fontsize=7.5, ha="center", va="top")
    ax.set_xlim(-1.4, 3.4)
    ax.set_ylim(-0.8, 1.45)
    save(fig, "fig_04_01", chapter=4)

    # Figure 4.2: convergence NR vs FDLF on 3-bus and 24-bus
    fig, ax = plt.subplots(figsize=FULL)
    for hist, lbl, ls, mk, col in ((out["hist3"], "Newton-Raphson, 3-bus", "-", "o", D),
                                   (out["histr"], "Newton-Raphson, 24-bus RTS", "--", "s", M)):
        ax.semilogy([h[0] for h in hist], [max(h[3], 1e-16) for h in hist], ls=ls, marker=mk,
                    color=col, label=lbl, ms=4)
    for hist, lbl, ls, mk, col in ((out["histf3"], "Fast decoupled, 3-bus", ":", "^", G1),
                                   (out["histfr"], "Fast decoupled, 24-bus RTS", "-.", "v", G1)):
        ax.semilogy([h[0] for h in hist], [max(h[1], 1e-16) for h in hist], ls=ls, marker=mk,
                    color=col, label=lbl, ms=3.5)
    ax.axhline(1e-8, color=A, lw=0.9)
    ax.text(0.2, 2e-8, "tolerance 1e-8 pu", color=A, fontsize=7)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Largest power mismatch (pu)")
    ax.legend(loc="upper right")
    save(fig, "fig_04_02", chapter=4)

    # Figure 4.3: tap and phase shifter
    tr, ps = out["tap_res"], out["ps_res"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=FULL)
    a1.plot(ps[:, 0], ps[:, 1], color=D, ls="-", marker="o", ms=3, label="Line 1-3, AC")
    a1.plot(ps[:, 0], ps[:, 2], color=D, ls="--", label="Line 1-3, DC")
    a1.plot(ps[:, 0], ps[:, 3], color=M, ls="-.", label="Line 1-2, AC")
    a1.plot(ps[:, 0], ps[:, 4], color=G1, ls=":", label="Line 2-3, AC")
    a1.set_xlabel("Phase shift on line 1-3 (degrees)")
    a1.set_ylabel("Real power flow (MW)")
    a1.set_title("(a) Phase shifter steers MW")
    a1.legend(fontsize=6.5)
    a2.plot(tr[:, 0], tr[:, 1], color=D, ls="-", marker="o", ms=3)
    a2.set_xlabel("Tap ratio on branch 2-3 (pu)")
    a2.set_ylabel("|V3| (pu), solid line", color=D)
    a2.tick_params(axis="y", colors=D)
    a2b = a2.twinx()
    a2b.plot(tr[:, 0], tr[:, 2], color=A, ls="--", marker="s", ms=3)
    a2b.set_ylabel("Q sent 2 to 3 (Mvar), dashed line", color=A)
    a2b.tick_params(axis="y", colors=A)
    a2b.spines["right"].set_visible(True)
    a2b.grid(False)
    a2.set_title("(b) Tap ratio steers voltage and Mvar")
    save(fig, "fig_04_03", chapter=4)

    # Figure 4.4: DC vs AC flows on RTS
    Pac, Pdc = out["dc_ac"]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    lim = max(np.abs(Pac).max(), np.abs(Pdc).max()) * 1.08
    ax.plot([-lim, lim], [-lim, lim], color=G2, ls="-", lw=0.8)
    ax.scatter(Pac, Pdc, s=14, color=D, zorder=3)
    k = np.argmax(np.abs(Pdc - Pac))
    ax.scatter([Pac[k]], [Pdc[k]], s=30, facecolor="none", edgecolor=A, lw=1.2, zorder=4)
    ax.annotate(f"largest gap {Pdc[k] - Pac[k]:+.1f} MW", xy=(Pac[k], Pdc[k]),
                xytext=(Pac[k] - 0.55 * lim, Pdc[k] + 0.25 * lim), color=A, fontsize=7,
                arrowprops=dict(arrowstyle="-", color=A, lw=0.6))
    ax.set_xlabel("AC power flow, sending-end P (MW)")
    ax.set_ylabel("DC power flow (MW)")
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    save(fig, "fig_04_04", chapter=4)

    # Figure 4.5: 33-bus feeder voltage profile, main trunk buses 1-18 and lateral 26-33
    fd = out["feeder"]
    path = list(range(0, 18))
    x = np.arange(1, 19)
    fig, ax = plt.subplots(figsize=FULL)
    ax.plot(x, fd["base"][path], color=D, ls="-", marker="o", ms=3, label="No solar, BFS (exact)")
    ax.plot(x, fd["lin"][path], color=D, ls="--", label="No solar, LinDistFlow")
    ax.plot(x, fd["pv"][path], color=M, ls="-", marker="s", ms=3, label="6 MW rooftop solar, BFS (exact)")
    ax.plot(x, fd["linpv"][path], color=M, ls=":", label="6 MW rooftop solar, LinDistFlow")
    ax.axhline(0.95, color=A, lw=0.9)
    ax.axhline(1.05, color=A, lw=0.9)
    ax.text(1.2, 0.953, "0.95 pu", color=A, fontsize=7)
    ax.text(1.2, 1.043, "1.05 pu", color=A, fontsize=7)
    ax.set_xlabel("Bus along the main trunk of the IEEE 33-bus feeder")
    ax.set_ylabel("Voltage magnitude (pu)")
    ax.set_xticks(x)
    ax.legend(loc="lower left", ncol=2)
    save(fig, "fig_04_05", chapter=4)

    # Figure 4.6: N-1 screening scatter
    pairs = out["n1"]
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.plot([0, 200], [0, 200], color=G2, ls="-", lw=0.8)
    ax.axvline(100, color=A, lw=0.8)
    ax.axhline(100, color=A, lw=0.8)
    acv = pairs[:, 3] > 100
    ax.scatter(pairs[~acv, 3], pairs[~acv, 2], s=5, color=G1, alpha=0.6, label="Within rating (AC)")
    ax.scatter(pairs[acv, 3], pairs[acv, 2], s=16, color=D, marker="D", label="Overloaded (AC)")
    ax.set_xlabel("Post-contingency loading, full AC (% of rating)")
    ax.set_ylabel("Predicted loading, DC + LODF (%)")
    ax.set_xlim(0, max(160, pairs[:, 3].max() * 1.05))
    ax.set_ylim(0, max(160, pairs[:, 2].max() * 1.05))
    wk = np.argmax(pairs[:, 3])
    ax.annotate("outage 6-10,\nbranch 2-6", xy=(pairs[wk, 3], pairs[wk, 2]),
                xytext=(pairs[wk, 3] - 30, pairs[wk, 2] + 35), fontsize=7, color=D, ha="center",
                arrowprops=dict(arrowstyle="-", color=D, lw=0.6))
    ax.legend(loc="upper left")
    save(fig, "fig_04_06", chapter=4)

    # Figure 4.7: ML surrogate error by topology
    ml = out["ml"]
    po = ml["per_out"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=FULL, gridspec_kw=dict(width_ratios=[1.5, 1]))
    srt = np.sort(po[:, 1])
    a1.bar(np.arange(len(srt)), srt, color=G1, width=0.8, label="N-1 grid (never seen)")
    a1.axhline(ml["intact"][0], color=A, lw=1.0, ls="-", label=f"Intact grid ({ml['intact'][0]:.3f}°)")
    a1.legend(loc="upper left")
    a1.set_yscale("log")
    a1.set_ylim(0.005, srt.max() * 4)
    a1.set_xlabel("Single-branch outage, sorted by error")
    a1.set_ylabel("Angle MAE (degrees, log scale)")
    a1.set_title("(a) Topology-blind MLP")
    B = ml["B"]
    a2.bar([0, 1, 2], [B[0], B[1], B[2]], color=[D, M, A], width=0.6)
    a2.set_xticks([0, 1, 2])
    a2.set_xticklabels(["Intact", "Seen\noutages", "Unseen\noutages"])
    a2.set_ylabel("Angle MAE (degrees)")
    a2.set_title("(b) Topology as input")
    for i, v in enumerate(B[:3]):
        a2.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    save(fig, "fig_04_07", chapter=4)
    print("figures written to images/ch04/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--figs-only", action="store_true", help="redraw figures from the last run's cache")
    args = ap.parse_args()
    if args.figs_only:
        import pickle
        with open(Path("/tmp") / "ch04_results.pkl", "rb") as fh:
            figures(*pickle.load(fh))
    else:
        main(make_figs=not args.no_figs)
