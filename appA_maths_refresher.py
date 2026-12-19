"""Appendix A, Mathematics refresher: every number in the appendix's worked examples.

Run from the repository root:
    python3 companion/appA_maths_refresher.py

Needs NumPy and SciPy only. Runs in a few seconds. All inputs are stated below; none come
from a real plant.

Examples
  A.1  Complex power from a voltage and a current phasor; the operator a
  A.2  A three-bus DC power flow solved as B theta = P (LU, not the inverse)
  A.3  Fill-in: why bus ordering matters for sparse LU (arrow matrix)
  A.4  Eigenvalues of the linearized swing equation: the electromechanical mode
  A.5  Forward Euler against RK4 on the swing equation after a fault
  A.6  Economic dispatch: KKT conditions by hand, and the LP dual as the price
  A.7  A tiny commitment MILP and its LP relaxation
  A.8  Capacity outage probability table for three units, and LOLP
  A.9  Monte Carlo estimate of the same LOLP, with its standard error
  A.10 Base rates: precision of a good classifier on a rare event
  A.11 Chi-square threshold for the bad-data test
"""
import numpy as np
from scipy import linalg, stats
from scipy.integrate import solve_ivp
from scipy.optimize import linprog, milp, LinearConstraint, Bounds


def hdr(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def ex_a1():
    hdr("A.1 Complex power S = V I*")
    V = 230 * np.exp(1j * 0)                  # V rms, reference
    I = 10 * np.exp(-1j * np.deg2rad(30))     # A rms, lagging by 30 degrees
    S = V * np.conj(I)
    print(f"S = {S.real:.1f} W + j{S.imag:.1f} var; |S| = {abs(S):.0f} VA, angle {np.angle(S, deg=True):.1f} deg")
    print(f"power factor = {np.cos(np.angle(S)):.3f} lagging")
    a = np.exp(2j * np.pi / 3)
    print(f"a = {a:.4f}; a^2 = {a*a:.4f}; 1 + a + a^2 = {abs(1 + a + a*a):.2e}")


def ex_a2():
    hdr("A.2 DC power flow on three buses (x = 0.1 pu each line, 100 MVA base)")
    x = 0.1
    lines = [(0, 1), (0, 2), (1, 2)]
    B = np.zeros((3, 3))
    for i, k in lines:
        b = 1 / x
        B[i, i] += b; B[k, k] += b; B[i, k] -= b; B[k, i] -= b
    print("full B matrix (singular):\n", B, "\nrank", np.linalg.matrix_rank(B))
    P = np.array([1.5, -0.5, -1.0])           # pu: inject 150 MW at bus 1, loads 50 and 100 MW
    Br = B[1:, 1:]
    lu, piv = linalg.lu_factor(Br)
    th = np.zeros(3)
    th[1:] = linalg.lu_solve((lu, piv), P[1:])
    print(f"angles (deg): {np.rad2deg(th).round(3)}")
    for i, k in lines:
        print(f"  flow {i+1}-{k+1}: {(th[i]-th[k])/x*100:.2f} MW")
    print(f"condition number of reduced B: {np.linalg.cond(Br):.2f}")


def ex_a3():
    hdr("A.3 Fill-in of an arrow matrix (one hub bus joined to n others)")
    n = 8
    A = np.eye(n + 1) * 4.0
    A[0, 1:] = A[1:, 0] = -1.0                # hub is row/column 0
    for name, order in (("hub first", list(range(n + 1))), ("hub last", list(range(1, n + 1)) + [0])):
        M = A[np.ix_(order, order)]
        _, L, U = linalg.lu(M)
        nnz = np.count_nonzero(np.abs(L) > 1e-12) + np.count_nonzero(np.abs(U) > 1e-12) - (n + 1)
        print(f"  {name}: nonzeros in A = {np.count_nonzero(M)}, in L+U = {nnz}")


def ex_a4():
    hdr("A.4 Linearized swing equation: eigenvalues")
    H, f0 = 3.0, 50.0
    w0 = 2 * np.pi * f0
    Pmax, Pm = 1.1 / 0.85, 0.9                # Chapter 2 machine: E'=1.1, X=0.85, Pm=0.9
    d0 = np.arcsin(Pm / Pmax)
    Ks = Pmax * np.cos(d0)                    # synchronizing coefficient, pu power per rad
    for D in (0.0, 2.0):
        A = np.array([[0, w0], [-Ks / (2 * H), -D / (2 * H)]])
        lam = np.linalg.eigvals(A)
        lam1 = lam[np.argmax(lam.imag)]
        zeta = -lam1.real / abs(lam1)
        print(f"  D = {D}: delta0 = {np.rad2deg(d0):.1f} deg, Ks = {Ks:.3f}, eig = {lam1:.3f}, "
              f"f = {lam1.imag/2/np.pi:.2f} Hz, damping ratio = {zeta:.3f}")


def swing_rhs(t, y, H, w0, Pm, Pmax_fault, Pmax_post, tc):
    d, w = y
    Pmax = Pmax_fault if t < tc else Pmax_post
    return [w0 * w, (Pm - Pmax * np.sin(d)) / (2 * H)]


def ex_a5():
    hdr("A.5 Euler against RK4, swing equation after a three-phase fault")
    H, w0, Pm = 3.0, 2 * np.pi * 50, 0.8
    E, V = 1.1, 1.0
    Xpre, Xpost = 0.3 + 0.15 + 0.25, 0.3 + 0.15 + 0.5   # Chapter 9 network: two 0.5 pu lines, then one
    d0 = np.arcsin(Pm / (E * V / Xpre))
    tc = 0.10
    args = (H, w0, Pm, 0.0, E * V / Xpost, tc)
    ref = solve_ivp(swing_rhs, (0, 1.0), [d0, 0.0], args=args, max_step=1e-4, rtol=1e-10, atol=1e-12)
    dmax_ref = np.rad2deg(ref.y[0].max())
    print(f"  initial angle {np.rad2deg(d0):.2f} deg; reference max angle {dmax_ref:.2f} deg")

    def rhs(n, h, y):
        """Right-hand side for step n. The whole step uses one network: faulted if the step
        starts before the clearing time, post-fault otherwise. Counting steps (not summing h)
        keeps the clearing instant exactly on a step boundary, so no stage of a step straddles
        the discontinuity and each method shows its own order of accuracy."""
        t_mid = (n + 0.5) * h
        return np.array(swing_rhs(t_mid, y, *args))

    def euler(h):
        y, dmax = np.array([d0, 0.0]), d0
        for n in range(int(round(1.0 / h))):
            y = y + h * rhs(n, h, y)
            dmax = max(dmax, y[0])
        return np.rad2deg(dmax)

    def rk4(h):
        y, dmax = np.array([d0, 0.0]), d0
        for n in range(int(round(1.0 / h))):
            f = lambda y: rhs(n, h, y)
            k1 = f(y); k2 = f(y + h/2*k1); k3 = f(y + h/2*k2); k4 = f(y + h*k3)
            y = y + h/6 * (k1 + 2*k2 + 2*k3 + k4)
            dmax = max(dmax, y[0])
        return np.rad2deg(dmax)

    for h in (0.01, 0.001):
        e, r = euler(h), rk4(h)
        print(f"  step {h*1000:.0f} ms: Euler max {e:.2f} deg (error {e-dmax_ref:+.2f}), "
              f"RK4 max {r:.2f} deg (error {r-dmax_ref:+.4f})")


def ex_a6():
    hdr("A.6 Economic dispatch: KKT by hand and the LP dual")
    a = np.array([0.004, 0.006]); b = np.array([20.0, 18.0]); D = 500.0
    # Equal incremental cost: 2 a_i P_i + b_i = lambda, sum P = D
    lam = (D + np.sum(b / (2 * a))) / np.sum(1 / (2 * a))
    P = (lam - b) / (2 * a)
    print(f"  lambda = {lam:.2f} $/MWh, P = {P.round(1)} MW, cost = {np.sum(a*P**2 + b*P):,.0f} $/h")
    # Piecewise-linear version: two 150 MW segments per unit from 0 to 300 MW, LP
    segs = []
    for ai, bi in zip(a, b):
        for lo, hi in ((0, 150), (150, 300)):
            slope = (ai * hi**2 + bi * hi - ai * lo**2 - bi * lo) / (hi - lo)
            segs.append(slope)
    c = np.array(segs)
    res = linprog(c, A_eq=np.ones((1, 4)), b_eq=[D], bounds=[(0, 150)] * 4, method="highs")
    print(f"  segment prices {c.round(2)} $/MWh")
    print(f"  LP dispatch by segment {res.x.round(1)}; dual of balance = {res.eqlin.marginals[0]:.2f} $/MWh")


def ex_a7():
    hdr("A.7 One-hour commitment: MILP against its LP relaxation")
    # three units: marginal cost $/MWh, no-load cost $/h, Pmin, Pmax (MW)
    mc = np.array([20.0, 25.0, 40.0]); nl = np.array([1000.0, 400.0, 100.0])
    pmin = np.array([100.0, 50.0, 20.0]); pmax = np.array([400.0, 200.0, 100.0]); D = 450.0
    # variables: p1..p3, u1..u3
    c = np.concatenate([mc, nl])
    A = [np.concatenate([np.ones(3), np.zeros(3)])]; lb = [D]; ub = [D]
    for i in range(3):
        row = np.zeros(6); row[i] = 1; row[3 + i] = -pmax[i]; A.append(row); lb.append(-np.inf); ub.append(0)
        row = np.zeros(6); row[i] = 1; row[3 + i] = -pmin[i]; A.append(row); lb.append(0); ub.append(np.inf)
    cons = LinearConstraint(np.array(A), lb, ub)
    bnds = Bounds(np.zeros(6), np.concatenate([pmax, np.ones(3)]))
    mip = milp(c, constraints=cons, bounds=bnds, integrality=np.array([0, 0, 0, 1, 1, 1]))
    lp = milp(c, constraints=cons, bounds=bnds, integrality=np.zeros(6))
    print(f"  MILP: cost {mip.fun:,.0f} $/h, p = {mip.x[:3].round(1)}, u = {mip.x[3:].round(2)}")
    print(f"  LP relaxation: cost {lp.fun:,.0f} $/h, p = {lp.x[:3].round(1)}, u = {lp.x[3:].round(3)}")
    print(f"  integrality gap = {(mip.fun - lp.fun)/mip.fun*100:.2f}%")


def ex_a8():
    hdr("A.8 COPT for three 100 MW units, FOR = 0.05")
    q, c = 0.05, 100
    P = {0: 1.0}                               # available capacity -> probability
    for _ in range(3):
        new = {}
        for C, p in P.items():
            new[C + c] = new.get(C + c, 0) + p * (1 - q)
            new[C] = new.get(C, 0) + p * q
        P = new
    for C in sorted(P, reverse=True):
        print(f"  {C:3d} MW available: {P[C]:.6f}")
    L = 250
    lolp = sum(p for C, p in P.items() if C < L)
    eu = sum(p * (L - C) for C, p in P.items() if C < L)
    print(f"  load {L} MW: LOLP = {lolp:.6f}, expected unserved = {eu:.3f} MW")
    return lolp


def ex_a9(lolp):
    hdr("A.9 Monte Carlo estimate of the same LOLP")
    rng = np.random.default_rng(7)
    for N in (1_000, 100_000):
        up = rng.random((N, 3)) > 0.05
        short = (up.sum(axis=1) * 100) < 250
        p = short.mean(); se = np.sqrt(p * (1 - p) / N)
        print(f"  N = {N:>7,}: estimate {p:.4f}, standard error {se:.4f}, exact {lolp:.4f}")


def ex_a10():
    hdr("A.10 Base rates")
    prev, recall, spec = 0.005, 0.95, 0.99
    tp = recall * prev; fp = (1 - spec) * (1 - prev)
    print(f"  per 10,000 cases: events {prev*1e4:.0f}, caught {tp*1e4:.1f}, false alarms {fp*1e4:.1f}")
    print(f"  precision = {tp/(tp+fp):.3f}")


def ex_a11():
    hdr("A.11 Chi-square threshold")
    for m, n in ((8, 3), (12, 5)):
        dof = m - n
        print(f"  m = {m}, n = {n}: dof = {dof}, 99% threshold = {stats.chi2.ppf(0.99, dof):.2f}, "
              f"95% = {stats.chi2.ppf(0.95, dof):.2f}")


if __name__ == "__main__":
    ex_a1(); ex_a2(); ex_a3(); ex_a4(); ex_a5(); ex_a6(); ex_a7()
    lolp = ex_a8(); ex_a9(lolp); ex_a10(); ex_a11()
