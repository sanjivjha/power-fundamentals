"""Companion script for Chapter 2, Machines, lines, and networks (Power Fundamentals).

Every number quoted in the chapter's worked examples is computed here, and every figure in
images/ch02/ is drawn here. Run from the repository root:

    python3 companion/ch02_machines_lines.py            # print results and redraw figures
    python3 companion/ch02_machines_lines.py --no-figs  # print results only

Needs numpy, scipy and matplotlib. Section 7 (IEEE 24-bus sparsity) also needs pandapower
(pip install pandapower), which ships the IEEE Reliability Test System data; it is skipped
if pandapower is missing.

Sources for the input data (see docs/research/ch02.md):
  - Machine reactances: T. Overbye, ECEN 667 Lecture 8, Texas A&M, 2021 (100 MVA base example).
  - 400 kV twin-Moose SIL of 517 MW: POSOCO letter of 12 Jan 2013, CERC report Annexure-XXIV.
  - Transformer impedances and taps: CEA, Standard Specifications for Transformers and Reactors.
  - Cost-curve test data: Power System Operations and Modeling course, Xingpeng Li (CC BY 4.0).
Values marked ASSUMED are illustrative choices made for the example, not measured data.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))

F = 50.0                      # Hz
W = 2 * np.pi * F
SQ3 = np.sqrt(3)


def hdr(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


# --------------------------------------------------------------------------- 1. Fuel to MW
def heat_rate_and_cost():
    hdr("1. Heat rate and quadratic cost curve")
    hr_btu = 12500.0                                   # Btu/kWh (course example)
    eta = 3412.0 / hr_btu
    hr_kj = hr_btu * 1.055056                          # kJ/kWh
    print(f"Heat rate 12,500 Btu/kWh -> efficiency {eta:.1%}, {hr_kj:,.0f} kJ/kWh")
    # cost of one MWh: heat rate 10 MBtu/MWh, coal $40/ton, 25 MBtu/ton (course example)
    for hr in (10.0, 15.0):
        print(f"  heat rate {hr:.0f} MBtu/MWh -> fuel cost {hr * 40 / 25:.0f} $/MWh")
    P = np.array([30, 50, 70, 90, 110.0])
    C = np.array([1253, 1840, 2453, 3049, 3670.0])
    A = np.column_stack([np.ones_like(P), P, P ** 2])
    coef, *_ = np.linalg.lstsq(A, C, rcond=None)
    a, b, c = coef
    resid = C - A @ coef
    print(f"C(P) = {a:.2f} + {b:.4f} P + {c:.6f} P^2   ($/h, P in MW)")
    print(f"  residuals ($/h): {np.round(resid, 2)}; RMS {np.sqrt(np.mean(resid ** 2)):.2f}")
    for p in (50, 100):
        print(f"  incremental cost at {p} MW: {b + 2 * c * p:.2f} $/MWh; average {(a + b * p + c * p * p) / p:.2f} $/MWh")
    return coef


# --------------------------------------------------------------------------- 2. Machine
def machine():
    hdr("2. Synchronous machine: one machine on an infinite bus")
    E, V = 1.1, 1.0
    Xd_t, Xt, Xl = 0.3, 0.15, 0.4
    res = {}
    for name, xl in (("both lines", Xl), ("one line out", 2 * Xl)):
        X = Xd_t + Xt + xl
        pmax = E * V / X
        res[name] = (X, pmax)
        line = f"{name}: X = {X:.2f} pu, Pmax = {pmax:.3f} pu"
        if pmax > 0.9:
            d0 = np.degrees(np.arcsin(0.9 / pmax))
            line += f", load angle at P = 0.9 pu: {d0:.1f} deg, margin {(pmax - 0.9) / 0.9:.0%}"
        else:
            line += " < 0.9 pu: no equilibrium, synchronism lost"
        print(line)

    hdr("2b. Capability curve of an illustrative round-rotor machine")
    Xd, S, pf = 2.1, 1.0, 0.85                 # Xd from Overbye's example; rating ASSUMED
    phi = np.arccos(pf)
    I = S * np.exp(-1j * phi)                  # rated current at rated pf, lagging
    Ef = V + 1j * Xd * I
    print(f"Xd = {Xd} pu, rated S = {S} pu at pf {pf}: P = {S * pf:.2f} pu, Q = {S * np.sin(phi):.3f} pu")
    print(f"  field voltage at rated point |Ef| = {abs(Ef):.3f} pu, load angle {np.degrees(np.angle(Ef)):.1f} deg")
    print(f"  field-limit circle: centre Q = -V^2/Xd = {-V * V / Xd:.3f} pu, radius |Ef|V/Xd = {abs(Ef) * V / Xd:.3f} pu")
    print(f"  CEA planning convention at P = {S * pf:.2f}: Qmax = {0.5 * S * pf:.3f}, Qmin = {-0.25 * S * pf:.3f} pu")
    # droop example (definition only)
    R, Prated, df = 0.05, 500.0, 0.1
    print(f"Governor droop {R:.0%} on a {Prated:.0f} MW unit, frequency fall {df} Hz: "
          f"dP = {(df / F) / R * Prated:.0f} MW")
    return res, dict(Xd=Xd, S=S, pf=pf, Ef=abs(Ef))


# --------------------------------------------------------------------------- 3. Transformer
def transformer():
    hdr("3. Transformer: impedance, base change, taps, vector groups")
    S_r, V_hv, z_pct = 315.0, 400.0, 12.5          # CEA spec, 315 MVA 400/220/33 kV auto
    zb = V_hv ** 2 / S_r
    print(f"315 MVA, 400/220 kV, 12.5%: Zbase(400 kV, 315 MVA) = {zb:.1f} ohm, "
          f"X = {z_pct / 100 * zb:.1f} ohm; on 100 MVA base X = {z_pct / 100 * 100 / S_r:.4f} pu")
    # short-circuit and open-circuit test, ASSUMED illustrative values
    p_cu, i0, p0 = 0.0030, 0.0010, 0.0003           # load loss, magnetising current, no-load loss (pu)
    R = p_cu                                         # at rated current, P_loss = I^2 R = R (pu)
    X = np.sqrt((z_pct / 100) ** 2 - R ** 2)
    Gc = p0
    Bm = np.sqrt(i0 ** 2 - Gc ** 2)
    print(f"  ASSUMED tests: load loss {p_cu:.2%}, I0 {i0:.2%}, no-load loss {p0:.2%} (of rating)")
    print(f"  series R = {R:.4f} pu, X = {X:.4f} pu (X/R = {X / R:.0f}); shunt G = {Gc:.4f}, B = {Bm:.5f} pu")
    print(f"  full-load efficiency at unity pf: {1 / (1 + p_cu + p0):.3%}")
    # tap changer (CEA spec 400/132/33 kV: +/-10% in 16 steps of 1.25%)
    steps = 16
    print(f"OLTC: +/-10% in {steps} steps of {20 / steps:.2f}% -> {steps + 1} positions")
    # vector groups, computed from winding connections (positive sequence, HV phase A at 0 deg)
    a = np.exp(1j * 2 * np.pi / 3)
    VA, VB, VC = 1, a ** -1, a ** -2

    def clock(lv):
        lag = (-np.degrees(np.angle(lv / VA))) % 360
        return lag, int(round(lag / 30)) % 12

    def star_from_delta(vab):          # LV line-to-neutral phasor from LV line-to-line V_ab
        return vab / (SQ3 * np.exp(1j * np.pi / 6))
    groups = {
        "Dyn11 (LV a winding on the limb of HV winding A-B)": VA - VB,
        "Dyn1  (LV a winding on the limb of HV winding A-C)": VA - VC,
        "YNd1  (LV winding a-b on HV limb A)": star_from_delta(VA),
        "YNd11 (LV winding a-b on HV limb B, reversed)": star_from_delta(-VB),
    }
    for k, v in groups.items():
        lag, n = clock(v)
        print(f"  {k}: LV lags HV by {lag:.0f} deg -> clock {n}")
    return dict(X100=z_pct / 100 * 100 / S_r)


# --------------------------------------------------------------------------- 4. Lines
LINE = dict(r=0.030, x=0.332, b=3.47e-6)       # ohm/km, ohm/km, S/km (ASSUMED, matched to SIL 517 MW)


def line_abcd(length, r=LINE["r"], x=LINE["x"], b=LINE["b"]):
    z, y = r + 1j * x, 1j * b
    Zc, g = np.sqrt(z / y), np.sqrt(z * y)
    A = np.cosh(g * length)
    B = Zc * np.sinh(g * length)
    C = np.sinh(g * length) / Zc
    return A, B, C, Zc, g


def lines():
    hdr("4a. Line parameters from geometry (illustrative twin-bundle 400 kV line)")
    r_c, d_b = 0.0318 / 2, 0.45                 # sub-conductor radius and bundle spacing, m (ASSUMED)
    Dm = (11.0 * 11.0 * 22.0) ** (1 / 3)        # horizontal phases 11 m apart (ASSUMED)
    w = 2 * np.pi * 50
    eps0 = 8.854e-12

    def lc(Ds, rb):
        Lh = 2e-7 * np.log(Dm / Ds)             # H/m
        Cf = 2 * np.pi * eps0 / np.log(Dm / rb)  # F/m
        return Lh, Cf
    Ds, rb = np.sqrt(0.7788 * r_c * d_b), np.sqrt(r_c * d_b)
    Lh, Cf = lc(Ds, rb)
    zc_b = np.sqrt(Lh / Cf)
    print(f"Dm = {Dm:.2f} m; r' = {0.7788 * r_c:.5f} m; Ds = {Ds:.4f} m; rb = {rb:.4f} m")
    print(f"Bundle of two: L = {Lh * 1e6:.3f} mH/km, C = {Cf * 1e12:.2f} nF/km, x = {w * Lh * 1e3:.3f} ohm/km, "
          f"b = {w * Cf * 1e9:.2f} uS/km, Zc = {zc_b:.0f} ohm, SIL = {400 ** 2 / zc_b:.0f} MW")
    L1, C1 = lc(0.7788 * r_c, r_c)
    zc_1 = np.sqrt(L1 / C1)
    print(f"Single conductor: x = {w * L1 * 1e3:.3f} ohm/km, Zc = {zc_1:.0f} ohm; bundling raises SIL by {zc_1 / zc_b - 1:.0%}")
    print(f"Difference from the 300 km example values: x {w * Lh * 1e3 / LINE['x'] - 1:+.1%}, b {w * Cf * 1e9 / (LINE['b'] * 1e6) - 1:+.1%}")

    hdr("4. Transmission line, 400 kV, 300 km")
    L, V = 300.0, 400e3
    A, B, C, Zc, g = line_abcd(L)
    zc_lossless = np.sqrt(LINE["x"] / LINE["b"])
    beta = np.sqrt(LINE["x"] * LINE["b"])
    print(f"|Zc| = {abs(Zc):.1f} ohm (complex {Zc.real:.1f} {Zc.imag:+.1f}j); lossless Zc = {zc_lossless:.1f} ohm")
    print(f"SIL (lossless) = {V ** 2 / zc_lossless / 1e6:.0f} MW")
    print(f"beta = {beta * 1e3:.4f} rad/1000 km; beta*l = {beta * L:.3f} rad = {np.degrees(beta * L):.1f} deg; "
          f"wavelength = {2 * np.pi / beta:,.0f} km")
    print(f"Exact: A = {A:.4f}, B = {B:.2f} ohm, C = {C * 1e3:.4f} mS")
    Z = (LINE["r"] + 1j * LINE["x"]) * L
    Y = 1j * LINE["b"] * L
    A_pi, B_pi = 1 + Z * Y / 2, Z
    print(f"Nominal pi: A = {A_pi:.4f}, B = {B_pi:.2f} ohm; |B| error vs exact {abs(B_pi - B) / abs(B):.1%}")
    print(f"Short-line model: A = 1, misses the open-end rise 1/|A| - 1 = {1 / abs(A) - 1:.1%}")
    vr_open = 400 / abs(A)
    print(f"Ferranti: open-end Vr/Vs = {1 / abs(A):.4f}; Vr = {vr_open:.1f} kV (limit 420 kV)")
    print(f"Charging at 400 kV, V^2 b l = {V ** 2 * LINE['b'] * L / 1e6:.0f} Mvar")
    # length at which open-end voltage reaches 420 kV
    ls = np.linspace(1, 600, 6000)
    vr = np.array([400 / abs(line_abcd(l)[0]) for l in ls])
    print(f"Open-end voltage reaches 420 kV at about {ls[np.argmax(vr >= 420)]:.0f} km")
    # sending-end needed to deliver SIL at unity pf with Vr = 400 kV
    P = V ** 2 / zc_lossless
    Vr = V / SQ3
    Ir = P / (3 * Vr)
    Vs = A * Vr + B * Ir
    print(f"Delivering {P / 1e6:.0f} MW at unity pf, Vr = 400 kV: Vs = {abs(Vs) * SQ3 / 1e3:.1f} kV, "
          f"angle {np.degrees(np.angle(Vs)):.1f} deg")
    # POSOCO stability limit, V1 = V2 = 1 pu, delta = 30 deg
    X = LINE["x"] * L
    pst = (400e3) ** 2 * np.sin(np.radians(30)) / X / 1e6
    print(f"Angle-limited loading (30 deg) at 300 km: {pst:.0f} MW = {pst / (P / 1e6):.2f} x SIL")
    l_eq = (400e3) ** 2 * 0.5 / (LINE["x"] * P)
    print(f"Angle limit equals SIL at {l_eq:.0f} km")
    for f in (0.5, 1.0, 1.5):
        x, v, d = profile_both_ends(L, 400, f * P / 1e6)
        print(f"Both ends at 400 kV, {f:.1f} x SIL: angle {d:.1f} deg, voltage range {v.min():.1f}-{v.max():.1f} kV")
    return dict(A=A, B=B, Zc=zc_lossless, sil=P / 1e6)


def profile(L, Vs_kv, P_mw, n=301):
    """Voltage along a line with sending-end voltage fixed; unity-pf constant-power load P_mw."""
    from scipy.optimize import brentq
    A, B, C, Zc, g = line_abcd(L)
    Vs = Vs_kv * 1e3 / SQ3
    if P_mw == 0:
        Vr, Ir = Vs / A, 0.0
    else:
        Pph = P_mw * 1e6 / 3

        def f(vr):          # find |Vr| (real reference) such that |A Vr + B Ir| = |Vs|
            return abs(A * vr + B * Pph / vr) - Vs
        grid = np.linspace(0.3 * Vs, 1.3 * Vs, 2000)
        fv = np.array([f(v) for v in grid])
        k = np.where(np.sign(fv[:-1]) != np.sign(fv[1:]))[0][-1]   # high-voltage solution
        vr = brentq(f, grid[k], grid[k + 1])
        Vr, Ir = vr, Pph / vr
    x = np.linspace(0, L, n)          # distance from sending end
    d = L - x                         # distance from receiving end
    Vx = np.cosh(g * d) * Vr + Zc * np.sinh(g * d) * Ir
    return x, np.abs(Vx) * SQ3 / 1e3


def profile_both_ends(L, V_kv, P_mw, n=301):
    """Voltage along a line with both ends held at V_kv; P_mw delivered at the receiving end."""
    from scipy.optimize import brentq
    A, B, C, Zc, g = line_abcd(L)
    Vr = V_kv * 1e3 / SQ3

    def pr(delta):
        Vs = Vr * np.exp(1j * delta)
        Ir = (Vs - A * Vr) / B
        return 3 * (Vr * np.conj(Ir)).real / 1e6 - P_mw
    d = brentq(pr, -0.2, 1.2)
    Vs = Vr * np.exp(1j * d)
    Ir = (Vs - A * Vr) / B
    x = np.linspace(0, L, n)
    dd = L - x
    Vx = np.cosh(g * dd) * Vr + Zc * np.sinh(g * dd) * Ir
    return x, np.abs(Vx) * SQ3 / 1e3, np.degrees(d)


# --------------------------------------------------------------------------- 5. Per unit
def per_unit():
    hdr("5. Per-unit worked example: generator, GSU, 300 km line, 400/220 kV transformer, load")
    Sb = 100.0
    Vb = {"gen": 15.75, "400": 400.0, "220": 220.0}
    Zb = {k: v ** 2 / Sb for k, v in Vb.items()}
    Ib = {k: Sb / (SQ3 * v) for k, v in Vb.items()}     # kA
    print("Bases: " + ", ".join(f"{k}: V {Vb[k]} kV, Z {Zb[k]:.3f} ohm, I {Ib[k]:.3f} kA" for k in Vb))
    # ASSUMED equipment
    Xg = 0.25 * (16.5 / 15.75) ** 2 * (Sb / 500)           # 500 MVA, 16.5 kV, X' = 0.25 pu
    Xt1 = 0.14 * (Sb / 500)                                # 500 MVA, 15.75/400 kV, 14%
    L = 300
    Rl = LINE["r"] * L / Zb["400"]
    Xl = LINE["x"] * L / Zb["400"]
    Bl = LINE["b"] * L * Zb["400"]
    Xt2 = 0.125 * (Sb / 500)                               # 500 MVA, 400/220 kV, 12.5% (CEA)
    rows = [("Generator X'", "500 MVA, 16.5 kV", "0.25", Xg),
            ("Step-up transformer X", "500 MVA, 15.75/400 kV", "0.14", Xt1),
            ("Line R", "300 km at 0.030 ohm/km", f"{LINE['r'] * L:.1f} ohm", Rl),
            ("Line X", "300 km at 0.332 ohm/km", f"{LINE['x'] * L:.1f} ohm", Xl),
            ("Line B (total)", "300 km at 3.47 uS/km", f"{LINE['b'] * L * 1e3:.3f} mS", Bl),
            ("Interconnecting transformer X", "500 MVA, 400/220 kV", "0.125", Xt2)]
    for r in rows:
        print(f"  {r[0]:32s} {r[1]:26s} {r[2]:>10s} -> {r[3]:.4f} pu")
    # load at bus 4 (220 kV): 400 MW at unity pf (its reactive demand met locally), V = 1.0 pu
    P, pf = 4.0, 1.0
    Q = P * np.tan(np.arccos(pf))
    V4 = 1.0 + 0j
    I4 = np.conj((P + 1j * Q) / V4)
    V3 = V4 + 1j * Xt2 * I4
    Iser = I4 + 1j * Bl / 2 * V3
    V2 = V3 + (Rl + 1j * Xl) * Iser
    I2 = Iser + 1j * Bl / 2 * V2
    V1 = V2 + 1j * Xt1 * I2
    E = V1 + 1j * Xg * I2
    S1 = V1 * np.conj(I2)
    out = dict(V1=V1, V2=V2, V3=V3, V4=V4, E=E, I2=I2, I4=I4, S1=S1, Q=Q, Iser=Iser)
    for k in ("V3", "V2", "V1", "E"):
        v = out[k]
        print(f"  {k}: {abs(v):.4f} pu at {np.degrees(np.angle(v)):.2f} deg")
    print(f"  Load: P = {P * 100:.0f} MW, Q = {Q * 100:.1f} Mvar, |I| = {abs(I4):.4f} pu = "
          f"{abs(I4) * Ib['220']:.3f} kA at 220 kV, {abs(I4) * Ib['400']:.3f} kA at 400 kV")
    print(f"  Generator terminal: P = {S1.real * 100:.1f} MW, Q = {S1.imag * 100:.1f} Mvar, "
          f"|I| = {abs(I2):.4f} pu = {abs(I2) * Ib['gen']:.2f} kA at 15.75 kV")
    print(f"  Line loss = {(S1.real - P) * 100:.2f} MW; terminal voltage {abs(V1) * 15.75:.2f} kV; "
          f"V2 = {abs(V2) * 400:.1f} kV, V3 = {abs(V3) * 400:.1f} kV")
    return rows, out


# --------------------------------------------------------------------------- 6. Ybus
def ybus_example(verbose=True):
    """Five-bus network: 1 generator bus, 2-4 at 400 kV, 5 at 132 kV."""
    Sb = 100.0
    Zb = 400 ** 2 / Sb
    br = []   # (from, to, r, x, btotal, tap)

    def line(i, j, km):
        br.append((i, j, LINE["r"] * km / Zb, LINE["x"] * km / Zb, LINE["b"] * km * Zb, 1.0))
    br.append((1, 2, 0.0, 0.14 * Sb / 500, 0.0, 1.0))          # step-up transformer
    line(2, 3, 300)
    line(2, 4, 200)
    line(3, 4, 150)
    br.append((3, 5, 0.0, 0.125 * Sb / 315, 0.0, 1.025))      # OLTC 2 steps above nominal, tap on bus 3 side
    n = 5
    Y = np.zeros((n, n), complex)
    for i, j, r, x, b, t in br:
        i, j = i - 1, j - 1
        y = 1 / complex(r, x)
        Y[i, i] += y / t ** 2 + 1j * b / 2
        Y[j, j] += y + 1j * b / 2
        Y[i, j] -= y / t
        Y[j, i] -= y / t
    if verbose:
        hdr("6. Ybus of the five-bus example (100 MVA base)")
        np.set_printoptions(linewidth=140, suppress=True)
        for i in range(n):
            print("  " + "  ".join(f"{Y[i, j].real:6.2f}{Y[i, j].imag:+7.2f}j" for j in range(n)))
        print("  symmetric:", np.allclose(Y, Y.T))
        print("  row sums (= shunt to ground at each bus):", np.round(Y.sum(axis=1), 3))
        nz = np.count_nonzero(np.abs(Y) > 1e-12)
        Zbus = np.linalg.inv(Y)
        print(f"  nonzeros in Ybus: {nz} of {n * n}; nonzeros in Zbus = inv(Ybus): "
              f"{np.count_nonzero(np.abs(Zbus) > 1e-12)} of {n * n}")
        # off-nominal tap pi equivalent
        y = 1 / complex(0, 0.125 * Sb / 315)
        t = 1.025
        print(f"  tap pi: series {y / t:.3f}, shunt at bus 3 {y * (1 - t) / t ** 2:.3f}, shunt at bus 5 {y * (t - 1) / t:.3f}")
    return Y, br


def large_cases():
    hdr("7. Sparsity of test-system Ybus matrices (pandapower)")
    try:
        import warnings
        warnings.filterwarnings("ignore")
        import pandapower as pp
        import pandapower.networks as pn
    except Exception as e:  # pragma: no cover
        print("  pandapower not available:", e)
        return None
    out = {}
    for name, fn in (("IEEE 24-bus RTS", pn.case24_ieee_rts), ("IEEE 118-bus", pn.case118),
                     ("PEGASE 2869-bus", pn.case2869pegase)):
        net = fn()
        pp.runpp(net, numba=False)               # builds the internal Ybus
        Y = net._ppc["internal"]["Ybus"]
        n = Y.shape[0]
        out[name] = (n, Y.nnz, Y)
        print(f"  {name}: {n} buses, {Y.nnz} nonzeros, {Y.nnz / n ** 2:.2%} filled, "
              f"{Y.nnz / n:.1f} per row, {1 - Y.nnz / n ** 2:.2%} zeros")
    return out


# --------------------------------------------------------------------------- 8. ML: PMU estimation
def pmu_estimation(seed=2):
    hdr("8. Line parameter estimation from synthetic PMU data (300 km line)")
    rng = np.random.default_rng(seed)
    L = 300
    A, B, C, Zc, g = line_abcd(L)
    # true equivalent-pi parameters
    Zeq = B
    Yeq = 2 * (A - 1) / B
    Rt, Xt, Bt = Zeq.real, Zeq.imag, Yeq.imag
    print(f"True equivalent pi: R = {Rt:.3f} ohm, X = {Xt:.3f} ohm, B = {Bt * 1e3:.5f} mS")
    N = 600                                   # ten minutes at one snapshot per second
    P = rng.uniform(200, 700, N) * 1e6 / 3    # per phase
    pf = rng.uniform(0.92, 1.0, N)
    Q = P * np.tan(np.arccos(pf)) * rng.choice([-1, 1], N)
    Vr = (400e3 / SQ3) * rng.uniform(0.97, 1.03, N) * np.exp(1j * np.radians(rng.uniform(-5, 5, N)))
    Ir = np.conj((P + 1j * Q) / Vr)
    Vs = A * Vr + B * Ir
    Is = C * Vr + A * Ir

    def noisy(z, mag_sd, ang_sd):
        return z * (1 + rng.normal(0, mag_sd, z.shape)) * np.exp(1j * rng.normal(0, ang_sd, z.shape))

    def estimate(vs, is_, vr, ir):
        # equivalent pi: Is = (Y/2) Vs + (Vs - Vr)/Z ;  Ir = (Vs - Vr)/Z - (Y/2) Vr
        # linear in the unknowns Y and 1/Z, solved by complex least squares
        M = np.zeros((2 * N, 2), complex)
        M[:N, 0], M[:N, 1] = vs / 2, vs - vr
        M[N:, 0], M[N:, 1] = -vr / 2, vs - vr
        (y, invz), *_ = np.linalg.lstsq(M, np.concatenate([is_, ir]), rcond=None)
        z = 1 / invz
        return z.real, z.imag, y.imag

    sd_m, sd_a = 0.001, np.radians(0.05)     # ASSUMED random error: 0.1% magnitude, 0.05 deg
    cases = {}
    meas = [noisy(Vs, sd_m, sd_a), noisy(Is, sd_m, sd_a), noisy(Vr, sd_m, sd_a), noisy(Ir, sd_m, sd_a)]
    cases["Random noise only"] = estimate(*meas)
    m2 = list(meas)
    m2[2] = m2[2] * 1.005                    # ASSUMED +0.5% ratio error on receiving-end VT
    cases["Plus 0.5% VT ratio error"] = estimate(*m2)
    m3 = list(meas)
    m3[0] = m3[0] * np.exp(1j * np.radians(0.2))   # ASSUMED 0.2 deg phase error at sending-end VT
    cases["Plus 0.2° phase error"] = estimate(*m3)
    err = {}
    for k, (r, x, b) in cases.items():
        e = (100 * (r - Rt) / Rt, 100 * (x - Xt) / Xt, 100 * (b - Bt) / Bt)
        err[k] = e
        print(f"  {k:28s} R {r:8.3f} ({e[0]:+7.1f}%)  X {x:8.3f} ({e[1]:+6.2f}%)  B {b * 1e3:.5f} mS ({e[2]:+6.2f}%)")
    # Monte Carlo of the noise-only case to show the spread
    rs = []
    for _ in range(200):
        meas = [noisy(Vs, sd_m, sd_a), noisy(Is, sd_m, sd_a), noisy(Vr, sd_m, sd_a), noisy(Ir, sd_m, sd_a)]
        rs.append(estimate(*meas))
    rs = np.array(rs)
    sd = 100 * rs.std(axis=0) / np.array([Rt, Xt, Bt])
    print(f"  Noise only, 200 trials: standard deviation of error R {sd[0]:.2f}%, X {sd[1]:.3f}%, B {sd[2]:.3f}%")
    return err, sd


# --------------------------------------------------------------------------- figures
def figures(machine_res, cap, line_res, pu_rows, pu_out, cases, err):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Circle
    from bookstyle import apply, save, COLORS as K, FULL
    apply()
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal"})

    # Figure 2.1: power-angle curves
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    d = np.linspace(0, 180, 361)
    (X1, p1), (X2, p2) = machine_res["both lines"], machine_res["one line out"]
    ax.plot(d, p1 * np.sin(np.radians(d)), color=K["dark"], ls="-", label=f"Both lines in service (X = {X1:.2f} pu)")
    ax.plot(d, p2 * np.sin(np.radians(d)), color=K["gray1"], ls="--", label=f"One line out (X = {X2:.2f} pu)")
    ax.axhline(0.9, color=K["accent"], lw=1.2, ls="-", label="Mechanical power 0.9 pu")
    d0 = np.degrees(np.arcsin(0.9 / p1))
    ax.plot([d0], [0.9], "o", color=K["dark"], ms=5)
    ax.annotate(f"Operating point\n{d0:.1f}°", (d0, 0.9), xytext=(d0 - 38, 1.12), fontsize=7,
                arrowprops=dict(arrowstyle="-", color=K["gray1"], lw=0.6))
    ax.annotate(f"Peak {p2:.2f} pu: below 0.9,\nno operating point", (90, p2), xytext=(97, 0.22), fontsize=7,
                arrowprops=dict(arrowstyle="-", color=K["gray1"], lw=0.6))
    ax.set_xlim(0, 180); ax.set_ylim(0, 1.45)
    ax.set_xticks(range(0, 181, 30))
    ax.set_xlabel("Load angle δ (degrees)"); ax.set_ylabel("Electrical power (pu)")
    ax.legend(loc="upper right")
    save(fig, "fig_02_01", chapter=2)

    # Figure 2.2: capability curve
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    Xd, S, pf, Ef = cap["Xd"], cap["S"], cap["pf"], cap["Ef"]
    Pt = S * pf
    th = np.linspace(-np.pi / 2, np.pi / 2, 400)
    ax.plot(S * np.cos(th), S * np.sin(th), color=K["gray2"], ls=":", lw=0.8)
    # field circle: centre (0, -1/Xd), radius Ef/Xd
    c0, rf = -1 / Xd, Ef / Xd
    pf_ = np.linspace(0, Pt, 200)
    qf = c0 + np.sqrt(rf ** 2 - pf_ ** 2)
    qa = np.sqrt(np.maximum(S ** 2 - pf_ ** 2, 0))
    # under-excitation (theoretical steady-state limit, delta = 90 deg) at Q = -1/Xd
    q_hi = np.minimum(qf, qa)
    q_lo = np.maximum(-np.sqrt(np.maximum(S ** 2 - pf_ ** 2, 0)), c0)
    ax.fill_between(pf_, q_lo, q_hi, color=K["fill"], zorder=0)
    ax.plot(pf_, qf, color=K["dark"], ls="-", label="Field-current limit")
    ax.plot(pf_, qa, color=K["mid"], ls="--", label="Armature-current limit")
    ax.plot([0, Pt], [c0, c0], color=K["gray1"], ls="-.", label="Steady-state stability limit (δ = 90°)")
    ax.plot([Pt, Pt], [c0, np.sqrt(S ** 2 - Pt ** 2)], color=K["dark"], ls=":", lw=1.4, label="Turbine limit")
    pp = np.linspace(0, Pt, 50)
    ax.plot(pp, 0.5 * pp, color=K["accent"], lw=1.2, ls="-", label="Planning rule: Qmax = 0.5P, Qmin = −0.25P")
    ax.plot(pp, -0.25 * pp, color=K["accent"], lw=1.2, ls="-")
    ax.plot([Pt], [np.sqrt(S ** 2 - Pt ** 2)], "o", color=K["dark"], ms=4)
    ax.annotate("Rated point\n0.85 pf lagging", (Pt, np.sqrt(S ** 2 - Pt ** 2)), xytext=(0.93, 0.72), fontsize=7,
                arrowprops=dict(arrowstyle="-", color=K["gray1"], lw=0.6))
    ax.text(0.05, 0.62, "Over-excited\n(supplies Q)", fontsize=7, color=K["gray1"])
    ax.text(0.05, -0.38, "Under-excited\n(absorbs Q)", fontsize=7, color=K["gray1"])
    ax.axhline(0, color=K["gray1"], lw=0.6)
    ax.set_xlim(0, 1.1); ax.set_ylim(-0.6, 1.05)
    ax.set_xlabel("Active power P (pu of rated MVA)"); ax.set_ylabel("Reactive power Q (pu of rated MVA)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=6.5)
    save(fig, "fig_02_02", chapter=2)

    # Figure 2.3: vector groups (clock diagrams)
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
    for ax, title, shift in ((axs[0], "Dyn11: LV leads HV by 30°", +30), (axs[1], "YNd1: LV lags HV by 30°", -30)):
        ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
        circ = Circle((0, 0), 1.0, fill=False, color=K["gray2"], lw=0.6)
        ax.add_patch(circ)
        for h in range(12):
            a_ = np.radians(90 - 30 * h)
            ax.text(1.13 * np.cos(a_), 1.13 * np.sin(a_), str(12 if h == 0 else h), ha="center", va="center",
                    fontsize=7, color=K["gray1"])
        for k, lab in enumerate("ABC"):
            ang = np.radians(90 - 120 * k)
            ax.annotate("", (0.95 * np.cos(ang), 0.95 * np.sin(ang)), (0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=K["dark"], lw=1.4))
            ax.text(0.80 * np.cos(ang) + 0.07, 0.80 * np.sin(ang) + (0.02 if k == 0 else 0.10),
                    "HV " + lab if k == 0 else lab, fontsize=7, color=K["dark"])
            ang2 = ang + np.radians(shift)
            ax.annotate("", (0.7 * np.cos(ang2), 0.7 * np.sin(ang2)), (0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=K["accent"] if k == 0 else K["mid"], lw=1.2,
                                        ls="-"))
            if k > 0:
                ax.text(0.80 * np.cos(ang2), 0.80 * np.sin(ang2), "LV " + "abc"[k], fontsize=7, color=K["mid"],
                        ha="center", va="center")
        a0 = np.radians(90 + shift)
        ax.text(0.80 * np.cos(a0) + (-0.22 if shift > 0 else 0.05), 0.80 * np.sin(a0) - 0.02, "LV a", fontsize=7,
                color=K["accent"])
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    save(fig, "fig_02_03", chapter=2)

    # Figure 2.4: line voltage profiles and loadability
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.1))
    ax = axs[0]
    sil = line_res["sil"]
    x, v = profile(300, 400, 0)
    ax.plot(x, v, ls="-", color=K["dark"], label="Open at far end")
    for P_, ls_, col, lab in ((0.5 * sil, "-.", K["gray1"], "0.5 × SIL"), (sil, "--", K["mid"], "SIL"),
                               (1.5 * sil, ":", K["dark"], "1.5 × SIL")):
        x, v, d = profile_both_ends(300, 400, P_)
        ax.plot(x, v, ls=ls_, color=col, label=f"{lab}, both ends at 400 kV")
    ax.axhline(420, color=K["accent"], lw=1.0, ls="-")
    ax.text(5, 420.6, "420 kV upper limit", fontsize=7, color=K["accent"])
    ax.set_xlabel("Distance from sending end (km)"); ax.set_ylabel("Line-to-line voltage (kV)")
    ax.set_ylim(370, 426); ax.set_xlim(0, 300)
    ax.legend(loc="lower left", fontsize=6.2)
    ax.set_title("(a) Voltage along a 300 km, 400 kV line", fontsize=8)
    ax = axs[1]
    ls = np.linspace(50, 800, 300)
    pang = 400e3 ** 2 * 0.5 / (LINE["x"] * ls) / 1e6
    ax.plot(ls, pang, color=K["dark"], ls="-", label="Angle limit (δ = 30°)")
    ax.axhline(sil, color=K["gray1"], ls="--", label=f"SIL {sil:.0f} MW")
    ax.set_ylim(0, 3000); ax.set_xlim(50, 800)
    ax.set_xlabel("Line length (km)"); ax.set_ylabel("Power (MW)")
    ax.legend(loc="upper right", fontsize=6.5)
    ax.set_title("(b) Angle-limited loading by length", fontsize=8)
    save(fig, "fig_02_04", chapter=2)

    # Figure 2.5: per-unit one-line diagram
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    ax.axis("off"); ax.grid(False); ax.set_xlim(0, 10); ax.set_ylim(0.6, 4.2)
    y0 = 2.3
    bus_x = [1.3, 3.5, 6.6, 8.6]
    for i, bx in enumerate(bus_x):
        ax.plot([bx, bx], [y0 - 0.55, y0 + 0.55], color=K["dark"], lw=3, ls="-")
        ax.text(bx, y0 + 0.75, f"Bus {i + 1}", ha="center", fontsize=8.4, color=K["dark"])
    ax.add_patch(Circle((0.45, y0), 0.30, fill=False, color=K["dark"], lw=1.2))
    ax.text(0.45, y0, "G", ha="center", va="center", fontsize=8.4, color=K["dark"])
    ax.plot([0.77, 1.3], [y0, y0], color=K["dark"], lw=1, ls="-")

    def xfmr(xa, xb):
        xm = (xa + xb) / 2
        ax.plot([xa, xm - 0.25], [y0, y0], color=K["dark"], lw=1, ls="-")
        ax.add_patch(Circle((xm - 0.12, y0), 0.16, fill=False, color=K["dark"], lw=1))
        ax.add_patch(Circle((xm + 0.12, y0), 0.16, fill=False, color=K["dark"], lw=1))
        ax.plot([xm + 0.28, xb], [y0, y0], color=K["dark"], lw=1, ls="-")
        return xm
    m1 = xfmr(1.3, 3.5)
    ax.plot([3.5, 6.6], [y0, y0], color=K["dark"], lw=1, ls="-")
    m2 = xfmr(6.6, 8.6)
    ax.annotate("", (9.3, y0 - 0.55), (8.6, y0), arrowprops=dict(arrowstyle="-|>", color=K["dark"], lw=1))
    ax.text(9.6, y0 - 0.65, "Load\n400 MW\nunity pf", ha="center", fontsize=7.4, color=K["dark"], va="top")
    lab = lambda x, y, s, c=K["dark"]: ax.text(x, y, s, ha="center", va="top", fontsize=6.8, color=c)
    vals = {r[0]: r[3] for r in pu_rows}
    lab(0.45, y0 - 0.5, f"500 MVA, 16.5 kV\nX′ = 0.25 → {vals[chr(71) + 'enerator X' + chr(39)]:.4f}")
    lab(m1, y0 - 0.5, f"500 MVA, 15.75/400 kV\nX = 0.14 → {vals['Step-up transformer X']:.4f}")
    lab(5.05, y0 - 0.25, f"300 km, 400 kV line\nR = {vals['Line R']:.5f}, X = {vals['Line X']:.4f}\n"
                         f"B = {vals['Line B (total)']:.3f} (total), all in pu")
    lab(m2, y0 - 0.5, f"500 MVA, 400/220 kV\nX = 0.125 → {vals['Interconnecting transformer X']:.4f}")
    V = pu_out
    for bx, key in zip(bus_x, ("V1", "V2", "V3", "V4")):
        v = V[key]
        ax.text(bx, y0 + 1.15, f"{abs(v):.3f} pu, {np.degrees(np.angle(v)):.1f}°", ha="center", fontsize=7.4,
                color=K["dark"])
    ax.text(0.0, 4.15, "Zone bases (100 MVA):  15.75 kV  |  400 kV  |  220 kV.  Bus voltages in pu, angles relative to bus 4.",
            fontsize=7.4, color=K["dark"], va="top")
    ax.text(0.30, y0 + 0.5, f"E′ = {abs(V['E']):.3f} pu\n{np.degrees(np.angle(V['E'])):.1f}°", ha="center",
            fontsize=6.8, color=K["dark"], va="bottom")
    save(fig, "fig_02_05", chapter=2)

    # Figure 2.6: sparsity of IEEE 24-bus RTS Ybus
    if cases is not None:
        n, nnz, Y = cases["IEEE 24-bus RTS"]
        fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
        ax = axs[0]
        Yd = np.abs(Y.toarray()) > 0
        r, c = np.nonzero(Yd)
        ax.scatter(c + 1, r + 1, s=7, marker="s", color=K["dark"])
        dg = np.arange(1, n + 1)
        ax.scatter(dg, dg, s=7, marker="s", color=K["accent"])
        ax.set_xlim(0.5, n + 0.5); ax.set_ylim(n + 0.5, 0.5); ax.set_aspect("equal")
        ax.set_xticks([1, 6, 12, 18, 24]); ax.set_yticks([1, 6, 12, 18, 24])
        ax.set_xlabel("Column (bus)"); ax.set_ylabel("Row (bus)")
        ax.set_title(f"(a) IEEE 24-bus RTS: {nnz} of {n * n} entries nonzero", fontsize=8)
        ax = axs[1]
        names = list(cases.keys())
        fill = [100 * cases[k][1] / cases[k][0] ** 2 for k in names]
        ax.bar(range(len(names)), fill, color=[K["dark"], K["mid"], K["gray1"]])
        for i, f_ in enumerate(fill):
            ax.text(i, f_ + 0.4, f"{f_:.2f}%", ha="center", fontsize=7)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f"{k.split(' ')[0]}\n{k.split(' ')[1]}" for k in names], fontsize=7)
        ax.set_ylabel("Nonzero entries (% of matrix)")
        ax.set_ylim(0, max(fill) * 1.2)
        ax.set_title("(b) Fill falls as networks grow", fontsize=8)
        save(fig, "fig_02_06", chapter=2)

    # Figure 2.7: PMU estimation errors
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    keys = list(err.keys())
    xs = np.arange(3)
    wdt = 0.26
    cols = [K["dark"], K["accent"], K["gray1"]]
    hatches = ["", "", "//"]
    for i, k in enumerate(keys):
        vals_ = np.abs(np.array(err[k]))
        bars = ax.bar(xs + (i - 1) * wdt, np.maximum(vals_, 1e-3), wdt, color=cols[i], hatch=hatches[i],
                      edgecolor="white", label=k)
        for xb, v in zip(xs + (i - 1) * wdt, vals_):
            lbl = f"{v:.1f}" if v >= 1.5 else (f"{v:.2f}" if v >= 0.095 else f"{v:.3f}")
            ax.text(xb, max(v, 1e-3) * 1.25, lbl, ha="center", fontsize=6.5)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1e2)
    ax.set_xticks(xs); ax.set_xticklabels(["Resistance R", "Reactance X", "Shunt susceptance B"])
    ax.set_ylabel("Absolute estimation error (%, log scale)")
    ax.legend(loc="upper right", fontsize=6.5)
    save(fig, "fig_02_07", chapter=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figs", action="store_true")
    args = ap.parse_args()
    heat_rate_and_cost()
    mres, cap = machine()
    transformer()
    lres = lines()
    pu_rows, pu_out = per_unit()
    ybus_example()
    cases = large_cases()
    err, sd = pmu_estimation()
    if not args.no_figs:
        figures(mres, cap, lres, pu_rows, pu_out, cases, err)
        print("\nFigures written to images/ch02/")


if __name__ == "__main__":
    main()
