"""Companion code for Chapter 5, Faults and protection (Power Fundamentals).

Every number in the chapter's worked examples comes from this script. Run it from the
repository root:

    python companion/ch05_faults_protection.py            # print all results
    python companion/ch05_faults_protection.py --figures  # also redraw images/ch05/*.png

Sections
  A  Three-phase fault on a 132 kV radial line, with DC offset       (Figure 5.1)
  B  Unbalanced faults with symmetrical components                  (Figure 5.2)
  C  Fault location: reactance, two-ended, traveling wave           (Figure 5.3)
  D  CT saturation check
  E  IDMT overcurrent grading                                       (Figure 5.4)
  F  Distance zones for a 400 kV line, mho reach versus load         (Figure 5.5)
  G  Biased differential with two slopes, clearance budget           (Figure 5.6)
  H  Machine learning fault location on a synthetic feeder           (Figure 5.7)

All network data are illustrative (stated in the chapter as assumed values). The
machine learning experiment uses synthetic faults computed with sequence networks, so
it runs in about a minute on a laptop with NumPy, scikit-learn and Matplotlib.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))

a = np.exp(2j * np.pi / 3)
A = np.array([[1, 1, 1], [1, a * a, a], [1, a, a * a]])      # abc = A @ [0, 1, 2]
Ainv = np.linalg.inv(A)
F_HZ = 50.0
W = 2 * np.pi * F_HZ


def _font():
    """Book figures use DejaVu Sans at normal weight."""
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal"})


def pol(z):
    return f"{abs(z):.3f} at {np.degrees(np.angle(z)):.1f} deg"


# ---------------------------------------------------------------- A. three-phase fault
def section_a():
    print("\n=== A. Three-phase fault on a 132 kV line ===")
    V_LL = 132e3
    S_sc = 5000e6                         # source fault level (assumed)
    xr_s = 15.0                           # source X/R (assumed)
    Zs_mag = V_LL**2 / S_sc
    Zs1 = Zs_mag * (1 + 1j * xr_s) / abs(1 + 1j * xr_s)
    L_km = 40.0
    z1 = 0.12 + 0.40j                     # ohm/km, positive sequence (assumed)
    z0 = 0.30 + 1.20j                     # ohm/km, zero sequence (assumed)
    ZL1, ZL0 = z1 * L_km, z0 * L_km
    Z = Zs1 + ZL1
    E = V_LL / np.sqrt(3)
    I3 = E / abs(Z)
    xr = Z.imag / Z.real
    tau = (Z.imag / W) / Z.real
    print(f"Source |Zs1| = {Zs_mag:.3f} ohm, Zs1 = {Zs1:.3f} ohm")
    print(f"Line Z1 = {ZL1:.2f} ohm, Z0 = {ZL0:.2f} ohm")
    print(f"Total Z = {Z:.3f} ohm (|Z| = {abs(Z):.3f}), X/R = {xr:.2f}, tau = {tau*1e3:.1f} ms")
    print(f"Symmetrical rms fault current at line end = {I3/1e3:.3f} kA ({np.sqrt(3)*V_LL*I3/1e6:.0f} MVA)")
    I3_bus = E / Zs_mag
    print(f"Fault at source bus = {I3_bus/1e3:.2f} kA")
    # worst-case inception: maximum offset; compute peak in first cycle numerically
    t = np.linspace(0, 0.06, 60001)
    phi = np.angle(Z)
    Im = np.sqrt(2) * I3
    best = 0
    for th in np.radians(np.arange(0, 180, 0.5)):
        i = Im * (np.sin(W * t + th - phi) - np.sin(th - phi) * np.exp(-t / tau))
        best = max(best, np.max(np.abs(i[t <= 0.02])))
    kappa = best / Im
    print(f"Peak (first cycle, worst inception) = {best/1e3:.2f} kA, kappa = {kappa:.3f} "
          f"(ratio to rms = {best/I3:.2f})")
    print(f"IEC 60909 peak-factor formula 1.02 + 0.98 exp(-3R/X) = {1.02 + 0.98*np.exp(-3/xr):.3f}")
    return dict(Zs1=Zs1, ZL1=ZL1, ZL0=ZL0, E=E, I3=I3, tau=tau, phi=phi, xr=xr, kappa=kappa, z1=z1, z0=z0, L=L_km)


def fig_a(r):
    import matplotlib.pyplot as plt
    from bookstyle import apply, save, COLORS
    apply()
    _font()
    t = np.linspace(-0.02, 0.10, 4000)
    Im = np.sqrt(2) * r["I3"] / 1e3
    th = r["phi"] - np.pi / 2           # maximum offset
    tp = np.clip(t, 0, None)
    i_ac = Im * np.sin(W * tp + th - r["phi"])
    dc = -Im * np.sin(th - r["phi"]) * np.exp(-tp / r["tau"])
    i = np.where(t >= 0, i_ac + dc, 0.0)
    th0 = r["phi"]                       # no offset
    i0 = np.where(t >= 0, Im * np.sin(W * tp), 0.0)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(t * 1e3, i0, color=COLORS["gray1"], lw=1.0, ls=":", label="Inception at current zero (no offset)")
    ax.plot(t * 1e3, i, color=COLORS["dark"], lw=1.3, label="Worst-case inception (full offset)")
    ax.plot(t * 1e3, np.where(t >= 0, dc, np.nan), color=COLORS["accent"], lw=1.2, ls="--",
            label=f"Decaying DC component (tau = {r['tau']*1e3:.0f} ms)")
    ax.axvline(0, color=COLORS["gray2"], lw=0.8)
    ax.set_xlabel("Time after fault inception (ms)")
    ax.set_ylabel("Phase current (kA)")
    ax.set_xlim(-20, 100)
    ax.legend(loc="upper right", fontsize=6.5)
    ax.annotate(f"First peak {r['kappa']*Im:.1f} kA\n= {r['kappa']:.2f} x the AC peak",
                xy=(10.0, r["kappa"] * Im), xytext=(28, r["kappa"] * Im * 0.95), fontsize=7,
                arrowprops=dict(arrowstyle="->", color=COLORS["gray1"], lw=0.8))
    ax.set_ylim(-1.35 * Im, 2.25 * Im)
    save(fig, "fig_05_01", chapter=5)


# ---------------------------------------------------------------- B. unbalanced faults
ZS0_RATIO = 1.5                           # source Z0 / Z1 (assumed); try 0.3 for a stiffly grounded source


def section_b(r):
    print("\n=== B. Unbalanced faults at the end of the 132 kV line ===")
    Zs0 = ZS0_RATIO * r["Zs1"]            # assumed source zero-sequence impedance
    Z1 = r["Zs1"] + r["ZL1"]
    Z2 = Z1
    Z0 = Zs0 + r["ZL0"]
    E = r["E"]
    out = {}
    for Rf in (0.0, 10.0):
        I1 = E / (Z1 + Z2 + Z0 + 3 * Rf)
        Iabc = A @ np.array([I1, I1, I1])
        V0, V1, V2 = -Z0 * I1, E - Z1 * I1, -Z2 * I1
        Vabc = A @ np.array([V0, V1, V2])
        print(f"SLG, Rf = {Rf:4.1f} ohm: I1 = I2 = I0 = {abs(I1)/1e3:.3f} kA, Ia = {abs(Iabc[0])/1e3:.3f} kA, "
              f"|Vb|,|Vc| at fault = {abs(Vabc[1])/E:.3f}, {abs(Vabc[2])/E:.3f} pu")
        out[f"slg_{Rf:.0f}"] = abs(Iabc[0])
    # line-to-line b-c
    I1 = E / (Z1 + Z2)
    Ib = (A @ np.array([0, I1, -I1]))[1]
    print(f"LL (b-c): Ib = {abs(Ib)/1e3:.3f} kA = {abs(Ib)/r['I3']:.3f} x three-phase")
    # double line to ground
    Zp = Z2 * Z0 / (Z2 + Z0)
    I1 = E / (Z1 + Zp)
    I2 = -I1 * Z0 / (Z2 + Z0)
    I0 = -I1 * Z2 / (Z2 + Z0)
    Iabc = A @ np.array([I0, I1, I2])
    print(f"DLG (b-c-g): |Ib| = {abs(Iabc[1])/1e3:.3f} kA, ground current 3I0 = {abs(3*I0)/1e3:.3f} kA")
    print(f"Three-phase: {r['I3']/1e3:.3f} kA; SLG/3ph = {out['slg_0']/r['I3']:.3f}")
    print(f"Z1 = {Z1:.2f}, Z0 = {Z0:.2f} ohm (Z0/Z1 = {abs(Z0)/abs(Z1):.2f})")
    for ratio in (ZS0_RATIO, 0.3):
        Isl = abs(3 * E / (2 * r["Zs1"] + ratio * r["Zs1"]))
        I1 = E / (2 * r["Zs1"] + ratio * r["Zs1"])
        Vabc = A @ np.array([-ratio * r["Zs1"] * I1, E - r["Zs1"] * I1, -r["Zs1"] * I1])
        print(f"Fault at the source bus, source Z0/Z1 = {ratio}: SLG {Isl/1e3:.2f} kA, "
              f"three-phase {E/abs(r['Zs1'])/1e3:.2f} kA, healthy-phase voltage "
              f"{abs(Vabc[1])/E:.2f}, {abs(Vabc[2])/E:.2f} pu")
    return dict(Z0tot=Z0, Z1tot=Z1, Zs0=Zs0)


def fig_b():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from bookstyle import apply, save, COLORS
    apply()
    _font()
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0.4, 5.4)
    names = [("Positive sequence", "Source E behind Z1", True),
             ("Negative sequence", "Z2, no source", False),
             ("Zero sequence", "Z0, set by grounding", False)]
    ys = [4.6, 2.9, 1.2]
    for (title, sub, src), y in zip(names, ys):
        box = FancyBboxPatch((1.2, y - 0.55), 3.6, 1.1, boxstyle="round,pad=0.02,rounding_size=0.08",
                             fc=COLORS["fill"], ec=COLORS["dark"], lw=1.0)
        ax.add_patch(box)
        ax.text(3.0, y + 0.18, title, ha="center", va="center", fontsize=8.5, color=COLORS["dark"])
        ax.text(3.0, y - 0.22, sub, ha="center", va="center", fontsize=7.5, color=COLORS["gray1"])
        ax.plot([4.8, 6.0], [y + 0.3, y + 0.3], color=COLORS["dark"], lw=1.2, ls="-")
        ax.plot([4.8, 6.0], [y - 0.3, y - 0.3], color=COLORS["dark"], lw=1.2, ls="-")
        ax.text(5.4, y + 0.42, "F", ha="center", fontsize=7.5)
        ax.text(5.4, y - 0.18, "N", ha="center", fontsize=7.5)
    # series links: N of positive to F of negative, N of negative to F of zero
    ax.plot([6.0, 6.0], [ys[0] - 0.3, ys[1] + 0.3], color=COLORS["accent"], lw=1.6, ls="-")
    ax.plot([6.0, 6.0], [ys[1] - 0.3, ys[2] + 0.3], color=COLORS["accent"], lw=1.6, ls="-")
    # 3Rf closing the loop
    ax.plot([6.0, 7.6, 7.6], [ys[0] + 0.3, ys[0] + 0.3, 3.6], color=COLORS["accent"], lw=1.6, ls="-")
    rb = FancyBboxPatch((7.25, 2.35), 0.7, 1.25, boxstyle="round,pad=0.02,rounding_size=0.05",
                        fc="white", ec=COLORS["accent"], lw=1.4)
    ax.add_patch(rb)
    ax.text(7.6, 2.97, "3Rf", ha="center", va="center", fontsize=8, color=COLORS["accent"])
    ax.plot([7.6, 7.6, 6.0], [2.35, ys[2] - 0.3, ys[2] - 0.3], color=COLORS["accent"], lw=1.6, ls="-")
    ax.annotate("", xy=(7.6, 4.4), xytext=(7.6, 4.9),
                arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.2))
    ax.text(8.0, 4.65, "I1 = I2 = I0\n= E / (Z1 + Z2 + Z0 + 3Rf)", fontsize=7.5, va="center")
    ax.text(8.0, 1.25, "Phase-a fault current\nIa = 3 I1", fontsize=7.5, va="center")
    save(fig, "fig_05_02", chapter=5)


# ---------------------------------------------------------------- C. fault location
def section_c(r):
    print("\n=== C. Fault location ===")
    # C1: course example, three-phase fault, 10 km line, Zline = 2 + j4 ohm
    Zline = 2 + 4j
    Zm = 1.2 + 1.6j
    alpha = Zm.imag / Zline.imag
    Rf = Zm.real - alpha * Zline.real
    print(f"C1 reactance method: alpha = {alpha:.2f} ({alpha*10:.1f} km), Rf = {Rf:.2f} ohm")

    # C2: SLG on a two-source 132 kV line: one-ended reactance with remote infeed vs two-ended
    L = r["L"]
    ZL1, ZL0 = r["ZL1"], r["ZL0"]
    ZS1 = r["Zs1"]
    ZS0 = 1.5 * ZS1
    ZR1 = 2.0 * ZS1                       # weaker remote source (assumed)
    ZR0 = 1.5 * ZR1
    E = r["E"]
    k0 = (ZL0 - ZL1) / (3 * ZL1)
    print(f"Residual compensation k0 = {k0:.3f} ({pol(k0)})")
    res = []
    for delta_deg in (0.0, 10.0):
        ES = E
        ER = E * np.exp(-1j * np.radians(delta_deg))
        for m in (0.6,):
            for Rf in (0.0, 5.0, 10.0, 20.0):
                Ipre = (ES - ER) / (ZS1 + ZL1 + ZR1)
                Vf_pre = ES - Ipre * (ZS1 + m * ZL1)
                Za1, Zb1 = ZS1 + m * ZL1, ZR1 + (1 - m) * ZL1
                Za0, Zb0 = ZS0 + m * ZL0, ZR0 + (1 - m) * ZL0
                Zth1 = Za1 * Zb1 / (Za1 + Zb1)
                Zth0 = Za0 * Zb0 / (Za0 + Zb0)
                If1 = Vf_pre / (2 * Zth1 + Zth0 + 3 * Rf)
                # share of fault current from the S end, per sequence
                cS1 = Zb1 / (Za1 + Zb1)
                cS0 = Zb0 / (Za0 + Zb0)
                IS1 = Ipre + cS1 * If1
                IS2 = cS1 * If1
                IS0 = cS0 * If1
                VS1 = ES - ZS1 * IS1
                VS2 = -ZS1 * IS2
                VS0 = -ZS0 * IS0
                Va = VS0 + VS1 + VS2
                Ia = IS0 + IS1 + IS2
                Zapp = Va / (Ia + 3 * k0 * IS0)
                m_react = Zapp.imag / ZL1.imag
                # two-ended (synchronized) using negative sequence: exact here
                IR2 = (1 - cS1) * If1
                VR2 = -ZR1 * IR2
                m_two = ((VS2 - VR2 + ZL1 * IR2) / (ZL1 * (IS2 + IR2)))
                res.append((delta_deg, m, Rf, m_react, m_two.real))
                print(f"delta = {delta_deg:4.1f} deg, true m = {m:.2f} ({m*L:.1f} km), Rf = {Rf:4.1f}: "
                      f"one-ended reactance m = {m_react:.3f} ({m_react*L:.2f} km, error {abs(m_react-m)*L:.2f} km); "
                      f"two-ended m = {m_two.real:.3f}")
    # C3: traveling waves
    v = 2.9e5                             # km/s (assumed, just below the speed of light)
    Lt, d = 100.0, 37.0
    t1 = d / v
    t2 = t1 + 2 * d / v
    print(f"C3 single-ended: t1 = {t1*1e6:.1f} us, t2 = {t2*1e6:.1f} us, d = v(t2-t1)/2 = {v*(t2-t1)/2:.1f} km")
    tA, tB = d / v, (Lt - d) / v
    print(f"C3 double-ended: tA = {tA*1e6:.1f} us, tB = {tB*1e6:.1f} us, d = (L + v(tA-tB))/2 = {(Lt + v*(tA-tB))/2:.1f} km")
    print(f"C3 clock error of 1 us shifts the double-ended estimate by {v*1e-6/2*1e3:.0f} m")
    return dict(alpha=alpha, Rf=Rf, res=res, v=v)


def fig_c():
    import matplotlib.pyplot as plt
    from bookstyle import apply, save, COLORS
    apply()
    _font()
    v = 2.9e5
    L, d = 100.0, 37.0
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.grid(False)
    tmax = 900
    ax.set_xlim(-12, L + 12)
    ax.set_ylim(tmax, -60)
    ax.plot([0, 0], [0, tmax], color=COLORS["dark"], lw=1.2, ls="-")
    ax.plot([L, L], [0, tmax], color=COLORS["dark"], lw=1.2, ls="-")
    ax.plot([0, L], [0, 0], color=COLORS["gray1"], lw=3, ls="-")
    ax.text(0, -25, "Bus A", ha="center", fontsize=8)
    ax.text(L, -25, "Bus B", ha="center", fontsize=8)
    ax.plot(d, 0, marker="*", color=COLORS["accent"], ms=10)
    ax.text(d, -25, "Fault F (37 km)", ha="center", fontsize=8, color=COLORS["accent"])
    us = lambda km: km / v * 1e6
    # wave to A, reflection back to F, back to A
    seg = [((d, 0), (0, us(d))), ((0, us(d)), (d, us(2 * d))), ((d, us(2 * d)), (0, us(3 * d)))]
    for (x0, y0), (x1, y1) in seg:
        ax.plot([x0, x1], [y0, y1], color=COLORS["dark"], lw=1.1, ls="-")
    ax.plot([d, L], [0, us(L - d)], color=COLORS["mid"], lw=1.1, ls="--")
    ax.plot([L, d], [us(L - d), us(L - d) + us(L - d)], color=COLORS["mid"], lw=1.1, ls="--")
    for y, lab in ((us(d), "t1 = tA = 128 µs"), (us(3 * d), "t2 = 383 µs")):
        ax.plot(0, y, "o", color=COLORS["dark"], ms=4)
        if lab.startswith("t1"):
            ax.annotate(lab, xy=(0, y), xytext=(9, y), ha="left", va="center", fontsize=7.5,
                        arrowprops=dict(arrowstyle="->", color=COLORS["gray1"], lw=0.8))
        else:
            ax.text(2, y + 18, lab, ha="left", va="top", fontsize=7.5)
    ax.plot(L, us(L - d), "o", color=COLORS["mid"], ms=4)
    ax.text(L + 3, us(L - d), "tB = 217 µs", ha="left", va="center", fontsize=7.5)
    ax.text(50, 690, "Single-ended:  d = v (t2 - t1) / 2 = 37.0 km\n"
                     "Double-ended:  d = (L + v (tA - tB)) / 2 = 37.0 km\n"
                     "v = 290,000 km/s (assumed), L = 100 km",
            ha="center", fontsize=7.5, bbox=dict(fc=COLORS["fill"], ec=COLORS["gray2"]))
    ax.set_xlabel("Distance along the line (km)")
    ax.set_ylabel("Time after fault (µs)")
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 20, 37, 60, 80, 100])
    save(fig, "fig_05_03", chapter=5)


# ---------------------------------------------------------------- D. CT saturation
def section_d(r):
    print("\n=== D. CT saturation check (IEEE criterion, remanence ignored) ===")
    If = r["I3"]                          # 132 kV line-end fault current
    If_bus = r["E"] / abs(r["Zs1"])       # close-in fault
    xr_bus = r["Zs1"].imag / r["Zs1"].real
    N = 1200 / 1                          # CT ratio 1200/1 (assumed)
    Rct, Rb = 4.0, 2.0                    # ohm (assumed)
    for lab, I, xr in (("line-end fault", If, r["xr"]), ("close-in fault", If_bus, xr_bus)):
        Vreq = (1 + xr) * (I / N) * (Rct + Rb)
        print(f"{lab}: If = {I/1e3:.2f} kA, X/R = {xr:.1f}, secondary = {I/N:.2f} A, "
              f"steady-state voltage = {I/N*(Rct+Rb):.1f} V, required Vsat = {Vreq:.0f} V, "
              f"with remanence factor 3 = {3*Vreq:.0f} V")


# ---------------------------------------------------------------- E. IDMT grading
def idmt(M, tms, k=0.14, alpha=0.02):
    return tms * k / (M**alpha - 1)


def section_e():
    print("\n=== E. IDMT grading, IEC standard inverse ===")
    IsB, IsA, tmsB, cti = 200.0, 400.0, 0.10, 0.30
    tB = idmt(4000 / IsB, tmsB)
    fA = idmt(4000 / IsA, 1.0)
    tms_req = (tB + cti) / fA
    tmsA = np.ceil(tms_req * 100) / 100
    tA_B = idmt(4000 / IsA, tmsA)
    tA_A = idmt(6000 / IsA, tmsA)
    print(f"Relay B at 4 kA: M = 20, t = {tB:.3f} s")
    print(f"Relay A curve factor at M = 10: {fA:.3f} s; TMS needed = {tms_req:.3f}; chosen {tmsA:.2f}")
    print(f"Relay A at 4 kA: {tA_B:.3f} s, margin {tA_B - tB:.3f} s; at 6 kA (close-in): {tA_A:.3f} s")
    for name, k, al in (("VI", 13.5, 1), ("EI", 80, 2)):
        print(f"{name} at M = 10, TMS 0.1: {idmt(10, 0.1, k, al):.3f} s")
    return dict(IsA=IsA, IsB=IsB, tmsA=tmsA, tmsB=tmsB, tB=tB, tA_B=tA_B)


def fig_e(e):
    import matplotlib.pyplot as plt
    from bookstyle import apply, save, COLORS
    apply()
    _font()
    I = np.logspace(np.log10(250), np.log10(8000), 400)
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    tB = np.where(I > e["IsB"] * 1.05, idmt(I / e["IsB"], e["tmsB"]), np.nan)
    tA = np.where(I > e["IsA"] * 1.05, idmt(I / e["IsA"], e["tmsA"]), np.nan)
    ax.plot(I / 1e3, tB, color=COLORS["mid"], ls="--", label=f"Relay B (downstream): pickup 200 A, TMS {e['tmsB']:.2f}")
    ax.plot(I / 1e3, tA, color=COLORS["dark"], label=f"Relay A (upstream): pickup 400 A, TMS {e['tmsA']:.2f}")
    ax.vlines(4.0, e["tB"], e["tA_B"], color=COLORS["accent"], lw=2)
    ax.text(4.15, np.sqrt(e["tB"] * e["tA_B"]), f"Margin {e['tA_B']-e['tB']:.2f} s\nat 4 kA (fault at bus B)",
            color=COLORS["accent"], fontsize=7.5, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.25, 8)
    ax.set_ylim(0.1, 10)
    ax.set_xticks([0.3, 0.5, 1, 2, 4, 6, 8])
    ax.set_xticklabels(["0.3", "0.5", "1", "2", "4", "6", "8"])
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel("Fault current (kA)")
    ax.set_ylabel("Operating time (s)")
    ax.legend(loc="upper right")
    save(fig, "fig_05_04", chapter=5)


# ---------------------------------------------------------------- F. distance zones
def section_f():
    print("\n=== F. Distance zones, 400 kV, 200 km line ===")
    z = 0.0297 + 0.332j
    ZL = z * 200
    Zadj_long = z * 150
    Zadj_short = z * 100
    k = 1000 / (400e3 / 110)
    ang = np.degrees(np.angle(ZL))
    zones = {"Z1 (80% of line)": 0.8 * abs(ZL),
             "Z2 (120% of line)": 1.2 * abs(ZL),
             "Z2 alt (line + 50% shortest adjacent)": abs(ZL + 0.5 * Zadj_short),
             # Zone 3 as in the Ministry of Power Task Force model settings (2014):
             # 120% of the sum of the protected line and the longest adjacent line.
             "Z3 (120% of line + longest adjacent)": 1.2 * abs(ZL + Zadj_long),
             # Older utility summary of CBIP practice: 100% of line + 100% of longest adjacent.
             "Z3 alt (line + longest adjacent)": abs(ZL + Zadj_long)}
    print(f"ZL = {abs(ZL):.2f} ohm at {ang:.1f} deg; secondary factor CTR/VTR = {k:.4f}")
    for n, v in zones.items():
        print(f"{n:42s} primary {v:7.2f} ohm, secondary {v*k:6.2f} ohm")
    Zload = 0.9 * 400e3 / np.sqrt(3) / 2000
    print(f"Minimum load impedance at 0.9 pu, 2000 A: {Zload:.1f} ohm")
    Z3 = zones["Z3 (120% of line + longest adjacent)"]
    for la in (0, 18.2, 30, 45):
        reach = Z3 * np.cos(np.radians(ang - la))
        print(f"Mho Z3 reach along load angle {la:4.1f} deg: {reach:.1f} ohm")
    # load angle at which mho Z3 touches 104 ohm, and voltage at which 2000 A at 30 deg encroaches
    la_crit = ang - np.degrees(np.arccos(Zload / Z3))
    reach30 = Z3 * np.cos(np.radians(ang - 30))
    v_crit = reach30 * 2000 * np.sqrt(3) / 400e3
    print(f"Load angle for encroachment at 104 ohm: {la_crit:.1f} deg (pf {np.cos(np.radians(la_crit)):.2f})")
    print(f"At 30 deg and 2000 A, encroachment needs voltage below {v_crit:.2f} pu")
    Z3alt = zones["Z3 alt (line + longest adjacent)"]
    r30 = Z3alt * np.cos(np.radians(ang - 30))
    print(f"Alternative Z3 {Z3alt:.1f} ohm: reach at 30 deg {r30:.1f} ohm; load enters at "
          f"{ang - np.degrees(np.arccos(Zload / Z3alt)):.1f} deg or below "
          f"{r30 * 2000 * np.sqrt(3) / 400e3:.2f} pu voltage")
    Rq = 100.0
    Zl30 = Zload * np.exp(1j * np.radians(30))
    inside = (Zl30.real - Zl30.imag / np.tan(np.radians(ang)) <= Rq) and Zl30.imag <= Z3 * np.sin(np.radians(ang))
    print(f"Load point at 30 deg is {Zload - reach30:.1f} ohm outside the mho zone 3")
    print(f"Load point at 30 deg: R = {Zl30.real:.1f}, X = {Zl30.imag:.1f}; inside a quadrilateral with "
          f"100 ohm resistive reach: {inside}")
    # India 2012: 1450 MW at 374 kV
    for pf in (1.0, 0.95, 0.9):
        S = 1450e6 / pf
        Zapp = (374e3)**2 / S
        print(f"2012 case, 1450 MW at 374 kV, pf {pf:.2f}: I = {S/(np.sqrt(3)*374e3):.0f} A, "
              f"apparent impedance {Zapp:.1f} ohm at {np.degrees(np.arccos(pf)):.1f} deg")
    return dict(ZL=ZL, ang=ang, zones=zones, Zload=Zload, Z3=Z3, reach30=reach30, Rq=Rq)


def fig_f(f):
    import matplotlib.pyplot as plt
    from bookstyle import apply, save, COLORS
    apply()
    _font()
    ang = np.radians(f["ang"])
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    th = np.linspace(0, 2 * np.pi, 400)
    reaches = [(0.8 * abs(f["ZL"]), "Zone 1", COLORS["dark"], "-"),
               (1.2 * abs(f["ZL"]), "Zone 2", COLORS["mid"], "--"),
               (f["Z3"], "Zone 3 (mho)", COLORS["gray1"], "-.")]
    for d, lab, c, ls in reaches:
        cen = d / 2 * np.exp(1j * ang)
        z = cen + d / 2 * np.exp(1j * th)
        ax.plot(z.real, z.imag, color=c, ls=ls, lw=1.2, label=f"{lab}: {d:.0f} Ω")
    # quadrilateral zone 3 with 100 ohm resistive reach
    X3 = f["Z3"] * np.sin(ang)
    Rq = f["Rq"]
    cot = 1 / np.tan(ang)
    quad = np.array([[-0.15 * Rq, -0.15 * Rq * np.tan(np.radians(15))], [-0.15 * Rq + X3 * cot, X3],
                     [Rq + X3 * cot, X3], [Rq, -8], [-0.15 * Rq, -8]])
    ax.fill(quad[:, 0], quad[:, 1], fc=COLORS["fill"], ec=COLORS["gray1"], lw=0.8, ls=":", zorder=0,
            label="Zone 3 (quadrilateral, 100 Ω R reach)")
    zl = f["ZL"]
    ax.plot([0, zl.real], [0, zl.imag], color=COLORS["dark"], lw=2.2)
    ax.text(zl.real + 3, zl.imag - 8, "Protected line\n66.7 Ω at 84.9°", fontsize=7)
    # load points
    zp = f["Zload"] * np.exp(1j * np.radians(30))
    ax.plot(zp.real, zp.imag, "o", color=COLORS["accent"], ms=6)
    ax.annotate("Load: 104 Ω at 30°\n(0.9 pu voltage, 2,000 A)", xy=(zp.real, zp.imag),
                xytext=(zp.real + 25, zp.imag + 8), fontsize=7, color=COLORS["accent"],
                arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=0.8))
    zr = f["reach30"] * np.exp(1j * np.radians(30))
    ax.plot([0, zp.real], [0, zp.imag], color=COLORS["accent"], lw=0.8, ls=":")
    ax.plot(zr.real, zr.imag, "s", color=COLORS["gray1"], ms=4)
    ax.annotate(f"Mho zone 3 reach at 30°: {f['reach30']:.1f} Ω", xy=(zr.real, zr.imag),
                xytext=(zr.real + 50, zr.imag - 25), fontsize=7,
                arrowprops=dict(arrowstyle="->", color=COLORS["gray1"], lw=0.8))
    ax.set_aspect("equal")
    ax.set_xlim(-75, 205)
    ax.set_ylim(-20, 150)
    ax.set_xlabel("Resistance R (primary Ω)")
    ax.set_ylabel("Reactance X (primary Ω)")
    ax.legend(loc="upper right", fontsize=6.5)
    save(fig, "fig_05_05", chapter=5)


# ---------------------------------------------------------------- G. differential
def diff_threshold(Irt, pickup=0.3, s1=0.25, s2=0.60, bp=2.0, dual=True):
    if not dual:
        return max(pickup, s1 * Irt)
    if Irt <= bp:
        return max(pickup, s1 * Irt)
    return max(pickup, s1 * bp + s2 * (Irt - bp))


def section_g():
    print("\n=== G. Biased differential (pickup 0.3 pu, slope 1 25% to 2 pu, slope 2 60%) ===")
    cases = {"External, CT saturates (10 in, 7 out)": (10, -7),
             "Internal (4 and 3 in)": (4, 3),
             "External, healthy CTs (10 in, 10 out)": (10, -10)}
    pts = {}
    for n, (i1, i2) in cases.items():
        Iop = abs(i1 + i2)
        Irt = (abs(i1) + abs(i2)) / 2
        thr = diff_threshold(Irt)
        thr1 = diff_threshold(Irt, dual=False)
        print(f"{n:40s}: Iop = {Iop:.1f}, Irt = {Irt:.1f}, dual-slope threshold = {thr:.2f} "
              f"-> {'TRIP' if Iop > thr else 'restrain'}; single 25% slope = {thr1:.2f} "
              f"-> {'TRIP' if Iop > thr1 else 'restrain'}")
        pts[n] = (Irt, Iop)
    print("\n=== Clearance budget at 400 kV (limit 100 ms) ===")
    lo, hi = 30 + 3 + 40, 30 + 3 + 60
    print(f"Relay 30 ms + GOOSE 3 ms + breaker 40-60 ms = {lo}-{hi} ms; with breaker failure +200 ms: {lo+200}-{hi+200} ms")
    print("Breaker time 40-60 ms is 2-3 cycles at 50 Hz:", 2 / 50 * 1e3, 3 / 50 * 1e3, "ms")
    return pts


def fig_g(pts):
    import matplotlib.pyplot as plt
    from bookstyle import apply, save, COLORS
    apply()
    _font()
    Irt = np.linspace(0, 12, 500)
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    dual = [diff_threshold(x) for x in Irt]
    single = [diff_threshold(x, dual=False) for x in Irt]
    ax.fill_between(Irt, dual, 8, color=COLORS["fill"], zorder=0)
    ax.plot(Irt, dual, color=COLORS["dark"], lw=1.5, label="Dual slope (25% then 60% above 2 pu)")
    ax.plot(Irt, single, color=COLORS["gray1"], ls="--", lw=1.2, label="Single 25% slope")
    ax.text(0.6, 4.2, "Operate region", fontsize=8, color=COLORS["dark"])
    ax.text(9.6, 2.0, "Restrain region", fontsize=8, color=COLORS["dark"])
    mk = {"External, CT saturates (10 in, 7 out)": ("o", COLORS["accent"], (8.75, 3.45)),
          "Internal (4 and 3 in)": ("^", COLORS["dark"], (4.6, 7.2)),
          "External, healthy CTs (10 in, 10 out)": ("s", COLORS["mid"], (5.2, 0.6))}
    for n, (x, y) in pts.items():
        m, c, (tx, ty) = mk[n]
        ax.plot(x, y, m, color=c, ms=7, zorder=5, clip_on=False)
        ax.annotate(n, xy=(x, y), xytext=(tx, ty), fontsize=7, color=c,
                    arrowprops=dict(arrowstyle="->", color=c, lw=0.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.set_xlabel("Restraint current, average of |I| (pu)")
    ax.set_ylabel("Operate current |I1 + I2| (pu)")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "fig_05_06", chapter=5)


# ---------------------------------------------------------------- H. ML fault location
FEEDER = {  # line: (from, to, length km); bus 0 is the substation
    0: (0, 1, 2.0), 1: (1, 2, 1.5), 2: (2, 3, 2.0), 3: (3, 4, 1.5),
    4: (2, 5, 1.0), 5: (5, 6, 2.5), 6: (3, 7, 1.2)}
NB = 8
NOISE = 0.005                              # relative phasor noise for section H; try 0.02


def simulate_feeder(n_per_line=500, seed=1):
    """SLG (phase a) faults on a radial 11 kV feeder, solved with sequence networks."""
    rng = np.random.default_rng(seed)
    z1, z0 = 0.25 + 0.35j, 0.55 + 1.40j       # ohm/km (assumed)
    E = 11e3 / np.sqrt(3)
    Zs1 = 11e3**2 / 250e6 * (1 + 8j) / abs(1 + 8j)   # 250 MVA source, X/R 8 (assumed)
    Zs0 = 0.8 * Zs1                                  # grounded-wye substation transformer
    S_load = 0.8e6                                   # per load bus, 0.9 pf (assumed)
    Yload_nom = np.conj(S_load * (0.9 + 0.436j)) / (11e3**2)
    X, y_line, y_pos, meta = [], [], [], []
    for ln, (u, v, L) in FEEDER.items():
        for _ in range(n_per_line):
            m = rng.uniform(0.02, 0.98)
            Rf = np.exp(rng.uniform(np.log(0.01), np.log(20.0)))
            scale = rng.uniform(0.8, 1.2, NB)
            F = NB                                   # fault node index
            nn = NB + 1
            Y = {q: np.zeros((nn, nn), complex) for q in (0, 1, 2)}

            def branch(Yq, i, j, zz):
                y = 1 / zz
                Yq[i, i] += y; Yq[j, j] += y; Yq[i, j] -= y; Yq[j, i] -= y

            for k, (i, j, Lk) in FEEDER.items():
                for q, zq in ((1, z1), (2, z1), (0, z0)):
                    if k == ln:
                        branch(Y[q], i, F, zq * Lk * m)
                        branch(Y[q], F, j, zq * Lk * (1 - m))
                    else:
                        branch(Y[q], i, j, zq * Lk)
            for q, zs in ((1, Zs1), (2, Zs1), (0, Zs0)):
                Y[q][0, 0] += 1 / zs
            for b in range(1, NB):
                Y[1][b, b] += Yload_nom * scale[b]
                Y[2][b, b] += Yload_nom * scale[b]
            Inj = np.zeros(nn, complex)
            Inj[0] = E / Zs1
            Vpre = np.linalg.solve(Y[1], Inj)
            Zc = {q: np.linalg.solve(Y[q], np.eye(nn)[:, F]) for q in (0, 1, 2)}
            If = Vpre[F] / (Zc[1][F] + Zc[2][F] + Zc[0][F] + 3 * Rf)
            Vseq = {1: Vpre - Zc[1] * If, 2: -Zc[2] * If, 0: -Zc[0] * If}

            def incoming(b, Vq, q):
                """Sequence current flowing into bus b on its incoming line."""
                zq = z1 if q in (1, 2) else z0
                if b == 0:
                    zs = Zs1 if q in (1, 2) else Zs0
                    src = E if q == 1 else 0
                    return (src - Vq[0]) / zs
                k = next(k for k, (i, j, _) in FEEDER.items() if j == b)
                i, j, Lk = FEEDER[k]
                if k == ln:
                    return (Vq[F] - Vq[b]) / (zq * Lk * (1 - m))
                return (Vq[i] - Vq[b]) / (zq * Lk)

            feats = []
            for b in range(NB):
                V012 = np.array([Vseq[0][b], Vseq[1][b], Vseq[2][b]])
                I012 = np.array([incoming(b, Vseq[q], q) for q in (0, 1, 2)])
                feats.append(np.concatenate([A @ V012, A @ I012]))
            X.append(np.array(feats))               # (NB, 6) complex phasors
            y_line.append(ln)
            y_pos.append(m)
            meta.append((Rf, scale))
    return np.array(X), np.array(y_line), np.array(y_pos), dict(z0=z0, z1=z1, meta=meta)


def add_noise(X, rng, rel=None):
    rel = NOISE if rel is None else rel
    mag = np.abs(X)
    return X + rel * mag * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)) / np.sqrt(2)


def formula_locate(Xc, z0, missing=None):
    """Two-ended zero-sequence method; loads carry no zero-sequence current.

    On a healthy line u-v, Ohm's law holds: V0u - V0v = Z0 I0v. On the faulted line it
    fails by m Z0 (I0u - I0v). Step 1 picks the line with the largest residual. Step 2
    solves V0u - m Z0 I0u = V0v + (1 - m) Z0 I0v for m. A line whose end measurements are
    missing cannot be evaluated; if no evaluable line shows a clear residual, the method
    returns None (it cannot compute an answer).
    """
    I0 = (Ainv @ Xc[:, 3:].T).T[:, 0]          # zero-sequence current into each bus
    V0 = (Ainv @ Xc[:, :3].T).T[:, 0]
    children = {b: [j for (i, j, _) in FEEDER.values() if i == b] for b in range(NB)}
    cand = []
    for k, (u, v, L) in FEEDER.items():
        if missing is not None and missing in [u, v] + children[u]:
            continue
        Z = z0 * L
        Iu = I0[u] - sum(I0[c] for c in children[u] if c != v)   # zero-sequence current leaving u on line k
        resid = abs(V0[u] - V0[v] - Z * I0[v])
        cand.append((k, resid, Z, Iu))
    if not cand:
        return None, None
    k, resid, Z, Iu = max(cand, key=lambda c: c[1])
    if resid < 0.01 * np.max(np.abs(V0)):
        return None, None
    u, v, _ = FEEDER[k]
    with np.errstate(all="ignore"):
        m = (V0[u] - V0[v] - Z * I0[v]) / (Z * (Iu - I0[v]))
    return k, float(np.clip(np.nan_to_num(m.real), 0, 1))


def features(Xc, missing=None):
    """Per-bus sequence components (V0, V1, V2, I0, I1, I2), angle-referenced to the
    substation positive-sequence voltage, as real and imaginary parts and log magnitudes,
    plus a missing-measurement flag per bus. Missing blocks are set to zero."""
    S = np.concatenate([(Ainv @ Xc[:, :3].T).T, (Ainv @ Xc[:, 3:].T).T], axis=1)   # (NB, 6)
    S = S * np.exp(-1j * np.angle(S[0, 1]))
    S[:, :3] /= 6.35e3                               # volts to per unit of 11 kV / sqrt(3)
    S[:, 3:] /= 1e3                                  # amperes to kA
    mask = np.zeros(NB)
    if missing is not None:
        S[missing] = 0
        mask[missing] = 1
    return np.concatenate([S.real.ravel(), S.imag.ravel(), np.log1p(1e3 * np.abs(S)).ravel(), mask])


def section_h(make_fig=False):
    print("\n=== H. Machine learning fault location (synthetic 8-bus feeder, SLG faults) ===")
    from sklearn.neural_network import MLPClassifier
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    X, yl, yp, info = simulate_feeder()
    rng = np.random.default_rng(7)
    Xn = add_noise(X, rng)
    n = len(yl)
    idx = rng.permutation(n)
    ntr = int(0.7 * n)
    tr, te = idx[:ntr], idx[ntr:]
    print(f"{n} cases ({len(FEEDER)} lines x {n // len(FEEDER)}); train {len(tr)}, test {len(te)}; "
          f"noise {NOISE*100:.1f}% of each phasor magnitude")
    # training set: complete measurements, plus a copy with one random non-substation bus masked
    Ftr, Ltr, Ptr = [], [], []
    for i in tr:
        Ftr.append(features(Xn[i])); Ltr.append(yl[i]); Ptr.append(yp[i])
        mb = rng.integers(1, NB)
        Ftr.append(features(Xn[i], mb)); Ltr.append(yl[i]); Ptr.append(yp[i])
    Ftr, Ltr, Ptr = np.array(Ftr), np.array(Ltr), np.array(Ptr)
    clf = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, random_state=0,
                                                         early_stopping=True))
    clf.fit(Ftr, Ltr)
    # position: extra-trees regressor on the features plus the one-hot faulted line
    reg = ExtraTreesRegressor(n_estimators=400, random_state=0, n_jobs=-1)
    reg.fit(np.column_stack([Ftr, np.eye(len(FEEDER))[Ltr]]), Ptr)
    tols = [0.01, 0.03, 0.05, 0.10]
    results = {}
    for scen in ("complete", "one bus missing"):
        miss = [None if scen == "complete" else int(rng.integers(1, NB)) for _ in te]
        Fte = np.array([features(Xn[i], mb) for i, mb in zip(te, miss)])
        pl = clf.predict(Fte)
        pp = np.clip(reg.predict(np.column_stack([Fte, np.eye(len(FEEDER))[pl]])), 0, 1)
        fl, fp, nocalc = [], [], 0
        for i, mb in zip(te, miss):
            k, m = formula_locate(Xn[i], info["z0"], mb)
            if k is None:
                nocalc += 1
                k, m = -1, -1.0
            fl.append(k); fp.append(m)
        fl, fp = np.array(fl), np.array(fp)
        line_acc_ml = np.mean(pl == yl[te])
        line_acc_f = np.mean(fl == yl[te])
        print(f"[{scen}] faulted-line accuracy: ML {line_acc_ml*100:.1f}%, formula {line_acc_f*100:.1f}% "
              f"(formula could not compute {nocalc} of {len(te)} = {nocalc/len(te)*100:.1f}%)")
        row = {}
        for tol in tols:
            ml = np.mean((pl == yl[te]) & (np.abs(pp - yp[te]) <= tol))
            fo = np.mean((fl == yl[te]) & (np.abs(fp - yp[te]) <= tol))
            row[tol] = (ml, fo)
            print(f"   tolerance {tol*100:4.0f}%: ML {ml*100:5.1f}%   formula {fo*100:5.1f}%")
        results[scen] = row
    if make_fig:
        fig_h(results, tols)
    return results


def fig_h(results, tols):
    import matplotlib.pyplot as plt
    from bookstyle import apply, save, COLORS
    apply()
    _font()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.9), sharey=True)
    x = np.arange(len(tols))
    wdt = 0.38
    for ax, scen in zip(axes, ("complete", "one bus missing")):
        ml = [results[scen][t][0] * 100 for t in tols]
        fo = [results[scen][t][1] * 100 for t in tols]
        ax.bar(x - wdt / 2, fo, wdt, color=COLORS["gray2"], ec=COLORS["gray1"], label="Two-ended formula")
        ax.bar(x + wdt / 2, ml, wdt, color=COLORS["dark"], label="Machine learning")
        for xi, v in zip(x - wdt / 2, fo):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.5)
        for xi, v in zip(x + wdt / 2, ml):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(t*100)}%" for t in tols])
        ax.set_xlabel("Location tolerance (share of line length)")
        ax.set_title("All buses metered" if scen == "complete" else "One bus missing", fontsize=8.5)
        ax.set_ylim(0, 112)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Right line and within tolerance (%)")
    axes[0].legend(loc="upper left", fontsize=6.5)
    save(fig, "fig_05_07", chapter=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--skip-ml", action="store_true")
    args = ap.parse_args()
    r = section_a()
    section_b(r)
    section_c(r)
    section_d(r)
    e = section_e()
    f = section_f()
    pts = section_g()
    if args.figures:
        fig_a(r); fig_b(); fig_c(); fig_e(e); fig_f(f); fig_g(pts)
    if not args.skip_ml:
        section_h(make_fig=args.figures)


if __name__ == "__main__":
    main()
