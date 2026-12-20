"""Companion script for Chapter 9, Stability, frequency, and voltage.

Run:  python companion/ch09_stability.py            (from the book-manuscript folder or anywhere)

It reproduces every number in the chapter's worked examples and draws Figures 9.1 to 9.6:
  Part A  single machine on an infinite bus: power-angle curves, equal-area criterion,
          critical clearing time, and a time-domain check (Figures 9.2 and 9.3)
  Part B  single-area frequency response after a generator trip, with inertia and governor
          sensitivities (Figure 9.5); control timeline from IEGC 2023 (Figure 9.4)
  Part C  voltage stability: P-V and Q-V curves of a two-bus system (Figure 9.6),
          capacitor versus STATCOM, and the ZIP load model
  Part D  machine learning on stability data: a classifier that predicts stable or unstable
          from operating point and clearing time, and what happens when it extrapolates
  Figure 9.1 is the stability classification tree.

Tools: Python 3, NumPy, SciPy, Matplotlib, scikit-learn. Data: synthetic, generated here.
All parameters are textbook-style values chosen for teaching; none come from a real plant.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build" / "figures"))
from bookstyle import apply, save, COLORS, FULL  # noqa: E402

apply()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal"})  # normal-weight labels in print
DARK, ACCENT, MID, GRAY1, GRAY2, FILL = (COLORS[k] for k in ("dark", "accent", "mid", "gray1", "gray2", "fill"))
CH = 9


def hdr(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ---------------------------------------------------------------------------------------------
# Figure 9.1: stability classification
# ---------------------------------------------------------------------------------------------
def fig_classification():
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

    def box(x, y, w, h, text, edge=DARK, fill=FILL, size=7.5, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                                    fc=fill, ec=edge, lw=0.9))
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color="black",
                fontweight="bold" if bold else "normal", linespacing=1.15)

    def line(x1, y1, x2, y2):
        ax.plot([x1, x2], [y1, y2], color=GRAY1, lw=0.9, ls="-", zorder=0)

    box(50, 54, 30, 6, "Power system stability", bold=True, size=8.5)
    tops = [(12, "Rotor angle\nstability"), (31, "Frequency\nstability"), (50, "Voltage\nstability"),
            (69, "Resonance\nstability"), (88, "Converter-driven\nstability")]
    line(50, 51, 50, 46); line(12, 46, 88, 46)
    for x, t in tops:
        line(x, 46, x, 42.5)
        new = x > 60
        box(x, 38, 16.5, 8, t, edge=MID if new else DARK, bold=True, size=6.6)
    subs = {12: ["Small-disturbance\n(small-signal)", "Large-disturbance\n(transient)"],
            31: ["Short-term", "Long-term"],
            50: ["Small-disturbance", "Large-disturbance"],
            69: ["Torsional\n(sub-synchronous)", "Electrical"],
            88: ["Fast interaction\n(tens of Hz to kHz)", "Slow interaction\n(below ~10 Hz)"]}
    for x, (a, b) in subs.items():
        line(x, 34, x, 27.5); line(x, 21.5, x, 16.5)
        box(x, 24.5, 16.5, 6.0, a, size=6.6)
        box(x, 13.5, 16.5, 6.0, b, size=6.6)
    ax.text(12, 6.5, "Seconds:\nswing equation,\nequal-area criterion", ha="center", va="center", fontsize=6.6, color=GRAY1)
    ax.text(31, 6.5, "Seconds to minutes:\ninertia, governors,\nAGC, load shedding", ha="center", va="center", fontsize=6.6, color=GRAY1)
    ax.text(50, 6.5, "Seconds to minutes:\nreactive power, OLTCs,\nload recovery", ha="center", va="center", fontsize=6.6, color=GRAY1)
    ax.text(78.5, 6.5, "Added in 2021 for power-electronic\ndevices (blue outline)", ha="center", va="center",
            fontsize=6.6, color=MID)
    return save(fig, "fig_09_01", CH)


# ---------------------------------------------------------------------------------------------
# Part A: single machine on an infinite bus (classical model)
# ---------------------------------------------------------------------------------------------
F0 = 50.0
W0 = 2 * np.pi * F0
A = dict(E=1.1, V=1.0, Xd=0.3, Xt=0.15, Xline_each=0.5, H=3.0, Pm=0.8)


def smib_params(p=A):
    x_pre = p["Xd"] + p["Xt"] + p["Xline_each"] / 2          # two lines in parallel
    x_post = p["Xd"] + p["Xt"] + p["Xline_each"]             # faulted line removed
    pmax1 = p["E"] * p["V"] / x_pre
    pmax2 = 0.0                                              # bolted fault at the sending end
    pmax3 = p["E"] * p["V"] / x_post
    return x_pre, x_post, pmax1, pmax2, pmax3


def eac(p=A):
    """Critical clearing angle and time by the equal-area criterion (Pe = 0 during the fault)."""
    _, _, pmax1, pmax2, pmax3 = smib_params(p)
    Pm, H = p["Pm"], p["H"]
    d0 = np.arcsin(Pm / pmax1)
    if Pm >= pmax3:
        return d0, np.nan, np.nan, np.nan, np.nan
    ds = np.arcsin(Pm / pmax3)
    dmax = np.pi - ds
    cos_dcr = (Pm * (dmax - d0) + pmax3 * np.cos(dmax) - pmax2 * np.cos(d0)) / (pmax3 - pmax2)
    dcr = np.arccos(cos_dcr)
    tcr = np.sqrt(4 * H * (dcr - d0) / (W0 * Pm))           # valid because Pe = 0 during the fault
    return d0, ds, dmax, dcr, tcr


def simulate_smib(tc, p=A, t_end=3.0, damping=0.0):
    """Classical swing equation, fault at t = 0 cleared at tc. Returns t, delta (rad), dw (rad/s)."""
    _, _, pmax1, pmax2, pmax3 = smib_params(p)
    H, Pm = p["H"], p["Pm"]
    d0 = np.arcsin(Pm / pmax1)

    def rhs(pmax):
        def f(t, y):
            d, w = y
            pe = pmax * np.sin(d)
            return [w, W0 / (2 * H) * (Pm - pe - damping * w / W0)]
        return f

    s1 = solve_ivp(rhs(pmax2), (0, tc), [d0, 0.0], max_step=1e-3, rtol=1e-8, atol=1e-10)
    s2 = solve_ivp(rhs(pmax3), (tc, t_end), s1.y[:, -1], max_step=1e-3, rtol=1e-8, atol=1e-10)
    t = np.concatenate([s1.t, s2.t[1:]])
    y = np.concatenate([s1.y, s2.y[:, 1:]], axis=1)
    return t, y[0], y[1]


def is_stable(tc, p=A):
    t, d, _ = simulate_smib(tc, p, t_end=3.0)
    return np.max(d) < np.pi            # angle passes 180 degrees: loss of synchronism


def part_a():
    hdr("Part A  Transient stability of one machine on an infinite bus (50 Hz)")
    x_pre, x_post, pmax1, pmax2, pmax3 = smib_params()
    d0, ds, dmax, dcr, tcr = eac()
    print(f"X pre-fault = {x_pre:.3f} pu, X post-fault = {x_post:.3f} pu")
    print(f"Pmax pre-fault = {pmax1:.3f} pu, during fault = {pmax2:.3f}, post-fault = {pmax3:.3f} pu")
    print(f"delta0 = {np.degrees(d0):.2f} deg; post-fault equilibrium = {np.degrees(ds):.2f} deg; "
          f"delta_max = {np.degrees(dmax):.2f} deg")
    print(f"critical clearing angle = {np.degrees(dcr):.2f} deg; critical clearing time = {tcr * 1000:.1f} ms")
    print(f"steady-state margin pre-fault = {(pmax1 - A['Pm']) / A['Pm'] * 100:.1f}% ; "
          f"post-fault = {(pmax3 - A['Pm']) / A['Pm'] * 100:.1f}%")
    # Small oscillations about the post-fault equilibrium: synchronizing power and natural frequency
    ps = pmax3 * np.cos(ds)
    wn = np.sqrt(W0 * ps / (2 * A["H"]))
    print(f"synchronizing power coefficient (post-fault) = {ps:.3f} pu/rad; natural frequency = "
          f"{wn:.2f} rad/s = {wn / (2 * np.pi):.2f} Hz")
    # Time-domain check: bisection on clearing time
    lo, hi = 0.05, 0.6
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if is_stable(mid) else (lo, mid)
    print(f"time-domain critical clearing time (bisection) = {lo * 1000:.1f} ms")
    # Areas at the critical angle
    a_acc = A["Pm"] * (dcr - d0)
    a_dec = pmax3 * (np.cos(dcr) - np.cos(dmax)) - A["Pm"] * (dmax - dcr)
    print(f"accelerating area = {a_acc:.4f} pu.rad, decelerating area available = {a_dec:.4f} pu.rad")
    # What a heavier machine or a lighter load buys
    for lab, pp in [("H = 6 s", dict(A, H=6.0)), ("Pm = 0.7 pu", dict(A, Pm=0.7)), ("Pm = 0.9 pu", dict(A, Pm=0.9))]:
        r = eac(pp)
        print(f"  {lab}: tcr = {r[4] * 1000:.1f} ms" if not np.isnan(r[4]) else f"  {lab}: unstable even with instant clearing")
    # Weaker network in the text: lines of 0.7 pu each
    for pm in (0.8, 0.9):
        pp = dict(A, Xline_each=0.7, Pm=pm)
        r = eac(pp); pmax3_try = smib_params(pp)[4]
        if np.isnan(r[4]):
            why = "Pm > post-fault Pmax" if pm >= pmax3_try else (
                f"swing from {np.degrees(r[0]):.1f} deg to the new equilibrium {np.degrees(r[1]):.1f} deg overshoots "
                f"delta_max {np.degrees(r[2]):.1f} deg: unstable even with instant clearing "
                f"(1 ms clearing stable? {is_stable(0.001, pp)})")
            print(f"  Weaker network, Xline_each = 0.7, Pm = {pm}: post-fault Pmax = {pmax3_try:.3f} pu; {why}")
        else:
            print(f"  Weaker network, Xline_each = 0.7, Pm = {pm}: post-fault Pmax = {pmax3_try:.3f} pu; tcr = {r[4] * 1000:.1f} ms")
    tc_s, tc_u = round(tcr - 0.010, 3), round(tcr + 0.010, 3)
    for tc in (tc_s, tc_u):
        t, d, _ = simulate_smib(tc)
        print(f"  cleared at {tc * 1000:.0f} ms: max angle = {np.degrees(d.max()):.1f} deg -> "
              f"{'stable' if d.max() < np.pi else 'loses synchronism'}")

    # Figure 9.2: power-angle curves and equal areas
    dd = np.linspace(0, np.pi, 400)
    fig, ax = plt.subplots(figsize=FULL)
    ax.plot(np.degrees(dd), pmax1 * np.sin(dd), color=DARK, ls="-", label=f"Pre-fault, Pmax = {pmax1:.2f} pu")
    ax.plot(np.degrees(dd), pmax3 * np.sin(dd), color=MID, ls="--", label=f"Post-fault (one line out), Pmax = {pmax3:.2f} pu")
    ax.plot(np.degrees(dd), 0 * dd, color=GRAY1, ls=":", label="During fault, Pe = 0")
    ax.axhline(A["Pm"], color=GRAY1, lw=0.9, ls="-.")
    ax.text(178, A["Pm"] + 0.03, f"Pm = {A['Pm']} pu", fontsize=7, color=GRAY1, ha="right")
    x1 = np.linspace(d0, dcr, 100)
    ax.fill_between(np.degrees(x1), 0, A["Pm"], color=GRAY2, alpha=0.8, lw=0)
    x2 = np.linspace(dcr, dmax, 100)
    ax.fill_between(np.degrees(x2), A["Pm"], pmax3 * np.sin(x2), color=MID, alpha=0.30, lw=0)
    ax.text(np.degrees((d0 + dcr) / 2), 0.35, "A1\naccelerating", ha="center", fontsize=7)
    ax.text(np.degrees((dcr + dmax) / 2) - 2, 0.83, "A2\ndecelerating", ha="center", fontsize=7)
    ax.axvline(np.degrees(dcr), color=ACCENT, lw=1.1)
    ax.text(np.degrees(dcr) + 1.5, 1.86, f"Critical clearing angle {np.degrees(dcr):.1f}°\n(A1 = A2, t = {tcr * 1000:.0f} ms)",
            fontsize=7, color=ACCENT, va="top")
    for ang, lab, xy in [(d0, "δ0", (17, 0.86)), (dmax, "δmax", (127, 0.62))]:
        ax.plot(np.degrees(ang), A["Pm"], "o", color=DARK, ms=3)
        ax.text(*xy, f"{lab} = {np.degrees(ang):.1f}°", ha="center", fontsize=7)
    ax.set_xlim(0, 180); ax.set_ylim(-0.05, 1.95)
    ax.set_xlabel("Rotor angle δ (degrees)"); ax.set_ylabel("Electrical power Pe (pu)")
    ax.legend(loc="upper right")
    save(fig, "fig_09_02", CH)

    # Figure 9.3: rotor angle after clearing 10 ms either side of the critical time
    fig, ax = plt.subplots(figsize=FULL)
    t, d, _ = simulate_smib(tc_s, t_end=2.0)
    ax.plot(t, np.degrees(d), color=DARK, ls="-", label=f"Cleared at {tc_s * 1000:.0f} ms: stays in step")
    t, d, _ = simulate_smib(tc_u, t_end=2.0)
    m = np.degrees(d) < 400
    ax.plot(t[m], np.degrees(d[m]), color=ACCENT, ls="--", label=f"Cleared at {tc_u * 1000:.0f} ms: loses synchronism")
    ax.axhline(180, color=GRAY1, lw=0.8, ls=":")
    ax.text(1.98, 184, "180°", ha="right", fontsize=7, color=GRAY1)
    ax.set_xlim(0, 2.0); ax.set_ylim(-20, 400)
    ax.set_xlabel("Time after fault (s)"); ax.set_ylabel("Rotor angle δ (degrees)")
    ax.legend(loc="upper left")
    save(fig, "fig_09_03", CH)
    return dict(d0=d0, dcr=dcr, tcr=tcr)


# ---------------------------------------------------------------------------------------------
# Part B: single-area frequency response (low-order system frequency response model)
# ---------------------------------------------------------------------------------------------
B = dict(S=10000.0, H=5.0, D=1.0, gov_share=0.5, R=0.05, F=0.3, T=8.0, dP_MW=500.0)


def sfr(p=B, t_end=60.0):
    """2H d(df)/dt = dPm - dPL - D df ; governor plus reheat turbine dPm = -(K/R)(1+F T s)/(1+T s) df.
    df in pu of 50 Hz, powers in pu of S. Returns t, f (Hz), dPm (MW)."""
    H, D, K, R, F, T = p["H"], p["D"], p["gov_share"], p["R"], p["F"], p["T"]
    dPL = p["dP_MW"] / p["S"]

    def rhs(t, y):
        df, x = y                       # x = reheat state (pu)
        u = -(K / R) * df               # governor valve signal
        dx = (u - x) / T
        dpm = x + F * T * dx            # (1 + F T s)/(1 + T s) applied to u
        ddf = (dpm - dPL - D * df) / (2 * H)
        return [ddf, dx]

    s = solve_ivp(rhs, (0, t_end), [0.0, 0.0], max_step=0.01, rtol=1e-8, atol=1e-11)
    df, x = s.y
    u = -(K / R) * df
    dpm = x + F * (u - x)
    return s.t, F0 * (1 + df), dpm * p["S"]


def sfr_metrics(p=B):
    t, f, dpm = sfr(p)
    i = np.argmin(f)
    rocof = -p["dP_MW"] / p["S"] * F0 / (2 * p["H"])
    k = p["gov_share"] / p["R"]
    dfss_pu = -(p["dP_MW"] / p["S"]) / (p["D"] + k)
    beta = p["dP_MW"] / (10 * abs(dfss_pu * F0))
    return dict(rocof=rocof, nadir=f[i], t_nadir=t[i], fss=F0 * (1 + dfss_pu), beta=beta, f_end=f[-1])


def part_b():
    hdr("Part B  Single-area frequency response after a 500 MW trip (50 Hz, 10,000 MW online)")
    cases = [("Base case: H = 5 s, 50% on governors", dict(B)),
             ("Low inertia: H = 2.5 s", dict(B, H=2.5)),
             ("Fewer governors: 30% respond", dict(B, gov_share=0.3)),
             ("Both: H = 2.5 s and 30% respond", dict(B, H=2.5, gov_share=0.3))]
    res = []
    for lab, p in cases:
        m = sfr_metrics(p)
        res.append((lab, p, m))
        print(f"{lab:38s} RoCoF {m['rocof']:+.3f} Hz/s | nadir {m['nadir']:.3f} Hz at {m['t_nadir']:.2f} s | "
              f"settles {m['fss']:.3f} Hz | beta {m['beta']:.0f} MW/0.1 Hz | below 49.4 Hz? {m['nadir'] < 49.4}")
    t, f, dpm = sfr(B)
    print(f"Base case governor pickup: {np.interp(10, t, dpm):.0f} MW at 10 s, {np.interp(45, t, dpm):.0f} MW at 45 s, "
          f"{dpm[-1]:.0f} MW at 60 s; load relief from damping at settling = "
          f"{B['D'] * (1 - res[0][2]['fss'] / F0) * B['S']:.0f} MW")
    # How much inertia keeps RoCoF within 0.5 Hz/s for this trip?
    h_min = B["dP_MW"] / B["S"] * F0 / (2 * 0.5)
    print(f"Minimum H for |RoCoF| <= 0.5 Hz/s after this trip: {h_min:.2f} s; "
          f"kinetic energy = {h_min * B['S'] / 1000:.1f} GW.s")
    # Kinetic energy implied by a field event: Mundra, July 2016, 2,878 MW lost, RoCoF about -0.28 to -0.32 Hz/s
    for r in (0.28, 0.30, 0.32):
        print(f"  Mundra 2016: 2,878 MW lost at RoCoF -{r:.2f} Hz/s implies H*S = {2878 * F0 / (2 * r) / 1000:.0f} GW.s")
    # Inertia from a measured RoCoF (the simplest 'estimator') and its sensitivity to window length
    rng = np.random.default_rng(9)
    t, f, _ = sfr(B, t_end=3.0)
    for win in (0.1, 0.5, 1.0):
        m = t <= win
        slope = np.polyfit(t[m], f[m], 1)[0]
        h_est = B["dP_MW"] / B["S"] * F0 / (2 * abs(slope))
        print(f"  H estimated from the slope over the first {win:.1f} s: {h_est:.2f} s (true 5.00 s)")
    # noisy measurement: 50 samples/s PMU, 2 mHz noise, 5,000 random draws
    ts = np.arange(0, 0.5 + 1e-9, 0.02)
    f_clean = np.interp(ts, t, f)
    hs = np.array([B["dP_MW"] / B["S"] * F0 / (2 * abs(np.polyfit(ts, f_clean + rng.normal(0, 0.002, ts.size), 1)[0]))
                   for _ in range(5000)])
    lo, hi = np.percentile(hs, [2.5, 97.5])
    print(f"  with 50 frames/s and 2 mHz noise over 0.5 s (5,000 draws): H = {hs.mean():.2f} +/- {hs.std():.2f} s, "
          f"95% range {lo:.2f} to {hi:.2f} s")

    # Figure 9.5
    fig, ax = plt.subplots(figsize=FULL)
    styles = [(DARK, "-"), (MID, "--"), (GRAY1, ":"), (ACCENT, "-.")]
    for (lab, p, m), (c, ls) in zip(res, styles):
        t, f, _ = sfr(p, t_end=40)
        ax.plot(t, f, color=c, ls=ls, label=f"{lab} (nadir {m['nadir']:.2f} Hz)")
    ax.axhline(49.4, color=GRAY1, lw=0.8)
    ax.text(39.5, 49.375, "49.4 Hz: first stage of automatic load shedding (India)", ha="right", va="top", fontsize=7, color=GRAY1)
    ax.set_xlim(0, 40); ax.set_ylim(49.25, 50.05)
    ax.set_xlabel("Time after the trip (s)"); ax.set_ylabel("Frequency (Hz)")
    ax.legend(loc="upper right", fontsize=6.8)
    save(fig, "fig_09_05", CH)
    return res


def fig_timeline():
    """Figure 9.4: frequency control layers on a log time axis, timings from IEGC 2023 (India)."""
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    rows = [("Inertial response", 0.0, 0.01, 10, "Automatic, from rotating mass: first few seconds"),
            ("Primary (governors, PRAS)", 1, 1, 300, "Full output within 45 s, held for 5 min"),
            ("Secondary (AGC, SRAS)", 2, 30, 1800, "Starts in 30 s, full in 15 min, held 30 min"),
            ("Tertiary (TRAS)", 3, 900, 3600 + 900, "Deployed within 15 min, held for 60 min")]
    for lab, y, a, b, note in rows:
        c = DARK if y != 0 else GRAY1
        ax.barh(y, b - a, left=a, height=0.42, color=c if y != 3 else MID, edgecolor="none")
        if y == 3:
            ax.text(b, y - 0.26, note, fontsize=6.8, va="bottom", ha="right", color="black")
        else:
            ax.text(a, y - 0.26, note, fontsize=6.8, va="bottom", ha="left", color="black")
    ax.set_yticks([r[1] for r in rows]); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xscale("log"); ax.set_xlim(0.01, 3e4); ax.set_ylim(3.5, -0.75)
    ax.set_xticks([0.01, 0.1, 1, 10, 60, 300, 900, 3600])
    ax.set_xticklabels(["10 ms", "0.1 s", "1 s", "10 s", "1 min", "5 min", "15 min", "1 h"])
    ax.set_xlabel("Time after a disturbance (log scale)")
    ax.grid(axis="y", visible=False)
    ax.plot([45, 45], [0.79, 1.21], color=ACCENT, lw=1.6)        # PRAS full-output deadline, on the primary bar
    ax.text(45, 1.27, "45 s", color=ACCENT, fontsize=7, ha="center", va="top")
    return save(fig, "fig_09_04", CH)


# ---------------------------------------------------------------------------------------------
# Part C: voltage stability, reactive devices and load models
# ---------------------------------------------------------------------------------------------
C = dict(E=1.05, X=0.15)


def pv_curve(pf, lagging=True, E=C["E"], X=C["X"], n=400):
    """Load voltage V versus load P for a source E behind X feeding a load at constant power factor."""
    k = np.tan(np.arccos(pf)) * (1 if lagging else -1)
    # V^4 + (2QX - E^2) V^2 + X^2 (P^2 + Q^2) = 0, Q = kP
    b = lambda P: 2 * k * P * X - E ** 2
    disc = lambda P: b(P) ** 2 - 4 * X ** 2 * P ** 2 * (1 + k ** 2)
    pmax = brentq(disc, 1e-6, 50)
    P = np.linspace(0, pmax, n)
    dsc = np.clip(disc(P), 0, None)
    vu = np.sqrt((-b(P) + np.sqrt(dsc)) / 2)
    vl = np.sqrt(np.clip((-b(P) - np.sqrt(dsc)) / 2, 0, None))
    vcrit = np.sqrt(-b(pmax) / 2)
    return P, vu, vl, pmax, vcrit


def qv_curve(P, Qload, E=C["E"], X=C["X"]):
    """Reactive injection needed at the load bus to hold voltage V, for load P + jQload."""
    V = np.linspace(0.3, 1.2, 600)
    s = P * X / (E * V)
    ok = s < 1
    V, s = V[ok], s[ok]
    qr = (E * V * np.sqrt(1 - s ** 2) - V ** 2) / X     # reactive power arriving from the source
    return V, Qload - qr


def zip_power(V, z, i, p):
    return z * V ** 2 + i * V + p


def part_c():
    hdr("Part C  Voltage stability, reactive devices, and load models")
    print(f"Two-bus system: E = {C['E']} pu behind X = {C['X']} pu")
    noses = {}
    for pf, lag, lab in [(0.95, True, "0.95 lagging"), (1.0, True, "unity"), (0.95, False, "0.95 leading")]:
        P, vu, vl, pmax, vc = pv_curve(pf, lag)
        noses[lab] = (pmax, vc)
        print(f"  pf {lab:13s}: nose at P = {pmax:.3f} pu, critical voltage = {vc:.3f} pu")
    # operating point: 1.5 pu at 0.95 lagging
    P0 = 1.5; k = np.tan(np.arccos(0.95)); Q0 = k * P0
    P, vu, vl, pmax, vc = pv_curve(0.95, True)
    v_op = np.interp(P0, P, vu)
    print(f"  operating point P = {P0} pu at 0.95 lagging: V = {v_op:.3f} pu, loadability margin = "
          f"{pmax - P0:.3f} pu ({(pmax - P0) / P0 * 100:.0f}% of load)")
    V, Qinj = qv_curve(P0, Q0)
    j = np.argmin(Qinj)
    print(f"  Q-V curve at P = {P0}, Q = {Q0:.3f} pu: minimum injection {Qinj[j]:+.3f} pu at V = {V[j]:.3f} pu "
          f"-> reactive margin {-Qinj[j]:.3f} pu")
    P2 = 2.9; V2, Qinj2 = qv_curve(P2, k * P2); j2 = np.argmin(Qinj2)
    print(f"  Q-V curve at P = {P2}, Q = {k * P2:.3f} pu: minimum {Qinj2[j2]:+.3f} pu at V = {V2[j2]:.3f} pu "
          f"-> needs {Qinj2[j2]:.3f} pu of support to have any operating point")

    # Reactive devices
    print("Reactive devices:")
    print(f"  100 Mvar capacitor on a 10,000 MVA (short-circuit) bus: dV ~ {100 / 10000 * 100:.1f}%")
    for v in (0.95, 0.90):
        print(f"  at V = {v:.2f} pu: 100 Mvar capacitor gives {100 * v ** 2:.1f} Mvar; "
              f"100 Mvar STATCOM at current limit gives {100 * v:.1f} Mvar")

    # ZIP worked example
    zp, ip, pp = 0.4, 0.3, 0.3
    zq, iq, pq = 0.6, 0.2, 0.2
    Pn, Qn = 100.0, 40.0
    print("ZIP load: P0 = 100 MW, Q0 = 40 Mvar at 1.0 pu; P coefficients (0.4, 0.3, 0.3), Q coefficients (0.6, 0.2, 0.2)")
    for v in (1.0, 0.95, 0.90):
        Pz, Qz = Pn * zip_power(v, zp, ip, pp), Qn * zip_power(v, zq, iq, pq)
        print(f"  V = {v:.2f} pu: P = {Pz:.1f} MW, Q = {Qz:.1f} Mvar | constant impedance P = {Pn * v ** 2:.1f} MW | "
              f"constant power P = {Pn:.1f} MW")
    print(f"  dP/P per dV/V at 1.0 pu (CVR factor) = 2*Z + I = {2 * zp + ip:.2f}; "
          f"for Q = {2 * zq + iq:.2f}")
    # ZIP with frequency dependence: P * (1 + Pf * df), Pf = 1
    print(f"  with frequency factor 1 (pu P per pu f), a 0.2 Hz dip on 50 Hz cuts P by {Pn * 1 * 0.2 / 50:.1f} MW")

    # Where does a ZIP load settle on the weak system as demand grows? (load scaled by lambda)
    def settle(lam, model):
        def mismatch(v):
            if model == "P":
                p, q = lam * P0, lam * Q0
            elif model == "Z":
                p, q = lam * P0 * v ** 2, lam * Q0 * v ** 2
            else:
                p, q = lam * P0 * zip_power(v, zp, ip, pp), lam * Q0 * zip_power(v, zq, iq, pq)
            # network: V^4 + (2qX - E^2)V^2 + X^2(p^2+q^2) = 0 on the upper branch
            return v ** 4 + (2 * q * C["X"] - C["E"] ** 2) * v ** 2 + C["X"] ** 2 * (p ** 2 + q ** 2)
        vs = np.linspace(1.2, 0.2, 2000)
        g = np.array([mismatch(v) for v in vs])
        idx = np.where(np.sign(g[:-1]) != np.sign(g[1:]))[0]
        return vs[idx[0]] if idx.size else np.nan
    print("Load scaled up on the two-bus system (base 1.5 pu at 0.95 lagging, ZIP coefficients as above): voltage at the load")
    for lam in (1.0, 1.4, 1.8, 2.2):
        fmt = lambda v: "no solution (past the nose)" if np.isnan(v) else f"{v:.3f} pu"
        print(f"  x{lam:.1f}: constant P {fmt(settle(lam, 'P'))} | ZIP {fmt(settle(lam, 'ZIP'))} | "
              f"constant Z {fmt(settle(lam, 'Z'))}")

    # Figure 9.6: P-V and Q-V
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 3.0))
    for (pf, lag, lab), (c, ls) in zip([(0.95, True, "pf 0.95 lagging"), (1.0, True, "Unity pf"), (0.95, False, "pf 0.95 leading")],
                                       [(DARK, "-"), (MID, "--"), (GRAY1, ":")]):
        P, vu, vl, pmax, vc = pv_curve(pf, lag)
        a1.plot(np.r_[P, P[::-1]], np.r_[vu, vl[::-1]], color=c, ls=ls, label=lab)
        a1.plot(pmax, vc, "o", color=c, ms=3)
    a1.plot(P0, v_op, "s", color=ACCENT, ms=4)
    a1.annotate("Operating point", (P0, v_op), (0.25, 0.55), fontsize=7, color=ACCENT,
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.7))
    a1.annotate("Nose", (noses["0.95 lagging"][0], noses["0.95 lagging"][1]), (0.45, 0.33), fontsize=7,
                arrowprops=dict(arrowstyle="-", color=GRAY1, lw=0.7))
    a1.set_xlabel("Load P (pu)"); a1.set_ylabel("Load voltage V (pu)")
    a1.set_xlim(0, 5.4); a1.set_ylim(0, 1.25); a1.legend(loc="lower right", fontsize=6.5)
    a1.set_title("(a) P-V curves", loc="left")
    a2.plot(V, Qinj, color=DARK, ls="-", label=f"P = {P0} pu")
    a2.plot(V2, Qinj2, color=MID, ls="--", label=f"P = {P2} pu")
    a2.axhline(0, color=GRAY1, lw=0.8)
    a2.annotate(f"Margin {-Qinj[j]:.2f} pu", (V[j], Qinj[j]), (0.72, -1.35), fontsize=7, color=ACCENT,
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.7))
    a2.set_xlabel("Load voltage V (pu)"); a2.set_ylabel("Reactive support needed (pu)")
    a2.set_xlim(0.3, 1.2); a2.set_ylim(-1.5, 2.0); a2.legend(loc="upper center", fontsize=6.5)
    a2.set_title("(b) Q-V curves, pf 0.95 lagging", loc="left")
    save(fig, "fig_09_06", CH)


# ---------------------------------------------------------------------------------------------
# Part D: machine learning on stability data
# ---------------------------------------------------------------------------------------------
def part_d():
    hdr("Part D  Learning 'stable or unstable?' from simulated cases")
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    rng = np.random.default_rng(2026)

    def make(n, h_lo, h_hi):
        X, y, tries = [], [], 0
        while len(y) < n:
            tries += 1
            if tries > 50 * n:
                raise RuntimeError("no stable post-fault equilibrium in the sampled range")
            pm = rng.uniform(0.5, 0.85); h = rng.uniform(h_lo, h_hi); tc = rng.uniform(0.05, 0.45)
            r = eac(dict(A, Pm=pm, H=h))
            if np.isnan(r[4]):
                continue
            X.append([pm, h, tc]); y.append(int(tc < r[4]))
        return np.array(X), np.array(y)

    # spot check the analytic label against the time-domain simulation
    Xc, yc = make(40, 2.0, 8.0)
    sim = np.array([int(is_stable(tc, dict(A, Pm=pm, H=h))) for pm, h, tc in Xc])
    print(f"Analytic EAC labels agree with time-domain simulation on {np.mean(sim == yc) * 100:.0f}% of 40 spot checks")

    Xtr, ytr = make(3000, 2.0, 8.0)
    Xte, yte = make(1000, 2.0, 8.0)
    gb = GradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
    lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    print(f"Share stable in training data: {ytr.mean() * 100:.0f}%")
    fnr = lambda y, yhat: np.mean((yhat == 1) & (y == 0)) * 100     # unstable called stable, % of test set
    pg, pl = gb.predict(Xte), lr.predict(Xte)
    print(f"Interpolation (H in 2-8 s for train and test): gradient boosting {accuracy_score(yte, pg) * 100:.1f}% "
          f"(unstable called stable {fnr(yte, pg):.1f}%), logistic regression {accuracy_score(yte, pl) * 100:.1f}% "
          f"(unstable called stable {fnr(yte, pl):.1f}%)")
    # Extrapolation: train on heavy machines, test on light ones
    Xtr2, ytr2 = make(3000, 4.0, 8.0)
    Xte2, yte2 = make(1000, 1.5, 3.0)
    gb2 = GradientBoostingClassifier(random_state=0).fit(Xtr2, ytr2)
    pred = gb2.predict(Xte2)
    fn = np.mean((pred == 1) & (yte2 == 0)) * 100
    print(f"Extrapolation (train H 4-8 s, test H 1.5-3 s): accuracy {accuracy_score(yte2, pred) * 100:.1f}%, "
          f"unstable cases called stable {fn:.1f}% of test set")
    lr2 = LogisticRegression(max_iter=1000).fit(Xtr2, ytr2)
    pl2 = lr2.predict(Xte2)
    print(f"  logistic regression, same raw inputs and split: accuracy {accuracy_score(yte2, pl2) * 100:.1f}%, "
          f"unstable called stable {fnr(yte2, pl2):.1f}%")
    print(f"  baseline that always answers 'unstable': accuracy {(1 - yte2.mean()) * 100:.1f}% "
          f"(share unstable in this test set)")
    # Physics feature: clearing time divided by the analytic CCT scale sqrt(H)
    f = lambda X: np.c_[X[:, 0], X[:, 2] / np.sqrt(X[:, 1])]
    gb3 = GradientBoostingClassifier(random_state=0).fit(f(Xtr2), ytr2)
    p3 = gb3.predict(f(Xte2))
    print(f"Same split with a physics feature tc/sqrt(H): accuracy {accuracy_score(yte2, p3) * 100:.1f}% "
          f"(unstable called stable {fnr(yte2, p3):.1f}%)")


if __name__ == "__main__":
    fig_classification()
    part_a()
    part_b()
    fig_timeline()
    part_c()
    part_d()
    print("\nFigures written to images/ch09/")
