"""Chapter 12, Renewables and inverters: companion script.

Reproduces every worked number in the chapter and draws Figures 12.1 to 12.6.

    python companion/ch12_renewables.py            # print results and redraw the figures
    python companion/ch12_renewables.py --no-figs  # print results only

Tools: Python 3, NumPy, SciPy, Matplotlib. Data: synthetic only (stated inputs below);
regulatory values come from the sources listed in docs/research/ch12.md.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))

RHO = 1.225          # air density at sea level, 15 degC, kg/m^3
BETZ = 16 / 27       # Betz limit on the power coefficient
HOURS = 8760


# ------------------------------------------------------------------ Section 1: resource physics

def hydro_power_mw(q_m3s, head_m, eta):
    """P = rho_w * g * Q * H * eta, in MW."""
    return 1000 * 9.81 * q_m3s * head_m * eta / 1e6


def wind_power_in_stream_mw(v, rotor_d):
    area = np.pi * (rotor_d / 2) ** 2
    return 0.5 * RHO * area * v ** 3 / 1e6


ROTOR_D = 100.0      # m, example turbine
CP = 0.42            # power coefficient held constant below rated (a simplification)
RATED = 3.0          # MW


def power_curve(v, rated_mw=RATED, v_in=3.0, v_out=25.0, rotor_d=ROTOR_D, cp=CP):
    """Idealised power curve: Cp * (1/2) rho A v^3 between cut-in and rated, flat to cut-out."""
    v = np.asarray(v, dtype=float)
    p = np.minimum(cp * wind_power_in_stream_mw(v, rotor_d), rated_mw)
    return np.where((v >= v_in) & (v < v_out), p, 0.0)


def rated_speed(rated_mw=RATED, rotor_d=ROTOR_D, cp=CP):
    area = np.pi * (rotor_d / 2) ** 2
    return (rated_mw * 1e6 / (0.5 * RHO * area * cp)) ** (1 / 3)


def weibull_pdf(v, k, mean_speed):
    from math import gamma
    c = mean_speed / gamma(1 + 1 / k)
    return (k / c) * (v / c) ** (k - 1) * np.exp(-(v / c) ** k), c


def pv_dc_power_mw(p_stc_mw, irradiance, t_cell, gamma=-0.0047):
    """PVWatts v5 module model: P = P0 * G/1000 * (1 + gamma (Tcell - 25))."""
    return p_stc_mw * irradiance / 1000 * (1 + gamma * (t_cell - 25))


def section_resources():
    print("=== Worked example 12.1: wind power from wind speed ===")
    d, rated = ROTOR_D, RATED
    area = np.pi * (d / 2) ** 2
    for v in (6.0, 8.0, 10.0):
        pw = wind_power_in_stream_mw(v, d)
        print(f"  v={v:4.1f} m/s: power in the wind {pw:6.2f} MW; Betz max {BETZ*pw:5.2f} MW; "
              f"with Cp={CP} {CP*pw:5.2f} MW; power-curve {float(power_curve(v)):4.2f} MW")
    print(f"  rotor {d:.0f} m, swept area {area:,.0f} m^2; Betz limit {BETZ:.3f}; "
          f"rated speed {rated_speed():.1f} m/s")
    print(f"  10% more wind speed -> {1.1**3 - 1:.1%} more power; 10% less -> {1 - 0.9**3:.1%} less")

    v = np.linspace(0, 30, 3001)
    out = {}
    for mean in (6.5, 7.5, 8.5):
        pdf, c = weibull_pdf(np.maximum(v, 1e-9), 2.0, mean)
        cf = np.trapezoid(power_curve(v) * pdf, v) / rated
        out[mean] = cf
        print(f"  Weibull k=2, mean {mean} m/s (c={c:.2f}): capacity factor {cf:.1%}, "
              f"annual energy {cf*rated*HOURS:,.0f} MWh")
    pdf75, _ = weibull_pdf(np.maximum(v, 1e-9), 2.0, 7.5)
    print(f"  share of hours below cut-in (3 m/s) at mean 7.5: {np.trapezoid(pdf75[v < 3], v[v < 3]):.1%}; "
          f"at or above rated ({rated_speed():.1f} m/s): {np.trapezoid(pdf75[v >= rated_speed()], v[v >= rated_speed()]):.1%}")

    # Course-style capacity factor and availability (three 8-hour blocks, 3 MW turbine)
    blocks = [2.0, 0.5, 1.0]
    print(f"  three-block day (2, 0.5, 1 MW): capacity factor {sum(b*8 for b in blocks)/24/3:.1%}")

    print("=== Hydro and PV basics ===")
    print(f"  hydro Q=100 m3/s, H=100 m, eta=0.90: {hydro_power_mw(100, 100, 0.90):.1f} MW")
    for g, t in ((1000, 25), (1000, 55), (800, 45)):
        print(f"  PV 100 MWdc at G={g} W/m2, Tcell={t} C: {pv_dc_power_mw(100, g, t):.1f} MWdc")
    p_dc = pv_dc_power_mw(120, 1000, 45)
    print(f"  120 MWdc array, 100 MWac inverter, G=1000, Tcell=45: DC {p_dc:.1f} MW -> clipped to "
          f"{min(p_dc*0.96, 100):.1f} MWac")
    return v, pdf75, out


# ------------------------------------------------------------------ Section 2: variability, net load

def net_load_day():
    """Synthetic spring day: demand and a solar fleet (illustrative shapes, not measured data)."""
    h = np.arange(0, 24, 0.25)
    load = 30 + 6 * np.exp(-((h - 20) / 2.5) ** 2) + 3 * np.exp(-((h - 10) / 3.0) ** 2) \
        - 4 * np.exp(-((h - 4) / 2.5) ** 2)
    solar = np.clip(14 * np.cos((h - 12.5) / 6.5 * np.pi / 2) ** 2, 0, None) * ((h > 6) & (h < 19))
    net = load - solar
    ramp = np.diff(net) * 4                    # GW per hour
    i_up = int(np.argmax(ramp))
    # three-hour evening ramp
    j0 = int(np.where(np.isclose(h, 16.0))[0][0]); j1 = int(np.where(np.isclose(h, 19.0))[0][0])
    print("=== Synthetic net-load day (illustrative) ===")
    print(f"  peak load {load.max():.1f} GW at {h[load.argmax()]:.2f} h; peak solar {solar.max():.1f} GW")
    print(f"  net-load minimum {net.min():.1f} GW at {h[net.argmin()]:.2f} h; maximum {net.max():.1f} GW")
    print(f"  steepest net-load ramp {ramp.max():.1f} GW/h at {h[i_up]:.2f} h; "
          f"16:00-19:00 rise {net[j1]-net[j0]:.1f} GW")
    return h, load, solar, net


# ------------------------------------------------------------------ Section 3: reserves from forecast error

def reserve_example(seed=12):
    """Hour-ahead forecast errors for a 2,000 MW wind fleet, a 3,000 MW solar fleet and 20 GW load."""
    rng = np.random.default_rng(seed)
    n = 8760
    sig_w, sig_s, sig_l = 0.06 * 2000, 0.04 * 3000, 0.015 * 20000      # MW, assumed
    # Wind errors: Student-t with 4 degrees of freedom, scaled to sigma (heavy tails)
    df = 4
    e_w = stats.t.rvs(df, size=n, random_state=rng) * sig_w / np.sqrt(df / (df - 2))
    e_s = rng.normal(0, sig_s, n)
    e_l = rng.normal(0, sig_l, n)
    z = stats.norm.ppf(0.99)
    print("=== Worked example 12.2: reserve requirement from forecast error ===")
    print(f"  sigmas (MW): wind {sig_w:.0f}, solar {sig_s:.0f}, load {sig_l:.0f}; z(99%)={z:.3f}")
    r_sep = z * (sig_w + sig_s + sig_l)
    sig_tot = np.sqrt(sig_w ** 2 + sig_s ** 2 + sig_l ** 2)
    r_comb = z * sig_tot
    print(f"  sum of separate 99% reserves: {r_sep:.0f} MW")
    print(f"  combined sigma {sig_tot:.0f} MW -> 99% reserve {r_comb:.0f} MW "
          f"({1 - r_comb / r_sep:.0%} less)")
    tot = e_w + e_s + e_l
    emp = np.quantile(tot, 0.99)
    print(f"  empirical 99th percentile of simulated total error: {emp:.0f} MW")
    gauss_w = z * sig_w
    emp_w = np.quantile(e_w, 0.99)
    emp_w999 = np.quantile(e_w, 0.999); gauss_w999 = stats.norm.ppf(0.999) * sig_w
    print(f"  wind alone: Gaussian 99% {gauss_w:.0f} MW vs simulated {emp_w:.0f} MW; "
          f"99.9%: Gaussian {gauss_w999:.0f} vs simulated {emp_w999:.0f} MW")
    short = np.mean(e_w > gauss_w999)
    print(f"  hours the Gaussian 99.9% wind reserve is exceeded: {short*n:.0f} of {n} "
          f"({short:.2%}, design 0.10%)")
    return e_w, sig_w, gauss_w999, emp_w999


# ------------------------------------------------------------------ Section 4: stochastic UC toy

UNITS = {  # name: (Pmin MW, Pmax MW, marginal cost $/MWh, fixed cost $ per hour online)
    "G1": (20, 80, 10.0, 800.0),
    "G2": (10, 50, 30.0, 100.0),
}
VOLL = 1000.0        # $/MWh of unserved energy
SCEN = [(60, 0.25), (80, 0.50), (100, 0.25)]   # (net load MW, probability)


def dispatch(on, net_load):
    """Merit-order dispatch of committed units; curtail renewables if net load < sum Pmin."""
    units = sorted((UNITS[u] for u in on), key=lambda x: x[2])
    pmin = sum(u[0] for u in units)
    pmax = sum(u[1] for u in units)
    cost = sum(u[3] for u in units)
    curtail = max(pmin - net_load, 0.0)
    shed = max(net_load - pmax, 0.0)
    served = min(max(net_load, pmin), pmax)
    p = [u[0] for u in units]
    rem = served - pmin
    for i, u in enumerate(units):
        add = min(rem, u[1] - u[0]); p[i] += add; rem -= add
    cost += sum(pi * u[2] for pi, u in zip(p, units)) + VOLL * shed
    return cost, shed, curtail


def stochastic_uc():
    print("=== Worked example 12.3: deterministic vs stochastic UC (one hour) ===")
    rows = []
    for k in range(0, 3):
        for on in itertools.combinations(UNITS, k):
            res = [dispatch(on, d) for d, _ in SCEN]
            exp_cost = sum(r[0] * p for r, (_, p) in zip(res, SCEN))
            det_cost = dispatch(on, 80)[0]
            rows.append((on, det_cost, exp_cost, res))
            name = "+".join(on) if on else "none"
            detail = "; ".join(f"{d} MW: ${r[0]:,.0f}, shed {r[1]:.0f}, curtail {r[2]:.0f}"
                               for r, (d, _) in zip(res, SCEN))
            print(f"  {name:6s} cost at forecast 80 MW ${det_cost:,.0f}; expected ${exp_cost:,.0f} | {detail}")
    det = min(rows, key=lambda r: r[1])
    sto = min(rows, key=lambda r: r[2])
    print(f"  deterministic choice: {'+'.join(det[0])} (expected cost when scenarios occur ${det[2]:,.0f})")
    print(f"  stochastic choice:    {'+'.join(sto[0])} (expected cost ${sto[2]:,.0f})")
    print(f"  value of the stochastic solution: ${det[2] - sto[2]:,.0f} per hour")
    return rows


# ------------------------------------------------------------------ Section 5: low inertia

def rocof():
    print("=== Low-inertia illustration ===")
    f0, dp = 50.0, 1000.0           # Hz, MW lost
    for ek in (250_000.0, 125_000.0):   # MW*s of stored kinetic energy (assumed)
        print(f"  Ek={ek/1000:.0f} GW*s, loss {dp:.0f} MW -> initial RoCoF {dp*f0/(2*ek):.2f} Hz/s")


# ------------------------------------------------------------------ Figures

def figures(v, pdf75, h, load, solar, net, e_w, sig_w, g999, e999):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from bookstyle import apply, save, FULL, DARK, ACCENT, MID, GRAY1, GRAY2, FILL
    apply()

    # 12.1 power curve + Weibull
    fig, ax = plt.subplots(figsize=FULL)
    ax.plot(v, power_curve(v), color=DARK, lw=1.8, label="Power curve, 3 MW turbine")
    ax.set_xlabel("Hub-height wind speed (m/s)"); ax.set_ylabel("Output (MW)")
    ax.set_xlim(0, 28); ax.set_ylim(0, 3.6)
    vr = rated_speed()
    for x, lab in ((3, "cut-in 3 m/s"), (vr, f"rated {vr:.1f} m/s"), (25, "cut-out 25 m/s")):
        ax.axvline(x, color=GRAY2, lw=0.8, ls="--")
        if x > 20:
            ax.text(x - 0.3, 3.35, lab, fontsize=7, color=GRAY1, ha="right")
        else:
            ax.text(x + 0.3, 3.35, lab, fontsize=7, color=GRAY1)
    ax.text(5.0, 1.6, "cubic region\n" + r"$P \propto v^3$", fontsize=7.5, color=DARK)
    ax2 = ax.twinx()
    ax2.fill_between(v, pdf75, color=MID, alpha=0.18, lw=0)
    ax2.plot(v, pdf75, color=MID, ls="--", lw=1.0, label="Weibull k = 2, mean 7.5 m/s")
    ax2.set_ylabel("Probability density (per m/s)"); ax2.set_ylim(0, 0.16); ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center", bbox_to_anchor=(0.66, 0.62))
    save(fig, "fig_12_01", chapter=12)

    # 12.2 net load day
    fig, ax = plt.subplots(figsize=FULL)
    ax.plot(h, load, color=GRAY1, lw=1.2, label="Demand")
    ax.fill_between(h, net, load, color=GRAY2, alpha=0.45, lw=0, label="Solar output")
    ax.plot(h, net, color=DARK, lw=1.8, ls="-", label="Net load = demand − solar")
    j0, j1 = np.searchsorted(h, 16.0), np.searchsorted(h, 19.0)
    ax.annotate("", xy=(19, net[j1]), xytext=(16, net[j0]),
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.4))
    ax.text(17.9, (net[j0] + net[j1]) / 2 - 1.5, f"+{net[j1]-net[j0]:.1f} GW in 3 h",
            color=ACCENT, fontsize=8)
    ax.text(10.6, net.min() - 2.2, "midday trough", fontsize=7.5, color=DARK)
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3)); ax.set_ylim(10, 42)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Power (GW)")
    ax.legend(loc="lower left")
    save(fig, "fig_12_02", chapter=12)

    # 12.3 forecast error histogram and reserve levels
    fig, ax = plt.subplots(figsize=FULL)
    bins = np.linspace(-700, 700, 141)
    ax.hist(e_w, bins=bins, density=True, color=MID, alpha=0.45, label="Simulated wind forecast error")
    xs = np.linspace(-700, 700, 600)
    ax.plot(xs, stats.norm.pdf(xs, 0, sig_w), color=DARK, lw=1.4, label=f"Normal fit, σ = {sig_w:.0f} MW")
    ax.axvline(g999, color=DARK, ls="--", lw=1.0)
    ax.axvline(e999, color=ACCENT, lw=1.4)
    ax.text(g999 - 5, 0.0029, f"Normal 99.9%\n{g999:.0f} MW", ha="right", fontsize=7, color=DARK)
    ax.text(e999 + 8, 0.0029, f"Simulated 99.9%\n{e999:.0f} MW", ha="left", fontsize=7, color=ACCENT)
    ax.set_yscale("log"); ax.set_ylim(1e-6, 1e-2); ax.set_xlim(-700, 700)
    ax.set_xlabel("Forecast error, forecast minus actual (MW)"); ax.set_ylabel("Density (log scale)")
    ax.legend(loc="upper left")
    save(fig, "fig_12_03", chapter=12)

    # 12.4 GFL vs GFM schematic
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.9))
    for ax in axs:
        ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")

    def box(ax, x, y, w, hgt, text, color=DARK, fill=FILL, fs=7.5):
        ax.add_patch(FancyBboxPatch((x, y), w, hgt, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=fill, ec=color, lw=1.0))
        ax.text(x + w / 2, y + hgt / 2, text, ha="center", va="center", fontsize=fs, color=color)

    def arrow(ax, x0, y0, x1, y1, color=GRAY1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=color, lw=1.2))

    a = axs[0]
    a.text(5, 5.6, "Grid-following (current source)", ha="center", fontsize=9, color=DARK, weight="bold")
    box(a, 0.3, 2.6, 2.6, 1.3, "Current\ncontroller\nsets P, Q")
    box(a, 3.7, 2.6, 2.3, 1.3, "Inverter")
    box(a, 7.0, 2.6, 2.7, 1.3, "Grid voltage\n(must exist)")
    box(a, 3.4, 0.3, 2.9, 1.2, "PLL measures\ngrid angle", color=ACCENT)
    arrow(a, 2.9, 3.25, 3.7, 3.25); arrow(a, 6.0, 3.25, 7.0, 3.25)
    arrow(a, 8.3, 2.6, 6.3, 0.9, ACCENT); arrow(a, 3.4, 0.9, 1.6, 2.6, ACCENT)
    a.text(5, 4.5, "Injects current in step with a\nvoltage someone else sets", ha="center", fontsize=7, color=GRAY1)

    a = axs[1]
    a.text(5, 5.6, "Grid-forming (voltage source)", ha="center", fontsize=9, color=DARK, weight="bold")
    box(a, 0.3, 2.6, 2.6, 1.3, "Sets own\nvoltage " + r"$E\angle\theta$")
    box(a, 3.6, 2.6, 2.6, 1.3, "Impedance\nbehind\nsource", fs=7.0)
    box(a, 7.0, 2.6, 2.8, 1.3, "Grid\n(weak or\nabsent)", fs=7.0)
    box(a, 3.0, 0.2, 3.8, 1.3, "P–f and Q–V droop,\nor virtual inertia", color=DARK, fs=7.0)
    arrow(a, 2.9, 3.25, 3.6, 3.25); arrow(a, 6.2, 3.25, 7.0, 3.25)
    arrow(a, 8.3, 2.6, 6.8, 0.9); arrow(a, 3.0, 0.9, 1.6, 2.6)
    a.text(5, 4.5, "Holds its voltage phasor; current\nflows to whatever the grid needs", ha="center", fontsize=7, color=GRAY1)
    save(fig, "fig_12_04", chapter=12)

    # 12.5 India HVRT envelope (CEA connectivity amendment 2019, cl. 20.2(f))
    fig, ax = plt.subplots(figsize=FULL)
    t = [0.0, 0.2, 0.2, 2.0, 2.0, 4.0]
    vv = [1.30, 1.30, 1.20, 1.20, 1.10, 1.10]
    ax.step([0, 0.2, 2.0, 4.0], [1.30, 1.20, 1.10, 1.10], where="post", color=DARK, lw=1.8)
    ax.fill_between([0, 0.2], 1.0, 1.30, color=MID, alpha=0.15, lw=0)
    ax.fill_between([0.2, 2.0], 1.0, 1.20, color=MID, alpha=0.15, lw=0)
    ax.fill_between([2.0, 4.0], 1.0, 1.10, color=MID, alpha=0.15, lw=0)
    ax.fill_between([0, 4.0], 1.30, 1.40, color=ACCENT, alpha=0.10, lw=0)
    ax.text(2.0, 1.355, "Above 1.30 pu: plant may trip instantly", ha="center", fontsize=7.5, color=ACCENT)
    ax.annotate("1.20–1.30 pu: stay 0.2 s", xy=(0.12, 1.25), xytext=(0.45, 1.262), fontsize=7,
                color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.8))
    ax.text(1.1, 1.15, "1.10–1.20 pu: stay 2 s", ha="center", fontsize=7, color=DARK)
    ax.text(3.0, 1.06, "Below 1.10 pu: continuous", ha="center", fontsize=7, color=DARK)
    ax.text(1.1, 1.04, "Must ride through (shaded)", ha="center", fontsize=7.5, color=DARK)
    ax.text(3.0, 1.25, "May trip after\nthe time limit", ha="center", fontsize=7.5, color=GRAY1)
    ax.set_xlim(0, 4.0); ax.set_ylim(1.0, 1.40)
    ax.set_xlabel("Time after the voltage rise (s)"); ax.set_ylabel("Voltage at interconnection (pu)")
    save(fig, "fig_12_05", chapter=12)

    # 12.6 Iberian blackout timeline (12:32:00 to 12:33:24 CEST, final-minute detail)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ev = [(0.0, "12:32:00  Voltages start to rise; ~208 MW\ndistributed wind/solar lost, ~500 MW\nlarge renewables reduce output"),
          (57.0, "12:32:57  400/220 kV transformer\nnear Granada trips (355 MW)"),
          (76.5, "12:33:16  ~725 MW lost at two\nsubstations near Badajoz"),
          (78.0, "12:33:17–18  ~930 MW wind\nand solar disconnect"),
          (79.0, "12:33:19  Iberia loses synchronism\nwith Europe"),
          (84.0, "12:33:24  last link to France\n(HVDC) opens; collapse")]
    ax.hlines(0, -3, 88, color=GRAY1, lw=1.0)
    ys = [1.25, -0.9, 1.0, -1.75, 1.9, -2.6]
    for (x, lab), y in zip(ev, ys):
        col = ACCENT if x >= 84 else DARK
        ax.plot([x, x], [0, y * 0.6], color=GRAY2, lw=0.8, ls="-")
        ax.plot(x, 0, "o", color=col, ms=4)
        ha = "left" if x < 60 else "right"
        ax.text(x + (0.8 if ha == "left" else -0.8) * 0 , y, lab, fontsize=6.6, color=col,
                ha=("left" if x < 50 else "right"), va="center")
    ax.set_xlim(-4, 92); ax.set_ylim(-3.2, 2.6)
    ax.set_yticks([]); ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Seconds after 12:32:00 CEST, 28 April 2025")
    save(fig, "fig_12_06", chapter=12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figs", action="store_true")
    args = ap.parse_args()
    v, pdf75, _ = section_resources()
    h, load, solar, net = net_load_day()
    e_w, sig_w, g999, e999 = reserve_example()
    stochastic_uc()
    rocof()
    if not args.no_figs:
        figures(v, pdf75, h, load, solar, net, e_w, sig_w, g999, e999)
        print("figures written to images/ch12/")


if __name__ == "__main__":
    main()
