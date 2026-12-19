"""Chapter 1, The power grid: every number in the chapter, reproduced.

Run from the repository root:

    python companion/ch01_grid_basics.py             # print all sections
    python companion/ch01_grid_basics.py --figures   # also redraw Figures 1.3, 1.5 and 1.6

Sections
  1  Three-phase power and power factor (the factory worked example)
  2  Why transmission voltage is high (Table 1.2 and Figure 1.3)
  3  The July 2012 grid disturbances, in numbers (Table 1.1)
  4  India's installed capacity mix on 31 December 2025 (Figure 1.5)
  5  Scale comparison: India, the United States and Europe (Table 1.5)
  6  The IEEE 24-bus Reliability Test System (Figure 1.6), via pandapower

Tools: Python 3.10+, NumPy, pandas, Matplotlib; pandapower for section 6.
Data: public figures typed in below, each with its source (see docs/research/ch01.md).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SQRT3 = math.sqrt(3)


def book_style():
    """Book style (build/figures/bookstyle.py), with DejaVu Sans at normal weight (Source Sans 3 renders too thin here)."""
    import matplotlib as mpl
    sys.path.insert(0, str(REPO / "build" / "figures"))
    import bookstyle
    bookstyle.apply()
    mpl.rcParams["font.family"] = "DejaVu Sans"
    mpl.rcParams["font.weight"] = "normal"
    return bookstyle


def banner(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


# ---------------------------------------------------------------- Section 1
def three_phase(p_mw, pf, v_kv):
    """Return S (MVA), Q (Mvar) and line current (A) for a balanced three-phase load."""
    s = p_mw / pf
    q = math.sqrt(max(s**2 - p_mw**2, 0.0))
    i = s * 1e6 / (SQRT3 * v_kv * 1e3)
    return s, q, i


def section1():
    banner("1  Three-phase power: factory of 2 MW at 0.8 power factor on 11 kV")
    s, q, i = three_phase(2.0, 0.8, 11.0)
    print(f"S = {s:.2f} MVA, Q = {q:.2f} Mvar, I = {i:.1f} A")
    s2, q2, i2 = three_phase(2.0, 0.95, 11.0)
    print(f"At pf 0.95: S = {s2:.3f} MVA, Q = {q2:.3f} Mvar, I = {i2:.1f} A")
    print(f"Capacitor needed to go from 0.8 to 0.95: {q - q2:.3f} Mvar")
    print("pf sweep, 0.8 to 1.0:")
    for pf in (0.80, 0.85, 0.90, 0.95, 1.00):
        print(f"  pf {pf:.2f}: I = {three_phase(2.0, pf, 11.0)[2]:.1f} A")


# ---------------------------------------------------------------- Section 2
def line_loss(p_mw, v_kv, r_ohm):
    """Current (A) and three-phase I^2 R loss (MW) for P sent at unity power factor."""
    i = p_mw * 1e6 / (SQRT3 * v_kv * 1e3)
    loss = 3 * i**2 * r_ohm / 1e6
    return i, loss


def section2(figures=False):
    banner("2  Transmission loss: 300 MW over 10 ohm per phase, unity power factor")
    rows = []
    for v in (132, 220, 400, 765):
        i, loss = line_loss(300, v, 10)
        rows.append((v, round(i), round(loss, 2), round(100 * loss / 300, 2)))
    df = pd.DataFrame(rows, columns=["kV", "current A", "loss MW", "loss %"])
    print(df.to_string(index=False))
    l132, l400 = line_loss(300, 132, 10)[1], line_loss(300, 400, 10)[1]
    print(f"Ratio of losses 132 kV / 400 kV = {l132 / l400:.2f} (voltage ratio squared = {(400 / 132) ** 2:.2f})")
    # loss fraction = P R / V^2  ->  V for 1% loss
    v1 = math.sqrt(300e6 * 10 / 0.01) / 1e3
    print(f"Voltage at which loss falls to 1% of 300 MW: {v1:.0f} kV")
    if figures:
        fig_loss_curve()


def fig_loss_curve():
    import matplotlib.pyplot as plt
    bs = book_style()
    save, COLORS = bs.save, bs.COLORS
    v = np.linspace(66, 800, 400)
    frac = 100 * 300e6 * 10 / (v * 1e3) ** 2
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(v, frac, color=COLORS["dark"])
    ax.set_yscale("log")
    ax.set_xlim(60, 800)
    ax.set_ylim(0.3, 100)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xticks([66, 132, 220, 400, 765])
    ax.set_xlabel("Line-to-line transmission voltage (kV)")
    ax.set_ylabel("Loss as share of 300 MW sent (%)")
    for kv in (132, 220, 400, 765):
        f = 100 * 300e6 * 10 / (kv * 1e3) ** 2
        ax.plot(kv, f, "o", color=COLORS["dark"], ms=4)
        ax.annotate(f"{f:.1f}%", (kv, f), textcoords="offset points", xytext=(6, 5), fontsize=7)
    ax.axhline(1.0, color=COLORS["accent"], lw=1.0, ls="--")
    ax.text(790, 1.08, "1% loss at about 548 kV", color=COLORS["accent"], fontsize=7, ha="right", va="bottom")
    save(fig, "fig_01_03", chapter=1)


# ---------------------------------------------------------------- Section 3
def section3():
    banner("3  Grid disturbances of 30 and 31 July 2012 (CAG Report No. 18 of 2014; CERC RoP 221/MP/2012)")
    load_30, load_31 = 36_000, 48_000              # MW of load affected
    ens_30, ens_31 = 390.0, 366.80                 # million units (GWh) of energy not served
    avg_day = 2400.0                               # MU produced on an average day (POSOCO reply to CAG)
    print(f"Load affected: {load_30:,} MW on 30 July, {load_31:,} MW on 31 July")
    print(f"Energy not served: {ens_30 + ens_31:.1f} MU over two days = {100 * (ens_30 + ens_31) / avg_day:.1f}% of an average day's {avg_day:.0f} MU")
    ttc_before, ttc_after = 2400, 2000
    print(f"West-to-North transfer capability cut from {ttc_before} to {ttc_after} MW ({100 * (ttc_before - ttc_after) / ttc_before:.1f}% less)")
    planned = 10_000                               # MW: 4,000 flat under-frequency + 6,000 df/dt load shedding
    for day, share in (("30 July", 0.16), ("31 July", 0.13)):
        print(f"Automatic load-shedding relief on {day}: {share:.0%} of {planned:,} MW = {share * planned:,.0f} MW")
    print("Black start: Chamera unit II synchronized at 10:17, 7 h 44 min after the 02:33 collapse")
    t = (10 * 60 + 17) - (2 * 60 + 33)
    print(f"  check: {t // 60} h {t % 60} min")
    print("Frequency band then: 49.5-50.2 Hz, tightened to 49.7-50.2 Hz; IEGC 2023 band: 49.90-50.05 Hz")
    print(f"  widths: {50.2 - 49.5:.2f} Hz -> {50.2 - 49.7:.2f} Hz -> {50.05 - 49.90:.2f} Hz")


# ---------------------------------------------------------------- Section 4
# CEA, "All India installed capacity (in MW) of power stations as on 31/12/2025" (npp.gov.in),
# matching PIB, Ministry of Power, 5 Feb 2026 (PRID=2223720).
CAPACITY_MW = {
    "Coal": 219610.01, "Lignite": 6620.00, "Gas": 20122.41, "Diesel": 589.20,
    "Nuclear": 8780.00, "Hydro (incl. pumped storage)": 50914.66,
    "Solar": 135809.95, "Wind": 54510.93, "Bio-power and waste": 10757.31 + 856.62,
    "Small hydro": 5158.61,
}
FOSSIL = ("Coal", "Lignite", "Gas", "Diesel")


def section4(figures=False):
    banner("4  India installed capacity on 31 December 2025 (CEA / PIB)")
    s = pd.Series(CAPACITY_MW)
    total = s.sum()
    share = 100 * s / total
    print(pd.DataFrame({"MW": s.round(0), "share %": share.round(1)}).sort_values("MW", ascending=False).to_string())
    nonfossil = s.drop(list(FOSSIL)).sum()
    print(f"Total {total:,.0f} MW; non-fossil {nonfossil:,.0f} MW = {100 * nonfossil / total:.2f}%")
    print(f"Solar + wind = {s['Solar'] + s['Wind']:,.0f} MW = {100 * (s['Solar'] + s['Wind']) / total:.1f}%")
    peak, solar_at_peak = 256_117, 56_204          # MW, 25 April 2026 15:38 (PIB, 28 Apr 2026)
    print(f"Peak 256,117 MW is {100 * peak / total:.1f}% of end-2025 installed capacity")
    print(f"Solar at peak {solar_at_peak:,} MW = {100 * solar_at_peak / peak:.1f}% of demand met; PIB reports 21.5% of "
          f"generation at the peak, which implies about {solar_at_peak / 0.215 / 1000:.1f} GW generated")
    print(f"Solar at peak / installed solar = {100 * solar_at_peak / s['Solar']:.0f}%")
    if figures:
        fig_capacity_mix(s)


def fig_capacity_mix(s):
    import matplotlib.pyplot as plt
    bs = book_style()
    save, COLORS = bs.save, bs.COLORS
    s = s.sort_values()
    total = s.sum()
    colors = [COLORS["gray1"] if k in FOSSIL else COLORS["dark"] for k in s.index]
    colors[list(s.index).index("Solar")] = COLORS["accent"]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.barh(s.index, s.values / 1000, color=colors, height=0.65)
    for y, v in enumerate(s.values):
        ax.text(v / 1000 + 2, y, f"{v / 1000:,.1f} GW ({100 * v / total:.1f}%)", va="center", fontsize=7)
    ax.set_xlim(0, 270)
    ax.set_xlabel("Installed capacity (GW)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLORS["gray1"], label="Fossil (48.1%)"),
                       Patch(color=COLORS["dark"], label="Non-fossil (51.9%)")],
              loc="lower right", fontsize=7)
    save(fig, "fig_01_05", chapter=1)


# ---------------------------------------------------------------- Section 5
def section5():
    banner("5  Scale comparison (sources in docs/research/ch01.md)")
    india_gw, us_gw = 513.73, 1280.799
    print(f"India installed 31 Dec 2025: {india_gw} GW; US utility-scale net summer, end-2025: {us_gw:.1f} GW")
    print(f"US / India capacity ratio: {us_gw / india_gw:.2f}")
    print(f"US 2025 generation 4,429 TWh (utility-scale) + 93.15 TWh small-scale solar = {4429 + 93.15:,.0f} TWh")
    print(f"US average capacity factor 2025: 4,429 TWh / ({us_gw:.1f} GW x 8,760 h) = {4429e3 / (us_gw * 8760):.1%}")
    print("Market intervals: India 15 min (96 blocks a day); ERCOT SCED every 5 min (288 a day); "
          "EU day-ahead 15 min since delivery day 1 Oct 2025 (96 a day)")
    print(f"  blocks per day: {24 * 60 // 15} and {24 * 60 // 5}")


# ---------------------------------------------------------------- Section 6
def section6(figures=False):
    banner("6  IEEE 24-bus Reliability Test System (pandapower case24_ieee_rts)")
    try:
        import pandapower.networks as pn
        import pandapower as pp
    except ImportError:
        print("pandapower not installed: pip install pandapower")
        return
    import warnings
    warnings.filterwarnings("ignore")
    net = pn.case24_ieee_rts()
    units = pd.concat([net.gen[["bus", "max_p_mw"]], net.sgen[["bus", "max_p_mw"]], net.ext_grid[["bus", "max_p_mw"]]])
    print(f"Buses: {len(net.bus)} ({(net.bus.vn_kv == 230).sum()} at 230 kV, {(net.bus.vn_kv == 138).sum()} at 138 kV)")
    print(f"Branches: {len(net.line)} lines + {len(net.trafo)} transformers = {len(net.line) + len(net.trafo)}")
    gen_units = (units.max_p_mw > 0).sum()
    print(f"Generating units: {gen_units} (+ {(units.max_p_mw == 0).sum()} synchronous condenser), "
          f"total {units.max_p_mw.sum():,.0f} MW")
    print(f"Peak load: {net.load.p_mw.sum():,.0f} MW, {net.load.q_mvar.sum():,.0f} Mvar; "
          f"reserve margin {100 * (units.max_p_mw.sum() / net.load.p_mw.sum() - 1):.1f}%")
    print(f"Buses with load: {net.load.bus.nunique()}; buses with generation: {units[units.max_p_mw > 0].bus.nunique()}")
    pp.runpp(net)
    loss = net.res_line.pl_mw.sum() + net.res_trafo.pl_mw.sum()
    print(f"AC power flow at peak: losses {loss:.1f} MW = {100 * loss / net.load.p_mw.sum():.2f}% of load")
    if figures:
        fig_rts(net)


# Hand layout of the RTS one-line diagram (bus numbers 1-24 as in the 1979 and 1996 papers).
RTS_XY = {
    18: (1.0, 10.0), 21: (3.6, 10.0), 22: (6.4, 10.0),
    17: (0.8, 8.6), 16: (3.0, 8.0), 19: (5.0, 8.0), 20: (6.8, 8.0), 23: (8.6, 7.2),
    15: (0.6, 7.0), 14: (3.0, 6.4), 24: (0.0, 5.0),
    11: (3.2, 4.9), 12: (5.6, 4.9), 13: (7.6, 5.8),
    3: (0.0, 3.4), 9: (2.2, 3.4), 10: (5.0, 3.4),
    4: (1.0, 2.0), 5: (3.0, 1.9), 8: (5.6, 1.9), 6: (7.6, 1.6),
    1: (0.4, 0.2), 2: (3.0, 0.2), 7: (5.8, 0.2),
}


def fig_rts(net):
    import matplotlib.pyplot as plt
    bs = book_style()
    save, COLORS = bs.save, bs.COLORS
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    ax.set_axis_off()
    branches = [(f + 1, t + 1, "line") for f, t in zip(net.line.from_bus, net.line.to_bus)]
    branches += [(h + 1, l + 1, "trafo") for h, l in zip(net.trafo.hv_bus, net.trafo.lv_bus)]
    seen = {}
    for a, b, kind in branches:
        key = tuple(sorted((a, b)))
        seen[key] = seen.get(key, 0) + 1
        (x1, y1), (x2, y2) = RTS_XY[a], RTS_XY[b]
        n = seen[key] - 1
        d = math.hypot(x2 - x1, y2 - y1)
        ox, oy = (-(y2 - y1) / d * 0.12 * n, (x2 - x1) / d * 0.12 * n)
        ax.plot([x1 + ox, x2 + ox], [y1 + oy, y2 + oy],
                color=COLORS["accent"] if kind == "trafo" else COLORS["gray1"],
                lw=1.6 if kind == "trafo" else 0.9, ls="-", zorder=1)
    units = pd.concat([net.gen[["bus", "max_p_mw"]], net.sgen[["bus", "max_p_mw"]], net.ext_grid[["bus", "max_p_mw"]]])
    gen_buses = set(units[units.max_p_mw > 0].bus + 1)
    load_buses = set(net.load.bus + 1)
    for b, (x, y) in RTS_XY.items():
        kv = net.bus.vn_kv.iloc[b - 1]
        face = COLORS["dark"] if kv == 230 else COLORS["mid"]
        ax.scatter(x, y, s=150, color=face, zorder=3, edgecolor="white", linewidth=0.6,
                   marker="s" if b in gen_buses else "o")
        ax.text(x, y, str(b), color="white", fontsize=6.5, ha="center", va="center", zorder=4, fontweight="bold")
        if b in load_buses:
            ax.annotate("", xy=(x + 0.18, y - 0.42), xytext=(x + 0.18, y - 0.12),
                        arrowprops=dict(arrowstyle="-|>", color=COLORS["dark"], lw=0.7), zorder=2)
    ax.axhline(4.15, color=COLORS["gray2"], lw=0.8, ls="--", xmin=0.02, xmax=0.98)
    ax.text(9.1, 4.35, "230 kV", fontsize=7.5, ha="right", color=COLORS["dark"])
    ax.text(9.1, 3.85, "138 kV", fontsize=7.5, ha="right", va="top", color=COLORS["mid"])
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="s", ls="", color=COLORS["dark"], ms=7, label="Bus with generation"),
        Line2D([], [], marker="o", ls="", color=COLORS["dark"], ms=7, label="Bus without generation"),
        Line2D([], [], color=COLORS["gray1"], lw=0.9, label="Line"),
        Line2D([], [], color=COLORS["accent"], lw=1.6, label="Transformer 230/138 kV"),
        Line2D([], [], marker=r"$\downarrow$", ls="", color=COLORS["dark"], ms=7, label="Load"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=7, frameon=False)
    ax.set_xlim(-0.5, 9.2)
    ax.set_ylim(-0.6, 10.5)
    save(fig, "fig_01_06", chapter=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", action="store_true", help="redraw Figures 1.3, 1.5 and 1.6")
    a = ap.parse_args()
    section1()
    section2(a.figures)
    section3()
    section4(a.figures)
    section5()
    section6(a.figures)


if __name__ == "__main__":
    main()
