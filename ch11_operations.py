"""Chapter 11, Running the grid: companion script.

Reproduces every worked number and figure in the chapter (Figures 11.1 to 11.6):

  1. The day-ahead clock of IEGC 2023 (Reg. 31, 46, 49) and the schedule-revision rule
     (Reg. 49(4)(c)): in which time block a revision takes effect, and the shorter
     timeline in CERC's draft Second Amendment (21 September 2026).
  2. Deviation charges for a general seller under the CERC DSM Regulations 2024,
     Reg. 8(1), for an eight-block (two-hour) example.
  3. Area control error (ACE) and secondary control (AGC) in a synthetic two-area grid
     after a 1,000 MW unit trip, using the IEGC 2023 ACE formula (Reg. 30(11)(d)).
  4. Outage coordination on the IEEE 24-bus Reliability Test System (pandapower):
     the highest system load at which a planned line outage still passes N-1.
  5. Historian sizing arithmetic for the design targets reported for India's
     indigenous SCADA/EMS Expression of Interest (press reports, October 2026).

Run:   python3 companion/ch11_operations.py            (all sections, about 5 minutes)
       python3 companion/ch11_operations.py --no-n1    (skip the pandapower N-1 sweep; runs in seconds)

Needs numpy, matplotlib, and pandapower (section 4 only). The network data is the
IEEE 24-bus RTS shipped with pandapower (pandapower.networks.case24_ieee_rts).
Every unit, price and network parameter in sections 2 and 3 is synthetic and labeled so;
the regulatory rules are coded from the CERC documents cited in the chapter.
"""
import argparse
import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))
from bookstyle import apply, save, DARK, ACCENT, MID, GRAY1, GRAY2, FILL, FULL  # noqa: E402

CH = 11
apply()
# Source Sans 3 is installed here only as a variable font, which Matplotlib cannot weight;
# use DejaVu Sans at normal weight (book decision for all chapters).
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["font.weight"] = "normal"


# ---------------------------------------------------------------------------
# 1. Time blocks and the revision rule
# ---------------------------------------------------------------------------
def block_start(b):
    """Start time (hh:mm) of 15-minute time block b, with block 1 = 00:00-00:15."""
    m = (b - 1) * 15
    return f"{m // 60:02d}:{m % 60:02d}"


def block_of(hhmm):
    h, m = map(int, hhmm.split(":"))
    return (h * 60 + m) // 15 + 1


def revision_effective_block(request_block):
    """IEGC 2023 Reg. 49(4)(c): a revision requested in an odd block takes effect from the
    7th block, in an even block from the 8th, counting the request block as the first."""
    return request_block + (6 if request_block % 2 == 1 else 7)


def revision_effective_block_draft2027(request_block):
    """Draft IEGC 2023 Second Amendment (CERC, 21 Sep 2026), phase 2 from 1 Apr 2027:
    odd block -> 5th block, even block -> 6th block, counting the request block as the first."""
    return request_block + (4 if request_block % 2 == 1 else 5)


def section1():
    print("\n== 1. Time blocks and schedule revisions ==")
    print("Blocks per day:", 24 * 60 // 15)
    for rule, fn in (("IEGC 2023 (in force)", revision_effective_block),
                     ("Draft 2nd Amendment, phase 2 from 1 Apr 2027", revision_effective_block_draft2027)):
        print(rule)
        for t in ("10:05", "10:20"):
            b = block_of(t)
            e = fn(b)
            lead = (e - 1) * 15 - (int(t[:2]) * 60 + int(t[3:]))
            print(f"  Request at {t}: block {b} ({'odd' if b % 2 else 'even'}) -> effective block {e}, "
                  f"starting {block_start(e)}, {lead} min after the request")


# ---------------------------------------------------------------------------
# 2. Deviation charges, general seller, CERC DSM Regulations 2024 Reg. 8(1)
# ---------------------------------------------------------------------------
def _steps(df):
    return round(df / 0.01, 6)


def rate_over_within(f):
    """Fraction of RR received for over-injection within [10% or 100 MW]."""
    if 49.97 <= f <= 50.03:
        return 1.0
    if 50.03 < f <= 50.05:
        return 1.0 - 0.25 * _steps(f - 50.03)
    if 49.90 <= f < 49.97:
        return 1.0 + 0.0215 * _steps(49.97 - f)
    if 50.05 < f < 50.10:
        return 0.0
    if f >= 50.10:
        return -0.10          # the seller pays 10% of RR
    return 1.15               # f < 49.90


def rate_under_within(f):
    """Fraction of RR paid for under-injection within [10% or 100 MW]."""
    if 49.97 <= f <= 50.03:
        return 1.0
    if 50.03 < f <= 50.05:
        return 1.0 - 0.075 * _steps(f - 50.03)
    if 49.90 <= f < 49.97:
        return 1.0 + 0.0715 * _steps(49.97 - f)
    if f > 50.05:
        return 0.85
    return 1.50               # f < 49.90


def rate_over_beyond(f):
    return -0.10 if f >= 50.10 else 0.0


def rate_under_beyond(f):
    if f >= 50.00:
        return 1.0
    if f >= 49.90:
        return 1.5
    return 2.0


def dsm_general_seller(sched_mw, actual_mw, f, rr_rs_per_kwh, block_h=0.25):
    """Net amount (Rs) received (+) or paid (-) by the seller in one block.
    The deviation up to min(10% of schedule, 100 MW) is charged at the 'within' rates and the
    excess at the 'beyond' rates (slab reading of Reg. 8(1))."""
    dev = actual_mw - sched_mw
    limit = min(0.10 * sched_mw, 100.0)
    within = min(abs(dev), limit)
    beyond = max(abs(dev) - limit, 0.0)
    kwh = lambda mw: mw * block_h * 1000.0
    if dev >= 0:
        amt = kwh(within) * rr_rs_per_kwh * rate_over_within(f) + kwh(beyond) * rr_rs_per_kwh * rate_over_beyond(f)
    else:
        amt = -(kwh(within) * rr_rs_per_kwh * rate_under_within(f) + kwh(beyond) * rr_rs_per_kwh * rate_under_beyond(f))
    return dev, within, beyond, amt


DSM_EXAMPLE = dict(  # synthetic: a coal unit scheduled at 500 MW, RR = Rs 3.00/kWh
    sched=[500] * 8,
    actual=[505, 520, 540, 470, 430, 495, 560, 500],
    freq=[50.00, 50.04, 50.06, 49.95, 49.92, 49.99, 49.93, 50.01],
    rr=3.00,
)


def section2():
    print("\n== 2. Deviation settlement, general seller (synthetic unit, RR = Rs 3.00/kWh) ==")
    e = DSM_EXAMPLE
    rows, net, naive = [], 0.0, 0.0
    print("blk  sched actual  dev  f(Hz)  within beyond  rate-within  amount(Rs)  flat-RR(Rs)")
    for k, (s, a, f) in enumerate(zip(e["sched"], e["actual"], e["freq"]), 1):
        dev, w, b, amt = dsm_general_seller(s, a, f, e["rr"])
        flat = dev * 0.25 * 1000 * e["rr"]
        rw = rate_over_within(f) if dev >= 0 else rate_under_within(f)
        net += amt
        naive += flat
        rows.append((k, s, a, dev, f, w, b, rw, amt, flat))
        print(f"{k:3d} {s:6.0f} {a:6.0f} {dev:5.0f} {f:6.2f} {w:6.0f} {b:6.0f} {rw:10.3f} {amt:12,.0f} {flat:11,.0f}")
    dev_mwh = sum(r[3] for r in rows) * 0.25
    print(f"Net deviation {dev_mwh:+.2f} MWh; net DSM amount {net:+,.0f} Rs; "
          f"same energy at a flat RR {naive:+,.0f} Rs; difference {net - naive:+,.0f} Rs")
    figure_dsm(rows)
    return rows, net, naive


def figure_dsm(rows):
    f = np.round(np.arange(49.85, 50.1201, 0.001), 3)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
    a1.plot(f, [100 * rate_under_within(x) for x in f], color=DARK, ls="-", label="Under-injection (seller pays)")
    a1.plot(f, [100 * rate_over_within(x) for x in f], color=MID, ls="--", label="Over-injection (seller receives)")
    a1.axvspan(49.90, 50.05, color=FILL, zorder=0)
    a1.text(49.975, 162, "IEGC band\n49.90-50.05 Hz", ha="center", va="top", fontsize=7, color=GRAY1)
    a1.axhline(0, color=GRAY1, lw=0.6)
    a1.set_xlabel("Block-average frequency (Hz)")
    a1.set_ylabel("Rate, % of reference rate")
    a1.set_title("(a) Rates within 10% or 100 MW")
    a1.set_ylim(-20, 165)
    a1.legend(loc="center left", bbox_to_anchor=(0.0, 0.42))
    k = [r[0] for r in rows]
    amt = [r[8] / 1e5 for r in rows]
    flat = [r[9] / 1e5 for r in rows]
    x = np.arange(len(k))
    a2.bar(x - 0.2, flat, 0.4, color=GRAY2, label="Flat reference rate")
    a2.bar(x + 0.2, amt, 0.4, color=DARK, label="DSM 2024 rules")
    a2.plot(x[2] + 0.2, 0.0, marker="o", ms=4, color=ACCENT, ls="none")   # block 3 settles at zero
    a2.annotate("50.06 Hz:\nearns nothing", xy=(x[2] + 0.25, 0.01), xytext=(x[3] + 0.3, 0.27),
                fontsize=7, color=ACCENT, arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.8))
    a2.axhline(0, color=GRAY1, lw=0.6)
    a2.set_xticks(x, [str(i) for i in k])
    a2.set_xlabel("Time block")
    a2.set_ylabel("Amount (Rs lakh), + received")
    a2.set_title("(b) Worked example, eight blocks")
    a2.legend(loc="lower left")
    save(fig, "fig_11_05", CH)


# ---------------------------------------------------------------------------
# 3. ACE and AGC in a synthetic two-area grid
# ---------------------------------------------------------------------------
AGC = dict(  # synthetic parameters, MW and Hz units
    f0=50.0, H=4.0,
    S=(70_000.0, 180_000.0),     # MW of online synchronous capacity, areas A and B
    L=(60_000.0, 150_000.0),     # MW of load
    K=(3_000.0, 7_500.0),        # governor response, MW/Hz (primary reserve, PRAS)
    Tg=6.0,                      # s, governor-turbine time constant
    Ps=5_000.0,                  # MW/rad, tie-line synchronizing coefficient
    Dt=9_000.0,                  # MW/Hz, damping of the inter-area swing (damper windings, PSS)
    trip=1_000.0,                # MW lost in area A at t = 1 s
    ki=0.04,                     # 1/s, AGC integral gain
    rate=150.0 / 60.0,           # MW/s, AGC ramp limit (150 MW/min)
    delay=30.0,                  # s, AGC starts acting (SRAS starts within 30 s)
    dead=10.0,                   # MW, ACE threshold for a secondary signal
    bias_factor=(1.0, 1.0),      # declared Bf as a fraction of true response (to experiment, set B to 0.5)
    T=1200.0, dt=0.05,
)


def simulate_agc(p=AGC, agc_on=True):
    f0 = p["f0"]
    M = [2 * p["H"] * s / f0 for s in p["S"]]           # MW.s/Hz
    D = [l / f0 for l in p["L"]]                         # MW/Hz (1% load per 1% frequency)
    beta = [p["K"][i] + D[i] for i in range(2)]          # MW/Hz, frequency response
    Bf = [-p["bias_factor"][i] * beta[i] / 10.0 for i in range(2)]   # MW/0.1 Hz, negative, as declared
    n = int(p["T"] / p["dt"]) + 1
    t = np.arange(n) * p["dt"]
    df = np.zeros((n, 2)); pm = np.zeros((n, 2)); pagc = np.zeros((n, 2))
    ptie = np.zeros(n); ace = np.zeros((n, 2)); dang = 0.0
    for k in range(1, n):
        tk = t[k - 1]
        pl = [p["trip"] if tk >= 1.0 else 0.0, 0.0]
        exp = [ptie[k - 1], -ptie[k - 1]]                # net export of each area (MW)
        for i in range(2):
            # IEGC 2023 Reg. 30(11)(d): ACE = (Ia - Is) - 10 Bf (Fa - Fs) + Offset
            ace[k - 1, i] = exp[i] - 10 * Bf[i] * df[k - 1, i]
            dpm = (pagc[k - 1, i] - p["K"][i] * df[k - 1, i] - pm[k - 1, i]) / p["Tg"]
            ddf = (pm[k - 1, i] - pl[i] - D[i] * df[k - 1, i] - exp[i]) / M[i]
            pm[k, i] = pm[k - 1, i] + p["dt"] * dpm
            df[k, i] = df[k - 1, i] + p["dt"] * ddf
            u = 0.0
            if agc_on and tk >= 1.0 + p["delay"] and abs(ace[k - 1, i]) > p["dead"]:
                u = float(np.clip(-p["ki"] * ace[k - 1, i], -p["rate"], p["rate"]))
            pagc[k, i] = pagc[k - 1, i] + p["dt"] * u
        # semi-implicit (symplectic) Euler: the tie angle uses the updated frequencies
        dang += p["dt"] * 2 * np.pi * (df[k, 0] - df[k, 1])
        ptie[k] = p["Ps"] * dang + p["Dt"] * (df[k, 0] - df[k, 1])
    exp = np.c_[ptie, -ptie]
    ace[-1] = exp[-1] - 10 * np.array(Bf) * df[-1]
    return dict(t=t, df=df, pm=pm, pagc=pagc, ptie=ptie, ace=ace, beta=beta, Bf=Bf, D=D)


def section3():
    print("\n== 3. ACE and AGC after a 1,000 MW trip in area A (synthetic two-area grid) ==")
    r = simulate_agc()
    t, df, ace, pagc = r["t"], r["df"], r["ace"], r["pagc"]
    print(f"Frequency response beta: A {r['beta'][0]:,.0f} MW/Hz, B {r['beta'][1]:,.0f} MW/Hz; "
          f"declared Bf: A {r['Bf'][0]:,.0f}, B {r['Bf'][1]:,.0f} MW/0.1 Hz")
    nadir = df[:, 0].min() + 50
    print(f"Nadir {nadir:.3f} Hz, {t[df[:, 0].argmin()] - 1:.1f} s after the trip")
    i30 = np.searchsorted(t, 46.0)          # 45 s after the trip at t = 1 s
    dfs = df[i30, 0]
    print(f"Frequency at 45 s after the trip: {50 + dfs:.3f} Hz "
          f"(quasi-steady estimate -1000/{sum(r['beta']):,.0f} = {-1000 / sum(r['beta']):.3f} Hz)")
    print(f"At 45 s: tie flow B->A {-r['ptie'][i30]:,.0f} MW; ACE A {ace[i30, 0]:,.0f} MW; ACE B {ace[i30, 1]:,.0f} MW")
    # hand-check of ACE_A with the IEGC formula at 30 s
    ia_is = r["ptie"][i30]
    bias = -10 * r["Bf"][0] * dfs
    print(f"  hand check at 45 s: ACE_A = (Ia-Is) - 10 Bf (Fa-Fs) = {ia_is:,.1f} - 10 x ({r['Bf'][0]:,.0f}) x ({dfs:.5f}) "
          f"= {ia_is:,.1f} + ({bias:,.1f}) = {ia_is + bias:,.1f} MW")
    print(f"Max |ACE_B| from 45 s on: {np.abs(ace[t > 46, 1]).max():,.0f} MW; from 10 s on: {np.abs(ace[t > 11, 1]).max():,.0f} MW")
    for thr in (10.0,):
        idx = np.where(np.abs(ace[:, 0]) > thr)[0]
        print(f"|ACE_A| last above {thr:.0f} MW at {(t[idx[-1]] - 1) / 60:.1f} min after the trip")
    print(f"AGC output in A at 5, 10, 15 min: " + ", ".join(f"{pagc[np.searchsorted(t, 1 + m * 60), 0]:,.0f}" for m in (5, 10, 15)) + " MW")
    print(f"Frequency at 10 min: {50 + df[np.searchsorted(t, 601), 0]:.3f} Hz")
    figure_agc(r)
    return r


def figure_agc(r):
    t = (r["t"] - 1.0) / 60.0                        # minutes after the trip at t = 1 s
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 3.9), sharex=True)
    a1.plot(t, 50 + r["df"][:, 0], color=DARK, ls="-", label="Frequency")
    a1.axhline(49.90, color=GRAY1, lw=0.7, ls=":")
    a1.text(11.9, 49.903, "49.90 Hz, lower edge of IEGC band", ha="right", va="bottom", fontsize=7, color=GRAY1)
    a1.set_ylabel("Frequency (Hz)")
    a1.set_ylim(49.86, 50.01)
    a1.set_title("1,000 MW unit trips in area A at t = 0 (synthetic two-area grid)")
    a2.plot(t, r["ace"][:, 0], color=ACCENT, ls="-", label="ACE, area A (lost the unit)")
    a2.plot(t, r["ace"][:, 1], color=MID, ls="--", label="ACE, area B (healthy)")
    a2.plot(t, r["pagc"][:, 0], color=DARK, ls=":", label="AGC (SRAS) output, area A")
    a2.axhline(0, color=GRAY1, lw=0.6)
    a2.set_ylabel("MW")
    a2.set_xlabel("Minutes after the trip")
    a2.legend(loc="lower right")
    a2.set_xlim(0, 12)
    save(fig, "fig_11_04", CH)


# ---------------------------------------------------------------------------
# 4. Outage coordination on the IEEE 24-bus RTS
# ---------------------------------------------------------------------------
def worst_n1(net, pp):
    worst, where = 0.0, None
    elems = [("line", i) for i in net.line.index if net.line.at[i, "in_service"]] + \
            [("trafo", i) for i in net.trafo.index if net.trafo.at[i, "in_service"]]
    for kind, i in elems:
        n = copy.deepcopy(net)
        getattr(n, kind).at[i, "in_service"] = False
        try:
            pp.runpp(n, numba=False)
        except Exception:
            return np.inf, (kind, i)
        m = max(n.res_line.loading_percent.max(), n.res_trafo.loading_percent.max())
        if m > worst:
            worst, where = m, (kind, i)
    return worst, where


def label(net, kind, i):
    """'line 15-21' with RTS bus numbers (pandapower counts from 0); parallel circuits get /1, /2."""
    tab = getattr(net, kind)
    cols = ("from_bus", "to_bus") if kind == "line" else ("hv_bus", "lv_bus")
    a, b = tab.at[i, cols[0]], tab.at[i, cols[1]]
    same = [j for j in tab.index if tab.at[j, cols[0]] == a and tab.at[j, cols[1]] == b]
    suffix = f"/{same.index(i) + 1}" if len(same) > 1 else ""
    return f"{kind} {a + 1}-{b + 1}{suffix}"


LOAD_LEVELS = (0.60, 0.75)       # fraction of the RTS annual peak (2,850 MW): lean season, shoulder


def scaled(base, s):
    net = copy.deepcopy(base)
    net.load.p_mw *= s
    net.load.q_mvar *= s
    net.gen.p_mw *= s
    net.sgen.p_mw *= s           # the RTS units are split between gen and sgen tables in pandapower
    return net


def section4():
    print("\n== 4. Outage coordination, IEEE 24-bus RTS (pandapower) ==")
    warnings.filterwarnings("ignore")
    import pandapower as pp
    import pandapower.networks as pn
    base = pn.case24_ieee_rts()
    L = base.load.p_mw.sum()
    print(f"Buses {len(base.bus)}, lines {len(base.line)}, transformers {len(base.trafo)}, peak load {L:,.0f} MW")
    res = {}
    for s in LOAD_LEVELS:
        net = scaled(base, s)
        w0, c0 = worst_n1(net, pp)
        print(f"\nLoad {s:.2f} x peak = {s * L:,.0f} MW. All lines in: worst N-1 loading {w0:.1f}% ({label(net, *c0)} out)")
        rows = []
        for li in net.line.index:
            n2 = copy.deepcopy(net)
            n2.line.at[li, "in_service"] = False
            w, c = worst_n1(n2, pp)
            rows.append((label(net, "line", li), w, label(net, *c) if c else "-"))
        ok = [r for r in rows if r[1] <= 100.0]
        print(f"Planned outages that pass N-1: {len(ok)} of {len(rows)}")
        for r in rows:
            tag = "PASS" if r[1] <= 100 else ("FAIL (power flow did not converge)" if not np.isfinite(r[1]) else "FAIL")
            print(f"   {r[0]:<12} worst {r[1]:7.1f}%  after {r[2]:<12} {tag}")
        res[s] = (w0, rows)
    figure_outage(res, L)
    return res


def figure_outage(res, L):
    s1, s2 = LOAD_LEVELS
    rows1, rows2 = res[s1][1], res[s2][1]
    names = [r[0].replace("line ", "") for r in rows1]
    cap = 200.0
    y1 = np.array([min(r[1], cap) for r in rows1])
    y2 = np.array([min(r[1], cap) for r in rows2])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.bar(x - 0.2, y1, 0.4, color=MID, label=f"{s1 * L:,.0f} MW load ({s1:.0%} of peak)")
    ax.bar(x + 0.2, y2, 0.4, color=DARK, label=f"{s2 * L:,.0f} MW load ({s2:.0%} of peak)")
    for k, rows in ((0, rows1), (1, rows2)):
        bad = [i for i, r in enumerate(rows) if not np.isfinite(r[1])]
        if bad:
            ax.bar(np.array(bad) + (-0.2 if k == 0 else 0.2), cap, 0.4, color="white",
                   edgecolor=MID if k == 0 else DARK, hatch="////", lw=0.6,
                   label="Power flow did not converge (drawn at 200%)" if k == 1 else None)
    ax.axhline(100, color=ACCENT, lw=1.0)
    ax.text(len(names) - 0.5, 103, "100% rating", color=ACCENT, fontsize=7, ha="right", va="bottom")
    ax.set_xticks(x, names, rotation=90, fontsize=6.3)
    ax.set_xlim(-0.7, len(names) - 0.3)
    ax.set_ylim(0, cap + 8)
    ax.set_xlabel("Line released for maintenance (bus numbers)")
    ax.set_ylabel("Worst N-1 loading (%), capped at 200")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=6.5)
    save(fig, "fig_11_06", CH)


# ---------------------------------------------------------------------------
# 5. Historian arithmetic (EOI design targets as reported in the press)
# ---------------------------------------------------------------------------
def section5():
    print("\n== 5. Historian sizing for the reported EOI design targets ==")
    points = 2_000_000          # analog points (reported design target)
    period = 5                  # s resolution
    years = 10
    rate = points / period
    per_year = rate * 365.25 * 24 * 3600
    total = per_year * years
    bytes_per = 16              # assumption: 8 B timestamp + 4 B value + 4 B quality, uncompressed
    print(f"Ingest {rate:,.0f} values/s; {per_year:.3e} values/year; {total:.3e} values in {years} years")
    print(f"Raw size at {bytes_per} B/value: {total * bytes_per / 1e15:.1f} PB (before compression)")


# ---------------------------------------------------------------------------
# Concept figures
# ---------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc=FILL, ec=DARK, color=DARK, fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", wrap=True)


def figure_timeline():
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.6); ax.axis("off")
    stages = [
        ("Year to\nmonth ahead", "Outage plan and\nload-generation\nbalance (LGBR)"),
        ("Week to\nday ahead", "Demand and RE\nforecasts; SCUC;\nday-ahead schedule"),
        ("Intraday", "Schedule revisions\n(7th/8th block);\nreal-time market"),
        ("Real time", "SCADA/EMS;\nSCED each block\nor faster; AGC\nevery few s"),
        ("After the\nevent", "Flash report 8 h;\nfinal report\n+60 days"),
    ]
    w, gap, x0 = 2.12, 0.27, 0.1
    for k, (head, body) in enumerate(stages):
        x = x0 + k * (w + gap)
        box(ax, x, 4.75, w, 1.05, head, fc=DARK, ec=DARK, color="white", fs=8, bold=True)
        box(ax, x, 2.55, w, 1.95, body, fs=6.4)
        if k < len(stages) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 5.27), xytext=(x + w + 0.02, 5.27),
                        arrowprops=dict(arrowstyle="-|>", color=GRAY1, lw=1.2))
    ax.annotate("", xy=(11.9, 1.95), xytext=(0.1, 1.95), arrowprops=dict(arrowstyle="<|-|>", color=GRAY1, lw=1.0))
    ax.text(0.1, 1.45, "More time, more uncertainty,\nmore choices (commit, buy, defer)", fontsize=7, color=GRAY1, va="center")
    ax.text(11.9, 1.45, "Less time, better forecasts,\nfewer levers (reserves, AGC, shed)", fontsize=7, color=GRAY1,
            va="center", ha="right")
    ax.annotate("", xy=(0.6, 0.55), xytext=(11.4, 0.55),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.2, connectionstyle="arc3,rad=0.0"))
    ax.text(6.0, 0.15, "Lessons feed back into next year's plans and procedures", fontsize=7.5, color=ACCENT, ha="center")
    save(fig, "fig_11_01", CH)


def figure_stack():
    fig, ax = plt.subplots(figsize=(6.0, 4.1))
    ax.set_xlim(0, 12); ax.set_ylim(0, 8.6); ax.axis("off")
    layers = [
        ("Field", "RTUs, IEDs and PMUs in\nsubstations and plants"),
        ("Communications", "IEC 60870-5-101/104, DNP3,\nIEC 61850; C37.118 for PMUs"),
        ("Front end", "Protocol processors,\nin redundant pairs"),
        ("Real-time\ndatabase", "SCADA servers: points,\nalarms, commands"),
        ("Applications", "EMS chain, historian, HMI,\noperator training simulator"),
    ]
    y = 0.3
    for k, (name, desc) in enumerate(layers):
        fc = DARK if k == 4 else FILL
        col = "white" if k == 4 else DARK
        box(ax, 0.1, y, 2.5, 1.15, name, fc=fc, ec=DARK, color=col, fs=7.2, bold=True)
        box(ax, 2.75, y, 4.3, 1.15, desc, fs=6.8)
        if k < 4:
            ax.annotate("", xy=(1.35, y + 1.5), xytext=(1.35, y + 1.17),
                        arrowprops=dict(arrowstyle="<|-|>", color=GRAY1, lw=1.0))
        y += 1.55
    ax.text(9.9, 8.35, "EMS application chain", ha="center", va="center", fontsize=7.5, color=DARK, fontweight="bold")
    chain = ["Topology processor", "State estimator", "Contingency analysis", "SCED / OPF", "AGC (seconds)"]
    yc = 7.25
    for k, c in enumerate(chain):
        box(ax, 8.3, yc - k * 1.2, 3.2, 0.75, c, fs=6.8)
        if k < len(chain) - 1:
            ax.annotate("", xy=(9.9, yc - k * 1.2 - 0.43), xytext=(9.9, yc - k * 1.2 - 0.02),
                        arrowprops=dict(arrowstyle="-|>", color=GRAY1, lw=1.0))
    ax.annotate("", xy=(8.27, 7.6), xytext=(7.08, 6.95), arrowprops=dict(arrowstyle="-|>", color=GRAY1, lw=1.0))
    box(ax, 8.3, 0.3, 3.2, 1.15, "ICCP (IEC 60870-6)\nto other control centers", fs=6.8)
    ax.annotate("", xy=(8.35, 1.5), xytext=(7.1, 4.95),
                arrowprops=dict(arrowstyle="<|-|>", color=GRAY1, lw=0.9))
    save(fig, "fig_11_02", CH)


def figure_d1_clock():
    events = [  # (time, label, level): level is the label height, alternating above and below
        ("06:00", "Declared capacity\nfrom generators", 2),
        ("07:00", "Entitlements\ndeclared", -2),
        ("08:00", "Requisitions;\nstate reserves", 1),
        ("09:00", "Final GNA\nschedules", -1),
        ("10:00", "DAM bidding opens;\nSLDC demand estimate", 2),
        ("11:00", "DAM bidding\ncloses", -2),
        ("13:00", "Exchange final\ntrade schedules", 1),
        ("14:00", "Units below\ntechnical minimum", -1),
        ("15:00", "Top-up to\ntechnical minimum", 2),
        ("22:45", "RTM window for\nfirst two blocks", 1),
        ("23:35", "Final schedules\npublished", -1),
    ]
    hours = lambda s: int(s[:2]) + int(s[3:]) / 60
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.set_xlim(4.8, 24.6); ax.set_ylim(-2.75, 2.75); ax.axis("off")
    ax.plot([5.5, 24.0], [0, 0], color=DARK, lw=2, ls="-")
    for h in range(6, 25, 3):
        ax.plot([h, h], [-0.1, 0.1], color=DARK, lw=1, ls="-")
    for k, (tm, lab, lev) in enumerate(events):
        x = hours(tm)
        yy = 1.05 * lev
        col = ACCENT if tm == "23:35" else DARK
        ax.plot([x, x], [0, yy - 0.32 * np.sign(lev)], color=GRAY2 if col == DARK else ACCENT, lw=0.8, ls="-")
        ax.plot(x, 0, "o", color=col, ms=3.5)
        ax.text(x, yy, f"{tm}  {lab}" if False else f"{tm}\n{lab}", ha="center",
                va="bottom" if lev > 0 else "top", fontsize=6.2, color=col)
    ax.text(5.0, 0.0, "D-1", ha="right", va="center", fontsize=8, color=DARK, fontweight="bold")
    ax.text(24.2, 0.0, "D", ha="left", va="center", fontsize=8, color=DARK, fontweight="bold")
    save(fig, "fig_11_03", CH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-n1", action="store_true", help="skip the pandapower N-1 sweep (section 4)")
    a = ap.parse_args()
    section1()
    section2()
    section3()
    if not a.no_n1:
        section4()
    section5()
    figure_timeline()
    figure_stack()
    figure_d1_clock()
    print("\nFigures written to", REPO / "images" / f"ch{CH:02d}")


if __name__ == "__main__":
    main()
