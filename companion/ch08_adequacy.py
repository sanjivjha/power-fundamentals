"""Companion code for Chapter 8, Adequacy and planning (Power Fundamentals).

Every number quoted in the chapter's worked examples comes from this script.

    python companion/ch08_adequacy.py            # all parts, writes figures to images/ch08/
    python companion/ch08_adequacy.py --part A   # one part: A adequacy, B distribution indices,
                                                 # C expansion planning, D machine learning surrogate

Requirements: Python 3.10+, NumPy, SciPy (1.9+ for scipy.optimize.milp with HiGHS),
scikit-learn, Matplotlib. Part C takes five to ten minutes on a laptop.

Data:
  * Part A uses a small textbook system (identical 200 MW units) and a stated load shape.
  * Part B uses a synthetic feeder outage log and published US averages (EIA Table 11.1).
  * Part C uses the IEEE 24-bus Reliability Test System (IEEE RTS Task Force, 1979 and 1999),
    as distributed in MATPOWER's case24_ieee_rts.m, plus line lengths from the RTS-GMLC
    branch table. Costs of new lines and plants are illustrative assumptions, stated below.
  * Part D generates its own training data with the exact method of Part A.
"""
import argparse
import sys
import time
from pathlib import Path

import logging

import numpy as np

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))

HOURS = 8760
LOLP_CRITERION = 0.002      # India, CEA National Electricity Plan (MoP guidelines, June 2023)
NENS_CRITERION = 0.0005     # 0.05 %

# 24-hour load shape, per unit of the day's peak. A summer-peaking system: the peak falls at
# 15:00-16:00 and the evening stays high (0.92 at 19:00). Hour 0 is 00:00-01:00.
SHAPE = np.array([0.62, 0.59, 0.57, 0.56, 0.57, 0.60, 0.65, 0.71, 0.77, 0.82, 0.86, 0.89,
                  0.92, 0.95, 0.98, 1.00, 0.99, 0.96, 0.93, 0.92, 0.88, 0.81, 0.73, 0.67])


# ============================================================== Part A: generation adequacy

def copt(units, step=1):
    """Capacity outage probability table by recursive convolution (Billinton and Allan, ch. 2).

    units: list of (capacity_MW, forced_outage_rate). Returns p, where p[k] is the probability
    that exactly k*step MW is available."""
    total = int(round(sum(c for c, _ in units) / step))
    p = np.zeros(total + 1)
    p[total] = 1.0
    for cap, q in units:
        c = int(round(cap / step))
        new = p * (1 - q)
        new[:total + 1 - c] += p[c:] * q
        p = new
    return p


def risk(p, load, step=1, perfect=0.0):
    """Hourly loss-of-load probability and expected unserved energy for a load series (MW).

    perfect: extra capacity that is always available (MW), used for ELCC."""
    caps = np.arange(len(p)) * step + perfect
    cdf = np.cumsum(p)                                  # P(available <= caps[k])
    em = np.cumsum(p * caps)                            # partial first moment
    load = np.asarray(load, dtype=float)
    k = np.searchsorted(caps, load, side="left") - 1    # last index with caps < load
    lolp = np.where(k >= 0, cdf[np.clip(k, 0, None)], 0.0)
    eu = np.where(k >= 0, load * lolp - em[np.clip(k, 0, None)], 0.0)
    return lolp, eu


def annual_load(peak, shape=SHAPE):
    """8760-hour load: each day's peak follows a seasonal cosine (100 % on day 172, 70 % in
    midwinter), and each day has the same 24-hour shape."""
    d = np.arange(365)
    day_peak = peak * (0.85 + 0.15 * np.cos(2 * np.pi * (d - 172) / 365))
    return (day_peak[:, None] * shape[None, :]).ravel(), day_peak


def adequacy(units, peak, extra=None, perfect=0.0):
    load, _ = annual_load(peak)
    net = load if extra is None else load - extra
    p = copt(units)
    lolp, eu = risk(p, net, perfect=perfect)
    return dict(LOLE=lolp.sum(), LOLP=lolp.sum() / HOURS, EENS=eu.sum(),
                NENS=eu.sum() / load.sum(), energy=load.sum())


def solar_profile():
    """Synthetic clear-sky solar output per MW of capacity, 8760 hours: a sine from 06:00 to
    19:00 peaking at 0.80, scaled by season (1.0 in midsummer, 0.85 in midwinter)."""
    h = np.arange(24) + 0.5
    day = 0.80 * np.clip(np.sin(np.pi * (h - 6) / 13), 0, None)
    d = np.arange(365)
    season = 0.925 + 0.075 * np.cos(2 * np.pi * (d - 172) / 365)
    return (season[:, None] * day[None, :]).ravel()


def storage_dispatch(net, power, hours=4):
    """Shave each day's net-load peak with a storage plant of the given power (MW) and
    duration (h), with perfect foresight of the day: discharge down to the lowest threshold
    whose energy above it fits in power*hours. Recharging is assumed to happen in night hours,
    when load is below 60 % of peak and the risk of shortfall is negligible in this system, so
    it is not modeled. Returns the new net load."""
    if power <= 0:
        return net.copy()
    out = net.reshape(365, 24).copy()
    for d in range(365):
        x = out[d]
        lo, hi = x.min(), x.max()
        for _ in range(60):                              # bisection on the shaving threshold
            thr = 0.5 * (lo + hi)
            if np.clip(x - thr, 0, power).sum() > power * hours:
                lo = thr
            else:
                hi = thr
        out[d] = x - np.clip(x - hi, 0, power)
    return out.ravel()


def elcc(units, peak, target_lole):
    """Perfect capacity (MW) that lowers LOLE to the same value the new resource achieves."""
    lo, hi = 0.0, 2000.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if adequacy(units, peak, perfect=mid)["LOLE"] > target_lole:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# IEEE RTS unit groups: (size MW, forced outage rate, count). RTS-96 Table 6.
RTS_GROUPS = [(12, 0.02, 5), (20, 0.10, 4), (50, 0.01, 6), (76, 0.02, 4), (100, 0.04, 3),
              (155, 0.04, 4), (197, 0.05, 3), (350, 0.08, 1), (400, 0.12, 2)]


def rts_units():
    return [(c, q) for c, q, n in RTS_GROUPS for _ in range(n)]


def part_a(make_figs=True):
    print("\n=== Part A: generation adequacy ===")
    units = [(200, 0.05)] * 6
    peak = 1100.0
    p = copt(units)
    print("A1  Capacity outage probability table, 6 x 200 MW, FOR 0.05")
    print("    out_MW avail_MW   probability   cumulative P(avail <= level)")
    cum = 0.0
    rows = []
    for k in range(0, 7):
        avail = 1200 - 200 * k
        prob = p[avail]
        rows.append((200 * k, avail, prob))
    for out, avail, prob in rows:
        cum_le = p[:avail + 1].sum()
        print(f"    {out:6d} {avail:8d}   {prob:.6f}   {cum_le:.6f}")

    # One peak day
    load_day = peak * SHAPE
    lolp_h, eu_h = risk(p, load_day)
    lole_d, eens_d = lolp_h.sum(), eu_h.sum()
    print(f"A2  Peak day: energy {load_day.sum():,.0f} MWh, reserve margin {(1200 - peak) / peak:.1%}")
    print(f"    hours with load > 1,000 MW: {(load_day > 1000).sum()}")
    print(f"    LOLE {lole_d:.2f} h/day, mean hourly LOLP {lolp_h.mean():.2%}, "
          f"EENS {eens_d:.0f} MWh/day, NENS {eens_d / load_day.sum():.2%}")
    print(f"    LOLP in a 1,100 MW hour: {lolp_h.max():.4f}; in a 900 MW hour: "
          f"{risk(p, [900])[0][0]:.4f}")

    # Full year
    a = adequacy(units, peak)
    print(f"A3  Full year: energy {a['energy'] / 1e6:.3f} TWh, LOLE {a['LOLE']:.0f} h/yr, "
          f"LOLP {a['LOLP']:.2%}, EENS {a['EENS']:,.0f} MWh, NENS {a['NENS']:.3%}")
    print(f"    India criteria: LOLP {LOLP_CRITERION:.1%} (= {LOLP_CRITERION * HOURS:.1f} h/yr), "
          f"NENS {NENS_CRITERION:.2%}")

    # Unit size: how much margin does each fleet need to meet the criteria?
    print("A4  Reserve margin needed to meet LOLP 0.2 % and NENS 0.05 % (peak 1,100 MW, FOR 0.05)")
    sweep = {}
    need = {}
    for size in (200, 100, 50):
        rm, lp = [], []
        for n in range(int(1000 / size), int(1650 / size) + 1):
            res = adequacy([(size, 0.05)] * n, peak)
            rm.append((n * size - peak) / peak)
            lp.append(res["LOLP"])
            if size not in need and res["LOLP"] <= LOLP_CRITERION and res["NENS"] <= NENS_CRITERION:
                need[size] = (n, n * size, (n * size - peak) / peak, res["LOLP"], res["NENS"])
        sweep[size] = (np.array(rm), np.array(lp))
        n, cap, m, lpp, ne = need[size]
        print(f"    {size:3d} MW units: {n:2d} units = {cap:5d} MW, margin {m:5.1%}, "
              f"LOLP {lpp:.3%}, NENS {ne:.4%}")
    # Same 1,200 MW, three fleets
    for size in (200, 100, 50):
        r = adequacy([(size, 0.05)] * int(1200 / size), peak)
        print(f"    1,200 MW as {int(1200 / size):2d} x {size:3d} MW: LOLE {r['LOLE']:.1f} h/yr, "
              f"LOLP {r['LOLP']:.3%}")

    # Capacity credit of solar and four-hour storage
    print("A5  ELCC of solar and 4-hour storage (fleet 28 x 50 MW, FOR 0.05)")
    fleet = [(50, 0.05)] * 28
    lo, hi = 800.0, 1600.0                        # peak load at which the fleet just meets LOLP 0.2 %
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if adequacy(fleet, mid)["LOLP"] > LOLP_CRITERION:
            hi = mid
        else:
            lo = mid
    pk = lo
    base = adequacy(fleet, pk)
    print(f"    calibrated peak {pk:.0f} MW: LOLE {base['LOLE']:.2f} h/yr, reserve margin "
          f"{(1400 - pk) / pk:.1%}")
    load, _ = annual_load(pk)
    sol = solar_profile()
    print(f"    solar capacity factor {sol.mean():.1%}; output at 15:00-16:00 midsummer "
          f"{sol.reshape(365, 24)[172, 15]:.2f}, at 19:00-20:00 {sol.reshape(365, 24)[172, 19]:.2f}")
    sizes = np.array([25, 50, 100, 200, 300, 400, 600, 800])
    el_s, el_b = [], []
    for s in sizes:
        r = adequacy(fleet, pk, extra=s * sol)
        el_s.append(elcc(fleet, pk, r["LOLE"]) / s)
        net_b = storage_dispatch(load, s)
        lole_b = risk(copt(fleet), net_b)[0].sum()
        el_b.append(elcc(fleet, pk, lole_b) / s)
    el_s, el_b = np.array(el_s), np.array(el_b)
    for s, a1, b1 in zip(sizes, el_s, el_b):
        print(f"    {s:4d} MW ({s / pk:5.1%} of peak): solar ELCC {a1:5.1%}, storage ELCC {b1:5.1%}")
    # Where is the net peak after 800 MW of solar?
    net = (load - 800 * sol).reshape(365, 24)
    dpk = np.unravel_index(np.argmax(net), net.shape)
    print(f"    with 800 MW solar the annual net peak moves to hour {dpk[1]}:00 on day {dpk[0]}")

    # The IEEE RTS generating fleet (32 units, 3,405 MW) against the same annual load model
    rts = rts_units()
    r = adequacy(rts, 2850.0)
    print(f"A6  IEEE RTS fleet: {len(rts)} units, {sum(c for c, _ in rts)} MW, peak 2,850 MW "
          f"(margin {(3405 - 2850) / 2850:.1%}): LOLE {r['LOLE']:.1f} h/yr, LOLP {r['LOLP']:.3%}, "
          f"EENS {r['EENS']:,.0f} MWh, NENS {r['NENS']:.4%}")
    lo, hi = 2000.0, 3405.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if adequacy(rts, mid)["LOLP"] > LOLP_CRITERION:
            hi = mid
        else:
            lo = mid
    print(f"    peak at which the RTS fleet just meets LOLP 0.2 %: {lo:,.0f} MW "
          f"(margin {(3405 - lo) / lo:.1%})")

    # Monte Carlo check of A3: sample each unit's state in each hour (non-sequential sampling)
    rng = np.random.default_rng(8)
    load_yr, _ = annual_load(peak)
    for n_years in (10, 100, 1000):
        up = rng.random((n_years, HOURS, len(units))) > 0.05          # True = unit available
        avail = up.sum(axis=2) * 200.0
        lole_y = (avail < load_yr[None, :]).sum(axis=1)                # short hours in each sampled year
        se = lole_y.std(ddof=1) / np.sqrt(n_years)
        print(f"A7  Monte Carlo, {n_years:5d} sampled years: LOLE {lole_y.mean():.1f} h/yr, standard error "
              f"{se:.1f} h ({se / lole_y.mean():.1%}); exact {a['LOLE']:.1f}")

    if make_figs:
        figs_a(p, load_day, lolp_h, sweep, sizes, el_s, el_b, pk)
    return dict(sweep=sweep, need=need)


# ======================================================= Part B: distribution reliability

def part_b(make_figs=True):
    print("\n=== Part B: distribution reliability indices (IEEE 1366 definitions) ===")
    customers = 4000
    # Synthetic one-year log of sustained interruptions (> 5 minutes) on an 11 kV feeder:
    # (cause, customers interrupted, duration in minutes)
    events = [("Tree contact, main line", 4000, 95),
              ("Cable fault, lateral A", 650, 240),
              ("Transformer failure", 120, 410),
              ("Bird contact, lateral B", 900, 55),
              ("Storm, whole feeder", 4000, 600),
              ("Planned-outage overrun", 300, 180)]
    momentary = 4000 * 3 + 900 * 2      # customer momentary interruptions (recloser operations)
    ci = sum(e[1] for e in events)
    cmi = sum(e[1] * e[2] for e in events)
    saifi = ci / customers
    saidi = cmi / customers
    caidi = saidi / saifi
    asai = 1 - saidi / (8760 * 60)
    maifi = momentary / customers
    print(f"    customers {customers}, customer interruptions {ci}, customer-minutes {cmi:,}")
    print(f"    SAIFI {saifi:.3f} /yr, SAIDI {saidi:.1f} min/yr, CAIDI {caidi:.1f} min, "
          f"ASAI {asai:.5f}, MAIFI {maifi:.2f}")
    # Without the storm (treated as a major event day)
    ev2 = [e for e in events if not e[0].startswith("Storm")]
    saifi2 = sum(e[1] for e in ev2) / customers
    saidi2 = sum(e[1] * e[2] for e in ev2) / customers
    print(f"    excluding the storm day: SAIFI {saifi2:.3f}, SAIDI {saidi2:.1f} min, "
          f"CAIDI {saidi2 / saifi2:.1f} min")
    # Add a mid-feeder sectionalizing recloser: main-line faults beyond it hit half the customers
    ev3 = [("Tree contact, main line", 2000, 95)] + events[1:4] + \
          [("Storm, whole feeder", 4000, 600), events[5]]
    saifi3 = sum(e[1] for e in ev3) / customers
    saidi3 = sum(e[1] * e[2] for e in ev3) / customers
    print(f"    with a mid-feeder recloser: SAIFI {saifi3:.3f}, SAIDI {saidi3:.1f} min")
    # US averages, EIA Electric Power Annual Table 11.1 (IEEE 1366), minutes and events per year
    eia = {2015: (209.0, 117.0), 2016: (268.4, 119.8), 2017: (505.9, 117.0), 2018: (349.2, 121.4),
           2019: (295.5, 122.2), 2020: (456.1, 116.0), 2021: (475.8, 125.7), 2022: (333.0, 131.1),
           2023: (366.6, 123.9), 2024: (662.6, 131.6), 2025: (269.2, 125.3)}
    yrs = sorted(eia)
    w = np.array([eia[y][0] for y in yrs])
    wo = np.array([eia[y][1] for y in yrs])
    share = 1 - wo / w
    print("    share of US SAIDI on major event days: " +
          ", ".join(f"{y} {s:.0%}" for y, s in zip(yrs, share)))
    print(f"    EIA US SAIDI 2015-2025: with MED mean {w.mean():.0f} min, without MED mean "
          f"{wo.mean():.0f} min; 2024 with MED {eia[2024][0]} min = {eia[2024][0] / 60:.1f} h")
    # India: average hours of supply in 2025 (Ministry of Power, PIB, 21 Feb 2025)
    for area, h in (("rural", 22.6), ("urban", 23.4)):
        print(f"    India {area}: {h} h/day of supply -> {(24 - h) * 365:.0f} h/yr without supply "
              f"(upper bound on a SAIDI-like figure, includes load shedding)")
    if make_figs:
        fig_b(yrs, w, wo)


# ==================================================== Part C: transmission and generation expansion

# IEEE RTS-24 (MATPOWER case24_ieee_rts). Bus loads in MW at the annual peak.
BUS_LOAD = {1: 108, 2: 97, 3: 180, 4: 74, 5: 71, 6: 136, 7: 125, 8: 171, 9: 175, 10: 195,
            13: 265, 14: 194, 15: 317, 16: 100, 18: 333, 19: 181, 20: 128}
# Units: (bus, Pmax MW, b, a) with cost b*P + a*P^2 in $/h; linearized at full output.
_U = ([(1, 20, 130.0, 0.0)] * 2 + [(1, 76, 16.0811, 0.014142)] * 2 +
      [(2, 20, 130.0, 0.0)] * 2 + [(2, 76, 16.0811, 0.014142)] * 2 +
      [(7, 100, 43.6615, 0.052672)] * 3 + [(13, 197, 48.5804, 0.00717)] * 3 +
      [(15, 12, 56.564, 0.328412)] * 5 + [(15, 155, 12.3883, 0.008342)] +
      [(16, 155, 12.3883, 0.008342)] + [(18, 400, 4.4231, 0.000213)] +
      [(21, 400, 4.4231, 0.000213)] + [(22, 50, 0.001, 0.0)] * 6 +
      [(23, 155, 12.3883, 0.008342)] * 2 + [(23, 350, 11.8495, 0.004895)])
GENS = [dict(bus=b, pmax=P, mc=bb + 2 * aa * P, cf=None) for b, P, bb, aa in _U]
# Branches: (from, to, x p.u. on 100 MVA, rating MW, length miles; 0 = 138/230 kV transformer)
BRANCHES = [(1, 2, 0.0139, 175, 3), (1, 3, 0.2112, 175, 55), (1, 5, 0.0845, 175, 22),
            (2, 4, 0.1267, 175, 33), (2, 6, 0.192, 175, 50), (3, 9, 0.119, 175, 31),
            (3, 24, 0.0839, 400, 0), (4, 9, 0.1037, 175, 27), (5, 10, 0.0883, 175, 23),
            (6, 10, 0.0605, 175, 16), (7, 8, 0.0614, 175, 16), (8, 9, 0.1651, 175, 43),
            (8, 10, 0.1651, 175, 43), (9, 11, 0.0839, 400, 0), (9, 12, 0.0839, 400, 0),
            (10, 11, 0.0839, 400, 0), (10, 12, 0.0839, 400, 0), (11, 13, 0.0476, 500, 33),
            (11, 14, 0.0418, 500, 29), (12, 13, 0.0476, 500, 33), (12, 23, 0.0966, 500, 67),
            (13, 23, 0.0865, 500, 60), (14, 16, 0.0389, 500, 27), (15, 16, 0.0173, 500, 12),
            (15, 21, 0.049, 500, 34), (15, 21, 0.049, 500, 34), (15, 24, 0.0519, 500, 36),
            (16, 17, 0.0259, 500, 18), (16, 19, 0.0231, 500, 16), (17, 18, 0.0144, 500, 10),
            (17, 22, 0.1053, 500, 73), (18, 21, 0.0259, 500, 18), (18, 21, 0.0259, 500, 18),
            (19, 20, 0.0396, 500, 27.5), (19, 20, 0.0396, 500, 27.5), (20, 23, 0.0216, 500, 15),
            (20, 23, 0.0216, 500, 15), (21, 22, 0.0678, 500, 47)]

# Planning assumptions (illustrative, not market data):
DISCOUNT = 0.08
YEARS = 15                         # look-ahead, as in the course capstone
GROWTH = 0.01                      # load growth per year, as in the course capstone
# The 15 years are solved in three five-year stages (decisions at the start of years 1, 6, 11).
# Each stage is operated at the load of its last year, which is conservative for the network.
STAGES = [(1, 5), (6, 5), (11, 5)]
DATA_CENTER = dict(bus=6, mw=300.0, from_stage=1)   # new flat load from year 6 (stage index 1)
LINE_COST_PER_MILE = 1.5e6         # $ per mile for a new circuit (assumed)
XFMR_COST = 20e6                   # $ per new 230/138 kV transformer (assumed)
LINE_OM = 0.04                     # annual maintenance, share of capital (course capstone)
VOLL = 5000.0                      # $/MWh penalty on unserved energy (assumed)
WIND_HUB = dict(bus=22, pmax=900.0, mc=0.0, cf=(0.45, 0.35, 0.30, 0.40))   # committed in year 1
# Representative day in four blocks: (name, hours, load as share of peak, wind capacity factor)
BLOCKS = [("night", 8, 0.66, None), ("morning", 6, 0.83, None),
          ("afternoon", 6, 0.98, None), ("evening", 4, 0.95, None)]
# GTEP candidates (assumed costs): bus, type, max MW, capital $/MW, life yr, marginal $/MWh,
# capacity factor per block (None = dispatchable)
NEW_GEN = [dict(bus=6, kind="gas CC", pmax=400.0, capex=1.2e6, life=30, mc=35.0, cf=None),
           dict(bus=8, kind="gas CT", pmax=200.0, capex=0.8e6, life=30, mc=60.0, cf=None),
           dict(bus=3, kind="solar", pmax=500.0, capex=0.9e6, life=25, mc=0.0,
                cf=(0.0, 0.35, 0.55, 0.05))]


def bus_demand(bus, scale, block_share, stage):
    d = BUS_LOAD.get(bus, 0) * scale * block_share
    if bus == DATA_CENTER["bus"] and stage >= DATA_CENTER["from_stage"]:
        d += DATA_CENTER["mw"]
    return d


def crf(r, n):
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def candidate_lines():
    seen, out = set(), []
    for b in BRANCHES:
        if (b[0], b[1]) not in seen:
            seen.add((b[0], b[1]))
            out.append(b)
    return out


def line_capex(b):
    return XFMR_COST if b[4] == 0 else LINE_COST_PER_MILE * b[4]


def expansion(gtep=False, time_limit=900):
    """Multi-year TEP (or GTEP) as a mixed-integer linear program with a DC network model.

    Binary x[y,k] = 1 if candidate circuit k is in service in year y (monotone in y).
    A candidate duplicates an existing corridor, so the existing circuit's limit already bounds
    the angle difference; the Big-M for the disjunctive flow constraint is then 2 x rating."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix, csr_matrix

    cands = candidate_lines()
    gens = GENS + [WIND_HUB]
    newg = NEW_GEN if gtep else []
    nb, ng, nl, nk, nn = 24, len(gens), len(BRANCHES), len(cands), len(newg)
    T, Y = len(BLOCKS), len(STAGES)
    per = ng + nn + nb + nl + nk + nb                  # Pg, Pnew, theta, f, fcand, shed
    xoff = Y * T * per
    goff = xoff + Y * nk                               # new generation capacity (MW), year 1
    nv = goff + nn
    c = np.zeros(nv)
    lb = np.zeros(nv)
    ub = np.zeros(nv)
    integ = np.zeros(nv)
    A = lil_matrix((Y * T * (nb + nl + 4 * nk + nn) + Y * nk, nv))
    lo, hi, r = [], [], 0
    a_line = crf(DISCOUNT, 40)
    for y, (y0, ny) in enumerate(STAGES):
        df = sum(1 / (1 + DISCOUNT) ** yr for yr in range(y0, y0 + ny))   # PV of $1/yr in stage
        sc = (1 + GROWTH) ** (y0 + ny - 2)
        for t, (_, h, lf, _) in enumerate(BLOCKS):
            o = (y * T + t) * per
            w = 365 * h * df
            for i, g in enumerate(gens):
                c[o + i] = w * g["mc"]
                ub[o + i] = g["pmax"] * (g["cf"][t] if g["cf"] else 1.0)
            for j, g in enumerate(newg):
                c[o + ng + j] = w * g["mc"]
                ub[o + ng + j] = g["pmax"]
                # Pnew <= cf * capacity
                A[r, o + ng + j] = 1
                A[r, goff + j] = -(g["cf"][t] if g["cf"] else 1.0)
                lo.append(-np.inf)
                hi.append(0.0)
                r += 1
            th = o + ng + nn
            fo = th + nb
            fc = fo + nl
            so = fc + nk
            lb[th:th + nb], ub[th:th + nb] = -np.pi, np.pi
            ub[th] = 0.0                                # bus 1 is the angle reference
            for l, b in enumerate(BRANCHES):
                lb[fo + l], ub[fo + l] = -b[3], b[3]
            for k, b in enumerate(cands):
                lb[fc + k], ub[fc + k] = -b[3], b[3]
            for n in range(nb):
                d = bus_demand(n + 1, sc, lf, y)
                ub[so + n] = d
                c[so + n] = w * VOLL
            for n in range(nb):
                for i, g in enumerate(gens):
                    if g["bus"] == n + 1:
                        A[r, o + i] = 1
                for j, g in enumerate(newg):
                    if g["bus"] == n + 1:
                        A[r, o + ng + j] = 1
                for l, b in enumerate(BRANCHES):
                    if b[0] == n + 1:
                        A[r, fo + l] = -1
                    if b[1] == n + 1:
                        A[r, fo + l] = 1
                for k, b in enumerate(cands):
                    if b[0] == n + 1:
                        A[r, fc + k] = -1
                    if b[1] == n + 1:
                        A[r, fc + k] = 1
                A[r, so + n] = 1
                d = bus_demand(n + 1, sc, lf, y)
                lo.append(d)
                hi.append(d)
                r += 1
            for l, b in enumerate(BRANCHES):
                bb = 100 / b[2]
                A[r, fo + l] = 1
                A[r, th + b[0] - 1] = -bb
                A[r, th + b[1] - 1] = bb
                lo.append(0.0)
                hi.append(0.0)
                r += 1
            for k, b in enumerate(cands):
                bb, M, xk = 100 / b[2], 2 * b[3], xoff + y * nk + k
                for sgn in (1, -1):                      # |f - B*dtheta| <= M (1 - x)
                    A[r, fc + k] = 1
                    A[r, th + b[0] - 1] = -bb
                    A[r, th + b[1] - 1] = bb
                    A[r, xk] = sgn * M
                    if sgn == 1:
                        lo.append(-np.inf)
                        hi.append(M)
                    else:
                        lo.append(-M)
                        hi.append(np.inf)
                    r += 1
                for sgn in (1, -1):                      # |f| <= rating * x
                    A[r, fc + k] = 1
                    A[r, xk] = -sgn * b[3]
                    if sgn == 1:
                        lo.append(-np.inf)
                        hi.append(0.0)
                    else:
                        lo.append(0.0)
                        hi.append(np.inf)
                    r += 1
        for k, b in enumerate(cands):
            xk = xoff + y * nk + k
            ub[xk], integ[xk] = 1, 1
            c[xk] = df * line_capex(b) * (a_line + LINE_OM)   # annualized capital + maintenance
            if y > 0:                                         # once built, stays built
                A[r, xk] = 1
                A[r, xoff + (y - 1) * nk + k] = -1
                lo.append(0.0)
                hi.append(np.inf)
                r += 1
    for j, g in enumerate(newg):
        ub[goff + j] = g["pmax"]
        pv = sum(1 / (1 + DISCOUNT) ** yr for yr in range(1, YEARS + 1))
        c[goff + j] = g["capex"] * crf(DISCOUNT, g["life"]) * pv
    A = csr_matrix(A[:r])
    t0 = time.time()
    res = milp(c, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(lb, ub),
               integrality=integ, options=dict(time_limit=time_limit, mip_rel_gap=1e-4))
    sol = res.x
    built = []
    for k, b in enumerate(cands):
        for y in range(Y):
            if sol[xoff + y * nk + k] > 0.5:
                built.append(dict(fr=b[0], to=b[1], year=STAGES[y][0], capex=line_capex(b)))
                break
    # Cost split (present value)
    inv = sum(c[xoff + i] * sol[xoff + i] for i in range(Y * nk)) + sum(
        c[goff + j] * sol[goff + j] for j in range(nn))
    shed_mwh, op = 0.0, 0.0
    cong_first, cong_last = set(), set()
    for y in range(Y):
        for t in range(T):
            o = (y * T + t) * per
            so = o + ng + nn + nb + nl + nk
            fo = o + ng + nn + nb
            shed_mwh += sol[so:so + nb].sum() * 365 * BLOCKS[t][1] * STAGES[y][1]
            op += c[o:o + per] @ sol[o:o + per]
            for l, b in enumerate(BRANCHES):
                if abs(abs(sol[fo + l]) - b[3]) < 1e-3:
                    if y == 0:
                        cong_first.add((b[0], b[1]))
                    if y == Y - 1:
                        cong_last.add((b[0], b[1]))
    newcap = {g["kind"] + f" (bus {g['bus']})": sol[goff + j] for j, g in enumerate(newg)}
    return dict(status=res.status, message=res.message, seconds=time.time() - t0,
                total=res.fun, invest=inv, operate=op, shed=shed_mwh, built=built,
                newcap=newcap, cong_first=cong_first, cong_last=cong_last, gap=getattr(res, "mip_gap", None))


def no_expansion():
    """Same model with every candidate forced out: the do-nothing cost for comparison."""
    global LINE_COST_PER_MILE, XFMR_COST
    saved = LINE_COST_PER_MILE, XFMR_COST
    LINE_COST_PER_MILE, XFMR_COST = 1e12, 1e15
    out = expansion(gtep=False)
    LINE_COST_PER_MILE, XFMR_COST = saved
    return out


CACHE_C = REPO / "companion" / "ch08_partC_results.json"


def part_c(make_figs=True, cached=False):
    import json
    if cached and CACHE_C.exists():
        res = json.loads(CACHE_C.read_text())
        print("\n=== Part C: redrawing Figure 8.5 from cached results", CACHE_C.name, "===")
        if make_figs:
            fig_c(res["tep"], res["gtep"])
        return res
    print("\n=== Part C: expansion planning on the IEEE 24-bus RTS ===")
    print(f"    existing units {sum(g['pmax'] for g in GENS):.0f} MW, peak load "
          f"{sum(BUS_LOAD.values())} MW in year 1, {sum(BUS_LOAD.values()) * (1 + GROWTH) ** (YEARS - 1):.0f} MW "
          f"in year {YEARS}; committed wind hub {WIND_HUB['pmax']:.0f} MW at bus {WIND_HUB['bus']}; "
          f"data center {DATA_CENTER['mw']:.0f} MW at bus {DATA_CENTER['bus']} from year "
          f"{STAGES[DATA_CENTER['from_stage']][0]}")
    print(f"    candidates: {len(candidate_lines())} corridors, one new circuit each")
    a = crf(DISCOUNT, 40)
    cap = line_capex((16, 17, 0.0259, 500, 18))
    print(f"    capital recovery factor (8 %, 40 yr) {a:.5f}; a new 16-17 circuit (18 miles) costs "
          f"${cap / 1e6:.0f} M, or ${cap * (a + LINE_OM) / 1e6:.2f} M a year with 4 % maintenance")
    base = no_expansion()
    print(f"    do-nothing: PV cost ${base['total'] / 1e6:,.0f} M, unserved {base['shed']:,.0f} MWh, "
          f"congested in stage 1: {sorted(base['cong_first'])}")
    tep = expansion(gtep=False)
    print(f"    TEP ({tep['seconds']:.0f} s, {tep['message']}): PV cost ${tep['total'] / 1e6:,.0f} M "
          f"(investment ${tep['invest'] / 1e6:,.0f} M, operation ${tep['operate'] / 1e6:,.0f} M), "
          f"unserved {tep['shed']:,.0f} MWh")
    for b in tep["built"]:
        print(f"       build {b['fr']}-{b['to']} in year {b['year']} (capital ${b['capex'] / 1e6:.0f} M)")
    print(f"       congested in the last stage: {sorted(tep['cong_last'])}")
    gtep = expansion(gtep=True)
    print(f"    GTEP ({gtep['seconds']:.0f} s, {gtep['message']}): PV cost ${gtep['total'] / 1e6:,.0f} M "
          f"(investment ${gtep['invest'] / 1e6:,.0f} M, operation ${gtep['operate'] / 1e6:,.0f} M), "
          f"unserved {gtep['shed']:,.0f} MWh")
    for b in gtep["built"]:
        print(f"       build {b['fr']}-{b['to']} in year {b['year']} (capital ${b['capex'] / 1e6:.0f} M)")
    for k, v in gtep["newcap"].items():
        print(f"       new {k}: {max(v, 0.0):.0f} MW")
    print(f"       congested in the last stage: {sorted(gtep['cong_last'])}")
    print(f"    savings vs do-nothing: TEP ${(base['total'] - tep['total']) / 1e6:,.0f} M, "
          f"GTEP ${(base['total'] - gtep['total']) / 1e6:,.0f} M")
    keep = lambda r: dict(built=r["built"], newcap=r["newcap"], total=r["total"],
                          invest=r["invest"], operate=r["operate"])
    CACHE_C.write_text(json.dumps(dict(tep=keep(tep), gtep=keep(gtep)), indent=1))
    if make_figs:
        fig_c(tep, gtep)
    return base, tep, gtep


# ======================================================= Part D: machine learning surrogate

def sample_systems(n, rng, for_range=(0.02, 0.08), solar_range=(0.0, 0.3)):
    X, yv = [], []
    sol = solar_profile()
    for _ in range(n):
        size = rng.choice([25, 50, 100, 200])
        q = rng.uniform(*for_range)
        peak = rng.uniform(600, 1400)
        solar = rng.uniform(*solar_range) * peak
        margin = rng.uniform(0.05, 0.45)                      # thermal margin above peak
        nunits = max(2, int(round(peak * (1 + margin) / size)))
        res = adequacy([(size, q)] * nunits, peak, extra=solar * sol)
        X.append([nunits * size / peak - 1, size / peak, q, solar / peak, nunits])
        yv.append(np.log10(max(res["LOLE"], 1e-4)))
    return np.array(X), np.array(yv)


def part_d(make_figs=True):
    print("\n=== Part D: surrogate model for fast adequacy screening ===")
    from sklearn.ensemble import GradientBoostingRegressor
    rng = np.random.default_rng(8)
    t0 = time.time()
    Xtr, ytr = sample_systems(1500, rng)
    t_exact = (time.time() - t0) / 1500
    Xte, yte = sample_systems(300, rng)
    Xood, yood = sample_systems(300, rng, for_range=(0.10, 0.16), solar_range=(0.4, 0.8))
    model = GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                                      subsample=0.8, random_state=0).fit(Xtr, ytr)
    t0 = time.time()
    pin = model.predict(Xte)
    t_sur = (time.time() - t0) / len(Xte)
    pood = model.predict(Xood)
    thr = np.log10(LOLP_CRITERION * HOURS)

    def report(name, y, p):
        mae = np.mean(np.abs(y - p))
        acc = np.mean((y <= thr) == (p <= thr))
        miss = np.mean((p <= thr) & (y > thr))
        print(f"    {name}: MAE {mae:.2f} decades, pass/fail agreement {acc:.1%}, "
              f"false passes {miss:.1%}")
        return mae, acc, miss
    print(f"    exact method {t_exact * 1e3:.0f} ms per system, surrogate {t_sur * 1e6:.0f} us per system")
    m_in = report("in range (FOR 2-8 %, solar 0-30 % of peak)", yte, pin)
    m_out = report("out of range (FOR 10-16 %, solar 40-80 %)", yood, pood)
    if make_figs:
        fig_d(yte, pin, yood, pood, thr, m_in, m_out)


# =================================================================== figures

def _style():
    """Book style, with DejaVu Sans at normal weight for every label."""
    import matplotlib as mpl
    from bookstyle import apply
    apply()
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal"})


def figs_a(p, load_day, lolp_h, sweep, sizes, el_s, el_b, pk):
    import matplotlib.pyplot as plt
    from bookstyle import save, COLORS, FULL
    _style()
    # Figure 8.1: the day's load against the fleet's capacity states
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.9), gridspec_kw=dict(width_ratios=[1.0, 1.5]))
    levels = [1200, 1000, 800, 600]
    probs = [p[v] for v in levels]
    a1.barh([str(v) for v in levels], probs, color=[COLORS["dark"], COLORS["mid"], COLORS["gray1"], COLORS["gray2"]])
    a1.set_xscale("log")
    a1.set_xlim(1e-3, 2)
    a1.set_xlabel("Probability (log scale)")
    a1.set_ylabel("Available capacity (MW)")
    a1.set_title("Capacity states, 6 x 200 MW")
    for i, v in enumerate(probs):
        a1.text(v * 1.15, i, f"{v:.3f}", va="center", fontsize=7)
    a1.grid(axis="y", visible=False)
    h = np.arange(25)
    ld = np.append(load_day, load_day[-1])                # draw the 23:00-24:00 step too
    a2.step(h, ld, where="post", color=COLORS["dark"], label="Load, peak day")
    a2.axhline(1200, color=COLORS["gray1"], ls="--", lw=0.9)
    a2.axhline(1000, color=COLORS["accent"], ls="-", lw=1.1)
    a2.text(0.3, 1208, "All six units (P = 0.735)", fontsize=7, color=COLORS["gray1"])
    a2.text(0.3, 1008, "1+ units out (P = 0.265)", fontsize=7, color=COLORS["accent"])
    a2.fill_between(h, 1000, ld, where=ld > 1000, step="post", color=COLORS["accent"], alpha=0.15)
    a2.set_xlim(0, 24)
    a2.set_ylim(500, 1300)
    a2.set_xticks(range(0, 25, 4))
    a2.set_xlabel("Hour of day")
    a2.set_ylabel("MW")
    a2.set_title(f"Load above 1,000 MW in {(load_day > 1000).sum()} hours")
    save(fig, "fig_08_01", chapter=8)

    # Figure 8.2: LOLP against reserve margin for three unit sizes
    fig, ax = plt.subplots(figsize=FULL)
    marks = {200: ("o", COLORS["dark"], "-"), 100: ("s", COLORS["mid"], "--"), 50: ("^", COLORS["gray1"], ":")}
    for size, (rm, lp) in sweep.items():
        mk, col, ls = marks[size]
        ax.plot(100 * rm, 100 * lp, marker=mk, ms=4, color=col, ls=ls, lw=0.6, label=f"{size} MW units")
    ax.axhline(100 * LOLP_CRITERION, color=COLORS["accent"], lw=1.1)
    ax.text(-9, 100 * LOLP_CRITERION * 0.55, "India's criterion, LOLP 0.2 %", color=COLORS["accent"],
            fontsize=7, ha="left", va="top")
    ax.set_yscale("log")
    ax.set_xlim(-10, 50)
    ax.set_ylim(1e-4, 50)
    ax.set_xlabel("Planning reserve margin (% of 1,100 MW peak)")
    ax.set_ylabel("Annual LOLP (% of hours, log scale)")
    ax.legend(loc="lower left")
    save(fig, "fig_08_02", chapter=8)

    # Figure 8.3: ELCC against penetration
    fig, ax = plt.subplots(figsize=FULL)
    pen = 100 * sizes / pk
    ax.plot(pen, 100 * el_b, marker="s", ms=3.5, color=COLORS["dark"], label="Four-hour storage")
    ax.plot(pen, 100 * el_s, marker="o", ms=3.5, color=COLORS["accent"], ls="--", label="Solar PV")
    ax.set_xlabel("Installed capacity of the new resource (% of peak load)")
    ax.set_ylabel("ELCC (% of nameplate)")
    ax.set_ylim(0, 105)
    ax.legend(loc="center right")
    save(fig, "fig_08_03", chapter=8)


def fig_b(yrs, w, wo):
    import matplotlib.pyplot as plt
    from bookstyle import save, COLORS, FULL
    _style()
    fig, ax = plt.subplots(figsize=FULL)
    x = np.arange(len(yrs))
    ax.bar(x - 0.2, w / 60, width=0.4, color=COLORS["dark"], label="All interruptions")
    ax.bar(x + 0.2, wo / 60, width=0.4, color=COLORS["gray2"], edgecolor=COLORS["gray1"], lw=0.5,
           label="Excluding major event days")
    ax.set_xticks(x, [str(y) for y in yrs])
    ax.set_ylabel("SAIDI (hours per customer per year)")
    i24 = yrs.index(2024)
    ax.annotate("2024: hurricanes", xy=(i24 - 0.2, w[i24] / 60), xytext=(i24 - 4.2, 10.4),
                fontsize=7, color=COLORS["accent"],
                arrowprops=dict(arrowstyle="-", color=COLORS["accent"], lw=0.8))
    ax.set_ylim(0, 12.5)
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_08_04", chapter=8)


BUS_XY = {18: (1.0, 10), 21: (3.0, 10), 22: (5.2, 10), 17: (1.0, 8.6), 16: (2.6, 8.2), 19: (4.2, 8.2),
          20: (5.8, 8.2), 15: (0.2, 7.4), 23: (6.8, 7.0), 14: (2.6, 6.6), 13: (5.2, 6.4),
          24: (0.2, 5.6), 11: (2.6, 5.0), 12: (4.6, 5.0), 3: (0.2, 3.6), 9: (2.6, 3.6),
          10: (4.6, 3.6), 6: (6.8, 3.6), 4: (1.4, 2.2), 5: (3.6, 2.2), 8: (5.6, 2.2),
          1: (1.0, 0.6), 2: (3.2, 0.6), 7: (6.2, 0.6)}


def fig_c(tep, gtep):
    import matplotlib.pyplot as plt
    from bookstyle import save, COLORS
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 4.4))
    for ax, res, title in ((axes[0], tep, "TEP: lines only"), (axes[1], gtep, "GTEP: lines and plants")):
        drawn = set()
        for b in BRANCHES:
            (x0, y0), (x1, y1) = BUS_XY[b[0]], BUS_XY[b[1]]
            ax.plot([x0, x1], [y0, y1], color=COLORS["gray2"], ls="-", lw=1.0, zorder=1)
            drawn.add((b[0], b[1]))
        for nb in res["built"]:
            (x0, y0), (x1, y1) = BUS_XY[nb["fr"]], BUS_XY[nb["to"]]
            ax.plot([x0, x1], [y0, y1], color=COLORS["accent"], ls="-", lw=2.6, zorder=2)
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            if (nb["fr"], nb["to"]) == (16, 17):
                mx, my = mx + 0.1, my - 0.75                 # below the line, clear of 17-21 and 17-22
            if abs(y1 - y0) < abs(x1 - x0):              # mostly horizontal: label above
                ax.text(mx, my + 0.3, f"yr {nb['year']}", fontsize=6.5, color=COLORS["accent"],
                        ha="center", va="bottom", zorder=4,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
            else:                                        # mostly vertical: label to the left
                ax.text(mx - 0.2, my, f"yr {nb['year']}", fontsize=6.5, color=COLORS["accent"],
                        ha="right", va="center", zorder=4,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
        for n, (x, y) in BUS_XY.items():
            ax.scatter([x], [y], s=55, color="white", edgecolor=COLORS["dark"], lw=0.9, zorder=3)
            ax.text(x, y, str(n), fontsize=5.5, ha="center", va="center", color=COLORS["dark"], zorder=4)
        wx, wy = BUS_XY[22]
        ax.text(wx, wy + 0.5, "Wind hub\n900 MW", fontsize=6.5, ha="center", va="bottom", color=COLORS["dark"])
        if res["newcap"]:
            for k, v in res["newcap"].items():
                if v < 1:
                    continue
                bus = int(k.split("bus ")[1].rstrip(")"))
                x, y = BUS_XY[bus]
                ax.scatter([x], [y], s=150, marker="s", facecolor="none", edgecolor=COLORS["accent"], lw=1.2, zorder=2)
                ax.text(x + (0.45 if bus == 3 else -0.45), y - 0.5, f"{k.split(' (')[0]} {v:.0f} MW",
                        fontsize=6.5, ha="left" if bus == 3 else "right", va="top", color=COLORS["accent"],
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=5)
        ax.axhline(4.3, color=COLORS["gray1"], ls=":", lw=0.8)
        ax.text(7.9, 4.45, "230 kV", fontsize=6.5, ha="right", color=COLORS["gray1"])
        ax.text(7.9, 4.15, "138 kV", fontsize=6.5, ha="right", va="top", color=COLORS["gray1"])
        ax.set_title(title)
        ax.set_xlim(-0.6, 7.9)
        ax.set_ylim(-0.6, 11.4)
        ax.axis("off")
    save(fig, "fig_08_05", chapter=8)


def fig_d(yte, pin, yood, pood, thr, m_in, m_out):
    import matplotlib.pyplot as plt
    from bookstyle import save, COLORS, FULL
    _style()
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    pin, pood = np.clip(pin, -4, None), np.clip(pood, -4, None)
    ax.scatter(yte, pin, s=6, color=COLORS["dark"], alpha=0.6,
               label=f"In training range (MAE {m_in[0]:.2f})")
    ax.scatter(yood, pood, s=8, marker="^", color=COLORS["accent"], alpha=0.6,
               label=f"Outside training range (MAE {m_out[0]:.2f})")
    lim = [-4.2, 4.2]
    ax.plot(lim, lim, color=COLORS["gray1"], lw=0.8)
    ax.axvline(thr, color=COLORS["gray1"], ls=":", lw=0.8)
    ax.axhline(thr, color=COLORS["gray1"], ls=":", lw=0.8)
    ax.text(thr + 0.08, -4.0, "LOLP 0.2 % criterion", fontsize=7, color=COLORS["gray1"])
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Exact log10 LOLE (hours per year)")
    ax.set_ylabel("Surrogate log10 LOLE")
    ax.legend(loc="upper left")
    save(fig, "fig_08_06", chapter=8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=list("ABCD"))
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--cached", action="store_true", help="Part C: redraw from the last saved solution")
    args = ap.parse_args()
    figs = not args.no_figs
    parts = dict(A=part_a, B=part_b, C=part_c, D=part_d)
    for key, fn in parts.items():
        if args.part in (None, key):
            if key == "C":
                fn(make_figs=figs, cached=args.cached)
            else:
                fn(make_figs=figs)
