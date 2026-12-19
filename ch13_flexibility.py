"""Companion script for Chapter 13, Flexibility and the demand side.

Every number quoted in the chapter's worked examples comes from this script.
Run from the repository root:

    python companion/ch13_flexibility.py            # prints results, writes figures
    python companion/ch13_flexibility.py --no-figs  # prints results only

Figures: fig_13_01 arbitrage schedule, fig_13_02 two-bus costs, fig_13_03 DLR ampacity,
fig_13_04 harmonic spectrum, fig_13_05 DR baselines, fig_13_06 forecast-error capture (sigma = stationary hourly log error).

Sections
  1. Battery arbitrage schedule (linear program, synthetic prices)
  2. Storage scheduling under price-forecast error (Monte Carlo)
  3. Two-bus network: transmission switching and FACTS
  4. Dynamic line rating with the IEEE 738-2012 steady-state heat balance
  5. HVDC pole current, loss scaling and LCC reactive demand
  6. Harmonic distortion (THD) check against CEA and IEEE 519 limits
  7. Demand response baselines: day matching versus regression (synthetic load)
  8. Data center facility load from PUE

All prices and loads are synthetic. Libraries: NumPy, SciPy, scikit-learn, Matplotlib.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))
MAKE_FIGS = "--no-figs" not in sys.argv
if MAKE_FIGS:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bookstyle import apply, save, DARK, ACCENT, MID, GRAY1, GRAY2, FULL
    apply()
    plt.rcParams["font.family"] = "DejaVu Sans"   # normal weight for print legibility
    plt.rcParams["font.weight"] = "normal"

rng = np.random.default_rng(13)

# ---------------------------------------------------------------------------
# 1. Battery arbitrage: 100 MW / 400 MWh, synthetic day-ahead prices
# ---------------------------------------------------------------------------
# Synthetic hourly price (Rs/MWh) with a solar trough at midday and an evening peak.
PRICE = np.array([4200, 3900, 3700, 3600, 3700, 4300, 5200, 5600, 4600, 3300, 2600, 2300,
                  2200, 2300, 2700, 3500, 5200, 8200, 10000, 10000, 9400, 7600, 6000, 4800], float)
P_MAX = 100.0           # MW, charge and discharge limit
E_MAX = 400.0           # MWh, nameplate energy
SOC_MIN, SOC_MAX = 0.10, 0.90
RTE = 0.8259            # AC-AC round-trip efficiency, Li-ion 2021 (PNNL-33283, Table 4.4)
ETA = np.sqrt(RTE)      # split equally between charge and discharge
E0 = 0.5 * E_MAX        # start and end at 50% SOC
DEG = 800.0             # Rs/MWh of discharged energy, assumed degradation cost


def schedule(price, deg=DEG):
    """Linear program: x = [c_0..c_23, d_0..d_23, e_0..e_23]. Maximize revenue - degradation."""
    T = len(price)
    n = 3 * T
    cost = np.concatenate([price, -price + deg, np.zeros(T)])  # minimize -(profit)
    A_eq, b_eq = [], []
    for t in range(T):
        row = np.zeros(n)
        row[2 * T + t] = 1.0                       # e_t
        row[t] = -ETA                              # - eta*c_t
        row[T + t] = 1.0 / ETA                     # + d_t/eta
        if t > 0:
            row[2 * T + t - 1] = -1.0              # - e_{t-1}
            b_eq.append(0.0)
        else:
            b_eq.append(E0)
        A_eq.append(row)
    row = np.zeros(n); row[3 * T - 1] = 1.0
    A_eq.append(row); b_eq.append(E0)              # end-of-day energy
    bounds = [(0, P_MAX)] * (2 * T) + [(SOC_MIN * E_MAX, SOC_MAX * E_MAX)] * T
    res = linprog(cost, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    c, d, e = res.x[:T], res.x[T:2 * T], res.x[2 * T:]
    return c, d, e


def profit(price, c, d, deg=DEG):
    return float(np.sum(price * (d - c)) - deg * np.sum(d))


c, d, e = schedule(PRICE)
gross = float(np.sum(PRICE * (d - c)))
net = profit(PRICE, c, d)
print("1. Battery arbitrage (100 MW / 400 MWh, RTE 82.6%)")
print(f"   one-way efficiency            {ETA:.4f}")
print(f"   energy charged / discharged   {c.sum():.1f} / {d.sum():.1f} MWh")
print(f"   charge hours                  {[t for t in range(24) if c[t] > 1]}")
print(f"   discharge hours               {[t for t in range(24) if d[t] > 1]}")
print(f"   gross margin                  Rs {gross:,.0f}")
print(f"   degradation cost              Rs {DEG * d.sum():,.0f}")
print(f"   net profit                    Rs {net:,.0f}  (Rs {net / 1e5:.2f} lakh)")
print(f"   equivalent full cycles        {d.sum() / ((SOC_MAX - SOC_MIN) * E_MAX):.2f} of usable window")
c0, d0, _ = schedule(PRICE, deg=0.0)
print(f"   without degradation cost: discharged {d0.sum():.1f} MWh, gross Rs {np.sum(PRICE * (d0 - c0)):,.0f}")
# Break-even spread: buy at p_lo, sell at p_hi; need eta^2 p_hi - p_lo - eta^2 * deg >= 0 per MWh stored
p_lo = PRICE.min()
print(f"   break-even sell price for Rs {p_lo:.0f} charge: Rs {p_lo / RTE + DEG:,.0f}/MWh")

if MAKE_FIGS:
    hrs = np.arange(24)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 4.2), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.2]})
    a1.step(hrs, PRICE / 1000, where="mid", color=DARK, label="Price")
    a1.set_ylabel("Price (Rs/kWh)")
    a1.set_title("Synthetic day-ahead price")
    a2.bar(hrs, -c, color=MID, width=0.8, label="Charge (MW)")
    a2.bar(hrs, d, color=ACCENT, width=0.8, label="Discharge (MW)")
    a2.set_ylabel("Power (MW)")
    a2.axhline(0, color=GRAY1, lw=0.6)
    ax3 = a2.twinx()
    soc = np.concatenate([[E0], e]) / E_MAX * 100
    ax3.plot(np.arange(-0.5, 24, 1), soc, color=GRAY1, ls="--", label="State of charge")
    ax3.set_ylabel("State of charge (%)")
    ax3.set_ylim(0, 100)
    ax3.grid(False)
    ax3.spines["right"].set_visible(True)
    h1, l1 = a2.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    a2.set_ylim(-120, 120)
    a2.set_xlabel("Hour of day")
    a2.set_xticks(range(0, 24, 3))
    save(fig, "fig_13_01", chapter=13)

# ---------------------------------------------------------------------------
# 2. Scheduling on a forecast: how much of the perfect-foresight profit survives?
# ---------------------------------------------------------------------------
print("\n2. Scheduling under price-forecast error (500 synthetic days per error level)")
N = 500
rows = []
for sigma in [0.05, 0.10, 0.20, 0.30]:
    cap, loss_days = [], 0
    for _ in range(N):
        # actual = forecast x lognormal-ish multiplicative error, hour-correlated by AR(1)
        z = np.zeros(24)
        for t in range(24):
            # AR(1) with stationary standard deviation sigma: innovation sd = sigma*sqrt(1-0.6^2)
            z[t] = 0.6 * z[t - 1] + rng.normal(0, 0.8 * sigma) if t else rng.normal(0, sigma)
        actual = PRICE * np.exp(z)
        cf, df, _ = schedule(PRICE)          # plan on the forecast (the PRICE curve)
        ca, da, _ = schedule(actual)         # hindsight plan on actual prices
        p_plan, p_best = profit(actual, cf, df), profit(actual, ca, da)
        cap.append(p_plan / p_best)
        loss_days += p_plan < 0
    cap = np.array(cap)
    rows.append((sigma, cap))
    print(f"   error {sigma:4.0%}: median capture {np.median(cap):.1%}, "
          f"5th percentile {np.percentile(cap, 5):.1%}, loss-making days {loss_days}/{N}")

if MAKE_FIGS:
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    bp = ax.boxplot([r[1] * 100 for r in rows], tick_labels=[f"{r[0]:.0%}" for r in rows],
                    whis=(5, 95), showfliers=False, patch_artist=True)
    for b in bp["boxes"]:
        b.set_facecolor("#F2F2F2"); b.set_edgecolor(DARK)
    for m in bp["medians"]:
        m.set_color(ACCENT)
    ax.set_xlabel("Price forecast error (standard deviation of log error per hour)")
    ax.set_ylabel("Profit captured vs hindsight (%)")
    ax.set_ylim(0, 105)
    save(fig, "fig_13_06", chapter=13)

# ---------------------------------------------------------------------------
# 3. Two-bus network: three parallel lines, cheap generator A, expensive generator B
# ---------------------------------------------------------------------------
# Load 150 MW at bus B; line reactances x, 2x, 2x; limits 50, 20, 10 MW.
# Generator costs: A = 10, B = 30 $/MWh.
LIM = np.array([50.0, 20.0, 10.0])
CA, CB, LOAD = 10.0, 30.0, 150.0


def transfer(x, closed=(1, 1, 1)):
    """Maximum A-to-B transfer for parallel lines with reactances x (DC flow)."""
    b = np.array([1 / xi if s else 0.0 for xi, s in zip(x, closed)])
    share = b / b.sum()
    return min(LIM[k] / share[k] for k in range(3) if b[k] > 0)


def cost(pa):
    return CA * pa + CB * (LOAD - pa)


cases = [("All lines, fixed", transfer([1, 2, 2])),
         ("Open line 3", transfer([1, 2, 2], (1, 1, 0))),
         ("Line 1 only", transfer([1, 2, 2], (1, 0, 0))),
         ("FACTS on line 3 (x3 = 3x)", transfer([1, 2, 3])),
         ("FACTS on line 2 (x2 = x)", transfer([1, 1, 2])),
         ("FACTS on line 1 (x1 = 0.5x)", transfer([0.5, 2, 2]))]
# Coordinated FACTS on all three lines (+/-50% range): grid search
best = (0, None)
for x1 in np.linspace(0.5, 1.5, 101):
    for x2 in np.linspace(1.0, 3.0, 101):
        for x3 in np.linspace(1.0, 3.0, 41):
            t = transfer([x1, x2, x3])
            if t > best[0] + 1e-9:
                best = (t, (x1, x2, x3))
cases.append((f"FACTS on all three", best[0]))
print("\n3. Two-bus network (load 150 MW, A = $10/MWh, B = $30/MWh)")
for name, t in cases:
    pa = min(t, LOAD)
    print(f"   {name:30s} transfer {pa:6.1f} MW   cost ${cost(pa):,.0f}/h")
print(f"   one optimum found by search: x1, x2, x3 = {', '.join(f'{v:.2f}x' for v in best[1])}")
print(f"   the chapter's setting x1 = 0.6x, x2 = 1.5x, x3 = 3x also gives {transfer([0.6, 1.5, 3.0]):.1f} MW "
      "(any reactances with admittance ratio 5:2:1 load all three lines to their limits)")
base = cost(cases[0][1])
print(f"   opening line 3 saves {100 * (base - cost(cases[1][1])) / base:.1f}%; "
      f"coordinated FACTS saves {100 * (base - cost(best[0])) / base:.1f}%")

if MAKE_FIGS:
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    names = [n for n, _ in cases]
    vals = [cost(min(t, LOAD)) for _, t in cases]
    cols = [GRAY1] + [MID] * 2 + [DARK] * 3 + [ACCENT]
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yi, v, (_, t) in zip(y, vals, cases):
        ax.text(v + 30, yi, f"${v:,.0f}/h  ({t:.0f} MW)", va="center", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlim(0, 4600)
    ax.set_xlabel("Hourly generation cost ($/h); A-to-B transfer in brackets")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_13_02", chapter=13)

# ---------------------------------------------------------------------------
# 4. Dynamic line rating, IEEE Std 738-2012 steady-state heat balance (SI form)
# ---------------------------------------------------------------------------
# Drake ACSR 795 kcmil 26/7, data from the Prysmian TransPowr ACSR datasheet:
D_IN = 1.108                                  # in
D0 = D_IN * 0.0254                            # m
R25 = 0.0219 / 304.8                          # ohm/m at 25 C (AC)
R75 = 0.0262 / 304.8                          # ohm/m at 75 C (AC)


def r_ac(tc):
    return R25 + (R75 - R25) / 50.0 * (tc - 25.0)


def ampacity(tc, ta, vw, eps=0.5, alpha=0.5, qse=1033.0, elev=0.0, phi_deg=90.0):
    """Current (A) that holds the conductor at tc (C). qse = solar flux on the conductor (W/m2)."""
    tfilm = (tc + ta) / 2
    mu = 1.458e-6 * (tfilm + 273) ** 1.5 / (tfilm + 383.4)
    rho = (1.293 - 1.525e-4 * elev + 6.379e-9 * elev ** 2) / (1 + 0.00367 * tfilm)
    kf = 2.424e-2 + 7.477e-5 * tfilm - 4.407e-9 * tfilm ** 2
    phi = np.radians(phi_deg)
    kang = 1.194 - np.cos(phi) + 0.194 * np.cos(2 * phi) + 0.368 * np.sin(2 * phi)
    nre = D0 * rho * vw / mu
    qc1 = kang * (1.01 + 1.35 * nre ** 0.52) * kf * (tc - ta)
    qc2 = kang * 0.754 * nre ** 0.6 * kf * (tc - ta)
    qcn = 3.645 * rho ** 0.5 * D0 ** 0.75 * (tc - ta) ** 1.25
    qc = max(qc1, qc2, qcn)
    qr = 17.8 * D0 * eps * (((tc + 273) / 100) ** 4 - ((ta + 273) / 100) ** 4)
    qs = alpha * qse * D0
    return np.sqrt(max(qc + qr - qs, 0) / r_ac(tc))


# Validation against the datasheet rating: 75 C conductor, 25 C ambient, 2 ft/s crosswind,
# sun, emissivity 0.5, absorptivity 0.5 -> 910 A listed.
i_check = ampacity(75, 25, 0.61)
print("\n4. Dynamic line rating, Drake ACSR, conductor limit 75 C")
print(f"   validation case (25 C, 0.61 m/s, sun): {i_check:.0f} A  (datasheet 910 A)")
static = ampacity(75, 40, 0.61)
print(f"   conservative static rating (40 C, 0.61 m/s, sun): {static:.0f} A")
for ta, vw, sun in [(40, 0.61, True), (25, 0.61, True), (25, 2.0, True), (25, 2.0, False),
                    (40, 0.2, True), (45, 0.2, True)]:
    i = ampacity(75, ta, vw, qse=1033.0 if sun else 0.0)
    print(f"   ambient {ta} C, wind {vw:4.2f} m/s, {'sun  ' if sun else 'night'}: "
          f"{i:5.0f} A ({100 * i / static:5.1f}% of static)")
i_still = ampacity(75, 40, 0.0)
print(f"   still air (natural convection), 40 C, sun: {i_still:.0f} A ({100 * i_still / static:.0f}% of static)")

if MAKE_FIGS:
    fig, ax = plt.subplots(figsize=FULL)
    vws = np.linspace(0.0, 4.0, 81)
    for ta, ls, col in [(15, ":", GRAY1), (25, "--", MID), (40, "-", DARK)]:
        ax.plot(vws, [ampacity(75, ta, v) for v in vws], ls=ls, color=col, label=f"Ambient {ta} °C, sun")
    ax.axhline(static, color=ACCENT, lw=1.2)
    ax.text(3.95, static - 70, f"Static rating {static:.0f} A (40 °C, 0.61 m/s)", color=ACCENT,
            ha="right", fontsize=7)
    ax.set_xlabel("Perpendicular wind speed (m/s)")
    ax.set_ylabel("Ampacity at 75 °C conductor (A)")
    ax.legend(loc="lower right")
    ax.set_ylim(0, 2000)
    save(fig, "fig_13_03", chapter=13)

# ---------------------------------------------------------------------------
# 5. HVDC: pole current and why +/-800 kV
# ---------------------------------------------------------------------------
P = 6000.0  # MW, bipole
print("\n5. HVDC bipole, 6,000 MW")
for vd in [800.0, 500.0, 400.0]:
    i = P / (2 * vd)
    print(f"   +/-{vd:.0f} kV: pole current {i:.2f} kA, relative I^2R loss {(i / 3.75) ** 2:.2f}")
print(f"   LCC reactive demand at 50-60% of rating: {0.5 * P:,.0f}-{0.6 * P:,.0f} Mvar")
print(f"   converter station loss per end, LCC 0.6-0.8%: {0.006 * P:.0f}-{0.008 * P:.0f} MW; VSC ~1%: {0.01 * P:.0f} MW")

# ---------------------------------------------------------------------------
# 6. THD check at a 33 kV solar plant point of connection
# ---------------------------------------------------------------------------
H = {5: 4.0, 7: 2.5, 11: 1.2, 13: 0.8}     # % of fundamental voltage (example measurement)
thd = np.sqrt(sum(v ** 2 for v in H.values()))
print("\n6. Voltage THD at 33 kV")
print(f"   THD = {thd:.2f}%  (limit 5.0%; individual limit 3.0%)")
for h, v in H.items():
    print(f"   h = {h:2d}: {v:.1f}%  {'FAIL' if v > 3.0 else 'pass'}")
thd_f = np.sqrt(sum(v ** 2 for h, v in H.items() if h != 5) + 1.0 ** 2)
print(f"   after a 5th-harmonic filter cutting V5 to 1.0%: THD {thd_f:.2f}%")

if MAKE_FIGS:
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    hs = list(H.keys()); vs = list(H.values())
    ax.bar([str(h) for h in hs], vs, color=[ACCENT if v > 3 else DARK for v in vs], width=0.55)
    ax.axhline(3.0, color=GRAY1, ls="--", lw=1)
    ax.text(3.45, 3.1, "Individual limit 3%", ha="right", fontsize=7, color=GRAY1)
    ax.set_xlabel("Harmonic order")
    ax.set_ylabel("Voltage harmonic (% of fundamental)")
    ax.set_title(f"THD = {thd:.2f}% against a 5% limit: the total passes, the 5th fails")
    ax.set_ylim(0, 5)
    save(fig, "fig_13_04", chapter=13)

# ---------------------------------------------------------------------------
# 7. Demand response baselines on synthetic commercial feeders (20 seeds)
# ---------------------------------------------------------------------------
from sklearn.ensemble import GradientBoostingRegressor

DAYS, HOURS = 120, np.arange(24)
EV_H = [15, 16, 17]                      # event window 15:00-18:00


def make_feeder(seed):
    r = np.random.default_rng(seed)
    temp, load = np.zeros((DAYS, 24)), np.zeros((DAYS, 24))
    dmax = 30 + 4 * np.sin(np.linspace(0, 3 * np.pi, DAYS)) + r.normal(0, 1.8, DAYS)
    dmax[-5:] += np.array([2.0, 3.0, 4.0, 5.0, 6.5])          # heat wave in the last five days
    for k in range(DAYS):
        temp[k] = dmax[k] - 7 + 7 * np.sin((HOURS - 9) / 24 * 2 * np.pi) + r.normal(0, 0.4, 24)
        occ = np.where((HOURS >= 9) & (HOURS <= 19), 1.0, 0.35)
        if k % 7 in (5, 6):
            occ = occ * 0.55
        cool = 0.9 * np.clip(temp[k] - 24, 0, None) * (0.5 + 0.5 * occ)
        load[k] = 20 + 25 * occ + cool + r.normal(0, 0.8, 24)
    return temp, load


WEEKDAY = np.array([k % 7 not in (5, 6) for k in range(DAYS)])


def day_matching(load, k, adjust=False):
    prior = [j for j in range(k - 1, -1, -1) if WEEKDAY[j]][:10]
    base = load[prior].mean(axis=0)
    if adjust:  # additive day-of adjustment from 12:00-14:00
        base = base + (load[k, 12:14].mean() - base[12:14].mean())
    return base


def fit_regression(temp, load):
    X = np.column_stack([np.repeat(np.arange(DAYS), 24) % 7, np.tile(HOURS, DAYS), temp.ravel()])
    train = np.repeat(np.arange(DAYS) < DAYS - 7, 24)   # train strictly before the test week
    g = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0)
    return g.fit(X[train], load.ravel()[train])


def reg_predict(g, temp, k):
    return g.predict(np.column_stack([np.full(24, k % 7), HOURS, temp[k]]))


TEST_DAYS = [k for k in range(DAYS - 7, DAYS) if WEEKDAY[k]]
NAMES = ["10 of 10", "10 of 10 + adjustment", "Regression on temperature"]
print("\n7. Demand response baselines, 15:00-18:00 window, last-week weekdays", TEST_DAYS)
mae = {n: [] for n in NAMES}
wins = 0
for seed in range(20):
    temp, load = make_feeder(100 + seed)
    g = fit_regression(temp, load)
    e = {n: [] for n in NAMES}
    for k in TEST_DAYS:
        true = load[k, EV_H]
        e[NAMES[0]].append(np.mean(day_matching(load, k)[EV_H] - true))
        e[NAMES[1]].append(np.mean(day_matching(load, k, True)[EV_H] - true))
        e[NAMES[2]].append(np.mean(reg_predict(g, temp, k)[EV_H] - true))
    for n in NAMES:
        mae[n].append(np.mean(np.abs(e[n])))
    wins += mae[NAMES[2]][-1] < mae[NAMES[1]][-1]
    if seed == 0:
        print("   seed 0 signed error per test day (MW):")
        for n in NAMES:
            print(f"     {n:28s} " + " ".join(f"{v:+5.2f}" for v in e[n]))
for n in NAMES:
    print(f"   {n:28s} mean abs error over 20 feeders {np.mean(mae[n]):4.2f} MW")
print(f"   regression beats the adjusted baseline on {wins} of 20 feeders")

# Example feeder for the figure and the settlement numbers
temp, load = make_feeder(100)
g = fit_regression(temp, load)
k = TEST_DAYS[-1]
print(f"   example feeder, day {k}: mean event-window load {load[k, EV_H].mean():.1f} MW")
true_cf = load[k, EV_H].mean()
for n, b in [(NAMES[0], day_matching(load, k)), (NAMES[1], day_matching(load, k, True)),
             (NAMES[2], reg_predict(g, temp, k))]:
    print(f"   5 MW true curtailment credited as {b[EV_H].mean() - (true_cf - 5):.2f} MW by {n}")
infl = load.copy(); infl[k, 12:14] += 3.0
print(f"   pre-event inflation of 3 MW raises the adjusted baseline by "
      f"{(day_matching(infl, k, True) - day_matching(load, k, True))[EV_H].mean():.2f} MW")

if MAKE_FIGS:
    fig, ax = plt.subplots(figsize=FULL)
    actual = load[k].copy()
    actual_ev = actual.copy(); actual_ev[EV_H] -= 5.0
    ax.axvspan(14.5, 17.5, color="#F2F2F2", zorder=0)
    ax.text(16, 22, "Event", ha="center", fontsize=7, color=GRAY1)
    ax.plot(HOURS, actual, color=GRAY1, ls=":", label="True load without event (counterfactual)")
    ax.plot(HOURS, actual_ev, color=ACCENT, label="Metered load with 5 MW curtailment")
    ax.plot(HOURS, day_matching(load, k), color=MID, ls="--", label="10-of-10 baseline")
    ax.plot(HOURS, day_matching(load, k, True), color=GRAY1, ls="-.", lw=1.0,
            label="10-of-10 with 12:00-14:00 adjustment")
    ax.plot(HOURS, reg_predict(g, temp, k), color=DARK, ls="-", lw=1.0, label="Regression baseline")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Feeder load (MW)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_ylim(20, 80)
    ax.legend(loc="upper left", fontsize=6.5)
    save(fig, "fig_13_05", chapter=13)

# ---------------------------------------------------------------------------
# 7b. Demand response in a two-hour dispatch: co-optimized vs hour-by-hour
# ---------------------------------------------------------------------------
# Synthetic system: G1 100 MW at $20/MWh, G2 30 MW at $30/MWh, G3 100 MW at $50/MWh.
# Load 140 MW in hour 1 and 90 MW in hour 2. Up to 40 MW of hour-1 load can move to hour 2.
GC = np.array([20.0, 30.0, 50.0]); GCAP = np.array([100.0, 30.0, 100.0]); LOAD2 = [140.0, 90.0]


def dispatch_cost(demand):
    """Merit-order cost of serving one hour's demand."""
    cost, rem = 0.0, demand
    for c_, cap in zip(GC, GCAP):
        q = min(cap, rem); cost += c_ * q; rem -= q
    assert rem <= 1e-9
    return cost


def two_hour(shift, dr_price):
    gen = dispatch_cost(LOAD2[0] - shift) + dispatch_cost(LOAD2[1] + shift)
    return gen + dr_price * shift, gen


shifts = np.linspace(0, 40, 401)
base_total, _ = two_hour(0, 0)
best_free = min(shifts, key=lambda x: two_hour(x, 0)[0])
best_10 = min(shifts, key=lambda x: two_hour(x, 10)[0])
# hour-by-hour: hour 1 alone sees only its own cost, so it shifts while its marginal cost exceeds $10
seq_shift = max(x for x in shifts if all(dispatch_cost(LOAD2[0] - y) + 10 * y >= dispatch_cost(LOAD2[0] - x) + 10 * x
                                         for y in shifts))
print("\n7b. Two-hour dispatch with 40 MW deferrable load")
print(f"   no DR:                         ${base_total:,.0f}")
print(f"   co-optimized, free DR:         ${two_hour(best_free, 0)[0]:,.0f} (shift {best_free:.0f} MW, "
      f"saving ${base_total - two_hour(best_free, 0)[0]:,.0f}, break-even ${(base_total - two_hour(best_free, 0)[0]) / best_free:.0f}/MWh)")
print(f"   co-optimized, DR at $10/MWh:   ${two_hour(best_10, 10)[0]:,.0f} (shift {best_10:.0f} MW)")
print(f"   hour by hour, DR at $10/MWh:   ${two_hour(seq_shift, 10)[0]:,.0f} (shift {seq_shift:.0f} MW, "
      f"generation ${two_hour(seq_shift, 10)[1]:,.0f} + DR payment ${10 * seq_shift:,.0f})")

# ---------------------------------------------------------------------------
# 8. Data center facility load
# ---------------------------------------------------------------------------
print("\n8. Data center: 100 MW of IT load")
for pue in [1.1, 1.3, 1.58]:
    print(f"   PUE {pue:.2f}: grid demand {100 * pue:.0f} MW, overhead {100 * (pue - 1):.0f} MW")

# ---------------------------------------------------------------------------
# 9. Arithmetic on published figures quoted in the chapter
# ---------------------------------------------------------------------------
print("\n9. Derived figures")
print(f"   usable energy, 400 MWh at 85% SOH, 10-90% window: {0.8 * 0.85 * 400:.0f} MWh (new: {0.8 * 400:.0f} MWh)")
print(f"   EV example: 30 kWh on a 7 kW charger takes {30 / 7:.1f} h; 100 cars x 7 kW = {100 * 7} kW")
print(f"   elasticity example: -0.1 x 20% price rise = {0.1 * 20:.0f}% of a 5,000 MW peak = {0.02 * 5000:.0f} MW")
print(f"   network reconfiguration (Ramesh and Li 2021): cost {100 * (161340 - 148231) / 161340:.1f}% lower, "
      f"curtailment {100 * (208 - 45.5) / 208:.0f}% lower")
print(f"   fast charger vs Level 2: 350 kW / 7 kW = {350 / 7:.0f} chargers")
