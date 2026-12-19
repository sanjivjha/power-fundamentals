"""Companion script for Chapter 16, Machine learning in operations.

Power Fundamentals. Rerun with:  python companion/ch16_ml_operations.py
Optional:                         python companion/ch16_ml_operations.py --quick

Worked example 16.1  Learn which lines bind in a DC optimal power flow (OPF), then solve a
                     reduced OPF that monitors only the predicted lines, check every line
                     after the solve, add back any violated limit, and re-solve. Speed-up,
                     violations, and cost are measured honestly against the full OPF on the
                     IEEE 24-bus Reliability Test System (RTS), with ratings at 60% of the
                     published values so that congestion appears, and on the IEEE 300-bus case,
                     whose published ratings do not bind, with synthetic ratings (see load_case).
Worked example 16.2  A trained ReLU network written as mixed-integer constraints (big-M) inside
                     a small commitment problem with a rate-of-change-of-frequency (RoCoF)
                     limit, and the triangle relaxation that drops the binaries.
Worked example 16.3  Drift: the same classifier tested on load levels outside its training range.

Tools: Python 3, NumPy, SciPy (HiGHS through linprog and milp), scikit-learn, pandapower,
Matplotlib. All data are public test cases or synthetic load scenarios generated here.
Every number quoted in the chapter is printed by this script (see RESULTS at the end).
Timings depend on your machine; ratios are what the chapter discusses.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "build" / "figures"))
QUICK = "--quick" in sys.argv
REPEATS = 1 if QUICK else 3              # timing repeats per test case (fastest kept)
RESULTS = {}


def rec(key, value):
    RESULTS[key] = value
    print(f"  {key}: {value}")


# ---------------------------------------------------------------------------------------
# 0. Build a DC network model from a pandapower test case
# ---------------------------------------------------------------------------------------
def load_case(name, rating_scale, synthetic=None):
    """Return a dict with PTDF, ratings, generator data, and base nodal load (MW).
    synthetic=(s, floor): replace the case ratings by max(floor, s x |base flow|), where the
    base flow comes from the cheapest dispatch with no line limits at base load. Use this for
    cases whose published ratings are missing or inconsistent."""
    import pandapower as pp
    import pandapower.networks as pn
    net = getattr(pn, name)()
    pp.rundcpp(net)
    ppc = net._ppc
    nb = ppc["bus"].shape[0]
    br = ppc["branch"].real
    br = br[br[:, 10] > 0]                       # in-service branches
    f, t, x, rate = br[:, 0].astype(int), br[:, 1].astype(int), br[:, 3], br[:, 5].copy()
    rate[rate > 1e4] = 1e9                       # treat absurd ratings as unlimited
    nl = len(f)
    lookup = net._pd2ppc_lookups["bus"]
    slack = int(lookup[net.ext_grid.bus.iloc[0]])
    # Branch-bus incidence and susceptances; PTDF with the slack column removed
    A = np.zeros((nl, nb))
    A[np.arange(nl), f] = 1.0
    A[np.arange(nl), t] = -1.0
    b = 1.0 / x
    Bbus = A.T @ (b[:, None] * A)
    keep = [i for i in range(nb) if i != slack]
    ptdf = np.zeros((nl, nb))
    ptdf[:, keep] = (b[:, None] * A[:, keep]) @ np.linalg.inv(Bbus[np.ix_(keep, keep)])
    ptdf *= 1.0                                  # MW per MW (per-unit base cancels)
    # Generators: gen, sgen, ext_grid with costs from poly_cost (linearized at half output)
    gens = []
    for et, tab in (("gen", net.gen), ("sgen", net.sgen), ("ext_grid", net.ext_grid)):
        for idx, row in tab.iterrows():
            pmax = float(row.get("max_p_mw", np.nan))
            if not np.isfinite(pmax) or pmax <= 0 or not row.get("in_service", True):
                continue
            pc = net.poly_cost[(net.poly_cost.et == et) & (net.poly_cost.element == idx)]
            c1 = float(pc.cp1_eur_per_mw.iloc[0]) if len(pc) else 50.0
            c2 = float(pc.cp2_eur_per_mw2.iloc[0]) if len(pc) else 0.0
            gens.append((int(lookup[row.bus]), pmax, c1 + c2 * pmax))
    gbus = np.array([g[0] for g in gens])
    pmax = np.array([g[1] for g in gens])
    cost = np.array([g[2] for g in gens])
    cost = cost + 0.01 * np.arange(len(cost))   # break exact ties so labels are well defined
    pd_base = np.zeros(nb)
    for _, row in net.load.iterrows():
        if row.in_service:
            pd_base[int(lookup[row.bus])] += row.p_mw * row.scaling
    load_buses = np.where(pd_base > 0)[0]
    Cg = np.zeros((nb, len(gens)))
    Cg[gbus, np.arange(len(gens))] = 1.0
    finite = rate < 1e8
    case = dict(name=name, nb=nb, nl=nl, ptdf=ptdf, G=ptdf @ Cg, rate=rate * rating_scale,
                finite=finite, pmax=pmax, cost=cost, pd_base=pd_base, load_buses=load_buses,
                ng=len(gens))
    if synthetic:
        sfac, floor = synthetic
        _, _, f0, _ = solve_dcopf(case, pd_base, np.array([], dtype=int))
        case["rate"] = np.maximum(floor, sfac * np.abs(f0))
        case["finite"] = np.ones(nl, bool)
    return case


def scenarios(case, n, rng, alpha=0.10, beta=0.04, shift=0.0):
    """Demand = base x (1 + alpha) x (1 + beta): one alpha per scenario, one beta per bus.
    The same randomized-profile recipe as Ramesh and Li (2024), applied to one interval."""
    a = rng.uniform(-alpha, alpha, size=(n, 1)) + shift
    bb = rng.uniform(-beta, beta, size=(n, case["nb"]))
    return case["pd_base"][None, :] * (1 + a) * (1 + bb)


def solve_dcopf(case, pd, monitored):
    """DC OPF in PTDF form: min c'Pg  s.t. sum Pg = sum Pd, |PTDF(Cg Pg - Pd)| <= F on the
    monitored lines, 0 <= Pg <= Pmax. Returns (Pg, cost, flows, seconds) or None if infeasible."""
    G = case["G"][monitored]
    base = case["ptdf"][monitored] @ pd
    F = case["rate"][monitored]
    A_ub = np.vstack([G, -G]) if monitored.size else None
    b_ub = np.concatenate([F + base, F - base]) if monitored.size else None
    t0 = time.perf_counter()
    res = linprog(case["cost"], A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, case["ng"])),
                  b_eq=[pd.sum()], bounds=list(zip(np.zeros(case["ng"]), case["pmax"])),
                  method="highs")
    dt = time.perf_counter() - t0
    if res.status != 0:
        return None
    pg = res.x
    flows = case["G"] @ pg - case["ptdf"] @ pd
    return pg, float(case["cost"] @ pg), flows, dt


def loading(case, flows):
    return np.abs(flows) / case["rate"]


def reduced_with_check(case, pd, monitored, tol=1e-6):
    """Solve the reduced OPF, check every line, add violated limits back, and re-solve until
    nothing is violated (constraint generation). Returns cost, rounds, first-pass violations,
    and total seconds including the post-solve flow check."""
    mon = np.array(sorted(set(monitored.tolist())), dtype=int)
    t0 = time.perf_counter()
    rounds, first_viol = 0, None
    while True:
        out = solve_dcopf(case, pd, mon)
        rounds += 1
        pg, c, flows, _ = out
        over = np.where((loading(case, flows) > 1 + tol) & case["finite"])[0]
        if first_viol is None:
            first_viol = over.size
            first_cost = c
        if over.size == 0:
            break
        mon = np.union1d(mon, over)
    return dict(cost=c, first_cost=first_cost, rounds=rounds, first_viol=first_viol,
                secs=time.perf_counter() - t0, n_mon=mon.size)


def problem_sizes(T=24):
    """Table 16.2: binaries 2*Ng*T, base-case line limits 2*Nk*T, N-1 limits 2*Nk*(Nk-1)*T.
    Unit and line counts of the test systems as listed in the course material (U11-L01)."""
    print("\n== Table 16.2: size of a day-ahead security-constrained unit commitment ==")
    systems = [("IEEE 24-bus", 24, 33, 38), ("IEEE 73-bus", 73, 99, 117),
               ("IEEE 118-bus", 118, 54, 186), ("SC 500-bus", 500, 90, 597),
               ("Polish 2,383-bus", 2383, 327, 2895)]
    for nm, nb, ng, nk in systems:
        b, base, n1 = 2 * ng * T, 2 * nk * T, 2 * nk * (nk - 1) * T
        print(f"  {nm:18s} binaries {b:>7,}  base-case limits {base:>8,}  N-1 limits {n1:>13,}")
        RESULTS[f"size.{nm}.n1"] = n1


# ---------------------------------------------------------------------------------------
# 1. Worked example 16.1: learn binding lines, then reduced OPF
# ---------------------------------------------------------------------------------------
def example_reduced_opf(name, rating_scale, n_train, n_test, seed=16, threshold=0.90,
                        p_keep=0.20, synthetic=None):
    print(f"\n== Worked example 16.1 on {name} (ratings x {rating_scale}, synthetic {synthetic}) ==")
    rng = np.random.default_rng(seed)
    case = load_case(name, rating_scale, synthetic)
    rec(f"{name}.buses", case["nb"])
    rec(f"{name}.branches", case["nl"])
    rec(f"{name}.generators", case["ng"])
    rec(f"{name}.base_load_MW", round(case["pd_base"].sum(), 1))
    all_lines = np.where(case["finite"])[0]
    rec(f"{name}.full_constraint_rows", 2 * all_lines.size)

    # Offline: solve many full OPFs and label lines that reach the loading threshold
    pd_all = scenarios(case, n_train + n_test, rng)
    X, Y, costs, kept = [], [], [], []
    for pd in pd_all:
        out = solve_dcopf(case, pd, all_lines)
        if out is None:                          # load cannot be served within line limits
            continue
        pg, c, flows, dt = out
        kept.append(pd)
        X.append(pd[case["load_buses"]])
        Y.append(loading(case, flows) >= threshold - 1e-9)
        costs.append(c)
    X, Y, costs = np.array(X), np.array(Y), np.array(costs)
    rec(f"{name}.feasible_scenarios", f"{len(X)} of {len(pd_all)}")
    n_tr = int(round(len(X) * n_train / (n_train + n_test)))
    Xtr, Ytr, Xte, Yte = X[:n_tr], Y[:n_tr], X[n_tr:], Y[n_tr:]
    pd_te = np.array(kept[n_tr:])
    rec(f"{name}.train_test_split", f"{len(Xtr)} / {len(Xte)}")
    freq = Ytr.mean(axis=0)
    rec(f"{name}.lines_ever_critical_train", int((freq > 0).sum()))
    rec(f"{name}.mean_critical_per_case", round(float(Ytr.sum(axis=1).mean()), 2))
    rec(f"{name}.share_lines_never_critical_pct", round(100 * float((freq == 0).mean()), 1))

    # Train a multi-label classifier only on lines that are sometimes critical; lines that
    # never reach the threshold in training are predicted "not critical" (a pre-ML filter)
    var = np.where((freq > 0) & (freq < 1))[0]
    always = np.where(freq == 1)[0]
    scaler = StandardScaler().fit(Xtr)
    clf = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=600, random_state=seed)
    t0 = time.perf_counter()
    clf.fit(scaler.transform(Xtr), Ytr[:, var].astype(int))
    rec(f"{name}.train_seconds", round(time.perf_counter() - t0, 2))

    def predict(Xs):
        P = np.zeros((len(Xs), case["nl"]))
        if var.size:
            pr = clf.predict_proba(scaler.transform(Xs))
            P[:, var] = pr[:, 1:2] if var.size == 1 else pr
        P[:, always] = 1.0
        return P

    P = predict(Xte)
    pred = P >= p_keep
    tp = (pred & Yte).sum()
    rec(f"{name}.recall_critical_pct", round(100 * tp / max(Yte.sum(), 1), 2))
    rec(f"{name}.precision_critical_pct", round(100 * tp / max(pred.sum(), 1), 2))
    rec(f"{name}.cases_with_missed_critical_line_pct",
        round(100 * float(((~pred) & Yte).any(axis=1).mean()), 2))

    # Online comparison on the test set
    hist = np.where(freq > 0)[0]                  # non-ML baseline: lines ever critical
    rows = {"full": [], "ml": [], "hist": [], "none": []}
    def best_of(fn, n=REPEATS):
        """Run fn n times; keep the result of the fastest run to damp timing noise."""
        outs = [fn() for _ in range(n)]
        return min(outs, key=lambda r: r["secs"])

    def ml_pipeline(k, pd):
        t0 = time.perf_counter()
        mon = np.where(predict(Xte[k:k + 1])[0] >= p_keep)[0]
        t_pred = time.perf_counter() - t0
        r = reduced_with_check(case, pd, mon)
        r["secs"] += t_pred
        return r

    def full_pipeline(pd):
        t0 = time.perf_counter()
        full = solve_dcopf(case, pd, all_lines)
        return dict(cost=full[1], secs=time.perf_counter() - t0, rounds=1, first_viol=0,
                    n_mon=all_lines.size, first_cost=full[1])

    for k, pd in enumerate(pd_te):
        rows["full"].append(best_of(lambda: full_pipeline(pd)))
        rows["ml"].append(best_of(lambda: ml_pipeline(k, pd)))
        rows["hist"].append(best_of(lambda: reduced_with_check(case, pd, hist)))
        rows["none"].append(best_of(lambda: reduced_with_check(case, pd, np.array([], int))))

    summary = {}
    tf = np.median([r["secs"] for r in rows["full"]])
    for key, lab in (("full", "Full OPF"), ("ml", "ML monitor set"),
                     ("hist", "Historical set"), ("none", "No line limits")):
        rs = rows[key]
        s = dict(
            label=lab,
            rows=2 * np.mean([r["n_mon"] for r in rs]) if key != "none" else 0,
            first_viol_cases_pct=100 * np.mean([r["first_viol"] > 0 for r in rs]),
            mean_rounds=np.mean([r["rounds"] for r in rs]),
            median_ms=1000 * np.median([r["secs"] for r in rs]),
            speedup=tf / np.median([r["secs"] for r in rs]),
            cost_gap_pct=100 * np.max([abs(r["cost"] - f["cost"]) / f["cost"]
                                       for r, f in zip(rs, rows["full"])]),
            first_cost_under_pct=100 * np.mean([(f["cost"] - r["first_cost"]) / f["cost"]
                                                for r, f in zip(rs, rows["full"])]),
        )
        summary[key] = s
        print(f"  {lab:16s} rows={s['rows']:7.1f}  first-pass violations in "
              f"{s['first_viol_cases_pct']:5.1f}% of cases  rounds={s['mean_rounds']:.2f}  "
              f"median={s['median_ms']:.2f} ms  speed-up={s['speedup']:.2f}x  "
              f"max final cost gap={s['cost_gap_pct']:.4f}%  "
              f"first-pass cost under by {s['first_cost_under_pct']:.3f}%")
        for k2 in ("rows", "first_viol_cases_pct", "mean_rounds", "median_ms", "speedup",
                   "cost_gap_pct", "first_cost_under_pct"):
            RESULTS[f"{name}.{key}.{k2}"] = round(float(s[k2]), 4)
    return dict(case=case, freq=freq, summary=summary, clf=clf, scaler=scaler, var=var,
                always=always, predict=predict, p_keep=p_keep, threshold=threshold)


# ---------------------------------------------------------------------------------------
# 2. Worked example 16.3: drift, the same classifier on load levels it never saw
# ---------------------------------------------------------------------------------------
def example_drift(res, shifts, n=200, seed=99):
    print("\n== Worked example 16.3: load-level drift ==")
    case, predict, p_keep, thr = res["case"], res["predict"], res["p_keep"], res["threshold"]
    rng = np.random.default_rng(seed)
    all_lines = np.where(case["finite"])[0]
    out = []
    for s in shifts:
        pd_s = scenarios(case, n, rng, shift=s)
        miss, viol, rounds, feas = [], [], [], 0
        for pd in pd_s:
            full = solve_dcopf(case, pd, all_lines)
            if full is None:
                continue
            feas += 1
            y = loading(case, full[2]) >= thr - 1e-9
            mon = np.where(predict(pd[case["load_buses"]][None, :])[0] >= p_keep)[0]
            pred = np.zeros(case["nl"], bool)
            pred[mon] = True
            miss.append(((~pred) & y).any())
            r = reduced_with_check(case, pd, mon)
            viol.append(r["first_viol"] > 0)
            rounds.append(r["rounds"])
        row = (s, feas, 100 * np.mean(miss), 100 * np.mean(viol), np.mean(rounds))
        out.append(row)
        print(f"  load shift {s:+.2f}: feasible {feas}/{n}, cases with a missed critical "
              f"line {row[2]:.1f}%, first-pass violations {row[3]:.1f}%, mean rounds {row[4]:.2f}")
        RESULTS[f"drift.{s:+.2f}.missed_pct"] = round(row[2], 2)
        RESULTS[f"drift.{s:+.2f}.viol_pct"] = round(row[3], 2)
        RESULTS[f"drift.{s:+.2f}.rounds"] = round(row[4], 3)
    return out


# ---------------------------------------------------------------------------------------
# 3. Worked example 16.2: a ReLU network as MILP constraints
# ---------------------------------------------------------------------------------------
def example_relu_milp(seed=7):
    print("\n== Worked example 16.2: ReLU network embedded in a commitment MILP ==")
    # 3a. One neuron, big-M bounds L = -3, U = 7 (the bounds behind the course example)
    L, U = -3.0, 7.0
    for z in (3.0, -2.0):
        lo = max(0.0, z)
        hi = U * (z - L) / (U - L)
        print(f"  z = {z:+.1f}: exact a = {max(0, z):.1f}; triangle relaxation allows "
              f"{lo:.1f} <= a <= {hi:.1f}")
        RESULTS[f"relu.z{z:+.0f}.relax_hi"] = round(hi, 2)
    rec("relu.extra_binaries_2x32x24", 2 * 32 * 24)

    # 3b. Toy RoCoF-constrained commitment: five synchronous units and one inverter plant.
    #     True physics (system-equivalent swing equation, Chapter 9):
    #     RoCoF = dP_loss * f0 / (2 * H_sys)   with H_sys = sum(H_i * S_i) on-line (MW s)
    f0 = 50.0
    units = dict(  # name: (Pmin, Pmax MW, cost $/MWh, no-load $/h, H s, S MVA)
        A=(150, 400, 20, 900, 4.0, 450), B=(120, 300, 28, 700, 5.0, 350),
        C=(60, 200, 40, 500, 6.0, 230), D=(40, 150, 55, 300, 6.5, 170),
        E=(20, 100, 80, 200, 7.0, 115))
    names = list(units)
    pmin = np.array([units[k][0] for k in names], float)
    pmax = np.array([units[k][1] for k in names], float)
    mc = np.array([units[k][2] for k in names], float)
    nl = np.array([units[k][3] for k in names], float)
    HS = np.array([units[k][4] * units[k][5] for k in names], float)
    demand, solar = 700.0, 350.0               # MW; solar at zero marginal cost, no inertia
    dP = 200.0                                 # design contingency: loss of a 200 MW infeed
    limit = 1.0                                # Hz/s RoCoF limit

    def true_rocof(u):
        return dP * f0 / (2.0 * float(HS @ u))

    # Train a small ReLU regressor on random commitments: inputs u (0/1), output RoCoF
    rng = np.random.default_rng(seed)
    Utr = rng.integers(0, 2, size=(4000, 5)).astype(float)
    Utr = Utr[Utr.sum(axis=1) > 0]
    ytr = np.array([true_rocof(u) for u in Utr])
    keep = ytr < 4.0                           # drop absurd one-small-unit cases
    Utr, ytr = Utr[keep], ytr[keep]
    net = MLPRegressor(hidden_layer_sizes=(8,), activation="relu", max_iter=4000,
                       random_state=seed, learning_rate_init=0.01).fit(Utr, ytr)
    W1, b1 = net.coefs_[0], net.intercepts_[0]
    W2, b2 = net.coefs_[1][:, 0], net.intercepts_[1][0]
    allu = np.array([[int(c) for c in f"{i:05b}"] for i in range(1, 32)], float)
    allu = allu[np.array([true_rocof(u) for u in allu]) < 4.0]
    err = np.abs(net.predict(allu) - np.array([true_rocof(u) for u in allu]))
    rec("relu.surrogate_mae_Hz_per_s", round(float(err.mean()), 4))
    rec("relu.surrogate_max_err_Hz_per_s", round(float(err.max()), 4))

    # Big-M bounds per hidden neuron from interval arithmetic over u in [0,1]^5
    Lh = b1 + np.minimum(W1, 0).sum(axis=0)
    Uh = b1 + np.maximum(W1, 0).sum(axis=0)

    def solve(mode, margin=0.0):
        """Variables: u(5, bin), p(5), s (solar used), z(8), a(8), q(8, bin for exact)."""
        nh = 8
        nv = 5 + 5 + 1 + nh + nh + nh
        iu, ip, isol = 0, 5, 10
        iz, ia, iq = 11, 11 + nh, 11 + 2 * nh
        c = np.zeros(nv)
        c[iu:iu + 5], c[ip:ip + 5] = nl, mc
        rows, lo, hi = [], [], []

        def add(coef, l, h):
            r = np.zeros(nv)
            for i, v in coef.items():
                r[i] = v
            rows.append(r)
            lo.append(l)
            hi.append(h)
        add({**{ip + i: 1 for i in range(5)}, isol: 1}, demand, demand)
        for i in range(5):
            add({ip + i: 1, iu + i: -pmin[i]}, 0, np.inf)
            add({ip + i: 1, iu + i: -pmax[i]}, -np.inf, 0)
        if mode == "true":                      # exact physics: HS'u >= dP f0 / (2 limit)
            add({iu + i: HS[i] for i in range(5)}, dP * f0 / (2 * limit), np.inf)
        if mode in ("exact", "relax"):
            for j in range(nh):                 # z_j = W1[:, j]'u + b1_j
                add({iz + j: 1, **{iu + i: -W1[i, j] for i in range(5)}}, b1[j], b1[j])
                add({ia + j: 1, iz + j: -1}, 0, np.inf)          # a >= z
                if mode == "exact":             # a <= z - L(1-q),  a <= U q
                    add({ia + j: 1, iz + j: -1, iq + j: -Lh[j]}, -np.inf, -Lh[j])
                    add({ia + j: 1, iq + j: -Uh[j]}, -np.inf, 0)
                elif Lh[j] >= 0:                # always active: a = z exactly
                    add({ia + j: 1, iz + j: -1}, -np.inf, 0)
                elif Uh[j] <= 0:                # always inactive: a = 0 exactly
                    add({ia + j: 1}, -np.inf, 0)
                else:                           # triangle: a <= U(z - L)/(U - L)
                    s = Uh[j] / (Uh[j] - Lh[j])
                    add({ia + j: 1, iz + j: -s}, -np.inf, -s * Lh[j])
            add({**{ia + j: W2[j] for j in range(nh)}}, -np.inf, limit - margin - b2)
        lb = np.zeros(nv)
        ub = np.full(nv, np.inf)
        ub[iu:iu + 5] = 1
        ub[isol] = solar
        lb[iz:iz + nh] = np.minimum(Lh, 0) - 1
        ub[iz:iz + nh] = np.maximum(Uh, 0) + 1
        ub[iq:iq + nh] = 1
        integ = np.zeros(nv)
        integ[iu:iu + 5] = 1
        if mode == "exact":
            integ[iq:iq + nh] = 1
        t0 = time.perf_counter()
        r = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi),
                 integrality=integ, bounds=Bounds(lb, ub))
        dt = time.perf_counter() - t0
        u = np.round(r.x[iu:iu + 5])
        pred = float(net.predict(u[None, :])[0])
        n_bin = int(5 + (nh if mode == "exact" else 0))
        return dict(mode=mode, cost=r.fun, u="".join(str(int(v)) for v in u),
                    on=",".join(n for n, v in zip(names, u) if v), true=true_rocof(u),
                    pred=pred, solar=r.x[isol], secs=dt, binaries=n_bin)

    out = {}
    for mode, margin in (("none", 0.0), ("true", 0.0), ("exact", 0.0), ("exact", 0.1),
                         ("relax", 0.0)):
        r = solve(mode, margin)
        if margin:
            mode = f"{mode}_margin{margin}"
        out[mode] = r
        print(f"  {mode:15s} units on {r['on']:10s} cost ${r['cost']:8.0f}/h  solar {r['solar']:5.0f} MW"
              f"  true RoCoF {r['true']:.3f} Hz/s  NN RoCoF {r['pred']:.3f}  binaries {r['binaries']}")
        for k in ("cost", "true", "pred", "solar", "binaries"):
            RESULTS[f"relu.{mode}.{k}"] = round(float(r[k]), 3)
        RESULTS[f"relu.{mode}.on"] = r["on"]
    return out


# ---------------------------------------------------------------------------------------
# 4. Figures
# ---------------------------------------------------------------------------------------
def figures(res24, res300, drift, relu):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from bookstyle import apply, save, COLORS, FULL
    apply()
    D, A, M, G1, G2, F = (COLORS[k] for k in ("dark", "accent", "mid", "gray1", "gray2", "fill"))

    def box(ax, x, y, w, h, text, edge=D, fill=F, size=7.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    linewidth=1.0, edgecolor=edge, facecolor=fill))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                color="black", fontweight="bold" if bold else "normal", wrap=True)

    def arrow(ax, x0, y0, x1, y1, color=D, text=None, style="-|>"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.3))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.03, text, ha="center", fontsize=6.5, color=G1)

    # Figure 16.1: offline/online pipeline with the check-and-add-back loop
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.96, "Offline (once per network model)", fontsize=8, color=D, fontweight="bold")
    ax.text(0.0, 0.50, "Online (every operating point)", fontsize=8, color=D, fontweight="bold")
    bw, gap = 0.205, 0.06
    xs = [i * (bw + gap) for i in range(4)]
    off = ["Sample load\nscenarios", "Solve full OPF\nfor each", "Label lines at\n≥ 90% loading",
           "Train classifier\n(loads → lines)"]
    on = ["New load\nforecast", "Predict critical\nlines", "Solve reduced OPF\n(predicted lines)",
          "Check flows on\nall lines"]
    for i, (a_, b_) in enumerate(zip(off, on)):
        box(ax, xs[i], 0.66, bw, 0.22, a_)
        box(ax, xs[i], 0.20, bw, 0.22, b_, edge=A if i == 3 else D)
        if i < 3:
            arrow(ax, xs[i] + bw + 0.004, 0.77, xs[i + 1] - 0.004, 0.77)
            arrow(ax, xs[i] + bw + 0.004, 0.31, xs[i + 1] - 0.004, 0.31)
    arrow(ax, xs[3] + bw / 2, 0.655, xs[1] + bw / 2, 0.425, color=G1)
    ax.text(0.70, 0.49, "trained model", fontsize=7, color=G1, ha="left", va="center")
    ax.annotate("", xy=(xs[2] + bw / 2, 0.195), xytext=(xs[3] + bw / 2, 0.195),
                arrowprops=dict(arrowstyle="-|>", color=A, lw=1.3,
                                connectionstyle="arc3,rad=-0.45"))
    ax.text((xs[2] + xs[3] + bw) / 2, 0.02, "violation: add the line back and re-solve",
            fontsize=7, color=A, ha="center")
    save(fig, "fig_16_01", chapter=16)

    # Figure 16.2: how often each line is critical in training (24-bus)
    freq = res24["freq"] * 100
    order = np.argsort(-freq)
    fig, ax = plt.subplots(figsize=FULL)
    colors = [D if f > 0 else G2 for f in freq[order]]
    ax.bar(np.arange(len(freq)), freq[order], color=colors, width=0.75)
    zero = np.where(freq[order] == 0)[0]
    ax.plot(zero, np.zeros(zero.size), "o", color=G1, ms=2.5, clip_on=False)
    ax.set_xlabel("Branch, sorted by how often it is critical (IEEE 24-bus RTS)")
    ax.set_ylabel("Training cases at ≥ 90% loading (%)")
    ax.set_xticks([])
    nz = int((freq > 0).sum())
    ax.axvline(nz - 0.5, color=A, lw=1.0, ls="--")
    ax.text(nz + 0.5, max(freq) * 0.85,
            f"{len(freq) - nz} of {len(freq)} branches never reach 90%\n"
            "in any training case", color=A, fontsize=7.5, va="top")
    save(fig, "fig_16_02", chapter=16)

    # Figure 16.3: speed-up and first-pass violations, two cases
    fig, axs = plt.subplots(1, 2, figsize=FULL)
    keys = ["ml", "hist", "none"]
    labs = ["ML monitor set", "Historical set", "No line limits"]
    w = 0.38
    for j, (res, nm) in enumerate(((res24, "24-bus"), (res300, "300-bus"))):
        s = res["summary"]
        x = np.arange(len(keys)) + (j - 0.5) * w
        axs[0].bar(x, [s[k]["speedup"] for k in keys], width=w,
                   color=[D, M][j], label=nm)
        axs[1].bar(x, [s[k]["first_viol_cases_pct"] for k in keys], width=w,
                   color=[D, M][j], label=nm)
    for ax in axs:
        ax.grid(axis="x", visible=False)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.1f", fontsize=6.5, padding=1.5)
    for ax, yl in zip(axs, ("End-to-end speed-up vs full OPF (x)",
                            "Cases with a violation before the check (%)")):
        ax.set_xticks(np.arange(len(keys)))
        ax.set_xticklabels(labs, fontsize=6.5)
        ax.set_ylabel(yl)
    axs[0].axhline(1.0, color=A, lw=1.0, ls="--", label="break-even")
    axs[0].legend(handles=[axs[0].get_lines()[-1]], loc="upper right")
    axs[1].legend(loc="upper left")
    save(fig, "fig_16_03", chapter=16)

    # Figure 16.4: ReLU exact versus triangle relaxation
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    L, U = -3.0, 7.0
    z = np.linspace(L, U, 200)
    ax.fill_between(z, np.maximum(0, z), U * (z - L) / (U - L), color=F, edgecolor=G2,
                    label="Triangle relaxation (no binary)")
    ax.plot(z, np.maximum(0, z), color=D, lw=1.8, label="Exact ReLU, a = max(0, z)")
    ax.plot([3, 3], [3, 4.2], color=A, lw=2.0)
    ax.plot([3], [3], "o", color=D, ms=4)
    ax.annotate("at z = 3 the relaxation\nallows 3 ≤ a ≤ 4.2", xy=(3.05, 3.6), xytext=(4.2, 1.6),
                color=A, fontsize=7, va="center",
                arrowprops=dict(arrowstyle="-", color=A, lw=0.8))
    ax.set_xlabel("Pre-activation z (bounds L = −3, U = 7)")
    ax.set_ylabel("Activation a")
    ax.legend(loc="upper left")
    save(fig, "fig_16_04", chapter=16)

    # Figure 16.5: plan-solve-verify copilot loop
    fig, ax = plt.subplots(figsize=(6.0, 2.0))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1)
    ax.axis("off")
    steps = ["Operator\nasks", "LLM planner\nproposes actions", "Solver computes\n(power flow, OPF)",
             "Validator checks\nlimits, N-1", "Operator\ndecides"]
    bw, gap = 0.165, 0.044
    xs = [i * (bw + gap) for i in range(5)]
    for i, st in enumerate(steps):
        box(ax, xs[i], 0.38, bw, 0.38, st, edge=A if i == 3 else D)
        if i < 4:
            arrow(ax, xs[i] + bw + 0.003, 0.57, xs[i + 1] - 0.003, 0.57)
    ax.annotate("", xy=(xs[1] + bw / 2, 0.37), xytext=(xs[3] + bw / 2, 0.37),
                arrowprops=dict(arrowstyle="-|>", color=A, lw=1.3,
                                connectionstyle="arc3,rad=-0.35"))
    ax.text((xs[1] + xs[3] + bw) / 2, 0.02, "fail: roll back the sandbox copy and re-plan",
            color=A, fontsize=7, ha="center")
    ax.text(0.5, 0.92, "Every MW and kV value shown to the operator comes from the solver, "
            "not from the language model", ha="center", fontsize=7.5, color=D)
    save(fig, "fig_16_05", chapter=16)

    fig_drift(drift)


def fig_drift(drift):
    """Figure 16.6 from the rows returned by example_drift: (shift, feasible, missed %, viol %, rounds)."""
    import matplotlib.pyplot as plt
    from bookstyle import apply, save, COLORS, FULL
    apply()
    D, A, M, G1 = (COLORS[k] for k in ("dark", "accent", "mid", "gray1"))
    fig, ax = plt.subplots(figsize=FULL)
    sh = [100 * d[0] for d in drift]
    ax.plot(sh, [d[2] for d in drift], "o-", color=D, label="Missed critical line")
    ax.plot(sh, [d[3] for d in drift], "s--", color=M,
            label="Violation before check")
    ax.axvline(0, color=A, lw=1.0, ls="--")
    ax.text(0.5, 0.6 * max(d[2] for d in drift), "test range = training range",
            fontsize=7, color=A, ha="left")
    for d in drift:
        if d[0] > 0.10:
            ax.text(100 * d[0], 2.6, f"{d[1]} of 200\nservable", ha="center", va="top",
                    fontsize=6.5, color=G1)
    ax.set_xlim(-12, 23)
    ax.set_xlabel("Shift of the test load range from the training range (%); each spans 20 points")
    ax.set_ylabel("Test cases (%)")
    ax.legend(loc="upper left")
    save(fig, "fig_16_06", chapter=16)

def main():
    n_tr, n_te = (600, 150) if QUICK else (2000, 400)
    problem_sizes()
    res24 = example_reduced_opf("case24_ieee_rts", rating_scale=0.60, n_train=n_tr, n_test=n_te)
    res300 = example_reduced_opf("case300", rating_scale=1.0, synthetic=(1.3, 300.0),
                                 n_train=n_tr // 2, n_test=n_te // 2)
    drift = example_drift(res24, shifts=[-0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20])
    relu = example_relu_milp()
    figures(res24, res300, drift, relu)
    print("\nRESULTS")
    for k, v in RESULTS.items():
        print(f"{k} = {v}")


if __name__ == "__main__":
    main()
