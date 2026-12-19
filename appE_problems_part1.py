"""Companion code for the online instructor pack (online/instructor-pack.md), practice problems with answers (Power Fundamentals).

Part 1: problems for Chapters 2, 4, 5, and 6. One function per problem; each prints the
final answers quoted in the appendix. Run it from the repository root:

    python companion/appE_problems_part1.py            # every problem
    python companion/appE_problems_part1.py E.4.7      # one problem

All data are synthetic teaching values stated in the problem text. The script needs
NumPy and SciPy only.
"""
import itertools
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, brentq, fsolve, linprog, milp

DEG = 180.0 / np.pi
SQ3 = np.sqrt(3.0)


def polar(z):
    return f"{abs(z):.4f} at {np.angle(z) * DEG:.2f} deg"


def head(tag, title):
    print(f"\n=== {tag}  {title} ===")


# =============================================================== Chapter 2
def e_2_1():
    head("E.2.1", "Change of base for a generator reactance")
    x_old, s_old, v_old = 0.27, 247.0, 15.75
    s_new, v_new = 100.0, 16.5
    x_new = x_old * (v_old / v_new) ** 2 * (s_new / s_old)
    zb = v_new ** 2 / s_new
    ib = s_new / (SQ3 * v_new)
    print(f"X'd on 100 MVA, 16.5 kV = {x_new:.4f} pu")
    print(f"Zbase = {zb:.4f} ohm, Ibase = {ib:.3f} kA, X'd = {x_new * zb:.4f} ohm")


def e_2_2():
    head("E.2.2", "Surge impedance loading of a 400 kV triple-bundle line")
    x, b, length, v = 0.270, 4.28e-6, 240.0, 400.0
    zc = np.sqrt(x / b)
    sil = v ** 2 / zc
    qc = v ** 2 * b * length
    p30 = v ** 2 * 0.5 / (x * length)
    print(f"Zc = {zc:.1f} ohm, SIL = {sil:.0f} MW, charging = {qc:.0f} Mvar")
    print(f"Angle limit at 30 deg = {p30:.0f} MW = {p30 / sil:.2f} x SIL")


def e_2_3():
    head("E.2.3", "Transformer impedance in ohms and per unit")
    s, vh, vl, z, loss = 160.0, 220.0, 132.0, 0.125, 0.0035
    zh, zl = z * vh ** 2 / s, z * vl ** 2 / s
    r = loss
    x = np.sqrt(z ** 2 - r ** 2)
    print(f"Z at 220 kV = {zh:.2f} ohm, at 132 kV = {zl:.2f} ohm, on 100 MVA = {z * 100 / s:.4f} pu")
    print(f"R = {r:.4f} pu, X = {x:.4f} pu, X/R = {x / r:.1f}, "
          f"full-load efficiency at unity pf (load loss only) = {100 / (1 + r):.2f}%")


def e_2_4():
    head("E.2.4", "One machine on an infinite bus, loss of one of two lines")
    e, v, xd, xt, xl, pm = 1.15, 1.0, 0.25, 0.12, 0.50, 1.0
    for name, xline in (("both lines", xl / 2), ("one line", xl)):
        xtot = xd + xt + xline
        pmax = e * v / xtot
        delta = np.arcsin(pm / pmax) * DEG
        print(f"{name}: X = {xtot:.3f} pu, Pmax = {pmax:.3f} pu, delta = {delta:.1f} deg, "
              f"margin = {100 * (pmax / pm - 1):.1f}%")
    xcrit = e * v / pm - xd - xt
    print(f"Largest single-line reactance with an operating point at 1.0 pu = {xcrit:.3f} pu")


def e_2_5():
    head("E.2.5", "Capability curve limits")
    xd, pf, v = 1.8, 0.90, 1.0
    p, q = pf, np.sin(np.arccos(pf))
    i = np.conj((p + 1j * q) / v)
    ef = v + 1j * xd * i
    centre, radius = -v ** 2 / xd, abs(ef) * v / xd
    print(f"Rated point: P = {p:.3f}, Q = {q:.3f} pu; Ef = {abs(ef):.3f} pu at {np.angle(ef) * DEG:.1f} deg")
    print(f"Field circle: centre Q = {centre:.3f} pu, radius = {radius:.3f} pu")
    p2 = 0.6
    q_field = centre + np.sqrt(radius ** 2 - p2 ** 2)
    q_arm = np.sqrt(1 - p2 ** 2)
    print(f"At P = 0.6: field limit Q = {q_field:.3f}, armature limit Q = {q_arm:.3f}, "
          f"binding = {min(q_field, q_arm):.3f} pu; planning rule 0.5P = {0.5 * p2:.3f} pu")


def e_2_6():
    head("E.2.6", "Ybus of a four-bus network with an off-nominal tap")
    zb = 220.0 ** 2 / 100.0
    r, x, b = 0.07, 0.40, 2.9e-6
    lines = {(1, 2): 100.0, (1, 3): 60.0, (2, 3): 80.0}
    y = np.zeros((4, 4), dtype=complex)
    for (i, j), km in lines.items():
        ys = 1 / ((r + 1j * x) * km / zb)
        bc = b * km * zb
        print(f"line {i}-{j}: z = {(r + 1j * x) * km / zb:.4f} pu, y = {ys:.3f} pu, B = {bc:.4f} pu")
        i, j = i - 1, j - 1
        y[i, i] += ys + 1j * bc / 2
        y[j, j] += ys + 1j * bc / 2
        y[i, j] -= ys
        y[j, i] -= ys
    yt, t = 1 / (1j * 0.125), 0.975      # tap at the bus 3 side
    y[2, 2] += yt / t ** 2
    y[3, 3] += yt
    y[2, 3] -= yt / t
    y[3, 2] -= yt / t
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    print(y)
    print("row sums:", np.round(y.sum(axis=1), 4))
    print(f"tap shunts: bus 3 {yt * (1 - t) / t ** 2:.4f}, bus 4 {yt * (t - 1) / t:.4f}")


def e_2_7():
    head("E.2.7", "Four buses at three voltages, solved in per unit")
    sb = 100.0
    xg = 0.24 * (16.5 / 15.75) ** 2 * (sb / 250.0)
    xt1 = 0.14 * sb / 250.0
    zb = 220.0 ** 2 / sb
    km = 80.0
    zl = (0.07 + 0.40j) * km / zb
    bl = 2.9e-6 * km * zb
    xt2 = 0.12 * sb / 200.0
    print(f"Xg = {xg:.4f}, Xt1 = {xt1:.4f}, line z = {zl:.4f}, line B = {bl:.4f}, Xt2 = {xt2:.4f} pu")
    p, pf = 1.2, 0.98
    s4 = p + 1j * p * np.tan(np.arccos(pf))
    v4 = 1.0 + 0j
    i4 = np.conj(s4 / v4)
    v3 = v4 + 1j * xt2 * i4
    iser = i4 + 1j * bl / 2 * v3
    v2 = v3 + zl * iser
    i2 = iser + 1j * bl / 2 * v2
    v1 = v2 + 1j * xt1 * i2
    e = v1 + 1j * xg * i2
    sg = v1 * np.conj(i2)
    print(f"I4 = {polar(i4)} pu = {abs(i4) * sb / (SQ3 * 66):.3f} kA at 66 kV")
    print(f"V3 = {polar(v3)} pu ({abs(v3) * 220:.1f} kV)")
    print(f"V2 = {polar(v2)} pu ({abs(v2) * 220:.1f} kV)")
    print(f"V1 = {polar(v1)} pu ({abs(v1) * 15.75:.2f} kV)")
    print(f"E' = {polar(e)} pu")
    print(f"Generator: {sg.real * sb:.1f} MW, {sg.imag * sb:.1f} Mvar; line loss = {(sg.real - p) * sb:.2f} MW")
    print(f"Line charging = {(abs(v2) ** 2 + abs(v3) ** 2) * bl / 2 * sb:.1f} Mvar")


def e_2_8():
    head("E.2.8", "765 kV line: exact model, open-end rise, and a shunt reactor")
    r, x, b, km, v = 0.0114, 0.285, 4.05e-6, 400.0, 765.0
    z, y = r + 1j * x, 1j * b
    zc, gl = np.sqrt(z / y), np.sqrt(z * y) * km
    A, B = np.cosh(gl), zc * np.sinh(gl)
    zc0 = np.sqrt(x / b)
    print(f"|Zc| = {abs(zc):.1f} ohm, lossless Zc = {zc0:.1f} ohm, SIL = {v ** 2 / zc0:.0f} MW, "
          f"beta*l = {gl.imag:.4f} rad = {gl.imag * DEG:.1f} deg")
    print(f"A = {A:.4f}, |A| = {abs(A):.4f}, B = {B:.2f} ohm, nominal-pi B = {z * km:.2f} ohm "
          f"({100 * abs(z * km - B) / abs(B):.1f}% apart)")
    print(f"Open end: {v / abs(A):.1f} kV ({100 * (1 / abs(A) - 1):.1f}% rise); charging = {v ** 2 * b * km:.0f} Mvar")
    target = 800.0
    f = lambda bl: v / abs(A + B * (-1j * bl)) - target
    bl = brentq(f, 0.0, 5e-3)
    q = v ** 2 * bl
    print(f"Reactor for {target:.0f} kV at the open end: B_L = {bl * 1e3:.4f} mS, {q:.0f} Mvar at 765 kV, "
          f"{100 * q / (v ** 2 * b * km):.0f}% of the charging")
    for q_std in (240.0, 330.0):
        print(f"  {q_std:.0f} Mvar reactor -> open end {v / abs(A - 1j * B * q_std / v ** 2):.1f} kV")


# =============================================================== Chapter 4
def dc_solve(nbus, lines, inj, slack=0):
    """lines: list of (i, j, x); inj in MW. Returns angles (rad on 100 MVA) and MW flows."""
    bmat = np.zeros((nbus, nbus))
    for i, j, x in lines:
        bmat[i, i] += 1 / x
        bmat[j, j] += 1 / x
        bmat[i, j] -= 1 / x
        bmat[j, i] -= 1 / x
    keep = [k for k in range(nbus) if k != slack]
    th = np.zeros(nbus)
    th[keep] = np.linalg.solve(bmat[np.ix_(keep, keep)], np.asarray(inj, float)[keep] / 100.0)
    flows = np.array([(th[i] - th[j]) / x * 100.0 for i, j, x in lines])
    return th, flows


def ptdf_matrix(nbus, lines, slack=0):
    bmat = np.zeros((nbus, nbus))
    bf = np.zeros((len(lines), nbus))
    for k, (i, j, x) in enumerate(lines):
        bmat[i, i] += 1 / x
        bmat[j, j] += 1 / x
        bmat[i, j] -= 1 / x
        bmat[j, i] -= 1 / x
        bf[k, i], bf[k, j] = 1 / x, -1 / x
    keep = [k for k in range(nbus) if k != slack]
    xinv = np.zeros((nbus, nbus))
    xinv[np.ix_(keep, keep)] = np.linalg.inv(bmat[np.ix_(keep, keep)])
    return bf @ xinv


LINES3 = [(0, 1, 0.10), (0, 2, 0.20), (1, 2, 0.25)]
NAMES3 = ["1-2", "1-3", "2-3"]


def e_4_1():
    head("E.4.1", "DC power flow on three buses")
    th, fl = dc_solve(3, LINES3, [0, 60, -150])
    print(f"theta2 = {th[1] * DEG:.2f} deg, theta3 = {th[2] * DEG:.2f} deg")
    for n, f in zip(NAMES3, fl):
        print(f"line {n}: {f:.2f} MW")
    print(f"slack output = {fl[0] + fl[1]:.1f} MW")


def e_4_2():
    head("E.4.2", "LinDistFlow on a two-section feeder")
    v0 = 1.02
    z01, z12 = 0.03 + 0.05j, 0.05 + 0.04j
    s1, s2 = 0.25 + 0.10j, 0.20 + 0.08j
    s01, s12 = s1 + s2, s2
    v1sq = v0 ** 2 - 2 * (z01.real * s01.real + z01.imag * s01.imag)
    v2sq = v1sq - 2 * (z12.real * s12.real + z12.imag * s12.imag)
    print(f"P01 + jQ01 = {s01:.2f} pu; v1 = {v1sq:.4f}, |V1| = {np.sqrt(v1sq):.4f} pu ({np.sqrt(v1sq) * 11:.2f} kV)")
    print(f"v2 = {v2sq:.4f}, |V2| = {np.sqrt(v2sq):.4f} pu ({np.sqrt(v2sq) * 11:.2f} kV)")


def e_4_3():
    head("E.4.3", "Branch flows, loss, and loading from two bus voltages")
    r, x, b, rating = 0.015, 0.09, 0.12, 120.0
    v1, v2 = 1.03, 0.99 * np.exp(-1j * 5.2 / DEG)
    ys = 1 / (r + 1j * x)
    i12 = (v1 - v2) * ys + 1j * b / 2 * v1
    i21 = (v2 - v1) * ys + 1j * b / 2 * v2
    s12, s21 = v1 * np.conj(i12) * 100, v2 * np.conj(i21) * 100
    print(f"S12 = {s12.real:.2f} MW + j{s12.imag:.2f} Mvar ({abs(s12):.1f} MVA, {100 * abs(s12) / rating:.1f}% of rating)")
    print(f"S21 = {s21.real:.2f} MW + j{s21.imag:.2f} Mvar")
    print(f"Loss = {(s12 + s21).real:.2f} MW; line absorbs {(s12 + s21).imag:.2f} Mvar net "
          f"(series {abs((v1 - v2) * ys) ** 2 * x * 100:.2f}, charging {(abs(v1) ** 2 + abs(v2) ** 2) * b / 2 * 100:.2f})")


def bfs(parent, z, s, v0, tol=1e-10, max_it=100, trace=0):
    """Backward/forward sweep. Node 0 is the substation; parent[k] is the upstream node of k;
    z[k] is the impedance of the branch feeding node k; s[k] is the constant-power load."""
    n = len(parent)
    v = np.full(n, v0, dtype=complex)
    order = list(range(1, n))           # nodes are numbered so that parent[k] < k
    hist = []
    for it in range(1, max_it + 1):
        inode = np.zeros(n, dtype=complex)
        inode[1:] = np.conj(s[1:] / v[1:])
        jbr = inode.copy()
        for k in reversed(order):
            jbr[parent[k]] += jbr[k]
        vnew = v.copy()
        for k in order:
            vnew[k] = vnew[parent[k]] - z[k] * jbr[k]
        change = np.max(np.abs(vnew - v))
        v = vnew
        hist.append((it, np.abs(v[1:]).copy(), change))
        if change < tol:
            break
    inode = np.zeros(n, dtype=complex)
    inode[1:] = np.conj(s[1:] / v[1:])
    jbr = inode.copy()
    for k in reversed(order):
        jbr[parent[k]] += jbr[k]
    loss = sum(z[k] * abs(jbr[k]) ** 2 for k in order)
    ssub = v[0] * np.conj(sum(jbr[k] for k in order if parent[k] == 0))
    return v, loss, ssub, hist


def e_4_4():
    head("E.4.4", "Backward/forward sweep on a feeder with a lateral")
    parent = [0, 0, 1, 1]
    z = np.array([0, 0.015 + 0.03j, 0.02 + 0.025j, 0.03 + 0.02j])
    s = np.array([0, 0.30 + 0.15j, 0.25 + 0.10j, 0.20 + 0.05j])
    v, loss, ssub, hist = bfs(parent, z, s, 1.0)
    for it, mags, ch in hist[:4]:
        print(f"sweep {it}: |V1|, |V2|, |V3| = {mags[0]:.4f}, {mags[1]:.4f}, {mags[2]:.4f}; change = {ch:.1e}")
    print(f"converged in {len(hist)} sweeps (1e-10): |V| = {np.round(np.abs(v[1:]), 4)}, "
          f"angles = {np.round(np.angle(v[1:]) * DEG, 2)} deg")
    print(f"loss = {loss:.4f} pu, substation = {ssub:.4f} pu, loads = {s.sum():.2f} pu")
    first = next(it for it, _, ch in hist if ch < 1e-4)
    print(f"first sweep with change below 1e-4: {first}")


def e_4_5():
    head("E.4.5", "Newton-Raphson on two buses")
    r, x, b = 0.02, 0.10, 0.05
    v1, p_spec, q_spec = 1.02, -1.20, -0.40
    ys = 1 / (r + 1j * x)
    ybus = np.array([[ys + 1j * b / 2, -ys], [-ys, ys + 1j * b / 2]])
    g, bb = ybus.real, ybus.imag
    print(f"Y22 = {ybus[1, 1]:.4f}, Y21 = {ybus[1, 0]:.4f}")

    def inj(th, vm):
        v = np.array([v1, vm * np.exp(1j * th)])
        return v * np.conj(ybus @ v)

    th, vm = 0.0, 1.0
    for it in range(0, 10):
        s = inj(th, vm)
        f = np.array([s[1].real - p_spec, s[1].imag - q_spec])
        if it == 0:
            print(f"flat start: P2 = {s[1].real:.4f}, Q2 = {s[1].imag:.4f}; mismatch = {f[0]:+.4f}, {f[1]:+.4f}")
        if np.max(np.abs(f)) < 1e-8:
            break
        dp_dth = -s[1].imag - bb[1, 1] * vm ** 2
        dq_dv = s[1].imag / vm - bb[1, 1] * vm
        dp_dv = s[1].real / vm + g[1, 1] * vm
        dq_dth = s[1].real - g[1, 1] * vm ** 2
        jac = np.array([[dp_dth, dp_dv], [dq_dth, dq_dv]])
        # numerical check of the Jacobian
        eps = 1e-7
        num = np.array([[(inj(th + eps, vm)[1].real - s[1].real) / eps, (inj(th, vm + eps)[1].real - s[1].real) / eps],
                        [(inj(th + eps, vm)[1].imag - s[1].imag) / eps, (inj(th, vm + eps)[1].imag - s[1].imag) / eps]])
        assert np.allclose(jac, num, atol=1e-4), (jac, num)
        step = np.linalg.solve(jac, -f)
        th, vm = th + step[0], vm + step[1]
        if it == 0:
            print("Jacobian rows (dP2, dQ2) vs (theta2, |V2|):", np.round(jac, 3).tolist())
        print(f"iteration {it + 1}: theta2 = {th * DEG:.4f} deg, |V2| = {vm:.5f} pu")
    s = inj(th, vm)
    print(f"converged after {it} iterations: slack = {s[0].real * 100:.2f} MW, {s[0].imag * 100:.2f} Mvar; "
          f"loss = {(s[0].real + s[1].real) * 100:.2f} MW")


def e_4_6():
    head("E.4.6", "PTDF and a transfer limit on three buses")
    ptdf = ptdf_matrix(3, LINES3)
    print("PTDF (rows 1-2, 1-3, 2-3; columns bus 1, 2, 3):")
    print(np.round(ptdf, 4))
    _, base = dc_solve(3, LINES3, [0, 60, -150])
    tr = ptdf[:, 1] - ptdf[:, 2]
    rating = np.array([150.0, 100.0, 100.0])
    print("transfer factors bus 2 to bus 3:", np.round(tr, 4))
    lims = []
    for n, f0, t, rt in zip(NAMES3, base, tr, rating):
        lim = (rt - f0) / t if t > 0 else (-rt - f0) / t
        lims.append(lim)
        print(f"line {n}: base {f0:.2f} MW, factor {t:+.4f}, rating {rt:.0f} -> limit at {lim:.1f} MW of transfer")
    tmax = min(lims)
    print(f"largest transfer = {tmax:.1f} MW; flows then = {np.round(base + tr * tmax, 2)}")
    _, chk = dc_solve(3, LINES3, [0, 60 + tmax, -150 - tmax])
    assert np.allclose(chk, base + tr * tmax)


def e_4_7():
    head("E.4.7", "N-1 screening of a four-bus network with LODFs")
    lines = [(0, 1, 0.10), (0, 2, 0.20), (1, 2, 0.25), (1, 3, 0.15), (2, 3, 0.10)]
    names = ["1-2", "1-3", "2-3", "2-4", "3-4"]
    rating = np.array([160.0, 120.0, 60.0, 120.0, 80.0])
    inj = np.array([0.0, 100.0, -120.0, -160.0])
    th, base = dc_solve(4, lines, inj)
    ptdf = ptdf_matrix(4, lines)
    print("angles (deg):", np.round(th * DEG, 2))
    for n, f, rt in zip(names, base, rating):
        print(f"line {n}: {f:.2f} MW ({100 * abs(f) / rt:.1f}% of {rt:.0f} MW)")
    print("PTDF:")
    print(np.round(ptdf, 4))
    for c, (ci, cj, _) in enumerate(lines):
        pc = ptdf[:, ci] - ptdf[:, cj]
        lodf = pc / (1 - pc[c])
        post = base + lodf * base[c]
        post[c] = 0.0
        rest = [k for k in range(len(lines)) if k != c]
        _, chk = dc_solve(4, [lines[k] for k in rest], inj)
        assert np.allclose(chk, post[rest]), (chk, post)
        txt = ", ".join(f"{names[k]} {post[k]:.1f} ({100 * abs(post[k]) / rating[k]:.0f}%)" for k in rest)
        lod = ", ".join(f"{names[k]} {lodf[k]:+.4f}" for k in rest)
        print(f"outage {names[c]} (PTDF_cc = {pc[c]:.4f}): LODF {lod}\n   post-outage: {txt}")
        if names[c] == "1-2":
            tr = ptdf[:, 1] - ptdf[:, 3]
            otdf = tr + lodf * tr[c]
            for k in rest:
                print(f"   OTDF for a bus 2 to bus 4 transfer, line {names[k]}: {otdf[k]:+.4f}; "
                      f"with 20 MW: {post[k] + 20 * otdf[k]:.1f} MW")


def e_4_8():
    head("E.4.8", "Rooftop solar hosting on an 11 kV feeder")
    parent = [0, 0, 1, 2]
    z = np.array([0, 0.05 + 0.075j, 0.075 + 0.075j, 0.10 + 0.075j])
    load = np.array([0, 0.10 + 0.04j, 0.08 + 0.03j, 0.06 + 0.02j])
    v0, vmax, sbase = 1.0, 1.05, 10.0

    def lin_v3sq(ppv, qabs=0.0):
        s = load.copy()
        s[3] -= ppv - 1j * qabs          # PV injects P and absorbs qabs
        vsq, out = v0 ** 2, []
        for k in (1, 2, 3):
            down = s[k:].sum()
            vsq -= 2 * (z[k].real * down.real + z[k].imag * down.imag)
            out.append(vsq)
        return out

    base = lin_v3sq(0.0)
    print("no solar, LinDistFlow |V| =", np.round(np.sqrt(base), 4))
    rsum, xsum = z.real.sum(), z.imag.sum()
    ppv = brentq(lambda p: lin_v3sq(p)[2] - vmax ** 2, 0, 5)
    print(f"sum r = {rsum:.3f}, sum x = {xsum:.3f}; LinDistFlow limit: Ppv = {ppv:.4f} pu = {ppv * sbase:.2f} MW")

    def bfs_v3(p, tanphi=0.0):
        s = load.copy()
        s[3] -= p - 1j * p * tanphi
        v, loss, ssub, _ = bfs(parent, z, s, v0)
        return v, loss, ssub

    v, loss, ssub = bfs_v3(ppv)
    print(f"BFS at that size: |V| = {np.round(np.abs(v[1:]), 4)}, loss = {loss.real * sbase * 1000:.0f} kW, "
          f"substation P = {ssub.real * sbase:.2f} MW, Q = {ssub.imag * sbase:.2f} Mvar")
    pex = brentq(lambda p: abs(bfs_v3(p)[0][3]) - vmax, 0, 5)
    print(f"BFS (exact) limit: Ppv = {pex:.4f} pu = {pex * sbase:.2f} MW")
    tanphi = np.tan(np.arccos(0.95))
    ppv_q = brentq(lambda p: lin_v3sq(p, p * tanphi)[2] - vmax ** 2, 0, 5)
    v, loss, ssub = bfs_v3(ppv_q, tanphi)
    print(f"absorbing at 0.95 pf: LinDistFlow limit = {ppv_q:.4f} pu = {ppv_q * sbase:.2f} MW "
          f"(inverter {ppv_q * sbase / 0.95:.2f} MVA, absorbs {ppv_q * tanphi * sbase:.2f} Mvar); "
          f"BFS at that size: |V| = {np.round(np.abs(v[1:]), 4)}, loss = {loss.real * sbase * 1000:.0f} kW, "
          f"substation P = {ssub.real * sbase:.2f} MW, Q = {ssub.imag * sbase:.2f} Mvar")
    _, loss0, _ = bfs_v3(0.0)
    print(f"loss without solar = {loss0.real * sbase * 1000:.1f} kW")


# =============================================================== Chapter 5
def e_5_1():
    head("E.5.1", "Three-phase fault behind a 220/33 kV transformer")
    sb, sc, xt = 100.0, 8000.0, 0.125
    xs = sb / sc
    i_pu = 1.0 / (xs + xt)
    ib33, ib220 = sb / (SQ3 * 33), sb / (SQ3 * 220)
    print(f"Xs = {xs:.4f} pu, total = {xs + xt:.4f} pu, I = {i_pu:.3f} pu")
    print(f"33 kV side: {i_pu * ib33:.2f} kA; 220 kV side: {i_pu * ib220:.3f} kA; fault level = {i_pu * sb:.0f} MVA")
    print(f"33 kV bus with an infinite source: {ib33 / xt:.2f} kA")


def e_5_2():
    head("E.5.2", "DC offset, peak current, and CT sizing")
    i, xr, f = 40.0, 18.0, 50.0
    tau = xr / (2 * np.pi * f)
    kappa = 1.02 + 0.98 * np.exp(-3 / xr)
    print(f"tau = {tau * 1e3:.1f} ms, peak factor = {kappa:.3f}, first peak = {kappa * np.sqrt(2) * i:.1f} kA "
          f"({kappa * np.sqrt(2):.2f} x RMS)")
    n, rct, rb = 2000.0, 6.0, 3.0
    isec = i * 1e3 / n
    vss = isec * (rct + rb)
    vreq = (1 + xr) * vss
    print(f"secondary current = {isec:.0f} A, steady-state voltage = {vss:.0f} V, required Vsat = {vreq:.0f} V, "
          f"with remanence factor 3 = {3 * vreq:.0f} V")


def e_5_3():
    head("E.5.3", "Biased differential decisions")
    pickup, s1, brk, s2 = 0.25, 0.30, 3.0, 0.70

    def thr(ir):
        return max(pickup, s1 * ir) if ir <= brk else s1 * brk + s2 * (ir - brk)

    cases = {"external fault, one CT saturates (12 in, 8.5 out)": (12.0, -8.5),
             "internal fault (5 and 2 in)": (5.0, 2.0),
             "load (1.00 in, 0.96 out)": (1.0, -0.96)}
    for name, (i1, i2) in cases.items():
        iop, irt = abs(i1 + i2), (abs(i1) + abs(i2)) / 2
        t2, t1 = thr(irt), max(pickup, s1 * irt)
        print(f"{name}: operate = {iop:.2f}, restraint = {irt:.2f}, dual-slope threshold = {t2:.3f} "
              f"-> {'trip' if iop > t2 else 'restrain'}; single 30% slope = {t1:.3f} "
              f"-> {'trip' if iop > t1 else 'restrain'}")


def e_5_4():
    head("E.5.4", "Unbalanced faults at the end of a 220 kV line")
    v, sc, xr, km = 220.0, 10000.0, 10.0, 80.0
    zs_mag = v ** 2 / sc
    zs1 = zs_mag * (1 + 1j * xr) / np.sqrt(1 + xr ** 2)
    zs0 = 0.8 * zs1
    z1 = zs1 + (0.08 + 0.40j) * km
    z0 = zs0 + (0.25 + 1.25j) * km
    z2 = z1
    e = v / SQ3
    print(f"Zs1 = {zs1:.3f} ohm, Z1 = Z2 = {z1:.3f} ohm (|Z1| = {abs(z1):.2f}), Z0 = {z0:.3f} ohm, "
          f"|Z0/Z1| = {abs(z0 / z1):.2f}")
    i3 = e / abs(z1)
    ill = SQ3 * e / abs(z1 + z2)
    islg = 3 * e / abs(z1 + z2 + z0)
    islg_r = 3 * e / abs(z1 + z2 + z0 + 3 * 20.0)
    i1 = e / (z1 + z2 * z0 / (z2 + z0))
    ig = abs(3 * i1 * z2 / (z2 + z0))
    i2 = -i1 * z0 / (z2 + z0)
    i0 = -i1 * z2 / (z2 + z0)
    a = np.exp(2j * np.pi / 3)
    ib = abs(i0 + a ** 2 * i1 + a * i2)
    print(f"three-phase = {i3:.2f} kA; source bus three-phase = {e / zs_mag:.2f} kA")
    print(f"LL = {ill:.2f} kA ({ill / i3:.2f}); SLG = {islg:.2f} kA ({islg / i3:.2f}); "
          f"SLG with 20 ohm = {islg_r:.2f} kA ({islg_r / i3:.2f})")
    print(f"DLG: phase current = {ib:.2f} kA ({ib / i3:.2f}), ground current = {ig:.2f} kA")
    # healthy-phase voltage for the bolted SLG fault
    i1s = e / (z1 + z2 + z0)
    v1, v2, v0 = e - z1 * i1s, -z2 * i1s, -z0 * i1s
    vb = abs(v0 + a ** 2 * v1 + a * v2)
    print(f"bolted SLG: sequence current = {abs(i1s):.3f} kA, healthy-phase voltage = {vb / e:.2f} x normal")


def idmt(m, tms=1.0, k=0.14, alpha=0.02):
    return tms * k / (m ** alpha - 1)


def e_5_5():
    head("E.5.5", "Grading three standard-inverse relays")
    cti = 0.30
    pick = {"C": 150.0, "B": 300.0, "A": 600.0}
    fault = {"C": 2500.0, "B": 4000.0, "A": 7000.0}
    tms_c = 0.05
    t_c = idmt(fault["C"] / pick["C"], tms_c)
    print(f"relay C, fault at bus C: M = {fault['C'] / pick['C']:.2f}, t = {t_c:.3f} s")
    per_b = idmt(fault["C"] / pick["B"])
    tms_b = np.ceil((t_c + cti) / per_b * 100 - 1e-9) / 100
    t_b_c = tms_b * per_b
    print(f"relay B at 2,500 A: {per_b:.3f} s per unit TMS; needs {(t_c + cti) / per_b:.4f} -> TMS {tms_b:.2f}; "
          f"t = {t_b_c:.3f} s (margin {t_b_c - t_c:.3f} s)")
    t_b = idmt(fault["B"] / pick["B"], tms_b)
    per_a = idmt(fault["B"] / pick["A"])
    tms_a = np.ceil((t_b + cti) / per_a * 100 - 1e-9) / 100
    t_a_b = tms_a * per_a
    print(f"relay B, fault at bus B (4,000 A): M = {fault['B'] / pick['B']:.2f}, t = {t_b:.3f} s")
    print(f"relay A at 4,000 A: {per_a:.3f} s per unit TMS; needs {(t_b + cti) / per_a:.4f} -> TMS {tms_a:.2f}; "
          f"t = {t_a_b:.3f} s (margin {t_a_b - t_b:.3f} s)")
    print(f"relay A, close-in fault at bus A (7,000 A): t = {idmt(fault['A'] / pick['A'], tms_a):.3f} s")
    print(f"relay A, fault at bus C (2,500 A): t = {idmt(fault['C'] / pick['A'], tms_a):.3f} s")


def e_5_6():
    head("E.5.6", "Fault location by reactance and by traveling waves")
    km = 30.0
    zline = (0.15 + 0.38j) * km
    zm = 4.29 + 7.07j
    alpha = zm.imag / zline.imag
    print(f"Zline = {zline:.2f} ohm; alpha = {alpha:.3f}, distance = {alpha * km:.1f} km, "
          f"Rf = {zm.real - alpha * zline.real:.2f} ohm")
    length, vw = 220.0, 290000.0
    dt_ab = 262.1e-6
    d = (length + vw * dt_ab) / 2
    print(f"double-ended: d from A = {d:.1f} km ({length - d:.1f} km from B)")
    dt_b = 496.6e-6
    print(f"single-ended at B: d from B = {vw * dt_b / 2:.1f} km")
    print(f"2 microsecond clock error -> {vw * 2e-6 / 2 * 1000:.0f} m")


def e_5_7():
    head("E.5.7", "Three-phase fault on a meshed network with Zbus")
    sb, kv = 100.0, 220.0
    ib = sb / (SQ3 * kv)
    xg = {0: 0.02, 1: 0.04}
    lines = [(0, 1, 0.02), (0, 2, 0.03), (1, 2, 0.04)]

    def zbus(xgen):
        y = np.zeros((3, 3), dtype=complex)
        for k, xv in xgen.items():
            y[k, k] += 1 / (1j * xv)
        for i, j, xv in lines:
            y[i, i] += 1 / (1j * xv)
            y[j, j] += 1 / (1j * xv)
            y[i, j] -= 1 / (1j * xv)
            y[j, i] -= 1 / (1j * xv)
        return y, np.linalg.inv(y)

    y, zb = zbus(xg)
    print("Ybus (imaginary parts):", np.round(y.imag, 2).tolist())
    print("column 3 of Zbus (imaginary parts):", np.round(zb[:, 2].imag, 5).tolist())
    for zf, label in ((0.0, "bolted"), (0.03, "Zf = 0.03 pu resistive")):
        ik = 1.0 / (zb[2, 2] + zf)
        v = 1.0 - zb[:, 2] * ik
        print(f"{label}: If = {abs(ik):.2f} pu = {abs(ik) * ib:.2f} kA ({abs(ik) * sb:.0f} MVA); "
              f"|V1| = {abs(v[0]):.4f}, |V2| = {abs(v[1]):.4f}, |V3| = {abs(v[2]):.4f} pu")
        if zf == 0.0:
            i13, i23, i12 = (v[0] - v[2]) / 0.03j, (v[1] - v[2]) / 0.04j, (v[0] - v[1]) / 0.02j
            ig1, ig2 = (1 - v[0]) / 0.02j, (1 - v[1]) / 0.04j
            print(f"   line 1-3 = {abs(i13):.2f} pu ({abs(i13) * ib:.2f} kA), line 2-3 = {abs(i23):.2f} pu "
                  f"({abs(i23) * ib:.2f} kA), line 1-2 = {abs(i12):.2f} pu from bus "
                  f"{'1 to 2' if (i12 * 1j).real > 0 else '2 to 1'}")
            print(f"   generator 1 = {abs(ig1):.2f} pu, generator 2 = {abs(ig2):.2f} pu, sum = {abs(ig1 + ig2):.2f} pu")
    _, zb1 = zbus({0: 0.02})
    print(f"generator 2 out: Z33 = j{zb1[2, 2].imag:.5f} pu, If = {1 / abs(zb1[2, 2]):.2f} pu = "
          f"{ib / abs(zb1[2, 2]):.2f} kA")
    print(f"bus 1 and bus 2 faults (both generators in): {ib / abs(zb[0, 0]):.2f} kA, {ib / abs(zb[1, 1]):.2f} kA")


def e_5_8():
    head("E.5.8", "Distance zones and load encroachment on a 400 kV line")
    zkm = 0.028 + 0.307j
    line, adj_short, adj_long = 280.0, 120.0, 180.0
    ang = np.angle(zkm) * DEG
    zl = abs(zkm) * line
    ratio = (2000.0 / 1.0) / (400000.0 / 110.0)
    print(f"|z| = {abs(zkm):.4f} ohm/km at {ang:.1f} deg; line = {zl:.1f} ohm; secondary factor = {ratio:.3f}")
    zones = {"zone 1 (80%)": 0.8 * zl,
             "zone 2 (120%)": 1.2 * zl,
             "zone 2 (line + 50% shortest adjacent)": zl + 0.5 * abs(zkm) * adj_short,
             "zone 3 (120% of line + longest adjacent)": 1.2 * abs(zkm) * (line + adj_long),
             "zone 3 (older rule, line + longest adjacent)": abs(zkm) * (line + adj_long)}
    for n, zv in zones.items():
        print(f"{n}: {zv:.1f} ohm primary, {zv * ratio:.1f} ohm secondary")
    vpu, amps, phi = 0.95, 3000.0, 25.0
    zload = vpu * 400e3 / SQ3 / amps
    print(f"load impedance = {zload:.1f} ohm at {phi:.0f} deg "
          f"({SQ3 * vpu * 400 * amps / 1e3:.0f} MVA)")
    for n in list(zones)[3:]:
        reach = zones[n] * np.cos((ang - phi) / DEG)
        i_enter = vpu * 400e3 / SQ3 / reach
        phi_enter = ang - np.arccos(zload / zones[n]) * DEG
        v_enter = reach * amps * SQ3 / 400e3
        print(f"{n}: reach at 25 deg = {reach:.1f} ohm -> load is "
              f"{'INSIDE' if zload < reach else 'outside'} by {abs(zload - reach):.1f} ohm; enters at {i_enter:.0f} A, "
              f"or past {phi_enter:.1f} deg at 3,000 A, or below {v_enter:.3f} pu")
    z3max = zload / 1.2 / np.cos((ang - phi) / DEG)
    print(f"largest zone 3 with the load 20% outside the mho reach = {z3max:.1f} ohm primary "
          f"({z3max * ratio:.1f} ohm secondary), {100 * z3max / zl:.0f}% of the line, "
          f"covers {100 * (z3max - zl) / (abs(zkm) * adj_long):.0f}% of the longest adjacent line")


# =============================================================== Chapter 6
def e_6_1():
    head("E.6.1", "From a heat-rate curve to cost and incremental cost")
    a, b, c, price, p = 480.0, 8.6, 0.0011, 3.0, 350.0
    ca, cb, cc = price * a, price * b, price * c
    cost = ca + cb * p + cc * p ** 2
    hr = (a + b * p + c * p ** 2) / p
    print(f"C(P) = {ca:.0f} + {cb:.2f}P + {cc:.4f}P^2 $/h")
    print(f"at 350 MW: cost = {cost:.2f} $/h, average = {cost / p:.2f} $/MWh, incremental = {cb + 2 * cc * p:.2f} $/MWh")
    print(f"heat rate = {hr:.3f} GJ/MWh, efficiency = {100 * 3.6 / hr:.1f}%")
    for pp in (200.0, 500.0):
        h = (a + b * pp + c * pp ** 2) / pp
        print(f"  at {pp:.0f} MW: heat rate {h:.2f} GJ/MWh ({100 * 3.6 / h:.1f}%), incremental {cb + 2 * cc * pp:.2f} $/MWh")


def quad_cost(units, p):
    return sum(a + b * x + c * x ** 2 for (a, b, c, _, _), x in zip(units, p))


def lambda_dispatch(units, load):
    def outputs(lam):
        return np.array([np.clip((lam - b) / (2 * c), lo, hi) for (_, b, c, lo, hi) in units])
    lam = brentq(lambda l: outputs(l).sum() - load, 0.0, 200.0, xtol=1e-12)
    return lam, outputs(lam)


def e_6_2():
    head("E.6.2", "Equal incremental cost for two units")
    units = [(900.0, 19.0, 0.0040, 150.0, 500.0), (700.0, 21.0, 0.0050, 100.0, 400.0)]
    lam, p = lambda_dispatch(units, 600.0)
    cost = quad_cost(units, p)
    print(f"lambda = {lam:.3f} $/MWh, P1 = {p[0]:.1f} MW, P2 = {p[1]:.1f} MW, cost = {cost:.2f} $/h")
    even = quad_cost(units, [300.0, 300.0])
    print(f"equal split 300/300: {even:.2f} $/h, penalty = {even - cost:.2f} $/h")


def e_6_3():
    head("E.6.3", "Loss and penalty factors")
    b11, b22, p1, p2 = 0.00010, 0.00004, 350.0, 250.0
    ic1, ic2 = 23.0, 24.5
    loss = b11 * p1 ** 2 + b22 * p2 ** 2
    pf1, pf2 = 1 / (1 - 2 * b11 * p1), 1 / (1 - 2 * b22 * p2)
    print(f"loss = {loss:.2f} MW ({100 * loss / (p1 + p2 - loss):.2f}% of the {p1 + p2 - loss:.2f} MW load)")
    print(f"dPL/dP1 = {2 * b11 * p1:.3f}, dPL/dP2 = {2 * b22 * p2:.3f}; penalty factors = {pf1:.4f}, {pf2:.4f}")
    print(f"penalized incremental costs = {ic1 * pf1:.2f}, {ic2 * pf2:.2f} $/MWh")


UNITS64 = [(1100.0, 19.5, 0.0025, 200.0, 500.0),
           (800.0, 21.0, 0.0040, 120.0, 300.0),
           (600.0, 30.0, 0.0100, 80.0, 250.0)]


def e_6_4():
    head("E.6.4", "Three-unit dispatch with limits")
    for (a, b, c, lo, hi) in UNITS64:
        print(f"incremental cost range: {b + 2 * c * lo:.2f} to {b + 2 * c * hi:.2f} $/MWh")
    for load in (550.0, 750.0, 950.0):
        lam, p = lambda_dispatch(UNITS64, load)
        ics = [b + 2 * c * x for (_, b, c, _, _), x in zip(UNITS64, p)]
        print(f"load {load:.0f} MW: lambda = {lam:.2f} $/MWh, P = {np.round(p, 1)}, cost = {quad_cost(UNITS64, p):.0f} $/h, "
              f"unit incremental costs = {np.round(ics, 2)}")


def e_6_5():
    head("E.6.5", "Dispatch as a linear program with two blocks per unit")
    load = 780.0
    blocks, cmin, pmin = [], 0.0, 0.0
    for u, (a, b, c, lo, hi) in enumerate(UNITS64, start=1):
        mid = (lo + hi) / 2
        cmin += a + b * lo + c * lo ** 2
        pmin += lo
        for pa, pb in ((lo, mid), (mid, hi)):
            slope = b + c * (pa + pb)
            blocks.append((slope, pb - pa, u))
            print(f"G{u} block {pa:.0f}-{pb:.0f} MW: {pb - pa:.0f} MW at {slope:.3f} $/MWh")
    cost = np.array([s for s, _, _ in blocks])
    res = linprog(cost, A_eq=np.ones((1, len(blocks))), b_eq=[load - pmin],
                  bounds=[(0, w) for _, w, _ in blocks], method="highs")
    out = [lo for (_, _, _, lo, _) in UNITS64]
    for xk, (_, _, u) in zip(res.x, blocks):
        out[u - 1] += xk
    total = cmin + res.fun
    print(f"cost at minimum outputs = {cmin:.0f} $/h for {pmin:.0f} MW")
    print(f"LP dispatch = {np.round(out, 1)}, cost = {total:.0f} $/h, price (dual) = {res.eqlin.marginals[0]:.2f} $/MWh")
    lam, p = lambda_dispatch(UNITS64, load)
    exact = quad_cost(UNITS64, p)
    print(f"quadratic optimum: P = {np.round(p, 1)}, lambda = {lam:.2f}, cost = {exact:.0f} $/h; "
          f"LP is {total - exact:.1f} $/h ({100 * (total - exact) / exact:.3f}%) higher; "
          f"LP dispatch priced on the quadratic curves = {quad_cost(UNITS64, out):.0f} $/h")


def e_6_6():
    head("E.6.6", "Two-unit dispatch with losses")
    (a1, b1, c1), (a2, b2, c2) = (900.0, 19.0, 0.0040), (700.0, 21.0, 0.0050)
    b11, b22, load = 0.00012, 0.00003, 600.0
    cost = lambda p1, p2: a1 + b1 * p1 + c1 * p1 ** 2 + a2 + b2 * p2 + c2 * p2 ** 2
    loss = lambda p1, p2: b11 * p1 ** 2 + b22 * p2 ** 2

    def eqs(v):
        p1, p2, lam = v
        return [(b1 + 2 * c1 * p1) / (1 - 2 * b11 * p1) - lam,
                (b2 + 2 * c2 * p2) / (1 - 2 * b22 * p2) - lam,
                p1 + p2 - load - loss(p1, p2)]

    p1, p2, lam = fsolve(eqs, [350.0, 270.0, 23.0], xtol=1e-12)
    print(f"with penalty factors: P1 = {p1:.1f}, P2 = {p2:.1f} MW, loss = {loss(p1, p2):.2f} MW, "
          f"lambda = {lam:.2f} $/MWh, cost = {cost(p1, p2):.0f} $/h")
    print(f"penalty factors = {1 / (1 - 2 * b11 * p1):.4f}, {1 / (1 - 2 * b22 * p2):.4f}; "
          f"unit incremental costs = {b1 + 2 * c1 * p1:.2f}, {b2 + 2 * c2 * p2:.2f} $/MWh")

    def blind(v):                     # equal incremental cost at the terminals, loss still covered
        q1, q2 = v
        return [(b1 + 2 * c1 * q1) - (b2 + 2 * c2 * q2), q1 + q2 - load - loss(q1, q2)]

    q1, q2 = fsolve(blind, [350.0, 270.0], xtol=1e-12)
    print(f"loss-blind: P1 = {q1:.1f}, P2 = {q2:.1f} MW, loss = {loss(q1, q2):.2f} MW, "
          f"lambda at terminals = {b1 + 2 * c1 * q1:.2f}, cost = {cost(q1, q2):.0f} $/h; "
          f"saving = {cost(q1, q2) - cost(p1, p2):.1f} $/h")
    l0 = (load + b1 / (2 * c1) + b2 / (2 * c2)) / (1 / (2 * c1) + 1 / (2 * c2))
    print(f"lossless: lambda = {l0:.3f}, P1 = {(l0 - b1) / (2 * c1):.1f}, P2 = {(l0 - b2) / (2 * c2):.1f}")
    # check against a brute-force search along the balance constraint
    grid = np.linspace(150, 500, 350001)
    g2 = (1 - np.sqrt(1 - 4 * b22 * (load + b11 * grid ** 2 - grid))) / (2 * b22)
    k = np.argmin(cost(grid, g2))
    assert abs(grid[k] - p1) < 0.01, (grid[k], p1)


UNITS67 = [("A coal", 180.0, 450.0, 23.0, 1400.0),
           ("B coal", 100.0, 300.0, 26.0, 900.0),
           ("C CCGT", 80.0, 250.0, 36.0, 700.0),
           ("D OCGT", 20.0, 120.0, 65.0, 250.0)]


def merit_dispatch(units_on, load):
    """Linear costs: start at minimum, fill in order of marginal cost. Returns (cost, outputs) or None."""
    lo = sum(u[1] for u in units_on)
    hi = sum(u[2] for u in units_on)
    if not units_on or load < lo - 1e-9 or load > hi + 1e-9:
        return None
    out = {u[0]: u[1] for u in units_on}
    rest = load - lo
    for u in sorted(units_on, key=lambda u: u[3]):
        add = min(rest, u[2] - u[1])
        out[u[0]] += add
        rest -= add
    cost = sum(u[4] + u[3] * out[u[0]] for u in units_on)
    return cost, out


def e_6_7():
    head("E.6.7", "One-hour commitment by enumeration, with the LP bound")
    load, need = 470.0, 1.1 * 470.0
    for u in UNITS67:
        print(f"{u[0]}: full-load average cost = {(u[4] + u[3] * u[2]) / u[2]:.2f} $/MWh")
    rows = []
    for mask in itertools.product([0, 1], repeat=4):
        on = [u for u, m in zip(UNITS67, mask) if m]
        cap = sum(u[2] for u in on)
        res = merit_dispatch(on, load)
        if not on:
            continue
        label = "+".join(u[0][0] for u in on)
        if cap < need - 1e-9:
            rows.append((np.inf, label, f"capacity {cap:.0f} MW below {need:.0f} MW"))
        elif res is None:
            rows.append((np.inf, label, f"minimum outputs {sum(u[1] for u in on):.0f} MW above the load"))
        else:
            rows.append((res[0], label, ", ".join(f"{k[0]} {v:.0f}" for k, v in res[1].items())))
    for cost, label, txt in sorted(rows):
        print(f"  {label:8s} {'infeasible' if np.isinf(cost) else f'{cost:8.0f} $/h'}  {txt}")
    best = min(rows)[0]
    feas = sorted(r[0] for r in rows if np.isfinite(r[0]))
    print(f"feasible combinations: {len(feas)} of 15; best = {best:.0f} $/h, second = {feas[1]:.0f} $/h")
    # LP relaxation: variables u (4) then p (4)
    c = np.array([u[4] for u in UNITS67] + [u[3] for u in UNITS67])
    a_ub, b_ub = [], []
    a_ub.append([-u[2] for u in UNITS67] + [0] * 4)
    b_ub.append(-need)
    for k, u in enumerate(UNITS67):
        row = [0.0] * 8
        row[k], row[4 + k] = u[1], -1.0
        a_ub.append(row)
        b_ub.append(0.0)
        row = [0.0] * 8
        row[k], row[4 + k] = -u[2], 1.0
        a_ub.append(row)
        b_ub.append(0.0)
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=[[0] * 4 + [1] * 4], b_eq=[load],
                  bounds=[(0, 1)] * 4 + [(0, None)] * 4, method="highs")
    print(f"LP relaxation: u = {np.round(res.x[:4], 4)}, p = {np.round(res.x[4:], 1)}, bound = {res.fun:.0f} $/h, "
          f"{100 * (best - res.fun) / best:.2f}% below the optimum")


UNITS68 = [  # name, pmin, pmax, mc, no-load, start-up, min up, min down, initially on
    ("U1 coal", 150.0, 400.0, 24.0, 1200.0, 6000.0, 4, 4, 1),
    ("U2 CCGT", 80.0, 250.0, 38.0, 800.0, 2000.0, 4, 2, 0),
    ("U3 OCGT", 20.0, 100.0, 68.0, 300.0, 200.0, 1, 1, 0),
]
LOAD68 = [330.0, 420.0, 560.0, 610.0, 450.0, 340.0]


def schedule_cost(sched, check_times=True):
    """sched[t][g] in {0, 1}. Returns cost or None when infeasible. Initial states have been
    held long enough that minimum up and down times do not bind at the start."""
    nt, ng = len(LOAD68), len(UNITS68)
    if check_times:
        for g, u in enumerate(UNITS68):
            col = [u[8]] + [sched[t][g] for t in range(nt)]
            t = 1
            while t <= nt:
                if col[t] != col[t - 1]:
                    run = 1
                    while t + run <= nt and col[t + run] == col[t]:
                        run += 1
                    need = u[6] if col[t] == 1 else u[7]
                    if run < need and t + run <= nt:      # a run cut short by the horizon is allowed
                        return None
                    t += run
                else:
                    t += 1
    total = 0.0
    for t in range(nt):
        on = [(u[0], u[1], u[2], u[3], u[4]) for g, u in enumerate(UNITS68) if sched[t][g]]
        if sum(u[2] for u in on) < 1.1 * LOAD68[t] - 1e-9:
            return None
        res = merit_dispatch(on, LOAD68[t])
        if res is None:
            return None
        total += res[0]
        for g, u in enumerate(UNITS68):
            prev = u[8] if t == 0 else sched[t - 1][g]
            if sched[t][g] and not prev:
                total += u[5]
    return total


def uc_milp():
    nt, ng = len(LOAD68), len(UNITS68)
    nv = 4 * ng * nt                      # u, v, w, p
    idx = lambda kind, g, t: kind * ng * nt + g * nt + t
    c = np.zeros(nv)
    rows, lo, hi = [], [], []

    def add(coefs, lb, ub):
        row = np.zeros(nv)
        for k, val in coefs:
            row[k] += val
        rows.append(row)
        lo.append(lb)
        hi.append(ub)

    for g, u in enumerate(UNITS68):
        for t in range(nt):
            c[idx(0, g, t)], c[idx(1, g, t)], c[idx(3, g, t)] = u[4], u[5], u[3]
            add([(idx(3, g, t), 1), (idx(0, g, t), -u[1])], 0, np.inf)
            add([(idx(3, g, t), 1), (idx(0, g, t), -u[2])], -np.inf, 0)
            co = [(idx(0, g, t), 1), (idx(1, g, t), -1), (idx(2, g, t), 1)]
            if t == 0:
                add(co, u[8], u[8])
            else:
                add(co + [(idx(0, g, t - 1), -1)], 0, 0)
            add([(idx(1, g, k), 1) for k in range(max(0, t - u[6] + 1), t + 1)] + [(idx(0, g, t), -1)], -np.inf, 0)
            add([(idx(2, g, k), 1) for k in range(max(0, t - u[7] + 1), t + 1)] + [(idx(0, g, t), 1)], -np.inf, 1)
    for t in range(nt):
        add([(idx(3, g, t), 1) for g in range(ng)], LOAD68[t], LOAD68[t])
        add([(idx(0, g, t), UNITS68[g][2]) for g in range(ng)], 1.1 * LOAD68[t], np.inf)
    integrality = np.zeros(nv)
    integrality[:ng * nt] = 1
    ub = np.ones(nv)
    ub[3 * ng * nt:] = np.inf
    res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integrality,
               bounds=Bounds(np.zeros(nv), ub))
    u = np.round(res.x[:ng * nt]).reshape(ng, nt).astype(int)
    p = res.x[3 * ng * nt:].reshape(ng, nt)
    return res.fun, u, p


def e_6_8():
    head("E.6.8", "Six-hour unit commitment")
    nt, ng = len(LOAD68), len(UNITS68)
    for u in UNITS68:
        print(f"{u[0]}: full-load average cost = {(u[4] + u[3] * u[2]) / u[2]:.2f} $/MWh")
    # priority list: commit in order until capacity covers load plus reserve
    pl = []
    for t in range(nt):
        cap, row = 0.0, [0] * ng
        for g, u in enumerate(UNITS68):
            if cap < 1.1 * LOAD68[t] - 1e-9:
                row[g] = 1
                cap += u[2]
        pl.append(row)
    pl_cost = schedule_cost(pl, check_times=False)
    pl_ok = schedule_cost(pl, check_times=True)
    print("priority list schedule (rows = hours):", pl, f"cost = {pl_cost:.0f} $, "
          f"minimum up/down times {'respected' if pl_ok is not None else 'broken'}")
    # complete enumeration, with and without minimum up/down times
    results, results_free = [], []
    for bits in itertools.product([0, 1], repeat=nt * ng):
        sched = [bits[t * ng:(t + 1) * ng] for t in range(nt)]
        cst = schedule_cost(sched, check_times=False)
        if cst is None:
            continue
        results_free.append((cst, sched))
        if schedule_cost(sched, check_times=True) is not None:
            results.append((cst, sched))
    results.sort(key=lambda r: r[0])
    results_free.sort(key=lambda r: r[0])
    best, sched = results[0]
    print(f"enumeration: {len(results_free)} schedules meet load and reserve, {len(results)} also meet up/down times")
    print(f"optimum with up/down times = {best:.0f} $ (next best {results[1][0]:.0f} $); schedule:")
    for t in range(nt):
        on = [(u[0], u[1], u[2], u[3], u[4]) for g, u in enumerate(UNITS68) if sched[t][g]]
        cst, out = merit_dispatch(on, LOAD68[t])
        cap = sum(u[2] for u in on)
        print(f"  hour {t + 1}: load {LOAD68[t]:.0f}, on = {[k.split()[0] for k in out]}, "
              f"MW = {[round(v) for v in out.values()]}, capacity {cap:.0f} vs {1.1 * LOAD68[t]:.0f}, "
              f"running cost {cst:.0f} $")
    print(f"optimum without up/down times = {results_free[0][0]:.0f} $: {results_free[0][1]}")
    fun, u, p = uc_milp()
    print(f"MILP (HiGHS via scipy): cost = {fun:.0f} $, commitment by unit = {u.tolist()}")
    assert abs(fun - best) < 1e-6
    print(f"priority list costs {pl_cost - best:.0f} $ ({100 * (pl_cost - best) / best:.2f}%) more than the optimum")


PROBLEMS = {f.__name__.replace("e_", "E.").replace("_", "."): f for f in (
    e_2_1, e_2_2, e_2_3, e_2_4, e_2_5, e_2_6, e_2_7, e_2_8,
    e_4_1, e_4_2, e_4_3, e_4_4, e_4_5, e_4_6, e_4_7, e_4_8,
    e_5_1, e_5_2, e_5_3, e_5_4, e_5_5, e_5_6, e_5_7, e_5_8,
    e_6_1, e_6_2, e_6_3, e_6_4, e_6_5, e_6_6, e_6_7, e_6_8)}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(PROBLEMS)
    for tag in wanted:
        PROBLEMS[tag]()
