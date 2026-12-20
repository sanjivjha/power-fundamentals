"""Appendix B, Cheat sheet: every computed number in the appendix.

Run from the repository root:
    python3 companion/appB_per_unit_reference.py

Needs NumPy only. Runs in under a second. Published inputs are typed in below with their
sources (see online/references.md); everything else is computed here.
"""
import numpy as np

SQ3 = np.sqrt(3)
F = 50.0
W = 2 * np.pi * F
C_LIGHT = 299_792.458          # km/s
S_BASE = 100.0                 # MVA, system power base; change it here to rebase every result


def hdr(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def base_table(s_base=S_BASE):
    hdr(f"B.1 Base impedance and current on a {s_base:.0f} MVA base")
    for kv in (765, 400, 220, 132, 66, 33, 11, 0.415, 500, 345, 230, 138, 69):
        zb = kv**2 / s_base
        ib = s_base / (SQ3 * kv)          # kA
        print(f"  {kv:>7} kV: Zbase = {zb:10.4f} ohm, Ibase = {ib*1000:10.1f} A")


def base_change():
    hdr("B.2 Change of base")
    z = 0.125 * (S_BASE / 315)
    print(f"  315 MVA, 12.5% -> {S_BASE:.0f} MVA: {z:.4f} pu")
    z = 0.25 * (16.5 / 15.75) ** 2 * (S_BASE / 500)
    print(f"  500 MVA 16.5 kV generator X' = 0.25 on 15.75 kV, {S_BASE:.0f} MVA: {z:.4f} pu")
    for kv in (400, 220):
        print(f"  same 315 MVA transformer in ohms on the {kv} kV side: {0.125 * kv**2 / 315:.2f} ohm")
    print(f"  ratio of the two ohmic values = {(400/220)**2:.3f} = (400/220)^2")


def line_pu():
    hdr(f"B.3 Chapter 2 line in per unit (400 kV, 300 km, {S_BASE:.0f} MVA)")
    r, x, b, L = 0.030, 0.332, 3.47e-6, 300
    zb = 400**2 / S_BASE
    print(f"  R = {r*L/zb:.5f} pu, X = {x*L/zb:.5f} pu, B = {b*L*zb:.4f} pu")
    print(f"  charging at 1 pu = {b*L*400**2:.1f} Mvar")
    print(f"  X/R = {x/r:.1f}")


def three_phase():
    hdr("B.4 Three-phase relations")
    s, kv = 2.5, 11.0
    print(f"  2.5 MVA at 11 kV: I = {s/(SQ3*kv)*1000:.1f} A")
    v_ph = 400 / SQ3
    print(f"  400 kV line-to-line = {v_ph:.1f} kV line-to-neutral; peak phase {v_ph*np.sqrt(2):.1f} kV")
    print(f"  delta 30 ohm per phase = wye {30/3:.1f} ohm per phase")


def seq():
    hdr("B.5 Symmetrical components")
    a = np.exp(2j * np.pi / 3)
    A = np.array([[1, 1, 1], [1, a * a, a], [1, a, a * a]])
    Ai = np.linalg.inv(A)
    print("  A^-1 * 3 =\n", np.round(Ai * 3, 4))
    I = np.array([1.0, 0, 0])
    print(f"  Ia = 1, Ib = Ic = 0 -> I0, I1, I2 = {np.round(Ai @ I, 4)}")
    V = np.array([1.0, 0.9 * a * a, 1.0 * a])            # phase b sagged to 0.9 pu
    s = Ai @ V
    print(f"  Va = 1, Vb = 0.9 at -120, Vc = 1 at 120 -> |V0|, |V1|, |V2| = {np.round(abs(s), 4)}")
    print(f"  unbalance factor |V2|/|V1| = {abs(s[2])/abs(s[1])*100:.2f}%")
    # power invariance check
    Iabc = np.array([1.0 * np.exp(-0.3j), 0.8 * a * a, 0.9 * a])
    Sabc = np.sum(V * np.conj(Iabc)); I012 = Ai @ Iabc
    S012 = 3 * np.sum(s * np.conj(I012))
    print(f"  S from phases {Sabc:.4f}; 3 * S from sequences {S012:.4f}")


def lines_from_sil():
    hdr("B.6 Line constants implied by POSOCO SIL values (lossless, v = 0.98 c)")
    v = 0.98 * C_LIGHT
    # (label, kV, SIL MVA, sub-conductors, conductor DC resistance at 20 C ohm/km)
    rows = [("765 kV quad Bersimis", 765, 2194, 4, 0.04242),
            ("400 kV quad Moose", 400, 681, 4, 0.05595),
            ("400 kV triple Snowbird", 400, 636, 3, 0.05518),
            ("400 kV twin Moose", 400, 517, 2, 0.05595)]
    for lab, kv, sil, n, rdc in rows:
        zc = kv**2 / sil
        x = W * zc / v                    # ohm/km: omega L, with L = Zc / v
        b = W / (zc * v) * 1e6            # uS/km: omega C, with C = 1 / (Zc v)
        r = rdc / n
        print(f"  {lab}: Zc = {zc:5.0f} ohm, x = {x:.3f} ohm/km, b = {b:.2f} uS/km, "
              f"r(dc,20C) = {r:.4f} ohm/km, X/R = {x/r:.0f}")
    hdr("B.6b Single-conductor lines (Za'ter and Hodge, 2026): implied Zc and SIL")
    for lab, kv, r, x, c_nf in (("132 kV single Zebra", 132, 0.075, 0.40, 8.9),
                                ("400 kV twin ACSR", 400, 0.025, 0.30, 12.75)):
        Lh = x / W; Cf = c_nf * 1e-9
        zc = np.sqrt(Lh / Cf); vel = 1 / np.sqrt(Lh * Cf)
        print(f"  {lab}: b = {W*Cf*1e6:.2f} uS/km, Zc = {zc:.0f} ohm, SIL = {kv**2/zc:.0f} MW, "
              f"wave speed = {vel/C_LIGHT:.3f} c, X/R = {x/r:.1f}")


def fault_level():
    hdr("B.7 Source impedance from fault level (IEC 60076-5 Table 2 values)")
    for kv_m, ssc in ((765, 83_500), (420, 40_000), (245, 20_000), (145, 10_000), (36, 1_000)):
        print(f"  Um {kv_m} kV, {ssc:,} MVA: Zs = {S_BASE/ssc:.4f} pu on {S_BASE:.0f} MVA")
    print(f"  dV for 100 Mvar on 10,000 MVA: {100/10000*100:.1f}%")


def inertia():
    hdr("B.8 Inertia on a common base")
    units = [(500, 3.0), (250, 4.0)]                # MVA, H on own base (assumed, for illustration)
    ek = sum(s * h for s, h in units)
    print(f"  stored energy = {ek:,.0f} MW s; H on {S_BASE:.0f} MVA = {ek/S_BASE:.2f} s; "
          f"H on total rating {sum(s for s,_ in units)} MVA = {ek/sum(s for s,_ in units):.2f} s")


if __name__ == "__main__":
    base_table(); base_change(); line_pu(); three_phase(); seq(); lines_from_sil(); fault_level(); inertia()
