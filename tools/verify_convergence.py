# -*- coding: utf-8 -*-
"""Convergence and reproducibility study for the ion-trap teaching module.

Runs the same operating point with different timesteps, random seeds and
Coulomb softening lengths, and writes the results to JSON/CSV plus a small
LaTeX table.  Intended both as an instructor-facing utility and as the
evidence behind Table III of the manuscript.

Usage:
    python verify_convergence.py            # full study (~10 min)
    python verify_convergence.py --quick    # smoke test (~1 min)
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import srteaching8 as st


def build_trap(U_ec, params):
    V_rf = st.calc_vrf_for_q(params["target_q"], params["mass_u"], 1,
                             params["omega_rf"], params["r0"])
    return st.TrapConfig(V_rf=V_rf, U_ec=U_ec, omega_rf=params["omega_rf"],
                         r0=params["r0"], z0=params["z0"],
                         kappa=params["kappa"])


def initial_conditions(sim, n_ions, alpha):
    if alpha < 0.015:
        spacing, r_off, zz, amp = 8e-6, 0.0, False, 0.0
    elif alpha < 0.15:
        spacing, r_off, zz, amp = 5e-6, 0.1e-6, True, 2.0e-6
    else:
        spacing, r_off, zz, amp = 3e-6, 0.5e-6, False, 0.0
    sim.initialize_ions(n_ions=n_ions, initial_spacing=spacing,
                        random_offset=r_off, zigzag_seed=zz,
                        zigzag_amplitude=amp)
    sim.minimize_energy(steps=20000, initial_temp=0.05)


def run_point(U_ec, dt, duration_ms, seed, r_soft, params):
    np.random.seed(seed)
    trap = build_trap(U_ec, params)
    stable, reason = trap.is_stable_for(params["mass_u"] * st.Constants.m_u, 1)
    if not stable:
        return {"stable": False, "reason": reason, "U_ec": U_ec,
                "dt_ns": dt * 1e9, "seed": seed, "r_soft_nm": r_soft * 1e9}

    n_steps = int(round(duration_ms * 1e-3 / dt))
    save_interval = max(500, n_steps // 100)
    sim = st.LaserCoolingSimulator(trap, "Sr", dt=dt, n_steps=n_steps,
                                   r_soft=r_soft, cooling_dimensions=1)
    initial_conditions(sim, params["n_ions"], trap.alpha)

    t0 = time.perf_counter()
    sim.run(n_steps=n_steps, save_interval=save_interval)
    wall = time.perf_counter() - t0

    hist = sim.temp_history
    start = int(0.8 * len(hist))
    avg = hist[start:].mean(axis=0)
    final_pos = sim.trajectory[-1]
    r_max = float(np.sqrt(final_pos[:, 0] ** 2 + final_pos[:, 1] ** 2).max())
    z_range = float(final_pos[:, 2].max() - final_pos[:, 2].min())

    return {
        "stable": True,
        "U_ec": U_ec,
        "dt_ns": dt * 1e9,
        "duration_ms": duration_ms,
        "n_steps": n_steps,
        "seed": seed,
        "r_soft_nm": r_soft * 1e9,
        "n_ions": params["n_ions"],
        "alpha": float(trap.alpha),
        "q": float(trap.mathieu_q),
        "a_z": float(trap.mathieu_a),
        "T_sec_mK": float(avg[0] * 1e3),
        "T_mm_mK": float(avg[1] * 1e3),
        "Tz_sec_mK": float(avg[4] * 1e3),
        "Tx_mm_mK": float(avg[5] * 1e3),
        "Ty_mm_mK": float(avg[6] * 1e3),
        "Tz_mm_mK": float(avg[7] * 1e3),
        "r_max_um": r_max * 1e6,
        "z_range_um": z_range * 1e6,
        "wall_s": wall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--U", type=float, default=10.0)
    ap.add_argument("--duration", type=float, default=0.5,
                    help="simulated duration in ms")
    args = ap.parse_args()

    params = dict(target_q=0.2, mass_u=st.ION_DATABASE["Sr"].mass_u,
                  omega_rf=2 * np.pi * 2e6, r0=3.5e-3, z0=10.35e-3,
                  kappa=0.115, n_ions=50)

    if args.quick:
        dt_list = [2.0e-9, 1.0e-9]
        seeds = [42, 43]
        soft_list = [1.0e-8]
        duration = 0.2
    else:
        dt_list = [2.0e-9, 1.0e-9, 0.5e-9]
        seeds = [42, 43, 44]
        soft_list = [3.0e-8, 1.0e-8, 3.0e-9]
        duration = args.duration

    rows = []

    print("=" * 70)
    print("  Timestep convergence")
    print("=" * 70)
    for dt in dt_list:
        rows.append(run_point(args.U, dt, duration, 42, 1.0e-8, params))

    print("=" * 70)
    print("  Seed ensemble")
    print("=" * 70)
    for seed in seeds:
        rows.append(run_point(args.U, 1.0e-9, duration, seed, 1.0e-8, params))

    print("=" * 70)
    print("  Softening sensitivity")
    print("=" * 70)
    for r_soft in soft_list:
        rows.append(run_point(args.U, 1.0e-9, duration, 42, r_soft, params))

    out_dir = os.path.join(HERE, "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    json_path = os.path.join(out_dir, f"convergence_{stamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"params": {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                              for k, v in params.items()},
                   "rows": rows}, f, indent=2)

    # tidy CSV
    csv_path = os.path.join(out_dir, f"convergence_{stamp}.csv")
    keys = ["U_ec", "dt_ns", "duration_ms", "seed", "r_soft_nm",
            "T_sec_mK", "T_mm_mK", "Tz_sec_mK", "Tz_mm_mK",
            "r_max_um", "wall_s"]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for row in rows:
            if row.get("stable"):
                f.write(",".join(str(row.get(k, "")) for k in keys) + "\n")

    print("\nWrote", os.path.abspath(json_path))
    print("Wrote", os.path.abspath(csv_path))
    for row in rows:
        if row.get("stable"):
            print(f"dt={row['dt_ns']:.1f} ns seed={row['seed']} "
                  f"soft={row['r_soft_nm']:.0f} nm  "
                  f"Tsec={row['T_sec_mK']:.2f} mK  Tmm={row['T_mm_mK']:.1f} mK  "
                  f"wall={row['wall_s']:.1f} s")


if __name__ == "__main__":
    main()



