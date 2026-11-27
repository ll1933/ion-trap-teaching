# -*- coding: utf-8 -*-
"""Short end-to-end test of the simulation module.

Runs a 10-ion, 2000-step simulation and checks that the output is finite.
Intended for continuous integration and for instructors checking an install.

Usage:
    python tools/test_smoke.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import srteaching8 as st


def main():
    omega = 2 * np.pi * 2e6
    v_rf = st.calc_vrf_for_q(0.2, st.ION_DATABASE["Sr"].mass_u, 1,
                             omega, 3.5e-3)
    trap = st.TrapConfig(V_rf=v_rf, U_ec=10.0, omega_rf=omega,
                         r0=3.5e-3, z0=10.35e-3, kappa=0.115)
    sim = st.LaserCoolingSimulator(trap, "Sr", dt=1e-9, n_steps=2000,
                                   r_soft=1e-8, cooling_dimensions=1)
    sim.initialize_ions(n_ions=10, initial_spacing=8e-6)
    sim.minimize_energy(steps=1000, initial_temp=0.05)
    temperature = sim.run(n_steps=2000, save_interval=500)

    assert np.isfinite(temperature), "non-finite temperature"
    assert np.all(np.isfinite(sim.positions)), "non-finite positions"
    assert np.all(np.isfinite(sim.velocities)), "non-finite velocities"
    r_max = float(np.max(np.sqrt(sim.positions[:, 0] ** 2
                                 + sim.positions[:, 1] ** 2)))
    assert r_max < trap.r0, "ion outside the trap"
    print(f"smoke test passed: T_sec = {temperature:.3e} K, "
          f"r_max = {r_max:.3e} m")


if __name__ == "__main__":
    main()

