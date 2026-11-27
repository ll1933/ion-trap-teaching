# -*- coding: utf-8 -*-
"""
Sr+ Coulomb-crystal simulation and publication-figure generator.

This version is intended for an SSCI education manuscript. It keeps the
physics model explicit, writes a versioned cache, saves simulation metadata,
and exports only publication-style figures to an isolated output directory.

Run:
    python srteaching8.py

Optional environment variables:
    SRTEACHING_TOTAL_STEPS   default 8000000
    SRTEACHING_SAVE_INTERVAL default 20000
    SRTEACHING_N_RUNS        default 1
    SRTEACHING_N_IONS        default 50
    SRTEACHING_SOURCE_PKL    explicit external cache to import

Output:
    teaching_output_srteaching8/
"""

import numpy as np
from numba import njit, prange, config as numba_config
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
from typing_extensions import Literal
from time import perf_counter
import warnings
import os
import pickle
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter
from scipy.special import mathieu_a, mathieu_b
from matplotlib.ticker import MaxNLocator

warnings.filterwarnings('ignore')

# =====================================================================
# 0. 全局配置
# =====================================================================
numba_config.THREADING_LAYER = 'default'
numba_config.THREADS_PER_PROCESS = 2

TEACHING_RC = {
    'font.size': 18, 'axes.titlesize': 20, 'axes.labelsize': 20,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 14,
    'figure.titlesize': 22, 'axes.facecolor': 'white',
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.linewidth': 2, 'xtick.major.width': 2, 'ytick.major.width': 2,
}

PUBLICATION_RC = {
    'font.family': 'Arial',
    'font.size': 7.5,
    'axes.titlesize': 8.5,
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'axes.linewidth': 0.7,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 600,
}

# =====================================================================
# 1. 物理常数与离子数据库
# =====================================================================
class Constants:
    q_e = 1.602176634e-19
    m_u = 1.66053906660e-27
    k_B = 1.380649e-23
    EPS0 = 8.854187817e-12
    OOFPE = 1.0 / (4 * np.pi * EPS0)
    hbar = 1.054571817e-34

@dataclass
class IonSpecies:
    name: str; mass_u: float; Z: int
    wavelength: float = None; gamma: float = None
    typical_detuning: float = None; typical_saturation: float = 1.0
    @property
    def mass_kg(self): return self.mass_u * Constants.m_u
    @property
    def charge_c(self): return self.Z * Constants.q_e

ION_DATABASE = {
    'Sr': IonSpecies('Sr-88+', 87.905, 1, 422e-9, 2*np.pi*20.4e6, -10e6*2*np.pi, 2.0),
    'Ca': IonSpecies('Ca-40+', 39.962, 1, 397e-9, 2*np.pi*22.4e6, -10e6*2*np.pi, 2.0)
}

# =====================================================================
# 2. 阱配置
# =====================================================================
def calc_vrf_for_q(target_q, mass_u, Z, omega_rf, r0):
    m = mass_u * Constants.m_u
    return target_q * m * (omega_rf**2) * (r0**2) / (2 * Z * Constants.q_e)

def calc_a_parameter(U_ec, mass_u, Z, omega_rf, z0, kappa=0.115):
    m = mass_u * Constants.m_u
    return -4 * Z * Constants.q_e * kappa * U_ec / (m * (omega_rf**2) * (z0**2))

def paul_trap_first_stability_bounds(q_values):
    """First stability region for simultaneous transverse Paul-trap stability.

    A single Mathieu equation is stable between a0(q) and b1(q).  A linear Paul
    trap must confine both transverse axes, whose Mathieu parameters have
    opposite signs.  The plotted stability zone is therefore the intersection
    of the two single-axis regions:
        max[a0(q), -b1(q)] < a < min[b1(q), -a0(q)].
    This is the lobe commonly shown in ion-trap a-q stability diagrams.
    """
    q_arr = np.asarray(q_values, dtype=float)
    a0 = mathieu_a(0, q_arr)
    b1 = mathieu_b(1, q_arr)
    lower = np.maximum(a0, -b1)
    upper = np.minimum(b1, -a0)
    if np.isscalar(q_values):
        return float(lower), float(upper)
    return lower, upper

@dataclass
class TrapConfig:
    V_rf: float = 100.0; U_ec: float = 40.0
    omega_rf: float = 2*np.pi*2e6; r0: float = 3.5e-3
    z0: float = 10e-3; kappa: float = 0.115

    def get_secular_frequencies(self, m, Z):
        q = Z * Constants.q_e
        omega_0_sq = (q*self.V_rf)**2 / (m**2 * self.omega_rf**2 * self.r0**4)
        omega_z_sq = 2 * q * self.kappa * self.U_ec / (m * self.z0**2)
        omega_r_sq = 0.5 * omega_0_sq - 0.5 * omega_z_sq
        omega_r = np.sqrt(max(0, omega_r_sq))
        omega_z = np.sqrt(max(0, omega_z_sq))
        return omega_r, omega_r, omega_z

    def is_stable_for(self, m, Z):
        q = Z * Constants.q_e
        mathieu_q = 2 * q * self.V_rf / (m * self.omega_rf**2 * self.r0**2)
        mathieu_a_value = self.mathieu_a
        omega_0_sq = (q*self.V_rf)**2 / (m**2 * self.omega_rf**2 * self.r0**4)
        omega_z_sq = 2 * q * self.kappa * self.U_ec / (m * self.z0**2)
        omega_r_sq = 0.5 * omega_0_sq - 0.5 * omega_z_sq
        if omega_z_sq <= 0 or not np.isfinite(omega_z_sq): return False, "nonpositive axial"
        if omega_r_sq <= 0 or not np.isfinite(omega_r_sq): return False, f"omega_r_sq<=0"
        if mathieu_q <= 0: return False, f"q={mathieu_q:.4f} unstable"
        lower, upper = paul_trap_first_stability_bounds(mathieu_q)
        if mathieu_a_value < lower or mathieu_a_value > upper:
            return False, f"a={mathieu_a_value:.4f} outside first stability region"
        return True, "stable"

    @property
    def alpha(self):
        ref = ION_DATABASE['Sr']
        omega_r, _, omega_z = self.get_secular_frequencies(ref.mass_kg, ref.Z)
        return (omega_z/omega_r)**2 if omega_r > 0 else float('inf')

    @property
    def mathieu_q(self):
        ref = ION_DATABASE['Sr']
        q = ref.Z * Constants.q_e
        return 2 * q * self.V_rf / (ref.mass_kg * self.omega_rf**2 * self.r0**2)

    @property
    def mathieu_a(self):
        return calc_a_parameter(self.U_ec, ION_DATABASE['Sr'].mass_u, 1, self.omega_rf, self.z0, self.kappa)

# =====================================================================
# 3. 激光配置
# =====================================================================
@dataclass
class LaserConfig:
    wavelength: float; gamma: float; detuning: float
    saturation: float = 2.0; counter_propagating: bool = True
    beta: float = None; D_p_total: float = None
    def __post_init__(self):
        k = 2*np.pi/self.wavelength; s0 = self.saturation
        delta = self.detuning; gamma = self.gamma
        denom = 1 + s0 + (2*delta/gamma)**2
        R_scatt = (gamma/2) * s0 / denom
        self.beta = -Constants.hbar * k**2 * 4*delta*s0 / (gamma * denom**2)
        D_p_single = (Constants.hbar*k)**2 * R_scatt
        self.D_p_total = 2.0 * D_p_single
        self.k_laser = k; self.denom_base = denom
    @property
    def doppler_limit(self): return Constants.hbar * abs(self.gamma) / (2 * Constants.k_B)
    @property
    def effective_beta(self): return 2.0 * abs(self.beta)

# =====================================================================
# 4. 力计算 (Numba)
# =====================================================================
@njit(cache=True, fastmath=True, parallel=True)
def compute_forces_explicit_rf(positions, velocities, masses, charges, is_laser_cooled,
                               omega_x, omega_y, omega_z, OOFPE, n,
                               V_rf, omega_rf, r0, t, r_soft=1.0e-8,
                               cooling_dimensions=1,
                               laser_k=0.0, laser_delta=0.0, laser_gamma=1.0,
                               laser_s0=1.0, hbar=1.054571817e-34,
                               counter_propagating=True):
    V_t = V_rf * np.cos(omega_rf * t)
    forces = np.empty((n, 3), dtype=np.float64)
    for i in prange(n):
        x, y, z = positions[i,0], positions[i,1], positions[i,2]
        q, m = charges[i], masses[i]
        omega_z_sq = omega_z[i] * omega_z[i]
        fx = -q * V_t * x / (r0*r0) + 0.5 * m * omega_z_sq * x
        fy =  q * V_t * y / (r0*r0) + 0.5 * m * omega_z_sq * y
        fz = -m * omega_z_sq * z
        for j in range(n):
            if i == j: continue
            dx = x - positions[j,0]; dy = y - positions[j,1]; dz = z - positions[j,2]
            r_sq = dx*dx + dy*dy + dz*dz
            r_eff = np.sqrt(r_sq + r_soft*r_soft)
            r_cubed = r_eff * r_eff * r_eff
            if r_cubed > 1e-30:
                prefactor = OOFPE * q * charges[j] / r_cubed
                fx += prefactor * dx; fy += prefactor * dy; fz += prefactor * dz
        if is_laser_cooled[i]:
            if cooling_dimensions == 3:
                vx = velocities[i,0]
                denom_xm = 1.0 + laser_s0 + (2.0*(laser_delta - laser_k*vx)/laser_gamma)**2
                R_xm = 0.5 * laser_gamma * laser_s0 / denom_xm
                fx += hbar * laser_k * R_xm
                if counter_propagating:
                    denom_xp = 1.0 + laser_s0 + (2.0*(laser_delta + laser_k*vx)/laser_gamma)**2
                    R_xp = 0.5 * laser_gamma * laser_s0 / denom_xp
                    fx -= hbar * laser_k * R_xp
                vy = velocities[i,1]
                denom_ym = 1.0 + laser_s0 + (2.0*(laser_delta - laser_k*vy)/laser_gamma)**2
                R_ym = 0.5 * laser_gamma * laser_s0 / denom_ym
                fy += hbar * laser_k * R_ym
                if counter_propagating:
                    denom_yp = 1.0 + laser_s0 + (2.0*(laser_delta + laser_k*vy)/laser_gamma)**2
                    R_yp = 0.5 * laser_gamma * laser_s0 / denom_yp
                    fy -= hbar * laser_k * R_yp
            vz = velocities[i,2]
            denom_zm = 1.0 + laser_s0 + (2.0*(laser_delta - laser_k*vz)/laser_gamma)**2
            R_zm = 0.5 * laser_gamma * laser_s0 / denom_zm
            fz += hbar * laser_k * R_zm
            if counter_propagating:
                denom_zp = 1.0 + laser_s0 + (2.0*(laser_delta + laser_k*vz)/laser_gamma)**2
                R_zp = 0.5 * laser_gamma * laser_s0 / denom_zp
                fz -= hbar * laser_k * R_zp
        forces[i,0] = fx; forces[i,1] = fy; forces[i,2] = fz
    return forces

@njit(cache=True, fastmath=True, parallel=True)
def compute_forces_pseudo(positions, masses, charges, omega_x, omega_y, omega_z, OOFPE, n, r_soft=1.0e-8):
    forces = np.empty((n, 3), dtype=np.float64)
    for i in prange(n):
        x, y, z = positions[i,0], positions[i,1], positions[i,2]
        m = masses[i]
        fx = -m * omega_x[i]*omega_x[i] * x
        fy = -m * omega_y[i]*omega_y[i] * y
        fz = -m * omega_z[i]*omega_z[i] * z
        for j in range(n):
            if i == j: continue
            dx = x - positions[j,0]; dy = y - positions[j,1]; dz = z - positions[j,2]
            r_sq = dx*dx + dy*dy + dz*dz
            r_eff = np.sqrt(r_sq + r_soft*r_soft)
            r_cubed = r_eff * r_eff * r_eff
            if r_cubed > 1e-30:
                prefactor = OOFPE * charges[i] * charges[j] / r_cubed
                fx += prefactor * dx; fy += prefactor * dy; fz += prefactor * dz
        forces[i,0] = fx; forces[i,1] = fy; forces[i,2] = fz
    return forces

@njit(cache=True, fastmath=True)
def velocity_verlet_step(positions, velocities, accelerations, dt, n):
    dt_half = dt * 0.5
    for i in range(n):
        for d in range(3):
            velocities[i,d] += accelerations[i,d] * dt_half
            positions[i,d] += velocities[i,d] * dt

@njit(cache=True, fastmath=True)
def velocity_verlet_second_half(velocities, accelerations, forces, masses, dt, n):
    """Second half-kick of the velocity-Verlet step.

    Kept in a compiled kernel: performing this 3N-element update in Python
    dominated the wall time of long runs for N=50, because every element
    access was a NumPy scalar operation. Moving it here gives a large
    speed-up with no change to the integrator.
    """
    dt_half = dt * 0.5
    for i in range(n):
        inv_m = 1.0 / masses[i]
        for d in range(3):
            a = forces[i,d] * inv_m
            velocities[i,d] += a * dt_half
            accelerations[i,d] = a

@njit(cache=True, fastmath=True)
def apply_hard_wall_boundary(positions, velocities, r0, z0, n):
    r_boundary = 0.95 * r0; z_boundary = 0.95 * z0
    for i in range(n):
        r_sq = positions[i,0]**2 + positions[i,1]**2
        if r_sq > r_boundary**2:
            r = np.sqrt(r_sq)
            vr = (velocities[i,0]*positions[i,0] + velocities[i,1]*positions[i,1]) / r
            if vr > 0:
                factor = 2.0 * vr / r
                velocities[i,0] -= factor * positions[i,0]
                velocities[i,1] -= factor * positions[i,1]
            scale = r_boundary / r
            positions[i,0] *= scale; positions[i,1] *= scale
        if abs(positions[i,2]) > z_boundary:
            if positions[i,2] * velocities[i,2] > 0:
                velocities[i,2] *= -1
            positions[i,2] = np.sign(positions[i,2]) * z_boundary

@njit(cache=True, fastmath=True)
def ion_reached_boundary(positions, r0, z0, n, margin=0.95):
    r_boundary = margin * r0; z_boundary = margin * z0
    for i in range(n):
        r_sq = positions[i,0]**2 + positions[i,1]**2
        if r_sq > r_boundary**2 or abs(positions[i,2]) > z_boundary:
            return True
    return False

@njit(cache=True, fastmath=True)
def apply_photon_recoil(velocities, masses, is_laser_cooled, D_p_total, dt, n):
    sigma_factor = np.sqrt(2.0 * D_p_total * dt)
    for i in range(n):
        if is_laser_cooled[i]:
            sigma_v = sigma_factor / masses[i]
            theta = np.random.random() * 2.0 * np.pi
            phi = np.arccos(2.0 * np.random.random() - 1.0)
            velocities[i,0] += sigma_v * np.sin(phi) * np.cos(theta)
            velocities[i,1] += sigma_v * np.sin(phi) * np.sin(theta)
            velocities[i,2] += sigma_v * np.cos(phi)

@njit(cache=True, fastmath=True)
def compute_temperatures_documentation(velocity_buffer, masses, is_laser_cooled, k_B, n, avg_window):
    v_secular = np.zeros((n,3), dtype=np.float64)
    v_second_moment = np.zeros((n,3), dtype=np.float64)
    v_cm = np.zeros(3, dtype=np.float64)
    mass_sum = 0.0
    for i in range(n):
        mass_sum += masses[i]
        for d in range(3):
            sum_v = 0.0; sum_v_sq = 0.0
            for j in range(avg_window):
                v = velocity_buffer[j,i,d]
                sum_v += v; sum_v_sq += v*v
            v_secular[i,d] = sum_v / avg_window
            v_second_moment[i,d] = sum_v_sq / avg_window
            v_cm[d] += masses[i] * v_secular[i,d]
    for d in range(3): v_cm[d] /= max(mass_sum, 1e-300)
    v_rms_sq = np.zeros((n,3), dtype=np.float64)
    for i in range(n):
        for d in range(3):
            v_mean_abs = v_secular[i,d]
            v_secular[i,d] = v_mean_abs - v_cm[d]
            v_rms_sq[i,d] = max(0.0, v_second_moment[i,d] - 2.0*v_cm[d]*v_mean_abs + v_cm[d]*v_cm[d])
    v_secular_sq = v_secular ** 2
    n_cool = 0
    for i in range(n):
        if is_laser_cooled[i]: n_cool += 1
    if n_cool == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, v_secular, v_rms_sq
    KE_sec = np.zeros(3, dtype=np.float64)
    for i in range(n):
        if is_laser_cooled[i]:
            for d in range(3): KE_sec[d] += 0.5 * masses[i] * v_secular_sq[i,d]
    KE_tot = np.zeros(3, dtype=np.float64)
    for i in range(n):
        if is_laser_cooled[i]:
            for d in range(3): KE_tot[d] += 0.5 * masses[i] * v_rms_sq[i,d]
    KE_mm = KE_tot - KE_sec
    for d in range(3):
        if KE_mm[d] < 0.0: KE_mm[d] = 0.0
    Tx_sec = 2.0 * KE_sec[0] / (n_cool * k_B)
    Ty_sec = 2.0 * KE_sec[1] / (n_cool * k_B)
    Tz_sec = 2.0 * KE_sec[2] / (n_cool * k_B)
    Tx_mm = 2.0 * KE_mm[0] / (n_cool * k_B)
    Ty_mm = 2.0 * KE_mm[1] / (n_cool * k_B)
    Tz_mm = 2.0 * KE_mm[2] / (n_cool * k_B)
    T_sec = (Tx_sec + Ty_sec + Tz_sec) / 3.0
    T_mm = (Tx_mm + Ty_mm + Tz_mm) / 3.0
    return T_sec, T_mm, Tx_sec, Ty_sec, Tz_sec, Tx_mm, Ty_mm, Tz_mm, v_secular, v_rms_sq

# =====================================================================
# 5. 模拟核心
# =====================================================================
def run_simulation_core(positions, velocities, accelerations, masses, charges,
                        is_laser_cooled, ion_types, n_steps, dt, save_interval,
                        omega_x, omega_y, omega_z, laser_k, laser_delta, laser_gamma, laser_s0,
                        D_p_total, OOFPE, omega_rf, trap, T_doppler, r_soft=1.0e-8,
                        cooling_dimensions=1, counter_propagating=True):
    n_ions = positions.shape[0]
    n_steps = (n_steps // save_interval) * save_interval
    n_saves = (n_steps // save_interval) + 1
    rf_period = 2 * np.pi / omega_rf
    steps_per_period = int(rf_period / dt)
    avg_window = steps_per_period

    trajectory = np.empty((n_saves, n_ions, 3), dtype=np.float64)
    temp_history = np.empty((n_saves, 12), dtype=np.float64)
    time_history = np.empty(n_saves, dtype=np.float64)
    forces = np.empty((n_ions, 3), dtype=np.float64)

    v_buffer_size = max(avg_window, 200)
    velocity_buffer = np.zeros((v_buffer_size, n_ions, 3), dtype=np.float64)
    buffer_idx = 0

    spatial_analysis_start = int(0.8 * n_saves)
    ion_sec_temp_history = []
    ion_mm_temp_history = []

    V_rf = trap.V_rf; r0 = trap.r0; z0 = trap.z0
    n_cool = np.sum(is_laser_cooled)
    sim_time_ms = n_steps * dt * 1000

    print(f"\n[Sim] {n_ions} ions | U_ec={trap.U_ec:.1f}V | q={trap.mathieu_q:.4f} | a={trap.mathieu_a:.6f}")
    print(f"       Steps={n_steps:,} | SimTime={sim_time_ms:.2f}ms | save_interval={save_interval}")

    t0 = perf_counter(); last_print = t0; save_idx = 0

    for step in range(n_steps):
        current_time = step * dt
        velocity_verlet_step(positions, velocities, accelerations, dt, n_ions)
        if ion_reached_boundary(positions, r0, z0, n_ions):
            trajectory[save_idx] = positions.copy()
            time_history[save_idx] = current_time * 1000
            temp_history[save_idx] = np.nan; temp_history[save_idx, 9] = current_time * 1000
            save_idx += 1
            print(f"  [Sim] Ion escaped at t={current_time*1000:.3f}ms")
            break

        forces_new = compute_forces_explicit_rf(
            positions, velocities, masses, charges, is_laser_cooled,
            omega_x, omega_y, omega_z, OOFPE, n_ions,
            V_rf, omega_rf, r0, current_time + dt, r_soft, cooling_dimensions,
            laser_k, laser_delta, laser_gamma, laser_s0, Constants.hbar, counter_propagating
        )
        velocity_verlet_second_half(velocities, accelerations, forces_new,
                                    masses, dt, n_ions)
        apply_photon_recoil(velocities, masses, is_laser_cooled, D_p_total, dt, n_ions)
        velocity_buffer[buffer_idx % v_buffer_size] = velocities.copy()
        buffer_idx += 1

        if step % save_interval == 0 and save_idx < n_saves:
            trajectory[save_idx] = positions.copy()
            time_history[save_idx] = current_time * 1000
            if buffer_idx >= avg_window:
                recent_v = np.zeros((avg_window, n_ions, 3), dtype=np.float64)
                for i in range(avg_window):
                    buf_idx = (buffer_idx - avg_window + i) % v_buffer_size
                    recent_v[i] = velocity_buffer[buf_idx]
                (T_sec, T_mm, Tx_s, Ty_s, Tz_s, Tx_m, Ty_m, Tz_m,
                 v_sec_per_ion, v_rms_sq_per_ion) = compute_temperatures_documentation(
                    recent_v, masses, is_laser_cooled, Constants.k_B, n_ions, avg_window
                )
                ion_sec_sq = v_sec_per_ion ** 2
                ion_mm_sq = v_rms_sq_per_ion - ion_sec_sq
                ion_mm_sq = np.maximum(ion_mm_sq, 0)
                if save_idx >= spatial_analysis_start:
                    ion_sec_temp_history.append(ion_sec_sq.copy())
                    ion_mm_temp_history.append(ion_mm_sq.copy())
                T_total = T_sec + T_mm
                mm_ratio = (T_mm / T_sec * 100) if T_sec > 1e-10 else 0.0
                temp_history[save_idx] = [
                    T_sec, T_mm, Tx_s, Ty_s, Tz_s, Tx_m, Ty_m, Tz_m,
                    T_total, current_time * 1000, 0.0, mm_ratio
                ]
            else:
                v_inst = velocities.copy()
                KE = np.zeros(3)
                for i in range(n_ions):
                    if is_laser_cooled[i]:
                        for d in range(3): KE[d] += 0.5 * masses[i] * v_inst[i,d]**2
                n_c = max(1, n_cool)
                Tx = 2.0*KE[0]/(n_c*Constants.k_B); Ty = 2.0*KE[1]/(n_c*Constants.k_B); Tz = 2.0*KE[2]/(n_c*Constants.k_B)
                T_sec = (Tx+Ty+Tz)/3.0
                temp_history[save_idx] = [T_sec, 0.0, Tx, Ty, Tz, 0.0, 0.0, 0.0, T_sec, current_time*1000, 1.0, 0.0]
            save_idx += 1
            current = perf_counter()
            if current - last_print > 10.0:
                progress = step / n_steps * 100
                recent_temp = temp_history[save_idx - 1]
                print(f"  {progress:.1f}% | T_sec={recent_temp[0]*1e3:.2f}mK | T_mm={recent_temp[1]*1e3:.2f}mK")
                last_print = current

    total_time = perf_counter() - t0
    print(f"\n[Sim] Done in {total_time/60:.1f}min")
    actual_saves = save_idx
    start_avg = int(0.8 * actual_saves)
    final_T_sec = np.mean(temp_history[start_avg:actual_saves, 0])
    final_T_mm = np.mean(temp_history[start_avg:actual_saves, 1])
    final_ratio = np.mean(temp_history[start_avg:actual_saves, 11])
    print(f"  Final: T_sec={final_T_sec*1e3:.2f}mK | T_mm={final_T_mm*1e3:.2f}mK | MM={final_ratio:.1f}%")

    ion_sec_sq_array = np.array(ion_sec_temp_history) if ion_sec_temp_history else np.array([])
    ion_mm_sq_array = np.array(ion_mm_temp_history) if ion_mm_temp_history else np.array([])
    return (trajectory[:actual_saves], temp_history[:actual_saves],
            time_history[:actual_saves], velocities, ion_sec_sq_array, ion_mm_sq_array)

# =====================================================================
# 6. 模拟器类
# =====================================================================
class LaserCoolingSimulator:
    def __init__(self, trap, coolant_species, dt=1e-9, n_steps=2000000, r_soft=1.0e-8, cooling_dimensions=1):
        self.trap = trap
        self.coolant = ION_DATABASE[coolant_species]
        self.dt = dt; self.n_steps = n_steps; self.r_soft = r_soft
        self.cooling_dimensions = cooling_dimensions; self.omega_rf = trap.omega_rf
        self.laser = LaserConfig(
            wavelength=self.coolant.wavelength, gamma=self.coolant.gamma,
            detuning=self.coolant.typical_detuning, saturation=self.coolant.typical_saturation
        )
        self.T_doppler = self.laser.doppler_limit
        self.trajectory = []; self.temp_history = None; self.time_history = []
        self.ion_sec_sq_history = None; self.ion_mm_sq_history = None
        self.positions = None; self.velocities = None; self.accelerations = None
        self.masses = None; self.charges = None; self.is_laser_cooled = None
        self.ion_types = None; self.omega_x = None; self.omega_y = None; self.omega_z = None
        self.T_final = None

    def initialize_ions(self, n_ions=50, initial_spacing=10e-6, random_offset=0.0,
                          zigzag_seed=False, zigzag_amplitude=0.5e-6):
        mass = self.coolant.mass_kg; charge = self.coolant.charge_c
        omega_r, _, omega_z = self.trap.get_secular_frequencies(mass, self.coolant.Z)
        z_positions = np.linspace(-(n_ions-1)*initial_spacing/2, (n_ions-1)*initial_spacing/2, n_ions)
        if random_offset > 0: z_positions += np.random.normal(0, random_offset, n_ions)
        if self.trap.alpha > 0.1:
            factor = min(1.0, 0.5 / np.sqrt(self.trap.alpha))
            z_positions *= factor
        self.positions = np.zeros((n_ions, 3), dtype=np.float64)
        self.positions[:, 2] = z_positions
        if zigzag_seed and self.trap.alpha > 0.001:
            for i in range(n_ions):
                self.positions[i, 0] = zigzag_amplitude * ((-1)**i)
                self.positions[i, 1] = 0.0
        else:
            self.positions[:, 0] = np.random.normal(0, 0.05e-6, n_ions)
            self.positions[:, 1] = np.random.normal(0, 0.05e-6, n_ions)
        self.velocities = np.zeros((n_ions, 3), dtype=np.float64)
        self.accelerations = np.zeros((n_ions, 3), dtype=np.float64)
        self.masses = np.full(n_ions, mass, dtype=np.float64)
        self.charges = np.full(n_ions, charge, dtype=np.float64)
        self.is_laser_cooled = np.full(n_ions, True, dtype=bool)
        self.ion_types = [self.coolant.name] * n_ions
        self.omega_x = np.full(n_ions, omega_r, dtype=np.float64)
        self.omega_y = np.full(n_ions, omega_r, dtype=np.float64)
        self.omega_z = np.full(n_ions, omega_z, dtype=np.float64)

    def minimize_energy(self, steps=10000, initial_temp=0.05):
        positions = self.positions.copy(); n = len(positions)
        for step in range(steps):
            forces = compute_forces_pseudo(positions, self.masses, self.charges,
                                         self.omega_x, self.omega_y, self.omega_z,
                                         Constants.OOFPE, n, self.r_soft)
            max_force = np.max(np.abs(forces))
            if max_force < 1e-20: break
            step_size = min(5e-7, 5e-16/max_force) if max_force > 0 else 1e-10
            for i in range(n):
                f_norm = np.linalg.norm(forces[i])
                if f_norm > 1e-30: positions[i] += forces[i] / f_norm * step_size
        self.positions = positions
        for i in range(n):
            sigma_v = np.sqrt(Constants.k_B * initial_temp / self.masses[i])
            self.velocities[i] = np.random.normal(0, sigma_v, 3)
        v_cm = np.average(self.velocities, axis=0, weights=self.masses)
        for i in range(n): self.velocities[i] -= v_cm
        forces = compute_forces_pseudo(self.positions, self.masses, self.charges,
                                       self.omega_x, self.omega_y, self.omega_z,
                                       Constants.OOFPE, n, self.r_soft)
        self.accelerations = forces / self.masses.reshape(-1, 1)

    def detect_structure_type(self):
        alpha = self.trap.alpha
        if self.positions is not None and len(self.positions) > 0:
            r = np.sqrt(self.positions[:,0]**2 + self.positions[:,1]**2)
            r_max = np.max(r); r_std = np.std(r)
            if r_max < 2e-6: return "linear", alpha
            elif r_max < 8e-6:
                if r_std < 2e-6: return "zigzag", alpha
                else: return "ellipsoid", alpha
            else: return "ellipsoid", alpha
        if alpha < 0.015: return "linear", alpha
        elif alpha < 0.15: return "zigzag", alpha
        else: return "ellipsoid", alpha

    def run(self, n_steps=None, save_interval=20000):
        if n_steps is None: n_steps = self.n_steps
        laser_k = self.laser.k_laser; laser_delta = self.laser.detuning
        laser_gamma = self.laser.gamma; laser_s0 = self.laser.saturation
        D_p_total = self.laser.D_p_total; counter_prop = self.laser.counter_propagating
        forces_init = compute_forces_explicit_rf(
            self.positions, self.velocities, self.masses, self.charges, self.is_laser_cooled,
            self.omega_x, self.omega_y, self.omega_z, Constants.OOFPE,
            len(self.positions), self.trap.V_rf, self.omega_rf, self.trap.r0, 0.0,
            self.r_soft, self.cooling_dimensions, laser_k, laser_delta, laser_gamma,
            laser_s0, Constants.hbar, counter_prop
        )
        self.accelerations = forces_init / self.masses.reshape(-1, 1)
        (trajectory_arr, temp_arr, time_arr, final_velocities,
         ion_sec_sq_arr, ion_mm_sq_arr) = run_simulation_core(
            self.positions.copy(), self.velocities.copy(), self.accelerations.copy(),
            self.masses, self.charges, self.is_laser_cooled, self.ion_types,
            n_steps, self.dt, save_interval, self.omega_x, self.omega_y, self.omega_z,
            laser_k, laser_delta, laser_gamma, laser_s0, D_p_total, Constants.OOFPE,
            self.omega_rf, self.trap, self.T_doppler, self.r_soft, self.cooling_dimensions, counter_prop
        )
        self.trajectory = [trajectory_arr[i] for i in range(len(trajectory_arr))]
        self.temp_history = temp_arr; self.time_history = time_arr.tolist()
        self.positions = self.trajectory[-1].copy(); self.velocities = final_velocities
        self.ion_sec_sq_history = ion_sec_sq_arr; self.ion_mm_sq_history = ion_mm_sq_arr
        self.T_final = np.mean(self.temp_history[int(0.8*len(self.temp_history)):, 0])
        return self.T_final

# =====================================================================
# 7. 单次运行任务
# =====================================================================
def _run_single_task(args):
    U_ec, seed, params = args
    np.random.seed(seed)
    coolant_spec = ION_DATABASE[params['coolant']]
    V_rf = calc_vrf_for_q(params['target_q'], coolant_spec.mass_u, coolant_spec.Z,
                          params['omega_rf_hz']*2*np.pi, params['r0'])
    a_z = calc_a_parameter(U_ec, coolant_spec.mass_u, coolant_spec.Z,
                           params['omega_rf_hz']*2*np.pi, params['z0'], params['kappa'])
    trap = TrapConfig(V_rf=V_rf, U_ec=U_ec, omega_rf=params['omega_rf_hz']*2*np.pi,
                      r0=params['r0'], z0=params['z0'], kappa=params['kappa'])
    stable, reason = trap.is_stable_for(coolant_spec.mass_kg, coolant_spec.Z)
    if not stable:
        return U_ec, {'sim': None, 'final_T': np.nan, 'alpha': trap.alpha, 'aspect': np.nan,
                      'detected': 'unstable', 'U_ec': U_ec, 'temp_stats': np.full(12, np.nan),
                      'reason': reason, 'mathieu_q': trap.mathieu_q, 'mathieu_a': trap.mathieu_a}
    alpha = trap.alpha
    if alpha < 0.015:
        struct, spacing, r_off, zz_seed, zz_amp = "linear", 8e-6, 0.0, False, 0.0
    elif alpha < 0.15:
        struct, spacing, r_off, zz_seed, zz_amp = "zigzag", 5e-6, 0.1e-6, True, 2.0e-6
    else:
        struct, spacing, r_off, zz_seed, zz_amp = "ellipsoid", 3e-6, 0.5e-6, False, 0.0
    total_steps = int(params.get('total_steps', 8000000))
    sim = LaserCoolingSimulator(trap, params['coolant'], dt=1e-9, n_steps=total_steps,
                                r_soft=1.0e-8, cooling_dimensions=1)
    sim.initialize_ions(n_ions=params['n_ions'], initial_spacing=spacing,
                        random_offset=r_off, zigzag_seed=zz_seed, zigzag_amplitude=zz_amp)
    sim.minimize_energy(steps=20000, initial_temp=0.05)
    final_T = sim.run(n_steps=total_steps, save_interval=params['save_interval'])
    final_pos = sim.trajectory[-1]
    r_max = np.sqrt(final_pos[:,0]**2 + final_pos[:,1]**2).max()
    z_range = final_pos[:,2].max() - final_pos[:,2].min()
    aspect = (2*r_max) / z_range if z_range > 0 else 0
    n_frames = len(sim.temp_history)
    start_idx = int(0.8 * n_frames)
    temp_stats = sim.temp_history[start_idx:].mean(axis=0) if len(sim.temp_history) > 0 else np.zeros(12)
    return U_ec, {'sim': sim, 'final_T': final_T, 'alpha': trap.alpha, 'aspect': aspect,
                  'detected': struct, 'U_ec': U_ec, 'temp_stats': temp_stats,
                  'mathieu_q': trap.mathieu_q, 'mathieu_a': trap.mathieu_a}

class TeachingModule:
    def __init__(self, output_dir="teaching_output_merged"):
        self.output_dir = output_dir; os.makedirs(output_dir, exist_ok=True); self.results = {}

    def run_teaching_batch(self, U_ec_values=None, n_runs=1, seeds=None,
                           target_q=0.2, omega_rf_hz=2.0e6,
                           r0=3.5e-3, z0=10.35e-3, kappa=0.115,
                           n_ions=50, coolant='Sr', save_interval=20000,
                           total_steps=8000000):
        if U_ec_values is None: U_ec_values = [0.5, 2.0, 10.0, 100.0]
        if seeds is None: seeds = [42]
        if len(seeds) < n_runs:
            seeds = list(seeds) + [int(seeds[-1]) + i + 1 for i in range(n_runs - len(seeds))]
        params = {'target_q': target_q, 'omega_rf_hz': omega_rf_hz, 'r0': r0, 'z0': z0,
                  'kappa': kappa, 'n_ions': n_ions, 'coolant': coolant,
                  'save_interval': save_interval, 'total_steps': total_steps}
        tasks = [(U_ec, seeds[run_idx], params)
                 for U_ec in U_ec_values for run_idx in range(n_runs)]
        print(f"\n{'='*60}")
        print(f"SIMULATION BATCH: {len(tasks)} tasks ({len(U_ec_values)} voltages x {n_runs} runs)")
        print(f"{'='*60}")
        results = {U_ec: [] for U_ec in U_ec_values}
        for task in tasks:
            U_ec, result_dict = _run_single_task(task)
            results[U_ec].append(result_dict)
        self.results = results
        return results

# =====================================================================
# 8. 单离子演示 (无冷却)
# =====================================================================
def run_single_ion_demo(trap, dt=1e-9, n_steps=100000, save_interval=10):
    coolant = ION_DATABASE['Sr']
    mass = coolant.mass_kg; charge = coolant.charge_c
    omega_r, _, omega_z = trap.get_secular_frequencies(mass, coolant.Z)
    positions = np.array([[1.0e-6, 0.0, 0.0]], dtype=np.float64)
    velocities = np.zeros((1, 3), dtype=np.float64)
    accelerations = np.zeros((1, 3), dtype=np.float64)
    masses = np.array([mass], dtype=np.float64)
    charges = np.array([charge], dtype=np.float64)
    is_laser_cooled = np.array([False], dtype=bool)
    ion_types = ['Sr-88+']
    omega_x = np.array([omega_r], dtype=np.float64)
    omega_y = np.array([omega_r], dtype=np.float64)
    omega_z = np.array([omega_z], dtype=np.float64)
    (traj, temp_hist, time_hist, final_v, _, _) = run_simulation_core(
        positions, velocities, accelerations, masses, charges,
        is_laser_cooled, ion_types, n_steps, dt, save_interval,
        omega_x, omega_y, omega_z, 0.0, 0.0, 1.0, 1.0, 0.0,
        Constants.OOFPE, trap.omega_rf, trap, 0.0, 1.0e-8, 1, True
    )
    return traj, time_hist


# =====================================================================
# 9. 教学图生成器 (TeachingFigureGenerator)
# =====================================================================
class TeachingFigureGenerator:
    """白底、大字体、注释气泡，适合课堂/课件使用。"""
    def __init__(self, output_dir="teaching_output_merged"):
        self.output_dir = output_dir; os.makedirs(output_dir, exist_ok=True)
        plt.rcParams.update(TEACHING_RC)

    def fig0_single_ion_md(self, traj, time_hist, trap):
        plt.rcParams.update({'font.size': 16, 'axes.titlesize': 18})
        fig, axes = plt.subplots(2, 1, figsize=(12, 10), facecolor='white')
        plt.subplots_adjust(hspace=0.35, left=0.12, right=0.92, top=0.92, bottom=0.10)
        x = traj[:, 0, 0]; t = np.array(time_hist)
        dt_save = t[1] - t[0] if len(t) > 1 else 1e-5
        rf_period_ms = (2*np.pi/trap.omega_rf) * 1000.0
        window = max(1, int(rf_period_ms / dt_save))
        kernel = np.ones(window) / window
        x_env = np.convolve(x, kernel, mode='same')
        ax = axes[0]
        ax.plot(t*1e3, x*1e6, 'b-', linewidth=0.8, alpha=0.7,
                label='Total motion (MD, 1 ion, no cooling)')
        ax.plot(t*1e3, x_env*1e6, 'r--', linewidth=2.5, label='Secular envelope')
        ax.plot(t*1e3, -x_env*1e6, 'r--', linewidth=2.5)
        ax.fill_between(t*1e3, x_env*1e6, -x_env*1e6, alpha=0.1, color='red')
        axins = ax.inset_axes([0.55, 0.55, 0.4, 0.4])
        t_zoom_end = min(2*rf_period_ms, t[-1])
        mask = t <= t_zoom_end
        axins.plot(t[mask]*1e6, x[mask]*1e6, 'b-', linewidth=1.5)
        axins.set_xlabel('Time (μs)', fontsize=12); axins.set_ylabel('x (μm)', fontsize=12)
        axins.set_title('Micromotion zoom (2 RF periods)', fontsize=12, fontweight='bold')
        axins.grid(True, alpha=0.3); axins.tick_params(labelsize=10)
        ax.set_xlabel('Time (μs)', fontsize=16, fontweight='bold')
        ax.set_ylabel('x (μm)', fontsize=16, fontweight='bold')
        ax.set_title('(a) Single-ion trajectory in RF trap (MD simulation, 1 ion, no cooling)',
                    fontsize=16, fontweight='bold', pad=10)
        ax.legend(loc='upper right', fontsize=13, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        for spine in ax.spines.values(): spine.set_linewidth(2.5)
        ax2 = axes[1]
        r = np.linspace(0, 20e-6, 200)
        q = trap.mathieu_q; omega_rf = trap.omega_rf; m = ION_DATABASE['Sr'].mass_kg
        coeff = 0.5 * (q*Constants.q_e)**2 * (trap.V_rf/(trap.r0**2))**2 / (4*m*omega_rf**2)
        U_pond = coeff * r**2
        ax2.plot(r*1e6, U_pond/Constants.q_e, 'g-', linewidth=3, label=r'$U_{\rm pond} \propto r^2$')
        ax2.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Initial ion position')
        ax2.annotate('Ions pushed outward\n→ feel stronger\nponderomotive potential',
                    xy=(1.0, coeff*(1e-6)**2/Constants.q_e), xytext=(8, max(U_pond/Constants.q_e)*0.5),
                    fontsize=13, color='darkgreen',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='honeydew', alpha=0.9),
                    arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2))
        ax2.set_xlabel('Radial distance r (μm)', fontsize=16, fontweight='bold')
        ax2.set_ylabel('Ponderomotive potential (eV)', fontsize=16, fontweight='bold')
        ax2.set_title('(b) Ponderomotive potential explains micromotion heating',
                     fontsize=16, fontweight='bold', pad=10)
        ax2.legend(loc='upper left', fontsize=13, framealpha=0.9)
        ax2.grid(True, alpha=0.3, linestyle='--')
        for spine in ax2.spines.values(): spine.set_linewidth(2.5)
        plt.savefig(os.path.join(self.output_dir, "fig0_single_ion_md.png"),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(self.output_dir, "fig0_single_ion_md.pdf"),
                    dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
        print("[Teaching Figure 0] Single-ion MD trajectory saved.")
        plt.close()

    def fig1_structure_naming(self, results_dict):
        plt.rcParams.update({'font.size': 18, 'axes.titlesize': 20})
        voltage_list = sorted(results_dict.keys())
        if len(voltage_list) > 4: voltage_list = voltage_list[:4]
        selected = {}
        for v in voltage_list:
            if v in results_dict and len(results_dict[v]) > 0:
                for r in results_dict[v]:
                    if r.get('sim') and len(r['sim'].trajectory) > 0:
                        selected[v] = r; break
        z_min, z_max = float('inf'), float('-inf')
        x_min, x_max = float('inf'), float('-inf')
        for r in selected.values():
            sim = r['sim']
            pos = np.vstack(sim.trajectory[int(0.8*len(sim.trajectory)):])
            z_min = min(z_min, pos[:,2].min()-10e-6); z_max = max(z_max, pos[:,2].max()+10e-6)
            x_min = min(x_min, pos[:,0].min()-10e-6); x_max = max(x_max, pos[:,0].max()+10e-6)
        x_abs = max(abs(x_min), abs(x_max)); x_min, x_max = -x_abs, x_abs
        fig, axes = plt.subplots(2, 2, figsize=(14, 12), facecolor='white')
        plt.subplots_adjust(hspace=0.35, wspace=0.30, left=0.05, right=0.95, top=0.90, bottom=0.08)
        labels = ['(a) Linear chain', '(b) Zigzag', '(c) Ellipsoid transition', '(d) 3D Ellipsoid']
        structure_names = ['Linear chain', 'Zigzag', 'Ellipsoid transition', '3D Ellipsoid']
        colors = ['#1f77b4', '#2ca02c', '#d62728', '#9467bd']
        for idx, (U_ec, result) in enumerate(sorted(selected.items())):
            row, col = idx // 2, idx % 2
            ax = axes[row, col]; sim = result['sim']
            pos = np.vstack(sim.trajectory[int(0.8*len(sim.trajectory)):])
            r = np.sqrt(pos[:,0]**2 + pos[:,1]**2)
            r_med = np.median(r)
            shell_colors = np.where(r < r_med*0.5, '#d62728',
                           np.where(r < r_med*1.5, '#1f77b4', '#2ca02c'))
            ax.scatter(pos[:,2]*1e6, pos[:,0]*1e6, c=shell_colors, s=100,
                      alpha=0.8, edgecolors='black', linewidth=0.5)
            ax.text(0.5, 0.95, structure_names[idx], transform=ax.transAxes,
                   fontsize=16, fontweight='bold', ha='center', va='top', color=colors[idx],
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor=colors[idx], linewidth=2, alpha=0.9))
            mq = result.get('mathieu_q', 0.0); ma = result.get('mathieu_a', 0.0)
            ax.text(0.05, 0.05, f'{U_ec:.1f} V', transform=ax.transAxes,
                   fontsize=14, fontweight='bold', color='black')
            ax.text(0.95, 0.05, f'q={mq:.3f}\na={ma:.5f}', transform=ax.transAxes,
                   fontsize=11, ha='right', color='gray',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
            ax.text(0.95, 0.95, f'α = {result["alpha"]:.4f}', transform=ax.transAxes,
                   fontsize=12, ha='right', va='top', color='gray')
            ax.set_xlabel('Z (μm)', fontsize=14); ax.set_ylabel('X (μm)', fontsize=14)
            ax.set_xlim(z_min*1e6, z_max*1e6); ax.set_ylim(x_min*1e6, x_max*1e6)
            ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
            ax.set_title(labels[idx], fontsize=16, fontweight='bold', pad=10)
            if idx >= 2:
                ax.annotate('Shell 1', xy=(0, 0), xytext=(20, 20), fontsize=11, color='red',
                           arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
                ax.annotate('Shell 2', xy=(0, 0), xytext=(40, -30), fontsize=11, color='blue',
                           arrowprops=dict(arrowstyle='->', color='blue', lw=1.5))
        fig.suptitle('Structure phase diagram: four typical Coulomb crystal morphologies (fixed q=0.2)',
                    fontsize=20, fontweight='bold', y=0.98)
        plt.savefig(os.path.join(self.output_dir, "fig1_structure_naming.png"),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(self.output_dir, "fig1_structure_naming.pdf"),
                    dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
        print("[Teaching Figure 1] 4-panel structure diagram saved.")
        plt.close()

    def fig2_cooling_story(self, results_dict, target_U_ec=10.0):
        """8 ms 冷却演化，上下双面板：上为 secular、下为 micromotion，各自含 xyz 三分量。"""
        plt.rcParams.update({'font.size': 18, 'axes.titlesize': 20})
        fig, axes = plt.subplots(2, 1, figsize=(14, 12), facecolor='white')
        plt.subplots_adjust(hspace=0.30, left=0.12, right=0.92, top=0.92, bottom=0.08)

        if target_U_ec not in results_dict or not results_dict[target_U_ec]:
            plt.close(); return
        sim = results_dict[target_U_ec][0]['sim']
        if sim is None or sim.temp_history is None:
            plt.close(); return

        t = sim.temp_history[:, 9]
        mask = t <= 8.0  # 限制到 8 ms
        t = t[mask]

        # Secular 各方向 + 总温
        T_sec = sim.temp_history[:, 0][mask] * 1e3
        Tx_s  = sim.temp_history[:, 2][mask] * 1e3
        Ty_s  = sim.temp_history[:, 3][mask] * 1e3
        Tz_s  = sim.temp_history[:, 4][mask] * 1e3

        # Micromotion 各方向 + 总温
        T_mm  = sim.temp_history[:, 1][mask] * 1e3
        Tx_m  = sim.temp_history[:, 5][mask] * 1e3
        Ty_m  = sim.temp_history[:, 6][mask] * 1e3
        Tz_m  = sim.temp_history[:, 7][mask] * 1e3

        T_dop = sim.T_doppler * 1e3

        # --- 上面板：Secular ---
        ax = axes[0]
        ax.plot(t, T_sec, 'b-', linewidth=3.0, label=r'$T_{\rm sec}$ (total)')
        ax.plot(t, Tx_s, 'c--', linewidth=2.0, alpha=0.7, label=r'$T_x^{\rm sec}$')
        ax.plot(t, Ty_s, 'm--', linewidth=2.0, alpha=0.7, label=r'$T_y^{\rm sec}$')
        ax.plot(t, Tz_s, 'g--', linewidth=2.0, alpha=0.7, label=r'$T_z^{\rm sec}$')
        ax.axhline(y=T_dop, color='gray', linestyle=':', linewidth=2.5,
                   label=f'Doppler limit = {T_dop:.2f} mK')
        ax.set_ylabel('Temperature (mK)', fontsize=18, fontweight='bold')
        ax.set_xlim(0, 8.0)
        ax.set_ylim(0, max(T_sec.max()*1.2, T_dop*1.5, 1.0))
        ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_title(r'(a) Secular motion cooling — directional decomposition',
                     fontsize=18, fontweight='bold', pad=10)
        for spine in ax.spines.values(): spine.set_linewidth(2.5)

        # --- 下面板：Micromotion ---
        ax = axes[1]
        ax.plot(t, T_mm, 'r-', linewidth=3.0, label=r'$T_{\rm mm}$ (total)')
        ax.plot(t, Tx_m, 'orange', linestyle='--', linewidth=2.0, alpha=0.7, label=r'$T_x^{\rm mm}$')
        ax.plot(t, Ty_m, 'brown', linestyle='--', linewidth=2.0, alpha=0.7, label=r'$T_y^{\rm mm}$')
        ax.plot(t, Tz_m, 'purple', linestyle='--', linewidth=2.0, alpha=0.7, label=r'$T_z^{\rm mm}$')
        ax.set_xlabel('Time (ms)', fontsize=18, fontweight='bold')
        ax.set_ylabel('Temperature (mK)', fontsize=18, fontweight='bold')
        ax.set_xlim(0, 8.0)
        ax.set_ylim(0, max(T_mm.max()*1.2, 1.0))
        ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_title(r'(b) RF micromotion heating — directional decomposition',
                     fontsize=18, fontweight='bold', pad=10)
        for spine in ax.spines.values(): spine.set_linewidth(2.5)

        fig.suptitle(r'Doppler cooling of 50 Sr$^+$ ions ($U_{\rm ec}$ = 10.0 V, 8 ms)',
                     fontsize=20, fontweight='bold', y=0.98)
        plt.savefig(os.path.join(self.output_dir, "fig2_cooling_story.png"),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(self.output_dir, "fig2_cooling_story.pdf"),
                    dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
        print("[Teaching Figure 2] 8 ms cooling story (secular + micromotion, xyz) saved.")
        plt.close()

    def fig3_operation_map(self, target_q=0.2):
        """Mathieu a-q 稳定性图：完整区域，红圈标注工作区域。"""
        plt.rcParams.update({'font.size': 18, 'axes.titlesize': 20})
        coolant = ION_DATABASE['Sr']
        fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')

        q_curve = np.linspace(0.0, 0.908, 900)
        lower, upper = paul_trap_first_stability_bounds(q_curve)
        ax.fill_between(q_curve, lower, upper, color='#cfeec4', alpha=0.85,
                        label='first stable region')
        ax.plot(q_curve, upper, color='#52b83f', linewidth=3.0)
        ax.plot(q_curve, lower, color='#52b83f', linewidth=3.0)

        operating_voltages = [0.5, 2.0, 10.0, 100.0]
        operating_a = [
            calc_a_parameter(U_ec, coolant.mass_u, coolant.Z, 2*np.pi*2e6, 10.35e-3, 0.115)
            for U_ec in operating_voltages
        ]

        # 红圈标注工作区域
        a_center = np.mean(operating_a)
        a_span = max(operating_a) - min(operating_a)
        ellipse = Ellipse((target_q, a_center), 0.04, max(a_span*1.5, 0.008),
                          edgecolor='red', facecolor='none', linewidth=1.5, linestyle='--')
        ax.add_patch(ellipse)
        ax.text(target_q + 0.055, a_center, 'Operating zone',
                fontsize=13, color='red', fontweight='bold', ha='left', va='center')

        ax.set_xlabel(r'Mathieu parameter $q$', fontsize=20, fontweight='bold')
        ax.set_ylabel(r'Mathieu parameter $a$', fontsize=20, fontweight='bold')
        ax.legend(loc='upper right', fontsize=14, framealpha=0.9)
        ax.grid(True, alpha=0.25, linestyle='--')
        ax.set_xlim(0.0, 0.92)
        ax.set_ylim(-0.25, 0.25)
        ax.set_title('Mathieu stability diagram: first stable region',
                     fontsize=20, fontweight='bold', pad=15)
        for spine in ax.spines.values(): spine.set_linewidth(2.5)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "fig3_operation_map.png"),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(self.output_dir, "fig3_operation_map.pdf"),
                    dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
        print("[Teaching Figure 3] Full stability diagram saved.")
        plt.close()


    def fig4_center_edge(self, results_dict, target_U_ec=10.0):
        """宏运动温度时间演化：xyz三分量 + 总温，8 ms尺度。"""
        plt.rcParams.update({'font.size': 18, 'axes.titlesize': 20})
        fig, ax = plt.subplots(figsize=(13, 8), facecolor='white')
        if target_U_ec not in results_dict or not results_dict[target_U_ec]:
            plt.close(); return
        sim = results_dict[target_U_ec][0].get('sim')
        if sim is None or sim.temp_history is None:
            plt.close(); return

        t = sim.temp_history[:, 9]
        mask = t <= 8.0
        t = t[mask]
        T_sec = sim.temp_history[:, 0][mask] * 1e3
        Tx_s  = sim.temp_history[:, 2][mask] * 1e3
        Ty_s  = sim.temp_history[:, 3][mask] * 1e3
        Tz_s  = sim.temp_history[:, 4][mask] * 1e3
        T_dop = sim.T_doppler * 1e3

        ax.plot(t, T_sec, 'b-', linewidth=3.0, label=r'$T_{\rm sec}$ (total)')
        ax.plot(t, Tx_s, 'c--', linewidth=2.0, alpha=0.7, label=r'$T_x^{\rm sec}$')
        ax.plot(t, Ty_s, 'm--', linewidth=2.0, alpha=0.7, label=r'$T_y^{\rm sec}$')
        ax.plot(t, Tz_s, 'g--', linewidth=2.0, alpha=0.7, label=r'$T_z^{\rm sec}$')
        ax.axhline(y=T_dop, color='gray', linestyle=':', linewidth=2.5,
                   label=f'Doppler limit = {T_dop:.2f} mK')
        ax.set_xlabel('Time (ms)', fontsize=18, fontweight='bold')
        ax.set_ylabel('Temperature (mK)', fontsize=18, fontweight='bold')
        ax.set_xlim(0, 8.0)
        ax.set_ylim(0, max(T_sec.max()*1.2, T_dop*1.5, 1.0))
        ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_title(rf'(a) Secular motion cooling at $U_{{\rm ec}}$ = {target_U_ec:.1f} V — directional decomposition',
                     fontsize=16, fontweight='bold', pad=10)
        for spine in ax.spines.values(): spine.set_linewidth(2.5)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "fig4_secular_evolution.png"),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(self.output_dir, "fig4_secular_evolution.pdf"),
                    dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
        print("[Teaching Figure 4] Secular temperature evolution (xyz+total) saved.")
        plt.close()


    def fig5_ponderomotive(self, results_dict, target_U_ec=10.0):
        """微运动温度时间演化：xyz三分量 + 总温，8 ms尺度。"""
        plt.rcParams.update({'font.size': 18, 'axes.titlesize': 20})
        fig, ax = plt.subplots(figsize=(13, 8), facecolor='white')
        if target_U_ec not in results_dict or not results_dict[target_U_ec]:
            plt.close(); return
        sim = results_dict[target_U_ec][0].get('sim')
        if sim is None or sim.temp_history is None:
            plt.close(); return

        t = sim.temp_history[:, 9]
        mask = t <= 8.0
        t = t[mask]
        T_mm = sim.temp_history[:, 1][mask] * 1e3
        Tx_m = sim.temp_history[:, 5][mask] * 1e3
        Ty_m = sim.temp_history[:, 6][mask] * 1e3
        Tz_m = sim.temp_history[:, 7][mask] * 1e3

        ax.plot(t, T_mm, 'r-', linewidth=3.0, label=r'$T_{\rm mm}$ (total)')
        ax.plot(t, Tx_m, 'orange', linestyle='--', linewidth=2.0, alpha=0.7, label=r'$T_x^{\rm mm}$')
        ax.plot(t, Ty_m, 'brown', linestyle='--', linewidth=2.0, alpha=0.7, label=r'$T_y^{\rm mm}$')
        ax.plot(t, Tz_m, 'purple', linestyle='--', linewidth=2.0, alpha=0.7, label=r'$T_z^{\rm mm}$')
        ax.set_xlabel('Time (ms)', fontsize=18, fontweight='bold')
        ax.set_ylabel('Temperature (mK)', fontsize=18, fontweight='bold')
        ax.set_xlim(0, 8.0)
        ax.set_ylim(0, max(T_mm.max()*1.2, 1.0))
        ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_title(rf'(b) RF micromotion heating at $U_{{\rm ec}}$ = {target_U_ec:.1f} V — directional decomposition',
                     fontsize=16, fontweight='bold', pad=10)
        for spine in ax.spines.values(): spine.set_linewidth(2.5)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "fig5_micromotion_evolution.png"),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(self.output_dir, "fig5_micromotion_evolution.pdf"),
                    dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
        print("[Teaching Figure 5] Micromotion temperature evolution (xyz+total) saved.")
        plt.close()


    def fig6_spatial_temperature(self, results_dict, n_runs=1, avg_fraction=0.2):
        """四个电压点下宏运动 vs 微运动总温时间演化对比（2×2 简洁版）。"""
        plt.rcParams.update({'font.size': 18, 'axes.titlesize': 20})
        voltage_list = sorted(results_dict.keys())
        if len(voltage_list) > 4: voltage_list = voltage_list[:4]
        fig, axes = plt.subplots(2, 2, figsize=(14, 11), facecolor='white')
        plt.subplots_adjust(hspace=0.32, wspace=0.28, left=0.08, right=0.92, top=0.90, bottom=0.08)
        labels = ['(a)', '(b)', '(c)', '(d)']
        structure_names = ['Linear chain', 'Zigzag', 'Ellipsoid transition', '3D Ellipsoid']

        for idx, U_ec in enumerate(voltage_list):
            row, col = idx // 2, idx % 2
            ax = axes[row, col]
            sim = results_dict[U_ec][0].get('sim')
            if sim is None or sim.temp_history is None:
                ax.set_visible(False); continue
            t = sim.temp_history[:, 9]
            mask = t <= 8.0
            t = t[mask]
            T_sec = sim.temp_history[:, 0][mask] * 1e3
            T_mm  = sim.temp_history[:, 1][mask] * 1e3
            T_dop = sim.T_doppler * 1e3

            ax.plot(t, T_sec, 'b-', linewidth=2.5, label=r'$T_{\rm sec}$')
            ax.plot(t, T_mm, 'r--', linewidth=2.5, label=r'$T_{\rm mm}$')
            ax.axhline(y=T_dop, color='gray', linestyle=':', linewidth=2, alpha=0.8,
                       label='Doppler limit')
            ax.set_xlabel('Time (ms)', fontsize=14, fontweight='bold')
            ax.set_ylabel('Temperature (mK)', fontsize=14, fontweight='bold')
            ax.set_xlim(0, 8.0)
            ax.set_ylim(0, max(max(T_sec.max(), T_mm.max())*1.15, T_dop*1.2, 1.0))
            if idx == 0:
                ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)
            ax.tick_params(axis='both', which='major', labelsize=14, width=2, length=6)
            ax.set_title(f'{labels[idx]} {U_ec:.1f}V: {structure_names[idx]} (α={results_dict[U_ec][0]["alpha"]:.4f})',
                         fontsize=15, fontweight='bold')
            for spine in ax.spines.values(): spine.set_linewidth(2.5)
        fig.suptitle('Secular vs micromotion temperature: from linear chain to 3D ellipsoid',
                    fontsize=20, fontweight='bold', y=0.98)
        plt.savefig(os.path.join(self.output_dir, "fig6_secular_vs_micromotion.png"),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(self.output_dir, "fig6_secular_vs_micromotion.pdf"),
                    dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
        print("[Teaching Figure 6] Four-voltage secular vs micromotion comparison saved.")
        plt.close()


    def fig7_learning_path(self):
        fig, ax = plt.subplots(figsize=(16, 10), facecolor='white')
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
        stages = [
            ('Stage 1\nMathieu Stability', 1, 8, 'lightblue',
             'Scan $U_{ec}$ → find\nstable/unstable boundary'),
            ('Stage 2\nCrystal Structure', 3.5, 8, 'lightgreen',
             'Vary $U_{ec}$ → observe\nlinear→zigzag→ellipsoid'),
            ('Stage 3\nCooling Dynamics', 6, 8, 'lightyellow',
             'Fix trap → watch $T_{sec}$\napproach Doppler limit'),
            ('Stage 4\nMotion Decomposition', 8.5, 8, 'lightcoral',
             r'Separate $T_{sec}$ vs $T_{mm}$' + '\n' + r'verify $T_{mm} \propto r^2$'),
        ]
        for name, x, y, color, desc in stages:
            rect = FancyBboxPatch((x-0.9, y-0.6), 1.8, 1.2,
                                  boxstyle="round,pad=0.1", facecolor=color,
                                  edgecolor='black', linewidth=2)
            ax.add_patch(rect)
            ax.text(x, y+0.1, name, ha='center', va='center', fontsize=13, fontweight='bold')
            ax.text(x, y-0.3, desc, ha='center', va='center', fontsize=10, style='italic')
        for i in range(len(stages)-1):
            x1, y1 = stages[i][1]+0.9, stages[i][2]
            x2, y2 = stages[i+1][1]-0.9, stages[i+1][2]
            ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                       arrowprops=dict(arrowstyle='->', color='black', lw=2.5))
        concepts = [
            ('Key concept:', 1, 5.5, 'white'),
            (r'$q$ and $a_z$ jointly\ndetermine stability', 1, 4.8, 'lightblue'),
            (r'$\alpha = (\omega_z/\omega_r)^2$\ncontrols structure', 3.5, 4.8, 'lightgreen'),
            ('Doppler limit is\nquantum boundary', 6, 4.8, 'lightyellow'),
            (r'Ponderomotive potential\ncreates $T_{mm} \propto r^2$', 8.5, 4.8, 'lightcoral'),
        ]
        for text, x, y, color in concepts:
            ax.text(x, y, text, ha='center', va='center', fontsize=11,
                   fontweight='bold' if 'Key' in text else 'normal',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor=color,
                            edgecolor='gray', alpha=0.8))
        ax.set_title('Four-Stage Inquiry Path: Student Learning Trajectory',
                    fontsize=18, fontweight='bold', pad=20)
        plt.savefig(os.path.join(self.output_dir, "fig7_learning_path.png"),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(self.output_dir, "fig7_learning_path.pdf"),
                    dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
        print("[Teaching Figure 7] Learning path concept map saved.")
        plt.close()

    def fig7_learning_path_professional(self):
        """Compact Nature-style instructional sequence with minimal text."""
        plt.rcParams.update({
            'font.family': 'Arial',
            'font.size': 7.5,
            'axes.linewidth': 0.8,
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
        })
        fig, ax = plt.subplots(figsize=(7.2, 2.55), facecolor='white')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

        colors = ['#d8e9f3', '#dff0d8', '#fff2cc', '#f6d5d5']
        stages = [
            ('01', 'Stability', r'$a$-$q$ map', 'stable operation'),
            ('02', 'Structure', 'CCD crystals', r'anisotropy $\alpha$'),
            ('03', 'Cooling', r'$T_{\rm sec}(t)$', 'Doppler scale'),
            ('04', 'Components', r'$T_{\rm mm}(r)$', 'RF micromotion'),
        ]
        left, right = 0.055, 0.985
        top, bottom = 0.80, 0.18
        gap = 0.018
        col_w = (right - left - 3 * gap) / 4.0

        ax.text(left, 0.94, 'Computational inquiry framework',
                fontsize=12.0, fontweight='bold', ha='left', va='top', color='#1f1f1f')

        for i, (num, title, evidence, concept) in enumerate(stages):
            x = left + i * (col_w + gap)
            card = FancyBboxPatch(
                (x, bottom), col_w, top - bottom,
                boxstyle="round,pad=0.006,rounding_size=0.012",
                facecolor=colors[i], edgecolor='#333333', linewidth=0.85
            )
            ax.add_patch(card)
            ax.text(x + 0.020, top - 0.040, num, fontsize=14.0,
                    fontweight='bold', ha='left', va='top', color='#222222')
            ax.text(x + col_w / 2, top - 0.105, title, fontsize=9.0,
                    fontweight='bold', ha='center', va='top', color='#222222')
            ax.plot([x + 0.028, x + col_w - 0.028], [0.50, 0.50],
                    color='#777777', lw=0.55)
            ax.text(x + col_w / 2, 0.445, evidence, fontsize=7.2,
                    ha='center', va='top', color='#222222')
            ax.text(x + col_w / 2, 0.310, concept, fontsize=7.0,
                    ha='center', va='top', color='#444444')

        for ext, kwargs in [
            ('png', {}),
            ('pdf', {'format': 'pdf'}),
            ('tif', {'format': 'tiff'}),
        ]:
            fig.savefig(os.path.join(self.output_dir, f"fig7_learning_path.{ext}"),
                        dpi=600, bbox_inches='tight', pad_inches=0.025,
                        facecolor='white', edgecolor='none', **kwargs)
        print("[Teaching Figure 7] Professional learning-path framework saved.")
        plt.close(fig)


# =====================================================================
# 10. 论文发表图生成器 (PublicationFigureGenerator)
# =====================================================================
class PublicationFigureGenerator:
    """Nature/SSCI 发表风格：紧凑排版、黑底CCD、Mathieu特征值解析边界、600 dpi TIFF。"""
    def __init__(self, output_dir="teaching_output_merged"):
        self.output_dir = output_dir; os.makedirs(output_dir, exist_ok=True)

    def _nature_rc(self):
        plt.rcParams.update(PUBLICATION_RC)

    def _save_nature(self, fig, stem):
        for ext, kwargs in [
            ('pdf', {'format': 'pdf'}),
            ('png', {}),
            ('tif', {'format': 'tiff'}),
        ]:
            fig.savefig(
                os.path.join(self.output_dir, f"{stem}.{ext}"),
                dpi=600,
                bbox_inches='tight',
                pad_inches=0.015,
                facecolor=fig.get_facecolor(),
                edgecolor='none',
                **kwargs
            )

    def pub_fig1_ccd_crystals(self, results_dict):
        """黑底CCD荧光渲染，Nature风格紧凑排版。"""
        self._nature_rc()
        voltage_list = [v for v in [0.5, 2.0, 10.0, 100.0] if v in results_dict]
        selected = {}
        for voltage in voltage_list:
            for result in results_dict.get(voltage, []):
                sim = result.get('sim')
                if sim is not None and len(sim.trajectory) > 0:
                    selected[voltage] = result
                    break
        if not selected:
            print("[Pub Figure 1] No valid trajectory data.")
            return

        centered_positions = {}
        z_half_width = 0.0; x_half_width = 0.0
        for voltage, result in selected.items():
            sim = result['sim']
            pos = np.vstack(sim.trajectory[int(0.8 * len(sim.trajectory)):]).copy()
            pos[:, 2] -= np.median(pos[:, 2])
            pos[:, 0] -= np.median(pos[:, 0])
            centered_positions[voltage] = pos
            z_half_width = max(z_half_width, np.max(np.abs(pos[:, 2])) + 5e-6)
            x_half_width = max(x_half_width, np.max(np.abs(pos[:, 0])) + 5e-6)
        z_half_width = max(z_half_width, 55e-6)
        x_half_width = max(x_half_width, 20e-6)

        fig, axes = plt.subplots(len(selected), 1, figsize=(7.20, 2.35), facecolor='black')
        if len(selected) == 1: axes = [axes]
        fig.subplots_adjust(left=0.006, right=0.994, top=0.988, bottom=0.026, hspace=0.004)

        labels = ['a', 'b', 'c', 'd']
        name_map = {'linear': 'linear chain', 'zigzag': 'zigzag crystal',
                    'ellipsoid': '3D ellipsoid', 'unstable': 'unstable'}
        extent = [-z_half_width * 1e6, z_half_width * 1e6,
                  -x_half_width * 1e6, x_half_width * 1e6]
        resolution_z = 1200; resolution_x = 260

        for idx, (voltage, result) in enumerate(sorted(selected.items())):
            ax = axes[idx]
            pos = centered_positions[voltage]
            H, _, _ = np.histogram2d(
                pos[:, 2], pos[:, 0],
                bins=[resolution_z, resolution_x],
                range=[[-z_half_width, z_half_width], [-x_half_width, x_half_width]]
            )
            img = gaussian_filter(H.T, sigma=(0.90, 1.55))
            if img.max() > 0:
                img = np.power(img / img.max(), 0.34)
                img = np.clip((img - 0.035) / 0.965, 0.0, 1.0)
            rgb = np.zeros((resolution_x, resolution_z, 3))
            rgb[:, :, 1] = 0.66 * img
            rgb[:, :, 2] = img
            rgb[:, :, 0] = 0.08 * img
            ax.imshow(rgb, origin='lower', extent=extent, aspect='auto', interpolation='bilinear')
            structure_name = name_map.get(result.get('detected', ''), result.get('detected', 'crystal'))
            ax.text(0.006, 0.78, f"{labels[idx]}  {voltage:.1f} V  {structure_name}",
                    transform=ax.transAxes, color='white', fontsize=7.2,
                    fontweight='bold', ha='left', va='top')
            ax.text(0.994, 0.84,
                    rf"$q={result.get('mathieu_q', 0.0):.3f}$" + "   " +
                    rf"$a_z={result.get('mathieu_a', 0.0):.5f}$" + "   " +
                    rf"$\alpha={result.get('alpha', np.nan):.4f}$",
                    transform=ax.transAxes, color='white', fontsize=6.2,
                    ha='right', va='top')
            if idx == len(selected) - 1:
                scale_len = 100.0
                x0 = -z_half_width * 1e6 + 8.0
                y0 = -x_half_width * 1e6 + 4.5
                ax.plot([x0, x0 + scale_len], [y0, y0], color='white',
                        linewidth=1.6, solid_capstyle='butt')
                ax.text(x0 + scale_len / 2, y0 + 3.5, '100 um',
                        color='white', fontsize=6.6, ha='center', va='bottom')
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)

        self._save_nature(fig, "pub_fig1_ccd_crystals")
        print("[Pub Figure 1] Compact CCD crystal panel saved.")
        plt.close(fig)

    def pub_fig2_cooling_dynamics(self, results_dict, target_U_ec=10.0):
        """对数坐标冷却曲线，论文风格。"""
        self._nature_rc()
        if target_U_ec not in results_dict or not results_dict[target_U_ec]:
            return
        sim = results_dict[target_U_ec][0].get('sim')
        if sim is None or sim.temp_history is None: return
        t = sim.temp_history[:, 9]
        T_sec = np.maximum(sim.temp_history[:, 0] * 1e3, 1e-4)
        T_mm = np.maximum(sim.temp_history[:, 1] * 1e3, 1e-4)
        T_dop = sim.T_doppler * 1e3

        fig, ax = plt.subplots(figsize=(7.2, 4.8), facecolor='white')
        ax.semilogy(t, T_sec, color='#1f77b4', linewidth=2.3,
                    label=r'secular temperature $T_{\rm sec}$')
        ax.semilogy(t, T_mm, color='#d62728', linewidth=2.1, linestyle='--',
                    label=r'micromotion temperature $T_{\rm mm}$')
        ax.axhline(T_dop, color='0.35', linestyle=':', linewidth=2,
                   label=rf'Doppler limit ({T_dop:.2f} mK)')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Temperature (mK)')
        ax.set_title(r'Doppler cooling dynamics at $U_{\rm ec}=10.0$ V')
        ax.grid(True, which='both', alpha=0.25, linestyle='--')
        ax.legend(loc='best', fontsize=9.5, framealpha=0.95)
        for spine in ax.spines.values(): spine.set_linewidth(1.1)
        plt.tight_layout()
        self._save_nature(fig, "pub_fig2_cooling_dynamics")
        print("[Pub Figure 2] Cooling dynamics saved.")
        plt.close(fig)

    def _radial_data(self, results_dict, voltage, component='sec', n_runs=1, avg_fraction=0.2):
        all_r, all_T = [], []
        for run_idx in range(min(n_runs, len(results_dict.get(voltage, [])))):
            sim = results_dict[voltage][run_idx].get('sim')
            if sim is None: continue
            history = sim.ion_sec_sq_history if component == 'sec' else sim.ion_mm_sq_history
            if history is None or len(history) == 0: continue
            start_idx = int((1 - avg_fraction) * len(history))
            m = sim.masses[0]
            v_sq_mean = np.mean(history[start_idx:], axis=0)
            if component == 'mm':
                temps = np.mean((m * v_sq_mean[:, :2] / Constants.k_B) * 1e3, axis=1)
            else:
                temps = np.mean((m * v_sq_mean / Constants.k_B) * 1e3, axis=1)
            traj = np.array(sim.trajectory)
            traj_start = int((1 - avg_fraction) * len(traj))
            recent = traj[traj_start:]
            radius = np.mean(np.sqrt(recent[:, :, 0]**2 + recent[:, :, 1]**2), axis=0) * 1e6
            all_r.extend(radius.tolist())
            all_T.extend(temps.tolist())
        return np.array(all_r), np.array(all_T)

    def _bin_xy(self, x, y, bin_width=2.0):
        if len(x) == 0: return np.array([]), np.array([]), np.array([])
        upper = max(bin_width, np.ceil(np.nanmax(x) / bin_width) * bin_width)
        bins = np.arange(0, upper + bin_width, bin_width)
        centers = 0.5 * (bins[:-1] + bins[1:])
        means, sems = [], []
        for i in range(len(bins) - 1):
            mask = (x >= bins[i]) & (x < bins[i + 1])
            vals = y[mask]
            if len(vals) == 0:
                means.append(np.nan); sems.append(np.nan)
            else:
                means.append(np.nanmean(vals))
                sems.append(np.nanstd(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        return centers, np.array(means), np.array(sems)

    def pub_fig3_mathieu_stability(self, target_q=0.2):
        """Nature-style a-q stability lobe: full region with operating zone ellipse."""
        self._nature_rc()
        q = np.linspace(0.0, 0.908, 900)
        lower, upper = paul_trap_first_stability_bounds(q)

        fig, ax = plt.subplots(figsize=(3.45, 2.55), facecolor='white')
        fill_color = '#cfeec4'
        edge_color = '#54b948'
        ax.fill_between(q, lower, upper, color=fill_color, alpha=1.0, linewidth=0)
        ax.plot(q, upper, color=edge_color, linewidth=0.95)
        ax.plot(q, lower, color=edge_color, linewidth=0.95)
        ax.axhline(0.0, color=edge_color, linewidth=0.45, alpha=0.40)

        # 红圈标注工作区域（完整图比例）
        coolant = ION_DATABASE['Sr']
        operating_voltages = np.array([0.5, 2.0, 10.0, 100.0])
        operating_a = np.array([
            calc_a_parameter(U_ec, coolant.mass_u, coolant.Z, 2*np.pi*2e6, 10.35e-3, 0.115)
            for U_ec in operating_voltages
        ])
        a_center = np.mean(operating_a)
        a_span = max(operating_a) - min(operating_a)
        ellipse = Ellipse((target_q, a_center), 0.04, max(a_span * 1.5, 0.008),
                          edgecolor='red', facecolor='none', linewidth=0.8, linestyle='--')
        ax.add_patch(ellipse)
        ax.text(target_q + 0.055, a_center, 'Operating zone',
                fontsize=5.5, color='red', fontweight='bold', ha='left', va='center')

        ax.set_xlim(0.0, 0.92)
        ax.set_ylim(-0.25, 0.25)
        ax.set_xlabel(r'$q$')
        ax.set_ylabel(r'$a$')
        ax.set_xticks(np.arange(0.0, 1.0, 0.2))
        ax.set_yticks(np.arange(-0.2, 0.21, 0.1))
        ax.minorticks_on()
        ax.tick_params(direction='in', top=True, right=True, which='both')
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
        fig.subplots_adjust(left=0.16, right=0.985, bottom=0.18, top=0.97)
        self._save_nature(fig, "pub_fig3_mathieu_stability")
        print("[Pub Figure 3] Full Mathieu stability diagram with operating zone saved.")
        plt.close(fig)
    def pub_fig4_radial_secular(self, results_dict, target_U_ec=10.0):
        """Nature-style secular temperature evolution with xyz decomposition."""
        self._nature_rc()
        if target_U_ec not in results_dict or not results_dict[target_U_ec]:
            return
        sim = results_dict[target_U_ec][0].get('sim')
        if sim is None or sim.temp_history is None: return
        t = sim.temp_history[:, 9]
        mask = t <= 8.0
        t = t[mask]
        T_sec = np.maximum(sim.temp_history[:, 0][mask] * 1e3, 1e-4)
        Tx_s  = np.maximum(sim.temp_history[:, 2][mask] * 1e3, 1e-4)
        Ty_s  = np.maximum(sim.temp_history[:, 3][mask] * 1e3, 1e-4)
        Tz_s  = np.maximum(sim.temp_history[:, 4][mask] * 1e3, 1e-4)
        T_dop = sim.T_doppler * 1e3

        fig, ax = plt.subplots(figsize=(3.65, 2.55), facecolor='white')
        ax.semilogy(t, T_sec, color='#1f77b4', linewidth=1.45, label=r'$T_{\rm sec}$')
        ax.semilogy(t, Tx_s, color='#17becf', linewidth=0.85, linestyle='--', alpha=0.75, label=r'$T_x^{\rm sec}$')
        ax.semilogy(t, Ty_s, color='#9467bd', linewidth=0.85, linestyle='--', alpha=0.75, label=r'$T_y^{\rm sec}$')
        ax.semilogy(t, Tz_s, color='#2ca02c', linewidth=0.85, linestyle='--', alpha=0.75, label=r'$T_z^{\rm sec}$')
        ax.axhline(T_dop, color='0.35', linestyle=':', linewidth=1.1, label='Doppler limit')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Temperature (mK)')
        ax.set_title(rf'$U_{{\rm ec}}={target_U_ec:.1f}$ V')
        ax.grid(True, which='major', alpha=0.16, linestyle='-', linewidth=0.35)
        ax.grid(False, which='minor')
        ax.legend(loc='best', fontsize=5.8, frameon=False)
        for spine in ax.spines.values(): spine.set_linewidth(0.65)
        plt.tight_layout()
        self._save_nature(fig, "pub_fig4_secular_evolution")
        print("[Pub Figure 4] Secular evolution (Nature style) saved.")
        plt.close(fig)

    def pub_fig5_micromotion_scaling(self, results_dict, target_U_ec=10.0):
        """Nature-style micromotion temperature evolution with xyz decomposition."""
        self._nature_rc()
        if target_U_ec not in results_dict or not results_dict[target_U_ec]:
            return
        sim = results_dict[target_U_ec][0].get('sim')
        if sim is None or sim.temp_history is None: return
        t = sim.temp_history[:, 9]
        mask = t <= 8.0
        t = t[mask]
        T_mm = np.maximum(sim.temp_history[:, 1][mask] * 1e3, 1e-4)
        Tx_m = np.maximum(sim.temp_history[:, 5][mask] * 1e3, 1e-4)
        Ty_m = np.maximum(sim.temp_history[:, 6][mask] * 1e3, 1e-4)
        Tz_m = np.maximum(sim.temp_history[:, 7][mask] * 1e3, 1e-4)

        fig, ax = plt.subplots(figsize=(3.65, 2.55), facecolor='white')
        ax.semilogy(t, T_mm, color='#d62728', linewidth=1.45, label=r'$T_{\rm mm}$')
        ax.semilogy(t, Tx_m, color='#ff7f0e', linewidth=0.85, linestyle='--', alpha=0.75, label=r'$T_x^{\rm mm}$')
        ax.semilogy(t, Ty_m, color='#8c564b', linewidth=0.85, linestyle='--', alpha=0.75, label=r'$T_y^{\rm mm}$')
        ax.semilogy(t, Tz_m, color='#e377c2', linewidth=0.85, linestyle='--', alpha=0.75, label=r'$T_z^{\rm mm}$')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Temperature (mK)')
        ax.set_title(rf'$U_{{\rm ec}}={target_U_ec:.1f}$ V')
        ax.grid(True, which='major', alpha=0.16, linestyle='-', linewidth=0.35)
        ax.grid(False, which='minor')
        ax.legend(loc='best', fontsize=5.8, frameon=False)
        for spine in ax.spines.values(): spine.set_linewidth(0.65)
        plt.tight_layout()
        self._save_nature(fig, "pub_fig5_micromotion_evolution")
        print("[Pub Figure 5] Micromotion evolution (Nature style) saved.")
        plt.close(fig)

    def pub_fig6_spatial_temperature(self, results_dict, n_runs=1, avg_fraction=0.2):
        """Four-voltage secular and micromotion temperature evolution."""
        self._nature_rc()
        voltages = [v for v in [0.5, 2.0, 10.0, 100.0] if v in results_dict]
        fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.0), facecolor='white')
        axes = axes.ravel()
        labels = ['a', 'b', 'c', 'd']
        for idx, voltage in enumerate(voltages):
            ax = axes[idx]
            sim = results_dict[voltage][0].get('sim')
            if sim is None or sim.temp_history is None:
                ax.set_visible(False)
                continue
            t = sim.temp_history[:, 9]
            mask = t <= 8.0
            t = t[mask]
            T_sec = np.maximum(sim.temp_history[:, 0][mask] * 1e3, 1e-4)
            T_mm = np.maximum(sim.temp_history[:, 1][mask] * 1e3, 1e-4)
            T_dop = sim.T_doppler * 1e3
            ax.semilogy(t, T_sec, color='#1f77b4', linewidth=1.15, label=r'$T_{\rm sec}$')
            ax.semilogy(t, T_mm, color='#d62728', linewidth=1.15, linestyle='--', label=r'$T_{\rm mm}$')
            ax.axhline(T_dop, color='0.35', linestyle=':', linewidth=0.85, label='Doppler limit')
            alpha = results_dict[voltage][0].get('alpha', np.nan)
            ax.set_title(rf'({labels[idx]}) {voltage:.1f} V, $\alpha={alpha:.4f}$')
            ax.set_xlabel('Time (ms)')
            ax.set_ylabel('Temperature (mK)')
            ax.grid(True, which='major', alpha=0.16, linestyle='-', linewidth=0.35)
            ax.grid(False, which='minor')
            if idx == 0:
                ax.legend(loc='best', fontsize=6.1, frameon=False)
            for spine in ax.spines.values():
                spine.set_linewidth(0.65)
        for idx in range(len(voltages), len(axes)):
            axes[idx].set_visible(False)
        plt.tight_layout()
        self._save_nature(fig, "pub_fig6_secular_vs_micromotion")
        print("[Pub Figure 6] Four-voltage secular vs micromotion saved.")
        plt.close(fig)



# =====================================================================
# 11. MAIN (修复版：删除提前return，确保所有图都生成)
# =====================================================================
def main():
    output_dir = "teaching_output_merged"
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 80)
    print("  MERGED EDITION: Teaching + Publication Figures")
    print("  4 operating points: 0.5V → 2.0V → 10.0V → 100.0V")
    print("  n_steps = 8,000,000 | save_interval = 20,000")
    print("=" * 80)

    pkl_path = os.path.join(output_dir, "teaching_results_merged.pkl")
    source_pkl = os.path.join("teaching_output", "teaching_results_4point.pkl")

    # 初始化图生成器
    teach_gen = TeachingFigureGenerator(output_dir)
    pub_gen = PublicationFigureGenerator(output_dir)

    # ========== 无需MD的图（先快速生成）==========
    print("\n[Teaching Figure 3] Mathieu Stability Diagram (no MD needed)...")
    teach_gen.fig3_operation_map(target_q=0.2)

    print("\n[Teaching Figure 7] Learning Path Concept Map (no MD needed)...")
    teach_gen.fig7_learning_path_professional()

    print("\n[Teaching Figure 0] Running single-ion MD trajectory...")
    demo_trap = TrapConfig(
        V_rf=calc_vrf_for_q(0.2, ION_DATABASE['Sr'].mass_u, 1, 2*np.pi*2e6, 3.5e-3),
        U_ec=10.0, omega_rf=2*np.pi*2e6, r0=3.5e-3, z0=10.35e-3, kappa=0.115
    )
    traj_1ion, time_1ion = run_single_ion_demo(demo_trap)
    teach_gen.fig0_single_ion_md(traj_1ion, time_1ion, demo_trap)

    # ========== 数据加载/运行 ==========
    if os.path.exists(pkl_path):
        print(f"\n[Info] Loading existing merged data: {pkl_path}")
        with open(pkl_path, 'rb') as f:
            results = pickle.load(f)
    elif os.path.exists(source_pkl):
        print(f"\n[Info] Reusing existing 4-point data: {source_pkl}")
        with open(source_pkl, 'rb') as f:
            results = pickle.load(f)
        with open(pkl_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"[Info] Copied to: {pkl_path}")
    else:
        print("\n" + "=" * 80)
        print("  RUNNING 4-POINT TEACHING BATCH (n_runs=1)")
        print("  Estimated time: ~20–30 minutes total")
        print("=" * 80)
        module = TeachingModule(output_dir)
        results = module.run_teaching_batch(
            U_ec_values=[0.5, 2.0, 10.0, 100.0],
            n_runs=1, seeds=[42], save_interval=20000,
            total_steps=8000000
        )
        with open(pkl_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"\nResults saved to {pkl_path}")

    # ========== 生成所有教学风格图 ==========
    print("\n" + "=" * 80)
    print("  GENERATING TEACHING STYLE FIGURES (fig1~fig6)")
    print("=" * 80)
    teach_gen.fig1_structure_naming(results)
    teach_gen.fig2_cooling_story(results, target_U_ec=10.0)
    teach_gen.fig4_center_edge(results, n_runs=1)
    teach_gen.fig5_ponderomotive(results, n_runs=1)
    teach_gen.fig6_spatial_temperature(results, n_runs=1)

    # ========== 生成所有论文发表风格图 ==========
    print("\n" + "=" * 80)
    print("  GENERATING PUBLICATION STYLE FIGURES (pub_fig1~pub_fig6)")
    print("=" * 80)
    pub_gen.pub_fig1_ccd_crystals(results)
    pub_gen.pub_fig2_cooling_dynamics(results, target_U_ec=10.0)
    pub_gen.pub_fig3_mathieu_stability(target_q=0.2)
    pub_gen.pub_fig4_radial_secular(results)
    pub_gen.pub_fig5_micromotion_scaling(results)
    pub_gen.pub_fig6_spatial_temperature(results, n_runs=1)

    # ========== 最终总结 ==========
    print("\n" + "=" * 100)
    print("  FINAL SUMMARY (4 operating points, q=0.2, 1 run)")
    print("=" * 100)
    print(f"{'Voltage(V)':<<12} {'Structure':<<20} {'Alpha':<<12} {'T_sec(mK)':<<12} "
          f"{'T_mm(mK)':<<12} {'MM%':<<10} {'q':<<10} {'a_z':<<12}")
    print("-" * 100)
    for U_ec in sorted(results.keys()):
        r = results[U_ec][0]
        stats = r['temp_stats']
        mm_pct = (stats[1] / stats[0] * 100) if stats[0] > 0 else 0
        print(f"{U_ec:<12.2f} {r['detected']:<20} {r['alpha']:<12.6f} {stats[0]*1e3:<12.2f} "
              f"{stats[1]*1e3:<12.2f} {mm_pct:<10.1f} {r.get('mathieu_q',0):<<10.4f} "
              f"{r.get('mathieu_a',0):<<12.6f}")
    print("=" * 100)
    print("  All outputs saved to:", os.path.abspath(output_dir))
    print("  Teaching figures:  fig0~fig7 (.png + .pdf)")
    print("  Publication figs:  pub_fig1~pub_fig6 (.png + .pdf + .tif)")
    print("  Done.")


def _clean_publication_outputs(output_dir):
    stems = [
        "pub_fig1_ccd_crystals", "pub_fig2_cooling_dynamics",
        "pub_fig3_mathieu_stability", "pub_fig4_secular_evolution",
        "pub_fig5_micromotion_evolution", "pub_fig6_secular_vs_micromotion",
        "fig7_learning_path"
    ]
    for stem in stems:
        for ext in ("png", "pdf", "tif"):
            path = os.path.join(output_dir, f"{stem}.{ext}")
            if os.path.exists(path):
                os.remove(path)


def _write_simulation_metadata(output_dir, results, run_config, cache_path, cache_origin):
    operating_points = []
    for U_ec in sorted(results.keys()):
        runs = results[U_ec]
        if not runs:
            continue
        valid = [r for r in runs if r.get('sim') is not None]
        first = runs[0]
        stats = np.array([r.get('temp_stats', np.full(12, np.nan)) for r in valid], dtype=float)
        mean_stats = np.nanmean(stats, axis=0) if len(stats) else np.full(12, np.nan)
        sem_stats = (np.nanstd(stats, axis=0, ddof=1) / np.sqrt(len(stats))
                     if len(stats) > 1 else np.full(12, 0.0))
        operating_points.append({
            "U_ec_V": float(U_ec),
            "n_valid_runs": int(len(valid)),
            "structure": str(first.get('detected', 'unknown')),
            "alpha": float(first.get('alpha', np.nan)),
            "mathieu_q": float(first.get('mathieu_q', np.nan)),
            "mathieu_a_z": float(first.get('mathieu_a', np.nan)),
            "T_sec_mK_mean": float(mean_stats[0] * 1e3),
            "T_sec_mK_sem": float(sem_stats[0] * 1e3),
            "T_mm_mK_mean": float(mean_stats[1] * 1e3),
            "T_mm_mK_sem": float(sem_stats[1] * 1e3),
        })
    metadata = {
        "program": "srteaching8.py",
        "purpose": "SSCI education-manuscript simulation and publication figures",
        "cache_path": os.path.abspath(cache_path),
        "cache_origin": cache_origin,
        "run_config": run_config,
        "operating_points": operating_points,
        "notes": [
            "The model uses explicit RF trapping and one-dimensional axial Doppler cooling.",
            "Results are appropriate for educational visualization and conceptual comparison, not precision experimental prediction.",
            "The a-q stability region is computed from Mathieu characteristic values."
        ]
    }
    path = os.path.join(output_dir, "simulation_metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[Info] Metadata saved to: {path}")


def main8():
    output_dir = "teaching_output_srteaching8"
    os.makedirs(output_dir, exist_ok=True)
    _clean_publication_outputs(output_dir)

    total_steps = int(os.getenv("SRTEACHING_TOTAL_STEPS", "8000000"))
    save_interval = int(os.getenv("SRTEACHING_SAVE_INTERVAL", "20000"))
    n_runs = int(os.getenv("SRTEACHING_N_RUNS", "1"))
    n_ions = int(os.getenv("SRTEACHING_N_IONS", "50"))
    seeds = [42 + i for i in range(n_runs)]
    run_config = {
        "U_ec_values_V": [0.5, 2.0, 10.0, 100.0],
        "target_q": 0.2,
        "omega_rf_hz": 2.0e6,
        "n_ions": n_ions,
        "n_runs": n_runs,
        "seeds": seeds,
        "dt_s": 1e-9,
        "total_steps": total_steps,
        "save_interval": save_interval,
        "cooling_dimensions": 1,
    }

    print("=" * 80)
    print("  SRTEACHING8: SSCI PUBLICATION FIGURES")
    print("  4 operating points: 0.5 V, 2.0 V, 10.0 V, 100.0 V")
    print(f"  n_runs={n_runs} | n_ions={n_ions} | steps={total_steps:,} | save_interval={save_interval}")
    print("=" * 80)

    pkl_path = os.path.join(output_dir, "teaching_results_srteaching8.pkl")
    source_pkl = os.getenv("SRTEACHING_SOURCE_PKL", "").strip()
    cache_origin = "computed_by_srteaching8"

    teach_gen = TeachingFigureGenerator(output_dir)
    pub_gen = PublicationFigureGenerator(output_dir)

    if os.path.exists(pkl_path):
        print(f"\n[Info] Loading existing data: {pkl_path}")
        with open(pkl_path, 'rb') as f:
            results = pickle.load(f)
        cache_origin = "existing_srteaching8_cache"
    elif source_pkl and os.path.exists(source_pkl):
        print(f"\n[Info] Loading external source data: {source_pkl}")
        with open(source_pkl, 'rb') as f:
            results = pickle.load(f)
        with open(pkl_path, 'wb') as f:
            pickle.dump(results, f)
        cache_origin = os.path.abspath(source_pkl)
        print(f"[Info] Versioned cache written to: {pkl_path}")
    else:
        print("\n" + "=" * 80)
        print("  RUNNING VERSIONED 4-POINT SIMULATION")
        print("  Set SRTEACHING_SOURCE_PKL to reuse a specific external cache intentionally.")
        print("=" * 80)
        module = TeachingModule(output_dir)
        results = module.run_teaching_batch(
            U_ec_values=run_config["U_ec_values_V"],
            n_runs=n_runs, seeds=seeds, n_ions=n_ions,
            target_q=run_config["target_q"],
            omega_rf_hz=run_config["omega_rf_hz"],
            total_steps=total_steps, save_interval=save_interval
        )
        with open(pkl_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"\nResults saved to {pkl_path}")

    print("\n" + "=" * 80)
    print("  GENERATING NATURE-STYLE FIGURES (fig1~fig7)")
    print("=" * 80)
    pub_gen.pub_fig1_ccd_crystals(results)
    pub_gen.pub_fig2_cooling_dynamics(results, target_U_ec=10.0)
    pub_gen.pub_fig3_mathieu_stability(target_q=0.2)
    pub_gen.pub_fig4_radial_secular(results)
    pub_gen.pub_fig5_micromotion_scaling(results)
    pub_gen.pub_fig6_spatial_temperature(results, n_runs=1)
    teach_gen.fig7_learning_path_professional()
    _write_simulation_metadata(output_dir, results, run_config, pkl_path, cache_origin)

    print("\n" + "=" * 100)
    print(f"  FINAL SUMMARY (4 operating points, q=0.2, n_runs={n_runs})")
    print("=" * 100)
    print(f"{'Voltage(V)':<12} {'Structure':<20} {'Alpha':<12} {'T_sec(mK)':<12} "
          f"{'T_mm(mK)':<12} {'MM%':<10} {'q':<10} {'a_z':<12}")
    print("-" * 100)
    for U_ec in sorted(results.keys()):
        r = results[U_ec][0]
        stats = r['temp_stats']
        mm_pct = (stats[1] / stats[0] * 100) if stats[0] > 0 else 0
        print(f"{U_ec:<12.2f} {r['detected']:<20} {r['alpha']:<12.6f} {stats[0]*1e3:<12.2f} "
              f"{stats[1]*1e3:<12.2f} {mm_pct:<10.1f} {r.get('mathieu_q',0):<10.4f} "
              f"{r.get('mathieu_a',0):<12.6f}")
    print("=" * 100)
    print("  All outputs saved to:", os.path.abspath(output_dir))
    print("  Nature-style figures: pub_fig1~pub_fig6 and fig7 (.png + .pdf + .tif)")
    print("  Done.")

if __name__ == "__main__":
    main8()