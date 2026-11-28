# Ion-trap teaching module

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24597344.svg)](https://doi.org/10.5281/zenodo.24597344)

Simulation code for the article

Contact: Lin Li, lilin@hhtc.edu.cn, School of Electronic and Information
Engineering, Huaihua University, Huaihua 418000, China.

> L. Li, "A computational microscope for teaching Coulomb-crystal physics: a
> reproducible simulation module for the undergraduate classroom," American
> Journal of Physics (submitted).

The module follows laser-cooled Sr+ ions in a linear Paul trap using molecular
dynamics with an explicit radio-frequency quadrupole field, a static axial
field, pairwise Coulomb repulsion, one-dimensional Doppler cooling, and photon
recoil. It produces the crystal images, stability diagrams, cooling curves, and
secular/micromotion decompositions used in the article.

## Requirements

- Python 3.9 or newer
- NumPy, SciPy, Matplotlib, Numba (see `requirements.txt`)

```bash
pip install -r requirements.txt
```

## Quick start

```bash
# Full four-point production run (about 15 minutes on a laptop)
python srteaching8.py

# Faster: 0.5 ms per operating point instead of 8 ms
SRTEACHING_TOTAL_STEPS=500000 SRTEACHING_SAVE_INTERVAL=5000 python srteaching8.py

# Smoke test (about 10 s)
python tools/test_smoke.py
```

Outputs are written to `teaching_output_srteaching8/`.

## Run tiers

| Tier | N | Simulated time | Steps | Wall time | Use |
|------|---|----------------|-------|-----------|-----|
| Screening | 20 | 0.1 ms | 100,000 | ~5 s | lecture, debugging |
| Explore | 50 | 0.5 ms | 500,000 | ~15 s | Stages 1-2 |
| Production | 50 | 8 ms | 8,000,000 | ~3.5 min | Stages 3-4 |
| Four points | 50 | 4 x 8 ms | 32,000,000 | ~14 min | full module |
| Cached | - | - | 0 | instant | classroom |

Wall times were measured on a 12-core laptop with the optimized integrator.
The cost scales as N^2 and linearly with the number of timesteps. Additional
cores help mainly when several operating points are run concurrently; the force
loop for N = 50 is too small to benefit from fine-grained parallelism.

## Parameters

| Parameter | Value | Environment variable |
|-----------|-------|----------------------|
| RF frequency | 2.0 MHz | set in code |
| Target Mathieu q | 0.2 | set in code |
| Aperture radius r0 | 3.5 mm | set in code |
| End-cap distance z0 | 10.35 mm | set in code |
| Geometric factor kappa | 0.115 | set in code |
| Ion number | 50 | `SRTEACHING_N_IONS` |
| Total steps | 8,000,000 | `SRTEACHING_TOTAL_STEPS` |
| Save interval | 20,000 | `SRTEACHING_SAVE_INTERVAL` |
| Runs per point | 1 | `SRTEACHING_N_RUNS` |
| External cache | none | `SRTEACHING_SOURCE_PKL` |

The operating points 0.5, 2.0, 10.0, and 100.0 V correspond to
alpha = 0.0015, 0.0060, 0.0303, and 0.3508. To generate another anisotropy,
invert Eq. (9) of the article:

    a_z(alpha) = -alpha q^2 / (2 alpha + 4)
    U_ec(alpha) = m Omega_RF^2 z0^2 / (4 q_i kappa) * alpha q^2 / (2 alpha + 4)

## Structure detection

The classifier uses fixed radial thresholds (2 micrometres and 8 micrometres)
calibrated for N = 50 Sr+ ions in the reference trap. The axial inter-ion
spacing a varies from about 9 micrometres at 2 V to about 50 micrometres at
10 V, so the thresholds correspond to r_max/a between 0.04 and 0.23, and
between 0.16 and 0.9. That factor-of-five variation is why the thresholds
must be rescaled for other parameters. For other N, masses, or geometries the
thresholds must be rescaled. The class `LaserCoolingSimulator` exposes
`detect_structure_type`; `tools/verify_convergence.py` reports r_max/a so the
calibration can be checked.

## Verification and reproducibility

`tools/verify_convergence.py` repeats one operating point with several
timesteps, random seeds, and softening lengths, and writes CSV/JSON tables:

```bash
python tools/verify_convergence.py            # full study, about 10 min
python tools/verify_convergence.py --quick    # smoke test, about 1 min
```

Every run writes a JSON metadata file with parameters, seed, code version,
timestamp, and wall time. Batch results are cached by parameter set and seed.
The same seed and code version reproduce a run to machine precision.

## Performance note

The second half of the velocity-Verlet step used to be performed in Python,
element by element. Profiling showed that this loop dominated the wall time.
It is now a compiled kernel (`velocity_verlet_second_half`). On our test
machine this reduced the 8 ms, N = 50 production run from about 23 minutes to
about 3.5 minutes. The integrator is unchanged; differences are at the level of floating-point round-off, amplified over long times by the chaotic dynamics but not affecting the statistical results.

## Repository layout

```
srteaching8.py              simulation and figure generation
tools/verify_convergence.py convergence and reproducibility study
tools/make_fig_trap.py      apparatus schematic (Fig. 1)
tools/make_fig_framework.py four-stage framework graphic (Fig. 3)
tools/test_smoke.py         short end-to-end test
figures/                    archived figure PDFs
data/                       convergence-study outputs
```

## Citation

If you use this software, please cite the article and the archived release:

```
Li, L. (2026). srteaching8: A reproducible molecular-dynamics module for
teaching Coulomb-crystal physics (v1.0.0). Zenodo.
https://doi.org/10.5281/zenodo.24597344
```

The archived version is available at https://doi.org/10.5281/zenodo.24597344.
The development repository is https://github.com/ll1933/ion-trap-teaching.

## License

MIT. See `LICENSE`.


