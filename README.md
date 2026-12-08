# Squeeze-Through Explorer

**Hysteresis-switched formation reconfiguration for a multi-robot team passing a constriction.**
Final project, MAE 598 Multi-Robot Systems (Arizona State University, Fall 2026).
Behavior: *acting as a single structure*. Application: *discovery* (exploring a corridor or tunnel).

A team of N = 5 robots explores a corridor. In open sections it travels **spread out** (wide sensing coverage).
Where the corridor narrows below the width of the spread formation, the team switches to a **single-file line**,
passes through, then spreads out again. The switch is driven by a hysteresis rule on a noisy look-ahead
measurement of the corridor width, on top of a consensus-based formation controller.

![Control architecture](results/fig_architecture.png)

## Results

| Policy | Python sim: wall-violation steps | Swept width (open section) | Robotarium sim: wall-violation steps | Min wall clearance (Robotarium) |
|---|---|---|---|---|
| **Adaptive (this work)** | **0** | **4.4 m** | **0** | **+0.073 m** |
| Fixed spread | 439 | 4.4 m | 515 | −0.264 m |
| Fixed line | 0 | 0.4 m | 0 | +0.145 m |

The adaptive team is the only policy that is both safe (no wall violations) and sweeps the full corridor width.

![Results summary](results/fig_results_summary.png)

![3D snapshots of the Robotarium runs](results/fig_3d_snapshots.png)

Videos (in `videos/`): `robotarium_3d_adaptive.mp4`, `robotarium_3d_spread.mp4` (3D renders with live property panels),
`robotarium_sim_window_adaptive.mp4`, `robotarium_sim_window_spread.mp4` (recordings of the Robotarium simulator window).

## What is in the project

- **Model:** consensus formation control on a path graph, two virtual-structure modes (spread / line), noisy swept-window width sensor, hysteresis switching.
- **Analysis (proved in the report):**
  1. Exponential convergence to the formation in each mode, at rate k·λ₂.
  2. A closed-form bound on the formation-error jump at a mode switch.
  3. Noise-independent switching times, exactly two switches, and a dwell-time lower bound (no chattering).
  4. A lateral-error estimate at the constriction entrance, giving design rules for the hysteresis margin, look-ahead distance and minimum passable gap.
- **Controller design:** closed-form design rules plus an optional centerline anchor that fixes sideways drift under disturbance.
- **Validation:** Python simulation with baselines, parameter sweeps (gap width, hysteresis, look-ahead, team size, seeds), Monte Carlo stress tests (process noise, delay, random gap and constriction position), and a port to the official **Robotarium 2D simulator** (unicycle robots, barrier certificates).

The simulations use the same ideal single-integrator model as the analysis. The Robotarium run is a validation on a rescaled
scenario (`skip_initialization=True`, virtual walls that are measured but not enforced), not a proof for unicycles. No hardware experiments.

## Code layout

| File | Purpose |
|---|---|
| `code/squeeze_core.py` | model, controller, metrics (Python simulation) |
| `code/sweeps.py` | parameter sweeps and figures |
| `code/squeeze_stress.py` | Monte Carlo stress tests |
| `code/robotarium_port.py` | port to the Robotarium simulator |
| `code/robotarium_live.py` | live Robotarium simulator window with the corridor walls |
| `code/render3d_live.py` | live 3D window (rotate with the mouse) |
| `code/render3d_v2.py` | render the 3D videos (needs ffmpeg) |
| `code/robotarium_report.py`, `make_fig*.py` | figures and tables |

## Run

```bash
pip install -r requirements.txt
git clone https://github.com/robotarium/robotarium_python_simulator
pip install ./robotarium_python_simulator
cd code
python squeeze_core.py              # core simulation, prints metrics
python sweeps.py                    # parameter sweeps
python squeeze_stress.py            # Monte Carlo stress tests (4-8 min)
python robotarium_live.py           # live Robotarium window (also: spread | line)
python render3d_live.py adaptive    # live 3D window (also: spread)
```

## Credits and AI disclosure

Course team project by Harish Anand and Vishal Sasikumar. Implementation, analysis and report: Harish Anand.
Built with the [Robotarium Python simulator](https://github.com/robotarium/robotarium_python_simulator).

AI use: Claude (Anthropic) was used to write the code, draft the proofs and report text, and generate figures;
Gemini (Google) was used to review prose. The author ran the code and reviewed the results.

## License

MIT, see `LICENSE`.
