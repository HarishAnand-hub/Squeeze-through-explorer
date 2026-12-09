# Squeeze-Through Explorer: Hysteresis-Switched Formation Control for Multi-Robot Corridor Exploration

A team of 5 robots explores a corridor in a **spread** formation for wide sensing, switches to a **single-file line** before a narrow gap, squeezes through, and **spreads out again** once the last robot is clear. The switch uses only a noisy look-ahead width measurement and a hysteresis rule. The report proves bounded error, no chattering and noise-independent switching, and the behavior is validated in the Robotarium simulator.

**Stack:** Python · NumPy · SciPy · Matplotlib · [Robotarium Python simulator](https://github.com/robotarium/robotarium_python_simulator) (GRITSBot unicycles, control barrier certificates) · consensus formation control · Monte Carlo stress tests · MAE 598 Multi-Robot Systems, Arizona State University

<p align="center">
<img src="media/robotarium_3d_adaptive.gif" alt="Adaptive team: spread, line through the gap, spread again" width="100%">
</p>

*Adaptive team in the Robotarium (3D replay, 6× speed): spread → line at the gap → spread again. Zero wall violations. Right panels: live formation error, swept width with the switching thresholds, wall clearance.*

<p align="center">
<img src="media/robotarium_3d_spread.gif" alt="Baseline: fixed spread formation hits the walls" width="100%">
</p>

*Baseline, same scenario with a fixed spread formation: the team hits the walls.*

Full-quality videos: [adaptive](https://github.com/user-attachments/assets/a82b5b9d-4e20-4cfc-9ab6-60d96d3a629a) · [spread baseline](https://github.com/user-attachments/assets/577ac154-780a-4f6b-8a5f-80717b29adbc) · more recordings in [`videos/`](videos/)

---

## Why this problem

Robot teams that explore tunnels, collapsed buildings, pipes or caves face a trade-off. **Spread out**, and the team senses a wide strip: good coverage. **Stay compact**, and the team fits through narrow gaps: good safety. No fixed formation does both. The team has to change shape on its own, and it has to do so with a noisy sensor and no map.

## How the control loop works

Top to bottom, then the loop repeats. Click the diagram to pan and zoom.

```mermaid
flowchart TB
    ENV["<b>CORRIDOR</b><br/>width w(x) with one narrow gap"]
    SENSE["<b>1 · SENSE</b><br/>narrowest width ŵ over the team span + look-ahead<br/>(noisy measurement)"]
    SUP{"<b>2 · SUPERVISOR</b><br/>hysteresis rule"}
    SPREAD["<b>SPREAD mode</b><br/>side by side<br/>lateral spacing s"]
    LINE["<b>LINE mode</b><br/>single file<br/>spacing d"]
    CTRL["<b>3 · FORMATION CONTROLLER</b><br/>consensus on a path graph<br/>+ reference speed v_ref + centerline anchor k_c"]
    SAFE["<b>4 · ROBOTARIUM LAYER</b><br/>single integrator to unicycle<br/>+ barrier certificates (0.15 m)"]
    TEAM["<b>5 · TEAM OF 5 ROBOTS</b><br/>move along the corridor"]

    ENV --> SENSE
    SENSE --> SUP
    SUP -- "ŵ &gt; θ_up" --> SPREAD
    SUP -- "ŵ &lt; θ_dn" --> LINE
    SPREAD --> CTRL
    LINE --> CTRL
    CTRL --> SAFE
    SAFE --> TEAM
    TEAM -. "new positions, repeat" .-> SENSE

    classDef env fill:#1f2937,stroke:#9ca3af,color:#f9fafb
    classDef sense fill:#0c4a6e,stroke:#38bdf8,color:#f0f9ff
    classDef sup fill:#78350f,stroke:#fbbf24,color:#fffbeb
    classDef spread fill:#14532d,stroke:#4ade80,color:#f0fdf4
    classDef line fill:#7c2d12,stroke:#fb923c,color:#fff7ed
    classDef ctrl fill:#312e81,stroke:#818cf8,color:#eef2ff
    classDef safe fill:#581c87,stroke:#c084fc,color:#faf5ff
    classDef team fill:#134e4a,stroke:#2dd4bf,color:#f0fdfa
    class ENV env
    class SENSE sense
    class SUP sup
    class SPREAD spread
    class LINE line
    class CTRL ctrl
    class SAFE safe
    class TEAM team
```

| Stage | Job |
|---|---|
| **1 Sense** | measure the corridor width ahead, covering the whole team, so line mode stays until the last robot clears the gap |
| **2 Supervisor** | pick spread or line; two thresholds (θ_dn, θ_up) stop chattering |
| **3 Controller** | drive each robot to its formation offset using only neighbor information |
| **4 Robotarium layer** | convert to unicycle commands and keep robots from colliding |
| **5 Team** | the robots move, and the loop restarts |

## The two modes

| Mode | Shape | Good for |
|---|---|---|
| **S** (spread) | robots side by side across the corridor, lateral spacing `s` | wide sensing coverage |
| **L** (line) | single file along the corridor, spacing `d` | passing a narrow gap |

The width measurement ŵ is the **narrowest width over a swept window that covers the whole team**. So the line mode stays on until the **last** robot has cleared the gap, not just the first. The hysteresis band between θ_dn and θ_up stops the mode from chattering when the noisy measurement hovers near a threshold. A small **centerline anchor** `k_c` removes the sideways drift of the team centroid that pure consensus allows under noise.

## Results

Same scenario, three policies. "Violation steps" counts time steps with a robot inside a wall. "Swept width" is the corridor width the team sensed in the open section.

| Policy | Python sim: violation steps | Swept width | Robotarium: violation steps | Robotarium: min wall clearance |
|---|---|---|---|---|
| **Adaptive (this work)** | **0** | **4.4 m** | **0** | **+0.073 m** |
| Fixed spread | 439 | 4.4 m | 515 | −0.264 m |
| Fixed line | 0 | 0.4 m | 0 | +0.145 m |

**Only the adaptive team is both safe and sweeps the full corridor width.** Fixed spread covers the same width but crashes. Fixed line is safe but covers one robot width.

- **Python simulation, adaptive:** 0 violations, min clearance 0.45 m, exactly 2 switches, min dwell time 21.58 s.
- **Robotarium, adaptive:** switches at 16.3 s (S → L) and 75.8 s (L → S). Min robot-robot distance 0.157 m, above the 0.15 m safety radius.

![Results summary](results/fig_results_summary.png)

![3D snapshots of the Robotarium runs](results/fig_3d_snapshots.png)

## What was proved

On the ideal model (single integrators, path graph, noisy width sensor):

1. **Exponential convergence** to the formation in each mode at rate k·λ₂, with λ₂ = 2(1 − cos(π/N)).
2. **Bounded switching jump:** the formation error jumps by at most D = √((s² + d²)·N(N² − 1)/12). D = 4.05 (Python scenario), 0.83 (Robotarium scenario).
3. **Noise-independent switching:** under margin conditions on the hysteresis, switching times do not depend on the sensor noise. Exactly two switches occur, with a closed-form lower bound on dwell time.
4. **Lateral-error estimate** at the constriction entrance, giving the design rule

   **R_s ≥ 3·v_ref / (k·λ₂) + (N − 1)·d / 2**

   Look far enough ahead for the team to finish converging into the line before the gap.

<details>
<summary><b>How it was validated</b> (click to open)</summary>

- **Python simulation** with both baselines and sweeps over gap width, hysteresis margin, look-ahead, team size and noise seeds. The sweeps agree with the design rules.
- **Robotarium 2D simulator** (v2.1.0): unicycle robots, control barrier certificates, rescaled scenario.
- **Monte Carlo stress tests:** process noise, measurement delay, random gap width and constriction position. Pure consensus lets the centroid drift sideways. The centerline anchor plus a delay-aware look-ahead restores safe passage.
- **3D views** are matplotlib replays of the Robotarium trajectories, for visualization only.

**Honest limits:** simulations use the same ideal model as the analysis; proofs are for single integrators, not unicycles; Robotarium walls are measured, not enforced, and `skip_initialization=True`; the simulator is 2D; no hardware experiments.

![Robotarium run, snapshots](results/fig_robotarium_strip.png)
![Monte Carlo stress test](results/fig_montecarlo.png)

</details>

## Run it

```bash
pip install -r requirements.txt
git clone https://github.com/robotarium/robotarium_python_simulator
pip install ./robotarium_python_simulator
cd code
python squeeze_core.py              # core simulation, prints metrics
python sweeps.py                    # parameter sweeps
python squeeze_stress.py            # Monte Carlo stress tests (4-8 min)
python robotarium_live.py           # live Robotarium window (also: spread | line)
python render3d_live.py adaptive    # live 3D window, rotate with mouse (also: spread)
```

## Project layout

| Path | What it is |
|---|---|
| `code/squeeze_core.py` | model, controller, supervisor, metrics |
| `code/sweeps.py` | parameter sweeps and figures |
| `code/squeeze_stress.py` | Monte Carlo stress tests |
| `code/robotarium_port.py` | port to the Robotarium simulator |
| `code/robotarium_live.py` | live Robotarium window with corridor walls |
| `code/render3d_live.py`, `render3d_v2.py` | live 3D window and 3D video rendering |
| `media/` | looping GIFs used in this README |
| `results/` | figures, CSV tables, stress-test data |
| `videos/` | simulation recordings and 3D renders |

## Future work

Several constrictions and general width profiles · communication delay and dropouts · fully distributed width estimate · proof of inter-robot collision avoidance · unicycle dynamics in the analysis · hardware tests.

## Authors

Harish Anand, MS Robotics and Automation, Arizona State University.

Vishal Sasikumar, MS Robotics & Autonomous Systems (AI Track), Arizona State University.
