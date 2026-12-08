"""
Live Robotarium window for the Squeeze-Through Explorer.

Runs the SAME controller as robotarium_port.py inside the official Robotarium
Python simulator with its own figure window (show_figure=True), and draws the
virtual corridor walls on top of the arena.

    python robotarium_live.py              # adaptive policy (default)
    python robotarium_live.py spread       # baseline: fixed spread, hits the walls
    python robotarium_live.py line         # baseline: fixed single file
    python robotarium_live.py adaptive 5   # run 5x faster than real time (skips drawing most steps)

AI disclosure: written with assistance from Claude (Anthropic).
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import rps.robotarium as robotarium
from rps.utilities.transformations import create_si_to_uni_mapping
from rps.utilities.barrier_certificates import create_si_barrier_certificate_with_boundary

from squeeze_core import laplacian, offsets, swept_width, half_width
from robotarium_port import CFG, X0, X0_LINE, X_END


def main(policy="adaptive", speedup=1, save_png=None, record=None):
    cfg = CFG
    N = cfg.N
    Lap = laplacian(N)
    D = offsets(cfg)
    mode = 1 if policy == "line" else 0
    x0 = X0_LINE if policy == "line" else X0
    rng = np.random.default_rng(0)

    ic = np.zeros((3, N))
    ic[:2, :] = (D[mode] + np.array([x0, 0.0])).T
    r = robotarium.Robotarium(number_of_robots=N, show_figure=True, initial_conditions=ic,
                              sim_in_real_time=(speedup == 1), skip_initialization=True)
    ax = r._axes_handle
    wall = "#7b7f87"
    hn = cfg.W_narrow / 2
    ax.add_patch(Rectangle((cfg.xa, hn), cfg.xb - cfg.xa, 0.95 - hn, fc=wall, ec="none", zorder=1))
    ax.add_patch(Rectangle((cfg.xa, -0.95), cfg.xb - cfg.xa, 0.95 - hn, fc=wall, ec="none", zorder=1))
    title = ax.text(-1.5, 0.88, "", fontsize=11, family="monospace", zorder=6, va="center")
    writer = None
    if record:
        from matplotlib.animation import FFMpegWriter
        writer = FFMpegWriter(fps=30); writer.setup(r._fig, record, dpi=110)

    si_to_uni, uni_to_si = create_si_to_uni_mapping()
    barrier = create_si_barrier_certificate_with_boundary(
        safety_radius=0.15, boundary_points=np.array([-1.55, 1.55, -0.95, 0.95]))
    vref = np.array([cfg.v_ref, 0.0])
    max_steps = int(round(cfg.T / r.TIME_STEP))
    switches, wall_steps, min_clear, min_inter = [], 0, np.inf, np.inf
    final_mode = 1 if policy == "line" else 0
    for n in range(max_steps):
        t = n * r.TIME_STEP
        poses = r.get_poses()
        xi = uni_to_si(poses)
        xs = xi[0]
        w_hat = swept_width(cfg, xs.min() - cfg.r, xs.max() + cfg.look) + rng.uniform(-cfg.eps_s, cfg.eps_s)
        if policy == "adaptive":
            if mode == 0 and w_hat <= cfg.th_dn:
                mode = 1; switches.append(t)
            elif mode == 1 and w_hat >= cfg.th_up:
                mode = 0; switches.append(t)
        z = xi.T - D[mode]
        u = -cfg.k * (Lap @ z) + vref
        dxu = si_to_uni(barrier(u.T.copy(), xi), poses)
        r.set_velocities(np.arange(N), dxu)
        # metrics
        xy = poses[:2].T
        c = (half_width(cfg, xy[:, 0]) - np.abs(xy[:, 1]) - cfg.r).min()
        d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)); d[np.arange(N), np.arange(N)] = np.inf
        wall_steps += int(c < -1e-9); min_clear = min(min_clear, c); min_inter = min(min_inter, d.min())
        # draw only every `speedup`-th step so fast mode stays fast
        if speedup == 1 or n % speedup == 0:
            title.set_text(f"{policy}  t={t:5.1f}s  mode {'L single file' if mode else 'S spread'}  "
                           f"wall hits {wall_steps}  min clearance {min_clear:+.3f} m")
        r.step()
        if writer is not None and n % max(speedup, 1) == 0:
            writer.grab_frame()
        if xs.max() >= X_END and mode == final_mode:
            break
    print(f"policy={policy}  switches at {[round(s, 1) for s in switches]} s  wall-violation steps={wall_steps}  "
          f"min wall clearance={min_clear:.3f} m  min robot distance={min_inter:.3f} m")
    if writer is not None:
        writer.finish()
    if save_png:
        r._fig.savefig(save_png, dpi=150)
    r.call_at_scripts_end() if hasattr(r, "call_at_scripts_end") else None
    if save_png is None and record is None:
        plt.show()


if __name__ == "__main__":
    pol = sys.argv[1] if len(sys.argv) > 1 else "adaptive"
    sp = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    main(pol, sp)
