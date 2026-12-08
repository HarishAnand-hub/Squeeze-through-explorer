"""
Robotarium 2D port of the Squeeze-Through Explorer.

Same model/controller as squeeze_core.py; only the plant changes:
  - robots are Robotarium unicycles (GRITSBot-like), driven through the standard
    single-integrator -> unicycle mapping (projection point 0.05 m ahead of axle)
  - Robotarium single-integrator barrier certificate (inter-robot + arena boundary)
  - scenario rescaled to the 3.2 m x 2.0 m arena; corridor walls are VIRTUAL
    (not enforced; we measure clearance, as in the main sim)

Simulator: https://github.com/robotarium/robotarium_python_simulator (v2.1.0)

AI disclosure: written with assistance from Claude (Anthropic).
"""
import sys
from dataclasses import replace

import numpy as np

import rps.robotarium as robotarium
from rps.utilities.transformations import create_si_to_uni_mapping
from rps.utilities.barrier_certificates import create_si_barrier_certificate_with_boundary

from squeeze_core import Config, laplacian, offsets, swept_width, half_width

# ---- rescaled scenario ------------------------------------------------------
_base = Config(N=5, r=0.055, k=0.38, v_ref=0.05, s=0.20, d=0.17,
               eps_s=0.03, h=0.08, W_open=2.0, W_narrow=0.4,
               xa=0.0, xb=0.4, dt=0.033, T=90.0)
# lookahead: swept 0.6-1.6 m in Robotarium (safe from 1.2 m). Refined design rule
# D2* = v_ref*3/(k*lam2) + (N-1)*d/2 = 1.37 m is sufficient; 1.25 m is used so the
# team keeps a spread phase before the constriction.
_base = replace(_base, v_ref=0.03, T=130.0)   # slower: the 3 m arena must fit lookahead + gap + line + re-expansion
# refined rule D2* (sufficient): look >= v_ref*3/(k*lam2) + (N-1)*d/2  -> 0.96 m here
CFG = replace(_base, look=_base.v_ref * 3 / (_base.k * _base.lam2) + (_base.N - 1) * _base.d / 2)
X0 = -1.5                                     # start x of formation centroid [m]
X0_LINE = -1.1                                # line formation is 0.68 m long: start further in
X_END = 1.40                                  # stop when the front SI point reaches this x [m]
                                              # (boundary barrier stalls robots near x = 1.45)


def run_robotarium(policy, cfg=CFG, seed=0, x0=None):
    assert policy in ("adaptive", "spread", "line")
    if x0 is None:
        x0 = X0_LINE if policy == "line" else X0
    rng = np.random.default_rng(seed)
    N = cfg.N
    Lap = laplacian(N)
    D = offsets(cfg)
    mode = 1 if policy == "line" else 0

    ic = np.zeros((3, N))
    ic[:2, :] = (D[mode] + np.array([x0, 0.0])).T
    r = robotarium.Robotarium(number_of_robots=N, show_figure=False, initial_conditions=ic,
                              sim_in_real_time=False, skip_initialization=True)
    si_to_uni, uni_to_si = create_si_to_uni_mapping()
    barrier = create_si_barrier_certificate_with_boundary(
        safety_radius=0.15, boundary_points=np.array([-1.55, 1.55, -0.95, 0.95]))

    max_steps = int(round(cfg.T / r.TIME_STEP))
    vref = np.array([cfg.v_ref, 0.0])
    P = np.zeros((max_steps, N, 3)); XI = np.zeros((max_steps, N, 2))
    modes = np.zeros(max_steps, int); what = np.zeros(max_steps); sw = []
    steps = max_steps

    for n in range(max_steps):
        t = n * r.TIME_STEP
        poses = r.get_poses()
        xi = uni_to_si(poses)                   # 2 x N single-integrator states
        xs = xi[0]
        lo = xs.min() - cfg.r
        hi = xs.max() + cfg.look
        w_hat = swept_width(cfg, lo, hi) + rng.uniform(-cfg.eps_s, cfg.eps_s)
        if policy == "adaptive":
            if mode == 0 and w_hat <= cfg.th_dn:
                mode = 1; sw.append(t)
            elif mode == 1 and w_hat >= cfg.th_up:
                mode = 0; sw.append(t)
        z = xi.T - D[mode]
        u = -cfg.k * (Lap @ z) + vref           # N x 2
        dxi = barrier(u.T.copy(), xi)
        dxu = si_to_uni(dxi, poses)
        r.set_velocities(np.arange(N), dxu)
        r.step()
        P[n] = poses.T; XI[n] = xi.T; modes[n] = mode; what[n] = w_hat
        final_mode = 1 if policy == "line" else 0
        if xs.max() >= X_END and mode == final_mode:   # stop before leaving the arena
            steps = n + 1
            break

    P, XI, modes, what = P[:steps], XI[:steps], modes[:steps], what[:steps]
    t_arr = np.arange(steps) * r.TIME_STEP
    xy = P[:, :, :2]
    half = half_width(cfg, xy[:, :, 0])
    clear = half - np.abs(xy[:, :, 1]) - cfg.r          # steps x N
    diff = xy[:, :, None, :] - xy[:, None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1)); idx = np.arange(N); dist[:, idx, idx] = np.inf
    z_all = XI - np.stack([D[m] for m in modes])         # steps x N x 2
    zt = z_all - z_all.mean(1, keepdims=True)
    err = np.linalg.norm(zt.reshape(steps, -1), axis=1)
    xmin = xy[:, :, 0].min(1)
    cleared = (xmin - cfg.r) > cfg.xb
    out = dict(
        policy=policy,
        wall_viol_steps=int((clear.min(1) < -1e-9).sum()),
        min_clear=float(clear.min()),
        min_inter=float(dist.min()),
        n_sw=len(sw), sw_times=[round(s, 2) for s in sw],
        t_clear=float(t_arr[np.argmax(cleared)]) if cleared.any() else float("nan"),
        max_abs_x=float(np.abs(xy[:, :, 0]).max()), max_abs_y=float(np.abs(xy[:, :, 1]).max()),
        sim_errors=dict(r._errors),
    )
    out.update(t=t_arr, P=P, XI=XI, mode=modes, err=err, clear=clear.min(1), mind=dist.min((1, 2)), w_hat=what)
    return out


def brief(o):
    return {k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in o.items() if k not in ("t", "P", "XI", "mode", "err", "clear", "mind", "w_hat")}


if __name__ == "__main__":
    print(f"cfg: look={CFG.look:.2f} m, th_dn={CFG.th_dn:.2f}, th_up={CFG.th_up:.2f}, lam2={CFG.lam2:.3f}")
    for p in ("adaptive", "spread", "line"):
        print(brief(run_robotarium(p)))
