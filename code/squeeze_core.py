"""
Core simulation for the Squeeze-Through Explorer (MAE 598 final project).

Model (Section II):
  - N planar single integrators  p_i' = u_i, body radius r
  - fixed undirected path communication graph, Laplacian L
  - two formation modes: S (spread, across corridor) and L (single file)
  - u_i = -k * sum_{j in N_i} [(p_i - p_j) - (d_i - d_j)] + v_ref e_x
        = -k (L z)_i + v_ref e_x,   z = p - delta^sigma
  - mode switch with hysteresis on a noisy swept-width measurement

AI disclosure: written with assistance from Claude (Anthropic).
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Config:
    N: int = 5
    r: float = 0.2          # robot body radius [m]
    k: float = 1.0          # consensus gain [1/s]
    v_ref: float = 0.5      # reference speed along +x [m/s]
    s: float = 1.0          # spacing in spread mode [m]
    d: float = 0.8          # spacing in line mode [m] (> 2r)
    eps_s: float = 0.10     # bound on width-sensing error [m]
    h: float = 0.5          # hysteresis margin [m]
    look: float = 5.0       # sensing lookahead [m]
    dt: float = 0.02        # Euler step [s]
    T: float = 75.0         # sim length [s]
    W_open: float = 8.0     # open corridor width [m]
    W_narrow: float = 1.6   # constriction width [m]
    xa: float = 14.0        # constriction start [m]
    xb: float = 18.0        # constriction end [m]

    @property
    def W_S(self):          # center-to-center width of spread formation
        return (self.N - 1) * self.s

    @property
    def th_dn(self):        # S -> L threshold
        return self.W_S + 2 * self.r + self.eps_s

    @property
    def th_up(self):        # L -> S threshold
        return self.th_dn + self.h

    @property
    def lam2(self):         # algebraic connectivity of the path graph
        return 2 * (1 - np.cos(np.pi / self.N))

    @property
    def look_D2(self):      # design condition D2: v_ref * 3 / (k * lambda2)
        return self.v_ref * 3.0 / (self.k * self.lam2)


def laplacian(N):
    A = np.zeros((N, N))
    idx = np.arange(N - 1)
    A[idx, idx + 1] = 1
    A[idx + 1, idx] = 1
    return np.diag(A.sum(1)) - A


def offsets(cfg):
    c = np.arange(1, cfg.N + 1) - (cfg.N + 1) / 2
    dS = np.stack([np.zeros(cfg.N), c * cfg.s], axis=1)
    dL = np.stack([-c * cfg.d, np.zeros(cfg.N)], axis=1)
    return dS, dL


def swept_width(cfg, lo, hi):
    """true min corridor width over x in [lo, hi]"""
    if hi >= cfg.xa and lo <= cfg.xb:
        return min(cfg.W_narrow, cfg.W_open)
    return cfg.W_open


def half_width(cfg, x):
    """effective corridor half-width for robot bodies centered at x (body extent x +/- r)"""
    inside = (x + cfg.r >= cfg.xa) & (x - cfg.r <= cfg.xb)
    return np.where(inside, min(cfg.W_narrow, cfg.W_open), cfg.W_open) / 2


def run(cfg, policy, seed=0, record=False):
    """policy: 'adaptive' | 'spread' | 'line'. Returns dict of metrics (+ arrays if record)."""
    assert policy in ("adaptive", "spread", "line")
    rng = np.random.default_rng(seed)
    N = cfg.N
    Lap = laplacian(N)
    D = offsets(cfg)
    mode = 1 if policy == "line" else 0            # 0 = S, 1 = L
    X = D[mode].copy()
    vref = np.array([cfg.v_ref, 0.0])
    steps = int(round(cfg.T / cfg.dt))
    idx = np.arange(N)

    err = np.zeros(steps); mind = np.zeros(steps); nbr = np.zeros(steps)
    clear = np.zeros(steps); swept = np.zeros(steps); xmin = np.zeros(steps)
    openmask = np.zeros(steps, bool); modes = np.zeros(steps, int); what = np.zeros(steps)
    Xlog = np.zeros((steps, N, 2)) if record else None
    sw = []

    for n in range(steps):
        t = n * cfg.dt
        xs = X[:, 0]
        lo = xs.min() - cfg.r
        hi = xs.max() + cfg.look
        w_hat = swept_width(cfg, lo, hi) + rng.uniform(-cfg.eps_s, cfg.eps_s)
        if policy == "adaptive":
            if mode == 0 and w_hat <= cfg.th_dn:
                mode = 1; sw.append(t)
            elif mode == 1 and w_hat >= cfg.th_up:
                mode = 0; sw.append(t)
        delta = D[mode]
        z = X - delta

        zt = z - z.mean(0)
        err[n] = np.linalg.norm(zt)
        diff = X[:, None, :] - X[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        dist[idx, idx] = np.inf
        mind[n] = dist.min()
        nbr[n] = np.linalg.norm(X[1:] - X[:-1], axis=1).max()
        clear[n] = (half_width(cfg, xs) - np.abs(X[:, 1]) - cfg.r).min()
        swept[n] = X[:, 1].max() - X[:, 1].min() + 2 * cfg.r
        xmin[n] = xs.min()
        openmask[n] = (xs.max() + cfg.look) < cfg.xa
        modes[n] = mode; what[n] = w_hat
        if record:
            Xlog[n] = X

        U = -cfg.k * (Lap @ z) + vref
        X = X + cfg.dt * U

    t_arr = np.arange(steps) * cfg.dt
    cleared = (xmin - cfg.r) > cfg.xb
    out = dict(
        policy=policy,
        wall_viol_steps=int((clear < -1e-9).sum()),
        min_clear=float(clear.min()),
        coll_steps=int((mind < 2 * cfg.r - 1e-9).sum()),
        min_inter=float(mind.min()),
        max_nbr=float(nbr.max()),
        n_sw=len(sw),
        min_dwell=float(np.diff(sw).min()) if len(sw) >= 2 else float("nan"),
        t_clear=float(t_arr[np.argmax(cleared)]) if cleared.any() else float("nan"),
        swept_open=float(swept[openmask].mean()) if openmask.any() else float("nan"),
        peak_err=float(err.max()),
        final_err=float(err[-1]),
        sw_times=sw,
    )
    if record:
        out.update(t=t_arr, X=Xlog, mode=modes, err=err, mind=mind, clear=clear, w_hat=what)
    return out


if __name__ == "__main__":
    import time
    cfg = Config()
    print(f"lam2={cfg.lam2:.3f}  th_dn={cfg.th_dn:.2f}  th_up={cfg.th_up:.2f}  look_D2={cfg.look_D2:.2f} m")
    for p in ("adaptive", "spread", "line"):
        t0 = time.time()
        r = run(cfg, p)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, f"[{time.time()-t0:.2f}s]")
