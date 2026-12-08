"""
Stress tests / Monte Carlo for the Squeeze-Through Explorer (Section IV, extra realism).
Adds to the ideal model of squeeze_core.py:
  - random initial position error          (sigma_ic)
  - process noise on the motion            (sigma_w, Wiener increment)
  - delayed width measurement              (tau_d seconds)
  - speed saturation per robot             (u_max)
  - random constriction location and width
Success = no wall violation AND no robot-robot collision.

AI disclosure: written with assistance from Claude (Anthropic).
"""
import csv
from dataclasses import dataclass, replace
import numpy as np
from squeeze_core import Config, laplacian, offsets


@dataclass(frozen=True)
class Stress:
    sigma_ic: float = 0.05   # m, std of initial position error
    sigma_w: float = 0.03    # m/sqrt(s), process noise
    tau_d: float = 1.0       # s, measurement delay
    u_max: float = 1.5       # m/s, per-robot speed limit
    Wn_lo: float = 0.9       # m, random gap range
    Wn_hi: float = 1.6
    xa_lo: float = 12.0      # m, random constriction start range
    xa_hi: float = 16.0
    k_c: float = 0.0         # 1/s, centerline anchoring gain on y (0 = pure consensus model)


def run_stress(cfg, policy, st, seed):
    rng = np.random.default_rng(seed)
    cfg = replace(cfg, W_narrow=rng.uniform(st.Wn_lo, st.Wn_hi))
    xa = rng.uniform(st.xa_lo, st.xa_hi)
    cfg = replace(cfg, xa=xa, xb=xa + 4.0)
    N = cfg.N; Lap = laplacian(N); D = offsets(cfg)
    mode = 1 if policy == "line" else 0
    X = D[mode] + rng.normal(0, st.sigma_ic, (N, 2))
    vref = np.array([cfg.v_ref, 0.0])
    steps = int(round(cfg.T / cfg.dt)); lag = int(round(st.tau_d / cfg.dt))
    hist = []
    wall = coll = 0; min_clear = np.inf; min_inter = np.inf; nsw = 0; swept_sum = 0.0; swept_n = 0
    half_n = cfg.W_narrow / 2
    for n in range(steps):
        hist.append(X[:, 0].copy())
        xd = hist[max(0, n - lag)]
        lo, hi = xd.min() - cfg.r, xd.max() + cfg.look
        narrow = (hi >= cfg.xa) and (lo <= cfg.xb)
        w_true = cfg.W_narrow if narrow else cfg.W_open
        w_hat = w_true + rng.uniform(-cfg.eps_s, cfg.eps_s)
        if policy == "adaptive":
            if mode == 0 and w_hat <= cfg.th_dn: mode = 1; nsw += 1
            elif mode == 1 and w_hat >= cfg.th_up: mode = 0; nsw += 1
        z = X - D[mode]
        U = -cfg.k * (Lap @ z) + vref
        U[:, 1] -= st.k_c * z[:, 1]
        sp = np.linalg.norm(U, axis=1, keepdims=True)
        U = U * np.minimum(1.0, st.u_max / np.maximum(sp, 1e-12))
        X = X + cfg.dt * U + np.sqrt(cfg.dt) * st.sigma_w * rng.normal(size=(N, 2))
        xs = X[:, 0]
        inside = (xs + cfg.r >= cfg.xa) & (xs - cfg.r <= cfg.xb)
        hw = np.where(inside, cfg.W_narrow, cfg.W_open) / 2
        c = (hw - np.abs(X[:, 1]) - cfg.r)
        min_clear = min(min_clear, c.min()); wall += int(c.min() < -1e-9)
        diff = X[:, None, :] - X[None, :, :]; dist = np.sqrt((diff ** 2).sum(-1)); np.fill_diagonal(dist, np.inf)
        min_inter = min(min_inter, dist.min()); coll += int(dist.min() < 2 * cfg.r - 1e-9)
        if (xs.max() + cfg.look) < cfg.xa:
            swept_sum += X[:, 1].max() - X[:, 1].min() + 2 * cfg.r; swept_n += 1
    return dict(success=int(wall == 0 and coll == 0), wall_steps=wall, coll_steps=coll, min_clear=min_clear,
                min_inter=min_inter, n_sw=nsw, swept=swept_sum / max(swept_n, 1), Wn=cfg.W_narrow)


def mc(cfg, st, n=200, policies=("adaptive", "spread", "line")):
    out = {}
    for p in policies:
        rs = [run_stress(cfg, p, st, 1000 + i) for i in range(n)]
        out[p] = rs
    return out


def summarize(rs):
    a = lambda k: np.array([r[k] for r in rs], float)
    return dict(success=a("success").mean(), wall_ok=(a("wall_steps") == 0).mean(), coll_ok=(a("coll_steps") == 0).mean(), clear_mean=a("min_clear").mean(), clear_std=a("min_clear").std(),
                clear_p5=np.percentile(a("min_clear"), 5), inter_min=a("min_inter").min(),
                swept=a("swept").mean(), n_sw_mean=a("n_sw").mean())


def _job(args):
    cfg, p, st, seed = args
    return run_stress(cfg, p, st, seed)


def pmc(pool, cfg, p, st, n, base):
    return pool.map(_job, [(cfg, p, st, base + i) for i in range(n)])


if __name__ == "__main__":
    from multiprocessing import Pool
    cfg = Config(); N_RUN = 200
    st0 = Stress(k_c=0.0); st1 = Stress(k_c=0.1)
    rows = []
    with Pool() as pool:
        for name, p, st in (("adaptive, k_c=0", "adaptive", st0), ("adaptive, k_c=0.1", "adaptive", st1),
                            ("spread, k_c=0.1", "spread", st1), ("line, k_c=0", "line", st0), ("line, k_c=0.1", "line", st1)):
            rs = pmc(pool, cfg, p, st, N_RUN, 1000)
            sm = summarize(rs); sm["policy"] = name; rows.append(sm)
            print(name, {k: round(float(v), 3) for k, v in sm.items() if k != "policy"}, flush=True)
            if name == "adaptive, k_c=0.1":
                np.save("stress_mc_adaptive_clear.npy", np.array([r["min_clear"] for r in rs]))
                np.save("stress_mc_adaptive_Wn.npy", np.array([r["Wn"] for r in rs]))
                np.save("stress_mc_adaptive_ok.npy", np.array([r["success"] for r in rs]))
            if name == "adaptive, k_c=0":
                np.save("stress_mc_adaptive0_clear.npy", np.array([r["min_clear"] for r in rs]))
                np.save("stress_mc_adaptive0_Wn.npy", np.array([r["Wn"] for r in rs]))
        with open("stress_mc.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

        rowsd = []
        for tau in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
            sm = summarize(pmc(pool, cfg, "adaptive", replace(st1, tau_d=tau), 100, 2000))
            rowsd.append(dict(tau_d=tau, eff_look=cfg.look - cfg.v_ref * tau, success=sm["success"], wall_ok=sm["wall_ok"], coll_ok=sm["coll_ok"], clear_mean=sm["clear_mean"], clear_p5=sm["clear_p5"]))
            print("delay", {k: round(float(v), 3) for k, v in rowsd[-1].items()}, flush=True)
        with open("stress_delay.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rowsd[0].keys())); w.writeheader(); w.writerows(rowsd)

        rowsn = []
        for sw in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3):
            for kc in (0.0, 0.1):
                sm = summarize(pmc(pool, cfg, "adaptive", replace(st1, sigma_w=sw, k_c=kc), 100, 3000))
                rowsn.append(dict(sigma_w=sw, k_c=kc, success=sm["success"], clear_mean=sm["clear_mean"], clear_p5=sm["clear_p5"], inter_min=sm["inter_min"], wall_ok=sm["wall_ok"], coll_ok=sm["coll_ok"]))
                print("noise", {k: round(float(v), 3) for k, v in rowsn[-1].items()}, flush=True)
        with open("stress_noise.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rowsn[0].keys())); w.writeheader(); w.writerows(rowsn)
