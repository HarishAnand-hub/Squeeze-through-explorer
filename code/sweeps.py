"""
Parameter sweeps that test the design conditions from Section II.
  A: gap width            (D3: single-file feasibility)
  B: hysteresis margin h  (D1: noise-robust switching, predicted chatter-free iff h > 2*eps_s)
  C: lookahead R_s        (D2: R_s >= v_ref * 3/(k*lambda2))
  D: team size N          (D2 scaling: lambda2 shrinks as N grows)
  E: many seeds, default config -> summary table

AI disclosure: written with assistance from Claude (Anthropic).
"""
import csv
from dataclasses import replace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from squeeze_core import Config, run

# palette slots (reference palette): blue, orange, aqua, violet
C_AD, C_SP, C_LN, C_V = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
SURF, GRID, AXIS, INK, INK2, MUTED = "#fcfcfb", "#e1e0d9", "#c3c2b7", "#0b0b0b", "#52514e", "#898781"
POLICIES = [("adaptive", C_AD), ("spread", C_SP), ("line", C_LN)]


def style(ax, xlabel, ylabel, title):
    ax.figure.set_facecolor(SURF); ax.set_facecolor(SURF)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")


def legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=8, **kw)
    for t in leg.get_texts():
        t.set_color(INK2)


def save_csv(name, rows):
    cols = [c for c in rows[0].keys()]
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)


def agg(rs, key, fn):
    return fn([r[key] for r in rs])


# ---------------------------------------------------------------- A: gap width
def sweep_gap():
    gaps = [0.5, 0.6, 0.8, 1.0, 1.6, 2.5, 3.5, 4.4, 5.0, 6.0]
    rows = []
    for g in gaps:
        cfg = Config(W_narrow=g)
        for p, _ in POLICIES:
            rs = [run(cfg, p, s) for s in range(3)]
            rows.append(dict(gap=g, policy=p,
                             min_clear=agg(rs, "min_clear", min),
                             wall_viol_steps=agg(rs, "wall_viol_steps", max),
                             coll_steps=agg(rs, "coll_steps", max),
                             n_sw=agg(rs, "n_sw", max)))
    save_csv("sweep_gap.csv", rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    for p, c in POLICIES:
        rr = [r for r in rows if r["policy"] == p]
        ax.plot([r["gap"] for r in rr], [r["min_clear"] for r in rr], "-o", color=c, lw=1.8, ms=5, label=p)
    ax.axhline(0, color=INK2, lw=1)
    ax.text(4.7, -0.3, "wall contact (clearance = 0)", color=INK2, fontsize=8)
    style(ax, "constriction width W_n [m]", "min wall clearance [m]", "A: gap-width sweep")
    legend(ax, loc="upper left")
    fig.tight_layout(); fig.savefig("sweep_gap.png"); plt.close(fig)
    return rows


# ------------------------------------------------------------ B: hysteresis
def sweep_hyst():
    hs = [0.0, 0.05, 0.1, 0.15, 0.19, 0.21, 0.3, 0.5, 1.0]
    base = Config()
    rows = []
    for h in hs:
        # worst-case corridor width for chatter: w = theta_dn + h/2
        cfg = replace(base, h=h, W_narrow=base.th_dn + h / 2)
        rs = [run(cfg, "adaptive", s) for s in range(20)]
        mean_sw = float(np.mean([r["n_sw"] for r in rs]))
        rows.append(dict(h=h, two_eps=2 * base.eps_s, mean_switches=mean_sw,
                         max_switches=max(r["n_sw"] for r in rs),
                         min_dwell=min((r["min_dwell"] for r in rs if not np.isnan(r["min_dwell"])), default=float("nan"))))
    save_csv("sweep_hyst.csv", rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    ax.plot([r["h"] for r in rows], [r["mean_switches"] for r in rows], "-o", color=C_AD, lw=1.8, ms=5, label="mean over 20 seeds")
    ax.plot([r["h"] for r in rows], [r["max_switches"] for r in rows], "--s", color=C_AD, lw=1.2, ms=5, mfc=SURF, label="max over 20 seeds")
    ax.axvline(2 * base.eps_s, color=INK2, lw=1, ls=":")
    ax.text(2 * base.eps_s + 0.01, ax.get_ylim()[1] * 0.85, "h = 2ε_s", color=INK2, fontsize=8)
    style(ax, "hysteresis margin h [m]", "# mode switches", "B: hysteresis sweep (corridor width at worst case)")
    legend(ax, loc="upper right")
    fig.tight_layout(); fig.savefig("sweep_hysteresis.png"); plt.close(fig)
    return rows


# ------------------------------------------------------------ C: lookahead
def sweep_look():
    looks = [0.5, 1.0, 2.0, 3.0, 3.9, 5.0, 6.0, 8.0]
    base = Config()
    rows = []
    for L in looks:
        cfg = replace(base, look=L)
        rs = [run(cfg, "adaptive", s) for s in range(3)]
        rows.append(dict(look=L, min_clear=agg(rs, "min_clear", min),
                         wall_viol_steps=agg(rs, "wall_viol_steps", max),
                         coll_steps=agg(rs, "coll_steps", max),
                         min_inter=agg(rs, "min_inter", min)))
    save_csv("sweep_look.csv", rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    ax.plot([r["look"] for r in rows], [r["min_clear"] for r in rows], "-o", color=C_AD, lw=1.8, ms=5)
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(base.look_D2, color=INK2, lw=1, ls=":")
    ax.text(base.look_D2 + 0.1, ax.get_ylim()[0] + 0.05, "v_ref·3/(kλ₂)", color=INK2, fontsize=8)
    style(ax, "lookahead R_s [m]", "min wall clearance [m]", "C: lookahead sweep (adaptive)")
    fig.tight_layout(); fig.savefig("sweep_lookahead.png"); plt.close(fig)
    return rows


# ------------------------------------------------------------------- D: N
def sweep_N():
    Ns = [3, 4, 5, 6, 7, 8]
    rows = []
    for N in Ns:
        b = Config(N=N)
        Wo = b.th_up + 3.0
        for label, look in (("fixed 5 m", 5.0), ("D2 rule", b.look_D2)):
            cfg = replace(b, W_open=Wo, xa=25.0, xb=29.0, T=110.0, look=look)
            rs = [run(cfg, "adaptive", s) for s in range(2)]
            rows.append(dict(N=N, lookahead=label, look_m=round(look, 2), lam2=round(b.lam2, 3),
                             min_clear=agg(rs, "min_clear", min),
                             wall_viol_steps=agg(rs, "wall_viol_steps", max),
                             coll_steps=agg(rs, "coll_steps", max),
                             min_inter=agg(rs, "min_inter", min)))
    save_csv("sweep_N.csv", rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    for label, c in (("D2 rule", C_AD), ("fixed 5 m", C_V)):
        rr = [r for r in rows if r["lookahead"] == label]
        ax.plot([r["N"] for r in rr], [r["min_clear"] for r in rr], "-o", color=c, lw=1.8, ms=5, label="lookahead = " + label)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(Ns)
    style(ax, "team size N", "min wall clearance [m]", "D: team-size sweep (adaptive)")
    legend(ax, loc="lower left")
    fig.tight_layout(); fig.savefig("sweep_N.png"); plt.close(fig)
    return rows


# ---------------------------------------------------------------- E: seeds
def sweep_seeds(n=30):
    cfg = Config()
    keys = ["wall_viol_steps", "min_clear", "min_inter", "max_nbr", "n_sw", "min_dwell", "t_clear", "swept_open", "peak_err"]
    rows = []
    for p, _ in POLICIES:
        rs = [run(cfg, p, s) for s in range(n)]
        row = dict(policy=p, seeds=n)
        for k in keys:
            vals = np.array([r[k] for r in rs], float)
            row[k + "_mean"] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
            row[k + "_std"] = float(np.nanstd(vals)) if not np.all(np.isnan(vals)) else float("nan")
        rows.append(row)
    save_csv("sweep_seeds.csv", rows)
    return rows


def show(title, rows, cols):
    print(f"\n== {title}")
    print(" | ".join(f"{c:>15s}" for c in cols))
    for r in rows:
        print(" | ".join(f"{(round(r[c], 3) if isinstance(r[c], float) else r[c])!s:>15s}" for c in cols))


if __name__ == "__main__":
    A = sweep_gap(); show("A gap width", A, ["gap", "policy", "min_clear", "wall_viol_steps", "coll_steps", "n_sw"])
    B = sweep_hyst(); show("B hysteresis (2*eps=0.2)", B, ["h", "mean_switches", "max_switches", "min_dwell"])
    C = sweep_look(); show("C lookahead (D2 predicts >= 3.93)", C, ["look", "min_clear", "wall_viol_steps", "min_inter"])
    D = sweep_N(); show("D team size", D, ["N", "lookahead", "look_m", "lam2", "min_clear", "wall_viol_steps", "coll_steps"])
    E = sweep_seeds()
    show("E seeds (mean)", E, ["policy", "wall_viol_steps_mean", "min_clear_mean", "min_inter_mean", "max_nbr_mean", "n_sw_mean", "swept_open_mean"])
    print("\nE std:", [(r["policy"], round(r["min_clear_std"], 4), round(r["n_sw_std"], 3)) for r in E])
