"""
Generate Robotarium-port results: summary table, metric plots, videos.
AI disclosure: written with assistance from Claude (Anthropic).
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Rectangle

from robotarium_port import run_robotarium, CFG, brief
from sweeps import style, legend, C_AD, C_SP, C_LN, SURF, INK, INK2, MUTED, AXIS

POL = [("adaptive", C_AD), ("spread", C_SP), ("line", C_LN)]
COLLISION_DIAMETER = 0.135   # Robotarium official limit between robot centers (ARobotarium.COLLISION_DIAMETER)


def metrics_plot(runs, fname="robotarium_metrics.png"):
    fig, ax = plt.subplots(4, 1, figsize=(7, 9.5), sharex=True, dpi=180)
    for p, c in POL:
        o = runs[p]
        ax[0].plot(o["t"], o["err"], color=c, lw=1.6, label=p)
        ax[1].plot(o["t"], o["clear"], color=c, lw=1.6, label=p)
        ax[2].plot(o["t"], o["mind"], color=c, lw=1.6, label=p)
    ax[1].axhline(0, color=INK2, lw=1); ax[2].axhline(COLLISION_DIAMETER, color=INK2, lw=1, ls="--")
    ax[2].text(0.5, COLLISION_DIAMETER + 0.004, "official collision limit 0.135 m", color=INK2, fontsize=7)
    o = runs["adaptive"]
    ax[3].step(o["t"], o["mode"], where="post", color=C_AD, lw=1.6, label="adaptive mode (1 = line)")
    style(ax[0], "", "formation error", "Robotarium port: adaptive vs fixed-formation baselines")
    style(ax[1], "", "min wall clearance [m]", "")
    style(ax[2], "", "min robot distance [m]", "")
    style(ax[3], "t [s]", "mode", "")
    legend(ax[0], loc="upper right"); legend(ax[3], loc="center right")
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)


def make_video(o, fname, title):
    fig, ax = plt.subplots(figsize=(9, 5.8), dpi=110)
    fig.set_facecolor(SURF); ax.set_facecolor(SURF)
    ax.set_xlim(-1.65, 1.65); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal")
    ax.add_patch(Rectangle((-1.6, -1.0), 3.2, 2.0, fill=False, ec=AXIS, lw=1.5))
    wn = CFG.W_narrow / 2
    for sgn in (1, -1):
        y0 = wn if sgn == 1 else -1.0
        ax.add_patch(Rectangle((CFG.xa, y0), CFG.xb - CFG.xa, 1.0 - wn, fc="#898781", ec="none"))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
    circ = [Circle((0, 0), CFG.r, fc=cols[i % 5], ec=INK, lw=0.6, zorder=3) for i in range(CFG.N)]
    for c in circ:
        ax.add_patch(c)
    txt = ax.text(-1.58, 0.93, "", color=INK, fontsize=10, va="top")
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    idx = np.arange(0, len(o["t"]), 3)

    def upd(f):
        n = idx[f]
        for i, c in enumerate(circ):
            c.center = (o["P"][n, i, 0], o["P"][n, i, 1])
        txt.set_text(f"t = {o['t'][n]:5.1f} s   mode = {'line' if o['mode'][n] else 'spread'}")
        return circ + [txt]

    FuncAnimation(fig, upd, frames=len(idx), blit=True).save(fname, fps=30)
    plt.close(fig)


if __name__ == "__main__":
    runs = {p: run_robotarium(p) for p, _ in POL}
    rows = []
    for p, _ in POL:
        b = brief(runs[p]); b["sim_errors"] = str(b["sim_errors"]); b["sw_times"] = str(b["sw_times"])
        rows.append(b); print(b)
    with open("robotarium_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    metrics_plot(runs)
    make_video(runs["adaptive"], "robotarium_adaptive.mp4", "Robotarium 2D port: adaptive squeeze-through")
    make_video(runs["spread"], "robotarium_spread_baseline.mp4", "Robotarium 2D port: always-spread baseline (walls are virtual)")
    np.savez("robotarium_adaptive_poses.npz", t=runs["adaptive"]["t"], P=runs["adaptive"]["P"], mode=runs["adaptive"]["mode"])
    print("done")
