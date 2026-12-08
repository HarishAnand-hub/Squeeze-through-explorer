"""Better simulation figures. AI-assisted (Claude, Anthropic)."""
import numpy as np, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from squeeze_core import Config, run

BLUE, ORANGE, GREEN, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
SURF, GRID, INK, INK2, WALL = "#fcfcfb", "#e1e0d9", "#0b0b0b", "#52514e", "#8a8984"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.facecolor": SURF, "figure.facecolor": "white"})
c = Config()

# ---------------------------------------------------------------- Fig A: trajectories + snapshots
def corridor(ax, x0, x1):
    H = c.W_open / 2; hn = c.W_narrow / 2
    ax.add_patch(Rectangle((x0, H), x1 - x0, 1.2, fc=WALL, ec="none"))
    ax.add_patch(Rectangle((x0, -H - 1.2), x1 - x0, 1.2, fc=WALL, ec="none"))
    for s in (1, -1):
        ax.add_patch(Rectangle((c.xa, hn if s > 0 else -H), c.xb - c.xa, H - hn, fc=WALL, ec="none"))
    ax.set_xlim(x0, x1); ax.set_ylim(-H - 1.2, H + 1.2); ax.set_aspect("equal")
    ax.set_yticks([]); ax.set_xlabel("x [m]")
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)

def panel(ax, policy, times, title):
    m = run(c, policy, 0, True); X = m["X"]; t = m["t"]; mode = m["mode"]
    corridor(ax, -3, 27)
    for i in range(c.N):
        ax.plot(X[:, i, 0], X[:, i, 1], color="#9aa0a6", lw=0.7, zorder=2)
    Hn = c.W_narrow / 2
    for k, tt in enumerate(times):
        n = int(round(tt / c.dt)); P = X[n]; a = 0.35 + 0.65 * k / max(len(times) - 1, 1)
        md = mode[n]
        col = GREEN if md == 1 else BLUE
        order = np.argsort(P[:, 0]) if md == 1 else np.argsort(P[:, 1])
        ax.plot(P[order, 0], P[order, 1], color=col, lw=0.8, alpha=a, zorder=3)
        for i in range(c.N):
            inside = (P[i, 0] + c.r >= c.xa) and (P[i, 0] - c.r <= c.xb)
            hw = (c.W_narrow if inside else c.W_open) / 2
            bad = abs(P[i, 1]) + c.r > hw + 1e-9
            ax.add_patch(Circle(P[i], c.r, fc=ORANGE if bad else col, ec="k", lw=0.5, alpha=a, zorder=4))
        ax.text(P[:, 0].mean(), -4.6, f"t={tt:g}s", ha="center", va="center", fontsize=7, color="white")
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8)
    ax.text(16.0, 2.4, "constriction", ha="center", va="center", fontsize=8, color="white")
    return m

fig, axs = plt.subplots(2, 1, figsize=(9, 6.2), dpi=200)
panel(axs[0], "adaptive", [0, 12, 18, 21, 27, 33, 39.6, 46], "(a) Adaptive: spread (blue) → single file (green) → spread; gray = trajectories")
panel(axs[1], "spread", [0, 12, 22, 28, 32, 36, 44, 52], "(b) Fixed spread baseline: robots inside the walls shown in orange")
fig.tight_layout(); fig.savefig("fig_traj_sim.png"); plt.close(fig)

# ---------------------------------------------------------------- Fig B: x-t space-time + width estimate
m = run(c, "adaptive", 0, True)
fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.4), dpi=200, sharex=True, gridspec_kw={"height_ratios": [1.5, 1, 1]})
ax = axs[0]
t = m["t"]
for i in range(c.N): ax.plot(t, m["X"][:, i, 0], lw=1.2, color=BLUE, alpha=0.8)
ax.axhspan(c.xa, c.xb, color=WALL, alpha=0.35)
ax.text(2, (c.xa + c.xb) / 2, "constriction [x_a, x_b]", fontsize=8, va="center", color=INK2)
ax.set_ylabel("robot x [m]")
ax.set_title("Space-time view, detection signal and formation error (adaptive run)", loc="left", fontsize=10)
ax = axs[1]
ax.plot(t, m["w_hat"], color=VIOLET, lw=0.6, label="measured $\\hat w$ (noisy)")
ax.axhline(c.th_dn, color=ORANGE, ls="--", lw=1, label="$\\theta_{dn}$ = 4.5")
ax.axhline(c.th_up, color=GREEN, ls="--", lw=1, label="$\\theta_{up}$ = 5.0")
ax.set_ylabel("width [m]"); ax.legend(fontsize=7, loc="center right", frameon=False)
ax = axs[2]
ax.plot(t, m["err"], color=BLUE, lw=1.4)
ax.axvline(m["sw_times"][0], color=INK2, lw=0.8, ls=":"); ax.axvline(m["sw_times"][1], color=INK2, lw=0.8, ls=":")
ax.text(m["sw_times"][0] + 0.8, 3.4, "S→L at 18.0 s", fontsize=7.5, color=INK2)
ax.text(m["sw_times"][1] + 0.8, 3.4, "L→S at 39.6 s", fontsize=7.5, color=INK2)
tt = np.linspace(0, 20, 200)
ax.plot(m["sw_times"][0] + tt, 4.0497 * np.exp(-c.k * c.lam2 * tt), "--", color=ORANGE, lw=1, label="bound $D e^{-k\\lambda_2 t}$")
ax.set_ylabel("formation error"); ax.set_xlabel("t [s]"); ax.legend(fontsize=7, frameon=False, loc="upper right")
for a in axs: a.grid(color=GRID, lw=0.6)
fig.tight_layout(); fig.savefig("fig_spacetime.png"); plt.close(fig)

# ---------------------------------------------------------------- Fig C: Monte Carlo + stress sweeps
def readcsv(f): return list(csv.DictReader(open(f)))
cl1 = np.load("stress_mc_adaptive_clear.npy"); wn1 = np.load("stress_mc_adaptive_Wn.npy")
cl0 = np.load("stress_mc_adaptive0_clear.npy"); wn0 = np.load("stress_mc_adaptive0_Wn.npy")
noise = readcsv("stress_noise.csv"); delay = readcsv("stress_delay.csv")
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5), dpi=200)
ax = axs[0]
ax.scatter(wn0, cl0, s=9, color=ORANGE, alpha=0.7, label="pure consensus ($k_c$=0)")
ax.scatter(wn1, cl1, s=9, color=BLUE, alpha=0.7, label="+ centerline anchor ($k_c$=0.1)")
ax.axhline(0, color=INK, lw=1)
xx = np.linspace(0.9, 1.6, 50); ax.plot(xx, (xx - 0.4) / 2, color=GREEN, lw=1, ls="--", label="ideal limit $(W_n-2r)/2$")
ax.set_xlabel("random gap $W_n$ [m]"); ax.set_ylabel("min wall clearance [m]"); ax.set_title("A. 200 random runs", loc="left", fontsize=9.5)
ax.legend(fontsize=6.5, frameon=False, loc="upper left")
ax = axs[1]
for kc, col, lab in ((0.0, ORANGE, "$k_c$=0"), (0.1, BLUE, "$k_c$=0.1")):
    rows = [r for r in noise if float(r["k_c"]) == kc]
    xs = [float(r["sigma_w"]) for r in rows]
    ax.plot(xs, [float(r["wall_ok"]) for r in rows], "-o", color=col, lw=1.5, ms=4, label=f"no wall hit, {lab}")
    ax.plot(xs, [float(r["coll_ok"]) for r in rows], "--s", color=col, lw=1, ms=4, mfc="white", label=f"no collision, {lab}")
ax.set_xlabel("process noise $\\sigma_w$ [m/$\\sqrt{s}$]"); ax.set_ylabel("fraction of runs OK"); ax.set_title("B. Disturbance sweep (100 runs/pt)", loc="left", fontsize=9.5)
ax.legend(fontsize=6.3, frameon=False, loc="lower left")
ax = axs[2]
xs = [float(r["tau_d"]) for r in delay]
ax.plot(xs, [float(r["wall_ok"]) for r in delay], "-o", color=BLUE, lw=1.5, ms=4)
ax.set_xlabel("measurement delay $\\tau_d$ [s]"); ax.set_ylabel("fraction without wall hit"); ax.set_title("C. Delay sweep", loc="left", fontsize=9.5, pad=30)
ax2 = ax.twiny(); ax2.set_xlim(ax.get_xlim()); ax2.set_xticks(xs); ax2.set_xticklabels([f"{float(r['eff_look']):.1f}" for r in delay], fontsize=7)
ax2.set_xlabel("effective look-ahead $R_s - v\\tau_d$ [m]", fontsize=8)
for a in axs: a.grid(color=GRID, lw=0.6)
fig.tight_layout(); fig.savefig("fig_montecarlo.png"); plt.close(fig)

# ---------------------------------------------------------------- Fig D: Robotarium filmstrip
d = np.load("robotarium_adaptive_poses.npz"); T, P, M = d["t"], d["P"], d["mode"]
r_rb = 0.055; HW = 1.0; xa_r, xb_r, Wn_r = 0.0, 0.4, 0.4
times = [0, 14, 20, 40, 62, 76, 80, float(T[-1]) - 1]
times = [0, 12, 20, 38, 58, 75.5, 80, 90]
fig, axs = plt.subplots(2, 4, figsize=(11, 4.4), dpi=200)
for ax, tt in zip(axs.flat, times):
    n = int(np.argmin(abs(T - tt)))
    for s in (1, -1):
        ax.add_patch(Rectangle((xa_r, Wn_r / 2 if s > 0 else -HW), xb_r - xa_r, HW - Wn_r / 2, fc=WALL, ec="none"))
    ax.add_patch(Rectangle((-1.6, -HW), 3.2, 2 * HW, fc="none", ec="#c3c2b7", lw=1))
    for i in range(5): ax.plot(P[:n + 1, i, 0], P[:n + 1, i, 1], color="#9aa0a6", lw=0.6)
    col = GREEN if M[n] == 1 else BLUE
    for i in range(5): ax.add_patch(Circle(P[n, i, :2], r_rb, fc=col, ec="k", lw=0.5, zorder=4))
    ax.set_xlim(-1.62, 1.62); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"t = {T[n]:.0f} s, mode {'L (line)' if M[n] == 1 else 'S (spread)'}", fontsize=8.5, loc="left")
    for sp in ax.spines.values(): sp.set_visible(False)
fig.suptitle("Robotarium port, adaptive run: spread → line before the gap → spread after", fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig("fig_robotarium_strip.png"); plt.close(fig)
print("figs ok")
