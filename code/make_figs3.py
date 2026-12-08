"""Architecture, 3D snapshot and results-summary figures. AI-assisted (Claude, Anthropic)."""
import numpy as np, subprocess, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from robotarium_port import CFG, run_robotarium
BLUE, ORG, GRY, RED, GRN, INK = "#2b7bd9", "#d9822b", "#8a8f98", "#c8312b", "#2a9d5c", "#222222"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

# ---------- A: architecture ----------
fig, ax = plt.subplots(figsize=(7.6, 4.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis("off")
def box(x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w/2, y + h - 1.8, title, ha="center", va="top", fontsize=8.2, fontweight="bold", color=INK)
    ax.text(x + w/2, y + h - 6.0, body, ha="center", va="top", fontsize=6.9, color=INK, linespacing=1.4)
def arr(x0, y0, x1, y1, txt=None, tx=0, ty=1.4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.3, color="#444"))
    if txt: ax.text((x0+x1)/2 + tx, (y0+y1)/2 + ty, txt, ha="center", fontsize=7.2, color="#444", style="italic")
ax.text(1, 57, "Supervisor (analysis model, Sec. III)", fontsize=8.5, fontweight="bold", color=BLUE)
box(1, 33, 22, 20, "Corridor", "walls y = ±w(x)/2\nconstriction W_n on\n[x_a, x_b] (virtual)", "#eef3fb", BLUE)
box(28, 33, 22, 20, "Width sensor", "ŵ = min w over\n[x_min − r, x_max + R_s]\n+ η,  |η| ≤ ε_s", "#eef3fb", BLUE)
box(55, 33, 22, 20, "Mode supervisor", "S→L if ŵ ≤ θ_dn\nL→S if ŵ ≥ θ_up\nθ_dn = W_S + 2r + ε_s\nθ_up = θ_dn + h", "#fdf3e8", ORG)
box(81, 33, 18, 20, "Offsets δ^σ", "S: (0, c_i s)\nL: (−c_i d, 0)\nEq. (2)", "#fdf3e8", ORG)
arr(23.4, 43, 27.6, 43); arr(50.4, 43, 54.6, 43, "ŵ", ty=1.8); arr(77.4, 43, 80.6, 43, "σ", ty=1.8)
ax.text(1, 28.5, "Team (Sec. IV)", fontsize=8.5, fontweight="bold", color=GRN)
box(70, 5, 29, 20, "Consensus controller", "u_i = −k Σ_j[(p_i−p_j)−(δ_i−δ_j)]\n+ v_ref e_x   Eq. (3)\npath graph, λ₂ = 2(1−cos(π/N))\nanchor k_c (optional, Eq. 6c)", "#eef8f2", GRN)
box(36, 5, 29, 20, "Robotarium layer", "barrier certificate (0.15 m)\n→ single-integrator-to-\nunicycle map\n→ GRITSBot dynamics", "#eef8f2", GRN)
box(1, 5, 30, 20, "Team state", "N = 5 robots, poses p_i\nformation error z̃\nclearance to the walls", "#f3f3f5", GRY)
arr(90, 32.6, 90, 25.5, "δ^σ", tx=3.5, ty=-0.5)
arr(69.6, 15, 65.4, 15, "u", ty=1.4); arr(35.6, 15, 31.4, 15, "poses", ty=1.4)
arr(24, 25.6, 33, 32.6, "p_i", tx=-3, ty=0.5)
ax.text(50, 1.3, "Guarantees: Prop. 1 exponential convergence  |  Prop. 2 bounded jump D  |  Prop. 3 noise-independent switching  |  Prop. 4 lateral bound",
        ha="center", fontsize=6.6, color="#444")
fig.savefig("fig_architecture.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------- B: 3D snapshots from the videos ----------
def frame(video, t_sim, speed=6, dt=0.033):
    tv = t_sim / (speed * dt * 30)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{tv:.3f}", "-i", video, "-frames:v", "1", "_f.png"], check=True)
    im = Image.open("_f.png").convert("RGB"); return im.crop((30, 150, 845, 670))
os = run_robotarium("spread"); clr = os["clear"]; t = os["t"]; th = t[np.argmax(clr < 0)]
sets = [("robotarium_3d_adaptive.mp4", [(8, "(a) t = 8 s: spread mode, approaching"), (30, "(b) t = 30 s: single file before the gap"), (40, "(c) t = 40 s: inside the gap"), (82, "(d) t = 82 s: re-expanded after the gap")]),
        ("robotarium_3d_spread.mp4", [(8, "(e) t = 8 s: fixed spread, approaching"), (th + 1, f"(f) t = {th+1:.0f} s: robots penetrate the walls")])]
_orig = frame
_cache = []
def frame(v, t_sim):
    im = _orig(v, t_sim); _cache.append(im); return im
fig, axs = plt.subplots(2, 3, figsize=(7.6, 3.6))
for a in axs.ravel(): a.axis("off")
k = 0
for vid, lst in sets[:1]:
    for (ts, ttl) in lst[:3]:
        axs[0, k].imshow(frame(vid, ts)); axs[0, k].set_title(ttl, fontsize=7.4); k += 1
axs[1, 0].imshow(frame(*[(sets[0][0], 82)][0])); axs[1, 0].set_title(sets[0][1][3][1], fontsize=7.4)
axs[1, 1].imshow(frame(sets[1][0], sets[1][1][0][0])); axs[1, 1].set_title(sets[1][1][0][1], fontsize=7.4)
axs[1, 2].imshow(frame(sets[1][0], sets[1][1][1][0])); axs[1, 2].set_title(sets[1][1][1][1], fontsize=7.4, color=RED)
import numpy as _np
bb = None
for im in _cache:
    m = _np.array(im).min(2) < 235; ys, xs = _np.where(m)
    b = (xs.min(), ys.min(), xs.max(), ys.max()); bb = b if bb is None else (min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3]))
for a in axs.ravel():
    a.set_xlim(bb[0]-6, bb[2]+6); a.set_ylim(bb[3]+6, bb[1]-6)
plt.tight_layout(pad=0.4); fig.savefig("fig_3d_snapshots.png", dpi=220, facecolor="white"); plt.close(fig)

# ---------- C: results summary ----------
pols = ["adaptive", "spread", "line"]; cols = [BLUE, RED, GRY]
sim = dict(clr=[0.450, -1.400, 0.600], hit=[0, 439, 0], sw=[4.4, 4.4, 0.4])
rob = dict(clr=[0.073, -0.264, 0.145], hit=[0, 515, 0], sw=[0.91, 0.91, 0.11])
fig, axs = plt.subplots(2, 2, figsize=(7.6, 4.8))
for j, (name, d, unit) in enumerate((("Python simulation (Sec. 4.2)", sim, "m"), ("Robotarium simulator (Sec. 4.4)", rob, "m"))):
    a = axs[0, j]; bars = a.bar(pols, d["clr"], color=cols, width=0.55)
    a.axhline(0, color=INK, lw=1.0); a.axhspan(min(d["clr"])*1.25, 0, color=RED, alpha=0.07)
    a.set_title(name, fontsize=9, fontweight="bold", pad=8); a.set_ylabel("min wall clearance [m]")
    for b, v, h in zip(bars, d["clr"], d["hit"]):
        a.text(b.get_x()+b.get_width()/2, v + (0.04*max(map(abs, d["clr"])) if v >= 0 else -0.04*max(map(abs, d["clr"]))), f"{v:+.{3 if j else 2}f}\n{h} wall-hit steps",
               ha="center", va="bottom" if v >= 0 else "top", fontsize=7.2)
    a.set_ylim(min(d["clr"])*1.55, max(d["clr"])*2.1); a.grid(axis="y", alpha=0.25)
    b2 = axs[1, j]; bb = b2.bar(pols, d["sw"], color=cols, width=0.55)
    b2.set_ylabel("swept width, open section [m]"); b2.grid(axis="y", alpha=0.25)
    for b, v in zip(bb, d["sw"]): b2.text(b.get_x()+b.get_width()/2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    b2.set_ylim(0, max(d["sw"])*1.18)
fig.suptitle("Adaptive team: only policy that is safe (clearance > 0) and sweeps the full width", fontsize=9.5, y=0.995)
plt.tight_layout(); fig.savefig("fig_results_summary.png", dpi=220, facecolor="white"); plt.close(fig)
print("ok", th)
