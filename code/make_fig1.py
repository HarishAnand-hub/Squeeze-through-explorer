"""Figure 1: model diagram for Section II. AI-assisted (Claude, Anthropic)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from squeeze_core import Config

c = Config()
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
ax.set_xlim(-3, 24); ax.set_ylim(-5.4, 5.4); ax.set_aspect("equal"); ax.axis("off")
H = c.W_open / 2
for s in (1, -1):
    ax.add_patch(Rectangle((-3, s * H if s > 0 else -H - 1.0), 27, 1.0, fc="0.45", ec="none"))
    y0 = c.W_narrow / 2 if s > 0 else -H
    h = (H - c.W_narrow / 2)
    ax.add_patch(Rectangle((c.xa, y0), c.xb - c.xa, h, fc="0.45", ec="none"))
# robots (spread formation) at x = 2
for i in range(c.N):
    y = (i - (c.N - 1) / 2) * c.s
    ax.add_patch(Circle((2, y), c.r, fc="#2a78d6", ec="k", lw=0.6, zorder=3))
def dim(p, q, txt, off=(0, 0), ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<->", mutation_scale=8, lw=0.9, color="k"))
    ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], txt, fontsize=8, ha=ha, va="center")
dim((0.6, -2), (0.6, 2), "$W_S$", (-0.7, 0))
dim((c.xa - 0.4, -c.W_narrow / 2), (c.xa - 0.4, c.W_narrow / 2), "$W_n$", (-0.9, 0))
dim((c.xa, 3.1), (c.xb, 3.1), "$[x_a, x_b]$", (0, 0.5)); ax.texts[-1].set_color("w")
dim((2.4, -3.4), (2.4 + c.look, -3.4), "$R_s$ (lookahead)", (0, 0.45))
ax.annotate("", xy=(5.5, 0), xytext=(3.2, 0), arrowprops=dict(arrowstyle="->", lw=1.2))
ax.text(4.3, 0.5, "$v_{ref}$", fontsize=9)
ax.text(2, -2.75, "robot radius $r$", fontsize=8, ha="center")
ax.text(2, 3.0, "mode S: spread", fontsize=8, ha="center")
ax.text(c.xa + 2, 1.9, "constriction", fontsize=8, ha="center", color="w")
ax.text(-2.6, 4.5, "walls at $y=\\pm w(x)/2$", fontsize=8, color="w", va="center")
ax.annotate("", xy=(-2.4, -2.7), xytext=(-2.4, -3.9), arrowprops=dict(arrowstyle="->"))
ax.annotate("", xy=(-1.1, -3.9), xytext=(-2.4, -3.9), arrowprops=dict(arrowstyle="->"))
ax.text(-1.0, -3.95, "x", fontsize=8); ax.text(-2.75, -2.65, "y", fontsize=8)
fig.tight_layout(); fig.savefig("fig1_model.png"); print("ok")
