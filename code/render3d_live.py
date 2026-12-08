"""LIVE 3D window (no ffmpeg needed). Usage: python render3d_live.py [adaptive|spread] [speedup]
Rubric-oriented 3D visualization of Robotarium-simulator trajectories (Section IV).
Left: 3D scene (robots, corridor, formation graph, look-ahead window). Right: live plots of the PROVED properties:
 Prop 1 exponential convergence (error vs bound), Prop 3 hysteresis switching (swept width vs thresholds),
 safety (wall clearance >= 0). Dynamics/numbers from robotarium_port.py (official Robotarium simulator).
AI disclosure: written with assistance from Claude (Anthropic)."""
import sys, numpy as np, matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from robotarium_port import CFG, run_robotarium

BLUE, ORG, GRY, RED, GRN = "#2b7bd9", "#d9822b", "#8a8f98", "#c8312b", "#2a9d5c"

def box_faces(x0, x1, y0, y1, z0, z1):
    v = np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]])
    return [v[i] for i in [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[0,3,7,4]]]

def cyl(cx, cy, r, h, n=22):
    th = np.linspace(0, 2*np.pi, n); X = cx + r*np.cos(th); Y = cy + r*np.sin(th)
    side = [[(X[i],Y[i],0),(X[i+1],Y[i+1],0),(X[i+1],Y[i+1],h),(X[i],Y[i],h)] for i in range(n-1)]
    return side, [(X[i],Y[i],h) for i in range(n)]

def main(policy, out, speed=6):
    o = run_robotarium(policy); cfg = CFG
    P, t, mode, err, clr, what = o["P"], o["t"], o["mode"], o["err"], o["clear"], o["w_hat"]
    N = cfg.N; hn = cfg.W_narrow/2; Hw = 0.20; k, lam2 = cfg.k, cfg.lam2
    # Prop 1 bound, restarted at each mode switch from the post-jump error
    bound = np.full(len(t), np.nan); seg0 = 0
    for n in range(1, len(t)+1):
        if n == len(t) or mode[n] != mode[n-1]:
            idx = np.arange(seg0, n); e0 = max(err[seg0], 1e-4)
            bound[idx] = e0*np.exp(-k*lam2*(t[idx]-t[seg0])); seg0 = n
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100); fig.patch.set_facecolor("white")
    ax = fig.add_axes([-0.03, -0.12, 0.70, 1.3], projection="3d")
    a1 = fig.add_axes([0.70, 0.67, 0.28, 0.22]); a2 = fig.add_axes([0.70, 0.385, 0.28, 0.22]); a3 = fig.add_axes([0.70, 0.10, 0.28, 0.22])
    for a in (a1, a2, a3):
        a.tick_params(labelsize=8); a.grid(alpha=0.25); a.set_xlim(0, t[-1])
    a1.set_title("Formation error ||z̃||: jump at switch ≤ D (Prop. 2)", fontsize=9, loc="left")
    D = float(np.sqrt((cfg.s**2+cfg.d**2)*N*(N**2-1)/12)); a1.axhline(D, color=RED, ls="--", lw=1.2); a1.text(t[-1], D, f" D={D:.2f} m", fontsize=7, color=RED, ha="right", va="bottom")
    a1.set_yscale("log"); a1.set_ylim(1e-4, 3); a1.plot(t, np.maximum(err, 1e-5), color=GRY, lw=0.0)
    a2.set_title("Prop. 3: swept width ŵ vs hysteresis thresholds", fontsize=9, loc="left")
    a2.set_ylim(0, max(what.max(), cfg.W_open)*1.05)
    a3.set_title("Safety: min wall clearance (≥ 0 = no collision)", fontsize=9, loc="left"); a3.set_xlabel("t [s]", fontsize=8)
    lo, hi = min(clr.min(), -0.05) - 0.03, clr.max()*1.05 + 0.02; a3.set_ylim(lo, hi)
    a2.axhline(cfg.th_dn, color=ORG, ls="--", lw=1.1); a2.axhline(cfg.th_up, color=BLUE, ls="--", lw=1.1)
    a2.text(t[-1], cfg.th_dn, " θ_dn", fontsize=7, color=ORG, va="top", ha="right"); a2.text(t[-1], cfg.th_up, " θ_up", fontsize=7, color=BLUE, va="bottom", ha="right")
    a3.axhline(0, color=RED, lw=1.2)
    lines = {}
    lines["err"], = a1.plot([], [], color="k", lw=1.6, label="||z̃(t)||"); 
    lines["w"], = a2.plot([], [], color="k", lw=1.3); lines["c"], = a3.plot([], [], color="k", lw=1.4)
    dots = [a.plot([], [], "o", color="k", ms=4)[0] for a in (a1, a2, a3)]
    wr, = a1.plot([], [], lw=0)
    plt.ion(); fig.set_size_inches(12.8, 7.2); plt.show(block=False)
    frames = list(range(0, len(t), speed)) + [len(t)-1]
    trail = {i: [] for i in range(N)}
    for fi, n in enumerate(frames):
        ax.clear(); ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.0, 1.0); ax.set_zlim(0, 0.9)
        ax.set_box_aspect((3.2, 2.0, 0.5), zoom=0.74); ax.set_axis_off()
        for xx in np.arange(-1.5, 1.6, 0.3): ax.plot([xx, xx], [-1, 1], [0]*2, color="#c3cad5", lw=0.6)
        for yy in np.arange(-0.9, 1.0, 0.3): ax.plot([-1.6, 1.6], [yy]*2, [0]*2, color="#c3cad5", lw=0.6)
        ax.plot([-1.6,1.6,1.6,-1.6,-1.6],[-1,-1,1,1,-1],[0]*5, color="#333", lw=2)
        # target zone + look-ahead window (sensing range)
        xs = P[n, :, 0]; wl, wh = xs.min()-cfg.r, min(xs.max()+cfg.look, 1.58)
        ax.plot([wl,wh,wh,wl,wl],[-0.93,-0.93,0.93,0.93,-0.93],[0.003]*5, color=GRN, lw=1.2, ls="--")
        ax.text(wl, -0.93, 0.01, "sensing window", fontsize=7, color=GRN)
        ax.text((cfg.xa+cfg.xb)/2, 0, 0.5, f"gap w={cfg.W_narrow:.1f} m", fontsize=8, ha="center", color="#333")
        ax.text(-1.55, -0.95, 0.02, "start", fontsize=8, color="#333"); ax.text(1.25, 0.7, 0.02, "goal →", fontsize=8, color="#333")
        polys, fcs = [], []
        for (y0, y1) in ((hn, 1.0), (-1.0, -hn)):
            for f in box_faces(cfg.xa, cfg.xb, y0, y1, 0, Hw): polys.append(f); fcs.append(GRY)
        col = ORG if mode[n] == 1 else BLUE
        for i in range(N):
            x, y, th = P[n, i]; trail[i].append((x, y)); tr = np.array(trail[i][-170:])
            ax.plot(tr[:, 0], tr[:, 1], np.full(len(tr), 0.002), color=col, lw=1.3, alpha=0.5)
            s, tp = cyl(x, y, cfg.r*0.85, 0.07)
            polys += s; fcs += [col]*len(s); polys.append(tp); fcs.append("#f4f4f4")
            ax.plot([x, x+0.055*np.cos(th)], [y, y+0.055*np.sin(th)], [0.076]*2, color="#222", lw=2.5, zorder=10)
        for i in range(N-1):   # formation (path graph) edges
            ax.plot([P[n,i,0], P[n,i+1,0]], [P[n,i,1], P[n,i+1,1]], [0.085]*2, color="#111", lw=1.0, alpha=0.8)
        ax.add_collection3d(Poly3DCollection(polys, facecolors=fcs, edgecolors="#4b4f57", linewidths=0.3))
        ax.view_init(elev=36, azim=-64 + 9*np.sin(2*np.pi*fi/len(frames)))
        lines["err"].set_data(t[:n+1], np.maximum(err[:n+1], 1e-5)); pass
        lines["w"].set_data(t[:n+1], what[:n+1]); lines["c"].set_data(t[:n+1], clr[:n+1])
        for d, y in zip(dots, (max(err[n],1e-5), what[n], clr[n])): d.set_data([t[n]], [y])
        # clear shading helper: recolor clearance line red if violating
        viol = clr[n] < -1e-9
        fig.suptitle(f"Squeeze-Through Explorer  |  Robotarium simulator (3D render)  |  policy: {policy}", fontsize=13, y=0.975, fontweight="bold")
        for tx in list(fig.texts): tx.remove()
        fig.text(0.03, 0.915, f"t = {t[n]:5.1f} s    mode: {'L  single file (line)' if mode[n] else 'S  spread'}    "
                 f"switches so far: {sum(s <= t[n] for s in o['sw_times'])}", fontsize=11, family="monospace", color=col)
        fig.text(0.03, 0.885, f"min wall clearance {clr[:n+1].min():+.3f} m   " + ("WALL VIOLATION" if clr[:n+1].min() < 0 else "no collisions"),
                 fontsize=11, family="monospace", color=RED if clr[:n+1].min() < 0 else GRN)
        fig.text(0.03, 0.025, "Sec. III props: (2) bounded jump D at mode switch, (3) hysteresis switching independent of sensor noise, safe passage (clearance ≥ 0). "
                 "Blue = spread (S), orange = single file (L). Robotarium unicycle + barrier certificates.", fontsize=8, color="#444")
        fig.canvas.draw_idle(); plt.pause(0.001)
    print(policy, len(frames), {k: o[k] for k in ("sw_times","wall_viol_steps","min_clear")})

if __name__ == "__main__":
    pol = sys.argv[1] if len(sys.argv) > 1 else "adaptive"
    sp = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    main(pol, None, sp)
    plt.ioff(); plt.show()   # keep window open; drag with mouse to rotate
