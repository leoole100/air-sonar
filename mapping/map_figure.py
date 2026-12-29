"""Pictures and 3D page of the probability map. map_figure.py outdir (needs scene.npz, map.npz from probability.py)"""
from common_paths import DATA
import sys, subprocess, numpy as np; from pathlib import Path; from scipy.ndimage import map_coordinates; from common import plt, SEQ, ORANGE, INK
O = Path(sys.argv[1]); view = str(Path(__file__).with_name("room_view.py")); go = lambda: subprocess.run([sys.executable, view, str(O/"scene.npz"), str(O)], check=True); go(); z, q = np.load(O/"room.npz"), np.load(O/"scene.npz"); R = z["R"][0]@q["R"][0].T; o = z["C"][0]-R@q["C"][0]; P = z["P"]; m = np.load(O/"map.npz"); C = m["P"]@R.T+o; h = .03
g = [np.arange(-2.3, 2.7, h), np.arange(-1.3, 2.1, h), np.arange(-.3, 2.7, h)]; X = np.stack(np.meshgrid(*g, indexing="ij"), -1); Y = (X-o)@R; V = map_coordinates(m["V"], [(Y[..., k]-m[a][0])/(m[a][1]-m[a][0]) for k, a in enumerate(("gx", "gy", "gz"))], order=1); np.savez(O/"sonar_map.npz", V=V, gx=g[0], gy=g[1], gz=g[2], kind="prob"); H = (g[2] > .2) & (g[2] < 2.2); path = np.abs(g[0]) < 9
f, a = plt.subplots(2, 3, figsize=(22, 12.5), layout="constrained")
for i in (0, 1):
    for ax, M, (u, w), t, k in zip(a[i], (V[:, :, H].max(2), V.max(1), V.max(0)), ((0, 1), (0, 2), (1, 2)), ("from above (0.2 to 2.2 m)", "from the side", "looking along the room"), ((P[:, 2] > .2) & (P[:, 2] < 2.2), P[:, 0] < 9, P[:, 0] < 9)):
        im = ax.pcolormesh(g[u], g[w], np.where(M > .1, M, np.nan).T, cmap=SEQ, vmin=0, vmax=1, shading="nearest", rasterized=True); ax.plot(C[:, u], C[:, w], ".", color="#b5b5b0", ms=2); ax.grid(False); ax.set(aspect="equal", xlim=g[u][[0, -1]], ylim=g[w][[0, -1]], title=("Sound only, " if not i else "With the camera points for checking, ")+t if ax is a[i, 0] else t, xlabel="[m]", ylabel="height [m]" if w == 2 else "[m]")
        if i: ax.scatter(P[k][::2, u], P[k][::2, w], s=2, c=ORANGE, alpha=.35, lw=0, rasterized=True)
c = f.colorbar(im, ax=a, shrink=.6); c.set_label("probability of a surface (highest along the line of sight)"); f.savefig(O/"probability.png", dpi=70); go()
