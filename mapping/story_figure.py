"""One figure: the probability map with labels, how it comes about, and whether the percentages are right. story_figure.py outdir
    Optional outdir/labels.json: [[panel 0 or 1, text, [x, y], [label x, label y]], ...]"""
from common_paths import DATA
import sys, json, numpy as np; from pathlib import Path; from scipy.ndimage import map_coordinates; from probability import field, H; from common import plt, SEQ, ORANGE, INK
O = Path(sys.argv[1]);  GREY = "#6b6b66"
z, q, m = np.load(O/"room.npz"), np.load(O/"scene.npz"), np.load(O/"map.npz"); R = z["R"][0]@q["R"][0].T; o = z["C"][0]-R@q["C"][0]; P = z["P"]; C = m["P"]@R.T+o; h = .02
g = [np.arange(-2.25, 2.65, h), np.arange(-1.1, 1.95, h), np.arange(-.3, 2.65, h)]; Y = (np.stack(np.meshgrid(*g, indexing="ij"), -1)-o)@R; I = [(Y[..., k]-m[a][0])/H for k, a in enumerate(("gx", "gy", "gz"))]; turn = lambda v: map_coordinates(v, I, order=1); V = turn(m["V"]); band = (g[2] > .2) & (g[2] < 2.2)
lo = np.array([m[a][0]-H/2 for a in ("gx", "gy", "gz")]); wrong = field(np.load(O/"spots_1.npz"), lo, m["V"].shape); E1, E0 = turn(m["evidence"]), turn(wrong)
f = plt.figure(figsize=(19, 12.3), layout="constrained"); f.get_layout_engine().set(h_pad=.05, w_pad=.1); top, bot = f.subfigures(2, 1, height_ratios=[1.42, 1]); f.suptitle("A room mapped with the sound of a phone", fontsize=25, color=INK, x=.012, ha="left", weight="bold"); a = top.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.0, 1.0])); top.supxlabel("Blue: found by sound alone.  Orange: what the camera saw, for checking only.  Dotted: path of the phone, taken from the camera pictures.", fontsize=13, color=GREY)
def text(ax, s, xy, to=None): ax.annotate(s, xy, xytext=to or xy, fontsize=13.5, color=INK, ha="center", va="center", bbox=dict(boxstyle="round,pad=.25", fc="white", ec="none", alpha=.88), arrowprops=dict(arrowstyle="-", color=INK, lw=1) if to else None, zorder=9)
for ax, M, (u, w), t, k in ((a[0], V[:, :, band].max(2), (0, 1), "From above (0.2 to 2.2 m high)", (P[:, 2] > .2) & (P[:, 2] < 2.2)), (a[1], V.max(1), (0, 2), "From the side", P[:, 0] < 9)):
    im = ax.pcolormesh(g[u], g[w], np.where(M > .08, M, np.nan).T, cmap=SEQ, vmin=0, vmax=1, shading="nearest", rasterized=True); ax.scatter(P[k][::3, u], P[k][::3, w], s=2.2, c=ORANGE, alpha=.38, lw=0, rasterized=True); ax.plot(C[:, u], C[:, w], ".", color="#8d8d88", ms=2.4); ax.grid(False); ax.set(aspect="equal", xlim=g[u][[0, -1]], ylim=g[w][[0, -1]], xlabel="[m]", ylabel="height [m]" if w == 2 else "[m]"); ax.set_title(t, fontsize=16, loc="left", color=INK)
for p, t, xy, to in json.loads((O/"labels.json").read_text()) if (O/"labels.json").exists() else []: text(a[p], t, xy, to)
cb = top.colorbar(im, ax=a, shrink=.85, pad=.01); cb.set_label("probability of a surface", fontsize=13); cb.set_ticks([0, .25, .5, .75, 1], labels=["0 %", "25 %", "50 %", "75 %", "100 %"])
b = bot.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1, .8])); lim = np.log10(1.), np.log10(40.)
for ax, E, t in ((b[0], E1, "1  Evidence from the recording"), (b[1], E0, "2  Evidence by pure chance (sound shifted by 9 s)")):
    M = np.log10(np.maximum(E[:, :, band].max(2), 1e-3)); ie = ax.pcolormesh(g[0], g[1], np.where(M > lim[0], M, np.nan).T, cmap=SEQ, vmin=lim[0]-.4, vmax=lim[1], shading="nearest", rasterized=True); ax.plot(C[:, 0], C[:, 1], ".", color="#8d8d88", ms=1.5); ax.grid(False); ax.set(aspect="equal", xlim=g[0][[0, -1]], ylim=g[1][[0, -1]], xlabel="[m]", ylabel="[m]"); ax.set_title(t, fontsize=15, loc="left", color=INK)
ce = bot.colorbar(ie, ax=b[:2], shrink=.7, pad=.01); ce.set_ticks(np.log10([1, 3, 10, 30]), labels=["1", "3", "10", "30"]); ce.set_label("evidence, same scale for both", fontsize=12)
ax = b[2]; tests = [(1-r[1]/r[0], [1-v/r[0] for v in r[2:]]) for r in m["test"] if r[0]];
x = [100*r[0] for r in tests]; ax.plot([20, 100], [20, 100], color="#b5b5b0", lw=1.5); ax.text(47, 53, "perfect", color=GREY, rotation=45, rotation_mode="anchor", fontsize=11)
for j, (mk, nm) in enumerate((("o", "test 1"), ("s", "test 2"))): ax.plot(x, [100*r[1][j] for r in tests], mk, ms=10, color="#1f5fae", mfc="#1f5fae" if j == 0 else "white", mew=2, label=nm)
ax.set(aspect="equal", xlim=(20, 102), ylim=(20, 102), xlabel="probability stated by the map [%]", ylabel="share that is not chance [%]"); ax.set_title("3  Are the percentages right?", fontsize=15, loc="left", color=INK); ax.legend(frameon=False, loc="lower right", title="wrong timings not used\nfor the calculation", fontsize=11)
f.savefig(O/"story.png", dpi=105)
