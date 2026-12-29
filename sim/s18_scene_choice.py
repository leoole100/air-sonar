"""Final layout for a hard 2.0 x 1.5 m space: objects closer than the side walls, duvet behind the phone (see s17)."""
from concurrent.futures import ProcessPoolExecutor
import s17_hard_box as h
from s17_hard_box import np, plt, scan, FIG, SEQ, BLUE, ORANGE, INK
FAR, NEAR = dict(A=(.15, .55), B=(.48, .75), BOOK=(.20, .40, .95)), dict(A=(.12, .38), B=(.50, .46), BOOK=(.22, .42, .62)); ROOM = dict(x0=-.664, feat=("rear", "right"))
CASES = [("far, duvet behind", FAR, dict(soft=("rear",))), ("near, no duvet", NEAR, {}), ("near, duvet behind", NEAR, dict(soft=("rear",))), ("near, duvet behind, 1.5 cm steps", NEAR, dict(soft=("rear",), step=.015)), ("near, duvet behind, 5 mm placement error", NEAR, dict(soft=("rear",), err=.005))]
def run(i):
    _, o, k = CASES[i]; h.__dict__.update(o); it = h.record(objects=True, seed=1, **ROOM, **k); em = h.record(objects=False, seed=2, **ROOM, **k); return [scan.picture(it, e, 1.2, h.OFF)[2:5] for e in (None, em)]
def judge(o, gx, gy, I):
    X, Y = np.meshgrid(gx, gy); v, on = [], np.zeros(X.shape, bool); reg = (Y > .28) & (Y < o["BOOK"][2]+.08) & (X > -.1) & (X < .75)
    for q in ("A", "B"): r = np.hypot(X-o[q][0], Y-o[q][1]+h.RAD); v.append(I[r < .05].max()); on |= r < .10
    b = (X > o["BOOK"][0]) & (X < o["BOOK"][1]) & (abs(Y-o["BOOK"][2]) < .04); v.append(I[b].max()); on |= (abs(X-np.mean(o["BOOK"][:2])) < .2) & (abs(Y-o["BOOK"][2]) < .07); db = lambda z: 20*np.log10(z)
    return db(min(v[:2])/I[reg & ~on].max()), db(v[2]/I[reg & ~on].max())
if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(run, range(len(CASES))))
    for (t, o, _), r in zip(CASES, R): print(f"{t:42s} weaker bottle / book above strongest ghost: one scan %.0f / %.0f dB, with empty scan %.0f / %.0f dB" % (*judge(o, *r[0]), *judge(o, *r[1])))
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12}); fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.6), layout="constrained", gridspec_kw=dict(width_ratios=[1.5, 1, 1])); a = ax[0]; o = NEAR; A, B, K = o["A"], o["B"], o["BOOK"]; rec = lambda x, y, w, z, **k: a.add_patch(plt.Rectangle((x, y), w, z, **k))
    rec(-72, -28, 6, 162, color="#8a8a8a"); rec(134, -28, 6, 162, color="#8a8a8a"); rec(-72, 130, 212, 6, color="#8a8a8a"); rec(-66, -28, 200, 8, color="#a9d8c8"); rec(0, -20, 60, 4, color=ORANGE); rec(0, -16, 7.5, 16, fc="#dfe8f3", ec=INK); a.plot([K[0]*100, K[1]*100], [K[2]*100]*2, color=BLUE, lw=5, solid_capstyle="butt")
    for q in (A, B): a.add_patch(plt.Circle((q[0]*100, q[1]*100), 4, color=BLUE))
    for x, y, t, al in ((34, 123, "plain side", "center"), (34, -35, "duvet in front of the side with features", "center"), (18, 38, "bottle A", "left"), (56, 46, "bottle B", "left"), (32, 68, "book", "center"), (11, -8, "phone", "left"), (-3, -14, "0", "right"), (63, -14, "60", "left"), (-33, 13, "about 65 cm", "center"), (97, 13, "about 70 cm", "center")): a.text(x, y, t, ha=al, va="center", color=INK)
    for p, q in ((-66, 0), (60, 134)): a.annotate("", (p, 6), (q, 6), arrowprops=dict(arrowstyle="<->", color="#666"))
    a.set(title="Recommended scene, from above", xlim=(-76, 144), ylim=(-41, 138), aspect="equal", xlabel="along the ruler [cm]", ylabel="distance from the phone [cm]"); a.grid(False)
    for a, r, t in zip(ax[1:], R[2], ("Simulated: one scan only", "Simulated: empty scan subtracted")):
        gx, gy, I = r; im = a.pcolormesh(gx*100, gy*100, 20*np.log10(I/I[gy < .8].max()+1e-9), cmap=SEQ, vmin=-25, vmax=0, rasterized=True, shading="nearest"); a.set(title=t, xlim=(-15, 80), ylim=(25, 105), aspect="equal", xlabel="along the ruler [cm]"); a.grid(False)
        for q in (A, B): a.add_patch(plt.Circle((q[0]*100, q[1]*100), 4, fc="none", ec=ORANGE, lw=1.5))
        a.plot([K[0]*100, K[1]*100], [K[2]*100]*2, color=ORANGE, lw=1.5)
    fig.colorbar(im, ax=ax, label="echo strength [dB]", shrink=.8); fig.savefig(FIG/"18_scene_choice.png", dpi=130)
