"""Vertical-axis scanners vs the clock-style arm. Same scene and physics as s11; slices at two heights.
Only the front half turn is used for the vertical-axis cases (the rest looks at the other side of the room)."""
import s11_spinning_arm as m
from s11_spinning_arm import *
old = m.cfg
def cfg(k):
    if k < 10: return old(k)
    t = np.linspace(0, np.pi, 125, endpoint=False); u = np.c_[np.cos(t), np.sin(t), 0*t]
    if k == 10:                                              # 8 mics along a horizontal arm, speaker at hub
        rx = np.concatenate([r*(-1)**i*u for i, r in enumerate(np.linspace(.08, .5, 8))]); return 0*rx, rx, np.tile(fwd, (len(rx), 1))
    r = {11: .5, 12: .25}[k]; z = np.linspace(-.25, .25, 8)  # vertical column on the arm tip, speaker at its middle
    rx = np.concatenate([r*u+[0, 0, q] for q in z]); return np.tile(r*u, (8, 1)), rx, np.tile(u, (8, 1))
m.cfg = cfg                                                  # runs in every worker, which import this file
K = [3, 10, 11, 12]
NM = ["clock arm, 8 mics\n(horizontal axis)", "flat sweep, 8 mics on arm\n(vertical axis)", "cylinder: 8-mic column,\n50 cm arm (vertical axis)", "cylinder: 8-mic column,\n25 cm arm (vertical axis)"]
ZS = -.82
def work(k):
    I0, pk, lk = m.run(k); tx, rx, face = cfg(k); P, N, O = scene()
    v = {}
    s = np.array([echo(tx[i], rx[i], face[i], P, N, v.setdefault(tuple(tx[i, :2]), visible(tx[i, :2], P, O))) for i in range(len(tx))])
    X, Y = GX[:, ::2], GY[:, ::2]; I1 = image(s, tx, rx, X, Y, ZS)
    # height profile through a lone ball at sensor height, 2 m away
    b, n = ball(np.array([0, 2.05, 0]), .05, 800); q = np.array([echo(tx[i], rx[i], face[i], b, n, True) for i in range(len(tx))])
    z = np.arange(-.6, .6, .01); yy = np.arange(1.9, 2.1, .01); g = np.array([image(q, tx, rx, np.zeros((1, len(yy))), yy[None], zz).max() for zz in z]); d = 20*np.log10(g/g.max())
    c = len(z)//2; hi = c+np.argmax(d[c:] < -3) if (d[c:] < -3).any() else -1; w = 2*z[hi] if hi > 0 else np.nan
    x = np.arange(-.3, .3, .005); g = image(q, tx, rx, *np.meshgrid(x, yy)).max(0); wx = (g > g.max()*.708).sum()*.005
    return I0, pk, lk, I1, w, wx
if __name__ == "__main__":
    with Pool(4) as pool: Q = pool.map(work, K, chunksize=1)
    P, _, O = scene(); f = O < 300; fig, ax = plt.subplots(2, 4, figsize=(14, 7.6), sharex=True, sharey=True, layout="constrained")
    for i, (I0, pk, lk, I1, w, wx) in enumerate(Q):
        for a, I, X, Y in ((ax[0, i], I0, GX, GY), (ax[1, i], I1, GX[:, ::2], GY[:, ::2])):
            im = a.pcolormesh(X, Y, 20*np.log10(I/I.max()+1e-9), cmap=SEQ, vmin=-35, vmax=0, rasterized=True); a.set(aspect="equal", xlim=(-1.05, 1.05), ylim=(1.1, 3)); a.grid(False)
        ax[0, i].plot(P[f, 0], P[f, 1], ",", color=ORANGE, alpha=.5); g = f & (P[:, 2] < -.7); ax[1, i].plot(P[g, 0], P[g, 1], ",", color=ORANGE, alpha=.5)
        t = np.linspace(0, 6.3, 60); ax[1, i].plot(BALL[0]+.08*np.cos(t), BALL[1]+.08*np.sin(t), color=ORANGE, lw=1); ax[0, i].set_title(NM[i], fontsize=9); ax[1, i].set_xlabel("x [m]")
        print(NM[i].replace("\n", " "), f"| rods {pk.round(3)} | floor leak {lk:.1f} dB | ball at 2 m: width {wx*100:.0f} cm, height {w*100:.0f} cm (-3 dB)")
    ax[0, 0].set_ylabel("slice at sensor height\ndistance [m]"); ax[1, 0].set_ylabel("slice near the floor (ball)\ndistance [m]")
    fig.colorbar(im, ax=ax, label="echo strength [dB]", shrink=.6); fig.savefig(FIG/"12_vertical_axis.png"); print("wrote figures/12_vertical_axis.png")
