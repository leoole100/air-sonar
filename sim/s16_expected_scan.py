"""The planned phone scan: the scene, and the picture to expect. Synthetic recordings (the phone's measured sound, walls, noise,
2 mm placement error) go through the same code as the real scan (scan.py)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json, numpy as np
import scan, sonar0d as s
from common import plt, FIG, SEQ, BLUE, ORANGE, INK, MUTED
A, B, R, OFF = (.15, .55), (.48, .75), .04, .036; BOOK = (.20, .40, .95)
f = sorted(scan.REC.glob("*auto-result.json")); d = json.loads(f[-1].read_text()); base = dict(sep=.04, temp=20., band=d["band"], eq=d["eq"], ir=d["ir"], mode="scan")
def record(seed, objects=True, err=.002):
    r = np.random.default_rng(seed); s.set_profile(base); p = s.pulse(); ir = np.array(base["ir"]); out = []
    for k in range(31):
        m = .02*k+OFF+r.normal()*err; T = [(1.35, .10), (m+1.3, .03), (.15, .05)]                     # back wall, side wall, phone body: guesses
        if objects:
            T += [(np.hypot(m-a, b)-R, .02/np.hypot(m-a, b)**1.5) for a, b in (A, B)]
            n = 40; u = BOOK[0]+(np.arange(n)+.5)/n*(BOOK[1]-BOOK[0]); T += [(np.hypot(m-v, BOOK[2]), .10/n/BOOK[2]) for v in u]
        y = np.zeros(int(1.2*s.FS)); F = np.fft.rfftfreq(len(y), 1/s.FS); H = np.ones(len(F), complex)
        for q, a in T: H += a*np.exp(-2j*np.pi*F*(2*np.hypot(q, .02)-.04)/s.speed(20))
        for j in range(8): i = int((.15+.1*j)*s.FS); y[i:i+len(p)] += p
        y = np.fft.irfft(np.fft.rfft(y)*H*np.fft.rfft(ir, len(y)), len(y))*.5; out.append(({**base, "x": .02*k}, y+r.normal(size=len(y))*5e-4))
    return out
if __name__ == "__main__":
    items = record(1); r1 = scan.picture(items, None, 1.2, OFF); r2 = scan.picture(items, record(2, False), 1.2, OFF)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12}); fig, ax = plt.subplots(1, 3, figsize=(16.5, 6.2), sharey=True, layout='constrained', gridspec_kw=dict(width_ratios=[232, 105, 105]))
    def objects(a, fill):
        for n, (x, y) in (("A", A), ("B", B)): a.add_patch(plt.Circle((x*100, y*100), 4, fc=BLUE if fill else "none", ec=BLUE if fill else ORANGE, lw=1.4))
        a.plot([20, 40], [95, 95], color=BLUE if fill else ORANGE, lw=5 if fill else 1.6, solid_capstyle="butt")
    a = ax[0]; objects(a, True); rec = lambda *q, **k: a.add_patch(plt.Rectangle(*q, **k)); rec((-137, 135), 212, 6, color="#999"); rec((-137, -25), 7, 160, color="#999"); rec((0, -21), 60, 4, color=ORANGE); rec((0, -16), 7.5, 16, fc="#dfe8f3", ec=INK)
    for x, y, t, h in ((-30, 126, "back wall", "center"), (-126, 60, "side wall", "left"), (-3, -20, "ruler 0", "right"), (62, -20, "60", "left"), (11, -8, "phone, microphone end\nto the back wall", "left"), (21, 53, "bottle A", "left"), (54, 73, "bottle B", "left"), (30, 100, "book", "center"), (-65, 27, "130 cm", "center")): a.text(x, y, t, ha=h, va="center", color=INK)
    a.annotate("", (-130, 24), (0, 24), arrowprops=dict(arrowstyle="<->", color=MUTED)); a.set(title="The scene from above", xlim=(-140, 92), ylim=(-26, 142), aspect="equal", ylabel="distance from the phone [cm]", xlabel="along the ruler [cm]"); a.grid(False)
    for a, r, t in ((ax[1], r1, "Simulated: scan with objects only"), (ax[2], r2, "Simulated: empty scan subtracted")):
        X, P, gx, gy, I, Q, _ = r; near = I.max(); im = a.pcolormesh(gx*100, gy*100, 20*np.log10(I/near+1e-9), cmap=SEQ, vmin=-25, vmax=0, rasterized=True, shading="nearest"); objects(a, False); a.set(title=t, xlabel="along the ruler [cm]", aspect="equal", xlim=(-20, 85), ylim=(-26, 142)); a.text(33, 6, "orange: true position", ha="center", color=INK, fontsize=10); a.grid(False); print(t, [tuple(round(float(v)*(100 if i < 2 else 1)) for i, v in enumerate(q)) for q in scan.spots(I, gx, gy)])
    fig.colorbar(im, ax=ax, label="echo strength [dB]", shrink=.8); fig.savefig(FIG/"16_expected_scan.png", dpi=130)
