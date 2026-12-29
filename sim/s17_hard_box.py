"""Phone scan inside a 2.0 x 1.5 m space with four hard sides; two neighbouring sides carry features (shelf edges, frames).
Image sources: wall echoes up to 3 bounces; objects and features seen directly and via one wall on the way out and/or back.
Recordings go through scan.py like real ones. Echo strengths are scaled to the phone measurements (wall at 1 m about -30 dB)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json, numpy as np
from concurrent.futures import ProcessPoolExecutor
import scan, sonar0d as s
from common import plt, FIG, SEQ, BLUE, ORANGE, INK, MUTED
A, B, RAD, OFF, K = (.15, .55), (.48, .75), .04, .036, .09; BOOK = (.20, .40, .95); W, H = 2.0, 1.5; REAR = -.20   # phone 16 cm + ruler 4 cm behind the microphone
f = sorted(scan.REC.glob("*auto-result.json")); d = json.loads(f[-1].read_text()); base = dict(sep=.04, temp=20., band=d["band"], eq=d["eq"], ir=d["ir"], mode="scan")
N = 1920; F = np.fft.rfftfreq(N, 1/s.FS); band = (F > 1500) & (F < 14000); w = 2*np.pi*F[band]/s.speed(20)
aim = lambda dx, dy: .25+.75*((1+dy/np.hypot(dx, dy))/2)**.8                                  # louder forwards than backwards (guess: -12 dB behind)
def features(side, x0, seed=5):
    """Edges on one side: (x, y, radius)."""
    r = np.random.default_rng(seed+len(side)); n = 9; u = np.sort(r.uniform(.05, .95, n)); dep = r.uniform(.0, .12, n); a = r.uniform(.005, .03, n)
    return [dict(left=(x0+q, REAR+v*H), right=(x0+W-q, REAR+v*H), back=(x0+v*W, REAR+H-q), rear=(x0+v*W, REAR+min(q, .03)))[side]+(b,) for v, q, b in zip(u, dep, a)]
def record(x0, feat, objects, seed, soft=(), err=.002, step=.02):
    """x0: left side of the space relative to ruler zero. feat: sides with features. soft: sides covered with a duvet."""
    r = np.random.default_rng(seed); s.set_profile(base); p = s.pulse(); ir = np.array(base["ir"]); out = []; y0, y1, x1 = REAR, REAR+H, x0+W
    g = {k: (.25 if k in soft else .75 if k in feat else .95) for k in ("left", "right", "rear", "back")}; fs = [q for k in feat if k not in soft for q in features(k, x0)]
    for k in range(int(round(.6/step))+1):
        m = np.array([step*k+OFF+r.normal()*err, r.normal()*err]); L, a = [], []
        for i in range(-3, 4):                                                                  # wall echoes: mirrored phones
            for j in range(-3, 4):
                if (i, j) == (0, 0) or abs(i)+abs(j) > 3: continue
                X = x0+i*W+((m[0]-x0) if i % 2 == 0 else (x1-m[0])); Y = y0+j*H+((m[1]-y0) if j % 2 == 0 else (y1-m[1])); D = np.hypot(X-m[0], Y-m[1])
                hx, hy = (abs(i)+(i < 0))//2, (abs(j)+(j < 0))//2; amp = g["left"]**hx*g["right"]**(abs(i)-hx)*g["rear"]**hy*g["back"]**(abs(j)-hy); L.append(D); a.append(K/D*amp*aim(X-m[0], Y-m[1]))
        L, a = np.array(L), np.array(a); hh = (a[:, None]*np.exp(-1j*np.outer(L, w))).sum(0)
        def legs(x, y): P = np.array([(x, y), (2*x0-x, y), (2*x1-x, y), (x, 2*y0-y), (x, 2*y1-y)]); v = P-m; l = np.hypot(*v.T); q = np.array([1, g["left"], g["right"], g["rear"], g["back"]]); return l, q*aim(v[:, 0], v[:, 1]), q
        def add(x, y, rad, dens=None):
            l, t, q = legs(x, y); T = (l[:, None]+l[None]).ravel(); amp = (t[:, None]*q[None]).ravel()*K/T
            if dens is None: return ((amp*np.sqrt(rad/(rad+T/2)))[:, None]*np.exp(-1j*np.outer(T-2*rad, w))).sum(0)
            return ((amp*dens/np.sqrt(np.pi*T/2))[:, None]*np.sqrt(w)[None]*np.exp(-1j*np.outer(T, w)+.785j)).sum(0)      # strip of a flat board
        for q in fs: hh = hh+add(*q)
        if objects:
            for q in (A, B): hh = hh+add(*q, RAD)
            for v in np.linspace(BOOK[0]+.005, BOOK[1]-.005, 20): hh = hh+add(v, BOOK[2], 0, .01)
        S = np.zeros(len(F), complex); S[band] = hh; S[band] *= np.exp(1j*w*base['sep']); h = np.fft.irfft(S, N)[:N]; h[0] += 1
        y = np.zeros(int(1.2*s.FS))
        for j in range(8): i = int((.15+.1*j)*s.FS); y[i:i+len(p)] += p
        n = len(y); y = np.fft.irfft(np.fft.rfft(y)*np.fft.rfft(h, n)*np.fft.rfft(ir, n), n)*.5; out.append(({**base, "x": step*k}, y+r.normal(size=n)*3e-4))
    return out
SC = [("1  As planned: ruler near the right side,\nplain side behind the phone", dict(x0=-1.3, feat=("back", "right"))),
      ("2  Ruler centred,\nside with features behind the phone", dict(x0=-.664, feat=("rear", "right"))),
      ("3  Like 2, plus a duvet\nbehind the phone", dict(x0=-.664, feat=("rear", "right"), soft=("rear",))),
      ("4  Like 3, plus a duvet on the\nother side with features", dict(x0=-.664, feat=("rear", "right"), soft=("rear", "right"))),
      ("5  Like 3, but the plain side\nbehind the phone", dict(x0=-.664, feat=("back", "right"), soft=("rear",)))]
def run(i):
    k = SC[i][1]; it = record(objects=True, seed=1, **k); em = record(objects=False, seed=2, **k); return [scan.picture(it, e, 1.2, OFF)[2:5] for e in (None, em)]
def judge(gx, gy, I):
    X, Y = np.meshgrid(gx, gy); L = 20*np.log10(I/I[gy < 1.1].max()+1e-9); m = {"A": np.hypot(X-A[0], Y-A[1]+RAD) < .05, "B": np.hypot(X-B[0], Y-B[1]+RAD) < .05, "book": (X > .19) & (X < .41) & (abs(Y-.95) < .04)}
    far = ~((np.hypot(X-A[0], Y-A[1]+RAD) < .12) | (np.hypot(X-B[0], Y-B[1]+RAD) < .12) | ((X > .08) & (X < .52) & (abs(Y-.95) < .09))) & (Y > .35) & (Y < 1.1) & (X > -.15) & (X < .8); v = {k: L[q].max() for k, q in m.items()}
    e = [100*np.hypot(*(np.array([X[q][L[q].argmax()], Y[q][L[q].argmax()]])-np.array(c)+(0, RAD))) for q, c in ((m["A"], A), (m["B"], B))]; return v, L[far].max(), e
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(run, range(len(SC))))
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5}); fig, ax = plt.subplots(3, 5, figsize=(20, 13), layout="constrained", gridspec_kw=dict(height_ratios=[.72, 1, 1]))
    for i, (t, k) in enumerate(SC):
        a = ax[0, i]; x0 = k["x0"]; box = dict(left=(x0-.06, REAR, .06, H), right=(x0+W, REAR, .06, H), rear=(x0, REAR-.06, W, .06), back=(x0, REAR+H, W, .06))
        for n, q in box.items(): a.add_patch(plt.Rectangle((q[0]*100, q[1]*100), q[2]*100, q[3]*100, color="#8a8a8a" if n not in k.get("soft", ()) else "#a9d8c8"))
        for n in k["feat"]:
            for x, y, r in features(n, x0): a.add_patch(plt.Circle((x*100, y*100), 2.6, color="#555"))
        for q in (A, B): a.add_patch(plt.Circle((q[0]*100, q[1]*100), 4, color=BLUE))
        a.plot([20, 40], [95, 95], color=BLUE, lw=4); a.add_patch(plt.Rectangle((0, -20), 60, 4, color=ORANGE)); a.add_patch(plt.Rectangle((0, -16), 7.5, 16, fc="#dfe8f3", ec=INK)); a.set(title=t, xlim=(-140, 145), ylim=(-32, 140), aspect="equal"); a.grid(False)
        for j in (0, 1):
            gx, gy, I = R[i][j]; v, gh, e = judge(gx, gy, I); weak = min(v["A"], v["B"]); print(t.replace("\n", " "), "| with empty scan" if j else "| one scan", "| A %.0f B %.0f book %.0f, strongest ghost %.0f dB -> margin of weaker bottle %.0f dB, position errors %.1f %.1f cm" % (v["A"], v["B"], v["book"], gh, weak-gh, *e))
            a = ax[j+1, i]; im = a.pcolormesh(gx*100, gy*100, 20*np.log10(I/I[gy < 1.1].max()+1e-9), cmap=SEQ, vmin=-25, vmax=0, rasterized=True, shading="nearest"); a.set(aspect="equal", ylim=(25, 110), xlim=(-15, 80), title="with empty scan subtracted" if j else "one scan only", xlabel="along the ruler [cm]"); a.grid(False)
            for q in (A, B): a.add_patch(plt.Circle((q[0]*100, q[1]*100), 4, fc="none", ec=ORANGE, lw=1.4))
            a.plot([20, 40], [95, 95], color=ORANGE, lw=1.4)
    for a in ax[:, 0]: a.set_ylabel("distance from the phone [cm]")
    fig.colorbar(im, ax=ax[1:], label="echo strength [dB]", shrink=.6); fig.savefig(FIG/"17_hard_box.png", dpi=110)
