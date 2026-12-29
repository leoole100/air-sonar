#!/usr/bin/env python3
"""Turn a phone scan along a ruler into a picture (synthetic aperture, backprojection).
  scan.py                 newest scan with objects; the newest matching empty scan is subtracted if there is one
  scan.py 1228213000      a given scan        --no-empty   ignore empty scans       scan.py selftest"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import sonar0d as s
REC = Path(__file__).resolve().parent/"recordings"; OUT = Path(__file__).resolve().parent/"scans"

def load():
    G = {}
    for j in sorted(REC.glob("*scan-*.json")):
        d = json.loads(j.read_text())
        if d.get("mode") == "scan": G.setdefault(d["scan"], []).append((d, j.with_suffix(".wav")))
    return {k: sorted(v, key=lambda e: e[0]["x"]) for k, v in G.items()}

def profiles(items):
    """One averaged, corrected echo profile per stop, all scaled to their direct sound."""
    P, X = [], []
    for d, x in items:
        s.set_profile(d); q, i = s.average(s.read(x) if isinstance(x, Path) else x); P.append(q/i["direct"]); X.append(d["x"])
    return np.array(X), np.array(P)

def image(X, P, gx, gy, sep, temp):
    """Sum every stop's echo at the delay each pixel would have. P is an analytic signal, so the sum is coherent."""
    I = np.zeros((len(gy), len(gx)), complex); E = np.zeros(I.shape); xx, yy = np.meshgrid(gx, gy)
    for x, q in zip(X, P):
        R = np.hypot(xx-x, yy); t = (2*np.sqrt(R**2+sep**2/4)-sep)/s.speed(temp); k = (t+.002)*s.FS*s.UP; a = k.astype(int); u = k-a; v = (q[a]*(1-u)+q[a+1]*u)*(yy/R)*R   # weight: straight ahead counts most; R undoes part of the fading
        I += v; E += abs(v)**2
    return abs(I)/len(X), abs(I)**2/(len(X)*E+1e-30)

def sessions(P):
    """Split the stops where the phone's direct sound changed (phone picked up, volume changed, long break)."""
    m = slice(0, int(.0026*s.FS*s.UP)); g = [[0]]
    for n in range(1, len(P)):
        a, b = P[n-1][m], P[n][m]; e = np.linalg.norm(b-a*np.vdot(a, b)/np.vdot(a, a))/np.linalg.norm(b)
        g.append([n]) if e > .063 else g[-1].append(n)                                        # more than -24 dB different
    return g

def own_sound_removed(P):
    g = sessions(P); g = g if min(map(len, g)) >= 5 else [list(range(len(P)))]; Q = P.copy()
    for k in g: Q[k] = P[k]-(np.median(P[k].real, 0)+1j*np.median(P[k].imag, 0))
    return Q

def spots(I, gx, gy, count=8, floor=-18):
    J = I.copy(); out = []
    for _ in range(count):
        i, k = np.unravel_index(J.argmax(), J.shape); v = 20*np.log10(J[i, k]/I.max())
        if v < floor: break
        out.append((gx[k], gy[i], v)); J[(np.hypot(*np.meshgrid(gx-gx[k], gy-gy[i]))) < .08] = 0
    return out

def picture(items, empty=None, far=1.3, offset=0.):
    d = items[0][0]; X, P = profiles(items); note = "no empty scan"
    if empty:
        Xe, Pe = profiles(empty); m0 = int(.0024*s.FS*s.UP); note = "empty scan subtracted"
        for i, x in enumerate(X):
            e = Pe[abs(Xe-x).argmin()]; P[i] = P[i]-e*np.vdot(e[:m0], P[i][:m0])/np.vdot(e[:m0], e[:m0])
    else: P = own_sound_removed(P); note = "the phone's own sound removed (what is equal at all stops)"
    X = X+offset; gx = np.arange(X.min()-.25, X.max()+.25, .005); gy = np.arange(.25, far, .005)
    I, Q = image(X, P, gx, gy, d["sep"], d["temp"]); return X, P, gx, gy, I, Q, note

def make(items, empty, name, far, offset):
    sys.path.insert(0, str(Path(__file__).resolve().parent/"sim")); from common import plt, SEQ, ORANGE, MUTED
    X, P, gx, gy, I, Q, note = picture(items, empty, far, offset); L = 20*np.log10(I/I.max()+1e-9); S = spots(I, gx, gy)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
    t = np.arange(P.shape[1])/(s.FS*s.UP)-.002; r = t*s.speed(items[0][0]["temp"])/2; m = (r > .2) & (r < far); A = 20*np.log10(abs(P[:, m][:, ::4]).T*r[m][::4, None]+1e-9); ax[0].pcolormesh(X*100, r[m][::4]*100, A-A.max(), cmap=SEQ, vmin=-35, vmax=0, rasterized=True, shading="nearest")
    ax[0].set(title="Echoes at each stop (before focusing)", xlabel="phone position [cm]", ylabel="echo distance [cm]")
    im = ax[1].pcolormesh(gx*100, gy*100, L, cmap=SEQ, vmin=-25, vmax=0, rasterized=True, shading="nearest"); ax[1].plot(X*100, np.full(len(X), 100*gy[0]+1), "^", color=MUTED, ms=3, clip_on=False)
    for x, y, v in S: ax[1].annotate(f"{x*100:.0f}, {y*100:.0f}", (x*100, y*100), xytext=(8, 8), textcoords="offset points", color=ORANGE, fontsize=8)
    ax[1].set(title=f"Picture from above, {len(X)} stops; {note}", xlabel="along the ruler [cm]", ylabel="distance from the phone [cm]", aspect="equal"); fig.colorbar(im, ax=ax[1], shrink=.8, label="echo strength [dB]")
    for a in ax: a.grid(False)
    OUT.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(OUT/f"{name}.png", dpi=130); print(f"wrote scans/{name}.png ({note})")
    plt.close(fig); fig, a = plt.subplots(figsize=(6, 6.6)); a.pcolormesh(gx*100, gy*100, L, cmap=SEQ, vmin=-25, vmax=0, rasterized=True, shading="nearest"); a.grid(False)   # simple version for the phone page
    for x, y, v in S[:5]: a.annotate(f"{y*100:.0f} cm", (x*100, y*100), xytext=(9, 7), textcoords="offset points", color=ORANGE, fontsize=12)
    a.set(xlabel="along the ruler [cm]", ylabel="distance from the phone [cm]", aspect="equal"); fig.tight_layout(); fig.savefig(OUT/f"{name}-phone.png", dpi=130); plt.close(fig)
    for x, y, v in S: print(f"  spot at {x*100:5.1f} cm along, {y*100:5.1f} cm away  {v:4.0f} dB")
    return S

def simulate(targets, seed=0, err=.002, empty=False):
    f = sorted(REC.glob("*auto-result.json")); d = json.loads(f[-1].read_text()) if f else {}; base = dict(sep=.04, temp=20., band=d.get("band", [2000, 13000]), eq=d.get("eq", "none"), ir=d.get("ir"), mode="scan"); r = np.random.default_rng(seed); s.set_profile(base); p = s.pulse(); ir = np.array(base["ir"] or [1.]); out = []
    for k in range(31):
        x = .02*k; xe = x+r.normal()*err; y = np.zeros(int(1.2*s.FS)); F = np.fft.rfftfreq(len(y), 1/s.FS); H = np.ones(len(F), complex)
        T = [] if empty else [(np.hypot(xe-a, b)-.04, .02/np.hypot(xe-a, b)**1.5) for a, b in targets]
        for R, a in T+[(1.4, .08), (xe+1.3, .04), (.15, .05)]: H += a*np.exp(-2j*np.pi*F*(2*np.hypot(R, .02)-.04)/s.speed(20))
        for j in range(8): i = int((.15+.1*j)*s.FS); y[i:i+len(p)] += p*(.5 if j == 0 else 1)
        y = np.fft.irfft(np.fft.rfft(y)*H*np.fft.rfft(ir, len(y)), len(y))*.5; out.append(({**base, "x": x}, y+r.normal(size=len(y))*3e-4))
    return out

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("scan", nargs="?"); a.add_argument("--no-empty", action="store_true"); a.add_argument("--far", type=float, default=1.3); a.add_argument("--offset", type=float, default=0., help="ruler reading to microphone, along the ruler [m]"); a = a.parse_args()
    if a.scan == "selftest":
        T = [(.15, .55), (.48, .75)]; bad = 0
        for lab, e in (("without empty scan", None), ("with empty scan", simulate(T, 9, empty=True))):
            X, P, gx, gy, I, Q, _ = picture(simulate(T, 1), e); S = spots(I, gx, gy)
            for x, y in T:
                g = min(S[:3], key=lambda v: np.hypot(v[0]-x, v[1]-y+.04)); ok = np.hypot(g[0]-x, g[1]-y+.04) < .025; bad += not ok; print("ok  " if ok else "FAIL", lab, f"object front at {x*100:.0f}, {y*100-4:.0f}: found {g[0]*100:.1f}, {g[1]*100:.1f} cm")
            print("     all spots:", [tuple(round(float(v), 2) for v in q) for q in S])
        sys.exit(bool(bad))
    G = load(); O = [k for k, v in G.items() if v[0][0].get("scene") != "empty"]
    if not O and not a.scan: sys.exit("no scan with objects in recordings/ yet")
    k = a.scan or O[-1]
    if k not in G: sys.exit("no such scan; available: "+", ".join(G))
    xs = {round(d["x"], 3) for d, _ in G[k]}; E = [n for n, v in G.items() if n != k and v[0][0].get("scene") == "empty" and xs <= {round(d["x"], 3) for d, _ in v} and v[0][0].get("band") == G[k][0][0].get("band")]
    if len(G[k]) < G[k][0][0].get("stops", 0): print(f"note: only {len(G[k])} of {G[k][0][0]['stops']} stops were saved")
    make(G[k], G[E[-1]] if E and not a.no_empty else None, k, a.far, a.offset)
