#!/usr/bin/env python3
"""Reflecting spots from the way echo distances change with the phone position (range points migration).
For every echo of every chirp: which direction u explains the echoes heard at the neighbouring positions?  surface: d(p+x) = d - x.u ;  small object: d(p+x) = |d u - x|
surfels.py out.npz shift_seconds neighbourhood_m id [id ...]   The camera gives only the phone path."""
from common_paths import DATA
import sys, time, numpy as np; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor; from scipy.interpolate import CubicSpline
D = DATA; RMIN, RMAX, H = .34, 2.3, .01
# tuned on 29 December with a sound-only score (places found while wrong timings give at most 10 % as many):
SIGMAS = (.15, .22, .32)          # sizes of the neighbourhood of phone positions [m]; small ones for objects, large ones for walls
LEVER, LAG, WINDOW = .10, .015, .008   # speaker below the camera [m], extra sound delay [s], half width of the echo window [m]
def load(ids, shift=0., step=.02):
    """Echo levels and phone positions of several recordings in the room frame of the first one."""
    P, L, W = [], [], []; ax = np.arange(RMIN, RMAX, H)
    for k, name in enumerate(ids):
        z = np.load(D/name/"analysis/scene.npz"); q = np.load(D/name/"analysis/pings.npz"); C, R, tc = z["C"], z["R"], z["tc"]
        if k: lk = np.load(D/name/f"analysis/link_{ids[0]}.npz"); C, R = lk["s"]*C@lk["R"].T+lk["t"], np.einsum("ij,njk->nik", lk["R"], R)
        cs = CubicSpline(tc, C+R@np.array([0, LEVER, 0])); t, r = q["t"], q["r"]; tt = t+float(z["lag"])+LAG+shift; tt = tc[0]+(tt-tc[0])%(tc[-1]-tc[0]) if shift else tt; ok = np.flatnonzero((tt > tc[0]+.1) & (tt < tc[-1]-.1)); p = cs(tt[ok]); sel = [0]
        for i in range(1, len(p)):
            if np.linalg.norm(p[i]-p[sel[-1]]) > step: sel.append(i)
        E = (abs(q["Q"][ok[sel]])*r)**2; e = np.stack([E[:, (r >= a-WINDOW) & (r < a+WINDOW)].mean(1) for a in ax], 1); e = np.log(e+1e-3*np.median(e)); e -= np.median(e, 0); e = e-np.median(e, 1)[:, None]       # contrast in distance and time
        P.append(p[sel]); L.append(np.clip(e, -2.5, 3.5)); W += [k]*len(sel)
    return np.vstack(P).astype(np.float32), np.vstack(L).astype(np.float32), ax, np.array(W)
def directions(n): i = np.arange(n)+.5; ph = np.arccos(1-2*i/n); th = np.pi*(1+5**.5)*i; return np.stack([np.cos(th)*np.sin(ph), np.sin(th)*np.sin(ph), np.cos(ph)], 1).astype(np.float32)
def solve(P, L, ax, sigma, n=1200):
    U = directions(n); UU = U@U.T
    def one(i):
        l = L[i]; pk = np.flatnonzero((l[2:-2] > .5) & (l[2:-2] >= l[1:-3]) & (l[2:-2] > l[3:-1]) & (l[2:-2] >= l[:-4]) & (l[2:-2] >= l[4:]))+2; x = P-P[i]; d2 = (x**2).sum(1); j = np.flatnonzero((d2 < (2*sigma)**2) & (d2 > .02**2))
        if len(j) < 25 or not len(pk): return []
        x, w = x[j], np.exp(-d2[j]/2/sigma**2); ev = np.linalg.eigvalsh((x*w[:, None]).T@x/w.sum()); pr = x@U.T; out = []; J = j[:, None]      # ev: how far the neighbours spread in the three directions
        for k in pk:
            d = ax[k]; best = None; allu = np.full(n, -9., np.float32)
            for kind, q in ((0, d-pr), (1, np.sqrt(np.maximum(d*d-2*d*pr+d2[j][:, None], 0)))):
                b = np.round((q-RMIN)/H).astype(int); inside = (b >= 0) & (b < len(ax)); v = L[J, np.clip(b, 0, len(ax)-1)]*inside; ww = w[:, None]*inside; sw = ww.sum(0); s = np.where(sw > .5*w.sum(), (v*w[:, None]).sum(0)/np.maximum(sw, 1e-6), -9.); m = int(s.argmax()); allu = np.maximum(allu, s)
                if best is None or s[m] > best[0]: far = UU[m] < .77; best = (float(s[m]), float(s[m]-max(s[far].max(), -1.)), m, kind)      # lead over any direction more than 40 degrees away
            out.append((i, d, *best, float(l[k]), float(np.sqrt(ev[1])), float(w.sum()**2/(w**2).sum()), allu.astype(np.float16)))
        return out
    with ThreadPoolExecutor(2) as ex: R = [x for y in ex.map(one, range(len(P))) for x in y]
    S = np.array([x[-1] for x in R]); R = np.array([x[:-1] for x in R]); i = R[:, 0].astype(int); u = U[R[:, 4].astype(int)]; return dict(X=P[i]+R[:, 1:2]*u, N=-u, chirp=i, d=R[:, 1], score=R[:, 2], lead=R[:, 3], kind=R[:, 5], level=R[:, 6], spread=R[:, 7], neff=R[:, 8], S=S, U=U)
def agree(r, rad=.10, ang=.9, apart=.10):
    """How much confident evidence from other phone positions lies on the same piece of surface (within 10 cm along it, 4 cm across it, same direction)."""
    from scipy.spatial import cKDTree
    X, N, w, Q = r["X"], r["N"], np.maximum(r["score"], 0)*np.clip(r["lead"]/.5, 0, 1), r["P"][r["chirp"]]; T = cKDTree(X); out = np.zeros(len(X))
    for i, nb in enumerate(T.query_ball_point(X, rad)):
        nb = np.array(nb); k = (N[nb]@N[i] > ang) & (abs((X[nb]-X[i])@N[i]) < .04) & (np.linalg.norm(Q[nb]-Q[i], axis=1) > .05); nb = nb[k]
        if len(nb): c = np.unique(np.round(Q[nb]/apart).astype(int), axis=0, return_inverse=True)[1].ravel(); out[i] = w[i]*sum(w[nb][c == q].max() for q in range(c.max()+1))      # each place of the phone counts once
    return out
if __name__ == "__main__":
    t0 = time.time(); P, L, ax, W = load(sys.argv[4:], float(sys.argv[2])); r = solve(P, L, ax, float(sys.argv[3])); r["agree"] = agree(dict(P=P, **r)); np.savez(sys.argv[1], P=P, W=W, **r); print(sys.argv[1].split("/")[-1], len(P), "chirps", len(r["d"]), "echoes", f"{time.time()-t0:.0f}s")
