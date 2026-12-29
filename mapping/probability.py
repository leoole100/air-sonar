#!/usr/bin/env python3
"""Probability map from the spots of dense.py. The chance level is measured with recordings whose sound is shifted against the path (empirical Bayes, local false discovery rate).
probability.py right.npz out.npz wrong1.npz wrong2.npz ... [--test wrong3.npz ...]
evidence(place) = strongest sum over surface directions of  spot value * Fresnel zone weight ;  P(place) = 1 - chance(evidence, distance)/found(evidence, distance)"""
import sys, numpy as np; from scipy.ndimage import gaussian_filter1d
H = .04; DIR = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float); DIR /= np.linalg.norm(DIR, axis=1)[:, None]
def field(r, lo, sh):
    k = r["agree"] > .05; X, N, d, v = r["X"][k], r["N"][k], r["d"][k], r["agree"][k]; V = np.zeros((len(DIR), int(np.prod(sh))), np.float32); b = np.arange(-9, 10)*H; B = np.stack(np.meshgrid(b, b, b, indexing="ij"), -1).reshape(-1, 3); g = np.maximum(N@DIR.T-.6, 0); g /= g.sum(1)[:, None]
    for x, n, dd, a, w in zip(X, N, d, v, g):
        c = np.floor((x-lo)/H).astype(int); q = lo+(c+.5)*H+B-x; h = q@n; s2 = .057*dd/2/4; z = np.exp(-.5*(((q**2).sum(1)-h*h)/s2+(h/.025)**2)); j = np.flatnonzero(z > .03); t = c+np.round(B[j]/H).astype(int); ok = np.all((t >= 0) & (t < sh), 1); i = np.ravel_multi_index(t[ok].T, sh)
        for m in np.flatnonzero(w > .1): V[m, i] += a*w[m]*z[j][ok]
    return V.max(0).reshape(sh)
def main(a):
    t = a.index("--test") if "--test" in a else len(a); files = [a[0]]+a[2:t]+a[t+1:]; R = [np.load(f) for f in files]; P = R[0]["P"]; lo = P.min(0)-2.1; sh = tuple(np.ceil((P.max(0)+2.1-lo)/H).astype(int)); E = [field(r, lo, sh) for r in R]; nc = t-2; from scipy.spatial import cKDTree
    G = np.stack(np.meshgrid(*[lo[k]+(np.arange(sh[k])+.5)*H for k in range(3)], indexing="ij"), -1).reshape(-1, 3); dist = cKDTree(P).query(G)[0].reshape(sh); zone = np.digitize(dist, [.5, .9]); ed = np.r_[np.geomspace(.1, 60, 45), 1e9]; tab = []
    for z in range(3):
        n = np.histogram(E[0][zone == z], ed)[0]; n0 = np.mean([np.histogram(e[zone == z], ed)[0] for e in E[1:1+nc]], 0); s = lambda x: gaussian_filter1d(x.astype(float), 2.); f = np.clip(1-(s(n0)+.5)/(s(n)+.5), 0, .995); tab.append(np.maximum.accumulate(f))
    prob = lambda e: np.where(e > ed[0], np.stack(tab)[zone, np.clip(np.digitize(e, ed)-1, 0, len(ed)-2)], 0.); V = prob(E[0]); print("tested with wrong timings that were not used for the calibration:"); test = []
    for u, v in ((.3, .5), (.5, .7), (.7, .85), (.85, .95), (.95, 1.)):
        k = (V >= u) & (V < v); obs = [((q := prob(e)) >= u) & (q < v) for e in E[1+nc:]]; test.append([k.sum(), (1-V[k]).sum(), *[o.sum() for o in obs]]); print(f"   P {u}-{v}: {k.sum()} cells, false: expected {(1-V[k]).sum():.0f}, seen {[int(o.sum()) for o in obs]}")
    np.savez(a[1], V=V.astype(np.float32), evidence=E[0], gx=lo[0]+(np.arange(sh[0])+.5)*H, gy=lo[1]+(np.arange(sh[1])+.5)*H, gz=lo[2]+(np.arange(sh[2])+.5)*H, P=P, test=np.array(test, float))
if __name__ == "__main__": main(sys.argv[1:])
