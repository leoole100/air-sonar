#!/usr/bin/env python3
"""Compare a finished map with the camera: do likely surfaces lie on surfaces the camera saw, or in space it looked through? check_camera.py outname
The camera is used for nothing else than this check (and for the path of the phone)."""
from common_paths import DATA
import sys, numpy as np; from scipy.spatial import cKDTree
def camera_truth(z, g):
    """surface: within 6 cm of two camera points; empty: crossed by at least 3 lines of sight."""
    C, P, R = z["C"], z["P"], z["R"]; sh = tuple(len(a) for a in g); o = np.array([a[0] for a in g]); h = g[0][1]-g[0][0]; n = np.zeros(int(np.prod(sh)), np.int32); Q = P[np.random.default_rng(0).permutation(len(P))[:12000]]
    for i in range(0, len(C), 6):
        v = (Q-C[i])@R[i]; k = (v[:, 2] > .2) & (abs(v[:, 0]) < .35*v[:, 2]) & (abs(v[:, 1]) < .6*v[:, 2]); q, v = Q[k], v[k]
        if not len(q): continue
        key = np.unique((v[:, :2]/v[:, 2:]*14).astype(int), axis=0, return_inverse=True)[1].ravel(); near = np.full(key.max()+1, np.inf); np.minimum.at(near, key, v[:, 2]); q = q[v[:, 2] < near[key]*1.15]; L = np.linalg.norm(q-C[i], axis=1)      # only the nearest things in every direction
        for s in np.arange(.1, 3, .04): w = s < L-.12; j = np.floor((C[i]+(q[w]-C[i])*(s/L[w])[:, None]-o)/h+.5).astype(int); j = j[np.all((j >= 0) & (j < sh), 1)]; np.add.at(n, np.unique(np.ravel_multi_index(j.T, sh)), 1)
    d = cKDTree(P).query(np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3), k=2)[0]; surface = d[:, 1] < .06; return surface.reshape(sh), ((n >= 3) & ~surface & (d[:, 0] > .1)).reshape(sh)
if __name__ == "__main__":
    O = DATA/sys.argv[1]; m, z = np.load(O/"map.npz"), np.load(O/"scene.npz"); g = [m[a] for a in ("gx", "gy", "gz")]; V = m["V"]; surface, empty = camera_truth(z, g); G = np.stack(np.meshgrid(*g, indexing="ij"), -1); band = (G[..., 2] > .2) & (G[..., 2] < 2.2); reach = band & (cKDTree(m["P"]).query(G)[0] < 1.3)
    print(f"any place within reach: on a surface {100*surface[reach].mean():.0f} %, in empty space {100*empty[reach].mean():.0f} %")
    for u, v in ((.3, .5), (.5, .7), (.7, .85), (.85, .95), (.95, 1.)): k = band & (V >= u) & (V < v); print(f"P {u}-{v}: {k.sum()} cells, on a surface {100*surface[k].mean():.0f} %, in empty space {100*empty[k].mean():.0f} %")
