#!/usr/bin/env python3
"""Denser reflecting spots: every echo keeps several possible directions; echoes from other phone positions that lie on the same piece of surface decide between them.
dense.py in.npz out.npz [tau] [along_m] [rounds]      in.npz from surfels.py. No knowledge of the room or the camera pictures is used."""
import sys, numpy as np, scipy.sparse as sp; from scipy.spatial import cKDTree
def run(r, tau=.25, along=.22, rounds=6, across=.03, turn=.93, nh=4, low=.4):
    S, U, P = r["S"].astype(np.float32), r["U"], r["P"]; keep = np.flatnonzero((S.max(1) > low) & (r["d"] < 2.25)); S, c, d = S[keep], r["chirp"][keep], r["d"][keep]; nb = np.argsort(-(U@U.T), 1)[:, 1:13]; top = np.all(S[:, :, None] >= S[:, nb], 2) if len(S) < 200 else np.concatenate([np.all(q[:, :, None] >= q[:, nb], 2) for q in np.array_split(S, len(S)//200+1)])
    V = np.where(top, S, -99.); h = np.argsort(-V, 1)[:, :nh]; v = np.take_along_axis(V, h, 1); ok = v > np.maximum(v[:, :1]-3*tau, low); e, k = np.nonzero(ok); u = U[h[e, k]]; s = v[e, k]; Q = P[c[e]]; X = Q+d[e][:, None]*u; prior = np.exp((s-v[e, 0])/tau); ne = len(d)
    place = np.unique(np.round(Q/.08).astype(int), axis=0, return_inverse=True)[1].ravel(); crowd = np.bincount(np.unique(np.stack([place, e]), axis=1)[0])[place]; conf = np.clip(s, 0, 3)/crowd**.7
    pr = cKDTree(X).query_pairs(along, output_type="ndarray"); a, b = pr.T; dx = X[b]-X[a]; m = ((u[a]*u[b]).sum(1) > turn) & (abs((dx*u[a]).sum(1)) < across) & (abs((dx*u[b]).sum(1)) < across+.01) & (np.linalg.norm(Q[a]-Q[b], axis=1) > .08); a, b = a[m], b[m]; A = sp.csr_matrix((np.ones(2*len(a), np.float32), (np.r_[a, b], np.r_[b, a])), shape=(len(e),)*2)
    norm = lambda x: x/np.maximum(np.bincount(e, x, ne), 1e-9)[e]; p = norm(prior)
    for _ in range(rounds): sup = A@(p*conf); p = norm(prior*(sup+.2))
    sup = A@(p*conf); val = np.clip(s, 0, 3)*p*sup; return dict(X=X, N=-u, agree=val, d=d[e], chirp=c[e], P=P, score=s, share=p, rank=k)
if __name__ == "__main__":
    q = np.load(sys.argv[1]); o = run(q, *(float(x) for x in sys.argv[3:5]), **(dict(rounds=int(sys.argv[5])) if len(sys.argv) > 5 else {})); np.savez(sys.argv[2], **o); print(sys.argv[2].split("/")[-1], len(o["X"]), "candidates")
