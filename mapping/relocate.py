#!/usr/bin/env python3
"""Find the pictures of recording B in the finished camera model of recording A (instead of trusting B's own model). relocate.py A B
Writes datasets/B/analysis/scene_in_A.npz in A's metric frame: C, R, tc, inl (matching details per picture)."""
from common_paths import DATA
import sys, sqlite3, numpy as np, pycolmap, cv2, dataset; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor; from scipy.spatial.transform import Rotation as Ro
D = DATA
def unit(x): x = x.astype(np.float32); return x/np.linalg.norm(x, axis=1, keepdims=True)
def match(p, q):
    S = p@q.T; j = S.argmax(1); i = np.arange(len(p)); one = S[i, j]; S[i, j] = -1; two = S.max(1); k = (2-2*one) < .75**2*(2-2*two); return list(zip(i[k].tolist(), j[k].tolist()))
def main(a, b):
    cv2.setNumThreads(1); db = {i: sqlite3.connect(f"file:{D/i/'sfm/db.db'}?mode=ro", uri=True) for i in (a, b)}; lk = np.load(D/b/f"analysis/link_{a}.npz"); zA, zB = np.load(D/a/"analysis/scene.npz"), np.load(D/b/"analysis/scene.npz")
    rA, rB = (pycolmap.Reconstruction(D/i/"sfm/global") for i in (a, b)); IA = sorted((int(i.name[:5]), i) for i in rA.images.values() if i.has_pose); IB = sorted((int(i.name[:5]), i) for i in rB.images.values() if i.has_pose)
    T = IA[0][1].cam_from_world(); Rw = T.rotation.matrix().T; B = zA["R"][0]@Rw.T; s = float(zA["S"]); o = zA["C"][0]+s*B@(Rw@T.translation); world = lambda x: s*x@B.T+o
    good = {k: p for k, p in rA.points3D.items() if p.track.length() >= 4 and p.error < 1.5}
    def desc(i, im): n, w, q = db[i].execute("select rows, cols, data from descriptors where image_id=?", (im.image_id,)).fetchone(); return np.frombuffer(q, np.uint8).reshape(n, w)
    def kp(i, im): n, w, q = db[i].execute("select rows, cols, data from keypoints where image_id=?", (im.image_id,)).fetchone(); return np.frombuffer(q, np.float32).reshape(n, w)[:, :2]
    KA = []
    for q in range(0, len(IA), 4):
        im = IA[q][1]; u = [(j, p.point3D_id) for j, p in enumerate(im.points2D) if p.has_point3D() and p.point3D_id in good]
        if len(u) > 80: j, x = map(list, zip(*u)); KA.append((zA["C"][q], zA["R"][q], unit(desc(a, im)[j]), world(np.array([good[y].xyz for y in x]))))
    CA, FA = np.array([k[0] for k in KA]), np.array([k[1][:, 2] for k in KA]); s0, R0, t0 = lk["s"], lk["R"], lk["t"]; CB = s0*zB["C"]@R0.T+t0; RB = np.einsum("ij,njk->nik", R0, zB["R"]); cam = list(rB.cameras.values())[0].params; K = np.array([[cam[0], 0, cam[1]], [0, cam[0], cam[2]], [0, 0, 1.]]); dist = np.array([cam[3], 0, 0, 0.])
    data = [(unit(desc(b, im)[:4000]), kp(b, im)[:4000]) for _, im in IB]; print(len(KA), "reference pictures,", len(data), "to place", flush=True)
    def one(i):
        d, uv = data[i]; c = np.linalg.norm(CA-CB[i], axis=1)+1.2*(1-FA@RB[i][:, 2]); pick = np.argsort(c)[:5].tolist()+np.argsort(c)[8:40:12].tolist(); X, U = [], [];
        for k in pick: g = match(KA[k][2], d); X += [KA[k][3][x] for x, _ in g]; U += [uv[y] for _, y in g]
        if len(X) < 15: return None
        X, U = np.array(X, np.float64), np.array(U, np.float64); ok, rv, tv, inl = cv2.solvePnPRansac(X, U, K, dist, iterationsCount=400, reprojectionError=4., confidence=.9999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 12: return None
        k = inl[:, 0]; rv, tv = cv2.solvePnPRefineLM(X[k], U[k], K, dist, rv, tv); R = cv2.Rodrigues(rv)[0].T; return -R@tv[:, 0], R, len(set(map(tuple, U[k].round(1))))
    with ThreadPoolExecutor(5) as ex: res = list(ex.map(one, range(len(data))))
    k = np.array([r is not None and r[2] >= 25 for r in res]); tc = zB["tc"]; C, R, n, tt = np.array([r[0] for r, q in zip(res, k) if q]), np.array([r[1] for r, q in zip(res, k) if q]), np.array([r[2] for r, q in zip(res, k) if q]), tc[k]; print(k.sum(), "of", len(k), "placed, details per picture (10/50 %)", np.quantile(n, (.1, .5)).round())
    g = dataset.load(b)["gyro"]; gi = np.cumsum(np.vstack([[0, 0, 0], np.diff(g[:, 0])[:, None]*(g[1:, 1:]+g[:-1, 1:])/2]), 0); G = lambda q: np.stack([np.interp(q, g[:, 0], gi[:, j]) for j in range(3)], 1)
    keep = np.arange(len(tt)); F = np.diag([1., -1, -1])
    for _ in range(3): rd = Ro.from_matrix(R[keep]@F); e = np.degrees(np.linalg.norm(G(tt[keep][1:])-G(tt[keep][:-1])-(rd[:-1].inv()*rd[1:]).as_rotvec(), axis=1)); v = np.linalg.norm(np.diff(C[keep], axis=0), axis=1)/np.diff(tt[keep]); bad = (e > 5) | (v > 1.3); both = np.r_[bad, False] & np.r_[False, bad]; keep = keep[~both]
    print(f"gyro check: typical {np.median(e):.2f} deg, {int((e > 5).sum())} steps over 5 deg, {int((v > 1.3).sum())} jumps over 1.3 m/s; largest gap {np.diff(tt[keep]).max():.2f} s"); off = np.linalg.norm(C-CB[k], axis=1); print("moved against B's own path [cm], every 5 s:", [round(100*float(np.median(off[(tt >= q) & (tt < q+5)]))) if ((tt >= q) & (tt < q+5)).any() else None for q in range(0, int(tt[-1]), 5)])
    np.savez(D/b/f"analysis/scene_in_{a}.npz", C=C[keep], R=R[keep], tc=tt[keep], inl=n[keep])
main(*sys.argv[1:3])
