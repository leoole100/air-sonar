#!/usr/bin/env python3
"""Place dataset B in the room frame of dataset A through picture details seen in both. link.py A B  -> datasets/B/analysis/link_A.npz (s, R, t: x_A = s R x_B + t)
The pictures only give the position of the two paths relative to each other; they do not enter the sound map."""
from common_paths import DATA
import sys, sqlite3, numpy as np, pycolmap, cv2; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
D = DATA
def load(id, step):
    W = D/id; rec = pycolmap.Reconstruction(W/"sfm/global"); z = np.load(W/"analysis/scene.npz"); I = sorted((int(i.name[:5]), i) for i in rec.images.values() if i.has_pose)
    T = I[0][1].cam_from_world(); Rw = T.rotation.matrix().T; B = z["R"][0]@Rw.T; s = float(z["S"]); c = -Rw@T.translation; o = z["C"][0]-s*B@c; db = sqlite3.connect(f"file:{W/'sfm/db.db'}?mode=ro", uri=True); out = []
    chk = I[-1][1].cam_from_world(); assert np.allclose(s*B@(-chk.rotation.matrix().T@chk.translation)+o, z["C"][-1], atol=1e-6)
    for k, im in I[::step]:
        n, w, b = db.execute("select rows, cols, data from descriptors where image_id=?", (im.image_id,)).fetchone(); d = np.frombuffer(b, np.uint8).reshape(n, w); u = [(j, p.point3D_id) for j, p in enumerate(im.points2D) if p.has_point3D() and rec.points3D[p.point3D_id].track.length() >= 4]
        if len(u) > 50: j, q = map(list, zip(*u)); out.append((k, d[j].astype(np.float32), np.array([s*B@rec.points3D[x].xyz+o for x in q])))
    return out
def rigid(a, b):                                                            # b -> a
    ma, mb = a.mean(0), b.mean(0); U, S, V = np.linalg.svd((a-ma).T@(b-mb)); E = np.diag([1, 1, np.sign(np.linalg.det(U@V))]); R = U@E@V; s = (S*np.diag(E)).sum()/((b-mb)**2).sum(); return s, R, ma-s*R@mb
def main(a, b):
    cv2.setNumThreads(1); A, B = load(a, 14), load(b, 14); print(len(A), "x", len(B), "pictures")
    def one(q):
        i, j = q; m = cv2.BFMatcher().knnMatch(B[j][1], A[i][1], k=2); g = [(x.trainIdx, x.queryIdx) for x, y in m if x.distance < .75*y.distance]; return (i, j, A[i][2][[x for x, _ in g]], B[j][2][[y for _, y in g]]) if len(g) >= 12 else None
    with ThreadPoolExecutor(4) as ex: M = [x for x in ex.map(one, [(i, j) for i in range(len(A)) for j in range(len(B))]) if x]
    X, Y = np.concatenate([m[2] for m in M]), np.concatenate([m[3] for m in M]); G = np.concatenate([np.full(len(m[2]), k) for k, m in enumerate(M)]); rng = np.random.default_rng(0); best = (0,); print(len(M), "picture pairs,", len(X), "candidate details")
    for _ in range(6000):
        k = np.flatnonzero(G == G[rng.integers(len(X))]); k = rng.choice(k, 4, replace=False) if rng.random() < .7 else rng.choice(len(X), 4, replace=False); s, R, t = rigid(X[k], Y[k])
        if not .85 < s < 1.18: continue
        n = (np.linalg.norm(s*Y@R.T+t-X, axis=1) < .05).sum()
        if n > best[0]: best = (n, s, R, t)
    n, s, R, t = best
    for lim in (.05, .04, .03, .03): e = np.linalg.norm(s*Y@R.T+t-X, axis=1); k = e < lim; s, R, t = rigid(X[k], Y[k])
    e = np.linalg.norm(s*Y@R.T+t-X, axis=1); k = e < .04; print(f"{k.sum()} details agree ({100*k.mean():.0f} %) in {len(set(G[k]))} picture pairs, median error {1000*np.median(e[k]):.0f} mm, spread {np.ptp(X[k], 0).round(2)} m")
    print(f"scale between the recordings {s:.4f} (1 = both sonar scales agree), tilt {np.degrees(np.arccos(R[2, 2])):.2f} deg, turn {np.degrees(np.arctan2(R[1, 0], R[0, 0])):.1f} deg, height difference {100*(t[2]+(s-1)*1.):.1f} cm")
    np.savez(D/b/f"analysis/link_{a}.npz", s=s, R=R, t=t)
main(*sys.argv[1:3])
