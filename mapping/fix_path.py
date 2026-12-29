#!/usr/bin/env python3
"""Repair the bent stretch of B's camera path with positions found in A's model, then refit up, floor, scale and sound delay from accelerometer and floor echo.
fix_path.py A B start end   -> datasets/B/analysis/scene.npz (repaired, metric), datasets/A/analysis/link_B.npz (A's frame -> this frame)"""
from common_paths import DATA
import sys, numpy as np, pycolmap, dataset; from pathlib import Path; from scipy.spatial.transform import Rotation as Ro
D = DATA; a, b, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); X = D/b/"analysis"
def rigid(p, q): mp, mq = p.mean(0), q.mean(0); U, S, V = np.linalg.svd((p-mp).T@(q-mq)); E = np.diag([1, 1, np.sign(np.linalg.det(U@V))]); R = U@E@V; s = (S*np.diag(E)).sum()/((q-mq)**2).sum(); return s, R, mp-s*R@mq
l = np.load(X/f"link_{a}.npz"); s, R, t = float(l["s"]), l["R"], l["t"]; o = np.load(X/"scene_bent.npz"); n = np.load(X/f"scene_in_{a}.npz"); tc = o["tc"]; C, Rc = s*o["C"]@R.T+t, np.einsum("ij,njk->nik", R, o["R"]); P = s*o["P"]@R.T+t; seg = (tc > lo) & (tc < hi)
k = (n["tc"] > lo) & (n["tc"] < hi) & (n["inl"] >= 40); i = np.searchsorted(tc, n["tc"][k]-1e-6); s1, R1, t1 = rigid(n["C"][k], C[i]); e = np.linalg.norm(s1*C[i]@R1.T+t1-n["C"][k], axis=1); u = e < 3*np.median(e); s1, R1, t1 = rigid(n["C"][k][u], C[i][u]); e = np.linalg.norm(s1*C[i]@R1.T+t1-n["C"][k], axis=1)
da = np.degrees((Ro.from_matrix(R1@Rc[i])*Ro.from_matrix(n["R"][k]).inv()).magnitude()); print(f"stretch {lo}-{hi} s: {k.sum()} reference positions, scale {s1:.3f}, left over: position {100*np.median(e):.1f} cm (90 %: {100*np.quantile(e, .9):.1f}), direction {np.median(da):.2f} deg")
C[seg] = s1*C[seg]@R1.T+t1; Rc[seg] = np.einsum("ij,njk->nik", R1, Rc[seg])
rec = pycolmap.Reconstruction(D/b/"sfm/global"); F = dataset.load(b)["frames"]; I = sorted((int(q.name[:5]), q.image_id) for q in rec.images.values() if q.has_pose); inside = {i for (_, i), q in zip(I, seg) if q}; pts = [p for p in rec.points3D.values() if p.track.length() >= 4 and p.error < 1.5]; assert len(pts) == len(P); w = np.array([np.mean([q.image_id in inside for q in p.track.elements]) for p in pts]); mv = w > .5; P[mv] = s1*P[mv]@R1.T+t1; print(f"{mv.sum()} of {len(P)} camera points move along")
ac = dataset.load(b)["accel"]; acc = np.stack([np.interp(tc, ac[:, 0], ac[:, q]) for q in (1, 2, 3)], 1); up = Ro.from_matrix(Rc@np.diag([1., -1, -1])).apply(acc).mean(0); up /= np.linalg.norm(up); ax = np.cross(up, [0, 0, 1.]); W = Ro.from_rotvec(ax/np.linalg.norm(ax)*np.arcsin(np.linalg.norm(ax))).as_matrix(); print("tilt correction %.2f deg" % np.degrees(np.arcsin(np.linalg.norm(ax)))); C, P, Rc = C@W.T, P@W.T, np.einsum("ij,njk->nik", W, Rc)
q = np.load(X/"pings.npz"); T, r = q["t"], q["r"]; E = abs(q["Q"])*r; m = (r > .4) & (r < 2.2); E = np.log(E/np.median(E[:, m], 1)[:, None]+.1); E -= np.median(E, 0); E = np.apply_along_axis(lambda x: np.convolve(x, np.ones(5)/5, "same"), 1, E); dr = r[1]-r[0]; down = Rc[:, 2, 1]
def level(z, s, lag, ceil=None, own=None):
    h = np.interp(T+lag, tc, (C[:, 2]-z)*s+.13*down); h = h if ceil is None else ceil-h; k = (h > .45) & (h < 2.) & (T+lag > tc[0]) & (T+lag < tc[-1]); return E[np.flatnonzero(k), ((h[k]-r[0])/dr).astype(int)].mean()
best = max((level(z, s, g), z, s, g) for z in np.arange(-.12, .121, .02) for s in np.arange(.9, 1.06, .01) for g in (-.2, -.16, -.13, -.1))
for h in (.01, .004, .0015): 
    for _ in range(3): best = max((level(best[1]+x*h, best[2]+y*h, best[3]+g*h*2), best[1]+x*h, best[2]+y*h, best[3]+g*h*2) for x in range(-2, 3) for y in range(-2, 3) for g in (-1, 0, 1))
v, z, s2, lag = best; cs = np.arange(2., 2.9, .01); cv = [level(z, s2, lag, c) for c in cs]; print(f"floor echo level {v:.3f}; scale against recording {a}: {s2:.4f}, sound delay {lag:.3f} s, ceiling {cs[int(np.argmax(cv))]:.2f} m (level {max(cv):.2f})")
shift = np.array([0, 0, -z*s2]); np.savez(X/"scene.npz", P=s2*P+shift, col=o["col"], C=s2*C+shift, R=Rc, tc=tc, S=0, lag=lag, H=cs[int(np.argmax(cv))]); np.savez(D/a/f"analysis/link_{b}.npz", s=s2, R=W, t=shift)
