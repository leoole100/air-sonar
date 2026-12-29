#!/usr/bin/env python3
"""Put camera path and sonar of a dataset into one room frame (metres, z up, floor = 0). align.py <id>
Needs path3d.py first. Scale and floor come from the floor and ceiling echoes, time offset from the gyroscope. Writes pings.npz and scene.npz into datasets/<id>/analysis/."""
from common_paths import DATA
import sys, numpy as np, pycolmap, dataset
from scipy.spatial.transform import Rotation as Ro
from concurrent.futures import ThreadPoolExecutor
LEVER = .13                                                              # speaker and microphone below the camera [m]
def sonar(d, A):
    t, P, r = dataset.pings(d); q = P[:, 0, ::4]; r = r[::4]; Q = q.copy(); w = 20
    def one(i): a = q[max(0, i-w):i+w+1]; Q[i] = q[i]-(np.median(a.real, 0)+1j*np.median(a.imag, 0))         # own sound: sliding median over 4 s
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, range(len(q))))
    np.savez(A/"pings.npz", t=t, r=r, q=q, Q=Q); return t, r, q, Q
def main(id):
    d = dataset.load(id); D = d["dir"]; A = D/"analysis"; A.mkdir(exist_ok=True); t, r, q, Q = sonar(d, A); print(len(t), "chirps")
    rec = pycolmap.Reconstruction(D/"sfm/global"); F = d["frames"]; I = sorted((int(i.name[:5]), i) for i in rec.images.values() if i.has_pose); row = {int(a): k for k, a in enumerate(F[:, 0])}; f = np.array([row[k] for k, _ in I])
    T = [i.cam_from_world() for _, i in I]; Rwc = np.array([x.rotation.matrix().T for x in T]); C = np.array([-R@x.translation for R, x in zip(Rwc, T)]); tc = F[f, 2]; print(len(f), "of", len(F), "pictures placed")
    Rwd = Ro.from_matrix(Rwc@np.diag([1., -1, -1])); g, ac = d["gyro"], d["accel"]; gi = np.cumsum(np.vstack([[0, 0, 0], np.diff(g[:, 0])[:, None]*(g[1:, 1:]+g[:-1, 1:])/2]), 0)
    G = lambda x: np.stack([np.interp(x, g[:, 0], gi[:, k]) for k in range(3)], 1); dt = np.diff(tc); w = (Rwd[:-1].inv()*Rwd[1:]).as_rotvec()/dt[:, None]; ok = dt < .3
    miss, off = min((float(np.sqrt((np.sum((((G(tc[1:]+o)-G(tc[:-1]+o))/dt[:, None]-w)[ok])**2, 1)).mean())), o) for o in np.arange(-.4, .4, .005)); print(f"camera time offset {off:.3f} s, gyro disagreement {miss:.3f} rad/s")
    a = np.stack([np.interp(tc+off, ac[:, 0], ac[:, k]) for k in (1, 2, 3)], 1); u = Rwd.apply(a).mean(0); u /= np.linalg.norm(u); e = np.cross(u, [1, 0, 0.]); e /= np.linalg.norm(e); B = np.stack([e, np.cross(u, e), u])
    X = [p for p in rec.points3D.values() if p.track.length() >= 4 and p.error < 1.5]; P = np.array([p.xyz for p in X])@B.T; col = np.array([p.color for p in X]); C = C@B.T; R = np.array([B@x for x in Rwc]); tc = tc+off; down = R[:, 2, 1]
    E = np.abs(Q)*r; m = (r > .4) & (r < 2.2); E = np.log(E/np.median(E[:, m], 1)[:, None]+.1); E -= np.median(E, 0); dr = r[1]-r[0]; E = np.apply_along_axis(lambda x: np.convolve(x, np.ones(5)/5, "same"), 1, E)
    def level(z, s, lag, ceil=None):                                        # mean echo level at the mirror distance of floor (or ceiling)
        h = np.interp(t+lag, tc, (C[:, 2]-z)*s+LEVER*down); h = h if ceil is None else ceil-h; k = (h > .45) & (h < 2.) & (t+lag > tc[0]) & (t+lag < tc[-1]); return E[np.flatnonzero(k), ((h[k]-r[0])/dr).astype(int)].mean() if k.sum() > 50 else -9
    zs = np.quantile(P[:, 2], .02); span = np.median(C[:, 2])-zs; best = (-9,)
    for mean in np.arange(.9, 1.7, .02):                                    # mean camera height and scale independently: the up and down movement separates them
        for s in np.geomspace(.08, 1.2, 110):
            z = np.median(C[:, 2])-mean/s; v = level(z, s, -.2)
            if v > best[0]: best = (v, z, s, -.2)
    def refine(b):
        for h in (.02, .008, .003):
            for _ in range(3):
                z0, s0, l0 = b[1:]; hm = (np.median(C[:, 2])-z0)*s0
                for dm in np.arange(-2, 3)*h:
                    for ds in np.arange(-2, 3)*h:
                        for dl in np.arange(-1, 2)*h*2:
                            s = s0*(1+ds); z = np.median(C[:, 2])-(hm+dm)/s; v = level(z, s, l0+dl)
                            if v > b[0]: b = (v, z, s, l0+dl)
        return b
    b = refine(best); v, z, s, lag = b; hh = (C[:, 2]-z)*s; print(f"floor echo: level {v:.2f}, scale {s:.4f}, sound lag {lag:.3f} s, camera height {np.quantile(hh, .02):.2f} to {np.quantile(hh, .98):.2f} m")
    H, ed = np.histogram(P[:, 2], np.arange(np.quantile(P[:, 2], .001), np.quantile(P[:, 2], .3), .02/s)); print(f"camera points: lowest dense layer {(ed[H.argmax()]+.01/s-z)*s:.2f} m, 1 % below {(np.quantile(P[:, 2], .01)-z)*s:.2f} m")
    cs = np.arange(2., 2.9, .01); cv = [level(z, s, lag, c) for c in cs]; H0 = cs[int(np.argmax(cv))]; print(f"ceiling echo: height {H0:.2f} m, level {max(cv):.2f} (typical {np.median(cv):.2f})")
    for x in (-9, 9): print("wrong time", x, "s: floor level %.2f" % level(z, s, lag+x))
    np.savez(A/"scene.npz", P=(P-[0, 0, z])*s, col=col, C=(C-[0, 0, z])*s, R=R, tc=tc, S=s, lag=lag, H=H0)
if __name__ == "__main__": main(sys.argv[1])
