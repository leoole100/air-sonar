"""Flat PCB vs mics on a 3D-printed frame (16 mics, all within a 160 mm sphere), and build tolerance.
Assumes an open, acoustically transparent frame; a solid body would shadow and scatter."""
from s6_array_layout import *
def fp3(p, f, front, seed=1):
    """Worst false peak [dB] for 40 random steering directions (front: within 30 deg of the normal)."""
    rng = np.random.default_rng(seed); G = fib(30000); w = -20
    if front: G = G[G[:, 2] > 0]
    D = 2*np.linalg.norm(p-p.mean(0), axis=1).max()
    for _ in range(40):
        s = rng.normal(size=3); s /= np.linalg.norm(s)
        if front:
            t, a = np.deg2rad(30)*rng.uniform()**.5, rng.uniform(0, 2*np.pi); s = np.array([np.sin(t)*np.cos(a), np.sin(t)*np.sin(a), np.cos(t)])
        v = G-s; m = np.linalg.norm(v, axis=1) > 1.6*C/f/D
        w = max(w, 20*np.log10(af(p, v[m], f).max()))
    return w
def job8(a): return bearing(a[0], a[1], a[2], n=200, jitter=a[3])
if __name__ == "__main__":
    flat = np.c_[np.loadtxt(FIG/"spiral16_xy_mm.csv", delimiter=",", skiprows=1)/1e3, np.zeros(16)]
    dome = flat.copy(); dome[:, 2] = .05*(1-(np.linalg.norm(flat, axis=1)/.08)**2)
    ball = fib(16)*.08
    rng = np.random.default_rng(3); cand = []
    for _ in range(60):                                       # irregular volume: keep the best of 60
        q = rng.normal(size=(16, 3)); q *= (.08*rng.uniform(.3, 1, 16)**(1/3)/np.linalg.norm(q, axis=1))[:, None]
        if spacing(q) > .02: cand.append((fp3(q, 10e3, False), q))
    vol = min(cand, key=lambda x: x[0])[1]
    L = {"flat spiral": flat, "dome 5 cm": dome, "sphere": ball, "irregular 3D frame": vol}; A = (1e3, 8e3); U = (20e3, 40e3)
    jobs = [(p, fr, A, 0.) for p in L.values() for fr in (True, False)]
    J = (0, .1e-3, .3e-3, .5e-3, 1e-3, 2e-3); jobs += [(vol, True, b, j) for b in (A, U) for j in J]
    with Pool(6) as pool: r = pool.map(job8, jobs[::-1], chunksize=1)[::-1]
    for i, (n, p) in enumerate(L.items()):
        print(f"{n:20s} p90 front {r[2*i][1]:.1f}, all {r[2*i+1][1]:.1f} deg | false peak 40k, aimed within 30 deg, front half {fp3(p, 40e3, True):.1f} dB, any direction 10k {fp3(p, 10e3, False):.1f} 40k {fp3(p, 40e3, False):.1f} dB | gap {spacing(p)*1e3:.0f} mm")
    for k, b in enumerate(("1-8 kHz", "20-40 kHz")):
        print(b, "p90 error [deg] vs position error [mm rms per axis]:", {j*1e3: (round(r[8+6*k+i][0], 2), round(r[8+6*k+i][1], 2)) for i, j in enumerate(J)})
    print("coherent gain loss at 40 kHz [dB]:", {j*1e3: round(float(4.343*(2*np.pi*40e3/C*j)**2), 1) for j in J})
    np.savetxt(FIG/"frame16_xyz_mm.csv", vol*1e3, fmt="%.1f", delimiter=",", header="x_mm,y_mm,z_mm", comments="")
