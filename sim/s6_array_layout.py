"""Which mic layout for a PCB? All fit in a 160 mm circle/sphere unless stated.
Bearing test: far-field source, 1-8 kHz, equal-power diffuse reverberation + noise at 10 dB SNR.
Not modelled: sound shadowing/scattering by the board itself."""
from common import *
from multiprocessing import Pool
R = .08
def ring(n, r=R): a = 2*np.pi*np.arange(n)/n; return np.c_[r*np.cos(a), r*np.sin(a), 0*a]
def spacing(p): d = np.linalg.norm(p[:, None]-p[None], axis=-1); return d[np.triu_indices(len(p), 1)].min()
def af(p, U, f): return abs(np.exp(2j*np.pi*f/C*(U@p.T)).mean(-1))
def psl(p, f, umax=1.5, step=.02):
    """Highest false peak [dB] for a planar array, any steering up to |u|=umax-1 (30 deg)."""
    g = np.arange(-umax, umax+step/2, step); u, v = np.meshgrid(g, g[g >= 0]); r = np.hypot(u, v)
    D = 2*np.linalg.norm(p[:, :2], axis=1).max(); m = (r < umax) & (r > 1.3*C/f/D)
    return 20*np.log10(af(p, np.c_[u[m], v[m], 0*u[m]], f).max()) if m.any() else np.nan
def spiral(n=16, r=R, tries=250, seed=0):
    """Random search over jittered sunflower spirals: lowest worst-case false peak at 10 and 40 kHz."""
    rng = np.random.default_rng(seed); best = (9, None); k = np.arange(n)
    for _ in range(tries):
        rr = r*((k+rng.uniform(.2, 1))/n)**rng.uniform(.4, .9); a = k*rng.uniform(1, 3.1)+rng.normal(size=n)*.15
        p = np.c_[rr*np.cos(a), rr*np.sin(a), 0*a]; p *= r/np.linalg.norm(p, axis=1).max()
        if spacing(p) < .008*r/R: continue
        s = max(psl(p, 40e3, step=.03), psl(p, 10e3, step=.03))
        if s < best[0]: best = (s, p)
    return best
def fib(n):
    k = np.arange(n)+.5; z = 1-2*k/n; a = np.pi*(1+5**.5)*k; s = np.sqrt(1-z*z)
    return np.c_[s*np.cos(a), s*np.sin(a), z]
def bearing(p, front, band=(1e3, 8e3), n=300, seed=5, snaps=4, nf=40, jitter=0.):
    """Median and 90th-percentile error [deg]: phase-only steered power, coarse grid + local refinement."""
    rng = np.random.default_rng(seed); p = p-p.mean(0)
    true = p+np.random.default_rng(seed+1).normal(size=p.shape)*jitter   # built positions differ from the assumed ones
    F = np.linspace(*band, nf)*(1+rng.uniform(-.4, .4, nf)*(band[1]-band[0])/nf/band[1])
    D = 2*np.linalg.norm(p, axis=1).max(); G = fib(int(np.clip(12.6/(.35*C/band[1]/D)**2, 3000, 25000)))
    if front: G = G[G[:, 2] > .02]
    S = rng.normal(size=(n, 3)); S /= np.linalg.norm(S, axis=1)[:, None]
    if front: S[:, 2] = np.maximum(abs(S[:, 2]), .17); S /= np.linalg.norm(S, axis=1)[:, None]   # >10 deg off the board plane
    E = rng.normal(size=(n, 40, 3)); E /= np.linalg.norm(E, axis=2)[..., None]
    cn = lambda *q: (rng.normal(size=q)+1j*rng.normal(size=q))/2**.5
    P = np.zeros((n, len(G)), np.float32); X = []
    for f in F:
        sf = lambda d, q=p: np.exp(-2j*np.pi*f/C*(d@q.T))
        x = cn(n, snaps, 1)*sf(S, true)[:, None]+np.einsum("nse,nem->nsm", cn(n, snaps, 40), sf(E, true))/40**.5+cn(n, snaps, len(p))*.316
        x = (x/abs(x)).astype(np.complex64); X.append(x)
        y = x.reshape(-1, len(p)).conj()@sf(G).astype(np.complex64).T
        P += (y.real**2+y.imag**2).reshape(n, snaps, -1).sum(1)
    X = np.array(X); best = G[P.argmax(1)]; h = (12.6/(len(G)*(2 if front else 1)))**.5
    for _ in range(3):                                         # local search, shrinking step
        t1 = np.cross(best, np.where(abs(best[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]])); t1 /= np.linalg.norm(t1, axis=1)[:, None]
        t2 = np.cross(best, t1); w = np.linspace(-h, h, 9); wa, wb = [q.ravel() for q in np.meshgrid(w, w)]
        Q = best[:, None]+wa[None, :, None]*t1[:, None]+wb[None, :, None]*t2[:, None]; Q /= np.linalg.norm(Q, axis=2)[..., None]
        L = 0
        for f, x in zip(F, X): L = L+(abs(x.conj()@np.exp(-2j*np.pi*f/C*(Q@p.T)).transpose(0, 2, 1))**2).sum(1)
        best = Q[np.arange(n), L.argmax(1)]; h /= 4
    err = np.rad2deg(np.arccos(np.clip((best*S).sum(1), -1, 1)))
    return np.median(err), np.percentile(err, 90)
def job(a): return bearing(*a)
def srch(a): return spiral(*a)
if __name__ == "__main__":
    with Pool(4) as pool:
        A = pool.map(srch, [(16, .08, 200, s) for s in range(4)]); S16 = min(A, key=lambda x: x[0])[1]
        q = (np.arange(4)-1.5)*.16/2**.5/3; gx, gy = np.meshgrid(q, q); e = .16/3**.5/2
        cube = np.array([[x, y, z] for x in (-e, e) for y in (-e, e) for z in (-e, e)])
        mast = S16.copy(); i = np.argsort(-np.linalg.norm(S16, axis=1))[[0, 3, 6, 9]]; mast[i, 2] = .05
        LAY = {"line, 16": np.c_[np.linspace(-R, R, 16), np.zeros((16, 2))], "ring, 8": ring(8), "ring, 16": ring(16),
               "4x4 grid": np.c_[gx.ravel(), gy.ravel(), 0*gx.ravel()], "spiral, 16": S16, "spiral, 16, 100 mm": S16*.05/.08,
               "cube, 8": cube, "spiral, 4 of 16 raised 5 cm": mast,
               "spiral 16 + 4 extra raised 5 cm": np.r_[S16, ring(4, .06)+[0, 0, .05]]}
        jobs = [(p, fr) for p in LAY.values() for fr in (True, False)]; res = pool.map(job, jobs, chunksize=1)
    print(f"{'layout':32s} min gap | front half only: med/p90 | all directions: med/p90 | false peak 5k 10k 20k 40k dB")
    for k, (n, p) in enumerate(LAY.items()):
        fl = np.ptp(p[:, 2]) == 0 and "line" not in n
        ps = " ".join(f"{psl(p, f):6.1f}" for f in (5e3, 10e3, 20e3, 40e3)) if fl else "-"
        a, b = res[2*k], res[2*k+1]; print(f"{n:32s} {spacing(p)*1e3:5.1f}mm | {a[0]:5.1f} {a[1]:6.1f} | {b[0]:5.1f} {b[1]:6.1f} | {ps}")
    np.savetxt(FIG/"spiral16_xy_mm.csv", S16[:, :2]*1e3, fmt="%.2f", delimiter=",", header="x_mm,y_mm", comments="")
    show = ["line, 16", "ring, 16", "4x4 grid", "spiral, 16"]; g = np.linspace(-1, 1, 301); u, v = np.meshgrid(g, g)
    fig, ax = plt.subplots(3, 4, figsize=(10, 7.8), layout="constrained")
    for j, n in enumerate(show):
        p = LAY[n]; ax[0, j].plot(*p[:, :2].T*1e3, "o", color=BLUE, ms=6); ax[0, j].set(title=n, xlim=(-90, 90), ylim=(-90, 90), aspect="equal", xlabel="mm")
        for i, f in ((1, 10e3), (2, 40e3)):
            d = 20*np.log10(af(p, np.stack([u, v, 0*u], -1), f)+1e-6); d[np.hypot(u, v) > 1] = np.nan
            im = ax[i, j].pcolormesh(u, v, d, cmap=SEQ, vmin=-25, vmax=0, rasterized=True); ax[i, j].grid(False)
            ax[i, j].set(aspect="equal", xticks=[-1, 0, 1], yticks=[-1, 0, 1]); ax[i, j].set_xlabel("sin(angle), left-right")
    ax[1, 0].set_ylabel("10 kHz\nsin(angle), up-down"); ax[2, 0].set_ylabel("40 kHz\nsin(angle), up-down")
    fig.colorbar(im, ax=ax[1:], label="response, aimed straight ahead [dB]", shrink=.7); fig.savefig(FIG/"6_array_layout.png"); print("wrote figures/6_array_layout.png")
