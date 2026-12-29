"""Overview of picture methods on the 39-stop phone scan: s21_methods_39.py real|sim. The simulation has similar, known objects."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, scan, s19_methods as M
from scipy.ndimage import gaussian_filter
from common import plt, SEQ, ORANGE, INK
gx, gy = np.arange(-.2, 1.3, .01), np.arange(.28, 1.45, .005); XX, YY = np.meshgrid(gx, gy); RMAX = 1.85
M.gx, M.gy, M.XX, M.YY, M.Rmax = gx, gy, XX, YY, RMAX; M.nT = int((M.delay(RMAX)+.002)*M.FSU)
F = np.fft.fftfreq(M.nT, 1/M.FSU); M.B = np.flatnonzero((F > 2200) & (F < 12800)); M.fb = fb = F[M.B]
gate = lambda R: np.clip((R-.22)/.05, 0, 1)*np.clip((RMAX-R)/.08, 0, 1)
POINTS = [(.25, .62, 1.), (.57, .36, .45), (1.13, 1.35, 1.8)]; LINES = [(.33, .53, .91, .11), (-.8, 1.13, 1.35, .10)]
def simulated(X, W):
    r = np.random.default_rng(4); S = POINTS+[(u, y, g) for a, b, y, g in LINES for u in np.arange(a, b, .005)]+[(r.uniform(-1.2, 1.9), r.uniform(-1.5, 1.8), r.uniform(.03, .12)) for _ in range(50)]
    S = np.array(S); Y = []
    for x in X: a, b = r.normal(size=2)*.0015; R = np.maximum(np.hypot(S[:, 0]-x-a, S[:, 1]-b), .05); Y.append(W*(np.exp(-2j*np.pi*np.outer(fb, M.delay(R)))@(S[:, 2]*gate(R)/R)))
    Y = np.array(Y); return Y+(r.normal(size=Y.shape)+1j*r.normal(size=Y.shape))*.01*abs(Y).max()
def centre(Y, G):
    for g in G: Y[g] -= Y[g].mean(0)
    return Y
def run(which):
    X, P = scan.profiles(scan.load()["1228212600o"]); G = scan.sessions(P); W = M.pulse_spectrum(scan.load()["1228212600o"][0][0])
    Y = centre(M.spectrum(scan.own_sound_removed(P)) if which == "real" else simulated(X, W), G).astype(np.complex64); T = M.backproject(Y, X); I = abs(T.sum(0)); C = M.coherence(T)
    out = [("Loudness only (not coherent)", abs(T).sum(0)), ("Backprojection (coherent)", I), ("Mild coherence weighting", I*np.sqrt(C)), ("Full coherence weighting", I*C)]
    A = np.empty((len(X), len(fb), XX.size), np.complex64)
    for n, x in enumerate(X): R = np.hypot(XX-x, YY).ravel(); A[n] = np.exp(-2j*np.pi*np.outer(fb, M.delay(R)))*W[:, None]*(gate(R)/R)
    A = centre(A, G).reshape(-1, XX.size); norm = np.sqrt((A.real**2).sum(0)+(A.imag**2).sum(0)); A /= norm; Ah = lambda r: (r.conj()@A).conj(); y = Y.ravel(); e0 = np.vdot(y, y).real
    r = y.copy(); x = np.zeros(XX.size, complex)
    for _ in range(200): c = Ah(r); k = int(abs(c).argmax()); x[k] += .4*c[k]; r = r-A[:, k]*np.complex64(.4*c[k])
    draw = lambda x: np.hypot(gaussian_filter((x/norm).real.reshape(XX.shape), (2, 1)), gaussian_filter((x/norm).imag.reshape(XX.shape), (2, 1))); draw = lambda x: gaussian_filter(abs(x/norm).reshape(XX.shape), (2, 1))
    out.append(("CLEAN", draw(x))); print(which, "CLEAN explains %.0f %%" % (100*(1-np.vdot(r, r).real/e0)))
    v = Ah(y)
    for _ in range(10): v = v/np.linalg.norm(v); v = Ah(A@v)
    L = 1.15*np.linalg.norm(v); l = .15*abs(Ah(y)).max(); x = z = np.zeros(XX.size, np.complex64); t = 1.
    for _ in range(100): g = z-Ah(A@z-y)/L; m = abs(g); xn = (g*np.maximum(1-l/L/np.maximum(m, 1e-20), 0)).astype(np.complex64); tn = (1+np.sqrt(1+4*t*t))/2; z = (xn+(t-1)/tn*(xn-x)).astype(np.complex64); x, t = xn, tn
    r = y-A@x; out.append(("Sparse reconstruction", draw(x))); print(which, "sparse explains %.0f %%" % (100*(1-np.vdot(r, r).real/e0)))
    fig, ax = plt.subplots(2, 3, figsize=(18, 10.2), layout="constrained", sharex=True, sharey=True); near = YY < 1.1
    box = dict(A=(.25, .62, .06, .05), B=(.57, .36, .06, .05), flat=(.43, .91, .12, .04), wall=(.45, 1.35, .45, .04), corner=(1.13, 1.35, .07, .05)); known = np.zeros(XX.shape, bool)
    for u, v, a, b in box.values(): known |= (abs(XX-u) < a+.04) & (abs(YY-v) < b+.03)
    for a, (n, I) in zip(ax.flat, out):
        L = 20*np.log10(I/I[near].max()+1e-9); print(f"{which} {n:30s}", {q: round(float(L[(abs(XX-u) < p) & (abs(YY-v) < w)].max())) for q, (u, v, p, w) in box.items()}, "strongest elsewhere (<110 cm)", round(float(L[near & ~known].max())))
        im = a.pcolormesh(gx*100, gy*100, L, cmap=SEQ, vmin=-20, vmax=0, shading="nearest", rasterized=True); a.set_title(n); a.set_aspect("equal"); a.grid(False); a.plot(X*100, np.full(len(X), 29.5), "^", color=INK, ms=3)
        if which == "sim":
            for u, v, _ in POINTS: a.add_patch(plt.Circle((u*100, v*100), 5, fc="none", ec=ORANGE, lw=1.3))
            for p, q, v, _ in LINES: a.add_patch(plt.Rectangle((max(p, -.19)*100, v*100-4), (q-max(p, -.19))*100, 8, fc="none", ec=ORANGE, lw=1.3))
    for a in ax[1]: a.set_xlabel("along the line [cm]")
    for a in ax[:, 0]: a.set_ylabel("distance from the phone [cm]")
    fig.suptitle("Real scan, 39 positions" if which == "real" else "Simulated scene, same 39 positions (orange: true objects)", fontsize=15); fig.colorbar(im, ax=ax, label="echo strength [dB]", shrink=.6); fig.savefig(scan.OUT/f"methods_39_{which}.png", dpi=100)
run(sys.argv[1])
