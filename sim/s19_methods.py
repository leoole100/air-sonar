"""Different ways to turn the same scan into a picture: backprojection, coherence weighting, autofocus, CLEAN, sparse reconstruction.
Top row: simulated scene with known objects and the same 10 phone positions. Bottom row: the real scan."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, scan, sonar0d as s
from common import plt, SEQ, ORANGE, INK
SEP, C = .04, s.speed(20); FSU = s.FS*s.UP
gx, gy = np.arange(-.3, .9, .015), np.arange(.3, 1.3, .004); XX, YY = np.meshgrid(gx, gy); Rmax = 1.45
delay = lambda R: (2*np.sqrt(R**2+SEP**2/4)-SEP)/C
nT = int((delay(Rmax)+.002)*FSU); F = np.fft.fftfreq(nT, 1/FSU); B = np.flatnonzero((F > 2200) & (F < 12800)); fb = F[B]
def spectrum(P):
    """Echo spectra per stop, between 25 cm and Rmax; what is equal at all stops is removed (mean)."""
    t = np.arange(nT)/FSU-.002; r = t*C/2; g = np.clip((r-.22)/.05, 0, 1)*np.clip((Rmax-r)/.08, 0, 1); Q = P[:, :nT]*g; Q = Q-Q.mean(0); return np.fft.fft(Q, axis=1)[:, B]*np.exp(2j*np.pi*fb*.002)
def pulse_spectrum(d):
    s.set_profile(d); w = .5-.5*np.cos(2*np.pi*(fb-s.F0)/(s.F1-s.F0))
    if d.get("eq") == "full": H = abs(np.array([np.sum(np.array(d["ir"])*np.exp(-2j*np.pi*f*np.arange(len(d["ir"]))/s.FS)) for f in fb]))**2; w = w*H/(H+.01*H.max())
    return w/w.sum()*nT                                                                  # so that an echo of strength 1 has height 1
def dictionary(X, W, dr=None):
    dr = np.zeros(len(X)) if dr is None else dr; A = np.empty((len(X), len(fb), XX.size), np.complex64)
    for n, x in enumerate(X): R = np.hypot(XX-x, YY).ravel()+dr[n]; A[n] = np.exp(-2j*np.pi*np.outer(fb, delay(R)))*W[:, None]/R
    return A
def flat(A): A = A-A.mean(0); A = A.reshape(-1, A.shape[2]); n = np.sqrt((abs(A)**2).sum(0)); return A, n
def backproject(Y, X, dr=None):
    dr = np.zeros(len(X)) if dr is None else dr; T = np.empty((len(X),)+XX.shape, complex); nf = 4096*2; df = fb[1]-fb[0]
    for n, x in enumerate(X):
        z = np.zeros(nf, complex); z[:len(fb)] = Y[n]; q = np.fft.ifft(z)*nf/nT; R = np.hypot(XX-x, YY)+dr[n]; t = delay(R); k = (t*df*nf) % nf; a = k.astype(int); u = k-a
        T[n] = (q[a]*(1-u)+q[(a+1) % nf]*u)*np.exp(2j*np.pi*fb[0]*t)*YY
    return T
def coherence(T): return abs(T.sum(0))**2/(len(T)*(abs(T)**2).sum(0)+1e-30)
def autofocus(Y, X, sd=.003, sweeps=4):
    """Small distance corrections per stop that make the picture sharpest; corrections far beyond sd are penalised."""
    dr = np.zeros(len(X)); T = backproject(Y, X); D = np.arange(-.008, .0081, .001); sharp = lambda I: np.log((abs(I)**4).sum()/(abs(I)**2).sum()**2)
    G = [backproject(Y, X, np.full(len(X), v)) for v in D]
    for _ in range(sweeps):
        for n in range(len(X)):
            rest = T.sum(0)-T[n]; v = [sharp(rest+g[n])-.5*(e/sd)**2*.1 for g, e in zip(G, D)]; j = int(np.argmax(v)); dr[n] = D[j]; T[n] = G[j][n]
    fit = np.polyfit(X, dr, 1); dr = dr-np.polyval(fit, X); return dr, backproject(Y, X, dr)
def clean(Y, A, norm, n=80, gain=.4):
    r = (Y-Y.mean(0)).ravel().astype(np.complex64); x = np.zeros(A.shape[1], complex); e0 = np.vdot(r, r).real
    for _ in range(n):
        c = (A.conj().T@r)/norm; k = int(abs(c).argmax()); x[k] += gain*c[k]/norm[k]; r = r-A[:, k]*gain*c[k]/norm[k]
    return x, 1-np.vdot(r, r).real/e0
def sparse(Y, A, norm, lam=.22, it=160):
    y = (Y-Y.mean(0)).ravel().astype(np.complex64); An = A/norm; v = np.random.default_rng(0).normal(size=A.shape[1]).astype(np.complex64)
    for _ in range(12): v = An.conj().T@(An@v); L = np.linalg.norm(v); v /= L
    x = z = np.zeros(A.shape[1], np.complex64); t = 1; l = lam*abs(An.conj().T@y).max(); L *= 1.1
    for _ in range(it):
        g = z-(An.conj().T@(An@z-y))/L; m = abs(g); xn = g*np.maximum(1-l/L/np.maximum(m, 1e-20), 0); tn = (1+np.sqrt(1+4*t*t))/2; z = xn+(t-1)/tn*(xn-x); x, t = xn, tn
    r = y-An@x; return x/norm, 1-np.vdot(r, r).real/np.vdot(y, y).real
def blur(x):
    """Draw single points as small 2 cm spots."""
    M = abs(x.reshape(XX.shape)); kx = np.exp(-.5*(np.arange(-4, 5)*.015/.012)**2); ky = np.exp(-.5*(np.arange(-12, 13)*.004/.010)**2)
    return np.apply_along_axis(np.convolve, 1, np.apply_along_axis(np.convolve, 0, M, ky, "same"), kx, "same")
def spots(I, floor=-16, count=9):
    J = I.copy(); out = []
    for _ in range(count):
        i, k = np.unravel_index(J.argmax(), J.shape); v = 20*np.log10(J[i, k]/I.max()+1e-12)
        if v < floor: break
        out.append((round(gx[k]*100), round(gy[i]*100), round(v))); J[np.hypot(XX-gx[k], YY-gy[i]) < .06] = 0
    return out
TRUE = [(.24, .62, 1.), (.34, .72, .5), (.05, .50, .35), (.62, .85, .5)]
def simulated(X, W, seed=4, err=.002):
    r = np.random.default_rng(seed); Y = np.zeros((len(X), len(fb)), complex); far = [(r.uniform(-1.2, 1.6), r.uniform(-1.3, 1.6), r.uniform(.02, .10)) for _ in range(30)]
    for n, x in enumerate(X):
        a, b = r.normal(size=2)*err
        for u, v, g in TRUE+far:
            R = np.hypot(u-x-a, v-b)
            if .25 < R < Rmax: Y[n] += g*W*np.exp(-2j*np.pi*fb*delay(R))/R
    return Y+(r.normal(size=Y.shape)+1j*r.normal(size=Y.shape))*.02*abs(Y).max()
def methods(Y, X, W):
    T = backproject(Y-Y.mean(0), X); I = abs(T.sum(0)); out = [("Backprojection", I), ("Coherence weighting", I*coherence(T))]
    dr, Tf = autofocus(Y-Y.mean(0), X); If = abs(Tf.sum(0)); print("  autofocus corrections [mm]:", np.round(dr*1000, 1).tolist(), " peak gain %.2f dB" % (20*np.log10(If.max()/I.max()))); out.append(("Autofocus + coherence", If*coherence(Tf)))
    A, norm = flat(dictionary(X, W, dr)); x, e = clean(Y, A, norm); out.append(("Autofocus + CLEAN", blur(x))); x, e2 = sparse(Y, A, norm); out.append(("Autofocus + sparse", blur(x))); print("  explained energy: CLEAN %.0f %%, sparse %.0f %%" % (100*e, 100*e2)); return out
if __name__ == "__main__":
    G = scan.load(); k = [q for q in G if G[q][0][0].get("scene") == "free"][-1]; X, P = scan.profiles(G[k]); d = G[k][0][0]; W = pulse_spectrum(d); fig, ax = plt.subplots(2, 5, figsize=(21, 9), layout="constrained", sharex=True, sharey=True)
    for row, (name, Y) in enumerate((("Simulated", simulated(X, W)), ("Real", spectrum(P)))):
        print(name)
        for a, (t, I) in zip(ax[row], methods(Y, X, W)):
            print(f"  {t:24s}", spots(I)); im = a.pcolormesh(gx*100, gy*100, 20*np.log10(I/I.max()+1e-9), cmap=SEQ, vmin=-20, vmax=0, shading="nearest", rasterized=True); a.set(title=f"{name}: {t}", aspect="equal"); a.grid(False); a.plot(X*100, np.full(len(X), 31.5), "^", color=INK, ms=4)
            if row == 0:
                for u, v, g in TRUE: a.add_patch(plt.Circle((u*100, v*100), 4, fc="none", ec=ORANGE, lw=1.4))
    for a in ax[1]: a.set_xlabel("along the line [cm]")
    for a in ax[:, 0]: a.set_ylabel("distance from the phone [cm]")
    fig.colorbar(im, ax=ax, label="echo strength [dB]", shrink=.6); fig.savefig(scan.OUT/"methods.png", dpi=110)
