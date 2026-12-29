"""Passive radar with a loudspeaker playing noise-like music: find a walking person.
Target is ASSUMED 35 dB below the direct sound; reference recording has 40 dB SNR."""
from common import *
from scipy.linalg import solve_toeplitz
from scipy.signal import fftconvolve
FS, T = 24000, .25; N = int(FS*T); rng = np.random.default_rng(4)
P = 6000                                                   # guard samples
n = N+2*P; f = np.fft.rfftfreq(n, 1/FS)
S = np.fft.rfft(rng.normal(size=n))*((f > 200) & (f < 9000))/np.sqrt(np.maximum(f, 200))
ref = np.fft.irfft(S, n); ref /= ref.std()
UPS = 16; fine = np.fft.irfft(np.r_[np.fft.rfft(ref), np.zeros(n*UPS//2-n//2)], n*UPS)*UPS; tf = np.arange(n*UPS)/UPS
def at(k): return np.interp(k, tf, fine)
k = P+np.arange(N); tt = np.arange(N)/FS
R0, V, D0 = 5.0, 1.5, 1.0                                 # extra path [m] at mid-frame, path rate [m/s], direct path [m]
rx = at(k-D0/C*FS)
for r, a in zip(rng.uniform(.5, 9, 40), rng.uniform(.02, .3, 40)): rx += a*rng.choice((-1, 1))*at(k-(D0+r)/C*FS)
A = 10**(-35/20)
rx += A*at(k-(D0+R0+V*(tt-T/2))/C*FS)+rng.normal(size=N)*10**(-35/20)
rm = ref+rng.normal(size=n)*10**(-40/20)
# least-squares removal of everything static (taps 0..12 m)
K = int(12/C*FS); r0 = rm[P:P+N]
ext = np.lib.stride_tricks.sliding_window_view(rm, N)[P-K+1:P+1][::-1]   # row d = ref delayed by d
G = ext@ext.T; w = np.linalg.solve(G+1e-6*G[0, 0]*np.eye(K), ext@rx); clean = rx-w@ext
print(f"static cancellation: {10*np.log10((clean**2).mean()/(rx**2).mean()):.1f} dB (echo at {20*np.log10(A):.0f} dB)")
rates = np.arange(-4, 4.01, .1); lags = np.arange(0, int(10/C*FS))
fr = np.fft.irfft(np.r_[np.fft.rfft(rm), np.zeros(n*UPS//2-n//2)], n*UPS)*UPS
def wmap(x, whiten=True):
    M = []
    for v in rates:                                        # wideband: time-stretch the reference
        r = np.interp(P+np.arange(N)-v*(tt-T/2)/C*FS, tf, fr)
        X, Rr = np.fft.rfft(x, 2*N), np.fft.rfft(r, 2*N); q = np.fft.rfftfreq(2*N, 1/FS); m = (q > 300) & (q < 8500)
        W = np.where(m, np.maximum(q, 200), 0)              # undo the pink spectrum
        M.append(abs(np.fft.irfft(X*Rr.conj()*W, 2*N)[lags]))
    return np.array(M)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True); path = lags/FS*C-D0
for a, x, n_ in ((ax[0], rx, "raw: loudspeaker and walls dominate"), (ax[1], clean, "after cancelling static paths")):
    M = wmap(x); dB = 20*np.log10(M/M.max()); i, j = np.unravel_index(M.argmax(), M.shape)
    im = a.pcolormesh(path, rates, dB, cmap=SEQ, vmin=-25, vmax=0, rasterized=True); a.grid(False)
    a.plot(R0, V, "o", mfc="none", mec=ORANGE, ms=14, mew=1.5); a.set(title=n_, xlabel="extra path length [m]", xlim=(-.5, 9))
    away = (abs(path[None]-R0) > .4) | (abs(rates[:, None]-V) > .8)
    print(f"{n_}: peak at path {path[j]:.2f} m, rate {rates[i]:.1f} m/s; next-highest elsewhere {20*np.log10(M[away].max()/M.max()):.1f} dB (truth {R0}, {V})")
ax[0].set_ylabel("path rate [m/s]"); fig.colorbar(im, ax=ax, label="correlation [dB]"); fig.savefig(FIG/"5_passive_radar.png", bbox_inches="tight")
B = 8.5e3; print(f"range cell c/B = {C/B*100:.1f} cm; at {V} m/s a target stays in one cell for {C/B/V*1e3:.0f} ms (so plain FFT-Doppler fails for {T*1e3:.0f} ms frames)")
