"""Direction finding: SRP-PHAT with an 8-mic ring in a simulated (image-source) room."""
from common import *
from itertools import combinations
from multiprocessing import Pool
FS, A = 48000, 0.10
rng = np.random.default_rng(1)
ph = 2*np.pi*np.arange(8)/8
MIC = A*np.c_[np.cos(ph), np.sin(ph), 0*ph]
ROOM = np.array([6., 5., 2.6])

def rir(src, mics, rt60, tmax=.25):
    V, S = ROOM.prod(), 2*(ROOM[0]*ROOM[1]+ROOM[0]*ROOM[2]+ROOM[1]*ROOM[2])
    beta = np.sqrt(np.exp(-0.161*V/(S*rt60))) if rt60 else 0.   # Eyring
    n = int(tmax*FS); h = np.zeros((len(mics), n+64))
    ax_ = []
    for d in range(3):
        k = np.arange(-int(tmax*C/ROOM[d]/2)-1, int(tmax*C/ROOM[d]/2)+2) if rt60 else np.array([0])
        ax_.append((np.r_[2*k*ROOM[d]+src[d], 2*k*ROOM[d]-src[d]], np.r_[abs(2*k), abs(2*k-1)]) if rt60
                   else (np.array([src[d]]), np.array([0])))
    P = np.stack([g.ravel() for g in np.meshgrid(*[a[0] for a in ax_], indexing="ij")], 1)
    O = sum(np.meshgrid(*[a[1] for a in ax_], indexing="ij")).ravel()
    near = np.linalg.norm(P-mics.mean(0), axis=1) < tmax*C - 1
    P, G = P[near], (beta**O[near] if rt60 else np.ones(near.sum()))
    for i, m in enumerate(mics):
        r = np.linalg.norm(P-m, axis=1); t = r/C*FS + 16; k0 = np.floor(t).astype(int)
        for j in range(-7, 9):                                  # windowed-sinc fractional delay
            x = k0+j-t
            h[i] += np.bincount(k0+j, G/r*np.sinc(x)*np.cos(np.pi*x/18)**2, minlength=h.shape[1])[:h.shape[1]]
    return h

PAIRS = np.array(list(combinations(range(8), 2)))
ANG = np.deg2rad(np.arange(0, 360, .5))
U = np.c_[np.cos(ANG), np.sin(ANG), 0*ANG]
UP = 8
def srp(x, mic=MIC, band=(300, 8000)):
    n = 2*x.shape[1]; X = np.fft.rfft(x*np.hanning(x.shape[1]), n); f = np.fft.rfftfreq(n, 1/FS)
    S = X[PAIRS[:, 0]]*X[PAIRS[:, 1]].conj(); S /= abs(S)+1e-20
    S[:, (f < band[0]) | (f > band[1])] = 0
    g = np.fft.irfft(S, n*UP)
    lag = -((mic[PAIRS[:, 0]]-mic[PAIRS[:, 1]])@U.T)/C*FS*UP    # t_i - t_j
    p = np.take_along_axis(g, np.round(lag).astype(int) % (n*UP), 1).sum(0)
    return p
def doa(x):
    p = srp(x); k = p.argmax(); a, b, c = p[k-1], p[k], p[(k+1) % len(p)]
    return np.rad2deg(ANG[k]) + .5*.5*(a-c)/(a-2*b+c)

SNRS = [-10, -5, 0, 5, 10, 20, 30]
L = FS//10
def room_case(rt):
    """Bearing errors [trial, snr] for one reverberation time; own seed, so cases run in parallel."""
    rng = np.random.default_rng(int(100+rt*10)); E = np.zeros((60, len(SNRS)))
    for q in range(len(E)):
        ctr = np.array([3+rng.uniform(-.5, .5), 2.5+rng.uniform(-.5, .5), 1.2])
        th = rng.uniform(0, 2*np.pi); src = ctr+np.array([2*np.cos(th), 2*np.sin(th), 0])
        src[:2] = np.clip(src[:2], .3, ROOM[:2]-.3)
        true = np.rad2deg(np.arctan2(*(src-ctr)[[1, 0]]))
        h = rir(src, ctr+MIC, rt); s = rng.normal(size=int(.45*FS))
        x = np.fft.irfft(np.fft.rfft(h, 2**15)*np.fft.rfft(s, 2**15), 2**15)[:, int(.3*FS):int(.3*FS)+L]
        d = 1/np.linalg.norm(src-ctr)                           # direct-path rms
        for j, sn in enumerate(SNRS):
            e = doa(x+rng.normal(size=x.shape)*d*10**(-sn/20))-true
            E[q, j] = abs((e+180) % 360-180)
    return E

if __name__ == '__main__':
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    CASES = ((0, BLUE, "no echoes (outdoors)"), (.3, ORANGE, "furnished room, RT60 0.3 s"), (.6, AQUA, "bare room, RT60 0.6 s"))
    with Pool(3) as pool: RES = pool.map(room_case, [c[0] for c in CASES])
    for (rt, c, name), E in zip(CASES, RES):
        med, p90 = np.median(E, 0), np.percentile(E, 90, 0)
        print(f"RT60={rt}: median err", dict(zip(SNRS, med.round(2).tolist())), "| 90th pct", dict(zip(SNRS, p90.round(2).tolist())))
        ax[0].semilogy(SNRS, med, "-o", color=c, mec="w", ms=8, label=name)
    ax[0].set(title="Median bearing error, 20 cm ring, 8 mics, 0.1 s noise", xlabel="SNR per microphone [dB]", ylabel="error [deg]"); ax[0].legend(fontsize=8)
    # hardware errors, no echoes, 30 dB SNR
    for sig in (.2e-3, 1e-3, 3e-3):
        e = []
        for q in range(200):
            th = rng.uniform(0, 2*np.pi); src = 2*np.array([np.cos(th), np.sin(th), 0])
            h = rir(src, MIC+rng.normal(size=MIC.shape)*sig, 0, .03); s = rng.normal(size=8192)
            x = np.fft.irfft(np.fft.rfft(h, 16384)*np.fft.rfft(s, 16384), 16384)[:, 3000:3000+4096]
            e.append((doa(x)-np.rad2deg(th)+180) % 360-180)
        print(f"mic placement error {sig*1e3:.1f} mm rms -> bearing rms {np.std(e):.2f} deg")
    # beam patterns: spacing vs grating lobes
    an = np.linspace(-90, 90, 1801); s_ = np.sin(np.deg2rad(an-0)); st = np.sin(np.deg2rad(20))
    def bp(pos, f): return abs(np.exp(2j*np.pi*f/C*np.outer(s_-st, pos)).mean(1))**2
    u = np.arange(16)
    for pos, f, c, n in ((u*.0043, [40e3], BLUE, "4.3 mm pitch, 40 kHz"), (u*.015, [40e3], ORANGE, "15 mm pitch, 40 kHz")):
        b = 10*np.log10(np.mean([bp(pos, q) for q in f], 0)+1e-9)
        ax[1].plot(an, b, color=c, lw=1.6, label=n)
        m = abs(an-20) < 15; w = an[m][b[m] > -3]; print(n, f"-3 dB beamwidth {w[-1]-w[0]:.1f} deg; max outside main lobe {b[~m].max():.1f} dB")
    ax[1].set(title="16 mics steered to 20°: wide pitch gives false directions", xlabel="angle [deg]", ylabel="response [dB]", ylim=(-35, 12)); ax[1].legend(fontsize=8, loc="upper center", ncol=2)
    save(fig, "2_direction_finding.png")
