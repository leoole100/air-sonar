"""Finding and isolating sound sources in 3D with 8 microphones: two tetrahedra of 4, two flat squares of 4, or one cube of 8.
Room 4 x 3 x 2.4 m with echoes (image sources, RT60 about 0.3 s). Usage: s24_sound_sources_3d.py stats|demo"""
import sys, itertools; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import stft, istft, butter, sosfilt
FS, C, ROOM = 32000, 343., np.array([4., 3., 2.4]); BETA = .875; NF = 1024; BAND = (400, 8000)
TET = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/np.sqrt(8)              # edge length 1
SQ = np.array([[0, -.5, -.5], [0, .5, -.5], [0, -.5, .5], [0, .5, .5]])/np.sqrt(2)*1.2     # flat, facing along x
CUBE = np.array(list(itertools.product((-.5, .5), repeat=3)))/np.sqrt(3)*1.22
P1, P2 = np.array([.9, .8, 1.]), np.array([3.1, .8, 1.3]); E = .30; ROT = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
SETUPS = {"two tetrahedra (4+4)": [P1+TET*E, P2+TET@ROT.T*E], "two flat squares (4+4)": [P1+SQ*E, P2+SQ@ROT.T*E], "one cube (8)": [P1+CUBE*E]}
k = np.array(list(itertools.product(range(-6, 7), range(-8, 9), range(-10, 11)))); k = k[np.linalg.norm(k*2*ROOM, axis=1) < 42]
def impulse(src, mics, n=int(.12*FS), up=4):
    """Impulse responses incl. echoes; also returns the direct part alone."""
    H, D = [], []; pos, amp = [], []
    for s in itertools.product((0, 1), repeat=3): s = np.array(s); pos.append(2*k*ROOM+(1-2*s)*src); amp.append(BETA**(abs(k-s)+abs(k)).sum(1))
    pos, amp = np.vstack(pos), np.concatenate(amp)
    for m in mics:
        r = np.linalg.norm(pos-m, axis=1); i = np.round(r/C*FS*up).astype(int); ok = i < n*up; h = np.bincount(i[ok], amp[ok]/r[ok], n*up); d = np.zeros(n*up); j = r.argmin(); d[i[j]] = amp[j]/r[j]
        lim = lambda x: np.fft.irfft(np.fft.rfft(x)[:n//2+1], n); H.append(lim(h)); D.append(lim(d))
    return np.array(H), np.array(D)
def noise_like(kind, n, r):
    t = np.arange(n)/FS; w = r.normal(size=n)
    if kind == 0:                                                                          # speech-like: buzz with syllables
        f = r.uniform(110, 210)*(1+.08*np.sin(2*np.pi*2.3*t+r.uniform(0, 6))); ph = 2*np.pi*np.cumsum(f)/FS; x = sum(np.cos(h*ph+r.uniform(0, 6))/h**.7 for h in range(1, 40)); x = (x+w*.8)*np.clip(np.sin(2*np.pi*3.7*t+r.uniform(0, 6))+.4, 0, 1)
    elif kind == 1: x = sosfilt(butter(1, 1500, fs=FS, output="sos"), w)                    # fan
    else: x = sosfilt(butter(2, (900, 6000), "band", fs=FS, output="sos"), w)*(.35+(np.sin(2*np.pi*2*t+r.uniform(0, 6)) > .2))   # rhythmic hiss
    return x/x.std()
def record(srcs, sigs, mics, r, snr=30):
    F = np.fft.rfft; n = sigs[0].size; parts, direct = [], []
    for p, x in zip(srcs, sigs):
        H, D = impulse(p, mics); N = n+H.shape[1]; X = F(x, N); parts.append(np.fft.irfft(F(H, N)*X, N)[:, :n]); direct.append(np.fft.irfft(F(D, N)*X, N)[:, :n])
    parts, direct = np.array(parts), np.array(direct); g = 10**(r.normal(size=len(mics))*1/20)[None, :, None]; parts, direct = parts*g, direct*g
    nz = r.normal(size=parts.shape[1:])*parts.sum(0).std()*10**(-snr/20); return parts, direct, nz
def gcc(x, up=16):
    """Phase-only cross-correlation of every microphone pair, averaged over time."""
    f, _, Z = stft(x, FS, nperseg=NF, noverlap=NF//2); b = (f > BAND[0]) & (f < BAND[1]); out = []
    Z = Z*b[None, :, None]; w = abs(Z).sum(0); w = (w/(np.median(w, 1, keepdims=True)+1e-12)); w = np.minimum(w, 3)
    for i, j in itertools.combinations(range(len(x)), 2): S = Z[i]*Z[j].conj(); S = (S/(abs(S)+1e-15)*w).mean(1); out.append((i, j, np.fft.irfft(S, NF*up)*NF*up/b.sum()/2))
    return out
def srp(G, mics, pts, up=16):
    d = [np.linalg.norm(pts-m, axis=1)/C for m in mics]; return sum(g[np.round((d[i]-d[j])*FS*up).astype(int) % (NF*up)] for i, j, g in G)/len(G)
def axes(h): return [np.arange(h, L-h/2, h) for L in ROOM]
def grid(h): return np.stack(np.meshgrid(*axes(h), indexing="ij"), -1).reshape(-1, 3)
def combine(maps):
    """Both arrays must agree: product of the two maps (geometric mean)."""
    m = [np.maximum(a, 1e-3) for a in maps]; return np.prod(m, 0)**(1/len(m))
def locate(arrays, recs, mics_assumed, count):
    Gs = [gcc(x) for x in recs]; g = grid(.06); maps = [srp(G, m, g) for G, m in zip(Gs, mics_assumed)]; I = combine(maps); J = I.copy(); out = []
    for m in mics_assumed: J[np.linalg.norm(g-m.mean(0), axis=1) < .35] = 0
    o = np.arange(-.06, .061, .015); fine = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
    for _ in range(count): p = g[J.argmax()]; q = p+fine; v = combine([srp(G, m, q) for G, m in zip(Gs, mics_assumed)]); out.append(q[v.argmax()]); J[np.linalg.norm(g-p, axis=1) < .45] = 0
    return np.array(out), g, maps, I
def locate_moments(recs, arrays, count, h=.08, hop=4, p=4):
    """Like locate, but every short moment (about 80 ms) gets its own map; moments where one source dominates stand out."""
    g = grid(h); near = np.any([np.linalg.norm(g-m.mean(0), axis=1) < .35 for m in arrays], 0); L = NF//2*hop; I = 0; n = recs[0].shape[1]
    Gs = [[gcc(x[:, a:a+L+NF//2]) for a in range(0, n-L-NF//2, L)] for x in recs]
    for q in range(len(Gs[0])): I = I+combine([srp(G[q], m, g) for G, m in zip(Gs, arrays)])**p
    I = (I/len(Gs[0]))**(1/p); J = np.where(near, 0, I); out = []; o = np.arange(-.08, .081, .02); fine = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
    for _ in range(count):
        c = g[J.argmax()]; q = c+fine; v = sum(combine([srp(G[u], m, q) for G, m in zip(Gs, arrays)])**p for u in range(len(Gs[0]))); out.append(q[v.argmax()]); J[np.linalg.norm(g-c, axis=1) < .45] = 0
    return np.array(out), g, I
def scene(r, count):
    S = []
    while len(S) < count:
        p = r.uniform([.3, .3, .3], ROOM-[.3, .3, .5])
        if min(np.linalg.norm(p-P1), np.linalg.norm(p-P2)) > .6 and all(np.linalg.norm(p-q) > .8 for q in S): S.append(p)
    return np.array(S)
def weights(mics, target, others, f, load=.02):
    """MVDR from positions only: known other sources plus diffuse room sound."""
    d = np.linalg.norm(mics[:, None]-mics[None], axis=2); st = lambda p: (lambda q: np.exp(-2j*np.pi*f[:, None]*q/C)/q*q.min())(np.linalg.norm(mics-p, axis=1))
    R = .3*np.sinc(2*f[:, None, None]*d/C)+load*np.eye(len(mics)); a = st(target)
    for p in others: b = st(p); R = R+b[:, :, None]*b[:, None, :].conj()
    w = np.linalg.solve(R, a[:, :, None])[:, :, 0]; return w/(a.conj()*w).sum(1, keepdims=True).conj(), a/(abs(a)**2).sum(1, keepdims=True)
def apply(w, x): f, _, Z = stft(x, FS, nperseg=NF, noverlap=3*NF//4); return istft((w.conj().T[:, :, None]*Z).sum(0), FS, nperseg=NF, noverlap=3*NF//4)[1]
hp = butter(4, 200, "high", fs=FS, output="sos"); pw = lambda x: (sosfilt(hp, x)**2).mean()
def isolate(parts, nz, est, mics, t, f=np.fft.rfftfreq(NF, 1/FS)):
    """Gain in target-to-rest ratio over the best single microphone (delay and sum, MVDR)."""
    rest = parts.sum(0)-parts[t]+nz; best = max(pw(parts[t][m])/pw(rest[m]) for m in range(len(mics))); return [10*np.log10(pw(apply(w, parts[t]))/pw(apply(w, rest))/best) for w in weights(mics, est[t], np.delete(est, t, 0), f)][::-1]
def masked(x, parts, nz, est, mics, t):
    """MVDR towards every found source; each time-frequency cell goes mostly to the source whose beam is strongest. Returns outputs for (mix, target alone, rest alone)."""
    f, kw = np.fft.rfftfreq(NF, 1/FS), dict(nperseg=NF, noverlap=3*NF//4); ST = lambda y: stft(y, FS, **kw)[2]; W = [weights(mics, est[q], np.delete(est, q, 0), f)[0] for q in range(len(est))]
    B = lambda w, Z: (w.conj().T[:, :, None]*Z).sum(0); Zx = ST(x); A = np.array([abs(B(w, Zx))**2 for w in W]); M = A[t]**2/((A**2).sum(0)+1e-20); M = np.maximum(M, .05); back = lambda Z: istft(Z, FS, **kw)[1]
    return [back(M*B(W[t], ST(y))) for y in (x, parts[t], x-parts[t])]
def trial2(a):
    seed, count = a; r = np.random.default_rng(seed); S = scene(r, count); n = int(2.5*FS); sig = [noise_like(q % 3, n, r) for q in range(count)]; out = {}
    for name, arr in SETUPS.items():
        allm = np.vstack(arr); parts, _, nz = record(S, sig, allm+r.normal(size=allm.shape)*.0015, r); x = parts.sum(0)+nz; idx = np.split(np.arange(len(allm)), len(arr)); est = locate_moments([x[i] for i in idx], arr, count)[0]
        D = np.linalg.norm(S[:, None]-est[None], axis=2); iso = []
        for t in range(count):
            rest = x-parts[t]; best = max(pw(parts[t][m])/pw(rest[m]) for m in range(len(allm))); _, a_, b_ = masked(x, parts, nz, S, allm, t); iso.append(10*np.log10(pw(a_)/pw(b_)/best))
        out[name] = D.min(1), np.array(iso)
    return out
def demo():
    from common import plt, SEQ, ORANGE, INK, MUTED
    from scipy.io import wavfile
    import scan
    r = np.random.default_rng(5); S = np.array([[1.9, 2.3, 1.5], [3.4, 2.2, .6], [.6, 2.2, .9]]); names = ["voice-like buzz", "fan", "rhythmic hiss"]; n = 4*FS; sig = [noise_like(q, n, r) for q in range(3)]; arr = SETUPS["two tetrahedra (4+4)"]; allm = np.vstack(arr)
    parts, _, nz = record(S, sig, allm+r.normal(size=allm.shape)*.0015, r); x = parts.sum(0)+nz; one, g, I1 = locate_moments([x[:4]], arr[:1], 3); est, g, I = locate_moments([x[:4], x[4:]], arr, 3); est = est[[int(np.linalg.norm(est-s, axis=1).argmin()) for s in S]]
    for nme, s, e in zip(names, S, est): print(f"  {nme:16s} true {np.round(s*100)}  found {np.round(e*100)}  error {np.linalg.norm(s-e)*100:.0f} cm")
    W = lambda nme, y: wavfile.write(scan.OUT/f"sound_{nme}.wav", FS, np.round(y/abs(y).max()*.7*32767).astype(np.int16)); W("0_mixture", x[0])
    for t, nme in enumerate(names): y, a_, b_ = masked(x, parts, nz, est, allm, t); best = max(pw(parts[t][m])/pw((x-parts[t])[m]) for m in range(8)); print(f"  {nme}: target over rest {10*np.log10(best):.1f} dB at the best microphone -> {10*np.log10(pw(a_)/pw(b_)):.1f} dB"); W(f"{t+1}_{nme.replace(' ', '_')}", y)
    A = axes(.08); sh = [len(q) for q in A]; fig = plt.figure(figsize=(18, 6), layout="constrained")
    for c, (J, t) in enumerate(((I1, "One tetrahedron: only directions"), (I, "Both tetrahedra: positions"))):
        a = fig.add_subplot(1, 3, c+1); V = J.reshape(sh).max(2); lo = np.quantile(V, .5); a.pcolormesh(A[0], A[1], ((V-lo)/(V[:, 8:].max()-lo)).T.clip(0, 1), cmap=SEQ, shading="nearest", rasterized=True); a.set(title=t, aspect="equal", xlabel="x [m]", ylabel="y [m]", xlim=(0, 4), ylim=(0, 3)); a.grid(False)
        for q, m in enumerate(arr[:c+1]): a.plot(*m[:, :2].T, "^", color=INK, ms=6); a.text(m[:, 0].mean(), .5, f"array {q+1}", ha="center", color=INK, fontsize=11)
        for nme, s in zip(names, S): a.plot(s[0], s[1], "o", mfc="none", mec=ORANGE, ms=20, mew=2); a.text(s[0], s[1]+.2, nme, ha="center", color=INK, fontsize=11)
    a = fig.add_subplot(1, 3, 3, projection="3d"); a.set(title="Found in 3D (orange: true, blue: found)", xlim=(0, 4), ylim=(0, 3), zlim=(0, 2.4), xlabel="x [m]", ylabel="y [m]", zlabel="z [m]"); a.set_box_aspect((4, 3, 2.4))
    for m in arr:
        for i, j in itertools.combinations(range(4), 2): a.plot(*m[[i, j]].T, color=INK, lw=1.2)
    for nme, s, e in zip(names, S, est): a.scatter(*s, s=170, facecolors="none", edgecolors=ORANGE, linewidths=2, depthshade=False); a.scatter(*e, s=45, color="#1f6fd6", depthshade=False); a.plot([s[0]]*2, [s[1]]*2, [0, s[2]], color=MUTED, lw=1, ls=":"); a.text(s[0], s[1], s[2]+.22, nme, fontsize=10, ha="center")
    fig.savefig(scan.OUT/"sound_sources_3d.png", dpi=100)
def trial(a):
    seed, count = a; r = np.random.default_rng(seed); S = scene(r, count); n = int(1.5*FS); sig = [noise_like(q % 3, n, r) for q in range(count)]; out = {}
    for name, arr in SETUPS.items():
        allm = np.vstack(arr); parts, direct, nz = record(S, sig, allm+r.normal(size=allm.shape)*.0015, r); x = parts.sum(0)+nz; idx = np.split(np.arange(len(allm)), len(arr)); est, *_ = locate(arr, [x[i] for i in idx], arr, count)
        D = np.linalg.norm(S[:, None]-est[None], axis=2); u = arr[0].mean(0); dirs = lambda p: (p-u)/np.linalg.norm(p-u, axis=-1, keepdims=True); ang = np.degrees(np.arccos(np.clip(dirs(S)@dirs(est).T, -1, 1))).min(1)
        iso = [isolate(parts, nz, S, allm, t) for t in range(count)] if count > 1 else [[np.nan]*2]; out[name] = D.min(1), ang, np.array(iso)
    return out
if __name__ == "__main__":
    if sys.argv[1] == "stats":
        with ProcessPoolExecutor(5) as ex:
            for count, n in ((1, 30), (2, 30), (3, 30)):
                R = list(ex.map(trial, [(100*count+i, count) for i in range(n)])); print(f"{count} source(s), {n} random scenes")
                for name in SETUPS: e = np.concatenate([q[name][0] for q in R]); a = np.concatenate([q[name][1] for q in R]); g = np.vstack([q[name][2] for q in R]); print(f"  {name:24s} median error {np.median(e)*100:4.0f} cm, within 20 cm {100*np.mean(e < .2):3.0f} %, within 50 cm {100*np.mean(e < .5):3.0f} %, direction error {np.median(a):4.1f} deg | isolation: delay+sum {np.median(g[:, 0]):4.1f} dB, MVDR {np.median(g[:, 1]):4.1f} dB")
    elif sys.argv[1] == "demo": demo()
    else:
        with ProcessPoolExecutor(5) as ex:
            for count in (1, 2, 3):
                R = list(ex.map(trial2, [(100*count+i, count) for i in range(20)])); print(f"moments: {count} source(s), 20 random scenes")
                for name in SETUPS: e = np.concatenate([q[name][0] for q in R]); g = np.concatenate([q[name][1] for q in R]); print(f"  {name:24s} median error {np.median(e)*100:4.0f} cm, within 20 cm {100*np.mean(e < .2):3.0f} %, within 50 cm {100*np.mean(e < .5):3.0f} % | isolation with time-frequency mask {np.median(g):4.1f} dB")
