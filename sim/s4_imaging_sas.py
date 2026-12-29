"""Active imaging: 16-mic real aperture vs synthetic aperture, narrow vs wide band.
Point scatterers in 2-D (x = cross-range, y = range), backprojection, no occlusion/specularity."""
from common import *
rng = np.random.default_rng(3)
TGT = np.array([[0, 2.], [.06, 2.], [-.35, 1.6], [.4, 2.4], [.4, 2.47], [-.3, 2.5]])
FSB = 100e3                                   # complex baseband rate
def pulse(t, B): return np.sinc(B*t)*np.exp(-(B*t/2.5)**2)   # compressed pulse
def echoes(tx, rx, tgt, fc, B, t, scale=None, noise=0.):
    """scale: per-channel true c / assumed c"""
    out = np.zeros((len(tx), len(t)), complex); scale = np.ones(len(tx)) if scale is None else scale
    for p in tgt:
        R1, R2 = np.linalg.norm(tx-p, axis=1), np.linalg.norm(rx-p, axis=1); d = (R1+R2)/(C*scale)
        out += (4/(R1*R2))[:, None]*pulse(t-d[:, None], B)*np.exp(-2j*np.pi*fc*d)[:, None]
    return out+noise*(rng.normal(size=out.shape)+1j*rng.normal(size=out.shape))
def bp(s, tx, rx, X, Y, fc, t):
    img = np.zeros(X.shape, complex)
    for i in range(len(tx)):
        d = (np.hypot(X-tx[i, 0], Y-tx[i, 1])+np.hypot(X-rx[i, 0], Y-rx[i, 1]))/C
        k = (d-t[0])*FSB; k0 = np.clip(k.astype(int), 0, len(t)-2); w = k-k0
        img += (s[i][k0]*(1-w)+s[i][k0+1]*w)*np.exp(2j*np.pi*fc*d)
    return img/len(tx)
line = lambda x: np.c_[x, 0*x]
def geom(kind, L=1., step=.004):
    if kind == "array": rx = line((np.arange(16)-7.5)*.0043); return np.zeros_like(rx), rx
    x = line(np.arange(-L/2, L/2, step)); return x, x
t = np.arange(.006, .020, 1/FSB)
def width(v, ax): 
    k = v.argmax(); h = v[k]*10**(-3/20); l = k; r = k
    while l > 0 and v[l] > h: l -= 1
    while r < len(v)-1 and v[r] > h: r += 1
    return ax[r]-ax[l]
if __name__ == "__main__":
    X, Y = np.meshgrid(np.arange(-.6, .6, .004), np.arange(1.4, 2.7, .004))
    fig, ax = plt.subplots(2, 2, figsize=(9, 9), sharex=True, sharey=True)
    for i, (B, fc, bn) in enumerate(((2e3, 40e3, "40 kHz transducer, 2 kHz band"), (20e3, 30e3, "tweeter, 20-40 kHz chirp"))):
        for j, (g, gn) in enumerate((("array", "fixed 16-mic array (6.5 cm)"), ("sas", "synthetic aperture (1 m rail)"))):
            tx, rx = geom(g); s = echoes(tx, rx, TGT, fc, B, t, noise=.03)
            I = abs(bp(s, tx, rx, X, Y, fc, t)); D = 20*np.log10(I/I.max()+1e-6)
            im = ax[i, j].pcolormesh(X, Y, D, cmap=SEQ, vmin=-25, vmax=0, rasterized=True)
            ax[i, j].plot(*TGT.T, "o", mfc="none", mec=ORANGE, ms=11, mew=1)
            ax[i, j].set_title(f"{gn}\n{bn}", fontsize=9); ax[i, j].set_aspect("equal"); ax[i, j].grid(False)
            s1 = echoes(tx, rx, [[0, 2.]], fc, B, t); xf = np.arange(-.4, .4, .0005); yf = np.arange(1.7, 2.3, .0005)
            wx = width(abs(bp(s1, tx, rx, xf[None], np.full((1, len(xf)), 2.), fc, t))[0], xf)
            wy = width(abs(bp(s1, tx, rx, np.zeros((1, len(yf))), yf[None], fc, t))[0], yf)
            print(f"{g:5s} B={B/1e3:g}k: at 2 m, -3 dB cross-range {wx*100:.1f} cm, range {wy*100:.1f} cm")
    for a in ax[1]: a.set_xlabel("cross-range [m]")
    for a in ax[:, 0]: a.set_ylabel("range [m]")
    fig.suptitle("Simulated images; circles mark the true scatterers", x=.12, ha="left", y=.95, fontsize=10)
    fig.colorbar(im, ax=ax, label="echo amplitude [dB]", shrink=.6); fig.savefig(FIG/"4_imaging.png", bbox_inches="tight")
    # tolerance study: peak loss vs aperture position jitter / air temperature drift
    XX, YY = np.meshgrid(np.arange(-.08, .08, .0015), np.arange(1.96, 2.04, .0015))
    def loss(fc, B, jit=0, drift=None):
        tx, rx = geom("sas", step=.008); p0 = None; r = []
        for sig in (0, 1):
            for q in range(6 if sig else 1):
                tt = tx+(rng.normal(size=tx.shape)*jit*sig); T = drift(len(tx))*sig if drift else np.zeros(len(tx))
                I = abs(bp(echoes(tt, tt, [[0, 2.]], fc, B, t, speed_of_sound(20+T)/speed_of_sound(20)), tx, rx, XX, YY, fc, t))
                if sig: r.append(20*np.log10(I.max()/p0))
                else: p0 = I.max()
        return np.mean(r)
    J = np.array([0, .25, .5, .75, 1, 1.5, 2, 3])*1e-3
    fig, a = plt.subplots(figsize=(5.6, 3.8))
    for fc, B, c in ((8e3, 6e3, AQUA), (20e3, 10e3, ORANGE), (40e3, 2e3, BLUE)):
        l = np.array([loss(fc, B, j) for j in J]); a.plot(J*1e3, l, "-o", color=c, mec="w", ms=7, label=f"{fc/1e3:g} kHz (λ = {C/fc*1e3:.0f} mm)")
        print(f"jitter loss {fc/1e3:g} kHz:", dict(zip((J*1e3).tolist(), l.round(1).tolist())))
    a.set(title="SAS focus lost to rail position error (2 m, 1 m rail)", xlabel="random position error per ping [mm rms]", ylabel="peak loss [dB]", ylim=(-20, 1)); a.legend(fontsize=8)
    save(fig, "4b_sas_tolerance.png")
    for amp in (.1, .3, 1.):
        lin = loss(40e3, 2e3, drift=lambda n: np.linspace(-.5, .5, n)*amp)
        wav = loss(40e3, 2e3, drift=lambda n: amp/2*np.sin(np.linspace(0, 6*np.pi, n)+rng.uniform(0, 6)))
        print(f"40 kHz, air temp change {amp} K p-p during scan: linear drift {lin:.1f} dB, slow wander {wav:.1f} dB")
