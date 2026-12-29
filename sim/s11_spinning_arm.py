"""Spinning mic vs rail, audible chirp 2-10 kHz, 3-D scene with tall objects and a ball on the floor.
Physical-optics echoes, 2-D shadow test, 1 mm rms position error, link-budget noise. Sensor 0.9 m above the floor.
Not modelled: multiple bounces, floor reflection, wind/motor noise, uneven speaker response."""
from common import *
from multiprocessing import Pool
FS, FC, B, NT = 100e3, 6e3, 8e3, 4096; al = absorption(FC)/8.686; F = np.fft.fftfreq(NT, 1/FS)
H = np.sqrt(np.clip(np.cos(np.pi*F/B), 0, 1))*(abs(F) < B/2)
CIRC = [(-.05, 1.55, .04, -.12, .12)]+[(.5+dx, 1.9+dy, .015, -.9, .1) for dx in (-.17, .17) for dy in (-.17, .17)]+[(.22, 1.35, .005, -.15, .15), (.27, 1.35, .005, -.15, .15)]
a = np.deg2rad(25); BOX = np.array([-.55, 1.95])+np.array([[-.15, -.15], [.15, -.15], [.15, .15], [-.15, .15]])@np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
BALL = np.array([.0, 2.05, -.82]); D = .008
def ball(c, r, n):
    k = np.arange(n)+.5; z = 1-2*k/n; g = np.pi*(1+5**.5)*k; s = np.sqrt(1-z*z); u = np.c_[s*np.cos(g), s*np.sin(g), z]
    return c+r*u, u*4*np.pi*r*r/n
def scene():
    P, N, O = [], [], []
    def add(p2, n2, w, z0, z1, o, d=D):
        z = np.arange(z0+d/2, z1, d); P.append(np.c_[np.tile(p2, (len(z), 1)), np.repeat(z, len(p2))])
        N.append(np.c_[np.tile(n2, (len(z), 1)), np.zeros(len(z)*len(p2))]*w*d); O.extend([o]*len(z)*len(p2))
    for i, (x, y, r, z0, z1) in enumerate(CIRC):
        m = max(16, int(2*np.pi*r/D*2)); t = 2*np.pi*np.arange(m)/m; n = np.c_[np.cos(t), np.sin(t)]; add([x, y]+r*n, n, 2*np.pi*r/m, z0, z1, i)
    for p, q, z0, z1, o, d in [(BOX[k], BOX[(k+1) % 4], -.15, .15, 100, D) for k in range(4)]+[(np.array([-1., 2.8]), np.array([1., 2.8]), -.9, 1.1, 200, .01)]:
        L = np.linalg.norm(q-p); m = int(L/d); t = (q-p)/L; add(p+(np.arange(m)+.5)[:, None]/m*(q-p), np.tile([t[1], -t[0]], (m, 1)), L/m, z0, z1, o, d)
    b, n = ball(BALL, .08, 1500); P.append(b); N.append(n); O.extend([300]*len(b))
    return np.concatenate(P), np.concatenate(N), np.array(O)
def visible(s, P, O):
    v = np.ones(len(P), bool); d = P[:, :2]-s; L2 = (d**2).sum(1); cr = lambda a, b: a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
    for i, (x, y, r, *_) in enumerate(CIRC):
        u = np.clip((d@(np.array([x, y])-s))/L2, 0, 1); q = s+u[:, None]*d; v &= (O == i) | (np.hypot(q[:, 0]-x, q[:, 1]-y) > r)
    for k in range(4):
        p, e = BOX[k], BOX[(k+1) % 4]-BOX[k]; den = cr(d, e)+1e-12; t = cr(p-s, e)/den; u = cr(p-s, d)/den
        v &= (O == 100) | ~((t > 0) & (t < .999) & (u > 0) & (u < 1))
    return v | (O == 300)
def echo(tx, rx, face, P, N, vis):
    d1, d2 = P-tx, P-rx; r1, r2 = np.linalg.norm(d1, axis=1), np.linalg.norm(d2, axis=1)
    ob = -((d1*N).sum(1)/r1+(d2*N).sum(1)/r2)/2; w = np.where(vis & (ob > 0), ob, 0)*np.clip(d1@face/r1, 0, 1)**.5/(r1*r2)*np.exp(-al*(r1+r2))
    tau = (r1+r2)/C; k = tau*FS; k0 = k.astype(int); z = w*np.exp(-2j*np.pi*FC*tau); y = np.zeros(NT, complex)
    for kk, g in ((k0, 1-(k-k0)), (k0+1, k-k0)): y += np.bincount(kk, (z*g).real, NT)[:NT]+1j*np.bincount(kk, (z*g).imag, NT)[:NT]
    return np.fft.ifft(np.fft.fft(y)*H)
def image(s, tx, rx, X, Y, Z=0.):
    I = np.zeros(X.shape, complex)
    for i in range(len(tx)):
        d = sum(np.sqrt((X-q[i, 0])**2+(Y-q[i, 1])**2+(Z-q[i, 2])**2) for q in (tx, rx)); k = d/C*FS; k0 = k.astype(int); g = k-k0
        I += (s[i][k0]*(1-g)+s[i][k0+1]*g)*np.exp(2j*np.pi*FC*d/C)
    return abs(I)*Y**2/len(tx)
R = .5; fwd = np.array([0, 1., 0])
def clock(r, n): t = 2*np.pi*np.arange(n)/n; return np.c_[r*np.cos(t), 0*t, r*np.sin(t)]
def cfg(k):
    if k == 0: x = np.arange(-.5, .5, .008); p = np.c_[x, 0*x, 0*x]; return p, p, np.tile(fwd, (len(p), 1))
    if k == 1: p = clock(R, 250); return 0*p, p, np.tile(fwd, (250, 1))
    if k == 2: p = clock(R, 250); return p, p, np.tile(fwd, (250, 1))
    if k == 3: p = np.concatenate([clock(r*(-1)**i, 125) for i, r in enumerate(np.linspace(.08, R, 8))]); return 0*p, p, np.tile(fwd, (len(p), 1))
    t = 2*np.pi*np.arange(250)/250; p = np.c_[R*np.cos(t), R*np.sin(t), 0*t]; return p, p, p/R
NAMES = ["rail, speaker + mic moving\n125 stops", "clock, speaker fixed at hub\n1 mic at tip", "clock, speaker + mic at tip", "clock, speaker fixed at hub\n8 mics along the arm", "radar sweep, speaker + mic at tip"]
GX, GY = np.meshgrid(np.arange(-1.05, 1.05, .008), np.arange(1.1, 3., .008))
def run(k):
    tx, rx, face = cfg(k); rng = np.random.default_rng(k); P, N, O = scene(); j = rng.normal(size=tx.shape)*1e-3; fixed = k in (1, 3)
    c, n = ball(np.array([0, 2., 0]), .05, 800); ref = abs(echo(np.zeros(3), np.zeros(3), fwd, c, n, True)).max()
    v0 = visible(tx[0, :2], P, O) if fixed else None
    s = np.array([echo(tx[i]+(0 if fixed else j[i]), rx[i]+j[i], face[i], P, N, v0 if fixed else visible(tx[i, :2], P, O)) for i in range(len(tx))])
    nz = np.fft.ifft(np.fft.fft(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))*(H > 0)); s += nz*ref*10**(-21/20)/nz.std()
    x = np.arange(.1, .39, .002); y = np.arange(1.31, 1.40, .004); r = image(s, tx, rx, *np.meshgrid(x, y)).max(0); m = r.argmax()
    pk = [q for q in range(1, len(x)-1) if r[q] > r[q-1] and r[q] >= r[q+1] and r[q] > r[m]*.6]
    # floor-ball leakage: ball alone vs same ball at sensor height, strongest response in the z = 0 slice
    lk = []
    for c in (BALL, np.array([0, 2.05, 0])):
        b, n = ball(c, .08, 1500); q = np.array([echo(tx[i], rx[i], face[i], b, n, True) for i in range(len(tx))]); lk.append(image(q, tx, rx, GX[:, ::2], GY[:, ::2]).max())
    return image(s, tx, rx, GX, GY), x[pk], 20*np.log10(lk[0]/lk[1])
if __name__ == "__main__":
    with Pool(5) as pool: Q = pool.map(run, range(5), chunksize=1)
    fig, ax = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True, layout="constrained"); ax = ax.ravel()
    P, _, O = scene(); m = O < 300; ax[0].plot(P[m, 0], P[m, 1], ".", color=INK, ms=1); ax[0].plot(*BALL[:2], "o", mfc="none", mec=ORANGE, ms=14)
    ax[0].set_title("true scene, from above\n(sensor at y = 0)", fontsize=9)
    for t, x, y in (("wall", 0, 2.85), ("box", -.55, 2.25), ("bottle", -.05, 1.63), ("posts", .5, 1.88), ("rods, 5 cm apart", .32, 1.22), ("ball on floor", 0, 2.16)): ax[0].text(x, y, t, ha="center", fontsize=8, color=MUTED)
    for i, (I, pk, lk) in enumerate(Q):
        d = 20*np.log10(I/I.max()+1e-9); im = ax[i+1].pcolormesh(GX, GY, d, cmap=SEQ, vmin=-35, vmax=0, rasterized=True)
        ax[i+1].plot(P[m, 0], P[m, 1], ",", color=ORANGE, alpha=.5); ax[i+1].set_title(NAMES[i], fontsize=9)
        print(NAMES[i].replace("\n", ", "), "| rod peaks (true .22 .27)", pk.round(3), f"| floor ball leaks into slice at {lk:.1f} dB | wall/bottle/box/post peak dB",
              [round(float(d[(abs(GX-x) < .08) & (abs(GY-y) < .08)].max()), 1) for x, y in ((0, 2.8), (-.05, 1.51), (-.48, 1.81), (.33, 1.72))])
    for q in ax: q.set(aspect="equal", xlim=(-1.05, 1.05), ylim=(1.1, 3)); q.grid(False)
    for q in ax[3:]: q.set_xlabel("x [m]")
    for q in ax[::3]: q.set_ylabel("distance from sensor [m]")
    fig.colorbar(im, ax=ax, label="echo strength [dB]", shrink=.6); fig.savefig(FIG/"11_spinning_arm.png"); print("wrote figures/11_spinning_arm.png")
