"""What would real setups see? 2-D slice of a scene with solid objects.
Physical-optics echoes (gives mirror reflections and edges), shadowing, transmitter beam, mic noise from the
link budget, 0.3 mm position error, 0.3 C air drift. Not modelled: multiple bounces, floor/ceiling, clutter
outside the slice, transducer ringing, varying tweeter response."""
from common import *
from multiprocessing import Pool
DS, FS = .0015, 400e3
CIRC = [("bottle", -.05, 1.55, .04)]+[("leg", .5+dx, 1.9+dy, .015) for dx in (-.17, .17) for dy in (-.17, .17)]+[("rod", .22, 1.35, .005), ("rod", .27, 1.35, .005)]
a = np.deg2rad(25); BOXC = np.array([-.55, 1.95]); BOX = BOXC+np.array([[-.15, -.15], [.15, -.15], [.15, .15], [-.15, .15]])@np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
WALL = np.array([[1., 2.8], [-1., 2.8]])
def scene():
    P, N, O = [], [], []
    for i, (_, x, y, r) in enumerate(CIRC):
        t = np.linspace(0, 2*np.pi, max(24, int(2*np.pi*r/DS)), endpoint=False); n = np.c_[np.cos(t), np.sin(t)]
        P.append([x, y]+r*n); N.append(n*(2*np.pi*r/len(t))); O += [i]*len(t)
    seg = [(BOX[k], BOX[(k+1) % 4], 100) for k in range(4)]+[(WALL[1], WALL[0], 200)]
    for p, q, o in seg:
        L = np.linalg.norm(q-p); m = int(L/DS); t = (q-p)/L; P.append(p+(np.arange(m)+.5)[:, None]/m*(q-p)); N.append(np.tile([t[1], -t[0]], (m, 1))*L/m); O += [o]*m
    return np.concatenate(P), np.concatenate(N), np.array(O)
def visible(s, P, O):
    v = np.ones(len(P), bool); d = P-s; L2 = (d**2).sum(1)
    for i, (_, x, y, r) in enumerate(CIRC):
        u = np.clip(((np.array([x, y])-s)@d.T)/L2, 0, 1); q = s+u[:, None]*d
        v &= (O == i) | (np.hypot(q[:, 0]-x, q[:, 1]-y) > r)
    cr = lambda a, b: a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
    for k in range(4):
        p, e = BOX[k], BOX[(k+1) % 4]-BOX[k]; den = cr(d, e)+1e-12; t = cr(p-s, e)/den; u = cr(p-s, d)/den
        v &= (O == 100) | ~((t > 0) & (t < .999) & (u > 0) & (u < 1))
    return v
def record(tx, rx, fc, B, beam, snr, rng, P, N, O, tau_scale):
    nt = 8192; out = np.zeros((len(tx), nt), complex); f = np.fft.fftfreq(nt, 1/FS)
    H = np.where(abs(f) < B/2, np.sqrt(np.clip(np.cos(np.pi*f/B), 0, 1)), 0)       # nearly flat band with soft edges
    al = absorption(fc)/8.686
    def ch(t, r, P, N, vis):
        d1, d2 = P-t[:2], P-r[:2]; r1 = np.sqrt((d1**2).sum(1)+t[2]**2); r2 = np.sqrt((d2**2).sum(1)+r[2]**2)
        ob = -((d1*N).sum(1)/r1+(d2*N).sum(1)/r2)/2; w = np.where(vis & (ob > 0), ob, 0)*np.clip(d1[:, 1]/r1, 0, 1)**beam/(r1*r2)*np.exp(-al*(r1+r2))
        return w, (r1+r2)/C
    def comp(w, tau):
        k = tau*FS; k0 = k.astype(int); z = w*np.exp(-2j*np.pi*fc*tau); y = np.zeros(nt, complex)
        for kk, g in ((k0, 1-(k-k0)), (k0+1, k-k0)): y += np.bincount(kk, (z*g).real, nt)[:nt]+1j*np.bincount(kk, (z*g).imag, nt)[:nt]
        return np.fft.ifft(np.fft.fft(y)*H)
    th = np.linspace(0, 2*np.pi, 400, endpoint=False); n = np.c_[np.cos(th), np.sin(th)]      # calibrate: 5 cm radius at 2 m
    ref = abs(comp(*ch(np.zeros(3), np.zeros(3), [0, 2.]+.05*n, n*2*np.pi*.05/400, True))).max(); sig = ref*10**(-snr/20)
    nz = np.fft.ifft(np.fft.fft(rng.normal(size=out.shape)+1j*rng.normal(size=out.shape))*(H > 0)); nz *= sig/nz.std()
    for i in range(len(tx)):
        w, tau = ch(tx[i], rx[i], P, N, visible(tx[i, :2], P, O)); out[i] = comp(w, tau/tau_scale[i])
    return out+nz
def image(s, tx, rx, fc, X, Y):
    I = np.zeros(X.shape, complex); al = absorption(fc)/8.686
    for i in range(len(tx)):
        d = np.sqrt((X-tx[i, 0])**2+(Y-tx[i, 1])**2+tx[i, 2]**2)+np.sqrt((X-rx[i, 0])**2+(Y-rx[i, 1])**2+rx[i, 2]**2)
        k = d/C*FS; k0 = k.astype(int); g = k-k0; I += (s[i][k0]*(1-g)+s[i][k0+1]*g)*np.exp(2j*np.pi*fc*d/C)
    return abs(I)*Y**2*np.exp(2*al*Y)/len(tx)                  # undo spreading and absorption
def rail(): x = np.arange(-.5, .5, .004); return np.c_[x-.015, 0*x, 0*x], np.c_[x+.015, 0*x, 0*x]
def fixed(m): return np.zeros_like(m), m
E = .046; CUBE = np.array([[x, y, z] for x in (-E, E) for y in (-E, E) for z in (-E, E)])
sp = np.loadtxt(FIG/"spiral16_xy_mm.csv", delimiter=",", skiprows=1)/1e3; SPIRAL = np.c_[sp[:, 0], 0*sp[:, 0], sp[:, 1]]
# name: geometry, centre freq, bandwidth, beam exponent, single-mic SNR on a 10 cm ball at 2 m (link budget)
CFG = {"8-mic cube + small speaker\n2-10 kHz, one ping": (fixed(CUBE), 6e3, 8e3, .5, 21), "16-mic flat PCB + tweeter\n20-40 kHz, one ping": (fixed(SPIRAL), 30e3, 20e3, 2.6, 22),
       "1 m rail, 1 mic + small speaker\n2-10 kHz, 250 pings": (rail(), 6e3, 8e3, .5, 21), "1 m rail, 1 mic + 40 kHz transducer\n2 kHz band, 250 pings": (rail(), 40e3, 2e3, 2.6, 33),
       "1 m rail, 1 mic + tweeter\n20-40 kHz, 250 pings": (rail(), 30e3, 20e3, 2.6, 22)}
GX, GY = np.meshgrid(np.arange(-1.05, 1.05, .004), np.arange(1.1, 3., .004))
def run(k):
    name = list(CFG)[k]; (tx, rx), fc, B, beam, snr = CFG[name]; rng = np.random.default_rng(k)
    P, N, O = scene(); n = len(tx); one = tx.std() == 0
    j = rng.normal(size=(n, 3))*.3e-3; T = np.zeros(n) if one else .15*np.sin(np.linspace(0, 5, n)+rng.uniform(0, 6))
    s = record(tx+(0 if one else j), rx+j, fc, B, beam, snr, rng, P, N, O, 1+.00175*T)
    x = np.arange(.12, .37, .001); y = np.arange(1.30, 1.40, .002); r = image(s, tx, rx, fc, *np.meshgrid(x, y)).max(0)
    pk = [q for q in range(1, len(x)-1) if r[q] > r[q-1] and r[q] >= r[q+1] and r[q] > r.max()*.5]
    return image(s, tx, rx, fc, GX, GY), x[pk]
if __name__ == "__main__":
    with Pool(5) as pool: R = pool.map(run, range(5))
    P, N, O = scene(); fig, ax = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True, layout="constrained"); ax = ax.ravel()
    ax[0].plot(*P.T, ".", color=INK, ms=1.5); ax[0].set_title("true scene, from above\n(sensor at y = 0)", fontsize=9)
    for t, x, y in (("wall", 0, 2.85), ("box 30 cm", -.55, 2.25), ("bottle", -.05, 1.63), ("chair legs", .5, 1.88), ("two rods, 5 cm apart", .32, 1.22)): ax[0].text(x, y, t, ha="center", fontsize=8, color=MUTED)
    for i, (n, (I, pk)) in enumerate(zip(CFG, R)):
        D = 20*np.log10(I/I.max()+1e-9); im = ax[i+1].pcolormesh(GX, GY, D, cmap=SEQ, vmin=-35, vmax=0, rasterized=True)
        ax[i+1].plot(*P.T, ",", color=ORANGE, alpha=.5); ax[i+1].set_title(n, fontsize=9)
        print(n.replace("\n", ", "), "| peaks near rods (true .22 .27):", pk.round(3), "| background median", round(float(np.median(D)), 1), "dB")
    for q in ax: q.set(aspect="equal", xlim=(-1.05, 1.05), ylim=(1.1, 3)); q.grid(False)
    for q in ax[3:]: q.set_xlabel("x [m]")
    for q in ax[::3]: q.set_ylabel("distance from sensor [m]")
    fig.colorbar(im, ax=ax, label="echo strength [dB]", shrink=.6); fig.savefig(FIG/"10_realistic_scene.png"); print("wrote figures/10_realistic_scene.png")
