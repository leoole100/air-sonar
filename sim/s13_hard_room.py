"""How much worse does it get in a hard, closed room? Rail vs clock arm vs vertical-axis mic column.
Room echoes: image sources up to 3 bounces (walls, corners). Object ghosts: one bounce on any surface, or
floor/ceiling on both legs. Objects as in s11, 2-10 kHz. Not modelled: object-to-object bounces, furniture."""
import s11_spinning_arm as m
from s11_spinning_arm import *
from itertools import product
LO, HI = np.array([-2., -1.5, -.9]), np.array([2., 2.8, 1.6]); REF = .97; RUG = .5      # amplitude reflection
m.D = .012
def cfg2(k):
    if k < 2: return m.cfg((0, 3)[k])
    t = np.linspace(0, np.pi, 125, endpoint=False); u = np.c_[np.cos(t), np.sin(t), 0*t]; z = np.linspace(-.25, .25, 8)
    return np.tile(.5*u, (8, 1)), np.concatenate([.5*u+[0, 0, q] for q in z]), np.tile(u, (8, 1))
AX = [[(0, 0, 0)]+[(n, s, abs(2*n) if s == 0 else abs(2*n-1)) for n in (-1, 0, 1, 2) for s in (0, 1) if (n, s) != (0, 0)] for _ in range(3)]
IMG = [c for c in product(*AX) if 0 < sum(a[2] for a in c) <= 3]
def beam(c): return .25+.75*np.sqrt(np.clip(c, 0, 1))          # small speaker: -12 dB to the sides and rear (assumed)
def shell(tx, rx, face, only_back):
    """(delay, weight, floor bounces) of every room echo, no objects."""
    out = []; L = HI-LO
    for c in IMG:
        n, s = np.array([a[0] for a in c]), np.array([a[1] for a in c]); p = LO+2*n*L+np.where(s, -1, 1)*(tx-LO)
        if only_back and not (c[0] == (0, 0, 0) and c[2] == (0, 0, 0) and c[1][:2] == (1, 1) ): continue
        d = rx-p; r = np.linalg.norm(d); g = beam((np.where(s, -1, 1)*d)@face/r)
        nz, sz = c[2][:2]; fl = abs(nz-1) if sz and nz <= 0 else (abs(nz) if not sz else nz-1)       # hits on the floor
        if r < 8.5: out.append((r/C, g*C/FC/r*np.exp(-al*r)*REF**(sum(a[2] for a in c)-fl), fl))
    return out
def mirror(p, ax, side): q = p.copy(); q[ax] = 2*(LO, HI)[side][ax]-p[ax]; return q
SURF = [(a, s) for a in range(3) for s in (0, 1)]
COMBO = [(None, None)]+[(s, None) for s in SURF]+[(None, s) for s in SURF]+[(a, b) for a in SURF[4:] for b in SURF[4:]]
def dep(y, tau, w):
    k = tau*FS; k0 = np.minimum(k.astype(int), NT-2); z = w*np.exp(-2j*np.pi*FC*tau); g = k-k0
    for kk, h in ((k0, 1-g), (k0+1, g)): y += np.bincount(kk, (z*h).real, NT)+1j*np.bincount(kk, (z*h).imag, NT)
def objects(tx, rx, face, P, N, O, vc):
    y = np.zeros((4, NT), complex)                             # 0: direct only, 1..3: ghosts with 0, 1, 2 floor bounces
    for a, b in COMBO:
        t, r, f = tx, rx, face
        if a: t = mirror(tx, *a); f = face.copy(); f[a[0]] *= -1
        if b: r = mirror(rx, *b)
        key = tuple(t[:2].round(4)); 
        if key not in vc: vc[key] = visible(t[:2], P, O)
        d1, d2 = P-t, P-r; r1, r2 = np.sqrt((d1**2).sum(1)), np.sqrt((d2**2).sum(1)); c1, c2 = -(d1*N).sum(1)/r1, -(d2*N).sum(1)/r2
        w = np.where(vc[key] & (c1+c2 > 0), (c1+c2)/2, 0)*beam(d1@f/r1)/(r1*r2)*np.exp(-al*(r1+r2))
        fl = ((a == (2, 0))+(b == (2, 0))); dep(y[0 if not (a or b) else 1+fl], (r1+r2)/C, w*REF**(bool(a)+bool(b)-fl))
    return y
GX, GY = np.meshgrid(np.arange(-1.05, 1.05, .012), np.arange(1.1, 3., .012))
def work(a):
    k, part, parts = a; tx, rx, face = cfg2(k); idx = np.arange(len(tx))[part::parts]; rng = np.random.default_rng(100*k+part)
    P, N, O = scene(); q = O != 200; P, N, O = P[q], N[q], O[q]; vc = {}
    c, n = ball(np.array([0, 2., 0]), .05, 800); sig = abs(echo(np.zeros(3), np.zeros(3), fwd, c, n, True)).max()*10**(-21/20)
    I = np.zeros((5,)+GX.shape, complex)
    for i in idx:
        e1, e2 = rng.normal(size=(2, 3))*1e-3; e2 = e1 if k != 1 else e2; T, Rr = tx[i]+(e1 if k != 1 else 0), rx[i]+e2
        o = objects(T, Rr, face[i], P, N, O, vc)
        def room(back, rf, T=T, Rr=Rr, c=1.):
            y = np.zeros(NT, complex); S = shell(T, Rr, face[i], back); dep(y, np.array([s[0] for s in S])/c, np.array([s[1]*rf**s[2] for s in S])); return y
        rep = rng.normal(size=3)*.3e-3; cc = 1+.00175*.1          # empty-room run: 0.3 mm repeat error, 0.1 C warmer
        ob = lambda rf: o[0]+o[1]+rf*o[2]+rf**2*o[3]
        full, rug = ob(REF)+room(False, REF), ob(RUG)+room(False, RUG); T2 = T+(rep if k != 1 else 0)
        Y = np.array([o[0]+room(True, REF), full, full-room(False, REF, T2, Rr+rep, cc), rug-room(False, RUG, T2, Rr+rep, cc), o[0]])
        nz = np.fft.ifft(np.fft.fft(rng.normal(size=(5, NT))+1j*rng.normal(size=(5, NT)))*(H > 0)); nz *= sig/nz.std(); nz[2:4] *= 2**.5; nz[4] = 0
        Y = np.fft.ifft(np.fft.fft(Y)*H)+nz
        d = sum(np.sqrt((GX-p[0])**2+(GY-p[1])**2+p[2]**2) for p in (tx[i], rx[i])); kk = d/C*FS; k0 = kk.astype(int); g = kk-k0
        I += (Y[:, k0]*(1-g)+Y[:, k0+1]*g)*np.exp(2j*np.pi*FC*d/C)
    return k, I
if __name__ == "__main__":
    jobs = [(0, p, 2) for p in range(2)]+[(k, p, 16) for k in (1, 2) for p in range(16)]; A = {k: 0 for k in range(3)}
    with Pool(7) as pool:
        for k, I in pool.imap_unordered(work, jobs[::-1]): A[k] = A[k]+I
    P, _, O = scene(); f = O < 200; Pt = P[f, :2]
    spots = {"bottle": (-.05, 1.51), "box": (-.48, 1.81), "post1": (.33, 1.715), "post2": (.67, 1.715), "post3": (.33, 2.055), "post4": (.67, 2.055), "rods": (.245, 1.345)}
    near = np.zeros(GX.shape, bool)
    for p in Pt[::7]: near |= np.hypot(GX-p[0], GY-p[1]) < .12
    bg = ~near & (GY < 2.6)
    RN = ["rail (1 mic)", "clock arm, 8 mics", "turning column, 8 mics"]; CN = ["back wall only\n(as before)", "hard closed room", "hard room,\nempty room subtracted", "same, plus rug on floor"]
    fig, ax = plt.subplots(3, 4, figsize=(13, 10), sharex=True, sharey=True, layout="constrained")
    for k in range(3):
        J = abs(A[k])*GY**2; r0 = max(J[4][np.hypot(GX-x, GY-y) < .08].max() for x, y in spots.values())
        for j in range(4):
            d = 20*np.log10(J[j]/r0+1e-9); im = ax[k, j].pcolormesh(GX, GY, d, cmap=SEQ, vmin=-30, vmax=0, rasterized=True); ax[k, j].plot(*Pt.T, ",", color=ORANGE, alpha=.6)
            ax[k, j].set(aspect="equal", xlim=(-1.05, 1.05), ylim=(1.1, 3)); ax[k, j].grid(False)
            pk = {n: d[np.hypot(GX-x, GY-y) < .08].max() for n, (x, y) in spots.items()}; b = d[bg].max(); rm = 10*np.log10((10**(d[bg]/10)).mean())
            print(f"{RN[k]:24s} {CN[j].replace(chr(10), ' '):42s} strongest false echo {b:6.1f} dB, average clutter {rm:6.1f} dB, objects above strongest false echo: {sum(v > b for v in pk.values())}/7, 10 dB above average clutter: {sum(v > rm+10 for v in pk.values())}/7")
            if k == 0: ax[k, j].set_title(CN[j], fontsize=10)
        ax[k, 0].set_ylabel(RN[k]+"\ndistance [m]")
    for a in ax[2]: a.set_xlabel("x [m]")
    fig.colorbar(im, ax=ax, label="level relative to the strongest object [dB]", shrink=.6); fig.savefig(FIG/"13_hard_room.png"); print("wrote figures/13_hard_room.png")
