"""Phone slid along a ruler on the floor, 1.5 x 2 m space with two walls: which spacing, length and accuracy are needed?"""
import numpy as np
from common import plt, FIG, C, SEQ, ORANGE
f = np.arange(2000, 13001, 40.); w = .5-.5*np.cos(2*np.pi*(f-2000)/11000); S = .04; rng = np.random.default_rng(1)
# x along the ruler, y into the space. Ruler along the 2 m side: side wall at x=-1.6, back wall at y=1.4. Bottles are cylinders (radius), book a flat board.
BOTTLES = [(-.15, .55, .04, 1.), (.18, .75, .04, 1.)]; BOOK = ((-.10, .95), (.10, .95))
def paths(x):
    out = [(2*(np.hypot(x-a, b)-r), .1*g*np.sqrt(r/.04)/np.hypot(x-a, b)**1.5) for a, b, r, g in BOTTLES]
    p, q = map(np.array, BOOK); n = 12
    for u in (np.arange(n)+.5)/n: d = p+u*(q-p); R = np.hypot(x-d[0], d[1]); out.append((2*R, .05/n**.5/R**1.5))
    return out
def walls(x): return [(2*1.4, .5/1.4), (2*(x+1.6), .25/(x+1.6))]            # side wall is off to the side of the speaker: weaker
def scan(xs, err=0., seed=0, wall=False, sub=None):
    r = np.random.default_rng(seed); D = np.zeros((len(xs), len(f)), complex)
    for i, x in enumerate(xs):
        xe = x+r.normal()*err
        for L, a in paths(xe): D[i] += a*np.exp(-2j*np.pi*f*L/C)
        if wall:
            for L, a in walls(xe): D[i] += a*np.exp(-2j*np.pi*f*L/C)
            if sub is not None:
                xb = x+r.normal()*err
                for L, a in walls(xb): D[i] -= a*np.exp(-2j*np.pi*f*L/C)
    return D
gx, gy = np.arange(-.5, .5001, .01), np.arange(.35, 1.15, .01); X, Y = np.meshgrid(gx, gy)
Lg = np.arange(0, 6, .001); 
def image(D, xs):
    P = np.exp(2j*np.pi*np.outer(Lg, f)/C)@(D*w).T                            # range profiles
    I = np.zeros(X.shape, complex); k0 = 0
    for i, x in enumerate(xs):
        L = 2*np.hypot(X-x, Y); j = L/.001; a = np.floor(j).astype(int); u = j-a; I += (P[a, i]*(1-u)+P[a+1, i]*u)*Y/np.hypot(X-x, Y)
    return abs(I)/len(xs)
near = np.zeros(X.shape, bool)
for a, b, r, _ in BOTTLES: near |= np.hypot(X-a, Y-b+r) < .09
near |= (abs(X) < .18) & (abs(Y-.95) < .10)
db = lambda v: 20*np.log10(v+1e-9)
def score(I):
    top = I[near].max(); k = np.argmin(abs(gy-.51)); band = I[k-3:k+4].max(0); c = band[abs(gx+.15) < .08].max(); on = gx[(band > c/2) & (abs(gx+.15) < .2)]
    return 100*(on.max()-on.min()), db(np.sqrt((I[~near]**2).mean())/top), db(I[~near].max()/top)
if __name__ == "__main__":
    print("spacing/length: width of the near bottle [cm], average and strongest ghost [dB]")
    for ap in (.4, .6, .8):
        for d in (.01, .015, .02, .03, .05):
            xs = np.arange(-ap/2, ap/2+1e-6, d); print(f"length {ap*100:.0f} cm, step {d*100:.1f} cm, {len(xs)} stops:", "%.0f cm  %.0f  %.0f" % score(image(scan(xs), xs)))
    xs = np.arange(-.3, .3001, .02)
    for e in (0, .001, .002, .003, .005, .01): v = np.mean([score(image(scan(xs, e, s), xs)) for s in range(5)], 0); print(f"position error {e*1000:.0f} mm:", "%.0f cm  %.0f  %.0f" % tuple(v))
    for lab, kw in (("walls, no empty scan", {}), ("walls, empty scan subtracted, 2 mm error", dict(sub=1))): print(lab, "%.0f cm  %.0f  %.0f" % score(image(scan(xs, .002, 3, True, **kw), xs)))
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.3), sharey=True)
    for a, (d, t, kw) in zip(ax, ((.05, "5 cm steps", {}), (.02, "2 cm steps", {}), (.02, "2 cm, 2 mm error, walls", dict(err=.002, seed=3, wall=True)), (.02, "same, empty scan subtracted", dict(err=.002, seed=3, wall=True, sub=1)))):
        xs = np.arange(-.3, .3001, d); I = image(scan(xs, **kw), xs); a.pcolormesh(gx, gy, db(I/I[near].max()), cmap=SEQ, vmin=-25, vmax=0, rasterized=True)
        for p, q, r, _ in BOTTLES: a.add_patch(plt.Circle((p, q), r, fill=False, ec=ORANGE))
        a.plot(*zip(*BOOK), color=ORANGE); a.set(title=t, xlabel="along the ruler [m]", aspect="equal"); a.grid(False)
    ax[0].set_ylabel("distance [m]"); fig.tight_layout(); fig.savefig(FIG/"15_phone_scan.png")
