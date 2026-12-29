"""Position error when arrays share timing (range differences) as well as bearings. 2-D, linearised + Monte Carlo."""
import numpy as np
from scipy.optimize import least_squares
C = 343.2; rng = np.random.default_rng(0)
L = {"2 arrays, 3 m apart": np.array([[-1.5, 0], [1.5, 0]]), "3 arrays, 3 m triangle side": np.array([[-1.5, 0], [1.5, 0], [0, 2.6]]),
     "4 arrays, 3 x 5 m corners": np.array([[-1.5, 0], [1.5, 0], [-1.5, 5], [1.5, 5]])}
def h(p, A, sb, sr):
    d = p-A; r = np.linalg.norm(d, axis=1)
    out = np.arctan2(d[:, 1], d[:, 0])/sb
    return np.r_[out, (r-r.mean())/sr] if sr else out      # unknown emission time removed
def jac(p, *a): e = 1e-6; return np.stack([(h(p+[e, 0], *a)-h(p-[e, 0], *a)), (h(p+[0, e], *a)-h(p-[0, e], *a))], 1)/(2*e)
def cov(p, *a): J = jac(np.array(p, float), *a); return np.sqrt(np.diag(np.linalg.inv(J.T@J)))*100
sb = np.deg2rad(1.)
for n, A in L.items():
    for p in ((0.1, 2.), (0.1, 4.), (1., 4.)):
        for lab, sr in (("bearings only", 0), ("+ timing, 1 cm range error", .01), ("+ timing, 3 mm", .003)):
            x, y = cov(p, A, sb, sr); print(f"{n:28s} source {p} {lab:27s}: x {x:5.1f}  y {y:5.1f} cm")
# Monte Carlo check of one case
A, p, sr = L["2 arrays, 3 m apart"], np.array([.1, 4.]), .01; z = h(p, A, sb, sr); e = []
for _ in range(400):
    w = rng.normal(size=4); w[2:] -= w[2:].mean(); e.append(least_squares(lambda q: h(q, A, sb, sr)-z-w, p).x-p)
print("MC check, 2 arrays, (0.1,4), 1 cm:", (np.std(e, 0)*100).round(1), "cm")
for f in (4e3, 8e3, 40e3): print(f"{f/1e3:g} kHz: 1/16 wave = {C/f/16*1e3:.1f} mm = {1e6/f/16:.1f} us; 1 C air error over 4 m = {.00175*4*f/C:.2f} wavelengths")
