"""Two bearing-only arrays -> position. Error map (linearised) + Monte Carlo check."""
from common import *
SIG = 2.0   # deg rms per array: bearing noise + orientation error
rng = np.random.default_rng(2)
def rms(P, B, sig):
    J = 0
    for a in (np.array([-B/2, 0]), np.array([B/2, 0])):
        d = P-a; r2 = (d**2).sum(-1); g = np.stack([-d[..., 1]/r2, d[..., 0]/r2], -1)
        J = J+g[..., :, None]*g[..., None, :]/np.deg2rad(sig)**2
    return np.sqrt(np.trace(np.linalg.inv(J+1e-9*np.eye(2)), axis1=-2, axis2=-1))
def mc(p, B, sig, n=20000):
    a, b = np.array([-B/2, 0]), np.array([B/2, 0])
    ta = np.arctan2(*(p-a)[::-1])+rng.normal(size=n)*np.deg2rad(sig); tb = np.arctan2(*(p-b)[::-1])+rng.normal(size=n)*np.deg2rad(sig)
    r = B*np.sin(tb)/np.sin(tb-ta); q = a+r[:, None]*np.c_[np.cos(ta), np.sin(ta)]
    return np.median(np.linalg.norm(q-p, axis=1))
x, y = np.meshgrid(np.linspace(-3, 3, 241), np.linspace(.2, 5, 193))
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for k, B in enumerate((1., 3.)):
    e = rms(np.stack([x, y], -1), B, SIG)*100
    im = ax[k].pcolormesh(x, y, np.clip(e, 0, 100), cmap=SEQ, vmin=0, vmax=100, rasterized=True)
    cs = ax[k].contour(x, y, e, [10, 20, 50], colors=INK, linewidths=.8); ax[k].clabel(cs, fmt="%d cm", fontsize=8)
    ax[k].plot([-B/2, B/2], [.2, .2], "^", color=ORANGE, mec="w", ms=11, clip_on=False)
    ax[k].set(title=f"arrays {B:g} m apart, {SIG:g}° bearing error", xlabel="x [m]", aspect="equal"); ax[k].grid(False)
    for p in ((0, 2), (0, 4)):
        print(f"B={B} target {p}: linear rms {rms(np.array(p, float), B, SIG)*100:.0f} cm, MC median {mc(np.array(p, float), B, SIG)*100:.0f} cm")
ax[0].set_ylabel("y [m]"); fig.colorbar(im, ax=ax, label="rms position error [cm]")
fig.savefig(FIG/"3_localisation.png", bbox_inches="tight")
print(f"TDOA alternative: 50 us clock offset between arrays = {50e-6*C*100:.1f} cm path error; 1 ms = {1e-3*C*100:.0f} cm")
