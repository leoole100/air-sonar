"""Labelled picture of the 39-stop phone scan of 28 December 2026."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, scan
from common import plt, SEQ, ORANGE, INK, MUTED
G = scan.load(); X, P = scan.profiles(G["1228212600o"]); print("sessions:", [len(g) for g in scan.sessions(P)]); P = scan.own_sound_removed(P); s = scan.s
gx, gy = np.arange(-.3, 1.3, .005), np.arange(.25, 1.5, .005); I, Q = scan.image(X, P, gx, gy, .04, 20); L = 20*np.log10(I/I[gy < 1.1].max()+1e-9)
def extent(x0, x1, y0, y1, drop=6):
    a, b = (gx >= x0) & (gx <= x1), (gy >= y0) & (gy <= y1); J = I[np.ix_(b, a)]; i, k = np.unravel_index(J.argmax(), J.shape); on = J > J.max()*10**(-drop/20); xs, ys = gx[a][on.any(0)], gy[b][on.any(1)]
    return "peak at %.0f, %.0f cm (%.0f dB, coherence %.2f); at -%d dB: %.0f to %.0f along, %.0f to %.0f away" % (gx[a][k]*100, gy[b][i]*100, 20*np.log10(J.max()/I[gy < 1.1].max()), Q[np.ix_(b, a)][i, k], drop, *(100*np.r_[xs.min(), xs.max(), ys.min(), ys.max()]))
for n, b in dict(A=(.15, .33, .55, .70), B=(.48, .66, .28, .45), flat=(.2, .7, .84, .98), wall=(0, .95, 1.30, 1.40), corner=(1.0, 1.25, 1.25, 1.45)).items(): print(f"{n:7s}", extent(*b), "" if n != "flat" else "| -10 dB: "+extent(*b, 10).split("; ")[1])
fig, ax = plt.subplots(1, 2, figsize=(16, 6.6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.75])); t = np.arange(P.shape[1])/(s.FS*s.UP)-.002; R = (t*s.speed(20)+.04)/2; m = (R > .25) & (R < 1.5); A = 20*np.log10(abs(P[:, m]).T*R[m][:, None]+1e-9)
ax[0].pcolormesh(X*100, R[m][::8]*100, (A-A.max())[::8], cmap=SEQ, vmin=-28, vmax=0, shading="nearest", rasterized=True); ax[0].set(title="Echoes at each of the 39 positions", xlabel="phone position [cm]", ylabel="echo distance [cm]")
im = ax[1].pcolormesh(gx*100, gy*100, L, cmap=SEQ, vmin=-20, vmax=0, shading="nearest", rasterized=True); ax[1].plot(X*100, np.full(len(X), 27), "^", color=INK, ms=4); ax[1].text(80, 27, "phone positions", va="center", fontsize=10, color=INK); ax[1].set(title="Focused: seen from above", xlabel="along the line [cm]", ylabel="distance from the phone [cm]", aspect="equal")
for x, y, t in ((31, 67, "compact object"), (62, 41, "compact object"), (30, 99, "flat object, about 20 cm wide"), (2, 141, "back wall"), (94, 143, "room corner")): ax[1].text(x, y, t, color=INK, fontsize=11)
for a in ax: a.grid(False)
fig.colorbar(im, ax=ax[1], shrink=.8, label="echo strength [dB]"); fig.savefig(scan.OUT/"second_picture.png", dpi=120)
