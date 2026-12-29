"""Animation: the sonar picture builds up as the 39 recordings are added one after the other (backprojection)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, scan
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from common import plt, SEQ, ORANGE, INK
s = scan.s; X, P = scan.profiles(scan.load()["1228212600o"]); P = scan.own_sound_removed(P)
gx, gy = np.arange(-.2, 1.3, .0075), np.arange(.25, 1.45, .0075); XX, YY = np.meshgrid(gx, gy); T = []
for x, q in zip(X, P):
    R = np.hypot(XX-x, YY); k = ((2*np.sqrt(R**2+.0004)-.04)/s.speed(20)+.002)*s.FS*s.UP; a = k.astype(int); u = k-a; T.append((q[a]*(1-u)+q[a+1]*u)*YY)
T = np.array(T); S = np.cumsum(T, 0); near = gy < 1.1; dB = lambda I: 20*np.log10(abs(I)/abs(I)[near].max()+1e-9); one = abs(T)[:, near].max()
fig, ax = plt.subplots(1, 2, figsize=(14, 6.2), dpi=80, layout="constrained", sharey=True); im, dot, done = [], [], []
for a, t in zip(ax, ("This recording alone", "All recordings so far, added as waves")):
    im.append(a.pcolormesh(gx*100, gy*100, np.full(XX.shape, -99.), cmap=SEQ, vmin=-20, vmax=0, shading="nearest", rasterized=True)); a.grid(False); a.set(title=t, xlabel="along the line [cm]", aspect="equal", ylim=(22, 144.5)); done.append(a.plot([], [], "^", color=INK, ms=4)[0]); dot.append(a.plot([], [], "^", color=ORANGE, ms=11)[0])
ax[0].set_ylabel("distance from the phone [cm]"); fig.colorbar(im[1], ax=ax, shrink=.75, label="echo strength [dB]"); head = fig.suptitle(" ", fontsize=15)
labels = [ax[1].text(x, y, t, color=INK, fontsize=11, visible=False) for x, y, t in ((31, 66, "compact object"), (62, 41, "compact object"), (30, 98, "flat object"), (2, 140, "back wall"), (90, 141, "corner"))]
FPS = 10; seq = [n for n in range(len(X)) for _ in range(12 if n < 4 else 6 if n < 10 else 3)]+[len(X)]*40
def draw(n):
    end = n == len(X); n = min(n, len(X)-1); im[0].set_array(20*np.log10(abs(T[n])/one+1e-9)); im[1].set_array(dB(S[n]))
    for d, o in zip(done, dot): d.set_data(X[:n+1]*100, np.full(n+1, 24.5)); o.set_data([X[n]*100], [24.5])
    for l in labels: l.set_visible(end)
    head.set_text(f"{n+1} of {len(X)} phone positions")
an = FuncAnimation(fig, draw, frames=seq, blit=False)
if __name__ == "__main__":
    which = sys.argv[1]; an.save(scan.OUT/f"buildup.{which}", writer=PillowWriter(FPS) if which == "gif" else FFMpegWriter(FPS, extra_args=["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]))
