"""Drawing (not a simulation) of the two proposed builds and their shared wiring. Main dimensions to scale."""
from common import *
from matplotlib.patches import FancyBboxPatch
G = "#c2c2c2"; LIGHT = "#cce3fd"
def pr(p): p = np.atleast_2d(np.asarray(p, float)); return np.c_[p[:, 0]+.52*p[:, 1], p[:, 2]+.30*p[:, 1]]   # oblique view: x right, y away, z up
def ln(a, p, **k): q = pr(p); a.plot(q[:, 0], q[:, 1], **{**dict(color=INK, lw=1.5, solid_capstyle="round"), **k})
def fill(a, p, **k): q = pr(p); a.fill(q[:, 0], q[:, 1], **{**dict(fc="#f3f3f3", ec=G, lw=1), **k})
def circ(c, r, n=80, plane="xy", t0=0, t1=2*np.pi):
    t = np.linspace(t0, t1, n); z = 0*t; o = {"xy": (np.cos(t), np.sin(t), z), "xz": (np.cos(t), z, np.sin(t))}[plane]; return np.array(c)+r*np.c_[o]if False else np.array(c)+r*np.stack(o, 1)
def tx(a, p, s, d=(0, 0), **k):
    q = pr(p)[0]; kw = {**dict(fontsize=8.5, ha="center", va="center"), **k}
    if d == (0, 0): a.text(*q, s, **kw)
    else: a.annotate(s, q, xytext=(q[0]+d[0], q[1]+d[1]), arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8, shrinkB=3), **kw)
def dim(a, p, q, s, off):
    P, Q = pr(p)[0], pr(q)[0]; a.annotate("", P, Q, arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1)); m = (P+Q)/2; a.text(m[0]+off[0], m[1]+off[1], s, color=MUTED, fontsize=8.5, ha="center", va="center")
def mics(a, P): q = pr(P); a.plot(q[:, 0], q[:, 1], "o", color=BLUE, mec="w", ms=9, zorder=6)
def cyl(a, c, r, h, **k):
    b, t = circ(c, r), circ(np.array(c)+[0, 0, h], r); q = pr(b); i, j = q[:, 0].argmin(), q[:, 0].argmax(); T = pr(t)
    a.fill(np.r_[q[:, 0], T[:, 0]], np.r_[q[:, 1], T[:, 1]], fc="none", ec="none"); lo = q[np.argsort(q[:, 0])]
    pts = np.r_[pr(b)[(np.arange(80) >= 0)], T]; from_hull = __import__("scipy.spatial", fromlist=["ConvexHull"]).ConvexHull(pts); h_ = pts[from_hull.vertices]
    a.fill(h_[:, 0], h_[:, 1], **{**dict(fc="#f3f3f3", ec=INK, lw=1.2, zorder=3), **k}); a.fill(T[:, 0], T[:, 1], **{**dict(fc="#ffffff", ec=INK, lw=1.2, zorder=3), **k})
fig = plt.figure(figsize=(13, 9.6)); gs = fig.add_gridspec(2, 2, height_ratios=[2.1, 1], hspace=.0, wspace=.04)
A, B, W = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
for a in (A, B, W): a.axis("off")
# A: turntable + column
A.set_title("A  Object scanner: turntable + column of 8 mics", fontsize=12, fontweight="bold"); A.set_aspect("equal")
fill(A, [(-.35, -.15, 0), (.45, -.15, 0), (.45, 1.5, 0), (-.35, 1.5, 0)], fc="#fafafa")
fill(A, [(-.3, 1.42, 0), (.4, 1.42, 0), (.4, 1.42, .62), (-.3, 1.42, .62)], fc="#e7e7e7"); tx(A, (.05, 1.42, .52), "soft absorber (foam, blanket)")
cyl(A, (0, 1, 0), .06, .05); cyl(A, (0, 1, .05), .17, .02); cyl(A, (0, 1, .07), .05, .2, fc=LIGHT, zorder=5)
r = circ((0, 1, .09), .22, t0=-2.7, t1=-.3); ln(A, r, color=ORANGE, lw=2, zorder=6); q = pr(r[-3:]); A.annotate("", q[-1], q[0], arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2), zorder=7)
tx(A, (.05, 1, .2), "object", (.33, .02)); tx(A, (.16, .94, .06), "turntable,\nmotor below", (.42, -.04))
ln(A, [(0, 0, 0), (0, 0, .56)], color=G, lw=7); Z = np.linspace(.04, .53, 8); M = np.c_[0*Z, 0*Z, Z]; mics(A, M)
tx(A, (0, 0, .53), "8 × MS3625,\n7 cm apart", (-.24, .12)); 
fill(A, [(.09, 0, .22), (.21, 0, .22), (.21, 0, .34), (.09, 0, .34)], fc=ORANGE, ec="w", zorder=5); ln(A, circ((.15, 0, .28), .04, plane="xz"), color="w", zorder=6); ln(A, [(0, 0, .28), (.09, 0, .28)], color=G, lw=4, zorder=2)
tx(A, (.15, 0, .22), "small speaker\n(does not move)", (.12, -.13))
fill(A, [(-.3, 0, .02), (-.14, 0, .02), (-.14, 0, .09), (-.3, 0, .09)], fc="#008a17", ec="w", zorder=5); tx(A, (-.22, 0, .055), "Pico", color="w", zorder=7)
for z in (.34, .40, .46): ln(A, [(.17, .1, z-.06), (.0, .8, .19)], color=ORANGE, lw=.7, alpha=.45, ls=":")
dim(A, (.3, 0, 0), (.3, 1, 0), "1 m from mics to object", (.3, -.06)); dim(A, (-.09, 0, .04), (-.09, 0, .53), "50 cm", (-.09, .05))
# B: turning column (vertical axis)
B.set_title("B  Room scanner: the same column on a turning arm", fontsize=12, fontweight="bold"); B.set_aspect("equal")
fill(B, [(-.8, -.75, 0), (.8, -.75, 0), (.8, 1.9, 0), (-.8, 1.9, 0)], fc="#fafafa")
fill(B, [(-.7, 1.8, 0), (.75, 1.8, 0), (.75, 1.8, .8), (-.7, 1.8, .8)], fc="#f3f3f3"); tx(B, (.6, 1.8, .7), "wall")
cyl(B, (-.52, 1.5, 0), .06, .28, fc=LIGHT); b = lambda x, y, z: (.2+.3*x, 1.35+.3*y, .3*z)
for f in ([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]): fill(B, [b(*v) for v in f], fc=LIGHT, ec=INK, zorder=3)
tx(B, (.86, 1.05, -.02), "scene, 1-3 m away\n(drawn closer)", ha="left")
h = .5; ln(B, circ((0, 0, h), .5), color=G, lw=1, ls="--")
for x, y in ((-.22, -.1), (.22, -.1), (0, .25)): ln(B, [(0, 0, .16), (x, y, 0)], color=G, lw=5)
ln(B, [(0, 0, h), (0, 0, .16)], color=G, lw=8)
th = np.deg2rad(-25); u = np.array([np.cos(th), np.sin(th), 0]); H = np.array([0, 0, h]); ln(B, [H-.27*u, H+.5*u], color="#8a8a8a", lw=6, zorder=4)
q = pr(H-.27*u)[0]; B.plot(*q, "s", color="#8a8a8a", ms=15, zorder=5); tx(B, H-.27*u, "counterweight", (.12, .2))
E_ = H+.5*u; ln(B, [E_+[0, 0, -.28], E_+[0, 0, .28]], color=G, lw=7, zorder=5); mics(B, E_+np.c_[0*Z, 0*Z, np.linspace(-.25, .25, 8)])
sp_ = E_+np.array([.11, 0, 0]); q = pr(sp_)[0]; B.plot(*q, "s", color=ORANGE, mec="w", ms=21, zorder=7); B.plot(*q, "o", mfc="none", mec="w", ms=11, zorder=8); tx(B, sp_, "speaker beside the\ncolumn, facing out", (.5, -.12))
tx(B, E_+[0, 0, -.25], "8 mics in a\n50 cm column", (.12, -.2))
g_ = H+.16*u; q = pr(g_)[0]; B.text(*q, "Pico", color="w", fontsize=8.5, ha="center", va="center", zorder=9, bbox=dict(fc="#008a17", ec="w", boxstyle="square,pad=.35"))
tx(B, (0, 0, .3), "motor in the stand,\nvertical axis", (-.42, -.02)); a_, b_ = H+np.array([0, 0, .1]), E_+np.array([-.02, 0, .1]); dim(B, a_, b_, "50 cm", (.02, .06))
r = circ(H+[0, 0, .0], .62, t0=np.deg2rad(150), t1=np.deg2rad(215)); ln(B, r, color=ORANGE); p_ = pr(r); B.annotate("", p_[-1], p_[-6], arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2)); tx(B, H+np.array([-.62, 0, .0]), "one full turn\nin about 25 s,\nthen back", (-.22, .3))
A.set(xlim=(-.55, 1.4), ylim=(-.12, 1.1)); B.set(xlim=(-1.25, 1.85), ylim=(-.3, 1.45))
# wiring
W.set(xlim=(0, 13), ylim=(0, 4)); W.set_title("Shared wiring", fontsize=12, fontweight="bold")
def box(x, y, w, h, s, fc="#f3f3f3", c=INK): W.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.1", fc=fc, ec=G)); W.text(x+w/2, y+h/2, s, ha="center", va="center", color=c, fontsize=9)
def arr(x0, y0, x1, y1, s, both=False): W.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="<->" if both else "-|>", color=INK, lw=1.4)); W.text((x0+x1)/2, y0+.12, s, ha="center", va="bottom", fontsize=8.5, color=MUTED)
box(.3, 1.3, 1.6, 1.3, "PC\nimaging"); box(4.3, .5, 1.9, 2.9, "Raspberry Pi\nPico", "#008a17", "w")
box(9.1, 2.2, 3.4, 1.2, "8 × MS3625 mics\n(L/R pin: one of each pair to GND, other to 3.3 V)".replace("(L/R pin: one of each pair", "L/R pin: one of each pair\n").replace("3.3 V)", "3.3 V"), BLUE, "w")
box(9.1, 1.25, 1.6, .65, "MAX98357A amp"); box(11.4, 1.25, 1.1, .65, "speaker", ORANGE); box(9.1, .4, 1.6, .6, "motor driver"); box(11.4, .4, 1.1, .6, "motor")
arr(1.9, 1.95, 4.3, 1.95, "USB: raw recordings", True); arr(6.2, 3.0, 9.1, 3.0, "bit clock, word select (also to amp)"); arr(9.1, 2.42, 6.2, 2.42, "4 data lines (2 mics each)"); arr(6.2, 1.57, 9.1, 1.57, "chirp data"); arr(6.2, .7, 9.1, .7, "step, direction"); arr(10.7, 1.57, 11.4, 1.57, ""); arr(10.7, .7, 11.4, .7, "")
fig.savefig(FIG/"setup_diagram.png", bbox_inches="tight"); print("wrote figures/setup_diagram.png")
