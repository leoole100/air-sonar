"""How big, how many mics, which band? Flat spirals, source in front, equal-power diffuse reverberation."""
from s6_array_layout import *
def one(a):
    n, d, band = a; s, p = spiral(n, d/2, 60)
    return bearing(p, True, band)+(psl(p, 40e3, step=.03), spacing(p)*1e3)
if __name__ == "__main__":
    SZ, CT = (.06, .10, .16, .24), (8, 16, 32); B0 = (1e3, 8e3)
    BANDS = ((300, 3e3), (1e3, 8e3), (4e3, 16e3), (20e3, 40e3))
    jobs = [(n, d, B0) for n in CT for d in SZ]+[(16, .16, b) for b in BANDS]
    with Pool(4) as pool: r = pool.map(one, jobs[::-1], chunksize=1)[::-1]
    for j, q in zip(jobs, r): print(f"n={j[0]:2d} size {j[1]*1e3:3.0f} mm band {j[2][0]/1e3:g}-{j[2][1]/1e3:g} kHz: median {q[0]:.2f} p90 {q[1]:.1f} deg; 40 kHz false peak {q[2]:.1f} dB; min gap {q[3]:.1f} mm")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (n, c) in enumerate(zip(CT, (AQUA, BLUE, ORANGE))):
        ax[0].plot(np.array(SZ)*1e3, [q[1] for q in r[4*i:4*i+4]], "-o", color=c, mec="w", ms=8, label=f"{n} mics")
    ax[0].set(yscale="log", title="90th-percentile bearing error, 1-8 kHz", xlabel="board size [mm]", ylabel="error [deg]"); ax[0].legend()
    y = [q[1] for q in r[12:]]; ax[1].bar(range(4), y, width=.5, color=BLUE)
    for k, v in enumerate(y): ax[1].text(k, v, f"{v:.1f}°", ha="center", va="bottom")
    ax[1].set_xticks(range(4), [f"{b[0]/1e3:g}-{b[1]/1e3:g} kHz" for b in BANDS]); ax[1].grid(axis="x", visible=False)
    ax[1].set(title="Same error by band, 16 mics, 160 mm", ylabel="error [deg]"); save(fig, "7_size_count_band.png")
