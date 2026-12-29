"""How far can an active in-air sonar see? Sonar equation, noise-limited.
ASSUMED: noise density N0 (datasheet audio noise is about -12 dB SPL/rtHz; +12 dB margin
for the unspecified ultrasonic band), tweeter level, target strengths, no processing loss."""
from common import *
from scipy.optimize import brentq
N0, DET, M = 0.0, 13.0, 16
TX = {"40 kHz transducer (120 dB @ 30 cm)": (40e3, 120 + 20*np.log10(.3), 2e-3),
      "tweeter chirp 20-40 kHz (90 dB @ 1 m)": (30e3, 90., 10e-3),
      "audible chirp 2-10 kHz (85 dB @ 1 m)": (6e3, 85., 10e-3)}
TS = {"ball, r = 5 cm": 20*np.log10(.05/2), "person (assumed TS -15 dB)": -15., "wall (mirror-like)": None}
def snr(R, f, SL, T, ts):
    a = absorption(f)
    spread = 20*np.log10(2*R) + 3 if ts is None else 40*np.log10(R) - ts
    return SL - spread - 2*a*R - N0 + 10*np.log10(T) + 10*np.log10(M)
print("absorption dB/m:", {f"{f/1e3:g}k": round(float(absorption(f)), 3) for f in (5e3, 10e3, 20e3, 40e3, 60e3, 80e3)})
for n, (f, SL, T) in TX.items():
    print(n, {t: f"{brentq(lambda R: snr(R, f, SL, T, ts)-DET, .05, 2000):.1f} m" for t, ts in TS.items()})
R = np.linspace(.3, 20, 400)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
F = np.geomspace(1e3, 1e5, 200)
ax[0].loglog(F/1e3, absorption(F), color=BLUE)
for f in (10e3, 40e3, 80e3):
    ax[0].plot(f/1e3, absorption(f), "o", color=BLUE, mec="w", ms=8)
    ax[0].annotate(f"{absorption(f):.2f} dB/m", (f/1e3, absorption(f)), xytext=(-8, 4), textcoords="offset points", ha="right")
ax[0].set(title="Air absorbs ultrasound (20 °C, 50 % RH)", xlabel="frequency [kHz]", ylabel="absorption [dB/m]")
for (n, (f, SL, T)), c in zip(TX.items(), (BLUE, ORANGE, AQUA)):
    ax[1].plot(R, snr(R, f, SL, T, TS["ball, r = 5 cm"]), color=c, label=n)
ax[1].axhline(DET, color=MUTED, lw=1, ls="--"); ax[1].text(20, DET+1.5, "detection threshold", ha="right", color=MUTED)
ax[1].set(title="Echo SNR from a 10 cm ball, 16 mics, one ping", xlabel="range [m]", ylabel="SNR after matched filter [dB]", ylim=(-30, 90))
ax[1].legend(fontsize=8)
save(fig, "1_link_budget.png")
