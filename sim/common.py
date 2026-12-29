"""Shared acoustics + plotting helpers. SI units; levels in dB re 20 uPa."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIG = Path(__file__).resolve().parent.parent / "figures"
C = 343.2
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
plt.rcParams.update({
    "figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": .6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titlelocation": "left", "text.color": INK, "legend.frameon": False,
    "lines.linewidth": 2})

def speed_of_sound(T_c):
    return 331.3 * np.sqrt(1 + np.asarray(T_c) / 273.15)

def absorption(f, T_c=20., rh=50.):
    """Atmospheric absorption in dB/m (ISO 9613-1, 1 atm)."""
    f = np.asarray(f, float)
    T, T0 = T_c + 273.15, 293.15
    h = rh * 10 ** (-6.8346 * (273.16 / T) ** 1.261 + 4.6151)
    frO = 24 + 4.04e4 * h * (0.02 + h) / (0.391 + h)
    frN = (T / T0) ** -.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return 8.686 * f**2 * (1.84e-11 * (T / T0) ** .5 + (T / T0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / T) / (frO + f**2 / frO)
        + 0.1068 * np.exp(-3352 / T) / (frN + f**2 / frN)))

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    print("wrote figures/" + name)
