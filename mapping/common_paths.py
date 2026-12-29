"""Import first: makes the modules in the main folder and in sim/ available, and names the folder with the recordings."""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT/"sim")]; DATA = ROOT/"datasets"
