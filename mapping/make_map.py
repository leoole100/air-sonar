#!/usr/bin/env python3
"""Recordings -> probability map, picture and 3D page. make_map.py outname id [id ...]     result in datasets/<outname>/   (15 min for two recordings)
Needs scene.npz and pings.npz for every recording (path3d.py, align.py) and, from the second recording on, link.py <first id> <this id>."""
from common_paths import DATA
from surfels import SIGMAS
import sys, subprocess, numpy as np; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
SHIFTS = (0, 9, 17, -9, 26)                                                 # 0: the recording; others: sound shifted against the path = pure chance (two to calibrate, two to test)
def run(script, *a): subprocess.run([sys.executable, str(Path(__file__).with_name(script)), *map(str, a)], check=True)
def main(name, ids):
    O = DATA/name; O.mkdir(exist_ok=True); S = []
    for k, i in enumerate(ids):
        z = dict(np.load(DATA/i/"analysis/scene.npz")); l = np.load(DATA/i/f"analysis/link_{ids[0]}.npz") if k else dict(s=1., R=np.eye(3), t=np.zeros(3)); f = lambda x: l["s"]*x@l["R"].T+l["t"]; S.append(dict(P=f(z["P"]), col=z["col"], C=f(z["C"]), R=np.einsum("ij,njk->nik", l["R"], z["R"]), tc=z["tc"]+1000*k))
    np.savez(O/"scene.npz", **{k: np.concatenate([s[k] for s in S]) for k in S[0]}, S=0)
    def one(n):
        parts = []
        for k, sigma in enumerate(SIGMAS):                                  # several neighbourhood sizes, their spots are pooled
            e, s = O/f"echoes_{n}_{k}.npz", O/f"spots_{n}_{k}.npz"; run("surfels.py", e, SHIFTS[n], sigma, *ids); run("dense.py", e, s); parts.append(dict(np.load(s))); e.unlink(); s.unlink()
        first = 0
        for p in parts: p["chirp"] += first; first += len(p["P"])
        np.savez(O/f"spots_{n}.npz", **{k: np.concatenate([p[k] for p in parts]) for k in ("X", "N", "agree", "d", "chirp", "P")})
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, range(len(SHIFTS))))
    run("probability.py", O/"spots_0.npz", O/"map.npz", O/"spots_1.npz", O/"spots_2.npz", "--test", O/"spots_3.npz", O/"spots_4.npz"); run("map_figure.py", O); run("story_figure.py", O)
main(sys.argv[1], sys.argv[2:])
