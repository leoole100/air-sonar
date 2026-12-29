#!/usr/bin/env python3
"""Handheld datasets from the phone: sonar, motion sensors and camera pictures on one clock (phone clock, seconds from the start).
  dataset.py list                 show the recordings
  dataset.py unpack [id]          write datasets/<id>/{audio.wav, *.csv, frames/, meta.json} and check it
  dataset.py show [id]            overview picture datasets/<id>/overview.png
In Python: d = dataset.load(id);  t, p, r = dataset.pings(d)   -> time of each ping, echo profile per ping and microphone, distance axis"""
import csv, json, re, shutil, struct, sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks
import sonar0d as s
ROOT = Path(__file__).resolve().parent; DIR = ROOT/"datasets"; FS = s.FS
COLS = dict(motion="t,ax_g,ay_g,az_g,ax,ay,az,rot_alpha,rot_beta,rot_gamma", orientation="t,alpha,beta,gamma", gyro="t,wx,wy,wz", accel="t,ax,ay,az", mag="t,mx,my,mz")

def ids(): return sorted(p.name for p in DIR.glob("*") if re.fullmatch(r"\d{8}-\d{6}", p.name))
def pieces(id):
    for f in sorted((DIR/id/"raw").glob("*.bin")):
        b = f.read_bytes(); n = struct.unpack("<I", b[:4])[0]; yield json.loads(b[4:4+n]), memoryview(b)[4+n:]

def clock_shift(L):
    """Android gives gyro/accel times since the phone was switched on. The same accelerometer is also in 'motion' with page time: line them up."""
    if len(L["accel"]) < 50 or len(L["motion"]) < 50: return L["gyro"][0][0] if L["gyro"] and abs(L["gyro"][0][0]) > 60 else 0.
    a, m = np.array(L["accel"], float), np.array([q[:4] for q in L["motion"]], float); o = a[-1, 0]-m[-1, 0]
    def miss(v): t = a[:, 0]-v; k = (t > m[2, 0]) & (t < m[-3, 0]); return np.mean([np.mean((np.interp(t[k], m[:, 0], m[:, q])-a[k, q])**2) for q in (1, 2, 3)])
    for w, h in ((1., .01), (.02, .0005)): v = o+np.arange(-w, w+h/2, h); o = v[np.argmin([miss(u) for u in v])]
    return float(o)

def unpack(id):
    """Sort the raw pieces into ordinary files. Safe to repeat."""
    D = DIR/id; H = list(pieces(id)); meta = next(h["meta"] for h, _ in H if h.get("meta")); t0 = meta["start"]; [meta.update(h["meta"]) for h, _ in H if h.get("meta")]
    A = [(f, b[f["at"]:f["at"]+f["size"]]) for h, b in H for f in h["files"] if f["kind"] == "audio"]; A.sort(key=lambda a: a[0]["frame"]); ch = max(a[0]["channels"] for a in A); first = A[0][0]["frame"]
    n = max(a[0]["frame"]+len(a[1])//2//a[0]["channels"] for a in A)-first; x = np.zeros((n, ch), np.int16); got = 0; arr = []
    for f, b in A: y = np.frombuffer(b, "<i2").reshape(-1, f["channels"]); i = f["frame"]-first; x[i:i+len(y)] = y if f["channels"] == ch else y[:, :1]; got += len(y); arr.append((i+len(y), (f["arrived"]-t0)/1000))
    arr = np.array(arr); rate = meta["audio"]["context_rate"]; late = arr[:, 1]-arr[:, 0]/rate                    # messages can only arrive late: the earliest ones show the clock
    k = np.arange(len(late))//max(1, len(late)//12); low = np.array([(arr[k == j, 0][late[k == j].argmin()], late[k == j].min()) for j in np.unique(k)]); slope, off = np.polyfit(low[:, 0]/rate, low[:, 1], 1) if len(low) > 5 else (0., late.min())
    meta["audio_clock"] = dict(offset=float(off), drift=float(slope), note="time of sample k = offset + k/rate*(1+drift); still contains the constant delay of the microphone path")
    wavfile.write(D/"audio.wav", int(rate), x if ch > 1 else x[:, 0]); (D/"frames").mkdir(exist_ok=True); rows = []; ev = []; ck = []; count = {}
    for h, b in H:
        for f in h["files"]:
            if f["kind"] == "frame": r = f["row"]; (D/f"frames/{r[0]:05d}.jpg").write_bytes(b[f["at"]:f["at"]+f["size"]]); rows.append([r[0], (r[1]-t0)/1000, "" if r[2] is None else (r[2]-t0)/1000, *r[3:]])
        ev += [[(t-t0)/1000, e] for t, e in h["log"]["events"]]; ck += h["log"]["clock"]
    def table(name, head, R):
        with open(D/f"{name}.csv", "w", newline="") as o: w = csv.writer(o); w.writerow(head.split(",")); w.writerows(R)
        count[name] = len(R)
    logs = {n: sorted([(r[0]-t0)/1000, *["" if v is None else v for v in r[1:]]] for h, _ in H for r in h["log"][n]) for n in COLS}; meta["sensor_clock"] = shift = clock_shift(logs)
    for name, head in COLS.items(): table(name, head, [[q[0]-shift, *q[1:]] for q in logs[name]] if name in ("gyro", "accel", "mag") else logs[name])
    table("frames", "frame,t_shown,t_captured,media_time,width,height,screen_angle", sorted(rows)); table("events", "t,event", ev); table("clock", "now_ms,wall_ms,time_origin_ms,audio_time,output_audio_time,output_now_ms", ck)
    meta.update(channels=ch, samples=n, lost_samples=int(n-got), counts=count, missing_pieces=sorted(set(range(H[-1][0]["n"]+1))-{h["n"] for h, _ in H})); (D/"meta.json").write_text(json.dumps(meta, indent=1)); return meta

def load(id=None):
    id = id or ids()[-1]; D = DIR/id
    if not (D/"meta.json").exists(): unpack(id)
    m = json.loads((D/"meta.json").read_text()); d = dict(id=id, dir=D, meta=m, audio=wavfile.read(D/"audio.wav")[1].reshape(m["samples"], -1).astype(np.float32)/32768)
    for n in COLS: d[n] = np.genfromtxt(D/f"{n}.csv", delimiter=",", skip_header=1, ndmin=2) if m["counts"][n] else np.zeros((0, len(COLS[n].split(","))))
    d["frames"] = np.genfromtxt(D/"frames.csv", delimiter=",", skip_header=1, ndmin=2); d["events"] = [(float(a), b) for a, b in list(csv.reader(open(D/"events.csv")))[1:]]; return d

def pings(d, rmax=5.):
    """Every chirp separately. Returns times [s, phone clock], complex profiles [ping, microphone, sample] relative to the direct sound, distance axis [m]."""
    c = d["meta"]["config"]; s.T, s.GAP = c["pulse"], c["gap"]; s.set_profile(c); x = d["audio"]; up = s.UP; per = int(round(c["gap"]*FS)); pre, post = int(.002*FS)*up, int(min(c["gap"]*.8, 2*rmax/343+.001)*FS)*up; seg = per*50; edge = per*2; P, K = [], []; back = int(.003*FS)*up
    for a in range(0, len(x), seg):                            # in blocks; the direct sound is the strongest peak of every period
        lo = max(0, a-edge); y = x[lo:a+seg+edge]
        if len(y) < 2*per: break
        z = np.stack([s.compress(y[:, q].astype(float)) for q in range(y.shape[1])]); m = abs(z[0]); n = len(m)//(per*up); level = np.median(m[:n*per*up].reshape(n, -1).max(1))
        for j in find_peaks(m, height=.3*level, distance=int(.6*per*up))[0]:
            e = np.flatnonzero(m[max(0, j-back):j] > .5*m[j])
            if len(e): j = max(0, j-back)+int(e[0]); j += int(m[j:j+back//10].argmax())      # an echo can beat the direct sound
            if a*up <= j+lo*up < (a+seg)*up and j >= pre and j+post < len(m): P.append(z[:, j-pre:j+post].astype(np.complex64)); K.append(j+lo*up)
    if not P: return np.zeros(0), np.zeros((0, x.shape[1], pre+post)), np.zeros(pre+post)
    P, K = np.array(P), np.array(K); lev = abs(P[:, 0, pre]); ok = lev > .3*np.median(lev); P, K = P[ok], K[ok]; P = P/P[:, :1, pre:pre+1]; ac = d["meta"]["audio_clock"]
    return ac["offset"]+K/up/FS*(1+ac["drift"]), P, ((np.arange(pre+post)-pre)/(FS*up)*s.speed(c.get("temp", 20))+c["sep"])/2

def check(id):
    """Unpack and judge. Returns what the phone shows."""
    m = unpack(id); d = load(id); c = m["config"]; T = m["samples"]/FS; bad = []; t, P, r = pings(d); want = T/c["gap"]; hi = float(abs(d["audio"]).max()); clip = float((abs(d["audio"]) > .985).mean())
    rate = lambda a: (len(a)-1)/(a[-1, 0]-a[0, 0]) if len(a) > 5 else 0; g = d["gyro"] if len(d["gyro"]) else d["motion"]; f = d["frames"]; fr = (len(f)-1)/(f[-1, 1]-f[0, 1]) if len(f) > 5 else 0; same = m["channels"] > 1 and bool(np.array_equal(d["audio"][:, 0], d["audio"][:, 1]))
    if clip > 1e-5: bad.append("The sound was too loud. I have lowered the volume, please record again.")
    elif len(t) < .8*want: bad.append("Many chirps were not heard. Turn the media volume up and keep the bottom of the phone free.")
    cover = lambda a: (a[-1, 0]-a[0, 0])/T if len(a) > 5 else 0; hole = lambda a: np.diff(a[:, 0]).max() if len(a) > 5 else 99
    if not rate(g): bad.append("The motion sensors sent nothing. Allow motion sensors in the browser's site settings.")
    elif cover(g) < .9 or hole(g) > .5: bad.append("The motion data has gaps.")
    if fr < 3 or cover(f[:, 1:]) < .85: bad.append("There are too few camera pictures.")
    if m["missing_pieces"] or m["lost_samples"] > .01*m["samples"]: bad.append("A part of the recording is missing.")
    mics = f"{m['channels']} microphone channel"+("s" if m["channels"] > 1 else "")+(" (identical)" if same else "")
    res = dict(ok=not bad, advice=" ".join(bad), lines=[f"{T:.0f} seconds", f"{len(t)} of about {want:.0f} chirps heard, {mics}", f"Motion sensors: {rate(g):.0f} per second", f"Camera: {len(f)} pictures, {fr:.1f} per second"], clipped=clip, peak=hi, pings=len(t), motion_rate=rate(g), camera_rate=fr); (DIR/id/"check.json").write_text(json.dumps(res, indent=1)); return res

def show(id):
    sys.path.insert(0, str(ROOT/"sim")); from common import plt, SEQ, INK
    d = load(id); t, P, r = pings(d); f, a = plt.subplots(3, 1, figsize=(13, 10), sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[2.4, 1, 1])); m = (r > .15) & (r < 3); L = 20*np.log10(abs(P[:, 0][:, m]).T*r[m][:, None]+1e-6)[::8]
    a[0].pcolormesh(t, r[m][::8], L-np.quantile(L, .999), cmap=SEQ, vmin=-30, vmax=0, shading="nearest", rasterized=True); a[0].set(title="Echoes of every chirp", ylabel="distance [m]"); a[0].grid(False); g = d["gyro"]
    if len(g): [a[1].plot(g[:, 0], np.degrees(g[:, k+1]), lw=1, label="xyz"[k]) for k in range(3)]; a[1].legend()
    elif len(d["motion"]): [a[1].plot(d["motion"][:, 0], d["motion"][:, 7+k], lw=1, label=("alpha", "beta", "gamma")[k]) for k in range(3)]; a[1].legend()
    if len(d["motion"]): [a[2].plot(d["motion"][:, 0], d["motion"][:, 1+k], lw=1, label="xyz"[k]) for k in range(3)]; a[2].legend()
    a[1].set(title="Turning speed", ylabel="deg/s"); a[2].set(title="Acceleration including gravity", ylabel="m/s²", xlabel="time [s]"); [x.axvline(q, color=INK, lw=.8, ls=":") for q, _ in d["events"] for x in a]; f.savefig(d["dir"]/"overview.png", dpi=90); print("wrote", d["dir"]/"overview.png")

if __name__ == "__main__":
    a = sys.argv[1:] or ["list"]; id = a[1] if len(a) > 1 else (ids() or [None])[-1]
    if id and not re.fullmatch(r"\d{8}-\d{6}", id): sys.exit("unknown id")
    if a[0] == "list": [print(i, (json.loads((DIR/i/"check.json").read_text())["lines"] if (DIR/i/"check.json").exists() else "incomplete")) for i in ids()]
    elif not id: sys.exit("no datasets yet")
    elif a[0] == "check": print(json.dumps(check(id)))
    elif a[0] == "unpack": print("\n".join(check(id)["lines"]))
    elif a[0] == "show": show(id)
