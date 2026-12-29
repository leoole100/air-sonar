#!/usr/bin/env python3
"""0-D sonar: measure the distance to things with one speaker and one mic.

  sonar0d.py make                         write ping.wav, to play on a phone or any speaker
  sonar0d.py play                         play the chirps on this computer's speaker (Bluetooth is fine) while a phone records
  sonar0d.py record -o wall.wav           record from this computer's mic (start ping.wav on the phone meanwhile)
  sonar0d.py live -o wall.wav             play and record on this computer, then analyse
  sonar0d.py analyse wall.wav [--empty empty.wav]   distances + plot; also reads phone formats via ffmpeg
  sonar0d.py tune rec.wav                 compare the phone's two speakers, from the app's Tune button
  sonar0d.py selftest                     check the maths on simulated recordings

Time zero is the direct sound from speaker to mic, so the devices need no common clock.
Set --sep to the speaker-to-mic distance in metres, and --temp to the air temperature."""
import argparse, json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import chirp, find_peaks
from scipy.signal.windows import tukey

FS, F0, F1, T, GAP, PINGS, LEAD = 48000, 2000., 10000., .005, .1, 40, 1.
EQ = dict(kind="none", ir=None)                               # speaker correction, set from the phone app's settings file
UP = 8                                                      # interpolation of the compressed echo

def pulse():
    t = np.arange(int(FS*T))/FS
    return chirp(t, F0, T, F1)*tukey(len(t), .2)

def train(level=.5):
    p = pulse(); n = int(GAP*FS); y = np.zeros(int(2*LEAD*FS)+PINGS*n)
    for k in range(PINGS): i = int(LEAD*FS)+k*n; y[i:i+len(p)] = p
    return level*y

def write(path, y): wavfile.write(path, FS, np.round(np.clip(y, -1, 1)*32767).astype(np.int16))

def read(path, channel=0):
    path = Path(path)
    if not path.exists(): sys.exit(f"no such file: {path}")
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d)/"x.wav"
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(FS), "-c:a", "pcm_f32le", str(wav)], capture_output=True, text=True)
        if r.returncode: sys.exit(f"cannot read {path}: {r.stderr.strip()}")
        y = wavfile.read(wav)[1].astype(float)
    return y if y.ndim == 1 else y[:, min(channel, y.shape[1]-1)]

def set_profile(info):
    """Use the chirp band and speaker correction that the phone app stored with a recording."""
    global F0, F1
    if info.get("band"): F0, F1 = map(float, info["band"])
    EQ.update(kind=info.get("eq") or "none", ir=info.get("ir"))

def compress(x, ideal=False):
    """Matched filter with a Hann taper across the band. Returns the complex envelope signal, UP times oversampled."""
    p = pulse(); n = int(2**np.ceil(np.log2(len(x)+len(p)))); f = np.fft.rfftfreq(n, 1/FS)
    w = np.where((f > F0) & (f < F1), .5-.5*np.cos(2*np.pi*(f-F0)/(F1-F0)), 0)
    S = np.fft.rfft(x, n)*np.fft.rfft(p, n).conj()*w
    if EQ["kind"] != "none" and not ideal:                   # inverse of the measured response, limited to 20 dB
        H = np.fft.rfft(EQ["ir"], n); top = abs(H[(f > F0) & (f < F1)]).max(); g = top/(abs(H)**2+(.1*top)**2); S = S*(abs(H) if EQ["kind"] == "mag" else H.conj())*g
    Z = np.zeros(n*UP, complex); Z[:len(S)] = 2*S
    return np.fft.ifft(Z)[:len(x)*UP]*UP

def average(x):
    """Find every ping by its direct sound, line them up and average. Returns (profile from -2 ms, info)."""
    z = compress(x); a = abs(z); fs = FS*UP; per = int(GAP*fs); pre, post = int(.002*fs), int(.060*fs)
    m = len(a)//per
    if m < 3: sys.exit("recording too short: need at least 3 pings")
    comb = a[:m*per].reshape(m, per); start = int(np.median(comb, 0).argmax())      # ping phase common to the recording
    P, L, pos = [], [], start
    peak = np.median(comb.max(1)); s = int(.004*fs)
    for k in range(m+1):                                    # follow slow clock drift from ping to ping
        lo, hi = pos-s, pos+s
        if hi+post >= len(z): break
        if lo > pre:
            i = lo+int(a[lo:hi].argmax()); early = np.flatnonzero(a[max(lo, i-int(.003*fs)):i] > .5*a[i])
            if len(early):                                  # an echo can beat the direct sound: take the first strong peak
                j = max(lo, i-int(.003*fs))+early[0]; i = j+int(a[j:j+int(.0003*fs)].argmax())
            if a[i] > .3*peak: P.append(z[i-pre:i+post]*np.exp(-1j*np.angle(z[i]))); L.append(a[i]); pos = i
        pos += per
    if len(P) < 3: sys.exit("no regular pings found: is the volume up, and was ping.wav playing?")
    P, L = np.array(P), np.array(L); q = P.mean(0)
    noise = np.sqrt((abs(P-q)**2).mean()/len(P))            # what remains after averaging
    if noise*len(P)**.5 > .2*L.mean(): sys.exit("no clear pings in this recording: is the volume up, and was ping.wav playing?")
    return q, dict(pings=len(P), wobble=20*np.log10(L.max()/L.min()), direct=L.mean(), noise=noise)

def speed(temp): return 331.3*np.sqrt(1+temp/273.15)

def distances(q, sep, temp):
    t = np.arange(len(q))/(FS*UP)-.002; path = t*speed(temp)+sep        # total speaker -> object -> mic path
    return np.sqrt(np.clip((path/2)**2-(sep/2)**2, 0, None)), t

def sidelobes(n):
    """Upper bound of the compressed chirp's own side echoes vs lag (falling hull), relative to its peak."""
    x = np.zeros(int(.02*FS)); p = pulse(); i = int(.005*FS); x[i:i+len(p)] = p; a = abs(compress(x, True)); k = a.argmax(); h = a[k:]/a[k]
    h = np.maximum.accumulate(h[::-1])[::-1]; return np.pad(h[:n], (0, max(0, n-len(h))))

def echoes(q, info, sep, temp, dmin, dmax, count=6):
    d, t = distances(q, sep, temp); a = abs(q); ok = (t > .0004) & (d > dmin) & (d < dmax)
    lim = max(6*info["noise"], 3*np.median(a[ok])); h = 1.6*sidelobes(len(a)); n = np.arange(len(a))
    i, _ = find_peaks(a, height=lim, distance=int(.00015*FS*UP))
    mask = np.zeros(len(a)); keep = []
    for k in sorted(i, key=lambda k: -a[k]):                            # strongest first
        if a[k] < mask[k]: continue                                  # explained by side echoes of stronger peaks
        mask += a[k]*h[abs(n-k)]
        if ok[k]: keep.append(k)
    keep = sorted(keep, key=lambda k: -a[k]*max(d[k], .2))[:count]       # rank by strength, allowing for spreading
    return sorted((float(d[k]), float(20*np.log10(a[k]/info["direct"]))) for k in keep)

def analyse(a):
    side = Path(a.file).with_suffix(".json"); info = json.loads(side.read_text()) if side.exists() else {}
    set_profile(info)
    a.sep = a.sep if a.sep is not None else float(info.get("sep", .1)); a.temp = a.temp if a.temp is not None else float(info.get("temp", 20.))
    print(f"speaker-to-mic {a.sep*100:.1f} cm, air {a.temp:g} C")
    x = read(a.file, a.channel); q, info = average(x)
    if abs(x).max() > .985: print("WARNING: recording is clipping. Lower the volume or move the speaker away from the mic.")
    print(f"{info['pings']} pings found; noise floor {20*np.log10(info['noise']/info['direct']):.0f} dB below the direct sound" .replace("-", ""))
    if info["wobble"] > 3: print(f"WARNING: ping loudness varies by {info['wobble']:.0f} dB. Automatic gain or noise suppression may be on, or something moved.")
    if a.empty:
        e, ie = average(read(a.empty, a.channel)); q = q-e*(np.vdot(e[:int(.0025*FS*UP)], q[:int(.0025*FS*UP)])/np.vdot(e[:int(.0025*FS*UP)], e[:int(.0025*FS*UP)]))
        info["noise"] = np.hypot(info["noise"], ie["noise"]); print("empty-scene recording subtracted")
    E = echoes(q, info, a.sep, a.temp, a.min, a.max)
    print("no clear echoes" if not E else "distance   level (vs direct sound)")
    for d, l in E: print(f"{d:6.3f} m   {l:5.1f} dB")
    sys.path.insert(0, str(Path(__file__).resolve().parent/"sim")); from common import plt, BLUE, ORANGE, MUTED
    d, t = distances(q, a.sep, a.temp); m = (t > 0) & (d < a.max); y = 20*np.log10(abs(q)/info["direct"]+1e-9)
    fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(d[m], y[m], color=BLUE, lw=1.3)
    for dd, l in E: ax.plot(dd, l, "o", color=ORANGE, mec="w", ms=8); ax.annotate(f"{dd:.2f} m", (dd, l), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(20*np.log10(info["noise"]/info["direct"]), color=MUTED, lw=1, ls="--"); ax.set(title=f"Echoes in {Path(a.file).name}", xlabel="distance [m]", ylabel="level relative to direct sound [dB]", xlim=(0, a.max), ylim=(max(-90, y[m].min()-3), 8))
    out = Path(a.file).with_suffix(".png"); fig.tight_layout(); fig.savefig(out); print(f"plot: {out}")

def default(kind): return subprocess.run(["pactl", f"get-default-{kind}"], capture_output=True, text=True).stdout.strip()
def tune(path, plot=True):
    """Response of each speaker: which one to use, over which band. Signal as in webapp/dsp.js TUNE."""
    n, per, ln, f0, f1, block = 10, .2, .02, 1000., 20000., 2.4; x = read(path) if isinstance(path, (str, Path)) else path
    t = np.arange(int(ln*FS))/FS; p = chirp(t, f0, ln, f1)*tukey(len(t), .1); N = 2**int(np.ceil(np.log2(len(x)+len(p)))); fr = np.fft.rfftfreq(N, 1/FS)
    w = ((fr > f0) & (fr < f1))*1.; z = np.fft.irfft(np.fft.rfft(x, N)*np.fft.rfft(p, N).conj()*w, N)[:len(x)]; a = abs(z); q = int(per*FS); out = {}
    need = int((block+n*per)*FS); s = np.array([sum(a[i+k*q:i+k*q+48].max() for k in range(n)) for i in range(0, max(1, len(x)-need), 24)]); lead = int(s.argmax())*24   # start of the left block
    for name, o in (("left", 0), ("right", int(block*FS))):
        i0 = lead+o; seg = np.array([z[max(0, i0+k*q-240):i0+k*q+960] for k in range(1, n) if i0+k*q+960 <= len(z)]); m = np.median(seg, 0); k = int(abs(m).argmax()); hit = np.flatnonzero(abs(m) > .4*abs(m[k]))[0]
        g = np.zeros(4096); u = slice(max(0, hit-24), hit+72); g[:u.stop-u.start] = m[u]*tukey(u.stop-u.start, .3); G = abs(np.fft.rfft(g)); P = np.maximum(abs(np.fft.rfft(p, 4096)), 1e-3*abs(np.fft.rfft(p, 4096)).max()); fg = np.fft.rfftfreq(4096, 1/FS)
        c = np.arange(1500, 19501, 500); r = np.array([20*np.log10(np.sqrt(((G/P**2)[abs(fg-v) < 350]**2).mean())+1e-12) for v in c]); out[name] = dict(level=r, first=(i0-240+hit)/FS-o/FS, peak=float(abs(m[k])))
    return c, out

def show_tune(path):
    c, o = tune(path); top = max(v["level"].max() for v in o.values()); print("kHz    "+" ".join(f"{v/1000:5.1f}" for v in c[::2]))
    for k, v in o.items():
        r = v["level"]-top; ok = c[r > r.max()-15]; print(f"{k:6s} "+" ".join(f"{q:5.0f}" for q in r[::2])+f"   within 15 dB of its peak: {ok.min()/1000:.1f}-{ok.max()/1000:.1f} kHz")
    print(f"right speaker's sound arrives {(o['right']['first']-o['left']['first'])*speed(20)*100:+.1f} cm later than the left's")

def recorder(path):
    src = default("source")
    if "bluez" in src: sys.exit("The default mic is a Bluetooth one. Call mode cuts the bandwidth and cancels echoes: choose the USB mic in the sound settings.")
    Path(path).parent.mkdir(parents=True, exist_ok=True); print("mic:", src); return subprocess.Popen(["pw-record", "--rate", str(FS), "--channels", "1", "--format", "s16", str(path)])
def check_speaker():
    sink = default("sink"); print("speaker:", sink)
    if "auto_null" in sink: sys.exit("This computer has no speaker connected. Connect one (Bluetooth is fine), or use 'make' and play ping.wav on another device.")
def stop(p): p.terminate(); p.wait(timeout=5)

def simulate(objs, sep=.1, temp=20., ppm=0., snr=30., seed=0, bandlimit=True):
    """Fake recording: direct sound, echoes [(distance, relative amplitude)], uneven speaker, clock drift, noise."""
    rng = np.random.default_rng(seed); y = train(.3); n = len(y); f = np.fft.rfftfreq(n, 1/FS); c = speed(temp)
    H = np.exp(-2j*np.pi*f*.0123)
    G = sum((A*np.exp(-2j*np.pi*f*((2*np.sqrt(d*d+(sep/2)**2)-sep)/c)) for d, A in objs), np.ones(len(f), complex))
    if bandlimit: H = H*(1+.5*np.sin(f/900.))*np.exp(-(f/14000)**4)     # +-6 dB ripple like a small speaker
    x = np.fft.irfft(np.fft.rfft(y)*H*G, n); k = np.arange(n)*(1+ppm*1e-6); x = np.interp(k, np.arange(n), x)
    return x+rng.normal(size=n)*np.sqrt((x**2).mean())*10**(-snr/20)

def selftest():
    bad = 0
    def check(name, ok, msg): nonlocal bad; bad += not ok; print(("ok    " if ok else "FAIL  ")+name+": "+msg)
    for name, objs, kw in (("wall at 1.5 m", [(1.5, .06)], {}), ("wall + box", [(.8, .03), (2.2, .05)], {}), ("two objects 5 cm apart", [(1., .05), (1.05, .05)], dict(bandlimit=False)),
                           ("separate devices, clock 100 ppm off", [(1.5, .06)], dict(ppm=100)), ("noisy room", [(2.5, .04)], dict(snr=0)), ("cold room, 5 C", [(3., .05)], dict(temp=5.)),
                           ("echo louder than direct sound", [(.4, 1.3)], {})):
        q, i = average(simulate(objs, **kw)); E = echoes(q, i, .1, kw.get("temp", 20.), .2, 5.)
        err = [min((abs(e[0]-d) for e in E), default=9) for d, _ in objs]
        check(name, max(err) < .01, f"worst error {max(err)*1000:.1f} mm, {len(E)} echoes reported")
    q, i = average(simulate([], seed=3)); check("empty scene", not echoes(q, i, .1, 20., .2, 5.), "no false echoes")
    q, i = average(simulate([(1.5, .3), (1.2, .004)], seed=1)); e, _ = average(simulate([(1.5, .3)], seed=2)); E = echoes(q-e, i, .1, 20., .2, 5.)
    check("weak object, empty scene subtracted", bool(E) and abs(max(E, key=lambda v: v[1])[0]-1.2) < .01, f"found {[round(v[0], 3) for v in E]}")
    try: average(np.random.default_rng(1).normal(size=300000)*.01); check("only background noise", False, "claimed to find pings")
    except SystemExit: check("only background noise", True, "correctly reports no pings")
    sys.exit(bad > 0)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("make"); s.add_parser("play"); s.add_parser("selftest")
    s.add_parser("tune").add_argument("file")
    for c in ("record", "live", "analyse"):
        q = s.add_parser(c)
        if c == "analyse": q.add_argument("file")
        else: q.add_argument("-o", "--out", default="recording.wav")
        if c == "record": q.add_argument("--seconds", type=float, default=12)
        if c != "record":
            q.add_argument("--empty", help="recording of the same scene without the object"); q.add_argument("--sep", type=float, help="speaker-to-mic distance [m] (default: as saved by the phone app, else 0.1)")
            q.add_argument("--temp", type=float, help="air temperature [C] (default: as saved, else 20)"); q.add_argument("--min", type=float, default=.2); q.add_argument("--max", type=float, default=5.); q.add_argument("--channel", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "selftest": selftest()
    if a.cmd == "make": write("ping.wav", train()); print(f"wrote ping.wav ({len(train())/FS:.0f} s, {PINGS} chirps). Start at LOW volume.")
    if a.cmd == "play":
        check_speaker()
        with tempfile.TemporaryDirectory() as d: w = Path(d)/"ping.wav"; write(w, train()); subprocess.run(["pw-play", str(w)], check=True)
    if a.cmd == "record":
        r = recorder(a.out); print(f"recording for {a.seconds:.0f} s: play ping.wav now"); time.sleep(a.seconds); stop(r); print(f"wrote {a.out}\nnext: sonar0d.py analyse {a.out}")
    if a.cmd == "live":
        check_speaker()
        with tempfile.TemporaryDirectory() as d:
            w = Path(d)/"ping.wav"; write(w, train()); r = recorder(a.out); time.sleep(.5); subprocess.run(["pw-play", str(w)], check=True); time.sleep(1.5); stop(r)   # Bluetooth plays late
        a.file = a.out; analyse(a)
    if a.cmd == "tune": show_tune(a.file)
    if a.cmd == "analyse": analyse(a)
if __name__ == "__main__": main()
