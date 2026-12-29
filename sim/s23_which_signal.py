"""Was the chirp the best signal for the phone scan? (1) what limits the real recordings, (2) other signals through the phone's measured response, same peak level."""
import sys, glob, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, sonar0d as s
from scipy.signal import max_len_seq
FS = s.FS; dB = lambda v: 20*np.log10(v+1e-15); C = s.speed(20)
files = sorted(glob.glob(str(Path(s.__file__).parent/"recordings/*free-scan-1228212600o*.json"))); rows, Qs = [], []
for f in files:
    d = json.load(open(f)); s.set_profile(d); x = s.read(f[:-4]+"wav"); z = s.compress(x); a = abs(z); fs = FS*s.UP; per = int(s.GAP*fs); q, info = s.average(x); Q = []
    st = int(np.median(a[:len(a)//per*per].reshape(-1, per), 0).argmax())
    for k in range(len(a)//per+1):
        lo = st+k*per-int(.003*fs)
        if lo < int(.002*fs) or lo+int(.06*fs) > len(a): continue
        i = lo+int(a[lo:lo+int(.006*fs)].argmax())
        if a[i] > .3*info["direct"] and i+int(.02*fs) < len(z): Q.append(z[i:i+int(.02*fs)]/z[i])
    Q = np.array(Q)[1:]; w = slice(int(.0017*fs), int(.008*fs)); m = Q.mean(0); Qs.append(m[w]); rows.append((np.sqrt((abs(Q[:, w]-m[w])**2).sum()/(len(Q)-1)/(w.stop-w.start)/8), abs(m[w]).max(), np.sqrt((abs(m[w])**2).mean())))
r = np.median(np.array(rows), 0); Qs = np.array(Qs)[10:]; res = Qs-np.median(Qs.real, 0)-1j*np.median(Qs.imag, 0)
print("real, relative to direct sound, 30-138 cm: noise after 8 pings %.0f dB, strongest echo %.0f dB, typical level %.0f dB, after removing the phone's own sound: median %.0f dB" % (*dB(r), dB(np.median(abs(res)))))
real_noise = r[0]
# --- simulation: one 0.8 s recording, period 100 ms, all signals deconvolved to the same final pulse shape
rng = np.random.default_rng(1); N = int(.1*FS); K = 8; ir = np.array(d["ir"]); f = np.fft.rfftfreq(N, 1/FS); f0, f1 = s.F0, s.F1; band = (f > f0) & (f < f1); W = np.where(band, .5-.5*np.cos(2*np.pi*(f-f0)/(f1-f0)), 0)
H = np.fft.rfft(ir, N); H = H/abs(H[band]).max(); inv = H.conj()/(abs(H)**2+.01)
G = np.ones(len(f), complex)
for g, R in ((.03, .36), (.035, .62), (.05, .91), (.03, 1.35)): G += g*np.exp(-2j*np.pi*f*2*R/C)
tail = rng.normal(size=N)*np.exp(-np.arange(N)/FS*6.9/.3)*.004; tail[:int(.002*FS)] = 0; G = G+np.fft.rfft(tail)
def chirp(T, tap=.1): n = int(T*FS); t = np.arange(n)/FS; e = np.minimum(1, np.minimum(t, T-t)/(tap*T)); return np.pad(np.sin(2*np.pi*(f0*t+(f1-f0)/2/T*t*t))*np.sin(np.pi/2*np.clip(e, 0, 1))**2, (0, N-n))
def bandpass(x): X = np.fft.rfft(x)*np.clip((f-f0)/500, 0, 1)*np.clip((f1-f)/500, 0, 1); y = np.fft.irfft(X, N); return y/abs(y).max()
def prbs(T): n = int(T*FS); c = max_len_seq(13)[0][:int(T*5500)+1]*2.-1; t = np.arange(n)/FS; x = np.pad(c[(t*5500).astype(int)]*np.sin(2*np.pi*7500*t), (0, N-n)); return bandpass(x)
click = bandpass(np.eye(1, N, 200)[0]); sig = {"click": click, "chirp 5 ms (used)": chirp(.005), "PRBS 5 ms": prbs(.005), "chirp 20 ms": chirp(.02), "chirp 90 ms": chirp(.09, .03), "PRBS 100 ms, continuous": prbs(.1)}
win = slice(int(.0017*FS), int(.008*FS)); ideal = np.fft.irfft(G*H*inv*W, N); top = abs(ideal).max()
def receive(x, sd, dist, rng, matched=False):
    y = x+dist*(x*x-np.mean(x*x))+dist*x**3; Y = np.fft.rfft(y)*H*G+np.fft.rfft(rng.normal(size=N)*sd/np.sqrt(K)); X = np.fft.rfft(x); M = abs(X[band])**2
    D = X.conj()/M.mean() if matched else X.conj()/(abs(X)**2+.01*np.median(M)); return np.fft.irfft(Y*D*inv*W, N), np.fft.irfft(abs(X)**2/M.mean()*H*G*inv*W if matched else H*G*abs(X)**2/(abs(X)**2+.01*np.median(M))*inv*W, N)
err = lambda x, sd, dist, m=False: np.median([dB(np.sqrt(((receive(x, sd, dist, np.random.default_rng(k), m)[0]-ideal)[win]**2).mean())/top) for k in range(20)])
own = lambda x, m: dB(np.sqrt(((receive(x, 0, 0, np.random.default_rng(0), m)[1]-ideal)[win]**2).mean())/top)
lo, hi = 1e-6, 1.
for _ in range(40): mid = np.sqrt(lo*hi); e, _i = receive(sig["chirp 5 ms (used)"], mid, 0, np.random.default_rng(0)); e0, _i = receive(sig["chirp 5 ms (used)"], 0, 0, np.random.default_rng(0)); v = np.sqrt(((e-e0)[win]**2).mean())/top*np.sqrt(2); lo, hi = (mid, hi) if v < real_noise else (lo, mid)
sd = lo; print("error in the echo region relative to direct sound [dB]; background noise set to the measured level (sd %.1e)" % sd); print(f"{'signal':26s}{'noise':>8s}{'1% distortion':>15s}{'own side echoes: simple correlation':>38s}{'deconvolved':>13s}")
for n, x in sig.items():
    A = [receive(x, sd, 0, np.random.default_rng(k))[0]-receive(x, 0, 0, np.random.default_rng(k))[0] for k in range(20)]; B = receive(x, 0, .01, np.random.default_rng(0))[0]-receive(x, 0, 0, np.random.default_rng(0))[0]
    print(f"{n:26s}{dB(np.sqrt(np.mean([(a[win]**2).mean() for a in A]))/top*2**.5):8.0f}{dB(np.sqrt((B[win]**2).mean())/top*2**.5):15.0f}{own(x, True)+3:38.0f}{own(x, False)+3:13.0f}")
