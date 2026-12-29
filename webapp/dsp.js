// 0-D sonar maths, same method as sonar0d.py. Used by index.html and by the node test.
let F0 = 2000, F1 = 10000, EQ = 'none', IR = null, HULL = null;   // chirp band and speaker correction, set by setProfile
const FS = 48000, T = .005, GAP = .1, UP = 4;

function fft(re, im, inv) {                                   // in-place radix-2
  const n = re.length, s = inv ? 1 : -1;
  for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  const C = new Float64Array(n / 2), S = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) { C[i] = Math.cos(2 * Math.PI * i / n); S[i] = s * Math.sin(2 * Math.PI * i / n); }
  for (let h = 1; h < n; h *= 2) for (let k = 0, st = n / (2 * h); k < h; k++) { const c = C[k * st], d = S[k * st];
    for (let i = k; i < n; i += 2 * h) { const j = i + h, a = re[j] * c - im[j] * d, b = re[j] * d + im[j] * c; re[j] = re[i] - a; im[j] = im[i] - b; re[i] += a; im[i] += b; } }
}
function setProfile(p) {                                      // {f0, f1, eq: 'none'|'mag'|'full', ir: speaker+mic response}
  F0 = p?.f0 || 2000; F1 = p?.f1 || 10000; IR = p?.ir || null; EQ = IR ? p.eq || 'none' : 'none'; HULL = null;
}
function correction(n) {                                      // inverse of the measured response, limited to 20 dB; null = none
  if (EQ === 'none') return null; const r = new Float64Array(n), i = new Float64Array(n); r.set(IR); fft(r, i); let top = 0; for (let k = 0; k <= n / 2; k++) { const f = k * FS / n; if (f > F0 && f < F1) top = Math.max(top, Math.hypot(r[k], i[k])); }
  for (let k = 0; k < n; k++) { const m = r[k] ** 2 + i[k] ** 2, g = top / (m + (.1 * top) ** 2); if (EQ === 'mag') { r[k] = Math.sqrt(m) * g; i[k] = 0; } else { r[k] *= g; i[k] *= -g; } } return [r, i];
}
function pulse() {
  const n = Math.floor(FS * T), p = new Float64Array(n), f = .1 * (n - 1);
  for (let i = 0; i < n; i++) { const t = i / FS, e = Math.min(i, n - 1 - i); p[i] = Math.cos(2 * Math.PI * (F0 * t + (F1 - F0) * t * t / (2 * T))) * (e < f ? .5 - .5 * Math.cos(Math.PI * e / f) : 1); }
  return p;
}
function train(pings, lead, level) {
  const p = pulse(), per = Math.round(GAP * FS), y = new Float32Array(Math.round(lead * FS) + pings * per);
  for (let k = 0; k < pings; k++) for (let i = 0; i < p.length; i++) y[Math.round(lead * FS) + k * per + i] = level * p[i];
  return y;
}
// Test signal for "Tune": 10 wide sweeps (1-20 kHz, 20 ms, every 200 ms) on the left speaker, then 10 on the right.
const TUNE = { n: 10, per: .2, len: .02, f0: 1000, f1: 20000, gap: .4, lead: .2 };
function tuneSignal(level) {
  const { n, per, len, f0, f1, gap, lead } = TUNE, m = Math.round(len * FS), block = n * per + gap, L = Math.round((lead + 2 * block) * FS), ch = [new Float32Array(L), new Float32Array(L)];
  for (let s = 0; s < 2; s++) for (let k = 0; k < n; k++) { const o = Math.round((lead + s * block + k * per) * FS); for (let i = 0; i < m; i++) { const t = i / FS, e = Math.min(i, m - 1 - i) / (.05 * m); ch[s][o + i] = level * Math.cos(2 * Math.PI * (f0 * t + (f1 - f0) * t * t / (2 * len))) * (e < 1 ? .5 - .5 * Math.cos(Math.PI * e) : 1); } }
  return ch;
}
function compress(x, ideal) {                                        // matched filter, Hann across the band, analytic, oversampled
  const p = pulse(); let n = 1; while (n < x.length + p.length) n *= 2;
  const a = new Float64Array(n), b = new Float64Array(n), c = new Float64Array(n), d = new Float64Array(n); a.set(x); c.set(p); fft(a, b); fft(c, d); const q = ideal ? null : correction(n);
  const re = new Float64Array(n * UP), im = new Float64Array(n * UP);
  for (let k = 0; k <= n / 2; k++) { const f = k * FS / n; if (f <= F0 || f >= F1) continue; const w = (1 - Math.cos(2 * Math.PI * (f - F0) / (F1 - F0))) / n; re[k] = w * (a[k] * c[k] + b[k] * d[k]); im[k] = w * (b[k] * c[k] - a[k] * d[k]); if (q) { const u = re[k]; re[k] = u * q[0][k] - im[k] * q[1][k]; im[k] = u * q[1][k] + im[k] * q[0][k]; } }
  fft(re, im, true); const m = x.length * UP, abs = new Float64Array(m); for (let i = 0; i < m; i++) abs[i] = Math.hypot(re[i], im[i]);
  return { re: re.subarray(0, m), im: im.subarray(0, m), abs };
}
const median = v => { const s = Float64Array.from(v).sort(); return s[s.length >> 1]; };
const argmax = (a, i, j) => { let m = i; for (let k = i + 1; k < j; k++) if (a[k] > a[m]) m = k; return m; };
const PRE = Math.round(.002 * FS * UP), POST = Math.round(.06 * FS * UP);

function average(x) {                                         // find every ping by its direct sound, line up, average
  const z = compress(x), a = z.abs, fs = FS * UP, per = Math.round(GAP * fs), m = Math.floor(a.length / per);
  if (m < 3) throw Error('The recording is too short.');
  const col = new Float64Array(m), comb = new Float64Array(per), top = [];
  for (let i = 0; i < per; i++) { for (let k = 0; k < m; k++) col[k] = a[k * per + i]; comb[i] = median(col); }
  for (let k = 0; k < m; k++) top.push(a[argmax(a, k * per, (k + 1) * per)]);
  const peak = median(top), s = Math.round(.004 * fs); let pos = argmax(comb, 0, per); const at = [];
  for (let k = 0; k <= m; k++, pos += per) {
    const lo = pos - s, hi = pos + s; if (hi + POST >= a.length) break; if (lo <= PRE) continue;
    let i = argmax(a, lo, hi); const e = Math.max(lo, i - Math.round(.003 * fs));
    for (let j = e; j < i; j++) if (a[j] > .5 * a[i]) { i = argmax(a, j, j + Math.round(.0003 * fs)); break; }   // an echo may beat the direct sound
    if (a[i] > .3 * peak) { at.push(i); pos = i; }
  }
  if (at.length < 3) throw Error('No chirps heard.');
  const n = PRE + POST, re = new Float64Array(n), im = new Float64Array(n), rot = at.map(i => [z.re[i] / a[i], -z.im[i] / a[i]]);
  at.forEach((i, q) => { const [c, d] = rot[q]; for (let k = 0; k < n; k++) { const u = z.re[i - PRE + k], v = z.im[i - PRE + k]; re[k] += (u * c - v * d) / at.length; im[k] += (u * d + v * c) / at.length; } });
  let e = 0; at.forEach((i, q) => { const [c, d] = rot[q]; for (let k = 0; k < n; k++) { const u = z.re[i - PRE + k], v = z.im[i - PRE + k]; e += (u * c - v * d - re[k]) ** 2 + (u * d + v * c - im[k]) ** 2; } });
  const lev = at.map(i => a[i]), direct = lev.reduce((p, q) => p + q) / lev.length, noise = Math.sqrt(e / n) / at.length;
  if (noise * Math.sqrt(at.length) > .2 * direct) throw Error('No clear chirps heard. Turn the volume up?');
  return { re, im, direct, noise, pings: at.length, wobble: 20 * Math.log10(Math.max(...lev) / Math.min(...lev)) };
}
function subtract(q, e) {                                     // remove the empty scene, matched on the direct sound
  const m = Math.round(.0025 * FS * UP); let r = 0, i = 0, s = 0;
  for (let k = 0; k < m; k++) { r += e.re[k] * q.re[k] + e.im[k] * q.im[k]; i += e.re[k] * q.im[k] - e.im[k] * q.re[k]; s += e.re[k] ** 2 + e.im[k] ** 2; } r /= s; i /= s;
  return { ...q, re: q.re.map((v, k) => v - (e.re[k] * r - e.im[k] * i)), im: q.im.map((v, k) => v - (e.re[k] * i + e.im[k] * r)), noise: Math.hypot(q.noise, e.noise * Math.hypot(r, i)) };
}
const speed = temp => 331.3 * Math.sqrt(1 + temp / 273.15);
function toDistance(k, sep, temp) { const path = (k - PRE) / (FS * UP) * speed(temp) + sep; return Math.sqrt(Math.max(0, (path / 2) ** 2 - (sep / 2) ** 2)); }
function hull() {                                             // the chirp's own side echoes: falling upper bound
  if (HULL) return HULL; const x = new Float64Array(960); x.set(pulse(), 240); const a = compress(x, true).abs, k = argmax(a, 0, a.length); HULL = Array.from(a.subarray(k), v => v / a[k]);
  for (let i = HULL.length - 2; i >= 0; i--) HULL[i] = Math.max(HULL[i], HULL[i + 1]); return HULL;
}
function echoes(q, sep, temp, dmin, dmax, count = 5) {
  const n = q.re.length, a = new Float64Array(n), d = new Float64Array(n), ok = []; for (let k = 0; k < n; k++) { a[k] = Math.hypot(q.re[k], q.im[k]); d[k] = toDistance(k, sep, temp); if (k > PRE + .0004 * FS * UP && d[k] > dmin && d[k] < dmax) ok.push(k); }
  const lim = Math.max(6 * q.noise, 3 * median(ok.map(k => a[k]))), h = hull(), mask = new Float64Array(n), gap = Math.round(.00015 * FS * UP); let c = [];
  for (let k = 1; k < n - 1; k++) if (a[k] > lim && a[k] > a[k - 1] && a[k] >= a[k + 1]) c.push(k); c.sort((i, j) => a[j] - a[i]);
  const used = [], keep = [];
  for (const k of c) { if (a[k] < mask[k] || used.some(u => Math.abs(u - k) < gap)) continue; used.push(k); for (let i = Math.max(0, k - h.length + 1); i < Math.min(n, k + h.length); i++) mask[i] += 1.6 * a[k] * h[Math.abs(i - k)]; if (k > PRE + .0004 * FS * UP && d[k] > dmin && d[k] < dmax) keep.push(k); }
  return keep.sort((i, j) => a[j] * Math.max(d[j], .2) - a[i] * Math.max(d[i], .2)).slice(0, count).map(k => ({ k, d: d[k], db: 20 * Math.log10(a[k] / q.direct) }));   // strongest first, allowing for spreading
}
if (typeof module !== 'undefined') module.exports = { tuneSignal, TUNE, setProfile, fft, argmax, median, pulse, FS, UP, PRE, train, average, subtract, echoes, toDistance, speed };
