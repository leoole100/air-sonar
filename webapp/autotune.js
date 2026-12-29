// Fully automatic tuning. The person only places a book when told. io = {play(channels) -> recording, prompt(text, seconds), say(text), save(recording, info)}
if (typeof require !== 'undefined') Object.assign(globalThis, require('./dsp.js'));
const HEAD = 14, IRN = 86, BOOK = [.30, .50], SOUND = 343.2;

function analyseTune(x) {                                      // sweeps -> response of each speaker
  const { n, per, len, f0, f1, gap } = TUNE, q = Math.round(per * FS), block = Math.round((n * per + gap) * FS), m = Math.round(len * FS); let N = 1; while (N < x.length + m) N *= 2;
  const p = tuneSignal(1)[0].slice(Math.round(TUNE.lead * FS), Math.round(TUNE.lead * FS) + m), a = new Float64Array(N), b = new Float64Array(N), c = new Float64Array(N), d = new Float64Array(N); a.set(x); c.set(p); fft(a, b); fft(c, d);
  let top = 0; for (let k = 0; k < N; k++) top = Math.max(top, c[k] ** 2 + d[k] ** 2);
  for (let k = 0; k < N; k++) { const f = Math.min(k, N - k) * FS / N, w = Math.max(0, Math.min(1, (f - f0) / 500)) * Math.max(0, Math.min(1, (f1 - f) / 1000)) / (c[k] ** 2 + d[k] ** 2 + .01 * top) / N, u = a[k]; a[k] = w * (u * c[k] + b[k] * d[k]); b[k] = w * (b[k] * c[k] - u * d[k]); }
  fft(a, b, true); const z = a, A = z.map(Math.abs); let best = -1, st = 0;
  const peak = (i, w) => { let v = 0; for (let k = Math.max(0, i); k < Math.min(x.length, i + w); k++) v = Math.max(v, A[k]); return v; };
  for (let i = 0; i + block + n * q <= x.length + q; i += 24) { let s = 0; for (const o of [0, block]) { const v = []; for (let k = 0; k < n; k++) v.push(peak(i + o + k * q, 48)); s += median(v); } if (s > best) { best = s; st = i; } }
  const side = o => {
    const S = []; for (let k = 1; k < n; k++) { const i = st + o + k * q - 240; if (i >= 0 && i + 960 <= x.length) S.push(z.subarray(i, i + 960)); }
    const v = Float64Array.from({ length: 960 }, (_, i) => median(S.map(r => r[i]))), top = Math.max(...v.map(Math.abs)); let e = 0; for (const r of S) for (let i = 0; i < 960; i++) e += (r[i] - v[i]) ** 2; e = Math.sqrt(e / 960 / S.length);
    let hit = v.findIndex(u => Math.abs(u) > .4 * top); hit = Math.max(HEAD, hit); const ir = Array.from({ length: IRN }, (_, i) => (v[hit - HEAD + i] || 0) * Math.min(1, i / 8, (IRN - 1 - i) / 16));
    const F = [], L = []; for (let f = 1500; f <= 18000; f += 500) { let r = 0, j = 0; ir.forEach((u, i) => { r += u * Math.cos(2 * Math.PI * f * i / FS); j -= u * Math.sin(2 * Math.PI * f * i / FS); }); F.push(f); L.push(10 * Math.log10(r * r + j * j + 1e-20)); }
    const sm = L.map((_, i) => { const w = L.slice(Math.max(0, i - 2), i + 3); return w.reduce((p, u) => p + u) / w.length; }), t = Math.max(...sm), ok = F.filter((_, i) => sm[i] > t - 18);
    return { ir: ir.map(u => +(u / top).toFixed(4)), f0: Math.max(2000, ok[0]), f1: Math.min(16000, Math.max(ok[ok.length - 1], ok[0] + 5000)), peak: top, snr: 20 * Math.log10(top / (e + 1e-12)), hit: hit + o };
  };
  return { left: side(0), right: side(block) };
}
function firstEcho(D) {                                        // the book: first peak at least half as strong as the strongest, 0.15-0.8 m
  const a = D.re.map((v, k) => Math.hypot(v, D.im[k])), K = d => PRE + Math.round(2 * d / SOUND * FS * UP), lo = K(.15), hi = K(.8), m = a[argmax(a, lo, hi)]; if (m < 6 * D.noise) return null;
  for (let k = lo + 1; k < hi; k++) if (a[k] > .5 * m && a[k] >= a[k - 1] && a[k] >= a[k + 1]) {
    let i = lo, j = hi; while (a[i] < .5 * m) i++; while (a[j] < .5 * m) j--; return { L: (k - PRE) / (FS * UP) * SOUND, width: (j - i) / (FS * UP) * SOUND / 2, db: 20 * Math.log10(a[k] / D.direct) }; }
  return null;
}
const fromPath = (L, s) => Math.sqrt(Math.max(0, ((L + s) / 2) ** 2 - (s / 2) ** 2));
function judge(E) {                                            // E: echoes at BOOK distances -> gap that fits best, remaining error, sharpness
  let r = { err: 9, sep: .02 }; for (let s = 0; s <= .16; s += .005) { const e = Math.max(...E.map((v, i) => Math.abs(fromPath(v.L, s) - BOOK[i]))); if (e < r.err - 1e-6) r = { err: e, sep: s }; }
  r.step = (fromPath(E[1].L, r.sep) - fromPath(E[0].L, r.sep)); r.width = (E[0].width + E[1].width) / 2; r.score = r.err + .3 * r.width; return r;
}
async function autotune(io) {
  const mono = (s, y) => { const o = new Float32Array(y.length); return s === 'left' ? [y, o] : [o, y]; }, sides = ['left', 'right']; let vol = .5, x, T, hi;
  await io.prompt('Lay the phone flat with free space around it. Do not touch it until I say finished. No book yet.', 6);
  for (let k = 0; ; k++) {                                     // find a good volume; repeat if the phone was still quiet
    io.say('Testing both speakers, attempt ' + (k + 1) + '…'); x = await io.play(tuneSignal(vol)); hi = 0; for (const v of x) hi = Math.max(hi, Math.abs(v)); T = analyseTune(x); const good = Math.max(T.left.snr, T.right.snr) > 20;
    if (good && hi < .9 && (hi > .25 || vol >= 1)) break; if (k >= 5) { if (good && hi < .985) break; throw Error('I cannot hear the test sounds well enough. Turn up the media volume of the phone and try again.'); }
    if (hi >= .9) vol = Math.max(.01, vol * .5); else vol = Math.min(1, good ? vol * .6 / hi : vol * 1.5);
  }
  await io.save(x, { mode: 'tune', label: 'auto-tune' });
  const use = sides.filter(s => T[s].snr > 15), rec = { left: [], right: [] };
  const round = async name => { for (const s of use) { setProfile(T[s]); io.say('Measuring: ' + name + ', ' + s + ' speaker…'); const r = await io.play(mono(s, train(14, .15, vol))); rec[s].push(r); await io.save(r, { mode: 'auto', label: 'auto-' + name + '-' + s, speaker: s, band: [T[s].f0, T[s].f1], ir: T[s].ir, eq: 'none' }); } };
  await round('empty');
  for (const d of BOOK) { await io.prompt('Stand the book up ' + Math.round(d * 100) + ' centimetres from the microphone end of the phone, then step back.', 20); await round('book-' + Math.round(d * 100) + 'cm'); }
  io.say('Comparing settings…'); const tried = [];
  for (const s of use) for (const eq of ['none', 'mag', 'full']) {
    try { setProfile({ ...T[s], eq }); const Q = rec[s].map(average), E = [1, 2].map(i => firstEcho(subtract(Q[i], Q[0]))); if (E.every(Boolean)) tried.push({ side: s, eq, ...judge(E), E }); const q = tried[tried.length - 1]; if (E.every(Boolean)) q.score += .0005 * 20 * Math.log10(Math.max(T.left.peak, T.right.peak) / T[s].peak); } catch {} await new Promise(r => setTimeout(r, 0));
  }
  setProfile(null); if (!tried.length) throw Error('I could not find the book. Check that its cover faces the phone and that nothing else moved, then try again.');
  tried.sort((a, b) => a.score - b.score); const w = tried[0], t = T[w.side], ok = w.err < .03;
  return { ok, vol: +vol.toFixed(2), side: w.side, sep: ok ? w.sep : .02, profile: { f0: t.f0, f1: t.f1, eq: w.eq, ir: t.ir }, err: w.err, step: w.step, width: w.width, tried: tried.map(({ E, ...r }) => ({ ...r, paths: E.map(e => +e.L.toFixed(3)), db: E.map(e => Math.round(e.db)) })) };
}
if (typeof module !== 'undefined') module.exports = { autotune, analyseTune };
