"""SNOW GLOBE: score + foley, pure numpy/scipy synthesis. Every time comes from act.py.
python src/audio.py  -> out/audio.wav  (48 kHz, 24 bit, stereo, act.DUR s)
Key D major, one tune:  F#. E A | D - E | F#. G A | E---   (question)
Bloom in F, giant on Bb; the pull-back goes home by Bb - C - D, so the last bar can loop into the first one."""
import math, os, time, wave
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve, lfilter, resample_poly
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.interpolate import CubicSpline
import act

SR = 48000
C = act.CUES
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS = int(round(act.DUR * SR))
TT = np.arange(NS) / SR
SHOT = {n: (a, b) for n, a, b in act.SHOTS}
TARGET = -15.5; CEIL = -1.9
BUSES = ('box', 'mel', 'pad', 'spark', 'bell', 'fin', 'fout')
rng = np.random.default_rng(22)

def hz(m): return 440. * 2 ** ((m - 69) / 12)
def db(x): return 10 ** (x / 20)
def tv(d): return np.arange(int(d * SR)) / SR
def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, min(hi, SR * .49)], 'band', fs=SR, output='sos'), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x, axis=0)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x, axis=0)
def noise(d): return rng.standard_normal(int(d * SR))
def pts(t, *p): return np.interp(t, [a for a, _ in p], [b for _, b in p])
def sstep(t, a, b):
    x = np.clip((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def fade_tail(x, d=.03):
    n = min(len(x), int(d * SR)); x[-n:] *= (.5 + .5 * np.cos(np.linspace(0, np.pi, n))).reshape((-1,) + (1,) * (x.ndim - 1)); return x
def ramp_in(x, d=.0007):
    n = max(2, int(d * SR)); x[:n] *= np.linspace(0, 1, n).reshape((-1,) + (1,) * (x.ndim - 1)); return x

class Mix:
    def __init__(s): s.b = {k: np.zeros((NS, 2)) for k in BUSES}
    def put(s, bus, x, t, g=0., pan=0.):
        """x mono or stereo, t seconds of the first sample, g dB, pan -1..1"""
        if x.ndim == 1:
            a = (pan + 1) * math.pi / 4; x = np.stack([x * math.cos(a), x * math.sin(a)], 1) * 1.2
        i = int(round(t * SR)); j = 0
        if i < 0: j, i = -i, 0
        n = min(len(x) - j, NS - i)
        if n > 0: s.b[bus][i:i + n] += x[j:j + n] * db(g)

# =============================================================== instruments (peak about .5 at 0 dB)
def modal(f, ratios, amps, taus, d, detune=0.):
    t = tv(d); x = np.zeros_like(t)
    for r, a, k in zip(ratios, amps, taus):
        if f * r > 17000: continue
        x += a * np.exp(-t / k) * np.sin(2 * np.pi * f * r * t + rng.uniform(0, .4))
        if detune: x += .35 * a * np.exp(-t / (k * .8)) * np.sin(2 * np.pi * (f * r + detune) * t)
    return x

def music_box(m, v=1., d=2.6):
    f = hz(m); k = (740 / f) ** .28
    x = modal(f, [1, 2.004, 3.013, 6.267, 10.9], [.36, .085 * v, .045 * v, .055 * v, .014 * v],
              [.62 * k, .34 * k, .22 * k, .085, .03], d, .55)
    n = noise(.02); c = bp(n, 2600, 7000) * np.exp(-tv(.02) / .0028)          # the pin leaves the tooth
    x[:len(c)] += c * .035 * v
    b = modal(415, [1, 1.63], [.03, .02], [.022, .015], .12); x[:len(b)] += b * v  # little wooden case
    return fade_tail(ramp_in(x, .0005) * v, .2)

def celesta(m, v=1., d=2.):
    f = hz(m); k = (900 / f) ** .4
    x = modal(f, [1, 2.0, 2.756, 5.404], [.4, .05, .05 * v, .03 * v], [.6 * k, .3 * k, .12, .04], d, .4)
    return fade_tail(ramp_in(x, .0012) * v, .2)

def glock(m, v=1., d=1.8):
    x = modal(hz(m), [1, 2.756, 5.404], [.36, .08, .03], [.65, .16, .05], d, .7)
    return fade_tail(ramp_in(x, .0006) * v, .2)

def flake_bell(m):
    """the sound of the film: one drop of glass"""
    x = modal(hz(m), [.5, 1, 2.002, 2.76, 4.07, 5.41], [.06, .42, .085, .06, .03, .018], [1.3, 1.15, .55, .28, .12, .06], 3.6, .9)
    return fade_tail(ramp_in(x, .0008), .5)

def piano(m, v=.7, hold=.8):
    """felt upright: soft hammer, three strings, two-stage decay, damper"""
    f = hz(m); d = hold + .45; t = tv(d); x = np.zeros_like(t); B = 3.5e-4 * (f / 262) ** 1.1
    nh = int(min(16, 6500 / f)); k0 = 2.6 * (262 / f) ** .55; soft = .42 + .28 * v   # felt = steep spectrum
    for n in range(1, nh + 1):
        fn = f * n * math.sqrt(1 + B * n * n); a = abs(math.sin(math.pi * n * .118)) / n ** 1.1 * soft ** ((n - 1) * .62)
        tau = k0 / (1 + .32 * n); e = .72 * np.exp(-t / (tau * .28)) + .28 * np.exp(-t / tau)
        for q in (-.55, .1, .6): x += a * e * np.sin(2 * np.pi * fn * 2 ** (q / 1200) * t + q)
    x *= 1 - np.exp(-t / (.0035 + .004 * (1 - v)))
    dm = t - hold; x *= np.where(dm > 0, np.exp(-np.maximum(dm, 0) / .085), 1)
    ham = lp(noise(.09), 420) * np.exp(-tv(.09) / .018) * .10; x[:len(ham)] += ham * v
    return fade_tail(x * .95 * v, .08)

def harp(m, v=.7, d=1.7):
    f = hz(m); t = tv(d); x = np.zeros_like(t)
    for n in range(1, int(min(14, 9000 / f)) + 1):
        x += math.sin(math.pi * n * .37) / n ** 1.25 * np.exp(-t * (1.6 + .75 * n) * (f / 330) ** .35) * np.sin(2 * np.pi * f * n * (1 + 1e-4 * n * n) * t)
    return fade_tail(ramp_in(x, .0012) * .5 * v, .2)

def pizz(m, v=.8, players=5, d=.7):
    f = hz(m); out = np.zeros((int(d * SR), 2)); t = tv(d)
    for p in range(players):
        ff = f * 2 ** (rng.normal(0, 4) / 1200); x = np.zeros_like(t); q = rng.uniform(.16, .24)
        for n in range(1, int(min(12, 6000 / f)) + 1):
            x += math.sin(math.pi * n * q) / n ** 1.15 * np.exp(-t * (5.5 + 3.4 * n) * (f / 330) ** .3) * np.sin(2 * np.pi * ff * n * t + rng.uniform(0, .5))
        x[:2400] += modal(210, [1, 1.9], [.16, .08], [.02, .012], .05)            # box thump
        s = 0 if p == 0 else int(rng.uniform(0, .009) * SR); a = rng.uniform(.25, 1.3)
        y = np.concatenate([np.zeros(s), ramp_in(x, .001)])[:len(t)]
        out += np.stack([y * math.cos(a), y * math.sin(a)], 1)
    return fade_tail(out * v * .85 / math.sqrt(players), .1)

def table(f, shape):
    n = np.arange(1, max(2, int(11000 / f)) + 1)[:400]
    a = shape(n, n * f); L = 4096; sp = np.zeros(L // 2 + 1, complex)
    ph = np.random.default_rng(5).uniform(0, 2 * np.pi, len(n)) * .8
    sp[n] = a * np.exp(1j * ph); w = np.fft.irfft(sp, L); w /= np.sqrt(np.mean(w ** 2)) + 1e-12
    return np.append(w, w[0]) * .2

def res(f, *ps): return sum(g / (1 + ((f - c) / w) ** 2) for c, w, g in ps)
def sh_strings(br): return lambda n, f: n ** -1.05 * np.exp(-f / (1500 + 3200 * br)) * (.45 + res(f, (290, 90, .6), (480, 130, .7), (1050, 300, .4), (2600, 700, .5 * br)))
def sh_oo(n, f): return n ** -.9 * (.02 + res(f, (330, 120, 1.), (760, 130, .55), (2500, 250, .03)))
def sh_horn(n, f): return n ** -.6 * np.exp(-f / 520) * (.5 + res(f, (340, 160, 1.)))
def sh_bsn(n, f): return n ** -.35 * (.06 + res(f, (460, 110, 1.), (1180, 160, .28))) * np.exp(-f / 1900)

def ensemble(m, d, shape, players=9, att=.18, rel=.3, vib=11, vrate=5.4, vlate=.35, det=6, width=.9, dyn=None, drift=3., scoop=0.):
    """many real players: own tuning, own drift, own vibrato that arrives late, own bow start"""
    f = hz(m); w = table(f, shape); n = int((d + rel) * SR); t = np.arange(n) / SR; out = np.zeros((n, 2))
    env = pts(t, *dyn) if dyn else 1.
    for p in range(players):
        j = rng.uniform(0, .25) * att
        c = rng.normal(0, det) + np.interp(t, np.linspace(0, d + rel, 6), rng.normal(0, drift, 6))
        c = c + vib * rng.uniform(.6, 1.3) * sstep(t, vlate * .5, vlate + .45) * np.sin(2 * np.pi * vrate * rng.uniform(.92, 1.1) * t + rng.uniform(0, 6))
        if scoop: c = c - scoop * np.exp(-t / .03)
        ph = (np.cumsum(f * 2 ** (c / 1200)) / SR + rng.uniform()) % 1. * 4096
        i = ph.astype(int); u = ph - i; x = w[i] * (1 - u) + w[i + 1] * u
        x *= sstep(t, j, j + att) * (1 - sstep(t, d + j * .5, d + rel)) * env
        a = math.pi / 4 + rng.uniform(-1, 1) * width * math.pi / 4
        out += x[:, None] * (math.cos(a), math.sin(a))
    return out * 1.3 / math.sqrt(players)

def strings(m, d, br=.5, **k): return ensemble(m, d, sh_strings(br), **k)
def choir(m, d, **k):
    k = dict(dict(players=10, att=.45, rel=.55, vib=16, vrate=5.0, vlate=.4, det=9, drift=6), **k); return ensemble(m, d, sh_oo, **k)
def horn(m, d, **k):
    k = dict(dict(players=3, att=.07, rel=.3, vib=5, vlate=.4, det=3, width=.35), **k); return ensemble(m, d, sh_horn, **k)
def bassoon(m, d=.11, v=1.): return ensemble(m, d, sh_bsn, players=1, att=.014, rel=.07, vib=0, det=2, width=.1, drift=1, scoop=35) * v * 1.6
def spicc(m, v=1., br=.5): return ensemble(m, .055, sh_strings(br), players=4, att=.012, rel=.09, vib=0, det=6, width=.8, scoop=12) * v * 1.5

# =============================================================== the tune, (beat in bars of 3, midi, length in beats)
FS5, E5, A4, D5, G5, A5 = 78, 76, 69, 74, 79, 81
TUNE = [(0, FS5, 1.5), (1.5, E5, .5), (2, A4, 1), (3, D5, 2), (5, E5, 1), (6, FS5, 1.5), (7.5, G5, .5), (8, A5, 1), (9, E5, 3)]

def score(M):
    put = M.put
    # ---- A: the box alone, a shy question; the bars get slower, like a spring that runs down
    a0 = .20; bars = [a0, a0 + .86, a0 + 1.74, a0 + 2.68, 4.05]
    bt = lambda b: float(np.interp(b, [0, 3, 6, 9, 12], bars))
    for b, m, l in TUNE:
        put('box', music_box(m, .95), bt(b), 0); put('box', music_box(m + 12, .5), bt(b) + .004, -11, .1)
    for b, m in [(0, 62), (1, 66), (3, 59), (4, 66), (6, 55), (7, 62), (9, 57), (10, 64), (11, 61)]:
        put('box', music_box(m, .7), bt(b), -9.5, -.1)
    # ---- B: two attempts, each breaks off exactly where the F# should land
    def attempt(t1, bar, tr, g):
        t0 = t1 - 2 * bar
        for b, m, l in TUNE[:5]:
            put('mel', pizz(m + tr, .9), t0 + b * bar / 3, g)
            if tr: put('mel', pizz(m + tr + 12, .6, 3), t0 + b * bar / 3, g - 8)
        for b, m in [(0, 50), (1, 57), (2, 57), (3, 47), (4, 54), (5, 45)]:
            put('pad', bassoon(m + tr), t0 + b * bar / 3 - .004, g - 7 - 3 * (b % 3 > 0), .0)
    attempt(C['bump1'], .60, 0, -1.5)
    for k, m in enumerate((53, 52)): put('pad', bassoon(m, .10 + .12 * k), C['sit1'] + .10 + .19 * k, -9)        # "hm."
    attempt(C['bump2'], .50, 2, 0)
    for k in range(5): put('spark', harp((76, 78, 81, 83, 88)[k], .6), C['bump2'] + .06 + k * .045, -11, .2)      # the ball is in the air
    # the little hope while the ball still rolls, dies with it
    ys = np.array([act.ball(t)[1] for t in np.arange(C['clunk'], C['stop2'] + .3, .005)])
    for k, m in enumerate((81, 83, 85)):
        yk = ys[0] + (ys[int((C['stop2'] - C['clunk']) / .005)] - ys[0]) * (.32, .66, .93)[k]
        put('mel', celesta(m, .8 - .12 * k), C['clunk'] + .005 * int(np.argmax(ys >= yk)) + .05, -4 - k)
    # ---- B2: held breath, a small determined rise
    b2, c0 = SHOT['B2'][0], SHOT['C'][0]
    put('pad', strings(81, c0 - b2 - .1, .25, players=5, att=.5, rel=.12, vib=6), b2 + .02, -19)
    put('pad', strings(50, c0 - b2 - .1, .3, players=5, att=.5, rel=.1, vib=5), b2 + .02, -17)
    for k, m in enumerate((62, 64, 66, 67)):
        q = (c0 - C['grit']) / 4
        put('mel', strings(m, q * .85, .55, players=6, att=.03, rel=.07, vib=0), C['grit'] + k * q - .012, -9 + 1.3 * k)
        put('pad', bassoon(m - 12, .08), C['grit'] + k * q, -13 + k)
    # ---- C: ostinato, its clock is the speed of the ball
    ed = C['edge']; g = np.arange(c0, ed, .001); y = np.array([act.ball(t)[1] for t in g]); v = np.gradient(y, .001); vmax = v[-5:].mean()
    rate = 5.2 + 7.6 * np.clip(v / vmax, 0, 1); ph = np.cumsum(rate) * .001; N16 = int(round(ph[-1])); ph = ph / ph[-1] * N16
    clock = lambda k: float(np.interp(k, ph, g)) if k else c0
    CH = [(38, (62, 66, 69)), (40, (64, 67, 71)), (42, (66, 69, 74)), (43, (67, 71, 74)), (45, (69, 73, 76))]
    pat = (0, 1, 2, 1, 3, 1); st = [clock(N16 * k / 5) for k in range(5)] + [ed]; climb = (74, 76, 78, 79, 81, 83, 85); at = (0, .2, .4, .6, .7, .8, .9, 1)   # each step fits its chord
    for k in range(N16):
        t = clock(k); ci = min(4, int(k * 5 / N16 + 1e-6)); notes = CH[ci][1] + (CH[ci][1][0] + 12,); u = k / N16
        put('pad', spicc(notes[pat[k % 6]], .8, .35 + .4 * u), t - .006, -15 + 9 * u, (-.3, .3)[k % 2])
        if k % 2 == 0: put('pad', pizz(notes[pat[k % 6]] - 12, .6, 3), t, -12 + 7 * u)
    for k in range(5):
        L = st[k + 1] - st[k]
        put('pad', strings(CH[k][0] + 12, L, .4, players=7, att=.05, rel=.12, vib=4), st[k] - .02, -12 + 1.6 * k)
        put('pad', strings(CH[k][0], L, .5, players=5, att=.05, rel=.12, vib=3, width=.4), st[k] - .02, -13 + 2.0 * k)
    for k, m in enumerate(climb):
        a = clock(N16 * at[k]); b = clock(N16 * at[k + 1]) if k < 6 else ed
        put('mel', strings(m, b - a, .45 + .06 * k, players=11, att=.09, rel=.12, vlate=.15), a - .03, -7 + 1.35 * k)
        put('mel', strings(m - 12, b - a, .5, players=8, att=.09, rel=.12, vlate=.15), a - .03, -10 + 1.3 * k)
    # ---- D: weightless. Thin high harmonics, the head of the tune far up, its last note never comes
    pl = C['plop']; D = pl - ed
    for m, gg in ((83, -17), (90, -18.5), (93, -20.5), (78, -20)):
        put('pad', ensemble(m, D + .1, lambda n, f: 1. / n ** 3.2, players=6, att=.10, rel=.1, vib=8, vlate=.5, det=5, width=1., dyn=[(0, 1.25), (.5, 1), (D, .55)]), ed - .02, gg)
    for b, m in ((.12, 90), (.42, 88), (.54, 81)): put('mel', celesta(m, .8, 1.7), ed + b * D, -6, .15)
    for k in range(7): put('spark', glock(105 - (0, 2, 4, 7, 9, 12, 14)[k], .5, 1.), ed + .3 + D * (k / 8) ** .85, -21, (-1) ** k * .6)
    # ---- E: the head of the tune comes back and reaches home at last
    me, f0 = C['melt'], SHOT['F'][0]; q = (f0 - me) / 1.4
    for (b, m, l), x in zip(TUNE[:4], (0, .42, .56, .72)):
        put('mel', celesta(m, .9), me + x * q, -3.5); put('mel', piano(m, .55, .7), me + x * q, -4); put('mel', music_box(m + 12, .5), me + x * q, -13)
    for m in (50, 57, 62): put('pad', piano(m, .4, .7), me, -11)
    for m in (43, 55, 59): put('pad', piano(m, .4, .6), me + .72 * q, -11)
    for m, a, b in ((62, 0, .75), (66, 0, .75), (62, .72, 1.4), (59, .72, 1.4), (67, .72, 1.4)):
        put('pad', strings(m, (b - a) * q, .25, players=7, att=.3, rel=.25), me + a * q - .1, -19)
    # ---- F1: the whole tune. His three steps ARE its first beats; the town opens on step 3 with the strings
    s1, s3, s0, gi, st_ = C['step1'], C['step3'], C['sky0'], C['giant'], C['startle']; m3 = (s3 + s0) / 2
    pos = lambda b: float(np.interp(b, [0, 1.5, 3, 6, 9, 12, 13.5], [s1, C['step2'], s3, m3, s0, gi, st_]))
    for k, m in enumerate((57, 62, 64, 69, 73)): put('spark', harp(m, .35 + .05 * k), s1 - .25 + k * .05, -14, -.5 + k * .2)
    for b, m, l in TUNE[:8]:
        t = pos(b); d = pos(b + l) - t; op = b >= 3; u = b / 9
        put('mel', piano(m, .72 + .1 * u, d + .12), t, -2 + u); put('mel', piano(m + 12, .5, d + .1), t, -10)
        if op:
            put('mel', strings(m, d, .45, players=11, att=.07, rel=.2, vlate=.16), t - .03, -6.5 + 3 * u)
            put('mel', strings(m - 12, d, .45, players=8, att=.07, rel=.2, vlate=.16), t - .03, -11 + 3 * u); put('mel', glock(m + 12, .5), t, -17, .2)
    for b, r, ch in ((0, 50, (57, 62, 66)), (3, 47, (54, 62, 66)), (6, 43, (59, 62, 67)), (8, 48, (60, 64, 67))):
        t = pos(b); e = pos({0: 3, 3: 6, 6: 8, 8: 9}[b]); L = e - t; n = 3 if b < 8 else 1
        for j in range(n): put('pad', piano((r, ch[0], ch[2])[j], .55 - .08 * (j > 0), L * (1.05 - j * .33)), t + j * L / 3, -8.5 - 2 * (j > 0))
        if b:
            for m in ch: put('pad', strings(m, L, .3, players=7, att=.12, rel=.2), t - .05, -17 + b * .3)
            put('pad', strings(r if r < 46 else r - 12, L, .4, players=6, att=.08, rel=.15, vib=4, width=.4), t - .04, -13 + b * .3)
    for k, m in enumerate((60, 64, 67, 72, 76, 79, 84, 88)): put('spark', harp(m, .4 + .05 * k), s0 - .34 + k * .042, -10 + .4 * k, -.7 + k * .18)
    # ---- F2: the sky dissolves: same rise a third higher (F), the giant arrives on Bb with the highest note
    for b, m, l in ((9, 81, 1.5), (10.5, 82, .5), (11, 84, 1), (12, 86, 1.5)):
        t = pos(b); d = pos(b + l) - t
        put('mel', strings(m, d, .62, players=14, att=.08, rel=.2, vib=14, vlate=.12), t - .035, -1.8); put('mel', strings(m - 12, d, .55, players=10, att=.08, rel=.2, vib=12, vlate=.12), t - .035, -5)
        put('mel', piano(m, .9, d + .15), t, -4); put('mel', glock(m + 12, .7), t, -13, .2); put('mel', horn(m - 24, d, att=.06, rel=.18), t - .03, -10)
    md = (s0 + gi) / 2
    for t, e, r, ch, vo in ((s0, md, 41, (60, 65, 69), (65, 69, 72)), (md, gi, 38, (57, 65, 69), (65, 69, 74)), (gi, st_, 34, (58, 62, 65), (65, 70, 74))):
        L = e - t; big = r == 34
        for m in ch: put('pad', strings(m, L, .45, players=9, att=.14, rel=.22), t - .06, -12.5)
        for m in vo: put('pad', choir(m, L, att=.18, rel=.3), t - .08, -11.5 + 2 * big)
        put('pad', strings(r + 12, L, .45, players=8, att=.10, rel=.2, vib=5, width=.5), t - .05, -9)
        if not big: put('pad', strings(r, L, .5, players=6, att=.10, rel=.2, vib=4, width=.25), t - .05, -10)
        seq = (r + 24, ch[1], ch[2], ch[1] + 12)
        for j, m in enumerate(seq): put('spark', harp(m, .6), t + j * L / 4, -12, -.5 + j * .3)
        for j in (1, 2): put('spark', glock(ch[j] + 24, .6, 1.2), t + j * L / 3, -20, (-.7, .7)[j % 2])
    G = st_ - gi                                                         # the giant: a warm breath from below, begins before he is seen, no attack
    put('pad', strings(34, G + .30, .4, players=7, att=.42, rel=.35, vib=4, width=.3), gi - .30, -4); put('pad', horn(46, G + .25, att=.40, rel=.35), gi - .25, -8); put('pad', horn(53, G + .2, att=.4, rel=.3), gi - .2, -13)
    t = tv(G + .75); sub = (np.sin(2 * np.pi * hz(34) * t) + .35 * np.sin(2 * np.pi * hz(46) * t)) * sstep(t, 0, .5) * (1 - sstep(t, G + .3, G + .7)); put('pad', sub * .22, gi - .3, -2)
    # held breath after the startle: one thin thread
    w1, w2, p0, gl, hm = C['wave'], C['wave2'], C['pull0'], C['glass'], C['pull1']
    put('spark', ensemble(93, w1 - st_ - .1, lambda n, f: 1. / n ** 3.2, players=5, att=.25, rel=.35, vib=7, det=4, width=1.), st_ + .08, -25)
    # hello, two little high notes
    for k, m in enumerate((93, 90)): put('bell', celesta(m, .95, 2.2), w1 + .24 * k, -3.5 - k, .12); put('bell', music_box(m, .6, 1.8), w1 + .24 * k, -10 - k, .12)
    # ---- F3: the camera goes back, one long swell. HELLO three octaves lower, then Bb - C - D through the glass
    R = gl - p0; dy = lambda a, L, lo=.5: [(0, lo + (1 - lo) * ((a - p0) / R) ** 1.25), (L * .5, lo + (1 - lo) * ((a + L * .5 - p0) / R) ** 1.25), (L, lo + (1 - lo) * ((a + L - p0) / R) ** 1.25)]
    x1 = w2 + .60; x2 = (x1 + gl) / 2
    for t, e, r, ch, vo in ((p0, w2, 43, (55, 59, 62), (62, 67)), (w2, x1, 38, (50, 62, 69), (62, 69)), (x1, x2, 34, (58, 65, 70), (65, 70, 74)), (x2, gl, 36, (60, 64, 67), (67, 72, 76))):
        L = e - t; dn = dy(max(t, p0), L); a = .45 if t == p0 else .12
        for m in ch: put('pad', strings(m, L, .5, players=9, att=a, rel=.25, dyn=dn), t - .06, -9.5 + 4 * (t == p0))
        for m in vo: put('pad', choir(m, L, att=a + .06, rel=.3, dyn=dn), t - .08, -8 + 3 * (t == p0))
        put('pad', strings(r + 12, L, .5, players=8, att=a, rel=.2, vib=5, width=.5, dyn=dn), t - .05, -7); put('pad', strings(r, L, .5, players=6, att=a, rel=.2, vib=4, width=.25, dyn=dn), t - .05, -4)
        if t > p0:
            for j, m in enumerate((r + 24, ch[1], ch[2], ch[1] + 12, ch[2] + 12)): put('spark', harp(m, .6), t + j * L / 5, -13 + 6 * (t - p0) / R, -.6 + j * .3)
    for k, m in enumerate((57, 54)):
        d = (.34, .42)[k]; x = w2 + .34 * k
        put('mel', horn(m, d, players=4, att=.040, rel=.35), x - .012, 1 - k); put('mel', strings(m, d, .55, players=8, att=.05, rel=.3, vlate=.12, width=.5), x - .018, -1.5 - k); put('mel', piano(m, .7, d + .2), x, -5)
    for t, e, m in ((x1, (x1 + x2) / 2, 77), ((x1 + x2) / 2, x2, 82), (x2, (x2 + gl) / 2, 84), ((x2 + gl) / 2, gl, 88), (gl, gl + .22, 90)):
        d = e - t; put('mel', strings(m, d, .65, players=14, att=.06, rel=.2, vib=14, vlate=.1), t - .03, .3); put('mel', strings(m - 12, d, .6, players=10, att=.06, rel=.2, vib=12, vlate=.1), t - .03, -2.5)
        put('mel', horn(m - 24, d, att=.05, rel=.15), t - .025, -6); put('mel', piano(m, .9, d + .1), t, -6); put('mel', glock(m + 12 if m < 88 else m, .7), t, -13)
    for m, gg in ((38, -8), (50, -8), (62, -10), (66, -11), (69, -10), (74, -9)): put('pad', strings(m, .25, .5, players=8, att=.05, rel=.45), gl - .03, gg)
    # ---- F4: back inside the box, big warm room around it, the same tune at the same pace as in the beginning
    tb = lambda b: float(np.interp(b, [0, 3, 6], [gl, (gl + hm) / 2, hm]))
    for b, m, l in TUNE[:5]: put('box', music_box(m, .95), tb(b), 1.5); put('box', music_box(m + 12, .5), tb(b) + .004, -9)
    for b, m in [(0, 62), (1, 66), (2, 62), (3, 55), (4, 59), (5, 57), (5.5, 61)]: put('box', music_box(m, .7), tb(b), -8.5)
    for m, gg, x in ((50, -9, 0), (62, -8, 0), (74, 1.5, 0), (69, -9, .09), (78, -7, .18), (86, -8, .27)): put('box', music_box(m, .9), hm + x, gg)
    for m, gg in ((38, -17), (50, -16), (57, -20), (62, -21), (66, -22)): put('pad', strings(m, .55, .3, players=7, att=.16, rel=.8), hm - .05, gg)
    put('bell', flake_bell(90), C['flake'], 2.5)

# =============================================================== foley
def thud(f0, f1, d, tau=.05):
    t = tv(d); f = f1 + (f0 - f1) * np.exp(-t / .02)
    return ramp_in(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / tau) * .5, .0015)
def puff(d, lo, hi, att, tau): t = tv(d); x = bp(noise(d), lo, hi); return fade_tail(x / (x.std() + 1e-9) * .14 * np.minimum(t / att, 1) ** 1.5 * np.exp(-np.maximum(t - att, 0) / tau), .02)
def felt_step(v): x = thud(150, 92, .12, .026) * .7; y = puff(.09, 260, 1300, .003, .016); x[:len(y)] += y * .6; return fade_tail(x * v, .02)
def grains(d, n, lo, hi, dens=None, glen=.004, spread=.6):
    """many small separate cracks: snow, crumbs. Real gaps between them, not hiss"""
    x = np.zeros(int((d + .05) * SR))
    for t in np.sort(rng.uniform(0, 1, n)) ** (dens or 1.) * d:
        L = glen * rng.uniform(.5, 1.7); k = int(L * 5 * SR); g = rng.standard_normal(k) * np.exp(-np.arange(k) / SR / L) * rng.lognormal(-1, spread)
        i = int(t * SR); e = min(len(x) - i, k); x[i:i + e] += g[:e]
    return fade_tail(bp(x, lo, hi), .02)
def snow_crunch(v, d=.17):
    x = grains(d, 46, 700, 5200, .9, .0035) * .55; y = thud(120, 70, .16, .04) * .55; x[:len(y)] += y; y = puff(.05, 900, 4200, .002, .012); x[:len(y)] += y * .9; return fade_tail(x * v)
def shimmer(d, n, v=1.):
    x = np.zeros((int((d + .5) * SR), 2))
    for _ in range(n):
        t0 = d * rng.beta(1.1, 2.6); f = rng.uniform(3200, 8800); t = tv(.35); s = np.sin(2 * np.pi * f * t) * np.exp(-t / rng.uniform(.02, .09)) * rng.lognormal(-1.2, .5) * (1 - .6 * t0 / d)
        i = int(t0 * SR); a = rng.uniform(.15, 1.42); x[i:i + len(s)] += fade_tail(ramp_in(s, .0008))[:, None] * (math.cos(a), math.sin(a))
    return x * .10 * v
def glass_ring(f, v, k=1.): return fade_tail(ramp_in(modal(f, [1, 2.32, 4.25, 6.63], [.4, .22, .10, .05], [.30 * k, .17 * k, .08 * k, .04 * k], 1.2, 2.2), .001) * v, .2)
def wood(f, v): return ramp_in(modal(f, [1, 1.58, 2.42, 3.9], [.5, .32, .2, .08], [.045, .03, .018, .009], .35), .0006) * v
def swish(d, lo, hi, v, peak=.4):
    t = tv(d); u = t / d; n = noise(d); e = np.where(u < peak, np.sin(np.pi / 2 * u / peak) ** 2, np.cos(np.pi / 2 * (u - peak) / (1 - peak)) ** 2)
    a, b = bp(n, lo, lo * 2.1), bp(n, hi * .5, hi)
    return (a * (1 - .6 * e) / a.std() + b * .5 * e / b.std()) * e * .13 * v
def squeak(f1, f2, d):
    t = tv(d); f = f1 + (f2 - f1) * np.sin(np.pi / 2 * t / d); p = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(p) + .35 * np.sin(2 * p) + .12 * np.sin(3 * p)) * np.sin(np.pi * np.clip(t / d, 0, 1) ** .55) ** 1.2 * .28

def foley(M):
    put = M.put
    # --- runs inside the ball: quick felt patter, faster and faster
    def run(a, b, r0, r1, g0, g1):
        t = a; k = 0
        while t < b - .035:
            u = (t - a) / (b - a); put('fin', felt_step(rng.uniform(.85, 1.1)), t, g0 + (g1 - g0) * u + (0, -1.8)[k % 2], (-.12, .12)[k % 2]); t += 1 / (r0 + (r1 - r0) * u); k += 1
    run(C['bump1'] - .5, C['bump1'], 7.5, 11, -9, -5); run(C['bump2'] - .5, C['bump2'], 9, 13, -8, -3); run(SHOT['C'][0], C['edge'], 6.5, 15, -8, -7)
    # --- bumps
    for c, v in (('bump1', 0.), ('bump2', 2.)):
        put('fin', thud(165, 78, .3, .06), C[c], 1 + v); put('fin', puff(.1, 220, 1100, .002, .02), C[c], -3 + v)
        put('fin', glass_ring(392, .5, 1.2), C[c], -7 + v); put('fin', shimmer(1.0, 42), C[c] + .03, -3 + v)
    put('fin', puff(.28, 160, 750, .012, .07), C['sit1'], 1); put('fin', thud(120, 70, .16, .035), C['sit1'], -3)
    # rocking on the cup: a tick at every turning point of the real roll angle
    g = np.arange(C['bump1'] + .02, C['bump2'] - .1, .002); r = np.array([act.ball(t)[3] for t in g]); dr = np.sign(np.diff(r))
    for i in np.nonzero(np.diff(dr))[0][:7]:
        a = min(1, abs(r[i + 1]) / .16); put('fout', wood(610, .5) * a, g[i + 1], -10); put('fout', glass_ring(980, .12, .25) * a, g[i + 1], -12)
    # --- off the cup, on the desk
    put('fout', wood(265, .8), C['bump2'] + .012, -7)
    c = C['clunk']; put('fout', wood(232, 1.), c, 0); put('fout', thud(130, 72, .25, .05), c, -3); put('fout', glass_ring(720, .4, .6), c, -7); put('fin', shimmer(.9, 34), c + .02, -4)
    put('fout', wood(300, .5), c + .22, -6); put('fout', glass_ring(760, .2, .35), c + .22, -11)
    # --- rolling: the grain of the wood is a function of PLACE, so pitch follows speed by itself
    e = C['edge']; g = np.arange(C['clunk'], e + .001, .001); b = np.array([act.ball(t) for t in g]); y = CubicSpline(g, b[:, 1])
    t = np.arange(int(C['clunk'] * SR), int(e * SR)) / SR; yy = y(t); v = uniform_filter1d(np.abs(y(t, 1)), 960); vm = v.max()
    gr = 700; tex = np.random.default_rng(3).standard_normal(int(12 * gr)); tx = np.interp(yy * gr, np.arange(len(tex)), tex)
    tone = np.sin(2 * np.pi * 62 * yy) + .5 * np.sin(2 * np.pi * 124.7 * yy + 1) + .22 * np.sin(2 * np.pi * 251 * yy)
    x = lp(tx, 2400) * .30 + tone * .16; x = x * (1 + .3 * np.sin(yy / act.R + .6)) * (v / vm) ** .9
    x = hp(x, 55) + .8 * bp(x, 380, 620) + .5 * bp(x, 1500, 2300)
    air = np.interp(t, g, (b[:, 2] < act.DESK_Z + .012).astype(float)); x *= uniform_filter1d(air, 480) * (1 - sstep(t, e - .012, e))
    put('fout', fade_tail(ramp_in(x, .004), .01), C['clunk'], -6.5)
    p = C['pencil']; put('fout', wood(1150, .6), p, 0); put('fout', wood(520, .5), p, -3); put('fout', glass_ring(1350, .25, .3), p, -7)
    put('fout', wood(300, .6), p + .16, -4); put('fout', glass_ring(820, .2, .3), p + .16, -10)
    ts = float(g[np.argmax(b[:, 1] > 8.0)]); L = e - ts                        # sill snow lies from y = 8.0 (BRIEF)
    put('fout', puff(L + .12, 500, 2600, L * .7, .05), ts, -1); put('fout', grains(L + .1, 40, 900, 5000) * .4, ts, -4)
    # --- fall: a soft tone that sinks, only a trace of air
    pl = C['plop']; D = pl - e; t = tv(D); u = t / D; f = 880 * 2 ** (-1.5 * u ** 1.4)
    env = sstep(u, 0, .25) * (1 - sstep(u, .93, 1.)) * (.6 + .5 * u)
    s = np.sin(2 * np.pi * np.cumsum(f * (1 + .006 * np.sin(2 * np.pi * 5.2 * t))) / SR) + .25 * np.sin(4 * np.pi * np.cumsum(f) / SR)
    nz = lp(noise(D), 30, 1); nz /= nz.std(); s *= 1 + .25 * np.clip(nz, -2, 2)
    put('fout', s * env * .09, e, -8); put('fout', swish(D, 420, 1500, .8, .8), e, -17)
    # --- plop, then nothing but crumbs
    put('fout', thud(92, 44, .7, .13), pl, 7); put('fout', puff(.45, 90, 620, .006, .085), pl, 5); put('fout', grains(.3, 50, 600, 3600, 1.5) * .6, pl + .015, -6)
    for x, a in ((.62, -24), (.83, -28), (1.18, -27), (1.27, -31)): put('fout', grains(.05, 5, 1200, 5000, 1, .003), pl + x, a, rng.uniform(-.5, .5))
    # --- pop!
    h = C['head']; t = tv(.13); f = 330 + 620 * sstep(t, 0, .07); put('fout', fade_tail(ramp_in(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / .035) * .5, .001)), h, 2)
    put('fout', puff(.2, 500, 2600, .003, .035), h, -5); put('fout', grains(.35, 40, 900, 5500, 1.6) * .5, h + .01, -5)
    # shaking the snow off: a fast flutter that slows
    s0 = C['shake']; d = .62; t = tv(d); a = (.5 + .5 * np.cos(2 * np.pi * np.cumsum(19 - 9 * t / d) / SR)) ** 2; x = bp(noise(d), 420, 2400); x = x / x.std() * .14 * a * np.exp(-t / .32) * np.minimum(t / .004, 1)
    put('fout', fade_tail(x, .1), s0, 3); put('fout', grains(.8, 46, 1200, 6000, 1.2) * .4, s0 + .03, -2)
    # happy little voice: breath in, "hi-hi"
    j = C['joy']; put('fout', swish(.16, 900, 3200, .35, .7), j - .15, -11); put('fout', squeak(640, 900, .085), j, -5); put('fout', squeak(760, 1080, .11), j + .13, -6)
    for k, n in enumerate(('step1', 'step2', 'step3')): put('fout', snow_crunch(1.), C[n], 2 + k * .6, (-.15, .15, -.1)[k])
    put('fout', swish(.42, 380, 1700, 1., .45), C['arms'] - .06, -1)
    put('fout', shimmer(C['sky1'] - C['sky0'] - .25, 60, .8), C['sky0'], -5)          # the sky dissolves: dust of light
    # tiny gasp: air drawn in, and a small high "ih!"
    s = C['startle']; put('fout', squeak(700, 1180, .075), s, 2); put('fout', swish(.17, 1100, 4200, .9, .25), s, 0); put('fout', puff(.06, 700, 3600, .002, .015), s, -4)
    # the camera draws away: slow dark breath of air under the swell, gone at the glass
    p0, gl = C['pull0'], C['glass']; d = gl + .2 - p0; put('fout', swish(d, 160, 620, .8, .85), p0, -13)
    # --- crossing the glass: a wet finger on the rim, spreads from the middle to the sides
    d = 1.7; t = tv(d); o = .28; en = sstep(t, 0, o) * np.exp(-np.maximum(t - o, 0) / .42); out = np.zeros((len(t), 2)); wd = sstep(t, .1, .7)
    for i, (m, a) in enumerate(((74, .5), (81, .8), (86, 1.), (90, .5), (98, .25))):
        f = hz(m) * 2 ** ((-1.6 * np.exp(-t / .16)) / 12); s = np.sin(2 * np.pi * np.cumsum(f * (1 + .002 * np.sin(2 * np.pi * (4.3 + i * .4) * t + i))) / SR) * a * en
        w = (-1) ** i * .8 * wd; out += np.stack([s * (1 - w), s * (1 + w)], 1) * .5
    put('bell', fade_tail(out * .13, .3), gl - o, 1.); put('bell', glass_ring(hz(86), .35, 2.2), gl, -7)
    for k in range(2): put('fout', swish(.17, 900, 3600, .7), C['wave'] - .03 + k * .24, -12, (-.2, .2)[k])
    for k in range(2): put('fout', swish(.36, 170, 800, 1., .4), C['wave2'] - .07 + k * .34, -7, (-.35, .35)[k])

# =============================================================== rooms and master
def room(d, tau_lo, tau_hi, pre, seed, ers=()):
    r = np.random.default_rng(seed); n = int(d * SR); t = np.arange(n) / SR; ir = np.zeros((n, 2))
    for lo, hi, k in ((90, 500, 0.), (500, 2000, .4), (2000, 8000, 1.)):
        ir += sosfilt(butter(2, [lo, hi], 'band', fs=SR, output='sos'), r.standard_normal((n, 2)), axis=0) * np.exp(-t / (tau_lo + (tau_hi - tau_lo) * k))[:, None]
    ir *= sstep(t, 0, .012)[:, None]; ir /= np.sqrt((ir ** 2).sum(0)); k = int(pre * SR); out = np.zeros((n + k, 2)); out[k:] = ir
    for tt, g in ers: out[int(tt * SR), 0] += g; out[int(tt * 1.17 * SR), 1] += g
    return fade_tail(out, .1)
def conv(x, ir): return np.stack([fftconvolve(x[:, c], ir[:, c])[:NS] for c in (0, 1)], 1)

def glass_filter(x, op):
    """op 1 = open air, 0 = heard through the small glass: dull, narrow, with the note of the ball"""
    mono = x.mean(1); m = .9 * lp(mono, 1500) + .55 * bp(mono, 650, 1150, 1); m = np.stack([m, m], 1)
    return x * op[:, None] + m * (1 - op)[:, None]

def openness():
    d = np.array([math.dist(act.cam(t)['pos'], (0, 0, act.CUP_Z)) for t in np.arange(0, SHOT['A'][1], .02)])
    o = np.interp(TT, np.arange(len(d)) * .02, np.clip((d - d[0]) / (.55 * (d.max() - d[0])), 0, 1)); o = .12 + .88 * o ** .7
    o[TT >= C['glass'] - .02] = .5
    return uniform_filter1d(o, 960)

def kweight(x):
    x = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], x, axis=0)
    return lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], x, axis=0)
def lufs(x):
    p = (kweight(x) ** 2).sum(1); c = np.concatenate([[0], np.cumsum(p)]); i = np.arange(0, len(p) - 19200 + 1, 4800); z = (c[i + 19200] - c[i]) / 19200
    z = z[z > 10 ** ((-70 + .691) / 10)]; z = z[z > .1 * z.mean()]; return -.691 + 10 * math.log10(z.mean())
def limiter(x, ceil):
    up = np.abs(resample_poly(x, 4, 1, axis=0)).max(1)[:len(x) * 4].reshape(-1, 4).max(1)
    g = np.minimum(1, ceil / np.maximum(up, 1e-9)); W = 480; g = minimum_filter1d(g, 2 * W + 1); g = uniform_filter1d(uniform_filter1d(g, W), W)
    return x * g[:, None], g

def build():
    M = Mix(); score(M); foley(M); b = M.b; pl, he, gl, st, w1, hm = (C[k] for k in ('plop', 'head', 'glass', 'startle', 'wave', 'pull1'))
    choke = 1 - sstep(TT, pl - .004, pl + .05) + sstep(TT, he, he + .1)         # everything musical stops in the snow
    for k in ('box', 'mel', 'pad', 'spark'): b[k] *= choke[:, None]
    held = 1 - .97 * sstep(TT, st - .075, st + .005) * (1 - sstep(TT, w1 - .1, w1))   # he holds his breath, the orchestra too
    shut = 1 - .985 * sstep(TT, gl, gl + .30) * (1 - sstep(TT, hm - .30, hm - .12))   # the orchestra stays outside the glass
    w = slice(int((gl - .3) * SR), int((hm - .1) * SR)); u = sstep(TT[w], gl - .08, gl + .12)[:, None]
    for k in ('mel', 'pad', 'spark'): b[k][w] = b[k][w] * (1 - u) + lp(b[k][w], 700) * u; b[k] *= shut[:, None]
    for k in ('mel', 'pad'): b[k] *= held[:, None]
    for k in ('mel', 'pad', 'spark'): b[k] *= db(pts(TT, *RIDE))[:, None]
    b['box'] *= db(pts(TT, *RIDE_BOX))[:, None]
    for k in ('mel', 'pad', 'spark'): b[k] = b[k] + .5 * hp(b[k], 3200, 1)      # a little air on the orchestra
    b['box'] = glass_filter(b['box'], openness()); b['fin'] = glass_filter(b['fin'], np.full(NS, .35)); b['pad'] = hp(b['pad'], 34)
    small = room(.55, .11, .06, .004, 7, ((.0061, .30), (.0113, .22), (.0171, .15))); hall = room(2.6, .62, .30, .022, 8, ((.017, .10), (.031, .08)))
    late = .05 + .30 * sstep(TT, gl - .05, gl + .1)                             # big room round the small box at the end
    b['box_w'] = conv(b['box'], small) * .30 + conv(b['box'] * late[:, None], hall)
    b['mus_w'] = conv(b['mel'] * .23 + b['pad'] * .20 + b['spark'] * .25, hall) + conv(b['mel'] * .16 + b['pad'] * .08, small)
    b['bell_w'] = conv(b['bell'], hall) * .34
    b['fol_w'] = conv(b['fin'] * .30 + b['fout'] * .20, small)
    cut = np.where(TT < he - .05, np.exp(-np.maximum(TT - pl, 0) / .085), 1.)     # the snow swallows the room
    for k in ('box_w', 'mus_w'): b[k] *= cut[:, None]
    fl = C['flake']; dk = 1 - .75 * sstep(TT, fl - .12, fl) * (1 - sstep(TT, fl + .4, fl + .75))   # everything steps aside for the bell
    for k in ('mel', 'pad', 'fout', 'fol_w'): b[k] *= dk[:, None]
    fa = min(1.15, act.DUR - hm - .3); end = (.5 + .5 * np.cos(np.pi * np.clip((TT - (act.DUR - fa)) / fa, 0, 1))) ** 1.35
    for k in b: b[k] *= end[:, None]
    return b

# dB rides: every section is quieter than the one it prepares
RIDE = [(0, 0), (9.4, 0), (12.3, 1), (14.2, 1), (C['melt'] - .2, -5), (C['step1'], -4.5), (C['step3'] - .1, -3), (C['step3'], -1.5), (C['sky0'], 0), (C['giant'], 1), (C['pull0'], 0), (C['glass'], 1), (C['pull1'] - .1, 1), (C['pull1'], 0)]
RIDE_BOX = [(0, -2.5), (4, -3), (C['glass'], -5), (C['pull1'], -5.5)]
LEVEL = dict(box=0., mel=0., pad=0., spark=0., bell=-2., fin=4., fout=1., box_w=0., mus_w=0., bell_w=-2., fol_w=2.)
def master(b):
    x = sum(v * db(LEVEL[k]) for k, v in b.items()); x = sosfiltfilt(butter(1, 24, 'high', fs=SR, output='sos'), x, axis=0)
    g = db(TARGET - lufs(x))
    for _ in range(4): y, gr = limiter(x * g, db(CEIL)); g *= db(TARGET - lufs(y))
    y, gr = limiter(x * g, db(CEIL)); y[:48] *= np.linspace(0, 1, 48)[:, None]; y[-480:] *= np.linspace(1, 0, 480)[:, None]
    return y, gr, g

def write(path, x):
    i = np.clip(np.round(x * 8388607), -8388608, 8388607).astype('<i4'); raw = i.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(path, 'wb') as w: w.setnchannels(2); w.setsampwidth(3); w.setframerate(SR); w.writeframes(raw)

if __name__ == '__main__':
    t0 = time.time(); b = build(); y, gr, g = master(b); os.makedirs(os.path.join(HERE, 'out'), exist_ok=True); p = os.path.join(HERE, 'out', 'audio.wav')
    write(p, y); q = int(np.argmin(gr))
    print('wrote %s  %.3f s  LUFS %.2f  gain %.1f dB  limiter max %.1f dB at %.2f s, over 1 dB for %.2f s   in %.1f s' % (p, len(y) / SR, lufs(y), 20 * math.log10(g), 20 * math.log10(gr.min()), q / SR, (gr < .89).mean() * act.DUR, time.time() - t0))
