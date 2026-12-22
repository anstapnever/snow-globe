"""Measures out/audio.wav (not the synth): loudness, peaks, curve, onsets against act.CUES, clicks, ends, contrast; draws out/audio.png.
python tools/audio_check.py [fast]     fast = skip the stem comparison (melody against pads, bell masking)"""
import os, re, subprocess, sys, wave, math
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, stft
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import act
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = os.path.join(HERE, 'out', 'audio.wav'); C = act.CUES
with wave.open(P) as w: SR, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes(); raw = np.frombuffer(w.readframes(n), np.uint8)
a = np.zeros((n * ch, 4), np.uint8); a[:, 1:] = raw.reshape(-1, 3); x = (a.view('<i4').reshape(-1, ch) / 2 ** 31).astype(float); mono = x.mean(1); T = np.arange(n) / SR
dB = lambda v: 20 * math.log10(max(v, 1e-9)); rms = lambda s: math.sqrt(np.mean(s ** 2)) if len(s) else 0; seg = lambda s, p, q: s[int(p * SR):int(q * SR)]
bad = []
def verdict(ok, s): print(('  ok   ' if ok else ' FAIL  ') + s); (None if ok else bad.append(s))
print('FORMAT %d Hz, %d ch, %d bit, %d samples = %.4f s' % (SR, ch, sw * 8, n, n / SR)); verdict(SR == 48000 and ch == 2 and sw == 3 and n == round(act.DUR * SR), 'format')
e = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', P, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True, creationflags=0x08000000 if os.name == 'nt' else 0).stderr
s = e[e.rfind('Summary'):]; I = float(re.search(r'I:\s+(-?[\d.]+)', s)[1]); LRA = float(re.search(r'LRA:\s+(-?[\d.]+)', s)[1]); TP = float(re.search(r'Peak:\s+(-?[\d.]+)', s)[1])
print('ffmpeg ebur128: I %.1f LUFS, LRA %.1f LU, true peak %.1f dBTP' % (I, LRA, TP)); verdict(abs(I + 15.5) <= .7, 'integrated -15.5 +- .7'); verdict(TP <= -1.5, 'true peak <= -1.5')
print('RMS per half second, dBFS')
for k in range(int(act.DUR * 2)):
    r = dB(rms(seg(x, k / 2, k / 2 + .5))); cu = ' '.join(q for q, t in C.items() if k / 2 <= t < k / 2 + .5); print('%5.1f %6.1f %-52s %s' % (k / 2, r, '#' * int(max(0, r + 62)), cu))
q, big = dB(rms(seg(x, 14.8, 15.7))), dB(rms(seg(x, 22.5, 26.5))); verdict(big - q >= 12, 'contrast silence 14.8-15.7 (%.1f) to 22.5-26.5 (%.1f): %.1f dB' % (q, big, big - q))
h = C['head']; q = dB(rms(seg(x, h - .35, h - .02))); verdict(q < -60, 'just before the pop: %.1f dBFS' % q)
# ---------- onsets: steepest rise in the band of the sound, +-70 ms around the cue
BAND = dict(bump1=(90, 600), sit1=(150, 800), bump2=(90, 600), clunk=(180, 900), grit=(250, 700), pencil=(900, 5000), plop=(35, 150), head=(300, 1500), shake=(500, 2500), flake=(1300, 1700), melt=(650, 850),
            joy=(550, 1300), step1=(1500, 5000), step2=(1500, 5000), step3=(1500, 5000), startle=(1200, 5000), wave=(1650, 1900), wave2=(150, 260))
print('ONSETS (hit sounds)')
for k, (lo, hi) in BAND.items():
    c = C[k]; y = sosfiltfilt(butter(2, [lo, hi], 'band', fs=SR, output='sos'), mono); p = np.maximum(uniform_filter1d(y ** 2, int(.006 * SR)), 1e-14); i = np.arange(int((c - .07) * SR), int((c + .07) * SR), 24); h = int(.006 * SR)
    f = np.sqrt(p[i + h]) - np.sqrt(p[i - h]); j = i[np.argmax(f)] / SR; er = (j - c) * 1000; before = 10 * math.log10(p[i[0]:int((c - .012) * SR)].mean()); after = 10 * math.log10(p[int(c * SR):int((c + .06) * SR)].max())
    verdict(abs(er) < 25, '%-7s cue %6.3f  heard %6.3f  error %+5.1f ms   rises %5.1f dB over the moment before' % (k, c, j, er, after - before))
print('SLOW CUES (no attack on purpose): level before and after')
for k, d in (('stop2', .4), ('run3', .8), ('arms', .3), ('sky0', .5), ('giant', .4), ('pull0', .6), ('glass', .5), ('pull1', .4)):
    print('        %-6s %6.2f   %6.1f -> %6.1f dBFS,  below 150 Hz %6.1f -> %6.1f' % ((k, C[k]) + tuple(dB(rms(seg(s, a_, b_))) for s in (x, sosfilt(butter(4, 150, 'low', fs=SR, output='sos'), x, axis=0)) for a_, b_ in ((C[k] - d, C[k]), (C[k], C[k] + d)))))
# ---------- clicks: a jump that the sound around it does not explain
d2 = np.abs(np.diff(mono, 3)); loc = uniform_filter1d(d2, 2400) + 2e-5; r = d2 / loc; grp = []
for h in np.nonzero((r > 28) & (d2 > .003))[0]:
    if not grp or h - grp[-1] > 480: grp.append(h)
print('CLICKS candidates:', [round(h / SR, 3) for h in grp]); verdict(all(min(abs(h / SR - c) for c in C.values()) < .02 or C['plop'] + .3 < h / SR < C['head'] for h in grp), 'no click away from a cue (the crumbs of snow in the silence are clicks on purpose)'); verdict(np.abs(x).max() < .999, 'no clipping')
print('ENDS first 50 ms %.1f dBFS, last 50 ms %.1f dBFS, 29.0-29.5 %.1f, 29.5-30 %.1f, DC %.6f' % (dB(rms(x[:2400])), dB(rms(x[-2400:])), dB(rms(seg(x, 29, 29.5))), dB(rms(seg(x, 29.5, 30))), mono.mean()))
verdict(dB(rms(x[-2400:])) < -55 and dB(rms(x[:2400])) < -55, 'loop point is silent'); verdict(abs(x[0]).max() < 1e-3 and abs(x[-1]).max() < 1e-3, 'no step at the loop')
L, Rr = x[:, 0], x[:, 1]; print('CHANNELS L %.1f R %.1f dBFS' % (dB(rms(L)), dB(rms(Rr)))); verdict(abs(dB(rms(L)) - dB(rms(Rr))) < 1.5, 'left and right balanced')
G = C['glass']; SEC = ((0, 4), (4, 8.2), (9.4, 12.3), (12.3, 14.2), (15.9, 18.2), (18.3, 20.7), (20.75, 23.3), (23.5, 24.6), (24.6, G), (G + .3, 28.4), (28.5, 30))
print('SECTION        width(corr)   <120  120-400  400-1k   1k-3k   3k-8k    >8k   dBFS')
for p, q in SEC:
    z = seg(mono, p, q); v = np.abs(np.fft.rfft(z)) ** 2; f = np.fft.rfftfreq(len(z), 1 / SR); tot = 2 / len(z) ** 2
    print('  %5.2f-%5.2f     %5.2f    ' % (p, q, np.corrcoef(seg(L, p, q), seg(Rr, p, q))[0, 1]) + '  '.join('%6.1f' % (10 * math.log10(v[(f >= lo) & (f < hi)].sum() * tot + 1e-14)) for lo, hi in ((0, 120), (120, 400), (400, 1000), (1000, 3000), (3000, 8000), (8000, 24000))))
if 'fast' not in sys.argv:
    import audio; b = audio.build(); g = {k: v * audio.db(audio.LEVEL[k]) for k, v in b.items()}; K = audio.kweight; w2 = C['wave2']
    print('STEMS (K-weighted): tune against pads+sparkle, foley against music')
    for nm, p, q, me, ot in (('attempt 1', 4.1, 5.2, 'mel', ('pad', 'spark')), ('attempt 2', 6.1, 7.0, 'mel', ('pad', 'spark')), ('chase', 9.4, 12.3, 'mel', ('pad', 'spark')), ('answer', 18.3, 19.7, 'mel', ('pad', 'spark')), ('steps', 19.95, 20.7, 'mel', ('pad', 'spark')), ('town', 20.75, 22, 'mel', ('pad', 'spark')),
                             ('sky+giant', 22, 23.3, 'mel', ('pad', 'spark')), ('giant hello', w2, w2 + .6, 'mel', ('pad', 'spark')), ('swell', w2 + .6, G, 'mel', ('pad', 'spark')), ('box', G + .3, 28.4, 'box', ('pad', 'mel', 'spark'))):
        m, o = rms(seg(K(g[me]), p, q)), rms(seg(K(sum(g[k] for k in ot)), p, q)); verdict(dB(m) - dB(o) > 0, '%-12s tune over pads %+5.1f dB   (foley under music %+.1f)' % (nm, dB(m) - dB(o), dB(rms(seg(K(g['fin'] + g['fout']), p, q))) - dB(rms(seg(K(g['mel'] + g['pad'] + g['spark'] + g['box']), p, q)))))
    f = C['flake']; bb = seg(g['bell'] + g['bell_w'], f, f + .5); oo = seg(sum(v for k, v in g.items() if k not in ('bell', 'bell_w')), f, f + .5); verdict(dB(rms(bb)) - dB(rms(oo)) > 15, 'bell over everything else in its first .5 s: %+.1f dB' % (dB(rms(bb)) - dB(rms(oo))))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(24, 15), gridspec_kw=dict(height_ratios=(1, 3.2, 3.2)))
ax[0].plot(T[::24], x[::24, 0], lw=.4); ax[0].set_ylim(-1, 1)
for A, lim, nf in ((ax[1], (30, 16000), 4096), (ax[2], (150, 2600), 8192)):
    f, t, Z = stft(mono, SR, nperseg=nf, noverlap=nf * 3 // 4); A.pcolormesh(t, f[1:], 20 * np.log10(np.abs(Z[1:]) + 1e-7), vmin=-105, vmax=-25, cmap='magma', rasterized=True); A.set_yscale('log'); A.set_ylim(*lim)
for A in ax:
    A.set_xlim(0, act.DUR); A.set_xticks(range(31))
    for k, t in C.items(): A.axvline(t, color='c', lw=.5, alpha=.6)
for i, (k, t) in enumerate(sorted(C.items(), key=lambda q: q[1])): ax[0].text(t, .98 - .16 * (i % 4), k, fontsize=8, va='top')
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'out', 'audio.png'), dpi=80)
print('\nRESULT:', 'ALL OK' if not bad else '%d FAILED: ' % len(bad) + ' | '.join(bad))
