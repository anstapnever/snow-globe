"""frames/*.png (16 bit, AgX) -> soft glow on hot lights, light vignette, dither -> ffmpeg pipe. python tools/finish.py SRC OUT FPS [CRF]"""
import sys, os, subprocess, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
src, out, fps = sys.argv[1], sys.argv[2], sys.argv[3]; crf = sys.argv[4] if len(sys.argv) > 4 else '14'
fr = sorted(f for f in os.listdir(src) if f.endswith('.png') and '.tmp' not in f)
h, w = cv2.imread(os.path.join(src, fr[0]), -1).shape[:2]; k = h / 1080
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)); vig = (1 - .13 * np.clip((r - .55) / .86, 0, 1) ** 2)[..., None].astype(np.float32)
def work(i):
    im = cv2.imread(os.path.join(src, fr[i]), -1); im = im.astype(np.float32) / (65535 if im.dtype == np.uint16 else 255)
    lum = im.max(2, keepdims=True); warm = np.clip((im[..., 2:3] - im[..., 0:1]) * 2.2 + .15, 0, 1)
    hot = im * np.clip((lum - .80) / .18, 0, 1) * warm
    sm_ = cv2.resize(hot, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    g = .55 * cv2.GaussianBlur(sm_, (0, 0), 3.0 * k) + .45 * cv2.GaussianBlur(sm_, (0, 0), 11 * k)
    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR) * .42
    m_ = im.mean(2, keepdims=True); im = np.clip(m_ + (im - m_) * 1.07, 0, 1); im = im + .10 * (im * im * (3 - 2 * im) - im) + .012 * np.sin(np.pi * im)
    o = 1 - (1 - np.clip(im, 0, 1)) * (1 - np.clip(g, 0, 1)); o = o * vig
    o = o + np.random.default_rng(i).normal(0, .55 / 255, o.shape).astype(np.float32)
    return (np.clip(o, 0, 1) * 65535).astype(np.uint16)
cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr48le', '-s', f'{w}x{h}', '-framerate', fps, '-i', '-', '-i', 'out/audio.wav', '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p',
       '-c:v', 'libx264', '-preset', 'slow', '-crf', crf, '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-movflags', '+faststart', '-t', '30', out]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
with ThreadPoolExecutor(6) as ex:
    for a in range(0, len(fr), 24):
        for o in ex.map(work, range(a, min(len(fr), a + 24))): p.stdin.write(o.tobytes())
p.stdin.close(); print('frames', len(fr), 'ffmpeg', p.wait())
