"""Builds the film: soundtrack, frames, mp4.

python render.py                      everything (about 6 hours on an RTX 3060 Ti)
python render.py --shots E F          only these shots
python render.py --draft              960x540, every second frame, into prev/draft

Frames that already exist are skipped, so you can stop and start again at any time.
Blender is taken from --blender, then from the BLENDER variable, then from PATH."""
import argparse, os, subprocess, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ROOT, 'src')); os.chdir(ROOT)
import act
ap = argparse.ArgumentParser(); ap.add_argument('--shots', nargs='*', default=[s[0] for s in act.SHOTS]); ap.add_argument('--draft', action='store_true'); ap.add_argument('--blender', default=os.environ.get('BLENDER', 'blender'))
A = ap.parse_args()
out = os.path.join('prev', 'draft') if A.draft else 'frames'; os.makedirs(out, exist_ok=True); os.makedirs('logs', exist_ok=True)

def missing(shot):
    a, b = [(round(x * act.FPS), round(y * act.FPS)) for n, x, y in act.SHOTS if n == shot][0]
    return sum(not os.path.exists(f'{out}/{f:05d}.png') for f in range(a, b))

if not os.path.exists('out/audio.wav'): subprocess.run([sys.executable, 'src/audio.py'], check=True)
for s in A.shots:
    env = dict(os.environ, SPP='64' if s == 'F' else '96', THR='.03' if s == 'F' else '.02')
    cmd = [A.blender, '-b', '--factory-startup', '-P', 'src/film.py', '--', s, '--out', os.path.abspath(out)] + (['--q', 'draft', '--step', '2'] if A.draft else ['--q', 'final', '--step', '16'])
    for attempt in range(1 if A.draft else 4):                      # a crashed Blender is started again and continues
        if not A.draft and missing(s) == 0: break
        with open(f'logs/{s}.log', 'a') as log: subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    print('shot', s, 'missing frames:', 0 if A.draft else missing(s), flush=True)
if not A.draft and sum(missing(s[0]) for s in act.SHOTS) == 0:
    subprocess.run([sys.executable, 'tools/finish.py', 'frames', 'out/snow-globe.mp4', str(act.FPS), '14'], check=True); print('done: out/snow-globe.mp4')
