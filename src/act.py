"""The film as pure functions of seconds. No bpy here. Everything (animation, camera, sound) reads this file."""
import math
import numpy as np
FPS = 24; DUR = 30.0; N = 720
R = .72                      # small globe
CUP_Z = 1.04; DESK_Z = R     # ball centre on the cup / on the desk
SHOTS = [('A', 0, 4.0), ('B', 4.0, 8.2), ('B2', 8.2, 9.4), ('C', 9.4, 12.6), ('D', 12.6, 15.2), ('E', 15.2, 19.7), ('F', 19.7, 30.0)]
PENCIL_Y = 4.6
GC = (0., 12., 14.); GR = 48.   # giant glass in the town set
K = GR / R                      # room scale in shot F
CUES = dict(bump1=5.25, sit1=5.55, bump2=7.05, clunk=7.32, stop2=8.0, grit=8.9, run3=9.5, pencil=11.33, edge=12.3, plop=14.25,
            head=15.95, shake=16.4, flake=17.5, melt=18.3, joy=18.55, step1=19.95, step2=20.35, step3=20.75, arms=21.2,
            sky0=22.0, sky1=23.5, giant=22.9, startle=23.35, wave=24.05, wave2=25.2, pull0=24.6, glass=0., pull1=28.5)
C = CUES

def cl(x, a=0., b=1.): return max(a, min(b, x))
def sm(t, a, b):
    x = cl((t - a) / (b - a)); return x * x * (3 - 2 * x)
def sm5(t, a, b):
    x = cl((t - a) / (b - a)); return x * x * x * (x * (6 * x - 15) + 10)
def lerp(a, b, k): return a + (b - a) * k
def mix(a, b, k): return tuple(lerp(x, y, k) for x, y in zip(a, b))
def shot(t):
    for n, a, b in SHOTS:
        if a <= t < b: return n
    return SHOTS[-1][0]

# ---------- ball (centre) and its roll angle about X
_t = np.linspace(0, 15.2, 15201)
def _rolly():
    y = np.zeros_like(_t)
    for i, t in enumerate(_t):
        if t < C['bump2']: y[i] = 0
        elif t < C['clunk']: y[i] = 1.15 * ((t - C['bump2']) / (C['clunk'] - C['bump2']))
        elif t < 9.75:
            u = t - C['clunk']; y[i] = 1.15 + .42 * (1 - math.exp(-3.2 * u)) * 1.0 - .10 * math.exp(-1.6 * u) * math.sin(5 * u)
        else: y[i] = np.nan
    y0 = y[_t < 9.75][-1]
    # run 3: soft start, full speed, leaves the edge (y=8.9) at C['edge']
    u = np.clip((_t - 9.75) / (C['edge'] - 9.75), 0, None); m = _t >= 9.75
    y[m] = y0 + (8.95 - y0) * (np.minimum(u[m], 1) ** 1.9)
    v = (8.95 - y0) * 1.9 / (C['edge'] - 9.75); m = _t >= C['edge']
    y[m] = 8.95 + v / 1.7 * (1 - np.exp(-1.7 * (_t[m] - C['edge'])))
    return y
_y = _rolly()
_vend = float((_y[-1] - _y[-2]) / (_t[1] - _t[0]))
G_SLOW = 5.9
def ball(t):
    """(x, y, z, roll) of the small globe"""
    y = float(np.interp(t, _t, _y)); z = CUP_Z
    if t < C['bump2']: z = CUP_Z
    elif t < C['clunk']:
        u = (t - C['bump2']) / (C['clunk'] - C['bump2']); z = CUP_Z + (DESK_Z - CUP_Z) * u * u + .30 * u * (1 - u) * 2
    else:
        u = t - C['clunk']; z = DESK_Z + .10 * max(0, math.sin(min(math.pi, u / .22 * math.pi))) * (u < .22)
        d = t - C['pencil']
        if -.06 < d < .16: z += .13 * math.sin(math.pi * (d + .06) / .22)
        if t > C['edge']: u = t - C['edge']; z = DESK_Z - .5 * G_SLOW * u * u
    roll = -(y / R)
    if C['bump1'] <= t < C['bump2']:
        u = t - C['bump1']; roll -= .16 * math.exp(-3.2 * u) * math.sin(11 * u)
    return 0., y, z, roll

# ---------- camera
def cam(t, s=None):
    s = s or shot(t); bx, by, bz, _ = ball(t)
    if s == 'A':
        u = sm5(t, .35, 3.95); u = .02 * max(0, t / 4) + .98 * u
        p = (lerp(.10, 1.6, u), 1.78 + 13.6 * u ** 1.3, lerp(.93, 2.15, u))
        tg = mix((.0, .60, .884), (.25 * u, 0., 1.12 + .28 * u), sm(t, .5, 2.6))
        d = math.dist(p, (0, .55, .9))
        return dict(pos=p, target=tg, lens=lerp(80, 31, u), fstop=lerp(15, 4.0, sm(t, .8, 3.2)), focus=lerp(math.dist(p, (0, .64, .88)), d, sm(t, 1, 2.5)))
    if s == 'B':
        u = t - 4.0; k = sm(t, 6.9, 7.7)
        p = (3.75 - .06 * u, 3.75 + .55 * k, 1.28); tg = (.0, .08 + .03 * u + .78 * k, .88 - .14 * k)
        return dict(pos=p, target=tg, lens=lerp(lerp(88, 100, sm(t, 4.0, 5.4)), 76, sm(t, 6.7, 7.75)), fstop=5.6, focus=math.dist(p, (.1, tg[1], .9)))
    if s == 'B2':
        u = (t - 8.2) / 1.2; p = (1.35 - .15 * u, by + 2.35 - .22 * u, .82); tg = (.06, by + .06, .62)
        return dict(pos=p, target=tg, lens=55, fstop=4.0, focus=math.dist(p, (.1, by + .15, .6)))
    if s == 'C':
        u = sm(t, 9.4, 12.6); k = sm5(t, 11.2, 12.6)
        cy = by + 2.8 - math.log(1 + math.exp((by + 2.8 - 6.35) * 2.5)) / 2.5; p = (3.7 + .1 * k, cy, 1.18 + .25 * k)
        tg = (0, lerp(by + .30, by * .5 + 4.35, k), .78 + .08 * k)
        return dict(pos=p, target=tg, lens=lerp(54, 46, k), fstop=5.0, focus=math.dist(p, (0, by, .7)))
    if s == 'D':
        u = (t - 12.6) / 2.6; p = (3.0 - .4 * u, 17.9 + .3 * u, -9.2 + .1 * u)
        q = bz - .9; m = -10.15; q = m + math.log(1 + math.exp((q - m) * 2.2)) / 2.2; k = sm(t, 12.6, 13.9)
        tg = (0, lerp(by, 12.0, k), q)
        return dict(pos=p, target=tg, lens=lerp(40, 44, k), fstop=5.0, focus=math.dist(p, (0, by, max(bz, -10.4))))
    if s == 'E':
        u = sm(t, 15.2, 18.0); p = (.36 - .12 * u, 1.55 - .47 * u, .30 - .04 * u); tg = (0, 0, .11 + .035 * u)
        return dict(pos=p, target=tg, lens=50, fstop=8, focus=math.dist(p, (0, .08, .13)))
    # F: hero stands at (0,0,0) after 3 steps, looks +Y. Near him until he has waved, then one long pull-back through the glass
    k0 = sm(t, 20.6, 23.2); d = 1.30 + .06 * (t - 19.7) + 2.0 * k0
    u = sm5(t, C['pull0'], C['pull1']); D = math.exp(lerp(math.log(d), math.log(222.), u)) * (1 - .06 * sm(t, 27.6, 31.0))
    k = sm(t, C['pull0'] + .2, C['pull0'] + 2.9)
    dirv = mix(mix((.40, -.90, .24), (.24, -.95, .03), k0), (.0, -.992, .092), k); L = math.sqrt(sum(x * x for x in dirv)); dirv = tuple(x / L for x in dirv)
    tg = mix((0, lerp(-.34, .10, sm(t, 19.6, 21.0)), lerp(.22, 1.06, sm(t, 21.2, 23.3))), (0, 12, 13.2), sm(t, C['pull0'] + .5, C['pull0'] + 3.1)); p = tuple(g + D * x for g, x in zip(tg, dirv))
    return dict(pos=p, target=tg, lens=lerp(lerp(30, 24.5, k0), 36, k), fstop=0, focus=1)
def _glass():
    for i in range(24000, 30000):
        if math.dist(cam(i / 1000)['pos'], GC) > GR: return i / 1000
C['glass'] = _glass()
