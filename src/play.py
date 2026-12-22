"""Acting. pure functions of (t, shot) -> dict for hero.pose. Ball-local coordinates in A-D, world in E,F."""
import math
import numpy as np
import act
from act import CUES as C, cl, sm, sm5, lerp
GZ = -.34; PI = math.pi
def pulse(t, a, up=.08, hold=0, dn=.15):
    return sm(t, a, a + up) * (1 - sm(t, a + up + hold, a + up + hold + dn))
def blink(t, *ts):
    e = 1
    for b in ts: e = min(e, 1 - pulse(t, b, .07, .03, .10))
    return e
def spring(u, f=3.2, d=4.0): return math.exp(-d * u) * math.cos(2 * PI * f * u) if u > 0 else 1.
def blend(a, b, k):
    o = dict(a)
    for q in set(a) | set(b):
        va, vb = a.get(q, D0.get(q, 0)), b.get(q, D0.get(q, 0))
        if isinstance(vb, str) or isinstance(va, str) or q == 'happy': o[q] = vb if k > .5 else va
        elif isinstance(vb, tuple): o[q] = tuple(lerp(x, y, k) for x, y in zip(va, vb))
        else: o[q] = lerp(va, vb, k)
    return o
D0 = dict(eye=1, msize=1., mouth='smile', scale=1., armL=(-.55, .15, -.8), armR=(.55, .15, -.8))
REST = dict(armL=(-.55, .15, -.8), armR=(.55, .15, -.8))
GLASS = dict(armL=(-.36, 1.12, .62), armR=(.36, 1.12, .62))      # palms on the glass
SIT = dict(pitch=-.16, z=GZ - .018, legL=1.35, legR=1.35, armL=(-.85, -.35, -.62), armR=(.85, -.35, -.62))

def run_legs(ph, amp=.95):
    a = math.sin(ph); return dict(legL=amp * a, legR=-amp * a, footL=.018 * max(0, math.cos(ph)), footR=.018 * max(0, -math.cos(ph)))
def run_arms(ph, amp=.8):
    a = math.sin(ph) * amp; return dict(armL=(-.55, -a * 1.1 + .15, -.45), armR=(.55, a * 1.1 + .15, -.45))
YG = .553     # touching the glass

def hero_in(t, s):
    p = dict(x=0., y=YG, z=GZ, breathe=.012 * math.sin(2 * PI * t / 1.9))
    if s == 'A':
        p.update(GLASS); p.update(mouth='o', msize=.75 + .25 * pulse(t, .25, .35, .1, .5), brow=.55, bang=-.28, pitch=.03)
        look = sm(t, .35, .75) * (1 - sm(t, 1.35, 1.7))
        p.update(lx=-.9 * look + .7 * sm(t, 1.9, 2.3), lz=.55 - 1.0 * look + .3 * sm(t, 1.9, 2.3), hyaw=.10 * look - .12 * sm(t, 1.9, 2.4), hroll=.05 * math.sin(t * 1.1), hpitch=-.05 + .05 * look)
        p['eye'] = blink(t, 1.45, 2.95)
        return p
    if s == 'B':
        y0, y1, y2, y3, y4 = YG, -.33, .53, .10, -.40
        if t < 4.72:                                   # looks, then small steps back
            k = sm(t, 4.12, 4.72); ph = (t - 4.12) * 2 * PI * 4.2
            p.update(y=lerp(y0, y1, k), brow=lerp(.5, -.25, sm(t, 4.05, 4.3)), bang=lerp(-.25, .30, sm(t, 4.05, 4.3)), mouth='flat', eye=blink(t, 4.05))
            p.update(blend(GLASS, REST, sm(t, 4.05, 4.25)))
            if t > 4.12: p.update(run_legs(ph, .45))
            p['pitch'] = -.05 + .22 * sm(t, 4.58, 4.72); p['sq'] = -.09 * sm(t, 4.6, 4.72)
            return p
        if t < C['bump1']:
            u = (t - 4.72) / (C['bump1'] - 4.72); ph = (t - 4.72) * 2 * PI * 6
            p.update(y=lerp(y1, y2, u ** 1.35), pitch=.32, brow=-.35, bang=.4, mouth='flat', sq=.04, tail=-.9 * u, tbend=-.6 * u); p.update(run_legs(ph)); p.update(run_arms(ph)); p['z'] = GZ + .014 * abs(math.sin(ph)); return p
        if t < 6.05:                                   # bounce back, sits
            u = t - C['bump1']; f = cl(u / (C['sit1'] - C['bump1']))
            q = dict(y=lerp(y2, y3, f ** .8), z=GZ + .10 * 4 * f * (1 - f) - .018 * f, pitch=lerp(.05, -.30, f), sq=-.20 * math.exp(-u * 16) + .05 * f * (1 - f) * 4, eye=.10, mouth='o', msize=.9,
                     armL=(-.8, .5, .3), armR=(.8, .5, .3), brow=.5, bang=-.2, legL=1.0 * f, legR=1.0 * f)
            if f >= 1:
                w = t - C['sit1']; q = dict(SIT); q.update(y=y3, sq=-.13 * spring(w, 3.4, 7) if w > 0 else 0, eye=lerp(.1, 1, sm(t, 5.72, 5.82)) * blink(t, 5.90), mouth='o', msize=.6, brow=.4, bang=-.2, hroll=.16 * math.exp(-w * 3) * math.sin(w * 16), hyaw=.10 * math.sin(w * 9) * math.exp(-w * 3))
            p.update(q); return p
        if t < 6.62:                                   # up and back again, angrier
            k = sm(t, 6.0, 6.2); k2 = sm(t, 6.12, 6.55); ph = (t - 6.12) * 2 * PI * 5
            a = dict(SIT); a.update(y=y3, mouth='flat', brow=.3); b = dict(z=GZ, y=y3, pitch=.05, legL=0, legR=0, mouth='flat', brow=-.4, bang=.45); b.update(REST)
            q = blend(a, b, k); q['y'] = lerp(y3, y4, k2)
            if k > .95: q.update(run_legs(ph, .55))
            q['pitch'] = q.get('pitch', 0) + .28 * sm(t, 6.45, 6.62); q['sq'] = -.12 * sm(t, 6.45, 6.60) + .10 * pulse(t, 6.05, .08, 0, .1); p.update(q); return p
        if t < C['bump2']:
            u = (t - 6.62) / (C['bump2'] - 6.62); ph = (t - 6.62) * 2 * PI * 7
            p.update(y=lerp(y4, y2, u ** 1.3), pitch=.42, brow=-.45, bang=.5, mouth='flat', sq=.05, tail=-1.1 * u, tbend=-.8 * u); p.update(run_legs(ph, 1.05)); p.update(run_arms(ph)); p['z'] = GZ + .016 * abs(math.sin(ph)); return p
        u = t - C['bump2']; f = cl(u / .45)
        if f < 1:
            p.update(y=lerp(y2, -.05, f ** .85), z=GZ + .17 * 4 * f * (1 - f), pitch=lerp(.05, -.5, f), sq=-.22 * math.exp(-u * 16), eye=1.0, mouth='o', msize=1.25, armL=(-.8, .4, .7), armR=(.8, .4, .7), brow=.9, bang=-.2, legL=1.0 * f, legR=.8 * f); return p
        w = t - C['bump2'] - .45; rock = .9 * (act.ball(t)[1] - act.ball(t - .04)[1]) / .04
        p.update(SIT); p.update(y=-.05, sq=-.14 * spring(w, 3.2, 6), eye=blink(t, 7.72), mouth='o' if t < 7.95 else 'smile', msize=.9, brow=.7, bang=-.1, roll=.05 * math.sin(w * 7) * math.exp(-w * 2), hyaw=-.75 * sm(t, 7.75, 7.95) , hpitch=.15 * sm(t, 7.75, 7.95), lx=.5 * sm(t, 7.7, 7.85)); return p
    if s == 'B2':
        k = sm(t, 8.34, 8.62); a = dict(SIT); a.update(y=-.05, mouth='smile', brow=.6, hyaw=0.); b = dict(y=-.05, z=GZ, pitch=.0, legL=0, legR=0); b.update(REST); q = blend(a, b, k)
        sh = pulse(t, 8.55, .06, .18, .12); q.update(hyaw=q.get('hyaw', 0) + sh * .38 * math.sin((t - 8.55) * 2 * PI * 7), roll=sh * .05 * math.sin((t - 8.55) * 2 * PI * 7), sq=.08 * pulse(t, 8.38, .1, .02, .14))
        g = sm(t, 8.86, 9.0); q.update(eye=min(1 - .9 * sh, lerp(1, .78, g)), brow=lerp(.6, -.55, g), bang=lerp(0, .62, g), mouth='flat' if g > .4 else 'smile', msize=1.1, tail=.5 * sh * math.sin(t * 40))
        c = sm(t, 9.12, 9.38); q['pitch'] = q.get('pitch', 0) + .30 * c; q['sq'] += -.10 * c; q['armL'] = act.mix(q['armL'], (-.6, -.5, -.5), c); q['armR'] = act.mix(q['armR'], (.6, .5, -.4), c); p.update(q); return p
    if s == 'C':
        v = (act.ball(t + .02)[1] - act.ball(t - .02)[1]) / .04
        if t < 9.75:
            u = cl((t - 9.4) / .35); ph = (t - 9.4) * 2 * PI * 6.5; q = dict(y=lerp(-.05, .455, u ** 1.3), pitch=.40, brow=-.45, bang=.55, mouth='flat'); q.update(run_legs(ph, 1.05)); q.update(run_arms(ph)); q['z'] = GZ + .014 * abs(math.sin(ph)); p.update(q); return p
        fr = 5.2; ph = 2.2 + (t - 9.75) * 2 * PI * fr + 1.1 * (t - 9.75) ** 2 * 2
        fear = sm(t, 12.0, 12.2); joy = sm(t, 10.6, 10.75) * (1 - fear)
        q = dict(y=.455, pitch=.34, brow=lerp(-.45, .5, max(joy, fear)), bang=lerp(.5, -.15, max(joy, fear)), mouth='open' if joy > .5 else ('o' if fear > .5 else 'flat'), msize=1.1, tail=-.9, tbend=-.5 + .25 * math.sin(t * 17), eye=blink(t, 10.55, 11.7))
        q.update(run_legs(ph, 1.05)); q['z'] = GZ + .012 * abs(math.sin(ph)); q.update(armL=(-.34, 1.10, .28), armR=(.34, 1.10, .28)); q['hroll'] = .05 * math.sin(ph)
        d = t - C['pencil']; q['z'] += .05 * math.sin(PI * cl((d - .02) / .22)); 
        k = sm(t, C['edge'] - .02, C['edge'] + .25); q = blend(q, dict(y=.25, z=GZ + .16, pitch=-.1, legL=.6, legR=-.4, armL=(-.9, .3, .5), armR=(.9, .3, .5), mouth='o', msize=1.3, brow=.9, bang=-.2, tail=-.5, tbend=.6), k); p.update(q); return p
    if s == 'D':
        u = t - 12.6; p.update(y=.12 - .05 * u, z=GZ + .16 + .10 * math.sin(u * 1.4), pitch=-.15 + .25 * math.sin(u * 1.7), roll=.18 * math.sin(u * 2.1), yaw=-.35, legL=.5 * math.sin(u * 7), legR=-.5 * math.sin(u * 7), armL=(-.95, .3, .55 + .3 * math.sin(u * 9)), armR=(.95, .3, .55 + .3 * math.sin(u * 9 + 1)), mouth='open', msize=1.3, brow=.9, tail=.8, tbend=.7); return p

def hero_world(t, s):
    if s == 'E':                                       # faces the camera at +Y; stands in the hole up to the scarf
        rise = 0
        if t < C['head']: z = -.36; 
        else:
            u = t - C['head']; z = -.092 + (-.268) * math.exp(-u * 14) * math.cos(u * 15)
        p = dict(x=0, y=0, z=z, yaw=-.14, breathe=.012 * math.sin(2 * PI * t / 1.7), armL=(-.75, .45, .25), armR=(.75, .45, .25), mouth='flat', msize=.8)
        p['eye'] = sm(t, 16.12, 16.20) * blink(t, 16.27) if t < 17 else 1; p['brow'] = .5
        sh = pulse(t, C['shake'], .06, .26, .14); a = (t - C['shake']) * 2 * PI * 7.5
        p.update(hyaw=sh * .45 * math.sin(a), hroll=sh * .10 * math.cos(a), roll=sh * .05 * math.sin(a), tail=sh * .4 * math.sin(a + 1)); p['eye'] = min(p['eye'], 1 - .93 * sh)
        up = sm(t, 16.90, 17.1); fl = sm(t, 17.05, C['flake'])               # sees the flake come down
        p.update(hpitch=-.24 * up + .20 * fl * up, lz=1.0 * up - 1.5 * fl, mouth='o' if t > 16.95 else 'flat', msize=.7)
        if t >= 16.9: p['eye'] = 1
        cr = sm(t, C['flake'] - .12, C['flake'] + .06) * (1 - sm(t, C['melt'], C['melt'] + .12)); p['cross'] = cr; p['brow'] = lerp(.5, .95, up)
        p['hroll'] += .07 * cr
        if t > C['flake']: p['sq'] = -.05 * spring(t - C['flake'], 3, 7) * cr
        j = sm(t, C['joy'] - .05, C['joy'] + .10)
        if t >= C['melt']: p['msize'] = .9; p['mouth'] = 'smile'
        if j > .5:
            u = t - C['joy']; w = abs(math.sin(u * 2 * PI * 1.6)) * math.exp(-u * 1.0)
            p.update(happy=1 if t < 19.35 else 0, mouth='open', msize=1.15 + .1 * w, brow=1.0, sq=.07 * w, z=p['z'] + .035 * j + .025 * w, armL=(-.80, .40, 1.00 + .2 * w), armR=(.80, .40, 1.00 + .2 * w), hroll=.10 * math.sin(u * 5), hpitch=-.10 - .16 * sm(t, 19.25, 19.5), lz=.9 * sm(t, 19.3, 19.5))
        return p
    # F: walks from y=-.46 to 0 in three steps, back to the camera
    st = [C['step1'], C['step2'], C['step3']]; k = 0; p = dict(x=0., yaw=0., breathe=.012 * math.sin(2 * PI * t / 1.8), mouth='open', msize=1.0, brow=.8)
    y = -.46; legL = legR = 0; footL = footR = 0; hop = 0
    for i, c in enumerate(st):
        a = sm(t, c - .27, c); y += .46 / 3 * a; sw = math.sin(PI * cl((t - c + .27) / .27)) if t < c else 0
        if i % 2 == 0: legL += .5 * sw; footL += .028 * sw
        else: legR += .5 * sw; footR += .028 * sw
        hop += .012 * sw
    p.update(y=y, z=hop, legL=legL, legR=legR, footL=footL, footR=footR, roll=.06 * math.sin((t - 19.7) * PI / .4) * (1 - sm(t, 20.6, 20.9)), tail=.15 * math.sin(t * 6))
    see = sm(t, 20.75, 21.0); p['hpitch'] = .10 * (1 - see) - .12 * see
    ar = sm(t, C['arms'], C['arms'] + .28) * (1 - sm(t, C['startle'] - .02, C['startle'] + .22)); q = dict(armL=(-.92, .15, .62), armR=(.92, .15, .62))
    m = blend(dict(armL=(-.55, .15 - .5 * math.sin((t - 19.7) * PI / .4) * (1 - see), -.8), armR=(.55, .15 + .5 * math.sin((t - 19.7) * PI / .4) * (1 - see), -.8)), q, ar); p.update(m)
    if t > C['arms']: u = t - C['arms']; p['sq'] = .07 * math.sin(u * 2 * PI * 1.7) * math.exp(-u * 1.3); p['hroll'] = .10 * math.sin(u * 3.2) * math.exp(-u * .5)
    if t > C['startle']:
        u = t - C['startle']; p['sq'] = -.09 * math.exp(-u * 6) * math.cos(u * 14); p['hpitch'] = -.12 - .20 * sm(t, C['startle'], C['startle'] + .3); p['pitch'] = -.07 * pulse(t, C['startle'], .12, .2, .4)
    w = sm(t, C['wave'] - .15, C['wave']) * (1 - sm(t, 27.5, 27.8)); 
    if w > 0: p['armR'] = tuple(lerp(a, b, w) for a, b in zip(p['armR'], (.62 + .34 * math.sin((t - C['wave']) * 2 * PI * 2.1), .1, .95))); p['hroll'] = .12 * w; p['roll'] = -.04 * w * math.sin((t - C['wave']) * 2 * PI * 2.1)
    return p

def giant(t):
    """faces -Y (yaw pi). Local rig units, the film puts it behind the big glass."""
    p = dict(yaw=PI, breathe=.008 * math.sin(2 * PI * t / 2.6), brow=.6, bang=-.12, mouth='o', msize=.8, armL=(-.62, .95, .30), armR=(.62, .95, .30), hpitch=.10)
    p['eye'] = blink(t, 23.75, 26.6, 29.15); p['lz'] = -.75; p['lx'] = -.1
    s = sm(t, 24.45, 24.65)
    if s > .5: p['mouth'] = 'smile'; p['msize'] = 1.25; p['brow'] = .8
    p['hroll'] = .09 * sm(t, 24.3, 24.9) - .05 * sm(t, 28.2, 29.2)
    w = sm(t, C['wave2'] - .5, C['wave2'] - .1) * (1 - sm(t, 28.0, 28.7)); a = (t - C['wave2']) * 2 * PI * 1.05
    p['armR'] = tuple(lerp(x, y, w) for x, y in zip(p['armR'], (1.05 + .34 * math.sin(a), .30, .72)))
    if t > 28.75: p['mouth'] = 'smile'
    return p
