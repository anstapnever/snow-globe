"""SET TOWN. build(c), H(x,y), lights(c), sky(c), set_haze(v). Static, deterministic. 1 BU = 10 cm of film scale."""
import bpy, bmesh, math
import numpy as np
from mathutils import Matrix, Vector
import common as K
from common import M, srgb, noise
import act

GC = np.array(act.GC); RT = 41.4; RB = 46.8; ICE_Z = -6.22
TAU = 2 * math.pi

# =====================================================================  PLAN
def _smooth(P, it=3):
    P = np.array(P, float)
    for _ in range(it):
        a, b = P[:-1], P[1:]
        q = np.empty((len(a) * 2, P.shape[1])); q[0::2] = .75 * a + .25 * b; q[1::2] = .25 * a + .75 * b
        P = np.vstack([P[:1], q, P[-1:]])
    return P
RIVER = _smooth([(-46, 25, 1.2), (-32, 22.4, 1.2), (-22, 21, 1.4), (-17, 20.6, 2.4), (-12.5, 20.4, 3.3), (-8, 20.0, 2.0), (-3, 19.6, 1.15), (4, 18.6, 1.15), (12, 17, 1.4),
                 (22, 15.4, 1.3), (34, 14.2, 1.2), (46, 12, 1.2)], 2)
PATHS = {k: (_smooth(p, 2), w) for k, (p, w) in {
    'main': ([(.35, 2.3), (1.3, 5), (-.6, 8.6), (-3.6, 12.2), (-3, 16), (-3, 19.6), (-3, 23), (-4, 27)], .50),
    'church': ([(-4, 27), (-9, 28.6), (-14, 31), (-19.4, 32.9)], .55),
    'east': ([(-4, 27), (2, 28.2), (8, 28.5), (15, 30.4), (22, 33.4), (29, 34)], .58),
    'north': ([(-4, 27), (-4.4, 32), (-2, 37), (3, 41.4), (5, 46.5)], .5),
    'rivw': ([(-3, 23.2), (-9, 24.6), (-17, 25), (-25, 27), (-31, 31)], .5),
    'rive': ([(-3, 23.2), (4, 22.4), (12, 21.4), (20, 20), (29, 20)], .5),
    'link': ([(-14, 31), (-11.6, 36), (-6.4, 40), (-2, 37)], .42),
    'south': ([(-3.4, 15), (3, 13.6), (9, 11.4), (17, 9), (25, 8.4)], .4),
    'southw': ([(-3.4, 15), (-9, 15.2), (-16, 14), (-25, 15.6)], .4)}.items()}
SQ = (-4.0, 27.4, 3.5)
CHURCH = (-20.4, 36.6)

def _ss(x, a, b):
    u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)

def pdist(x, y, P):
    """distance to polyline; third column (if any) interpolated as width"""
    best = np.full(x.shape, 1e9); wid = np.zeros(x.shape)
    for a, b in zip(P[:-1], P[1:]):
        d = b[:2] - a[:2]; L = float(d @ d)
        u = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / L, 0, 1)
        q = (x - a[0] - u * d[0]) ** 2 + (y - a[1] - u * d[1]) ** 2
        m = q < best; best = np.where(m, q, best)
        if P.shape[1] > 2: wid = np.where(m, a[2] + (b[2] - a[2]) * u, wid)
    return np.sqrt(best), wid

_YK = np.array([-60, -45, -31, -25, -19, -14, -9, -5, -2.4, -1.2, 0.])
_ZK = np.array([-7, -6.8, -6.2, -4.9, -3.0, -1.75, -1.0, -.52, -.2, -.06, 0.])
def _pchip(xq, xk, yk):
    h = np.diff(xk); s = np.diff(yk) / h; m = np.zeros(len(xk)); m[1:-1] = 2 * s[1:] * s[:-1] / (s[1:] + s[:-1]); m[0] = s[0]; m[-1] = 0
    i = np.clip(np.searchsorted(xk, xq) - 1, 0, len(h) - 1); t = np.clip((xq - xk[i]) / h[i], 0, 1); hh = h[i]
    return ((1 + 2 * t) * (1 - t) ** 2 * yk[i] + t * (1 - t) ** 2 * hh * m[i] + t * t * (3 - 2 * t) * yk[i + 1] + t * t * (t - 1) * hh * m[i + 1])

def _H0(x, y):
    """big forms, no paths, no pads"""
    ax = np.abs(x)
    v = -6.0 + 3.1 * _ss(y, 23, 47) + 2.2 * _ss(ax, 22, 40) * _ss(y, -10, 14) + .42 * noise(x * .16, y * .16, 5)
    v = v - .4 * _ss(-y, 6, 26)
    # hills behind: right one carries the forest, left one the back of the church
    v = v + 4.4 * np.exp(-(((x - 20) / 9.5) ** 2 + ((y - 43) / 6.5) ** 2)) + 2.6 * np.exp(-(((x + 31) / 8) ** 2 + ((y - 38) / 8) ** 2))
    v = v + 1.5 * np.exp(-(((x + 5) / 9) ** 2 + ((y - 51) / 4) ** 2)) + 1.6 * np.exp(-(((x - 37) / 6) ** 2 + ((y - 24) / 9) ** 2))
    v = v + 1.5 * np.exp(-(((x - CHURCH[0]) / 5.2) ** 4 + ((y - CHURCH[1]) / 5.2) ** 4))
    d, w = pdist(x, y, RIVER)
    v = v + (-5.86 - v) * (1 - _ss(d - w, .2, 5.5))
    # the hero hill
    yn = np.minimum(y, 0); yp = np.maximum(y, 0)
    fy = 1 / (1 + (yp / 5.0) ** 2.4)
    crest = _pchip(yn, _YK, _ZK)
    a = 6.6 + 6.5 * _ss(-y, 0, 16); gx = 1 / (1 + (ax / a) ** 2.6)
    F = fy * gx; h = v * (1 - F) + crest * F
    r = np.sqrt(x * x + y * y)
    far = _ss(r, 1.0, 5.0)
    h = h + far * (.10 * noise(x * .7, y * .7, 9) + .035 * noise(x * 2.1, y * 1.5, 11)) + .30 * _ss(r, 5, 12) * noise(x * .33, y * .33, 12) * (1 - .75 * _ss(y, 14, 18))
    R = np.sqrt(x * x + (y - 12) ** 2)
    h = h - 1.0 * (1 - _ss(d - w, -.5, .22)) * (1 - _ss(R, 34.3, 36.6))      # river bed, ends in a snow bank before the glass
    return h - .9 * _ss(R, 37, RT) ** 2

_PADS = None
def H(x, y):
    """ground height, scalars or numpy arrays"""
    global _PADS
    X, Y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); X = np.atleast_1d(X).astype(float); Y = np.atleast_1d(Y).astype(float)
    h = _H0(X, Y)
    if _PADS is None: _PADS = [(p[0], p[1], p[2], float(_H0(np.array([p[0]]), np.array([p[1]]))[0])) for p in _pads()]
    if (Y > 1.5).any():
        for px, py, pr, pz in _PADS:
            d = np.sqrt((X - px) ** 2 + (Y - py) ** 2); h = h + (pz - h) * (1 - _ss(d, pr, pr + 1.3))
        q, _ = _path_field(X, Y)
        k = _ss(np.sqrt(X * X + Y * Y), 1.6, 3.4)
        h = h + k * (-.13 * (1 - _ss(q, -.12, .16)) + .075 * np.exp(-((q - .26) / .17) ** 2))
    # wind ripples, tiny on the crest
    r = np.sqrt(X * X + Y * Y)
    rip = np.sin(5.2 * X + 9.5 * Y + 2.2 * noise(X * .8, Y * .8, 3)) * (.5 + .5 * noise(X * .6, Y * .6, 4))
    h = h + .034 * _ss(r, .55, 1.7) * (1 - _ss(r, 9, 16)) * (np.abs(np.sin(1.7 * X + 3.1 * Y + 1.6 * noise(X * .7, Y * .7, 6))) ** .7 - .6)
    h = h + .012 * _ss(r, .5, 1.8) * rip * (1 - _ss(r, 14, 22))
    return float(h[0]) if np.ndim(x) == 0 and np.ndim(y) == 0 else h

def _path_field(X, Y):
    """signed distance to the nearest path edge (negative inside), distance to the river bank"""
    q = np.full(X.shape, 1e9)
    for P, w in PATHS.values():
        d, _ = pdist(X, Y, P); q = np.minimum(q, d - w)
    q = np.minimum(q, np.sqrt((X - SQ[0]) ** 2 + (Y - SQ[1]) ** 2) - SQ[2])
    q = q + .10 * noise(X * 2.2, Y * 2.2, 21)
    dr, w = pdist(X, Y, RIVER); q = np.where(dr < w + .3, np.maximum(q, .6), q)   # the bridge carries the path
    return q, dr - w

# ---------- house plots: hand picked seeds, then relaxed so that nothing touches streets, river or a neighbour
SEEDS = [  # x, y, type, colour, scale
    (-7.5, 26.6, 0, 3, 1.0), (-11.5, 27.3, 2, 0, 1.0), (-15.6, 27.8, 7, 4, 1.0), (-20, 28.6, 1, 6, .98), (-24.8, 30, 5, 1, .95), (-29, 33.4, 0, 5, 1.),
    (-8.2, 31.7, 6, 9, 1.02), (-11.6, 34.0, 3, 2, 1.0), (-8.2, 37.0, 7, 7, 1.0), (-14.6, 38, 4, 5, 1.0), (-26.4, 37.6, 8, 8, 1.0), (-15.4, 42.6, 1, 3, 1.0), (-9.4, 43.8, 2, 1, 1.),
    (-21.6, 43.4, 0, 0, 1.0), (-.6, 32.2, 9, 4, 1.0), (1.6, 36.6, 2, 6, 1.0), (-5.6, 45, 3, 8, 1.0), (-.4, 44.6, 7, 2, 1.0), (7.6, 42, 5, 0, 1.0),
    (4.2, 31.2, 4, 0, 1.0), (8.0, 31.8, 7, 5, 1.0), (12, 33, 3, 3, 1.0), (16.6, 34.4, 0, 7, 1.0), (22.6, 37, 1, 9, .95), (3.0, 25.4, 8, 7, .96),
    (7.0, 25.3, 5, 2, 1.0), (11.2, 25.2, 0, 1, 1.0), (15.6, 26.2, 2, 8, 1.0), (20.2, 27, 6, 6, 1.0), (25.6, 29, 3, 4, 1.0), (9.0, 16.4, 1, 5, .95),
    (13.6, 12.6, 8, 0, 1.0), (-15.4, 16.8, 3, 6, .95), (-21, 17.2, 0, 2, .95), (-27, 18.6, 4, 7, 1.0), (18, 12, 7, 3, 1.0), (24.8, 11, 5, 9, 1.0), (27.6, 23, 8, 1, 1.0)]
RAD = [1.75, 2.0, 1.65, 2.05, 1.85, 1.95, 1.85, 1.8, 1.9, 2.35]
_PL = None
def plots():
    global _PL
    if _PL is not None: return _PL
    P = np.array([(s[0], s[1]) for s in SEEDS], float); R = np.array([RAD[s[2]] * s[4] for s in SEEDS]); n = len(P)
    P0 = P.copy()
    seg = [(p, w) for p, w in PATHS.values()]
    def push(P, line, need):
        a, b = line[:-1, :2], line[1:, :2]; d = b - a; L = (d * d).sum(1)
        for i in range(n):
            u = np.clip(((P[i] - a) * d).sum(1) / L, 0, 1); q = a + u[:, None] * d; v = P[i] - q; D = np.sqrt((v * v).sum(1)); k = D.argmin()
            nd = need(i, k)
            if D[k] < nd: P[i] += v[k] / max(D[k], 1e-3) * (nd - D[k]) * .5
    for _ in range(260):
        for i in range(n):
            for j in range(i + 1, n):
                v = P[i] - P[j]; D = math.hypot(*v); nd = (R[i] + R[j]) * .96
                if D < nd: v = v / max(D, 1e-3) * (nd - D) * .5; P[i] += v; P[j] -= v
            v = P[i] - np.array(CHURCH); D = math.hypot(*v)
            if D < 3.4 + R[i]: P[i] += v / D * (3.4 + R[i] - D) * .6
            v = P[i] - np.array(SQ[:2]); D = math.hypot(*v)
            if D < SQ[2] + R[i] * .92: P[i] += v / D * (SQ[2] + R[i] * .92 - D) * .6
        for l, w in seg: push(P, l, lambda i, k, w=w: R[i] * .84 + w)
        push(P, RIVER, lambda i, k: RIVER[k, 2] + R[i] * .9 + .15)
        P += (P0 - P) * .01
    rng = np.random.default_rng(4); out = []
    for i, s in enumerate(SEEDS):
        best = (1e9, None)
        for l, w in seg:
            a, b = l[:-1, :2], l[1:, :2]; d = b - a; u = np.clip(((P[i] - a) * d).sum(1) / (d * d).sum(1), 0, 1); q = a + u[:, None] * d
            D = np.sqrt(((P[i] - q) ** 2).sum(1)); k = D.argmin()
            if D[k] < best[0]: best = (D[k], q[k])
        v = best[1] - P[i]; ang = math.atan2(v[0], -v[1])           # 0 = facing the hero side (-Y)
        if abs(ang) > 1.9: ang = -math.copysign(math.pi - abs(ang), ang)
        elif abs(ang) > 1.0: ang = math.copysign(1.0, ang)
        ang = ang * .8 + rng.uniform(-.14, .14)
        out.append(dict(x=P[i, 0], y=P[i, 1], rot=ang, typ=s[2], col=s[3], sc=s[4] * rng.uniform(.96, 1.05), r=R[i], flip=bool(rng.integers(0, 2)) and s[2] not in (6, 9)))
    _PL = out; return out
def _pads():
    return [(p['x'], p['y'], p['r'] * .8) for p in plots()] + [(CHURCH[0], CHURCH[1] - .6, 3.4)]

# =====================================================================  MATERIALS
SLOT = ['plaster', 'wood', 'stone', 'roof', 'snow', 'window', 'door', 'trim', 'green', 'red', 'bulb', 'ice', 'gold', 'shut', 'iron', 'stripe', 'clock', 'lamp', 'straw']
MAT = {}
def _setr(node, a, b, c, d):
    for q, w in zip(('From Min', 'From Max', 'To Min', 'To Max'), (a, b, c, d)): node.inputs[q].default_value = w
    return node
def _haze_group():
    g = bpy.data.node_groups.new('TOWN_HAZE', 'ShaderNodeTree')
    g.interface.new_socket('Fac', in_out='OUTPUT', socket_type='NodeSocketFloat'); g.interface.new_socket('Color', in_out='OUTPUT', socket_type='NodeSocketColor')
    N = g.nodes; L = g.links; o = N.new('NodeGroupOutput'); ge = N.new('ShaderNodeNewGeometry')
    ln = N.new('ShaderNodeVectorMath'); ln.operation = 'LENGTH'; L.new(ge.outputs['Position'], ln.inputs[0])
    mr = _setr(N.new('ShaderNodeMapRange'), 12, 64, 0, .44); mr.interpolation_type = 'SMOOTHSTEP'; L.new(ln.outputs['Value'], mr.inputs['Value'])
    va = N.new('ShaderNodeValue'); va.name = va.label = 'HAZE'; va.outputs[0].default_value = 1
    lp = N.new('ShaderNodeLightPath'); a = N.new('ShaderNodeMath'); a.operation = 'MULTIPLY'; b = N.new('ShaderNodeMath'); b.operation = 'MULTIPLY'
    L.new(mr.outputs[0], a.inputs[0]); L.new(va.outputs[0], a.inputs[1]); L.new(a.outputs[0], b.inputs[0]); L.new(lp.outputs['Is Camera Ray'], b.inputs[1])
    L.new(b.outputs[0], o.inputs['Fac'])
    c = N.new('ShaderNodeRGB'); c.outputs[0].default_value = (.27, .34, .62, 1); L.new(c.outputs[0], o.inputs['Color']); return g
def set_haze(v):
    """1 = blue air between the houses (E, F up to the sky fade), 0 = none (miniature in the room). Animate together with FADE."""
    g = bpy.data.node_groups.get('TOWN_HAZE')
    if g: g.nodes['HAZE'].outputs[0].default_value = v

def _haze(m):
    """wrap the finished surface of a material with the air"""
    t = m.node_tree; o = next(n for n in t.nodes if n.type == 'OUTPUT_MATERIAL'); src = o.inputs['Surface'].links[0].from_socket
    g = t.nodes.new('ShaderNodeGroup'); g.node_tree = bpy.data.node_groups.get('TOWN_HAZE') or _haze_group()
    e = t.nodes.new('ShaderNodeEmission'); e.inputs['Strength'].default_value = .62; x = t.nodes.new('ShaderNodeMixShader')
    t.links.new(g.outputs['Color'], e.inputs['Color']); t.links.new(g.outputs['Fac'], x.inputs[0]); t.links.new(src, x.inputs[1]); t.links.new(e.outputs[0], x.inputs[2])
    t.links.new(x.outputs[0], o.inputs['Surface']); m.cycles.emission_sampling = 'NONE'; return m

def _math(m, op, a, b=None):
    x = m.n('ShaderNodeMath', dict(operation=op))
    for i, v in enumerate((a, b)):
        if v is None: continue
        if isinstance(v, (int, float)): x.inputs[i].default_value = v
        else: m.t.links.new(v, x.inputs[i])
    return x.outputs[0]
def _range(m, src, a, b, c, d, smooth=False):
    k = _setr(m.n('ShaderNodeMapRange'), a, b, c, d)
    if smooth: k.interpolation_type = 'SMOOTHSTEP'
    m.t.links.new(src, k.inputs['Value']); return k.outputs[0]
def _mix(m, f, a, b, blend='MIX'):
    x = m.n('ShaderNodeMix', dict(data_type='RGBA', blend_type=blend))
    for i, v in ((0, f), (6, a), (7, b)):
        if isinstance(v, (int, float, tuple)): x.inputs[i].default_value = v
        else: m.t.links.new(v, x.inputs[i])
    return x.outputs[2]

def _sparkle(m, ge, pos):
    """random facets that catch the eye only from one direction; fine ones near the lens, larger ones far away"""
    tot = 0.; L = m.t.links; vd = m.n('ShaderNodeCameraData').outputs['View Distance']
    for sc, amp, f0, f1, near in ((150., 7., 2.5, 7, 0), (48., 5., 9, 20, 1), (14., 2.6, 32, 60, 9)):
        v = m.n('ShaderNodeTexVoronoi', Scale=sc); L.new(pos, v.inputs['Vector'])
        s = m.n('ShaderNodeVectorMath', dict(operation='SUBTRACT')); L.new(v.outputs['Color'], s.inputs[0]); s.inputs[1].default_value = (.5, .5, .5)
        nn = m.n('ShaderNodeVectorMath', dict(operation='NORMALIZE')); L.new(s.outputs[0], nn.inputs[0])
        d = m.n('ShaderNodeVectorMath', dict(operation='DOT_PRODUCT')); L.new(nn.outputs[0], d.inputs[0]); L.new(ge.outputs['Incoming'], d.inputs[1])
        o = _math(m, 'MULTIPLY', _range(m, d.outputs['Value'], .965, .992, 0, amp), _range(m, v.outputs['Distance'], .24, .08, 0, 1))
        o = _math(m, 'MULTIPLY', o, _range(m, vd, f0, f1, 1, 0))
        if near: o = _math(m, 'MULTIPLY', o, _range(m, vd, near * .8, near * 2., 0, 1))
        tot = _math(m, 'ADD', tot, o)
    return tot

def snow_roof():
    """thick snow on roofs and ledges: soft lumps, melt dimples, sparkle"""
    m = M('t_snow'); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.6); p.inputs['Subsurface Weight'].default_value = .22; p.inputs['Subsurface Radius'].default_value = (.10, .13, .18); p.inputs['Subsurface Scale'].default_value = .25; p.inputs['Specular IOR Level'].default_value = .35
    ge = m.n('ShaderNodeNewGeometry'); pos = ge.outputs['Position']; L = m.t.links
    a = m.n('ShaderNodeTexNoise', Scale=2.6, Detail=4.0, Roughness=.55); L.new(pos, a.inputs['Vector']); r = m.ramp([(.3, srgb('#d8e3f8')), (.65, srgb('#f8faff'))], a); m.l(r, 'Color', p, 'Base Color')
    f = m.n('ShaderNodeTexNoise', Scale=13.0, Detail=6.0, Roughness=.68); L.new(pos, f.inputs['Vector'])
    b1 = m.n('ShaderNodeBump', Strength=.7, Distance=.10); m.l(a, 'Fac', b1, 'Height'); b2 = m.n('ShaderNodeBump', Strength=.55, Distance=.03); m.l(f, 'Fac', b2, 'Height'); m.l(b1, 'Normal', b2, 'Normal'); m.l(b2, 'Normal', p, 'Normal')
    e = m.n('ShaderNodeEmission'); e.inputs['Color'].default_value = (.75, .86, 1, 1); L.new(_math(m, 'MULTIPLY', _sparkle(m, ge, pos), .35), e.inputs['Strength']); x = m.n('ShaderNodeAddShader'); L.new(p.outputs[0], x.inputs[0]); L.new(e.outputs[0], x.inputs[1]); m.surf(x); return m.mat

def snow_terrain():
    m = M('town_ground'); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.62); p.inputs['Subsurface Weight'].default_value = .22
    p.inputs['Subsurface Radius'].default_value = (.10, .13, .18); p.inputs['Subsurface Scale'].default_value = .25; p.inputs['Specular IOR Level'].default_value = .35
    ge = m.n('ShaderNodeNewGeometry'); pos = ge.outputs['Position']; L = m.t.links
    pa = m.n('ShaderNodeAttribute', dict(attribute_name='path')); gl = m.n('ShaderNodeAttribute', dict(attribute_name='glow'))
    cd = m.n('ShaderNodeCameraData')
    # colour: clean snow, bluish hollows, trodden path
    n1 = m.n('ShaderNodeTexNoise', Scale=.55, Detail=6.0, Roughness=.6); L.new(pos, n1.inputs['Vector'])
    r1 = m.ramp([(.3, srgb('#dfe8fa')), (.7, srgb('#f6f8ff'))], n1)
    n2 = m.n('ShaderNodeTexNoise', Scale=7.0, Detail=6.0, Roughness=.7); L.new(pos, n2.inputs['Vector'])
    r2 = m.ramp([(.35, srgb('#a9a6b4')), (.65, srgb('#dcdce8'))], n2)
    L.new(_mix(m, pa.outputs['Fac'], r1.outputs[0], r2.outputs[0]), p.inputs['Base Color'])
    # relief: wind ripples (stretched), soft lumps, footsteps on the paths, grain near the lens
    mp = m.n('ShaderNodeMapping'); mp.inputs['Rotation'].default_value = (0, 0, .5); mp.inputs['Scale'].default_value = (.55, 2.6, 1); L.new(pos, mp.inputs['Vector'])
    wv = m.n('ShaderNodeTexNoise', Scale=1.5, Detail=4.0, Distortion=.8); L.new(mp.outputs[0], wv.inputs['Vector'])
    b0 = m.n('ShaderNodeBump', Strength=.55, Distance=.10); L.new(wv.outputs[0], b0.inputs['Height'])
    b1 = m.n('ShaderNodeBump', Strength=.30, Distance=.05); L.new(n2.outputs[0], b1.inputs['Height']); L.new(b0.outputs[0], b1.inputs['Normal'])
    vo = m.n('ShaderNodeTexVoronoi', dict(feature='SMOOTH_F1'), Scale=4.2, Smoothness=.6); L.new(pos, vo.inputs['Vector'])
    b2 = m.n('ShaderNodeBump', Distance=.10); L.new(vo.outputs['Distance'], b2.inputs['Height']); L.new(_math(m, 'MULTIPLY', pa.outputs['Fac'], .9), b2.inputs['Strength']); L.new(b1.outputs[0], b2.inputs['Normal'])
    gr = m.n('ShaderNodeTexNoise', Scale=75.0, Detail=3.0); L.new(pos, gr.inputs['Vector'])
    b3 = m.n('ShaderNodeBump', Strength=.35, Distance=.008); L.new(gr.outputs[0], b3.inputs['Height']); L.new(b2.outputs[0], b3.inputs['Normal'])
    L.new(b3.outputs[0], p.inputs['Normal'])
    tot = _sparkle(m, ge, pos)
    es = m.n('ShaderNodeEmission'); es.inputs['Color'].default_value = (.75, .86, 1, 1); L.new(_math(m, 'MULTIPLY', tot, .35), es.inputs['Strength'])
    # light that falls out of windows and lanterns, baked on the vertices
    eg = m.n('ShaderNodeEmission'); rg = m.ramp([(0, (1, .33, .05, 1)), (.55, (1, .42, .09, 1)), (1, (1, .55, .19, 1))]); L.new(gl.outputs['Fac'], rg.inputs[0]); L.new(rg.outputs[0], eg.inputs['Color'])
    mod = m.ramp([(.3, (.72, .72, .72, 1)), (.7, (1.1, 1.1, 1.1, 1))], n2); L.new(_math(m, 'MULTIPLY', gl.outputs['Fac'], mod.outputs[0]), eg.inputs['Strength'])
    a1 = m.n('ShaderNodeAddShader'); a2 = m.n('ShaderNodeAddShader'); L.new(p.outputs[0], a1.inputs[0]); L.new(es.outputs[0], a1.inputs[1]); L.new(a1.outputs[0], a2.inputs[0]); L.new(eg.outputs[0], a2.inputs[1])
    m.surf(a2); return _haze(m.mat)

def _needle(name, a, b):
    m = M(name); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.75); oi = m.n('ShaderNodeObjectInfo'); tc = m.n('ShaderNodeTexCoord')
    mp = m.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1, 1, .5); m.l(tc, 'Object', mp, 'Vector')
    n = m.n('ShaderNodeTexNoise', Scale=11.0, Detail=5.0, Roughness=.7); m.l(mp, 'Vector', n, 'Vector')
    k = _math(m, 'ADD', _math(m, 'MULTIPLY', oi.outputs['Random'], .45), _math(m, 'SUBTRACT', n.outputs[0], .22)); r = m.ramp([(.12, tuple(x * .5 for x in srgb(a)[:3]) + (1,)), (.42, srgb(a)), (.8, srgb(b))]); m.t.links.new(k, r.inputs[0]); m.l(r, 'Color', p, 'Base Color')
    b_ = m.n('ShaderNodeBump', Strength=.9, Distance=.05); m.l(n, 'Fac', b_, 'Height'); m.l(b_, 'Normal', p, 'Normal'); m.surf(p); return m.mat

def materials():
    MAT.clear(); S = srgb
    # plaster: colour from the object, brushed variation
    m = M('t_plaster'); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.8); oi = m.n('ShaderNodeObjectInfo'); tc = m.n('ShaderNodeTexCoord')
    n = m.n('ShaderNodeTexNoise', Scale=2.6, Detail=7.0, Roughness=.65); m.l(tc, 'Object', n, 'Vector'); r = m.ramp([(.28, (.62, .60, .62, 1)), (.72, (1.12, 1.10, 1.06, 1))], n)
    m.t.links.new(_mix(m, 1., oi.outputs['Color'], r.outputs[0], 'MULTIPLY'), p.inputs['Base Color'])
    b = m.n('ShaderNodeBump', Strength=.4, Distance=.03); n3 = m.n('ShaderNodeTexNoise', Scale=16.0, Detail=5.0); m.l(tc, 'Object', n3, 'Vector'); m.l(n3, 'Fac', b, 'Height'); m.l(b, 'Normal', p, 'Normal'); m.surf(p); MAT['plaster'] = m.mat
    def vari(name, stops, rough=.75, ns=5., bump=.4, island=.35):
        """colour chosen per object + noise + a shade per plank or stone"""
        m = M('t_' + name); p = m.n('ShaderNodeBsdfPrincipled', Roughness=rough); oi = m.n('ShaderNodeObjectInfo'); ge = m.n('ShaderNodeNewGeometry'); tc = m.n('ShaderNodeTexCoord')
        r = m.ramp(stops, oi, 'Random', 'CONSTANT' if len(stops) > 2 else 'LINEAR')
        n = m.n('ShaderNodeTexNoise', Scale=float(ns), Detail=6.0, Roughness=.65); m.l(tc, 'Object', n, 'Vector')
        k = _math(m, 'ADD', _math(m, 'MULTIPLY', ge.outputs['Random Per Island'], island), _math(m, 'ADD', n.outputs[0], .52 - island / 2))
        cc = m.n('ShaderNodeCombineColor'); [m.t.links.new(k, cc.inputs[i]) for i in range(3)]
        m.t.links.new(_mix(m, 1., r.outputs[0], cc.outputs[0], 'MULTIPLY'), p.inputs['Base Color'])
        b = m.n('ShaderNodeBump', Strength=bump, Distance=.02); m.l(n, 'Fac', b, 'Height'); m.l(b, 'Normal', p, 'Normal'); m.surf(p); MAT[name] = m.mat
    vari('wood', [(0, S('#6b4630')), (.35, S('#54382b')), (.7, S('#7d5638'))], ns=9)
    vari('stone', [(0, S('#8b8794')), (.5, S('#9a8d86'))], ns=7, island=.5)
    vari('roof', [(0, S('#8a4a3c')), (.3, S('#5a5f78')), (.6, S('#74533f')), (.8, S('#4f6a6c'))], ns=6, island=.6)
    vari('door', [(0, S('#2f6a66')), (.25, S('#8e3a35')), (.5, S('#3c5a86')), (.75, S('#7c4d2a'))], rough=.5)
    vari('trim', [(0, S('#efe4cf')), (.6, S('#e3d3b6'))], ns=5, island=.12)
    vari('shut', [(0, S('#3f7470')), (.2, S('#a4493f')), (.4, S('#46648f')), (.6, S('#5d7d50')), (.8, S('#8a5a78'))], island=.2)
    vari('straw', [(0, S('#d8b57c')), (1, S('#b98f5c'))], ns=9, island=.4)
    vari('green', [(0, S('#1f5a41')), (1, S('#2f6d4a'))], ns=8, bump=.6)
    MAT['red'] = K.pbr('t_red', '#b8352e', .5); MAT['gold'] = K.pbr('t_gold', '#d9a441', .3, metal=1); MAT['iron'] = K.pbr('t_iron', '#2d3340', .45, metal=.6)
    MAT['snow'] = snow_roof()
    MAT['ice'] = K.pbr('t_icicle', '#cfe6ff', .12, coat=.5, spec=.8, sss=.3)
    # striped awning
    m = M('t_stripe'); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.7); u = m.n('ShaderNodeUVMap'); s = m.n('ShaderNodeSeparateXYZ'); m.l(u, 'UV', s, 'Vector'); oi = m.n('ShaderNodeObjectInfo')
    f = _math(m, 'GREATER_THAN', _math(m, 'FRACT', _math(m, 'MULTIPLY', s.outputs[0], 5.0)), .5); r = m.ramp([(0, S('#b3423b')), (.4, S('#2f7568')), (.7, S('#c98a3c'))], oi, 'Random', 'CONSTANT')
    m.t.links.new(_mix(m, f, r.outputs[0], S('#f3e8d6')), p.inputs['Base Color']); m.surf(p); MAT['stripe'] = m.mat
    # windows: curtains, a brighter heart, every pane its own mood, a few sleep
    m = M('t_window'); L = m.t.links; u = m.n('ShaderNodeUVMap'); s = m.n('ShaderNodeSeparateXYZ'); m.l(u, 'UV', s, 'Vector'); ge = m.n('ShaderNodeNewGeometry'); oi = m.n('ShaderNodeObjectInfo')
    rnd = _math(m, 'FRACT', _math(m, 'ADD', ge.outputs['Random Per Island'], _math(m, 'MULTIPLY', oi.outputs['Random'], 7.3)))
    ax = _math(m, 'ABSOLUTE', _math(m, 'SUBTRACT', s.outputs[0], .5)); wob = _math(m, 'MULTIPLY', _math(m, 'POWER', s.outputs[1], 2.0), .10)
    cur = _range(m, _math(m, 'ADD', ax, wob), .26, .32, 0, 1)
    fold = _math(m, 'ADD', _math(m, 'MULTIPLY', _math(m, 'SINE', _math(m, 'MULTIPLY', s.outputs[0], 75.)), .14), .5)
    heart = _math(m, 'SUBTRACT', 1.25, _math(m, 'MULTIPLY', _math(m, 'ABSOLUTE', _math(m, 'SUBTRACT', s.outputs[1], .42)), 1.1))
    st = m.n('ShaderNodeMix'); L.new(cur, st.inputs[0]); L.new(heart, st.inputs[2]); L.new(fold, st.inputs[3])
    hue = m.ramp([(0, (1, .27, .035, 1)), (.5, (1, .36, .06, 1)), (1, (1, .46, .11, 1))]); L.new(rnd, hue.inputs[0])
    lvl = m.ramp([(0, (.05, .05, .05, 1)), (.08, (.42, .42, .42, 1)), (.35, (.8, .8, .8, 1)), (.75, (1.1, 1.1, 1.1, 1))], interp='CONSTANT'); L.new(rnd, lvl.inputs[0])
    e = m.n('ShaderNodeEmission'); L.new(hue.outputs[0], e.inputs['Color']); L.new(_math(m, 'MULTIPLY', _math(m, 'MULTIPLY', st.outputs[0], lvl.outputs[0]), 3.0), e.inputs['Strength'])
    g = m.n('ShaderNodeBsdfPrincipled', Roughness=.12); g.inputs['Base Color'].default_value = S('#33456b'); a = m.n('ShaderNodeAddShader'); L.new(e.outputs[0], a.inputs[0]); L.new(g.outputs[0], a.inputs[1]); m.surf(a); MAT['window'] = m.mat
    # bulbs of the garlands: colour per bulb
    m = M('t_bulb'); ge = m.n('ShaderNodeNewGeometry'); r = m.ramp([(0, (1, .42, .08, 1)), (.5, (1, .56, .18, 1)), (.68, (1, .09, .05, 1)), (.8, (.10, .55, 1, 1)), (.9, (.12, 1, .34, 1))], ge, 'Random Per Island', 'CONSTANT')
    e = m.n('ShaderNodeEmission', Strength=5.0); m.l(r, 'Color', e, 'Color'); m.surf(e); MAT['bulb'] = m.mat
    MAT['lamp'] = K.emit_mat('t_lamp', '#ffa03c', 7); MAT['clock'] = K.emit_mat('t_clock', '#ffdba8', 2.6)
    # lantern glass: a hot flame in amber glass
    m = M('t_flame'); tc = m.n('ShaderNodeTexCoord'); mp = m.n('ShaderNodeMapping'); mp.inputs['Location'].default_value = (0, 0, -1.235); m.l(tc, 'Object', mp, 'Vector'); ln = m.n('ShaderNodeVectorMath', dict(operation='LENGTH')); m.t.links.new(mp.outputs[0], ln.inputs[0])
    r = m.ramp([(0, (1, .60, .20, 1)), (.45, (1, .42, .09, 1)), (1, (1, .25, .03, 1))]); d_ = _range(m, ln.outputs['Value'], .055, .125, 0, 1, True); m.t.links.new(d_, r.inputs[0]); e = m.n('ShaderNodeEmission'); m.l(r, 'Color', e, 'Color'); m.t.links.new(_range(m, d_, 0, 1, 3.4, 1.5), e.inputs['Strength']); m.surf(e); MAT['flame'] = m.mat
    MAT['needle'] = _needle('t_needle', '#1f5650', '#3d7a5c'); MAT['bark'] = K.pbr('t_bark', '#4a342b', .9)
    # ice: clear dark patches, drifted snow, white cracks
    m = M('t_river'); L = m.t.links; p = m.n('ShaderNodeBsdfPrincipled'); p.inputs['Specular IOR Level'].default_value = .9; ge = m.n('ShaderNodeNewGeometry')
    n = m.n('ShaderNodeTexNoise', Scale=.55, Detail=5.0, Roughness=.55, Distortion=.15); m.l(ge, 'Position', n, 'Vector'); r = m.ramp([(.34, S('#4a7096')), (.48, S('#86a9c6')), (.58, S('#e6effb'))], n)
    rr = m.ramp([(.42, (.10, .10, .10, 1)), (.66, (.6, .6, .6, 1))], n); m.l(rr, 'Color', p, 'Roughness')
    v = m.n('ShaderNodeTexVoronoi', dict(feature='DISTANCE_TO_EDGE'), Scale=.42); nw = m.n('ShaderNodeTexNoise', Scale=1.4, Detail=3.0); m.l(ge, 'Position', nw, 'Vector'); vm = m.n('ShaderNodeVectorMath', dict(operation='ADD')); L.new(ge.outputs['Position'], vm.inputs[0]); L.new(nw.outputs['Color'], vm.inputs[1]); L.new(vm.outputs[0], v.inputs['Vector'])
    ck = m.ramp([(0, (1, 1, 1, 1)), (.008, (0, 0, 0, 1))], v, 'Distance'); L.new(_mix(m, _math(m, 'MULTIPLY', ck.outputs[0], .35), r.outputs[0], S('#f2f8ff')), p.inputs['Base Color'])
    m.surf(p); MAT['river'] = m.mat
    for k, mt in MAT.items():
        if k not in ('lamp', 'bulb', 'flame'): _haze(mt)
        else: mt.cycles.emission_sampling = 'NONE'

# =====================================================================  MESH BUILDER
def _box_template():
    C = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]; idx = {c: i for i, c in enumerate(C)}; F = []
    for a in range(3):
        o = [i for i in range(3) if i != a]
        for s in (-1, 1):
            q = []
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                c = [0, 0, 0]; c[a] = s; c[o[0]] = u; c[o[1]] = v; q.append(idx[tuple(c)] * 3 + a)
            F.append(q)
        for u in (-1, 1):
            for v in (-1, 1):
                c0 = [0, 0, 0]; c0[a] = -1; c0[o[0]] = u; c0[o[1]] = v; c1 = list(c0); c1[a] = 1; i0, i1 = idx[tuple(c0)], idx[tuple(c1)]
                F.append([i0 * 3 + o[0], i1 * 3 + o[0], i1 * 3 + o[1], i0 * 3 + o[1]])
    F += [[i * 3, i * 3 + 1, i * 3 + 2] for i in range(8)]
    S = np.array([C[i // 3] for i in range(24)], float); I = np.ones((24, 3)); I[np.arange(24), np.arange(24) % 3] = 0
    V = S * (1 - .2 * I); out = []
    for f in F:
        p = V[f]; n = np.cross(p[1] - p[0], p[2] - p[0]); out.append(f if n @ p.mean(0) > 0 else f[::-1])
    return S, I, out
_BS, _BI, _BF = _box_template()

class B:
    """collects one joined mesh; T = current transform; lights = where light leaves the house (x,y,z,nx,ny,amp)"""
    def __init__(s, seed=0): s.V = []; s.n = 0; s.F = []; s.m = []; s.sm = []; s.uv = {}; s.T = [Matrix.Identity(4)]; s.lights = []; s.smoke = None; s.r = np.random.default_rng(seed)
    def push(s, x=0, y=0, z=0, rz=0, rx=0, ry=0): s.T.append(s.T[-1] @ Matrix.Translation((x, y, z)) @ Matrix.Rotation(rz, 4, 'Z') @ Matrix.Rotation(ry, 4, 'Y') @ Matrix.Rotation(rx, 4, 'X')); return s
    def pop(s): s.T.pop()
    def add(s, mat, V, F, smooth=False, uv=None):
        A = np.array(s.T[-1]); V = np.asarray(V, float); W = V @ A[:3, :3].T + A[:3, 3]; k = SLOT.index(mat)
        for f in F:
            if uv is not None: s.uv[len(s.F)] = [uv[i] for i in f]
            s.F.append([int(i) + s.n for i in f]); s.m.append(k); s.sm.append(smooth)
        s.V.append(W); s.n += len(V)
    def box(s, mat, c, d, ch=.015, rz=0, rx=0, ry=0):
        h = np.array(d, float) / 2; ch = min(ch, h.min() * .8); V = _BS * h - _BS * _BI * ch
        if rz or rx or ry: V = V @ np.array((Matrix.Rotation(rz, 3, 'Z') @ Matrix.Rotation(ry, 3, 'Y') @ Matrix.Rotation(rx, 3, 'X'))).T
        s.add(mat, V + np.array(c, float), _BF)
    def beam(s, mat, a, b, w=.08, t=.05, y=-.02):
        """timber in the wall plane from (u,z) to (u,z)"""
        a, b = np.array(a, float), np.array(b, float); d = b - a; L = math.hypot(*d); c = (a + b) / 2
        s.box(mat, (c[0], y, c[1]), (L, t, w), .012, ry=-math.atan2(d[1], d[0]))
    def grid(s, mat, P, smooth=True, closeu=False, uv=None):
        nu, nv = P.shape[:2]; F = []
        for i in range(nu - (0 if closeu else 1)):
            j = (i + 1) % nu
            for k in range(nv - 1): F.append([i * nv + k, j * nv + k, j * nv + k + 1, i * nv + k + 1])
        s.add(mat, P.reshape(-1, 3), F, smooth, uv)
    def pillow(s, c, d, rz=0, pw=.55, n=(16, 5), mat='snow'):
        """rounded heap of snow with footprint d[0] x d[1], height d[2]"""
        a = np.linspace(0, TAU, n[0], endpoint=False); f = np.linspace(-.25, math.pi / 2, n[1] + 1)
        sg = lambda x, p: np.sign(x) * np.abs(x) ** p
        A, Fi = np.meshgrid(a, f, indexing='ij'); q = np.clip(np.cos(Fi), 0, 1) ** pw; j = 1 + .07 * np.sin(A * 3 + s.r.uniform(0, 6)) + .04 * np.sin(A * 5 + s.r.uniform(0, 6))
        P = np.stack([sg(np.cos(A), .55) * q * d[0] / 2 * j, sg(np.sin(A), .55) * q * d[1] / 2 * j, np.sin(Fi) * d[2]], -1)
        if rz: P = P @ np.array(Matrix.Rotation(rz, 3, 'Z')).T
        s.grid(mat, P + np.array(c, float), True, True)
    def cyl(s, mat, c, r0, r1, h, seg=14, smooth=True, cap=True):
        a = np.linspace(0, TAU, seg, endpoint=False); P = np.stack([np.stack([np.cos(a) * r + c[0], np.sin(a) * r + c[1], np.full(seg, z + c[2])], -1) for r, z in ((r0, 0), (r1, h))], 1)
        s.grid(mat, P, smooth, True)
        if cap: s.add(mat, P[:, 1], [list(range(seg))]); s.add(mat, P[:, 0], [list(range(seg))[::-1]])
    def ball(s, mat, c, r, n=(8, 5), sc=(1, 1, 1)):
        a = np.linspace(0, TAU, n[0], endpoint=False); f = np.linspace(-math.pi / 2, math.pi / 2, n[1]); A, Fi = np.meshgrid(a, f, indexing='ij')
        s.grid(mat, np.stack([np.cos(A) * np.cos(Fi) * r * sc[0], np.sin(A) * np.cos(Fi) * r * sc[1], np.sin(Fi) * r * sc[2]], -1) + np.array(c, float), True, True)
    def ring(s, mat, c, R, r, n=(18, 6)):
        """torus in the xz plane"""
        a = np.linspace(0, TAU, n[0] + 1); f = np.linspace(0, TAU, n[1], endpoint=False); Fi, A = np.meshgrid(f, a, indexing='ij'); q = R + r * np.cos(Fi)
        s.grid(mat, np.stack([q * np.cos(A), r * np.sin(Fi), q * np.sin(A)], -1) + np.array(c, float), True, True)
    def obj(s, name, c, warp=0., seed=0):
        V = np.vstack(s.V)
        if warp:
            r = np.random.default_rng(seed); a = r.uniform(-1, 1, 6); z = V[:, 2].copy()
            V[:, 0] += warp * (a[0] * z * .55 + .5 * np.sin(z * 1.5 + a[1] * 3) * np.minimum(z, 1)); V[:, 1] += warp * (a[2] * z * .3 + .35 * np.sin(z * 1.7 + a[3] * 3) * np.minimum(z, 1))
            V[:, 2] += warp * .55 * np.sin(V[:, 0] * 1.4 + a[4] * 3) * np.minimum(z, 2) / 2
        me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], s.F)
        me.polygons.foreach_set('material_index', s.m); me.polygons.foreach_set('use_smooth', s.sm)
        for k in SLOT: me.materials.append(MAT[k])
        u = me.uv_layers.new(name='UVMap')
        if s.uv:
            d = np.zeros((len(me.loops), 2)); ls = np.empty(len(me.polygons), int); me.polygons.foreach_get('loop_start', ls)
            for f, q in s.uv.items(): d[ls[f]:ls[f] + len(q)] = q
            u.data.foreach_set('uv', d.ravel())
        me.update(); o = bpy.data.objects.new(name, me)
        if c is not None: c.objects.link(o)
        return o

# ---------- parts of a house, local frame of a wall: x to the right, z up, -y to the street
def side(b, s, w, d):
    b.push(*{'F': (0, -d / 2, 0, 0), 'B': (0, d / 2, 0, math.pi), 'L': (-w / 2, 0, 0, -math.pi / 2), 'R': (w / 2, 0, 0, math.pi / 2)}[s])

def outline(w, h, arch):
    if not arch: return np.array([(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)])
    if arch == 'round': a = np.linspace(-math.pi / 2, TAU - math.pi / 2, 20, endpoint=False); return np.stack([np.cos(a) * w / 2, h / 2 + np.sin(a) * h / 2], -1)
    a = np.linspace(0, math.pi, 9); hh = h - w / 2
    return np.vstack([[(-w / 2, 0), (w / 2, 0)], np.stack([np.cos(a) * w / 2, hh + np.sin(a) * w / 2], -1)])

def window(b, u, z, w=.42, h=.55, arch=None, shut=True, sill=True, bars=(1, 1), amp=1., box=False):
    b.push(u, 0, z); O = outline(w, h, arch); n = len(O); c = np.array([0, h / 2])
    b.add('window', [(p[0], -.012, p[1]) for p in O], [list(range(n))], uv=[((p[0] + w / 2) / w, p[1] / h) for p in O])
    g = .055; Q = (O - c) * np.array([(w + 2 * g) / w, (h + 2 * g) / h]) + c; t = -.055
    V = [(p[0], y, p[1]) for P, y in ((O, 0), (O, t), (Q, t), (Q, 0)) for p in P]; F = []
    for i in range(n):
        j = (i + 1) % n
        for k in range(3): F.append([k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i])
    b.add('trim', V, F)
    for i in range(bars[0]): b.box('trim', (w * ((i + 1) / (bars[0] + 1) - .5), -.022, h * .5), (.022, .022, h * .98), .004)
    for i in range(bars[1]): b.box('trim', (0, -.022, h * ((i + 1) / (bars[1] + 1)) * (.86 if arch == 'arch' else 1)), (w * .98, .022, .022), .004)
    if sill:
        b.box('trim', (0, -.07, -.075), (w + .2, .15, .05), .01); b.pillow((0, -.075, -.052), (w + .2, .16, .075), n=(12, 4))
    if not sill and arch != 'round': b.pillow((0, -.03, h + g), (w + .12, .09, .05), n=(12, 4))
    if shut and arch != 'round':
        for s in (-1, 1):
            x = s * (w / 2 + g + .115); b.box('shut', (x, -.028, h / 2), (.20, .035, h + .06), .008)
            for q in np.linspace(.12, .88, 5): b.box('shut', (x, -.049, h * q), (.15, .014, h * .10), .004)
            b.pillow((x, -.035, h + .03), (.21, .06, .035), n=(8, 3))
    if box:
        b.box('wood', (0, -.13, -.12), (w + .08, .14, .12), .01); b.pillow((0, -.13, -.07), (w + .08, .16, .09), n=(12, 4))
        for q in (-.3, .05, .33): b.ball('green', (q * w, -.17, -.02), .06, (6, 4))
    A = b.T[-1]; p = A @ Vector((0, 0, h / 2)); nn = A.to_3x3() @ Vector((0, -1, 0)); b.lights.append((p.x, p.y, p.z, nn.x, nn.y, amp * w * h / .23)); b.pop()

def door(b, u, z=.12, w=.46, h=.86, wreath=True, roof=True, lamp=True, steps=2):
    b.push(u, 0, z); O = outline(w, h, 'arch'); n = len(O); c = np.array([0, h / 2])
    b.add('door', [(p[0], -.015, p[1]) for p in O], [list(range(n))])
    for i in range(4): b.box('door', (w * (i / 4 - .375), -.022, h * .42), (w * .23, .02, h * .80), .006)
    b.box('window', (0, -.034, h * .78), (.15, .008, .13), .002); b.ball('gold', (w * .34, -.05, h * .45), .025, (6, 4))
    g = .07; Q = (O - c) * np.array([(w + 2 * g) / w, (h + 2 * g) / h]) + c; Q[:2, 1] = 0; t = -.06
    V = [(p[0], y, p[1]) for P, y in ((O, 0), (O, t), (Q, t), (Q, 0)) for p in P]; F = [[k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i] for i in range(1, n) for k in range(3)]
    b.add('trim', V, F)
    if wreath:
        b.ring('green', (0, -.055, h * .60), .10, .034, (16, 6)); b.box('red', (0, -.09, h * .60 - .10), (.09, .03, .045), .008)
        for a in np.arange(0, TAU, 1.05): b.ball('red', (.1 * math.cos(a), -.088, h * .6 + .1 * math.sin(a)), .014, (5, 4))
    for i in range(steps):
        b.box('stone', (0, -.12 - .16 * i, -z / 2 * (i + 1) / steps - .02), (w + .34 + .14 * i, .24, z * (1 - i / steps) + .02), .015)
    for s in (-1, 1): b.pillow((s * (w / 2 + .15), -.18, -.02), (.18, .34, .09), n=(10, 4))
    if roof:
        for s in (-1, 1): b.box('wood', (s * (w / 2 + .1), -.13, h + .06), (.045, .26, .045), .008); b.box('wood', (s * (w / 2 + .1), -.09, h - .05), (.04, .04, .22), .006)
        gable(b, [(-w / 2 - .2, h + .06), (0, h + .33), (w / 2 + .2, h + .06)], -.40, .03, th=.035, snow=.10, tiles=False)
    if lamp:
        x = w / 2 + .26; b.box('iron', (x, -.07, h * .82), (.02, .12, .02), .004); b.box('lamp', (x, -.13, h * .74), (.06, .06, .09), .012); b.pillow((x, -.13, h * .74 + .045), (.09, .09, .04), n=(8, 3))
        A = b.T[-1]; p = A @ Vector((x, -.13, h * .7)); nn = A.to_3x3() @ Vector((0, -1, 0)); b.lights.append((p.x, p.y, p.z, nn.x * .5, nn.y * .5, 1.5))
    b.pop()

def _e(q, p=5.): return np.clip(1 - np.abs(q) ** p, 0, 1) ** .5

def snowsheet(b, prof, y0, y1, th, ext=.06, sm=2, cut=.0, wander=0.):
    """rounded blanket of snow over a roof line [(x,z)..] from y0 to y1"""
    P = np.array(prof, float); d = P[1] - P[0]; P[0] -= d / np.linalg.norm(d) * (ext - cut); d = P[-1] - P[-2]; P[-1] += d / np.linalg.norm(d) * (ext - cut)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); n = max(16, int(s[-1] / .13)); q = np.sin(np.linspace(-1, 1, n) * math.pi / 2); q = .55 * q + .45 * np.linspace(-1, 1, n)
    m = max(9, int((y1 - y0) / .13)); v = np.linspace(-1, 1, m); v = .5 * np.sin(v * math.pi / 2) + .5 * v; Y = (y0 + y1) / 2 + v * (y1 - y0) / 2; o = b.r.uniform(0, 50); W = s[-1]
    lo = wander * np.clip(noise(Y * 1.1 + o, Y * 0, 61) * 1.6 - .25, 0, 1); hi = wander * np.clip(noise(Y * 1.1 + o, Y * 0 + 9, 62) * 1.6 - .25, 0, 1)
    U = lo[None] + ((q + 1) / 2)[:, None] * (W - lo - hi)[None]; X = np.interp(U, s, P[:, 0]); Z = np.interp(U, s, P[:, 1])
    for _ in range(sm):   # soft ridge
        X[1:-1] = (X[:-2] + 2 * X[1:-1] + X[2:]) / 4; Z[1:-1] = np.maximum(Z[1:-1], (Z[:-2] + 2 * Z[1:-1] + Z[2:]) / 4)
    tx, tz = np.gradient(X, axis=0), np.gradient(Z, axis=0); L = np.hypot(tx, tz); nx, nz = -tz / L, tx / L
    Q, Vv = np.meshgrid(q, v, indexing='ij'); YY = np.repeat(Y[None], n, 0)
    ed = _e(Q) * _e(Vv, 7); t = th * ed * (1 + .34 * noise(U * 1.7 + o, YY * 1.7, 31) + .16 * noise(U * 4 + o, YY * 4, 32)) - .03 * (1 - ed)
    sag = np.abs(Q) ** 14 * (.05 * noise(YY * 3 + o, U * 0 + 1, 33) - .03)      # lower edges sag and wave
    b.grid('snow', np.stack([X + nx * t, YY, Z + nz * t + sag], -1))

def gable(b, prof, y0, y1, th=.07, snow=.2, tiles=True, body=None, icicles=True, barge=True, cut=.05):
    """roof slab along y with the section prof (left eave ... right eave). body=(w, yb0, yb1) adds the walls under it down to z=0"""
    P = np.array(prof, float); n = len(P); lo = P.copy(); lo[:, 1] -= th
    V = [(p[0], y, p[1]) for y in (y0, y1) for q in (P, lo) for p in q]; F = []
    for i in range(n - 1): F += [[i, i + 1, 2 * n + i + 1, 2 * n + i], [n + i, 3 * n + i, 3 * n + i + 1, n + i + 1], [i, n + i, n + i + 1, i + 1], [2 * n + i, 2 * n + i + 1, 3 * n + i + 1, 3 * n + i]]
    F += [[0, 2 * n, 3 * n, n], [n - 1, 2 * n - 1, 4 * n - 1, 3 * n - 1]]; b.add('roof', V, F)
    if barge:
        for y in (y0 - .012, y1 + .012):
            for i in range(n - 1):
                a, c = P[i], P[i + 1]; b.beam('trim', (a[0], a[1] - th * .75), (c[0], c[1] - th * .75), th * 1.5, .035, y)
    for a, c in ((P[0], P[1]), (P[-1], P[-2])):       # rows of tiles that look out under the snow, icicles
        d = (c - a) / np.linalg.norm(c - a); ang = -math.atan2(d[1], d[0]); k = max(3, int((y1 - y0) / .13))
        if tiles:
            for row in range(4 if np.linalg.norm(c - a) > .7 else 2):
                for i in range(k + row % 2):
                    y = min(max(y0 + (i + .5 - .5 * (row % 2)) * (y1 - y0) / k, y0 + .04), y1 - .04); q = a + d * (.06 + .15 * row); b.box('roof', (q[0], y, q[1] + .014), (.20, (y1 - y0) / k * .92, .035), .012, ry=ang + .10 + b.r.uniform(-.06, .06))
        if icicles:
            for i in range(int((y1 - y0) * 3.2)):
                L = b.r.uniform(.06, .20); y = b.r.uniform(y0 + .05, y1 - .05); b.cyl('ice', (a[0] - d[0] * .01, y, a[1] - th - L), .002, .017, L + .03, 5, True, False)
    snowsheet(b, prof, y0 - .035, y1 + .035, snow, cut=cut, wander=.42 if tiles else 0.)
    if body:
        w, yb0, yb1 = body; xs = [-w / 2] + [p[0] for p in lo if abs(p[0]) < w / 2 - 1e-3] + [w / 2]; zs = np.interp(xs, lo[:, 0], lo[:, 1] + .01)
        S = [(-w / 2, 0)] + list(zip(xs, zs)) + [(w / 2, 0)]; k = len(S); V = [(x, y, z) for y in (yb0, yb1) for x, z in S]
        b.add('plaster', V, [list(range(k)), list(range(k, 2 * k))[::-1]] + [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)])

def chimney(b, x, y, z0, z1, w=.32, crook=.06):
    n = max(4, int((z1 - z0) / .13)); ox = 0; k = b.r.choice([-1, 1])
    for i in range(n):
        u = i / (n - 1); ox = k * crook * math.sin(u * 3.0) * 1.6; f = 1.0 if i < n - 1 else 1.28
        b.box('stone', (x + ox, y, z0 + (i + .5) * (z1 - z0) / n), (w * f * b.r.uniform(.95, 1.04), w * f * b.r.uniform(.95, 1.04), (z1 - z0) / n * 1.02), .025, rz=b.r.uniform(-.07, .07))
    b.cyl('roof', (x + ox, y, z1), .075, .06, .16, 10); b.pillow((x + ox, y, z1 - .01), (w * 1.35, w * 1.35, .13), n=(14, 5)); b.smoke = (x + ox, y, z1 + .2)

def plinth(b, w, d, h=.16):
    for s, L in (('F', w), ('B', w), ('L', d), ('R', d)):
        side(b, s, w, d); k = max(3, int(L / .3)); e = np.linspace(-L / 2 - .03, L / 2 + .03, k + 1)
        for i in range(k): b.box('stone', ((e[i] + e[i + 1]) / 2, -.005, h / 2), ((e[i + 1] - e[i]) * .97, .09, h * b.r.uniform(.85, 1.1)), .02)
        for i in range(max(3, int(L / .6))): b.pillow((b.r.uniform(-L / 2, L / 2), -.06, -.06), (b.r.uniform(.4, .9), .34, b.r.uniform(.12, .26)), n=(12, 5))
        b.pop()

def timbers(b, w, z0, z1, posts, diag=True, t=.075):
    b.beam('wood', (-w / 2, z0), (w / 2, z0), t); b.beam('wood', (-w / 2, z1), (w / 2, z1), t)
    for u in posts: b.beam('wood', (u, z0), (u, z1), t)
    if diag:
        for s in (-1, 1): b.beam('wood', (s * w / 2 * .97, z0 + .03), (s * (w / 2 * .97 - (z1 - z0) * .5), z1 - .03), t * .85, .045)

def dormer(b, x, y, z, w=.62, h=.5, depth=.95, rz=0):
    """little house on the roof, looks to local -y"""
    b.push(x, y, z, rz); gable(b, [(-w / 2 - .12, h - .06), (0, h + .30), (w / 2 + .12, h - .06)], -.12, depth, th=.045, snow=.13, tiles=False, body=(w, 0, depth), icicles=False)
    window(b, 0, .10, w * .58, h * .70, shut=False, amp=.35); b.pop()

def cone_roof(b, c, r, h, seg=14, snow=.09, mat='roof', bare=0.):
    b.cyl(mat, c, r, .012, h, seg, False); a = np.linspace(0, TAU, 36, endpoint=False); v = np.linspace(0, 1, 30); A, Vv = np.meshgrid(a, v, indexing='ij')
    t = snow * (.95 + (.45 + 2.2 * bare) * noise(np.cos(A) * 1.6 + c[0], np.sin(A) * 1.6 + Vv * (3 + 5 * bare), 41)); t = t + (snow * .6 - t) * _ss(Vv, .84, .95); t = np.clip(t, -.03, .2) * _e(1 - Vv, 9)
    R = r * (1 - Vv) + t + .012; b.grid('snow', np.stack([c[0] + np.cos(A) * R, c[1] + np.sin(A) * R, c[2] + h * Vv + t * .5], -1), True, True); b.ball('gold', (c[0], c[1], c[2] + h + .03), .05)

def garland(b, pts, every=.13, drop=.04):
    P = np.array(pts, float)
    for a, c in zip(P[:-1], P[1:]):
        k = max(2, int(np.linalg.norm(c - a) / every))
        for i in range(k): u = i / k; b.ball('bulb', a + (c - a) * u - np.array([0, 0, drop * math.sin(u * math.pi)]), .017, (5, 3))

def balcony(b, u, z, w, d=.42):
    b.box('wood', (u, -d / 2, z), (w, d, .06)); b.pillow((u, -d * .55, z + .02), (w * .95, d * .8, .07))
    for s in (-1, 1): b.box('wood', (u + s * (w / 2 - .06), -d / 2 * .8, z - .14), (.05, d * .7, .05), .01, rx=.6)
    k = int(w / .11)
    for i in range(k + 1): b.box('trim', (u - w / 2 + .03 + i * (w - .06) / k, -d + .03, z + .17), (.032, .032, .30), .006)
    for s in (-1, 1):
        for q in (.35, .7): b.box('trim', (u + s * (w / 2 - .03), -d * q, z + .17), (.032, .032, .30), .006)
        b.box('trim', (u + s * (w / 2 - .03), -d / 2, z + .33), (.05, d, .04), .008)
    b.box('trim', (u, -d + .03, z + .33), (w + .03, .06, .045), .008); b.pillow((u, -d + .03, z + .345), (w + .05, .10, .07), n=(16, 4)); garland(b, [(u - w / 2, -d - .01, z + .29), (u, -d - .01, z + .27), (u + w / 2, -d - .01, z + .29)])

def T_cottage(b):
    w, d, e, p = 2.3, 2.7, 1.45, 2.95; gable(b, [(-1.5, 1.12), (0, p), (1.5, 1.12)], -1.62, 1.55, snow=.22, body=(w, -d / 2, d / 2)); plinth(b, w, d)
    side(b, 'F', w, d); timbers(b, w, .2, e - .08, [-w / 2 + .04, -.18, w / 2 - .04]); b.beam('wood', (0, 2.12), (0, 2.8)); b.beam('wood', (-.6, 2.08), (.6, 2.08))
    door(b, -.62); window(b, .48, .55, .52, .56, box=True); window(b, 0, 1.55, .36, .42, 'round', False, False); garland(b, [(-1.4, -.3, 1.15), (0, -.3, 2.80), (1.4, -.3, 1.15)]); b.pop()
    for s in 'LR':
        side(b, s, w, d); window(b, -.6, .48, .42, .5); window(b, .6, .48, .42, .5); b.pop()
    side(b, 'B', w, d); window(b, 0, .5, .5, .55); window(b, 0, 1.6, .36, .4, shut=False); timbers(b, w, .2, e - .08, [-w / 2 + .04, w / 2 - .04]); b.pop()
    chimney(b, .62, .5, 1.6, 3.15)

def T_long(b):
    w, d = 3.5, 2.2; b.push(rz=math.pi / 2); gable(b, [(-1.42, 1.55), (0, 2.95), (1.42, 1.55)], -1.95, 1.95, snow=.23, body=(d, -w / 2, w / 2)); b.pop(); plinth(b, w, d)
    side(b, 'F', w, d); door(b, 0); [window(b, u, .55, .44, .58, box=True) for u in (-1.2, 1.2)]; b.beam('trim', (-w / 2, 1.42), (w / 2, 1.42), .06); b.pop()
    for x in (-1.1, 0, 1.1): dormer(b, x, -1.36, 1.78, .62, .5, 1.0)
    side(b, 'B', w, d); [window(b, u, .55, .42, .55) for u in (-1.1, 0, 1.1)]; b.pop()
    for s in 'LR': side(b, s, w, d); window(b, -.5, .5, .4, .52); window(b, .5, .5, .4, .52); window(b, 0, 1.75, .38, .46, 'arch', False); b.pop()
    chimney(b, -1.2, .35, 2.1, 3.4, .36); chimney(b, 1.3, .3, 2.2, 3.25, .28); garland(b, [(-1.9, -1.47, 1.45), (-.6, -1.47, 1.42), (.6, -1.47, 1.42), (1.9, -1.47, 1.45)])

def T_tall(b):
    w, d = 2.05, 2.3; gable(b, [(-1.32, 2.42), (0, 4.35), (1.32, 2.42)], -1.40, 1.32, snow=.21, body=(w, -d / 2, d / 2)); plinth(b, w, d)
    side(b, 'F', w, d); door(b, .45, roof=False); window(b, -.45, .55, .42, .55); [window(b, u, 1.72, .36, .62) for u in (-.5, .5)]; balcony(b, 0, 1.48, 1.75); window(b, 0, 2.75, .42, .58, 'arch', False)
    b.beam('trim', (-w / 2, 2.52), (w / 2, 2.52), .06); [b.beam('trim', (s * (w / 2 - .04), .1), (s * (w / 2 - .04), 2.55), .08) for s in (-1, 1)]; b.pop()
    for s in 'LR': side(b, s, w, d); [window(b, u, z, .36, .5) for u in (-.52, .52) for z in (.55, 1.65)]; b.pop()
    side(b, 'B', w, d); [window(b, u, z, .36, .5, shut=False) for u in (-.45, .45) for z in (.55, 1.65)]; window(b, 0, 2.8, .36, .46, shut=False); b.pop()
    chimney(b, -.55, .45, 2.9, 4.35, .3)

def T_ell(b):
    w, d = 3.2, 1.9; b.push(rz=math.pi / 2); gable(b, [(-1.25, 1.5), (0, 2.8), (1.25, 1.5)], -1.8, 1.8, snow=.22, body=(d, -w / 2, w / 2)); b.pop(); plinth(b, w, d)
    b.push(-.7, -.75); gable(b, [(-1.0, 1.55), (0, 3.15), (1.0, 1.55)], -1.0, .9, snow=.21, body=(1.5, -.8, .9)); plinth(b, 1.5, 1.6)
    b.push(0, -.8); timbers(b, 1.5, .2, 1.58, [-.7, .7], True); window(b, 0, .5, .62, .7, bars=(2, 1), box=True); window(b, 0, 1.8, .40, .55, 'arch', False); b.pop()
    side(b, 'L', 1.5, 1.6); window(b, 0, .5, .42, .55); b.pop(); b.pop()
    b.push(.75, -.95); door(b, -.1); window(b, .56, .62, .3, .5, shut=False); b.pop()
    side(b, 'R', w, d); window(b, 0, .5, .5, .55); window(b, 0, 1.7, .36, .44, shut=False); b.pop(); side(b, 'L', w, d); window(b, .35, .5, .42, .55); b.pop()
    side(b, 'B', w, d); [window(b, u, .5, .42, .55) for u in (-1, 0, 1)]; b.pop(); dormer(b, .9, -1.2, 1.74, .56, .46, .95); chimney(b, 1.1, .3, 2.0, 3.35)

def T_gambrel(b):
    w, d = 2.5, 2.6; gable(b, [(-1.55, 1.35), (-1.05, 2.45), (0, 3.15), (1.05, 2.45), (1.55, 1.35)], -1.52, 1.45, snow=.22, body=(w, -d / 2, d / 2)); plinth(b, w, d)
    side(b, 'F', w, d); door(b, .68)
    for a in (-1, 0, 1):   # bay window
        b.push(-.52 + a * .33, -.26 + abs(a) * .13, .1, a * .75); b.box('plaster', (0, .1, .2), (.40, .2, .42), .01); b.box('trim', (0, .1, 1.05), (.44, .24, .07), .01); b.box('trim', (0, .08, .42), (.42, .24, .05), .01); window(b, 0, .47, .30, .52, shut=False, sill=False, bars=(1, 1)); b.pop()
    b.pillow((-.52, -.12, 1.16), (1.05, .52, .22)); [window(b, u, 1.62, .4, .55) for u in (-.55, .55)]; window(b, 0, 2.42, .30, .32, 'round', False, False); b.beam('wood', (-1.2, 1.42), (1.2, 1.42), .08); b.pop()
    for s in 'LR': side(b, s, w, d); [window(b, u, .5, .4, .5) for u in (-.65, .65)]; b.pop()
    side(b, 'B', w, d); [window(b, u, z, .38, .5) for u in (-.55, .55) for z in (.5, 1.6)]; b.pop()
    dormer(b, 1.60, -.1, 1.62, .56, .46, .8, math.pi / 2); dormer(b, -1.60, -.1, 1.62, .56, .46, .8, -math.pi / 2); chimney(b, .3, .8, 2.7, 3.7)

def T_turret(b):
    w, d = 2.4, 2.4; b.push(rz=math.pi / 2); gable(b, [(-1.5, 1.75), (0, 3.25), (1.5, 1.75)], -1.5, 1.45, snow=.22, body=(d, -w / 2, w / 2)); b.pop(); plinth(b, w, d)
    x, y, r = 1.0, -1.05, .72; b.cyl('plaster', (x, y, 0), r, r * .98, 2.75, 20); b.cyl('stone', (x, y, 0), r + .05, r + .04, .2, 20); [b.cyl('trim', (x, y, z), r + .03, r + .03, .06, 20) for z in (1.42, 2.66)]
    cone_roof(b, (x, y, 2.74), r + .2, 1.75)
    for a in (-1.0, 0, 1.0, 2.0):
        for z in (.55, 1.72): b.push(x + math.sin(a) * r * .985, y - math.cos(a) * r * .985, 0, a); window(b, 0, z, .30, .55, 'arch', False, bars=(1, 1)); b.pop()
    side(b, 'F', w, d); door(b, -.30); window(b, -.88, .6, .30, .5, shut=False); b.pop(); dormer(b, -.5, -1.42, 1.98, .66, .5, 1.0)
    for s in 'LRB':
        side(b, s, w, d); [window(b, u, .55, .4, .52) for u in (-.55, .55)]
        if s != 'B': window(b, 0, 1.95, .4, .5, 'arch', False)
        b.pop()
    chimney(b, -.7, .5, 2.3, 3.7)

def T_shop(b):
    w, d = 2.6, 2.4; gable(b, [(-1.36, 2.3), (0, 3.55), (1.36, 2.3)], -1.05, 1.35, snow=.2, body=(w, -d / 2, d / 2), barge=False, icicles=False); plinth(b, w, d)
    side(b, 'F', w, d); hs = (1.34, 1.02, .70, .38, .16, 0)      # stepped gable in front
    for i in range(5):
        z0 = 2.2 + .33 * i; z = 2.55 + .33 * i if i < 4 else 3.78; hw = hs[i]; b.box('plaster', (0, .05, (z0 + z) / 2), (hw * 2, .2, z - z0 + .02), .02); wd = hw - hs[i + 1] if i < 4 else .34; cx = (hw + hs[i + 1]) / 2
        for s in ((-1, 1) if i < 4 else (0,)): b.box('trim', (s * cx, .05, z + .02), (wd, .25, .05), .01); b.pillow((s * cx, .05, z + .035), (wd + .04, .27, .13), n=(12, 5))
    window(b, -.42, .42, .98, .78, shut=False, bars=(3, 1)); door(b, .72, roof=False)
    X = np.linspace(-1.22, 1.22, 21); wv = .03 * np.cos(np.arange(21) * math.pi)
    A = np.stack([np.stack([X, np.full(21, y), z + (wv if k == 3 else 0 * wv)], -1) for k, (y, z) in enumerate(((0, 1.62), (-.25, 1.50), (-.5, 1.36), (-.51, 1.26)))], 1)
    b.grid('stripe', A, False, uv=[(i / 20, 0) for i in range(21) for _ in range(4)]); b.push(rz=math.pi / 2); snowsheet(b, [(-.42, 1.415), (-.22, 1.52), (.0, 1.625)], -1.20, 1.20, .10, ext=.0); b.pop()
    [window(b, u, 1.84, .32, .46, shut=False) for u in (-.78, 0, .78)]; window(b, 0, 2.75, .34, .42, 'arch', False)
    b.box('iron', (1.28, -.28, 1.98), (.03, .55, .03), .006); b.box('wood', (1.28, -.36, 1.76), (.05, .36, .28), .03); b.box('gold', (1.28, -.36, 1.76), (.06, .18, .12), .03); b.pillow((1.28, -.36, 1.90), (.08, .4, .06), n=(10, 4))
    b.pop(); garland(b, [(-1.25, -1.73, 1.24), (0, -1.73, 1.22), (1.25, -1.73, 1.24)], .11)
    for s in 'LR': side(b, s, w, d); [window(b, u, z, .38, .5) for u in (-.5, .5) for z in (.5, 1.55)]; b.pop()
    side(b, 'B', w, d); [window(b, u, z, .38, .5, shut=False) for u in (-.6, .6) for z in (.5, 1.55)]; b.pop(); chimney(b, .75, .5, 2.5, 3.8)

def T_jetty(b):
    w, d = 2.1, 2.3; b.box('stone', (0, 0, .62), (w, d, 1.24), .03); plinth(b, w, d, .2)
    for i in range(60):   # field stones on the ground floor
        s = 'FLRB'[i % 4]; side(b, s, w, d); L = w if s in 'FB' else d; b.box('stone', (b.r.uniform(-L / 2 + .1, L / 2 - .1), .01, b.r.uniform(.2, 1.12)), (b.r.uniform(.16, .30), .07, b.r.uniform(.09, .16)), .03); b.pop()
    side(b, 'F', w, d); door(b, -.42, roof=False); window(b, .48, .52, .46, .5, shut=False); b.pop()
    W, D = 2.55, 2.75; b.push(0, -.05, 1.24); gable(b, [(-1.62, .92), (0, 2.6), (1.62, .92)], -1.62, 1.5, snow=.22, body=(W, -D / 2, D / 2)); b.box('wood', (0, 0, .02), (W + .06, D + .06, .10), .02)
    for x in np.linspace(-1.15, 1.15, 6): b.box('wood', (x, -D / 2 - .03, -.08), (.09, .16, .12), .015)
    for s in 'FB':
        side(b, s, W, D); timbers(b, W, .1, 1.05, [-1.22, -.42, .42, 1.22]); [window(b, u, .32, .40, .52, shut=False) for u in (-.82, 0, .82)]; b.beam('wood', (-.75, 1.75), (.75, 1.75)); b.beam('wood', (0, 1.75), (0, 2.45)); window(b, 0, 1.2, .38, .42, shut=False, sill=False)
        for q in (-1, 1): b.beam('wood', (q * .95, 1.08), (q * .42, 1.72), .06)
        b.pop()
    for s in 'LR': side(b, s, W, D); timbers(b, D, .1, .85, [-1.3, -.42, .42, 1.3]); [window(b, u, .25, .36, .46, shut=False) for u in (-.86, .0, .86)]; b.pop()
    b.pop(); chimney(b, .7, .6, 2.6, 4.2, .34); garland(b, [(-1.27, -1.46, 1.22), (0, -1.46, 1.19), (1.27, -1.46, 1.22)])

def T_salt(b):
    w, d = 2.7, 2.6; gable(b, [(-1.75, .85), (.35, 3.05), (1.62, 1.75)], -1.52, 1.48, snow=.23, body=(w, -d / 2, d / 2)); plinth(b, w, d)
    side(b, 'F', w, d); door(b, .1); window(b, .85, .55, .42, .56, box=True); [window(b, u, 1.62, .38, .5) for u in (.05, .85)]; b.beam('trim', (-.85, 1.48), (1.33, 1.48), .06); window(b, -.55, .5, .34, .46, shut=False)
    for i in range(16): b.push(-1.22 + .11 * (i // 4), -.14, .1 + .13 * (i % 4), 0, math.pi / 2); b.cyl('wood', (0, 0, -.16), .06, .06, .34, 8); b.pop()
    b.pillow((-1.05, -.16, .56), (.62, .42, .13)); b.pop(); side(b, 'R', w, d); [window(b, u, .5, .4, .5) for u in (-.6, .6)]; b.pop()
    side(b, 'L', w, d); [window(b, u, .3, .4, .36, shut=False) for u in (-.6, .6)]; b.pop(); side(b, 'B', w, d); [window(b, u, .5, .42, .5) for u in (-.7, .5)]; window(b, -.35, 1.7, .4, .5); b.pop()
    chimney(b, -.35, .2, 2.0, 3.6, .38); dormer(b, -1.5, .1, 1.28, .6, .46, 1.0, -math.pi / 2)

def T_hall(b):
    w, d = 3.7, 2.7; b.push(rz=math.pi / 2); gable(b, [(-1.65, 2.3), (0, 3.9), (1.65, 2.3)], -2.1, 2.1, snow=.24, body=(d, -w / 2, w / 2)); b.pop(); plinth(b, w, d, .24)
    side(b, 'F', w, d)
    for u in (-1.45, -.82, .82, 1.45): window(b, u, .5, .40, .74, 'arch', False, bars=(1, 1))
    door(b, 0, .2, .62, 1.0, steps=3, roof=False); [window(b, u, 1.55, .40, .62, 'arch', False) for u in (-1.45, -.75, .75, 1.45)]; window(b, 0, 1.6, .5, .66, 'arch', False); balcony(b, 0, 1.45, 1.0, .4)
    b.beam('trim', (-w / 2, 1.36), (w / 2, 1.36), .07); [b.beam('trim', (s * (w / 2 - .06), .2), (s * (w / 2 - .06), 2.3), .12) for s in (-1, 1)]; b.pop()
    dormer(b, 0, -1.72, 2.46, 1.15, .72, 1.5); [dormer(b, x, -1.55, 2.52, .56, .46, 1.0) for x in (-1.3, 1.3)]
    b.box('plaster', (0, 0, 4.15), (.86, .86, 1.2), .03); b.box('trim', (0, 0, 4.76), (1.0, 1.0, .08), .02); b.box('trim', (0, 0, 3.78), (.94, .94, .06), .02)
    for a in range(4): b.push(0, 0, 0, a * math.pi / 2); clock(b, 0, -.435, 4.30, .29); b.pop()
    cone_roof(b, (0, 0, 4.8), .74, 1.35, 8)
    for s in 'LRB': side(b, s, w, d); [window(b, u, z, .38, .58, shut=False) for u in (-.7, .7) for z in (.5, 1.55)]; b.pop()
    chimney(b, -1.5, .6, 2.9, 4.2)

def clock(b, x, y, z, r):
    a = np.linspace(0, TAU, 28, endpoint=False); b.add('clock', [(x + math.cos(q) * r, y - .02, z + math.sin(q) * r) for q in a], [list(range(28))]); b.ring('gold', (x, y - .025, z), r, .035, (28, 6))
    for i in range(12): q = i * TAU / 12; b.box('iron', (x + math.cos(q) * r * .8, y - .03, z + math.sin(q) * r * .8), (.05 if i % 3 else .075, .012, .02), .002, ry=-q)
    for L, q in ((.62, 1.95), (.42, .35)): b.box('iron', (x + math.cos(q) * r * L / 2, y - .036, z + math.sin(q) * r * L / 2), (r * L, .012, .035), .003, ry=-q)

TYPES = [T_cottage, T_long, T_tall, T_ell, T_gambrel, T_turret, T_shop, T_jetty, T_salt, T_hall]
COL = ['#c26a55', '#d6a050', '#92a878', '#e2cea6', '#5f9ca2', '#bd8a9c', '#7090c2', '#d28a5a', '#a8565c', '#eadfc8']

def church(b):
    w, d = 3.0, 4.4; b.push(0, .9); gable(b, [(-1.85, 1.95), (0, 4.0), (1.85, 1.95)], -2.35, 2.35, snow=.25, body=(w, -d / 2, d / 2)); plinth(b, w, d, .24)
    for s in 'LR':
        side(b, s, w, d); [window(b, u, .65, .46, 1.15, 'arch', False, bars=(1, 3)) for u in (-1.5, -.5, .5, 1.5)]
        for u in (-1.0, 0, 1.0, 2.05): b.box('stone', (u, -.13, .75), (.2, .28, 1.5), .03); b.pillow((u, -.13, 1.48), (.25, .33, .14))
        b.pop()
    side(b, 'F', w, d); [window(b, u, .7, .36, .9, 'arch', False, bars=(1, 2)) for u in (-1.18, 1.18)]; b.pop(); side(b, 'B', w, d); window(b, 0, 2.0, .7, .7, 'round', False, False); [window(b, u, .7, .4, 1., 'arch', False) for u in (-.7, .7)]; b.pop(); b.pop()
    t = 1.55; b.push(0, -1.95); b.box('plaster', (0, 0, 2.6), (t, t, 5.2), .03); plinth(b, t, t, .26)
    for z in (1.75, 3.35, 5.15): b.box('trim', (0, 0, z), (t + .14, t + .14, .1), .02)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for i in range(14): k = .30 if i % 2 else .22; b.box('stone', (sx * (t / 2 - k / 2 + .03), sy * (t / 2 - .1), .3 + i * .345), (k, .26, .30), .02)
    b.push(0, -t / 2); door(b, 0, .24, .66, 1.18, steps=3); window(b, 0, 2.15, .62, .62, 'round', False, False, bars=(2, 2)); b.pop()
    for a in range(4):
        b.push(0, 0, 0, a * math.pi / 2); clock(b, 0, -t / 2 - .01, 3.92, .36); b.push(0, -t / 2); window(b, 0, 4.42, .42, .58, 'arch', False, False, bars=(0, 5), amp=.2)
        if a: window(b, 0, 1.9, .3, .8, 'arch', False, bars=(1, 2))
        b.pop(); gable(b, [(-.55, 5.25), (0, 5.95), (.55, 5.25)], -t / 2 - .12, 0, th=.05, snow=.1, tiles=False, body=(.8, -t / 2 - .01, 0), icicles=False); b.pop()
    for sx in (-1, 1):
        for sy in (-1, 1): cone_roof(b, (sx * .68, sy * .68, 5.2), .17, .75, 8, .04)
    cone_roof(b, (0, 0, 5.3), .86, 3.35, 8, .085, 'shut', .5); b.box('gold', (0, 0, 8.85), (.03, .03, .4), .005); b.box('gold', (0, 0, 8.9), (.2, .03, .03), .005); b.pop()

# ---------- vegetation
def fir(name, h, rad, tiers, seed, snow=1., dense=1., sub=(7, 5)):
    r = np.random.default_rng(seed); V = {'needle': [], 'snow': [], 'bark': []}; F = {k: [] for k in V}; cnt = {k: 0 for k in V}
    def put(k, P):
        nu, nv = P.shape[:2]; o = cnt[k]; V[k].append(P.reshape(-1, 3)); cnt[k] += nu * nv; F[k].extend([o + i * nv + j, o + (i + 1) * nv + j, o + (i + 1) * nv + j + 1, o + i * nv + j + 1] for i in range(nu - 1) for j in range(nv - 1))
    def spin(k, prof, n): a = np.linspace(0, TAU, n); put(k, np.stack([np.stack([np.cos(a) * q, np.sin(a) * q, np.full(n, z)], -1) for q, z in prof], 0))
    spin('bark', ((.055 * h ** .5, -.4), (.045 * h ** .5, h * .2)), 9)
    spin('needle', ((.05, h * .10), (rad * .62, h * .11), (rad * .42, h * .42), (.02, h * .97)), 13)
    ns, nq = sub; S, Q = np.meshgrid(np.linspace(0, 1, ns), np.linspace(-1, 1, nq), indexing='ij'); rot = r.uniform(0, 6)
    ser = np.where(np.arange(ns) % 2, .10, -.08)[:, None] * np.abs(Q)
    def leaf(S, Q, wid, up, ser, L, an, zz, dr):
        x = S * L - .10 * L * np.abs(Q) ** 1.6 * S + ser * L * .5; y = Q * wid; z = zz + .10 * L * S - dr * L * S ** 2 - .42 * wid * np.abs(Q) ** 1.4 + up
        c, d = math.cos(an), math.sin(an); return np.stack([x * c - y * d, x * d + y * c, z], -1)
    for i in range(tiers):
        f = i / (tiers - 1); z0 = h * (.15 + .78 * f ** .93); R = rad * (1 - f) ** .82 * r.uniform(.93, 1.05) + .05 * rad; n = max(5, int((6 + 8 * (1 - f)) * dense)); rot += 1.1
        for j in range(n):
            an = rot + (j + r.uniform(-.22, .22)) * TAU / n; L = R * r.uniform(.84, 1.10); W = TAU * R / n * r.uniform(.62, .80) * 1.55; dr = r.uniform(.42, .62); zz = z0 + r.uniform(-.02, .02) * h
            put('needle', leaf(S, Q, W * S ** .55 * (1 - S) ** .5, 0, ser, L, an, zz, dr))
            if r.random() < .93 * snow:
                k = r.uniform(.62, .92); th = .085 * R ** .5 * r.uniform(.7, 1.2) * snow; ss = .10 + S * (k - .02); e = np.sqrt(np.clip(1 - np.abs(Q) ** 3, 0, 1)) * np.clip(np.sin(np.pi * S), 0, 1) ** .45
                put('snow', leaf(ss, Q * .80, W * ss ** .55 * np.clip(1 - ss, .02, 1) ** .5, th * e - .012, 0, L, an, zz, dr))
    spin('snow', ((rad * .10, h * .925), (rad * .085, h * .955), (rad * .045, h * .985), (.001, h)), 11)
    me = bpy.data.meshes.new(name); VV = []; FF = []; mi = []; o = 0
    for i, k in enumerate(('needle', 'snow', 'bark')):
        me.materials.append(MAT[k]); X = np.vstack(V[k]); VV.append(X); FF += [[q + o for q in f] for f in F[k]]; mi += [i] * len(F[k]); o += len(X)
    me.from_pydata(np.vstack(VV).tolist(), [], FF); me.polygons.foreach_set('material_index', mi); me.shade_smooth(); me.update(); return me

def inst(name, me, c, loc, rz=0, sc=1, color=None, tilt=(0, 0)):
    o = bpy.data.objects.new(name, me); o.location = loc; o.rotation_euler = (tilt[0], tilt[1], rz); o.scale = (sc,) * 3 if np.ndim(sc) == 0 else sc
    if color: o.color = color
    c.objects.link(o); return o

# =====================================================================  TERRAIN
def terrain(c, glow):
    na, nr, nb = 900, 520, 110; a = np.linspace(0, TAU, na, endpoint=False); s = np.linspace(0, 1, nr + 1)[1:]; s = np.sinh(4.0 * s) / math.sinh(4.0)
    ca, sa = np.cos(a), np.sin(a); rm = 12 * sa + np.sqrt(144 * sa * sa - (144 - RT * RT))      # ray from the hero to the rim circle round (0,12)
    X = (rm[:, None] * s[None]) * ca[:, None]; Y = (rm[:, None] * s[None]) * sa[:, None]; Z = H(X.ravel(), Y.ravel()).reshape(X.shape)
    P = np.stack([X, Y, Z], -1)
    # bulk of snow below, follows the glass
    e = P[:, -1] - GC; rho = np.linalg.norm(e, axis=1); ph0 = np.arcsin(e[:, 2] / rho); az = np.arctan2(e[:, 1], e[:, 0]); k = np.linspace(0, 1, nb + 1)[1:]; ph = ph0[:, None] + (-math.pi / 2 + .02 - ph0[:, None]) * k[None] ** 1.15
    rr = rho[:, None] + (RB - rho[:, None]) * _ss(k, 0, .13)[None]; AZ = np.repeat(az[:, None], nb, 1); lump = .5 + .5 * noise(np.cos(AZ) * 9 + ph * 5, np.sin(AZ) * 9 + ph * 9, 51); rr = rr - .9 * lump * _ss(k, .02, .2)[None] * (1 - _ss(k, .8, 1))[None]; rr = np.minimum(rr, RB)
    kd = .135 + .040 * noise(np.cos(AZ) * 7, np.sin(AZ) * 7, 52) + .055 * (.5 + .5 * noise(np.cos(AZ) * 16, np.sin(AZ) * 16, 54)) * np.abs(np.sin(AZ * 14 + 3.0 * noise(np.cos(AZ) * 5, np.sin(AZ) * 5, 53))) ** .6; body = _ss(k[None], kd, kd + .03); rr = rr - 1.0 * body
    Q = np.stack([rr * np.cos(ph) * np.cos(AZ) + GC[0], rr * np.cos(ph) * np.sin(AZ) + GC[1], rr * np.sin(ph) + GC[2]], -1)
    A = np.concatenate([P, Q], 1); nt = nr + nb; V = np.vstack([A.reshape(-1, 3), [[0, 0, H(0., 0.)]]])
    i = np.arange(na)[:, None]; j = np.arange(nt - 1)[None]; i2 = (i + 1) % na
    F = np.stack([i * nt + j, i * nt + j + 1, i2 * nt + j + 1, i2 * nt + j], -1).reshape(-1, 4); mi = np.repeat((np.arange(nt - 1) >= nr)[None], na, 0).astype(int).ravel()
    me = bpy.data.meshes.new('town_ground'); tri = np.stack([np.full(na, len(V) - 1), np.arange(na) * nt, ((np.arange(na) + 1) % na) * nt], -1)
    nq = len(F); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(nq * 4 + na * 3); me.loops.foreach_set('vertex_index', np.concatenate([F.ravel(), tri.ravel()]).astype(np.int32))
    me.polygons.add(nq + na); me.polygons.foreach_set('loop_start', np.concatenate([np.arange(nq) * 4, nq * 4 + np.arange(na) * 3]).astype(np.int32))
    me.materials.append(snow_terrain()); me.materials.append(bulk_mat()); me.polygons.foreach_set('material_index', np.concatenate([mi, np.zeros(na, int)]).astype(np.int32)); me.update(calc_edges=True); me.validate(); me.shade_smooth()
    q, _ = _path_field(V[:, 0], V[:, 1]); pth = (1 - _ss(q, -.16, .14)) * _ss(np.hypot(V[:, 0], V[:, 1]), 1.8, 3.6); top = np.zeros(len(V), bool); top[:na * nt] = (np.arange(nt)[None] < nr).repeat(na, 0).ravel(); pth[~top] = 0
    g = np.zeros(len(V))
    for x, y, r, am in glow:
        m = top & (np.abs(V[:, 0] - x) < 3 * r) & (np.abs(V[:, 1] - y) < 3 * r); d2 = (V[m, 0] - x) ** 2 + (V[m, 1] - y) ** 2; g[m] += am / (1 + d2 / (r * r) * 1.6) ** 2 * (1 - _ss(np.sqrt(d2), 1.6 * r, 3 * r))
    g = 1.05 * (1 - np.exp(-g))
    ib = np.zeros(len(V)); ib[:na * nt] = np.concatenate([np.zeros((na, nr)), body], 1).ravel()
    for n_, v in (('path', pth), ('glow', g), ('icebody', ib)): at = me.attributes.new(n_, 'FLOAT', 'POINT'); at.data.foreach_set('value', v.astype(np.float32))
    o = bpy.data.objects.new('town_ground', me); c.objects.link(o)
    print('max |p-GC| of ground', round(float(np.linalg.norm(V - GC, axis=1).max()), 2)); return o

def bulk_mat():
    """packed snow with soft layers, a little bluer towards the bottom"""
    m = M('town_bulk'); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.6); p.inputs['Subsurface Weight'].default_value = .2; p.inputs['Subsurface Scale'].default_value = 1.; ge = m.n('ShaderNodeNewGeometry'); L = m.t.links
    s = m.n('ShaderNodeSeparateXYZ'); m.l(ge, 'Position', s, 'Vector'); mp = m.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (.05, .05, .42); m.l(ge, 'Position', mp, 'Vector')
    n = m.n('ShaderNodeTexNoise', Scale=1.6, Detail=5.0, Roughness=.55, Distortion=.6); m.l(mp, 'Vector', n, 'Vector')
    f = _math(m, 'ADD', _range(m, s.outputs[2], -33, -5, 0, .72), _math(m, 'MULTIPLY', _math(m, 'SUBTRACT', n.outputs[0], .5), .55)); r = m.ramp([(0, srgb('#d3e1f7')), (.4, srgb('#eaf1fd')), (.75, srgb('#fbfcff'))]); L.new(f, r.inputs[0])
    at = m.n('ShaderNodeAttribute', dict(attribute_name='icebody')); ic = m.ramp([(.30, srgb('#e0eafb')), (.65, srgb('#f1f6ff'))], n); L.new(_mix(m, at.outputs['Fac'], r.outputs[0], ic.outputs[0]), p.inputs['Base Color']); L.new(_range(m, at.outputs['Fac'], 0, 1, .6, .28), p.inputs['Roughness'])
    n2 = m.n('ShaderNodeTexNoise', Scale=1.1, Detail=8.0, Roughness=.6); m.l(ge, 'Position', n2, 'Vector'); b = m.n('ShaderNodeBump', Strength=.22, Distance=.4); m.l(n, 'Fac', b, 'Height'); b2 = m.n('ShaderNodeBump', Strength=.4, Distance=.2); m.l(n2, 'Fac', b2, 'Height'); m.l(b, 'Normal', b2, 'Normal'); m.l(b2, 'Normal', p, 'Normal')
    m.surf(p); return m.mat

def river(c):
    P = RIVER[(np.hypot(RIVER[:, 0], RIVER[:, 1] - 12) < 36.8)]; d = np.gradient(P[:, :2], axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; n = np.stack([-d[:, 1], d[:, 0]], -1); q = np.linspace(-1, 1, 9); w = P[:, 2] + .45
    V = P[:, None, :2] + n[:, None] * (q[None, :, None] * w[:, None, None]); Z = np.full(V.shape[:2] + (1,), ICE_Z); G = np.concatenate([V, Z], -1); nu, nv = G.shape[:2]
    K.mesh('town_ice', G.reshape(-1, 3), [(i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1) for i in range(nu - 1) for j in range(nv - 1)], MAT['river'], c)

# ---------- small things
def bridge(b, L=4.4, w=1.15, rise=.62):
    y = np.linspace(-L / 2, L / 2, 25); top = rise * np.cos(y / L * math.pi); op = 1.35; ar = np.where(np.abs(y) < op, -.75 + 1.02 * np.sqrt(np.clip(1 - (y / op) ** 2, 0, 1)), -1.2); ar = np.minimum(ar, top - .14)
    for s in (-1, 1): b.grid('stone', np.stack([np.stack([np.full(25, s * w / 2), y, z], -1) for z in (ar, top)], 1), False)
    b.grid('stone', np.stack([np.stack([np.full(25, s * w / 2), y, ar], -1) for s in (-1, 1)], 1), False)
    for i in range(24):
        ym = (y[i] + y[i + 1]) / 2; z = (top[i] + top[i + 1]) / 2; an = math.atan2(top[i + 1] - top[i], y[1] - y[0])
        for s in (-1, 1):
            b.box('stone', (s * (w / 2 + .02), ym, z + .15), (.14, .185, .32), .02, rx=an)
            if abs(ym) < op: a2 = ym / op; b.box('stone', (s * (w / 2 + .015), ym, -.75 + 1.02 * math.sqrt(max(0, 1 - a2 * a2)) + .06), (.08, .13, .15), .015, rx=-a2 * .8)
        b.box('snow', (0, ym, z + .015), (w - .1, .2, .05), .01, rx=an)
    for s in (-1, 1):
        G = np.stack([np.stack([s * (w / 2 + .02) + .11 * math.cos(f) * np.ones(25), y, top + .29 + .11 * max(-.15, math.sin(f)) * (1 + .25 * np.sin(y * 5 + s))], -1) for f in np.linspace(-.3, math.pi + .3, 9)], 0); b.grid('snow', G)
        for e in (-1, 1): b.box('stone', (s * (w / 2 + .04), e * L / 2, .16), (.30, .30, .75), .03); b.pillow((s * (w / 2 + .04), e * L / 2, .52), (.36, .36, .18))

def lantern(b):
    b.cyl('iron', (0, 0, -.1), .07, .05, .24, 10); b.cyl('iron', (0, 0, .1), .024, .02, 1.05, 8); b.ring('iron', (0, 0, .72), .035, .012, (10, 5)); b.box('iron', (0, 0, 1.15), (.15, .15, .025), .005)
    for x in (-1, 1):
        for y in (-1, 1): b.box('iron', (x * .062, y * .062, 1.26), (.014, .014, .21), .002)
    b.box('iron', (0, 0, 1.375), (.19, .19, .03), .008); b.pillow((0, 0, 1.385), (.23, .23, .12), n=(12, 5)); b.pillow((0, 0, -.06), (.36, .36, .14)); b.ring('green', (0, -.03, .98), .06, .02, (12, 5)); b.box('red', (0, -.06, .92), (.05, .02, .03), .005)

def fence(b, L=1.5):
    for x in np.linspace(-L / 2, L / 2, 8)[:-1]: h = b.r.uniform(.38, .46); b.box('trim', (x, 0, h / 2 - .06), (.085, .028, h + .12), .012, ry=b.r.uniform(-.05, .05)); b.pillow((x, 0, h - .01), (.10, .06, .05), n=(8, 3))
    for z in (.13, .30): b.box('trim', (0, .025, z), (L, .025, .05), .006)
    b.pillow((0, .02, .315), (L * .98, .07, .05), n=(18, 3)); b.pillow((0, 0, -.06), (L * 1.05, .34, .16), n=(18, 4))

def stall(b):
    for x in (-.55, .55):
        for y, h in ((-.32, 1.02), (.32, 1.22)): b.box('wood', (x, y, h / 2), (.05, .05, h), .008)
    b.box('wood', (0, -.2, .42), (1.2, .5, .05), .01); [b.box('wood', (x, -.42, .2), (.19, .03, .42), .008) for x in np.linspace(-.5, .5, 6)]
    X = np.linspace(-.72, .72, 21); A = np.stack([np.stack([X, np.full(21, y), z + (.035 * np.cos(np.arange(21) * math.pi) if k == 2 else np.zeros(21))], -1) for k, (y, z) in enumerate(((.42, 1.27), (-.48, 1.03), (-.50, .90)))], 1)
    b.grid('stripe', A, False, uv=[(i / 20, 0) for i in range(21) for _ in range(3)]); b.push(rz=math.pi / 2); snowsheet(b, [(-.40, 1.055), (0, 1.165), (.42, 1.28)], -.70, .70, .13, ext=.0); b.pop()
    for i in range(14): b.ball(['red', 'gold', 'green', 'trim'][i % 4], (b.r.uniform(-.5, .5), b.r.uniform(-.38, -.02), .49), b.r.uniform(.04, .065), (7, 5))
    b.box('lamp', (0, -.1, .92), (.07, .07, .09), .015); garland(b, [(-.7, -.52, .90), (0, -.52, .88), (.7, -.52, .90)], .12); b.pillow((0, -.1, -.08), (1.7, 1.2, .14))

def sprigs(b):
    """dry winter grass that pierces the snow"""
    for i in range(13):
        a = b.r.uniform(0, TAU); h = b.r.uniform(.16, .36); ln = b.r.uniform(.04, .16); s = np.linspace(0, 1, 7); P = np.stack([np.cos(a) * (.02 + ln * s ** 2), np.sin(a) * (.02 + ln * s ** 2), -.03 + h * s], -1); f = np.linspace(0, TAU, 5, endpoint=False); rr = .0042 * (1 - .6 * s)
        b.grid('straw', np.stack([P + np.stack([np.cos(q) * rr, np.sin(q) * rr, 0 * rr], -1) for q in f]), True, True)
        for k in range(7): u = .70 + .30 * k / 6; j = np.array([np.interp(u, s, P[:, m]) for m in range(3)]); b.ball('straw', j + b.r.uniform(-.006, .006, 3), .0062 - .0008 * k, (6, 4), (1, 1, 2.1))
        if i % 2: b.ball('snow', P[-1] + (0, 0, .008), .010, (8, 5), (1.2, 1, .7))
    b.pillow((0, 0, -.03), (.26, .22, .055))

def snowman(b):
    b.pillow((0, 0, -.05), (.7, .7, .12)); [b.ball('snow', (0, 0, z), r, (18, 11)) for z, r in ((.2, .25), (.52, .18), (.78, .13))]
    b.push(0, 0, .67, 0, math.pi / 2); b.ring('shut', (0, 0, 0), .125, .035, (16, 6)); b.pop(); b.push(0, -.12, .78, 0, math.pi / 2); b.cyl('gold', (0, 0, 0), .022, .003, .13, 7); b.pop()
    for x in (-.045, .045): b.ball('iron', (x, -.115, .82), .016, (6, 4))
    for z in (.45, .55): b.ball('iron', (0, -.18, z), .016, (6, 4))
    b.cyl('iron', (0, 0, .87), .15, .15, .02, 14); b.cyl('iron', (0, 0, .88), .10, .095, .15, 14); b.pillow((0, 0, 1.02), (.2, .2, .05))
    for s in (-1, 1): b.push(s * .15, 0, .58, 0, 0, s * 1.0); b.cyl('wood', (0, 0, 0), .014, .008, .3, 5); b.pop()

def sled(b):
    for x in (-.13, .13): b.box('red', (x, 0, .04), (.03, .62, .03), .008); [b.box('red', (x, y, .09), (.025, .025, .1), .004) for y in (-.2, .2)]; b.box('red', (x, -.34, .10), (.03, .03, .16), .008, rx=.5)
    for i in range(5): b.box('wood', (-.13 + i * .065, 0, .15), (.055, .6, .02), .006)
    b.pillow((0, .1, .155), (.26, .3, .06))

def xmas(c, loc, h=6.0):
    inst('town_xmas', fir('town_xmas', h, 1.85, 22, 77, .75, 2.0, (8, 5)), c, loc); b = B(5); r = b.r; RR = lambda z: 1.85 * max(0, 1 - (z / h - .13) / .84) ** .82
    for i in range(420):       # bulbs in loose spirals
        f = ((i + .5) / 420) ** 1.25; z = h * (.13 + .80 * f); R = RR(z) + .05; a = i * 2.399963 + r.uniform(-.2, .2)
        b.ball('bulb', (math.cos(a) * R * .97, math.sin(a) * R * .97, z - R * .34 + r.uniform(-.08, .08)), .042 if i % 3 else .055, (6, 4))
    for i in range(60):
        z = h * (.14 + .74 * (i + .5) / 60); R = RR(z) * .95; a = i * 2.4 + 1; b.ball(['gold', 'red', 'shut'][i % 3], (math.cos(a) * R, math.sin(a) * R, z - R * .36), .085, (10, 7))
    b.push(0, 0, h + .12); V = [(math.sin(k * math.pi / 5) * (.36 if k % 2 == 0 else .16), 0, math.cos(k * math.pi / 5) * (.36 if k % 2 == 0 else .16)) for k in range(10)] + [(0, -.09, 0), (0, .09, 0)]
    b.add('lamp', V, [[k, (k + 1) % 10, 10] for k in range(10)] + [[(k + 1) % 10, k, 11] for k in range(10)]); b.pop()
    for k in range(9): a = k * .7; b.box(['red', 'shut', 'gold', 'door'][k % 4], (math.cos(a) * 1.25, math.sin(a) * 1.25, .12), (.26, .26, .24), .02, rz=a * 2)
    b.obj('town_xmas_lights', c).location = loc

def smoke(c, spots):
    """stylised soft plumes: chains of puffs with a see-through edge"""
    m = M('t_smoke'); lw = m.n('ShaderNodeLayerWeight', Blend=.35); d = m.n('ShaderNodeBsdfPrincipled', Roughness=1.); d.inputs['Base Color'].default_value = srgb('#dfe4f4'); d.inputs['Emission Color'].default_value = (.5, .55, .8, 1); d.inputs['Emission Strength'].default_value = .22; t = m.n('ShaderNodeBsdfTransparent'); x = m.n('ShaderNodeMixShader')
    tc = m.n('ShaderNodeTexCoord'); sp = m.n('ShaderNodeSeparateXYZ'); m.l(tc, 'Object', sp, 'Vector')
    f = _math(m, 'MULTIPLY', _math(m, 'POWER', _math(m, 'SUBTRACT', 1.0, lw.outputs['Facing']), 1.6), _range(m, sp.outputs[2], 0, 2.9, .85, 0)); m.t.links.new(f, x.inputs[0]); m.t.links.new(t.outputs[0], x.inputs[1]); m.t.links.new(d.outputs[0], x.inputs[2]); m.surf(x); m.mat.cycles.emission_sampling = 'NONE'
    for v in range(3):
        n = 40; s = np.linspace(0, 1, n); a = np.linspace(0, TAU, 18, endpoint=False); cx = .55 * s ** 1.4 + .13 * np.sin(s * 7 + v * 2); cy = .10 * np.sin(s * 6 + v); R = (.06 + .34 * s ** .8) * (1 + .26 * np.abs(np.sin(s * 17 + v))) * np.clip((1 - s) * 5, 0, 1) ** .5
        G = np.stack([cx[None] + np.cos(a)[:, None] * R[None] * (1 + .12 * np.sin(3 * a[:, None] + s[None] * 14)), cy[None] + np.sin(a)[:, None] * R[None], np.repeat((s * 3.0)[None], 18, 0)], -1)
        o = K.mesh('town_smoke%d' % v, G.reshape(-1, 3), [(i * n + j, ((i + 1) % 18) * n + j, ((i + 1) % 18) * n + j + 1, i * n + j + 1) for i in range(18) for j in range(n - 1)], m.mat, c); me = o.data
        for i, p in enumerate(spots[v::3]): inst('town_smoke', me, c, p, .3 * i, .8 + .2 * (i % 3))
        bpy.data.objects.remove(o)

# =====================================================================  BUILD
LAMPS = []
def _lamp_spots():
    """lanterns along the streets, both sides in turn"""
    out = []; pl = plots()
    for name, step, start in (('main', 2.6, 1.8), ('church', 3.0, 4.2), ('east', 3.3, 4.6), ('north', 3.6, 4.8), ('rivw', 3.6, 2.5), ('rive', 3.8, 2.5), ('link', 4.5, 2.5), ('south', 5, 3), ('southw', 5, 3)):
        P, w = PATHS[name]; L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]); k = 0
        for s in np.arange(start, L[-1] - .8, step):
            i = min(np.searchsorted(L, s), len(P) - 1); a, b = P[i - 1], P[i]; u = (s - L[i - 1]) / (L[i] - L[i - 1]); p = a + (b - a) * u; d = (b - a) / np.linalg.norm(b - a); sd = 1 if k % 2 else -1; q = p + np.array([-d[1], d[0]]) * sd * (w + .22); k += 1
            dr, wr = pdist(np.array([q[0]]), np.array([q[1]]), RIVER)
            if dr[0] < wr[0] + .35 or math.hypot(q[0] - SQ[0], q[1] - SQ[1]) < SQ[2] + .1 or any(math.hypot(q[0] - h['x'], q[1] - h['y']) < h['r'] * .82 for h in pl) or any(math.hypot(q[0] - o[0], q[1] - o[1]) < 1.6 for o in out) or q[1] < 2.6: continue
            out.append((float(q[0]), float(q[1])))
    for a in (.35, 1.75, 2.9, 4.0, 5.5): out.append((SQ[0] + math.cos(a) * (SQ[2] - .25), SQ[1] + math.sin(a) * (SQ[2] - .25)))
    return out

def build(c):
    materials(); glow = []; pl = plots(); rng = np.random.default_rng(12); smk = []; base = []
    for i, f in enumerate(TYPES): b = B(100 + i); f(b); o = b.obj('town_h%d' % i, None, .055, 60 + i); base.append((o.data, b.lights, b.smoke)); bpy.data.objects.remove(o)
    for i, p in enumerate(pl):
        me, li, sm = base[p['typ']]; z = H(p['x'], p['y']) - .03; s = p['sc']; fx = -1 if p['flip'] else 1; inst('town_house%02d' % i, me, c, (p['x'], p['y'], z), p['rot'], (s * fx, s, s), srgb(COL[p['col']]))
        cs, sn = math.cos(p['rot']), math.sin(p['rot']); tr = lambda x, y: (x * cs - y * sn, x * sn + y * cs)
        for lx, ly, lz, nx, ny, am in li:
            if lz > 1.5: continue
            dx, dy = tr((lx + nx * (.45 + .5 * lz)) * s * fx, (ly + ny * (.45 + .5 * lz)) * s); glow.append((p['x'] + dx, p['y'] + dy, .42 + .35 * lz, .42 * min(am, 2.2)))
        if i % 4 == 1 and sm: dx, dy = tr(sm[0] * s * fx, sm[1] * s); smk.append((p['x'] + dx, p['y'] + dy, z + sm[2] * s))
    b = B(300); church(b); zc = H(*CHURCH) - .03; o = b.obj('town_church', c, .012, 3); o.location = (*CHURCH, zc); rc = .22; o.rotation_euler = (0, 0, rc); o.color = srgb('#e6d8ba')
    for lx, ly, lz, nx, ny, am in b.lights:
        if lz < 2.6: x = lx + nx * (.5 + .4 * lz); y = ly + ny * (.5 + .4 * lz); glow.append((CHURCH[0] + x * math.cos(rc) - y * math.sin(rc), CHURCH[1] + x * math.sin(rc) + y * math.cos(rc), .6 + .3 * lz, .40 * min(am, 2)))
    # lanterns
    b = B(301); lantern(b); lm = b.obj('town_lantern', None).data; LAMPS.clear()
    g = bpy.data.meshes.new('town_lampglass'); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); bmesh.ops.scale(bm, vec=(.11, .11, .19), verts=bm.verts); bmesh.ops.translate(bm, vec=(0, 0, 1.262), verts=bm.verts); bm.to_mesh(g); bm.free(); g.materials.append(MAT['flame'])
    for x, y in _lamp_spots():
        z = H(x, y); rz = rng.uniform(0, 6); inst('town_lantern', lm, c, (x, y, z), rz); o = inst('town_lampglass', g, c, (x, y, z), rz); o.visible_shadow = False; LAMPS.append((x, y, z + 1.25)); glow.append((x, y, 1.25, .62))
    # bridge and the square
    b = B(302); bridge(b); b.obj('town_bridge', c).location = (-3, 19.6, -5.86)
    X = (SQ[0], SQ[1] + .3); zx = H(*X) - .05; xmas(c, (X[0], X[1], zx)); glow.append((X[0], X[1], 2.6, 1.0)); glow.append((X[0], X[1] - 1.6, 1.7, .5))
    b = B(303); stall(b); st = b.obj('town_stall', None).data
    for a in (3.55, 4.35, 5.15, .1, 2.6): x, y = SQ[0] + math.cos(a) * 2.75, SQ[1] + math.sin(a) * 2.75; inst('town_stall', st, c, (x, y, H(x, y)), a + math.pi / 2 if math.sin(a) < 0 else a - math.pi / 2); glow.append((x, y - .5, .9, .8))
    # skating pond: snowman, sleds, fences
    b = B(304); snowman(b); o = b.obj('town_snowman', c); p = (-9.3, 23.2); o.location = (*p, H(*p)); o.rotation_euler[2] = .3
    b = B(305); sled(b); sl = b.obj('town_sled', None).data
    for x, y, r in ((-14.4, 23.6, .8), (-1.2, 16.2, -.5), (2.4, 12.5, 2.)): inst('town_sled', sl, c, (x, y, H(x, y) + .01), r)
    b = B(306); fence(b); fe = b.obj('town_fence', None).data; nf = 0; pts = []
    for i, p in enumerate(pl):          # garden fences on one or two sides of about half of the plots
        if p['typ'] in (6, 9) or i % 5 == 0: continue
        for sd in ((1, -1) if i % 3 else (1,)):
            for k in range(2):
                lx, ly = sd * (p['r'] * .93), -.9 - k * 1.42; cs, sn = math.cos(p['rot']), math.sin(p['rot']); x, y = p['x'] + lx * cs - ly * sn, p['y'] + lx * sn + ly * cs; q, dr = _path_field(np.array([x]), np.array([y]))
                if q[0] < .5 or dr[0] < .5 or any(math.hypot(x - h['x'], y - h['y']) < h['r'] * .9 for j, h in enumerate(pl) if j != i): continue
                e = .6; ty = H(x - sn * e, y + cs * e) - H(x + sn * e, y - cs * e); inst('town_fence', fe, c, (x, y, H(x, y)), p['rot'] + math.pi / 2, 1.0, tilt=(0, -math.atan2(ty, 2 * e))); pts.append((x, y)); nf += 1
    # firs
    hv = [2.6, 3.1, 2.0, 2.9, 1.4]; rv = [.88, .86, .85, 1.05, .62]
    V = [fir('town_fir%d' % i, hv[i], rv[i], t, 40 + i, s) for i, (t, s) in enumerate(((9, 1.0), (11, 1.1), (8, 1.15), (10, .9), (6, 1.2)))]
    seg = []
    for t in np.arange(19.7, 27.5, .05):
        p = np.array(act.cam(t)['pos'])
        for u in np.linspace(0, 1, 26): seg.append(p * u + np.array((0, 0, .15)) * (1 - u))
    seg = np.array(seg); seg = seg[np.hypot(seg[:, 0], seg[:, 1] - 12) < 45]; T = []
    N = 26000; cx = rng.uniform(-40, 40, N); cy = rng.uniform(-28, 52, N); ok = np.hypot(cx, cy - 12) < 39.8; cx, cy = cx[ok], cy[ok]; hz = H(cx, cy); pq, drv = _path_field(cx, cy)
    D = .10 + 1.0 * np.exp(-(((cx - 20) / 11) ** 2 + ((cy - 44) / 7) ** 2)) + .9 * _ss(np.hypot(cx, cy - 12), 30, 37) + .75 * np.exp(-(((cx + 32) / 8) ** 2 + ((cy - 36) / 9) ** 2)) + .55 * _ss(-cy, 3, 14) * _ss(np.abs(cx), 2.5, 7) + .30 * _ss(np.abs(cx), 6, 14) * (cy < 13)
    D = (D + .28 * (cy > 30)) * (.12 + 1.15 * _ss(noise(cx * .30, cy * .30, 71), -.35, .45))
    for x, y, z, pr, q, dr in zip(cx, cy, hz, D, pq, drv):
        if len(T) >= 440: break
        if rng.random() > pr: continue
        k = int(rng.choice(5, p=(.24, .22, .20, .20, .14))); s = rng.uniform(.62, 1.12) * (.92 if y > 24 else 1.0)
        if y > 0 and math.hypot(x, y) < 9: s *= .6
        rr = rv[k] * s; top = z + hv[k] * s
        if q < rr * .75 or dr < rr * .8 + .2 or math.hypot(x, y) < 3.8 or (0 < y < 15 and -7 < x < 4.5): continue
        if any(math.hypot(x - h['x'], y - h['y']) < h['r'] * .86 + rr * .8 for h in pl) or math.hypot(x - CHURCH[0], y - CHURCH[1]) < 3.9 or math.hypot(x - SQ[0], y - SQ[1]) < SQ[2] + rr: continue
        if any(math.hypot(x - a, y - b_) < (rr + r2) * .72 for a, b_, r2 in T) or any(math.hypot(x - a, y - b_) < rr * .8 for a, b_ in pts) or any(math.hypot(x - l[0], y - l[1]) < rr * .9 for l in LAMPS): continue
        rad = math.hypot(x, y - 12)
        if math.hypot(rad + .1, top - 14) > 46 or math.hypot(rad + rr, z + .3 - 14) > 46: continue
        d = np.hypot(seg[:, 0] - x, seg[:, 1] - y)
        if ((d < rr + .55) & (seg[:, 2] < top + .35)).any(): continue
        T.append((x, y, rr)); inst('town_fir', V[k], c, (x, y, z - .05), rng.uniform(0, 6.28), (s, s, s * rng.uniform(.92, 1.12)), tilt=tuple(rng.uniform(-.04, .04, 2)))
    for x, y, k, s in ((-2.7, 2.1, 0, .40), (-3.5, 1.4, 3, .46), (-2.25, 3.0, 4, .42), (-4.3, 2.6, 1, .50), (-3.4, 3.4, 2, .42)): inst('town_fir', V[k], c, (x, y, H(x, y) - .04), x * 7, s, tilt=(.03, -.04))
    e0, ed, er = np.array((.24, 1.08)), np.array((-.216, -.976)), np.array((-.976, .216))
    for d, l, k, s in ((8.6, -2.5, 0, .62), (9.6, 2.9, 2, .70), (12.5, -1.5, 4, .85), (12.0, -4.0, 1, .72), (14.5, 1.7, 0, .80), (15.5, 4.7, 3, .85), (18, -2.9, 1, .9), (19, 2.9, 2, 1.0), (20.5, -6.0, 3, .9), (22, .9, 1, .9), (23, 6.4, 0, 1.0), (24, -3.6, 0, 1.0), (25, 3.9, 1, 1.0)):
        x, y = e0 + ed * d + er * l; z = H(x, y); top = z + hv[k] * s; dd = np.hypot(seg[:, 0] - x, seg[:, 1] - y)
        if ((dd < rv[k] * s + .4) & (seg[:, 2] < top + .3)).any() or any(math.hypot(x - a, y - b_) < (rv[k] * s + r2) * .6 for a, b_, r2 in T): print('E fir skipped', round(d, 1), l); continue
        inst('town_fir', V[k], c, (x, y, z - .05), d * 5, s, tilt=(.02, .03 * math.sin(d)))
    b = B(307); sprigs(b); sp = b.obj('town_sprig', None).data
    for x, y, r, s in ((-1.45, 1.0, .4, .9), (-1.55, .55, 2., .75), (.95, -1.75, 1., .9), (-1.75, -2.1, 3., 1.1), (.55, -2.9, 4., 1.), (1.9, 1.0, 5., 1.), (-2.0, 1.75, .9, .9)): inst('town_sprig', sp, c, (x, y, H(x, y)), r, s)
    b = B(308); r = b.r                 # clods that rolled down the crest
    for i in range(130):
        a, q = r.uniform(0, TAU), 1.25 + 3.6 * r.random() ** 1.6; x, y = q * math.cos(a), q * math.sin(a)
        if math.hypot(x + .95, y + 1.15) < .95 or math.hypot(x - .35, y - .2) < 1.0: continue
        s = r.uniform(.012, .045) * (1.4 if i % 9 == 0 else 1); b.pillow((x, y, H(x, y) - s * .25), (s * 2, s * r.uniform(1.5, 2.2), s * 1.1), r.uniform(0, 3), n=(9, 4))
    b.obj('town_clods', c)
    for sx in (-1, 1):                  # lamps on the bridge posts lead to the square
        for e in (-1, 1):
            x, y, z = -3 + sx * .615, 19.6 + e * 2.2, -5.86 + .50; inst('town_lantern', lm, c, (x, y, z - .30), 0, .72); o = inst('town_lampglass', g, c, (x, y, z - .30), 0, .72); o.visible_shadow = False; LAMPS.append((x, y, z + .62))
    smoke(c, smk); terrain(c, glow); river(c)
    print('houses', len(pl), 'lanterns', len(LAMPS), 'fences', nf, 'firs', len(T), 'glow spots', len(glow))

# =====================================================================  LIGHT AND SKY
def lights(c):
    """moon and warm pools for E and F up to t=25"""
    l = bpy.data.lights.new('town_moon', 'SUN'); l.energy = 1.9; l.angle = math.radians(7); l.color = (.66, .78, 1.0); o = bpy.data.objects.new('town_moon', l); o.rotation_euler = (-Vector((-.86, .46, .52))).to_track_quat('-Z', 'Y').to_euler(); c.objects.link(o)
    for i, (d, co) in enumerate((((.3, -.5, .9), (.30, .43, 1.0)), ((.2, .9, .55), (1.0, .62, .66)))):
        l = bpy.data.lights.new('town_fill%d' % i, 'SUN'); l.angle = math.radians(150 if i == 0 else 90); l.color = co; o = bpy.data.objects.new('town_fill%d' % i, l); o.rotation_euler = (-Vector(d)).to_track_quat('-Z', 'Y').to_euler(); c.objects.link(o)
    set_fill(0)
    X = (SQ[0], SQ[1] + .3); z = H(*X); K.point('town_l_tree', (X[0] + .2, X[1] - 2.0, z + 2.4), 60, '#ffab58', .5, c); K.point('town_l_tree2', (X[0], X[1] + 1.9, z + 2.6), 40, '#ffb469', .5, c)
    P = LAMPS or [(x, y, H(x, y) + 1.25) for x, y in _lamp_spots()]; w = sorted(P, key=lambda p: math.hypot(p[0] + 7, (p[1] - 25) * 1.2))[:19]
    for i, p in enumerate(w): K.point('town_l_%02d' % i, (p[0], p[1] - .02, p[2] + .02), 15, '#ff9f4a', .09, c)
    for i, p in enumerate(sorted([p for p in P if p[1] < 9], key=lambda p: p[1])[:2]): K.point('town_l_hill%d' % i, (p[0], p[1], p[2] + .02), 7, '#ff9f4a', .06, c)
    zc = H(*CHURCH); K.point('town_l_church', (CHURCH[0] + .5, CHURCH[1] - 4.2, zc + 1.6), 34, '#ffa552', .3, c)

def set_fill(v):
    """0..1: soft blue skylight that replaces the light of the dome while it dissolves. Use 1 - FADE; after that hand over to the room light"""
    for i, e in ((0, 1.0), (1, .62)): bpy.data.lights['town_fill%d' % i].energy = e * v; bpy.data.objects['town_fill%d' % i].hide_render = v <= 0

def sky(c):
    m = M('town_sky'); L = m.t.links; tc = m.n('ShaderNodeTexCoord'); s = m.n('ShaderNodeSeparateXYZ'); m.l(tc, 'Object', s, 'Vector'); pos = tc.outputs['Object']; z = s.outputs[2]
    az = _math(m, 'ARCTAN2', s.outputs[0], s.outputs[1])                # 0 straight ahead (+Y)
    k = _math(m, 'ADD', _range(m, z, -16, 46.8, 0, 1), _math(m, 'ADD', .055, _math(m, 'MULTIPLY', s.outputs[1], -.00118)))      # warm glow ahead, bluer behind his back
    g = m.ramp([(0, (1.10, .58, .32, 1)), (.09, (1.08, .55, .34, 1)), (.135, (.96, .47, .42, 1)), (.19, (.66, .40, .58, 1)), (.27, (.32, .32, .66, 1)), (.42, (.12, .20, .53, 1)), (.62, (.05, .10, .33, 1)), (1, (.025, .05, .20, 1))]); L.new(k, g.inputs[0])
    # clouds: long soft streaks, rosy below
    mp = m.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (.05, .05, .26); L.new(pos, mp.inputs['Vector']); n = m.n('ShaderNodeTexNoise', Scale=1.5, Detail=7.0, Roughness=.55, Distortion=.5); m.l(mp, 'Vector', n, 'Vector'); cr = m.ramp([(.50, (0, 0, 0, 1)), (.72, (1, 1, 1, 1))], n)
    cc = m.ramp([(0, (1.1, .68, .44, 1)), (.13, (1.12, .62, .50, 1)), (.24, (.62, .46, .74, 1)), (.36, (.34, .37, .72, 1)), (.6, (.12, .19, .46, 1))]); L.new(k, cc.inputs[0]); colr = _mix(m, _math(m, 'MULTIPLY', cr.outputs[0], .75), g.outputs[0], cc.outputs[0])
    # stars
    v = m.n('ShaderNodeTexVoronoi', Scale=.55); L.new(pos, v.inputs['Vector']); st = m.ramp([(0, (1, 1, 1, 1)), (.045, (0, 0, 0, 1))], v, 'Distance'); sv = m.n('ShaderNodeSeparateColor'); L.new(v.outputs['Color'], sv.inputs[0])
    sta = _math(m, 'MULTIPLY', _math(m, 'MULTIPLY', st.outputs[0], _math(m, 'POWER', sv.outputs[0], 3.)), _math(m, 'MULTIPLY', _range(m, z, -9, 2, 0, 1), _math(m, 'SUBTRACT', 1.0, cr.outputs[0]))); colr = _mix(m, sta, colr, (3.2, 3.4, 4.0, 1), 'ADD')
    # thin moon
    md = Vector((-4.5, 47.5 - 12, 8.8 - 14)).normalized() * 46.8
    def dist(c0): q = m.n('ShaderNodeVectorMath', dict(operation='DISTANCE')); L.new(pos, q.inputs[0]); q.inputs[1].default_value = c0; return q.outputs['Value']
    d1 = dist(md); d2 = dist(md + Vector((.42, 0, .30))); cres = _math(m, 'MULTIPLY', _math(m, 'SUBTRACT', 1., _range(m, d1, .92, 1.0, 0, 1, True)), _range(m, d2, .88, .98, 0, 1, True)); halo = _math(m, 'POWER', _math(m, 'SUBTRACT', 1., _range(m, d1, 0, 7., 0, 1, True)), 3.)
    colr = _mix(m, cres, _mix(m, _math(m, 'MULTIPLY', halo, .22), colr, (.9, .8, .9, 1), 'ADD'), (2.6, 2.4, 2.1, 1))
    # two painted ranges of far mountains, soft foot in the mist
    for sd, base, amp, fr, fz, ca, cb in ((3., -9.8, 4.6, 2.1, -8., (.29, .32, .63, 1), (.80, .50, .60, 1)), (11., -12., 4.0, 3.1, -10.5, (.15, .23, .50, 1), (.52, .45, .68, 1))):
        cm = m.n('ShaderNodeCombineXYZ'); L.new(_math(m, 'MULTIPLY', az, fr), cm.inputs[0]); cm.inputs[1].default_value = sd; nn = m.n('ShaderNodeTexNoise', Scale=1.6, Detail=5.0, Roughness=.52); m.l(cm, 'Vector', nn, 'Vector')
        top = _math(m, 'ADD', _math(m, 'MULTIPLY', _math(m, 'SUBTRACT', nn.outputs[0], .5), amp * 2), _math(m, 'ADD', base, _math(m, 'MULTIPLY', s.outputs[1], .035))); h = _math(m, 'SUBTRACT', top, z)
        colr = _mix(m, _range(m, h, 0, .10, 0, 1, True), colr, _mix(m, _range(m, z, fz, fz - 6.5, 0, 1, True), ca, cb))
    # nearer: fir forest on low ridges, each tree with its own height and jagged tiers, foot in the mist
    for dens, sd, base, fz, ca, cb in ((61., 21., -12.0, -11.6, (.27, .33, .60, 1), (.56, .47, .68, 1)), (47., 27., -12.7, -12.3, (.20, .28, .52, 1), (.50, .45, .68, 1)), (37., 33., -13.7, -13.0, (.12, .205, .41, 1), (.42, .42, .67, 1))):
        cm = m.n('ShaderNodeCombineXYZ'); L.new(_math(m, 'MULTIPLY', az, 2.6), cm.inputs[0]); cm.inputs[1].default_value = sd; nn = m.n('ShaderNodeTexNoise', Scale=1.5, Detail=2.0); m.l(cm, 'Vector', nn, 'Vector')
        ridge = _math(m, 'ADD', _math(m, 'ADD', base - .8, _math(m, 'MULTIPLY', s.outputs[1], .022)), _math(m, 'MULTIPLY', _math(m, 'SUBTRACT', nn.outputs[0], .5), 4.2)); mask = None
        for ph, hmax in ((0., 2.3), (.47, 1.9), (.23, 1.3)):     # three interleaved rows, so the spacing never repeats
            u = _math(m, 'ADD', _math(m, 'MULTIPLY', az, dens * (1 + ph * .31)), ph + sd); wn = m.n('ShaderNodeTexWhiteNoise', dict(noise_dimensions='1D')); L.new(_math(m, 'FLOOR', u), wn.inputs['W'])
            hgt = _math(m, 'ADD', .25, _math(m, 'MULTIPLY', wn.outputs['Value'], hmax)); t_ = _math(m, 'DIVIDE', _math(m, 'SUBTRACT', _math(m, 'ADD', ridge, hgt), z), 2.6)
            x_ = _math(m, 'MULTIPLY', _math(m, 'ABSOLUTE', _math(m, 'SUBTRACT', _math(m, 'FRACT', u), .5)), 2.); w_ = _math(m, 'MULTIPLY', t_, _math(m, 'ADD', .62, _math(m, 'MULTIPLY', _math(m, 'FRACT', _math(m, 'MULTIPLY', t_, 7.)), .55)))
            q_ = _range(m, _math(m, 'SUBTRACT', w_, x_), 0, .06, 0, 1); mask = q_ if mask is None else _math(m, 'MAXIMUM', mask, q_)
        mask = _math(m, 'MAXIMUM', mask, _range(m, _math(m, 'SUBTRACT', ridge, z), 0, .1, 0, 1)); colr = _mix(m, mask, colr, _mix(m, _range(m, z, fz + 1.5, fz - 4., 0, 1, True), ca, cb))
    e = m.n('ShaderNodeEmission', Strength=.92); L.new(colr, e.inputs['Color']); t = m.n('ShaderNodeBsdfTransparent'); mix = m.n('ShaderNodeMixShader'); f = m.n('ShaderNodeValue'); f.name = f.label = 'FADE'; f.outputs[0].default_value = 1.
    ge = m.n('ShaderNodeNewGeometry'); L.new(_math(m, 'MULTIPLY', f.outputs[0], ge.outputs['Backfacing']), mix.inputs[0]); L.new(t.outputs[0], mix.inputs[1]); L.new(e.outputs[0], mix.inputs[2]); m.surf(mix); m.mat.cycles.emission_sampling = 'NONE'
    o = K.sphere('town_sky', 46.8, tuple(GC), m.mat, c, 128, 64); o.visible_shadow = False; return o
