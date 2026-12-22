"""SET ROOM: desk, window, room, facade, drift, dusk backdrop.  build(c, outside=True), lights(c). 1 BU = 10 cm."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector, Matrix, Euler
import common as K
import act
from common import srgb, M, pbr
import os
TEX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets', 'textures')
PI = math.pi; TAU = 2 * PI
S = {}          # material cache of one build

# ------------------------------------------------------------------ geometry accumulator
class Geo:
    def __init__(s): s.v = []; s.f = []; s.m = []; s.n = 0
    def add(s, v, f, mi=0):
        v = np.asarray(v, float); s.v.append(v); n = s.n
        s.f += [tuple(i + n for i in q) for q in f]; s.m += [mi] * len(f); s.n += len(v)
    def obj(s, name, mats, c, smooth=True, bev=0, loc=(0, 0, 0), rot=(0, 0, 0), seg=2):
        me = bpy.data.meshes.new(name); me.from_pydata(np.concatenate(s.v).tolist(), [], s.f)
        for m in (mats if isinstance(mats, (list, tuple)) else [mats]): me.materials.append(m)
        me.polygons.foreach_set('material_index', np.array(s.m, dtype=np.int32)); me.update()
        if smooth: me.shade_smooth()
        o = bpy.data.objects.new(name, me); o.location = loc; o.rotation_euler = rot
        if bev: K.bevel(o, bev, seg)
        return K.link(o, c)
    # primitives
    def box(s, size, loc, mi=0, R=None, taper=1.0):
        x, y, z = (a / 2 for a in size); k = taper
        v = np.array([(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x * k, -y * k, z), (x * k, -y * k, z), (x * k, y * k, z), (-x * k, y * k, z)])
        if R is not None: v = v @ np.asarray(R).T
        s.add(v + np.asarray(loc), [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mi)
    def ball(s, r, loc, mi=0, seg=10, rings=6, scale=(1, 1, 1), R=None):
        v = [(0, 0, -1)]; f = []
        for i in range(1, rings):
            a = PI * i / rings
            for j in range(seg):
                b = TAU * j / seg; v.append((math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), -math.cos(a)))
        v.append((0, 0, 1)); L = len(v) - 1
        for j in range(seg):
            k = (j + 1) % seg; f.append((0, 1 + k, 1 + j)); f.append((L, L - seg + j, L - seg + k))
            for i in range(rings - 2): f.append((1 + i * seg + j, 1 + i * seg + k, 1 + (i + 1) * seg + k, 1 + (i + 1) * seg + j))
        v = np.array(v) * r * np.array(scale)
        if R is not None: v = v @ np.asarray(R).T
        s.add(v + np.asarray(loc), f, mi)
    def tube(s, pts, r, mi=0, seg=6, caps=True):
        p = np.asarray(pts, float); n = len(p); rr = np.broadcast_to(np.asarray(r, float), (n,))
        t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
        u = np.cross(t[0], (0, 0, 1) if abs(t[0][2]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u); v = []
        a = np.arange(seg) * TAU / seg
        for i in range(n):
            u = u - t[i] * (u @ t[i]); u /= np.linalg.norm(u) + 1e-9; w = np.cross(t[i], u)
            v.append(p[i] + rr[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
        f = [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for i in range(n - 1) for j in range(seg)]
        if caps: f += [tuple(range(seg))[::-1], tuple((n - 1) * seg + j for j in range(seg))]
        s.add(np.concatenate(v), f, mi)
    def grid(s, P, mi=0):
        """P: (a,b,3) array of points"""
        a, b, _ = P.shape
        s.add(P.reshape(-1, 3), [(i * b + j, (i + 1) * b + j, (i + 1) * b + j + 1, i * b + j + 1) for i in range(a - 1) for j in range(b - 1)], mi)

def K_sm(t, a, b): x = min(1, max(0, (t - a) / (b - a))); return x * x * (3 - 2 * x)
def rot(x=0, y=0, z=0): return np.array(Euler((x, y, z)).to_matrix())
def arc(a, b, sag, n=12):
    a, b = np.asarray(a, float), np.asarray(b, float); u = np.linspace(0, 1, n)[:, None]
    p = a + (b - a) * u; p[:, 2] -= (4 * u * (1 - u))[:, 0] * sag; return p
def resample(p, step):
    p = np.asarray(p, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.arange(step * .5, d[-1], step); return np.stack([np.interp(q, d, p[:, i]) for i in range(3)], 1)

# ------------------------------------------------------------------ materials
def wood(name, dark, light, grain='X', fine=1.0, rough=.45, coat=0., scratch=0., rand=.12, bump=.25, seam=0., spec=.45):
    """Procedural timber. Grain runs along a local axis. seam: half width of a board, darkens and dirties its long edges."""
    m = M(name); p = m.n('ShaderNodeBsdfPrincipled'); tc = m.n('ShaderNodeTexCoord'); oi = m.n('ShaderNodeObjectInfo')
    off = m.n('ShaderNodeVectorMath', dict(operation='MULTIPLY_ADD')); off.inputs[1].default_value = (1, 1, 1)
    m.l(tc, 'Object', off, 0); sc = m.n('ShaderNodeVectorMath', dict(operation='SCALE')); sc.inputs[0].default_value = (37, 11, 23)
    m.l(oi, 'Random', sc, 'Scale'); m.l(sc, 0, off, 2)
    def mp(along, across):
        k = [across * fine] * 3; k['XYZ'.index(grain)] = along * fine
        q = m.n('ShaderNodeMapping'); q.inputs['Scale'].default_value = k; m.l(off, 0, q, 'Vector'); return q
    big = m.n('ShaderNodeTexNoise', Scale=1.0, Detail=6.0, Roughness=.6, Distortion=1.2); m.l(mp(.16, 1.6), 0, big, 'Vector')
    fib = m.n('ShaderNodeTexNoise', Scale=1.0, Detail=5.0, Roughness=.7); m.l(mp(.9, 34), 0, fib, 'Vector')
    ring = m.n('ShaderNodeMath', dict(operation='SINE')); a = m.n('ShaderNodeMath', dict(operation='MULTIPLY')); a.inputs[1].default_value = 46
    m.l(big, 'Fac', a, 0); m.l(a, 0, ring, 0)
    r1 = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); r1.inputs[1].default_value = .16; r1.inputs[2].default_value = .30; m.l(ring, 0, r1, 0)
    r2 = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); r2.inputs[1].default_value = .42; m.l(fib, 'Fac', r2, 0); m.l(r1, 0, r2, 2)
    d, l = srgb(dark), srgb(light); mid = tuple((x + y) / 2 for x, y in zip(d, l))
    cr = m.ramp([(.25, d), (.5, mid), (.72, l)], r2, 0)
    hs = m.n('ShaderNodeHueSaturation'); m.l(cr, 'Color', hs, 'Color')
    vr = m.n('ShaderNodeMapRange'); vr.inputs['To Min'].default_value = 1 - rand; vr.inputs['To Max'].default_value = 1 + rand; m.l(oi, 'Random', vr, 'Value'); m.l(vr, 0, hs, 'Value')
    colr = (hs, 'Color')
    blot = m.n('ShaderNodeTexNoise', Scale=.55, Detail=5.0, Roughness=.65); m.l(off, 0, blot, 'Vector')
    ro = m.n('ShaderNodeMapRange'); ro.inputs['From Min'].default_value = .3; ro.inputs['From Max'].default_value = .7
    ro.inputs['To Min'].default_value = rough - .12; ro.inputs['To Max'].default_value = rough + .15; m.l(blot, 'Fac', ro, 'Value')
    def mixc(fac, c2, blend='MIX'):
        nonlocal colr
        x = m.n('ShaderNodeMix', dict(data_type='RGBA', blend_type=blend)); m.t.links.new(fac.outputs[0], x.inputs[0])
        m.t.links.new(colr[0].outputs[colr[1]], x.inputs[6]); x.inputs[7].default_value = c2; colr = (x, 2)
    if seam:
        sx = m.n('ShaderNodeSeparateXYZ'); m.l(tc, 'Object', sx, 0); ab = m.n('ShaderNodeMath', dict(operation='ABSOLUTE')); m.l(sx, 'Y', ab, 0)
        ad = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); ad.inputs[1].default_value = .30; ad.inputs[2].default_value = -.15; m.l(blot, 'Fac', ad, 0)
        s2 = m.n('ShaderNodeMath', dict(operation='ADD')); m.l(ab, 0, s2, 0); m.l(ad, 0, s2, 1)
        e = m.n('ShaderNodeMapRange'); e.inputs['From Min'].default_value = seam - .16; e.inputs['From Max'].default_value = seam + .02; e.inputs['To Max'].default_value = .62; m.l(s2, 0, e, 'Value')
        mixc(e, tuple(x * .45 for x in d[:3]) + (1,))
        w = m.n('ShaderNodeMapRange'); w.inputs['From Min'].default_value = seam - .045; w.inputs['From Max'].default_value = seam - .012; w.inputs['To Max'].default_value = .55; m.l(s2, 0, w, 'Value')
        mixc(w, tuple(min(1, x * 1.5) for x in l[:3]) + (1,))
    h = fib
    if scratch:
        tot = None
        for i, (rz, sc2) in enumerate(((.5, 1.0), (-.9, .8), (1.9, 1.25))):
            q = m.n('ShaderNodeMapping'); q.inputs['Rotation'].default_value = (0, 0, rz); q.inputs['Scale'].default_value = (.35 * sc2, 9 * sc2, 1); m.l(off, 0, q, 'Vector')
            v = m.n('ShaderNodeTexVoronoi', dict(feature='DISTANCE_TO_EDGE'), Scale=.55); m.l(q, 0, v, 'Vector')
            t = m.n('ShaderNodeMapRange'); t.inputs['From Min'].default_value = .0; t.inputs['From Max'].default_value = .012; t.inputs['To Min'].default_value = 1; t.inputs['To Max'].default_value = 0; m.l(v, 'Distance', t, 'Value')
            g = m.n('ShaderNodeTexNoise', Scale=.9 + i * .3, Detail=2.0); m.l(off, 0, g, 'Vector'); gr = m.n('ShaderNodeMapRange'); gr.inputs['From Min'].default_value = .56; gr.inputs['From Max'].default_value = .66; m.l(g, 'Fac', gr, 'Value')
            mu = m.n('ShaderNodeMath', dict(operation='MULTIPLY')); m.l(t, 0, mu, 0); m.l(gr, 0, mu, 1)
            if tot is None: tot = mu
            else:
                x = m.n('ShaderNodeMath', dict(operation='MAXIMUM')); m.l(tot, 0, x, 0); m.l(mu, 0, x, 1); tot = x
        k = m.n('ShaderNodeMath', dict(operation='MULTIPLY')); k.inputs[1].default_value = scratch; m.l(tot, 0, k, 0); mixc(k, tuple(min(1, x * 1.6) for x in l[:3]) + (1,))
        # old ring stains and dark blotches
        bl = m.n('ShaderNodeMapRange'); bl.inputs['From Min'].default_value = .60; bl.inputs['From Max'].default_value = .78; bl.inputs['To Max'].default_value = .5; m.l(blot, 'Fac', bl, 'Value'); mixc(bl, tuple(x * .6 for x in d[:3]) + (1,))
        hh = m.n('ShaderNodeMath', dict(operation='SUBTRACT')); m.l(fib, 'Fac', hh, 0); m.l(k, 0, hh, 1); h = hh
    b = m.n('ShaderNodeBump', Strength=bump, Distance=.012); m.l(h, 0, b, 'Height'); m.l(b, 'Normal', p, 'Normal')
    m.l(colr[0], colr[1], p, 'Base Color'); m.l(ro, 0, p, 'Roughness')
    p.inputs['Coat Weight'].default_value = coat; p.inputs['Coat Roughness'].default_value = .3; p.inputs['Specular IOR Level'].default_value = spec
    m.surf(p); return m.mat

def paint(name, color, under='#6b4a30', chip=.5, rough=.42):
    """Old gloss paint, chips show wood, faint brush marks."""
    m = M(name); p = m.n('ShaderNodeBsdfPrincipled', Roughness=rough); geo = m.n('ShaderNodeNewGeometry'); c = srgb(color)
    a = m.n('ShaderNodeTexNoise', Scale=2.6, Detail=9.0, Roughness=.72); m.l(geo, 'Position', a, 'Vector')
    bv = m.n('ShaderNodeBevel', dict(samples=3), Radius=.07); dt = m.n('ShaderNodeVectorMath', dict(operation='DOT_PRODUCT')); m.l(bv, 0, dt, 0); m.l(geo, 'Normal', dt, 1)
    ed = m.n('ShaderNodeMapRange'); ed.inputs['From Min'].default_value = 1; ed.inputs['From Max'].default_value = .75; ed.inputs['To Max'].default_value = .20 * chip * 2; m.l(dt, 'Value', ed, 'Value')
    ad = m.n('ShaderNodeMath', dict(operation='ADD')); m.l(a, 'Fac', ad, 0); m.l(ed, 0, ad, 1)
    ch = m.n('ShaderNodeMapRange'); ch.inputs['From Min'].default_value = .70; ch.inputs['From Max'].default_value = .715; m.l(ad, 0, ch, 'Value')
    v = m.n('ShaderNodeTexNoise', Scale=.7, Detail=4.0); m.l(geo, 'Position', v, 'Vector')
    r = m.ramp([(.3, tuple(x * .82 for x in c[:3]) + (1,)), (.7, c)], v)
    x = m.n('ShaderNodeMix', dict(data_type='RGBA')); m.t.links.new(ch.outputs[0], x.inputs[0]); m.t.links.new(r.outputs[0], x.inputs[6]); x.inputs[7].default_value = srgb(under)
    m.t.links.new(x.outputs[2], p.inputs['Base Color'])
    mp = m.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (30, 30, 2); m.l(geo, 'Position', mp, 0); br = m.n('ShaderNodeTexNoise', Scale=1.0, Detail=3.0); m.l(mp, 0, br, 'Vector')
    hh = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); hh.inputs[1].default_value = -1.2; m.l(ch, 0, hh, 0); m.l(br, 'Fac', hh, 2)
    b = m.n('ShaderNodeBump', Strength=.3, Distance=.02); m.l(hh, 0, b, 'Height'); m.l(b, 'Normal', p, 'Normal'); m.surf(p); return m.mat

def tex(name, tid, tile, tint, rough=.85, sat=0., bump=.4, gain=1.0, sheen=0., trans=0., world=False):
    """Image texture (box mapped in object space) recoloured by tint."""
    m = M(name); p = m.n('ShaderNodeBsdfPrincipled', Roughness=rough); tc = m.n('ShaderNodeTexCoord'); mp = m.n('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (1 / tile,) * 3; gp = m.n('ShaderNodeNewGeometry'); m.l(*((gp, 'Position') if world else (tc, 'Object')), mp, 0)
    im = bpy.data.images.load(os.path.join(TEX, tid + '_diff.jpg'), check_existing=True)
    t = m.n('ShaderNodeTexImage', dict(image=im, projection='BOX', projection_blend=.25)); m.l(mp, 0, t, 0)
    h = m.n('ShaderNodeHueSaturation', Saturation=sat, Value=gain); m.l(t, 'Color', h, 'Color')
    x = m.n('ShaderNodeMix', dict(data_type='RGBA', blend_type='MULTIPLY')); x.inputs[0].default_value = 1; m.t.links.new(h.outputs[0], x.inputs[6]); x.inputs[7].default_value = srgb(tint)
    m.t.links.new(x.outputs[2], p.inputs['Base Color']); b = m.n('ShaderNodeBump', Strength=bump, Distance=.03); m.l(t, 'Color', b, 'Height'); m.l(b, 'Normal', p, 'Normal')
    p.inputs['Sheen Weight'].default_value = sheen
    if trans:
        tr = m.n('ShaderNodeBsdfTranslucent'); m.t.links.new(x.outputs[2], tr.inputs[0]); mx = m.n('ShaderNodeMixShader'); mx.inputs[0].default_value = trans
        m.l(p, 0, mx, 1); m.l(tr, 0, mx, 2); m.surf(mx)
    else: m.surf(p)
    return m.mat

def glow(name, color, strength, cam=None):
    m = K.emit_mat(name, color, strength); m.cycles.emission_sampling = 'NONE'; return m

def frost_glass(name, sx, sz):
    """Thin pane: clear centre, frost ferns grown from the corners. Uses UV 0..1 of the pane."""
    m = M(name); tc = m.n('ShaderNodeTexCoord'); sp = m.n('ShaderNodeSeparateXYZ'); m.l(tc, 'UV', sp, 0)
    def edge(o):
        a = m.n('ShaderNodeMath', dict(operation='SUBTRACT')); a.inputs[1].default_value = .5; m.l(sp, o, a, 0); b = m.n('ShaderNodeMath', dict(operation='ABSOLUTE')); m.l(a, 0, b, 0)
        q = m.n('ShaderNodeMath', dict(operation='POWER')); q.inputs[1].default_value = 3.0; m.l(b, 0, q, 0); return q
    s = m.n('ShaderNodeMath', dict(operation='ADD')); m.l(edge('X'), 0, s, 0); m.l(edge('Y'), 0, s, 1)
    n = m.n('ShaderNodeTexNoise', Scale=3.2, Detail=10.0, Roughness=.75, Distortion=1.6); m.l(tc, 'Object', n, 'Vector')
    vo = m.n('ShaderNodeTexVoronoi', dict(feature='SMOOTH_F1'), Scale=9.0); m.l(tc, 'Object', vo, 'Vector')
    a = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); a.inputs[1].default_value = 3.6; m.l(s, 0, a, 0); m.l(n, 'Fac', a, 2)
    a2 = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); a2.inputs[1].default_value = -.22; m.l(vo, 'Distance', a2, 0); m.l(a, 0, a2, 2)
    f = m.n('ShaderNodeMapRange'); f.inputs['From Min'].default_value = .55; f.inputs['From Max'].default_value = 1.05; f.inputs['To Min'].default_value = .02; f.inputs['To Max'].default_value = .88; m.l(a2, 0, f, 'Value')
    tr = m.n('ShaderNodeBsdfTransparent'); gl = m.n('ShaderNodeBsdfGlossy', Roughness=.03); mg = m.n('ShaderNodeMixShader'); fr = m.n('ShaderNodeFresnel', IOR=1.45)
    m.l(fr, 0, mg, 0); m.l(tr, 0, mg, 1); m.l(gl, 0, mg, 2)
    df = m.n('ShaderNodeBsdfDiffuse'); df.inputs[0].default_value = srgb('#dfeaff'); tl = m.n('ShaderNodeBsdfTranslucent'); tl.inputs[0].default_value = srgb('#dfeaff'); md = m.n('ShaderNodeMixShader'); md.inputs[0].default_value = .55
    b = m.n('ShaderNodeBump', Strength=.6, Distance=.03); m.l(a2, 0, b, 'Height'); m.l(b, 0, df, 'Normal')
    m.l(df, 0, md, 1); m.l(tl, 0, md, 2); o = m.n('ShaderNodeMixShader'); m.l(f, 0, o, 0); m.l(mg, 0, o, 1); m.l(md, 0, o, 2); m.surf(o); return m.mat

def clear_glass(name, tint='#ffffff', rough=0.0):
    m = M(name); g = m.n('ShaderNodeBsdfGlass', IOR=1.45, Roughness=rough); g.inputs['Color'].default_value = srgb(tint)
    lp = m.n('ShaderNodeLightPath'); t = m.n('ShaderNodeBsdfTransparent'); t.inputs[0].default_value = srgb(tint); mx = m.n('ShaderNodeMixShader'); m.l(lp, 'Is Shadow Ray', mx, 0); m.l(g, 0, mx, 1); m.l(t, 0, mx, 2); m.surf(mx); return m.mat

def thin_glass(name, tint='#ffffff'):
    m = M(name); fr = m.n('ShaderNodeLayerWeight', Blend=.35); t = m.n('ShaderNodeBsdfTransparent'); t.inputs[0].default_value = srgb(tint); g = m.n('ShaderNodeBsdfGlossy', Roughness=.04); mx = m.n('ShaderNodeMixShader')
    k = m.n('ShaderNodeMath', dict(operation='MULTIPLY')); k.inputs[1].default_value = .75; m.l(fr, 'Fresnel', k, 0); m.l(k, 0, mx, 0); m.l(t, 0, mx, 1); m.l(g, 0, mx, 2); m.surf(mx); return m.mat

FOG0, FOG1 = 30., 330.
HAZE = '#9fb2e2'
def fogged(m, shader, hi=.93, k=.55):
    """mix shader with haze by distance from the window; returns node"""
    geo = m.n('ShaderNodeNewGeometry'); v = m.n('ShaderNodeVectorMath', dict(operation='LENGTH')); m.l(geo, 'Position', v, 0)
    r = m.n('ShaderNodeMapRange', dict(interpolation_type='SMOOTHERSTEP')); r.inputs['From Min'].default_value = 30; r.inputs['From Max'].default_value = FOG1; r.inputs['To Max'].default_value = hi; m.l(v, 'Value', r, 'Value')
    e = m.n('ShaderNodeEmission', Strength=k); e.inputs[0].default_value = srgb(HAZE); mx = m.n('ShaderNodeMixShader'); m.l(r, 0, mx, 0); m.l(shader, 0, mx, 1); m.l(e, 0, mx, 2); return mx

def snowy(name, src, lo=.62, hi=.8):
    """copy of a principled material with snow lying on everything that faces up"""
    mt = src.copy(); mt.name = name; m = M.__new__(M); m.mat = mt; m.t = mt.node_tree; m.out = [n for n in m.t.nodes if n.type == 'OUTPUT_MATERIAL'][0]; p = [n for n in m.t.nodes if n.type == 'BSDF_PRINCIPLED'][0]
    geo = m.n('ShaderNodeNewGeometry'); sp = m.n('ShaderNodeSeparateXYZ'); m.l(geo, 'Normal', sp, 0); n = m.n('ShaderNodeTexNoise', Scale=2.2, Detail=5.0); m.l(geo, 'Position', n, 'Vector')
    a = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); a.inputs[1].default_value = 1.1; a.inputs[2].default_value = -.55; m.l(n, 'Fac', a, 0); b = m.n('ShaderNodeMath', dict(operation='ADD')); m.l(sp, 'Z', b, 0); m.l(a, 0, b, 1)
    f = m.n('ShaderNodeMapRange'); f.inputs['From Min'].default_value = lo; f.inputs['From Max'].default_value = hi; m.l(b, 0, f, 'Value'); d = m.n('ShaderNodeBsdfDiffuse'); d.inputs[0].default_value = srgb('#e4edff')
    mx = m.n('ShaderNodeMixShader'); m.l(f, 0, mx, 0); m.l(p, 0, mx, 1); m.l(d, 0, mx, 2); m.surf(mx); return mt

def fir_mat(name, green, snow=1.0, fog=True):
    m = M(name); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.75); geo = m.n('ShaderNodeNewGeometry'); tc = m.n('ShaderNodeTexCoord')
    n = m.n('ShaderNodeTexNoise', Scale=.9, Detail=5.0); m.l(tc, 'Object', n, 'Vector'); c = srgb(green)
    r = m.ramp([(.3, tuple(x * .55 for x in c[:3]) + (1,)), (.7, tuple(x * 1.35 for x in c[:3]) + (1,))], n)
    if snow:
        sp = m.n('ShaderNodeSeparateXYZ'); m.l(geo, 'True Normal', sp, 0); ab = m.n('ShaderNodeMath', dict(operation='ABSOLUTE')); m.l(sp, 'Z', ab, 0)
        a = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); a.inputs[1].default_value = .9; m.l(n, 'Fac', a, 0); m.l(ab, 0, a, 2)
        f = m.n('ShaderNodeMapRange'); f.inputs['From Min'].default_value = 1.32 - .3 * snow; f.inputs['From Max'].default_value = 1.42 - .3 * snow; m.l(a, 0, f, 'Value')
        bf = m.n('ShaderNodeMath', dict(operation='SUBTRACT')); m.l(f, 0, bf, 0); bf.inputs[1].default_value = 0
        x = m.n('ShaderNodeMix', dict(data_type='RGBA')); m.t.links.new(bf.outputs[0], x.inputs[0]); m.t.links.new(r.outputs[0], x.inputs[6]); x.inputs[7].default_value = srgb('#e6eeff'); m.t.links.new(x.outputs[2], p.inputs['Base Color'])
    else: m.l(r, 'Color', p, 'Base Color')
    m.surf(fogged(m, p) if fog else p); return m.mat

# ------------------------------------------------------------------ props generators
def fir(g, h, r, seed=0, whorls=16, per=11, twigs=5, mi=0, base=.10, trunk=1, droop=.25, full=1.0):
    """Fir built of feathered, drooping branches (thin roof-shaped blades)."""
    q = np.random.default_rng(seed); g.tube([(0, 0, 0), (0, 0, h * .98)], [r * .05, r * .008], trunk, 7)
    tips = []
    def blade(o, d, L, w, n=4):
        s = np.cross(d, (0, 0, 1)); s /= np.linalg.norm(s) + 1e-9; P = np.zeros((2 * n + 1, 3, 3))
        for i in range(2 * n + 1):
            u = i / (2 * n); ww = w * (1 - u) ** .7 * (1.0 if i % 2 == 0 else .62) * (.35 + .65 * min(1, u * 4)); c = o + d * L * u + np.array((0, 0, -droop * L * u * u + .10 * L * u))
            P[i, 1] = c; P[i, 0] = c + s * ww - np.array((0, 0, ww * .45)); P[i, 2] = c - s * ww - np.array((0, 0, ww * .45))
        g.grid(P, mi); return P[-1, 1]
    for k in range(whorls):
        u = base + (1 - base) * (k + .3) / whorls; L0 = r * (1 - u) ** .85 + r * .03; m = max(4, int(per * (1 - u * .55))); ph = q.uniform(0, 6)
        for j in range(m):
            a = ph + TAU * (j + q.uniform(-.25, .25)) / m; L = L0 * q.uniform(.8, 1.12); z = h * (u + q.uniform(-.3, .3) / whorls)
            d = np.array((math.cos(a), math.sin(a), -.12 - .25 * (1 - u))); o = np.array((0, 0, z)); tips.append(blade(o, d, L, L * .13 * full, 3))
            for i in range(twigs):
                v = .28 + .62 * (i + .5) / twigs; p = o + d * L * v + np.array((0, 0, -droop * L * v * v + .10 * L * v))
                for sg in (-1, 1):
                    b = a + sg * (.85 - .25 * v); blade(p, np.array((math.cos(b), math.sin(b), d[2] - .08)), L * .42 * (1.05 - v * .75), L * .075 * full * (1.2 - v * .6), 2)
    return np.array(tips)

def lights_string(name, path, step, c, r=.055, seed=0, wire=.013, drop=.05, mats=None):
    """Fairy lights: wire + sockets + drop bulbs along a polyline (one mesh)."""
    q = np.random.default_rng(seed); g = Geo(); p = np.asarray(path, float); g.tube(p, wire, 0, 5)
    for i, b in enumerate(resample(p, step)):
        d = np.array((q.uniform(-.7, .7), q.uniform(-.7, .3), q.uniform(-1, .2))); d /= np.linalg.norm(d); e = b + d * drop
        g.tube([b, e], r * .55, 0, 6); g.ball(r, e + d * r * .9, 1 if i % 5 else 2, 10, 7, (1, 1, 1.25), np.array(Vector(d).to_track_quat('Z', 'Y').to_matrix()))
    return g.obj(name, mats or [S['wire'], S['bulb'], S['bulb2']], c)

def needles(g, path, n, L, mi=0, seed=0, spread=.8, r=.007):
    q = np.random.default_rng(seed); p = np.asarray(path, float); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    u = q.uniform(0, len(p) - 1.001, n); i = u.astype(int); fr = (u - i)[:, None]; o = p[i] * (1 - fr) + p[i + 1] * fr; d = t[i]
    w = q.normal(size=(n, 3)); w -= d * (w * d).sum(1)[:, None]; w /= np.linalg.norm(w, axis=1)[:, None]
    e = d * q.uniform(.45, .9, n)[:, None] + w * spread; e /= np.linalg.norm(e, axis=1)[:, None]; e = o + e * (L * q.uniform(.7, 1.1, n))[:, None]
    s = np.cross(e - o, q.normal(size=(n, 3))); s /= np.linalg.norm(s, axis=1)[:, None]; s2 = np.cross(e - o, s); s2 /= np.linalg.norm(s2, axis=1)[:, None]
    V = np.stack([o + s * r, o - s * .5 * r + s2 * .87 * r, o - s * .5 * r - s2 * .87 * r, e], 1).reshape(-1, 3)
    g.add(V, [f for k in range(n) for f in ((4 * k, 4 * k + 1, 4 * k + 3), (4 * k + 1, 4 * k + 2, 4 * k + 3), (4 * k + 2, 4 * k, 4 * k + 3))], mi)

def pine_cone(g, loc, L=.5, R=.2, mi=0, seed=0, Rm=None):
    q = np.random.default_rng(seed); n = 84; Rm = np.eye(3) if Rm is None else Rm
    g.ball(1, loc, mi, 10, 8, (R * .55, R * .55, L * .38), Rm)
    for i in range(n):
        u = (i + .5) / n; z = -L * .5 + L * u; a = i * 2.39996; rr = R * math.sin(PI * min(1, u * .86 + .12)) ** .7; s = .085 * (1.15 - u * .6) * (L / .5)
        o = np.array((math.cos(a), math.sin(a), 0)); t = np.array((-math.sin(a), math.cos(a), 0)); up = np.array((0, 0, 1.)); P = np.zeros((3, 3, 3))
        for x, (rad, wd, zz) in enumerate(((.45, .5, -.35), (.95, 1.05, .1), (1.12, .45, .42))):
            for y in range(3): P[x, y] = o * rr * rad + t * s * wd * (y - 1) + up * (z + s * zz - (.12 * s if y != 1 else 0))
        P2 = P.copy(); P2[..., 2] += s * .16; g.grid((P @ Rm.T) + np.asarray(loc), mi); g.grid((P2[::-1] @ Rm.T) + np.asarray(loc), mi + 1)

def book(name, w, d, h, loc, rz, cloth, c, bands=True):
    """w = along spine (x), d = depth (y), h = thickness. Spine on -y."""
    g = Geo(); t = .035
    g.box((w, d, t), (0, 0, t / 2)); g.box((w, d, t), (0, 0, h - t / 2))
    a = np.linspace(-PI / 2, PI / 2, 9); P = np.zeros((9, 2, 3)); Q = np.zeros((9, 2, 3))
    for i, x in enumerate(a):
        for j, sx in enumerate((-w / 2, w / 2)): P[i, j] = (sx, -d / 2 - math.cos(x) * h * .22, h / 2 + math.sin(x) * h / 2)
    g.grid(P[::-1])
    if bands:
        for x in (-.36, -.18, .2, .36):
            pts = [(x * w, -d / 2 - math.cos(b) * h * .235, h / 2 + math.sin(b) * h * .50) for b in a]; g.tube(pts, .016, 1, 5)
    g.box((w - .09, d - .05, h - 2 * t + .004), (0, .0, h / 2), 2)
    o = g.obj(name, [cloth, S['gilt'], S['pages']], c, True, .012, loc, (0, 0, rz)); return o

def snowcap(name, x0, x1, y0, y1, z, h, c, seed=0, res=.09, over=.10):
    """Soft pillow of snow on a ledge (closed on top, hangs over the front y1)."""
    nx = max(8, int((x1 - x0) / res)); ny = max(8, int((y1 - y0) / res * 1.6)); X = np.linspace(x0, x1, nx); V = np.linspace(0, 1, ny); P = np.zeros((nx, ny, 3))
    for i, x in enumerate(X):
        e = min(1, (x - x0) / (h * 1.2 + .001), (x1 - x) / (h * 1.2 + .001)); e = max(0, 1 - (1 - e) ** 2) ** .5
        hh = h * e * (.8 + .35 * K.noise(x * 1.1, z * .7, seed)); ov = over * (.7 + .6 * K.noise(x * 2.0, z, seed + 1))
        yy = y0 + (y1 + ov - y0) * V; P[i, :, 0] = x; P[i, :, 1] = yy; P[i, :, 2] = z - .02 + hh * np.clip(1 - np.clip((V - .55) / .45, 0, 1) ** 3.2, 0, 1) * (1 + .12 * K.noise(x * 3, yy * 3, seed + 2)) - .10 * h * (V > .985)
    g = Geo(); g.grid(P); return g.obj(name, S['snow'], c)

def icicles(name, pts, c, seed=0):
    q = np.random.default_rng(seed); g = Geo()
    for p in pts:
        L = q.uniform(.25, 1.0) * p[3]; r = .035 + .035 * L; n = 9; u = np.linspace(0, 1, n)
        z = p[2] - L * u; rr = r * (1 - u) ** .8 * (1 + .12 * np.sin(u * 22 + q.uniform(0, 6))) + .003
        g.tube(np.stack([p[0] + .02 * L * np.sin(u * 3), np.full(n, p[1]), z], 1), rr, 0, 8)
    return g.obj(name, S['ice'], c)

def flake(g, R, n=6, th=.012, mi=0, seed=0):
    q = np.random.default_rng(seed); a1, a2, a3 = q.uniform(.25, .4), q.uniform(.5, .62), q.uniform(.75, .85)
    def bar(p, q2, w):
        p, q2 = np.array(p), np.array(q2); d = q2 - p; L = np.linalg.norm(d); g.box((L, w, th), ((p + q2) / 2).tolist() + [0], mi, rot(0, 0, math.atan2(d[1], d[0])))
    for k in range(n):
        a = TAU * k / n; e = lambda r, b=0: (R * r * math.cos(a + b), R * r * math.sin(a + b))
        bar((0, 0), e(1), R * .10)
        for r, l in ((a1, .30), (a2, .34), (a3, .20)):
            for s in (-1, 1): bar(e(r), (R * r * math.cos(a) + R * l * math.cos(a + s * 1.0), R * r * math.sin(a) + R * l * math.sin(a + s * 1.0)), R * .075)
        bar(e(.42, 0), e(.42, TAU / n), R * .07)

# ------------------------------------------------------------------ materials of the set
def materials():
    S.clear()
    S['desk'] = wood('r_desk', '#3d2c1f', '#a88560', 'X', 1.9, .42, .10, .6, .13, .30, .78)
    S['oak'] = wood('r_oak', '#35241a', '#7d5a3a', 'Z', 1.5, .45, .1)
    S['oakx'] = wood('r_oakx', '#35241a', '#7d5a3a', 'X', 1.5, .45, .1)
    S['floor'] = wood('r_floor', '#38210f', '#8a5a30', 'Y', .6, .42, .15, 0, .2)
    S['beam'] = wood('r_beam', '#2a201a', '#6e5846', 'X', 1.0, .75, 0, 0, .15, .8)
    S['beamz'] = wood('r_beamz', '#2a201a', '#6e5846', 'Z', 1.0, .75, 0, 0, .15, .8)
    S['white'] = paint('r_white', '#d9d2c2', '#7a5b3e', .55); S['shut'] = paint('r_shut', '#5c7466', '#574030', .7, .55)
    S['wains'] = paint('r_wains', '#4a6a68', '#3a2a1e', .2, .5)
    S['stucco'] = tex('r_stucco', 'painted_plaster_wall', 14, '#e6d6bb', .9, .1, .7, 1.5, world=True)
    S['linen'] = tex('r_linen', 'rough_linen', 3.2, '#e2d8c4', .9, 0, .25, 1.7, .3, .38)
    S['snow'] = K.snow_mat('r_snow', '#e8f0ff', .30)
    S['brass'] = pbr('r_brass', '#b98a3e', .32, 1, bump=.08, bscale=30, vary=.25); S['iron'] = pbr('r_iron', '#1c1d20', .5, .8, bump=.3, bscale=18)
    S['gilt'] = pbr('r_gilt', '#a88242', .4, .9); S['ice'] = pbr('r_ice', '#eaf3ff', .12, 0, sss=.3, bump=.2, bscale=12); S['ice'].node_tree.nodes['Principled BSDF'].inputs['Transmission Weight'].default_value = .6
    S['wire'] = pbr('r_wire', '#2b3a26', .5); S['bulb'] = glow('r_bulb', '#ffae4a', 16); S['bulb2'] = glow('r_bulb2', '#ffd08a', 20); S['bulbfar'] = glow('r_bulbfar', '#ffa03a', 22)
    m = M('r_pages'); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.85); tc = m.n('ShaderNodeTexCoord'); mp = m.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (.6, .6, 70); m.l(tc, 'Object', mp, 0)
    n = m.n('ShaderNodeTexNoise', Scale=1.0, Detail=3.0); m.l(mp, 0, n, 'Vector'); m.l(m.ramp([(.3, srgb('#a98f63')), (.7, srgb('#e6d8b6'))], n), 'Color', p, 'Base Color'); m.surf(p); S['pages'] = m.mat
    S['cloth'] = [pbr('r_cloth%d' % i, h, .75, bump=.35, bscale=70, vary=.18, sheen=.2) for i, h in enumerate(('#24423f', '#28344f', '#5a3626', '#5c5a4a', '#3d2b3c', '#7a5a2f', '#6b7a78', '#4a2320'))]

# ------------------------------------------------------------------ desk and sill
def desk(c):
    ys = np.linspace(-3.5, 7.5, 8); q = np.random.default_rng(4)
    for i in range(7):
        y0, y1 = ys[i], ys[i + 1]; w = y1 - y0 - .025
        o = K.box('desk_board_%d' % i, (14 + q.uniform(-.06, .06), w, .5), (0, (y0 + y1) / 2, -.25 - q.uniform(0, .004)), S['desk'], c, .035)
    K.box('desk_apron_f', (13, .4, 1.1), (0, -3.0, -1.05), S['oakx'], c, .04); K.box('desk_apron_b', (13, .4, 1.1), (0, 7.0, -1.05), S['oakx'], c, .04)
    for x in (-6.4, 6.4):
        K.box('desk_apron_s', (.4, 9.6, 1.1), (x, 2, -1.05), S['oakx'], c, .04)
        for y in (-2.9, 6.9): K.lathe('desk_leg', [(0, -7.5), (.28, -7.5), (.34, -7.2), (.26, -6.9), (.38, -5.5), (.30, -3.2), (.42, -2.9), (.42, -2.6), (.34, -2.45), (.45, -2.3), (.45, -.5), (0, -.5)], S['oak'], c, 24, (x, y, 0))
    # sill board, a bit weathered
    K.box('sill_board', (6.4, 1.62, .34), (0, 8.31, -.172), S['white'], c, .05)
    K.box('sill_seam', (6.4, .03, .02), (0, 7.5, -.012), S['iron'], c, 0)
    o = K.tube('pencil_path', [(-.8, 0, 0), (.62, 0, 0)], .04, S['pen_navy'], c, res=1); bpy.data.objects.remove(o)
    pencil('pencil_path', (0, act.PENCIL_Y, .036), (0, 0, 0), 1.6, .04, S['pen_navy'], c)

def pencil(name, loc, rotation, L, r, paintm, c):
    """Hexagonal sharpened pencil along local X, centred."""
    g = Geo(); h = L / 2; a = np.arange(6) * TAU / 6 + TAU / 12
    def ring(x, rr): return np.stack([np.full(6, x), rr * np.cos(a), rr * np.sin(a)], 1)
    def tub(x0, r0, x1, r1, mi, cap=False):
        f = [(j, (j + 1) % 6, 6 + (j + 1) % 6, 6 + j) for j in range(6)]
        if cap: f.append(tuple(range(6)))
        g.add(np.r_[ring(x0, r0), ring(x1, r1)], f, mi)
    tub(-h, r * .9, -h + .10, r, 3, True); tub(-h + .10, r * 1.06, -h + .17, r * 1.06, 2); tub(-h + .17, r, h - .20, r, 0); tub(h - .20, r, h - .055, r * .32, 1); tub(h - .055, r * .32, h, r * .03, 4, False)
    return g.obj(name, [paintm, S['rawwood'], S['brass'], S['eraser'], S['lead']], c, False, 0, loc, rotation)

def sill_snow(c):
    nx, ny = 200, 44; X = np.linspace(-3.19, 3.19, nx); P = np.zeros((nx, ny, 3)); u = np.linspace(0, 1, ny)
    for i, x in enumerate(X):
        a = abs(x); side = np.clip((a - .80) / .85, 0, 1); side = side * side * (3 - 2 * side)
        H = .055 + side * (.42 + .13 * K.noise(x * 1.4, 3, 5) + (.10 if x < 0 else 0) + .12 * np.clip((a - 2.3) / .9, 0, 1))
        e = 7.98 - .16 * side + .10 * K.noise(x * 2.3, 1, 8) * (.5 + side) + .035 * K.noise(x * 9, 1, 9); y1 = 9.0 + .10 * side + .05 * K.noise(x * 1.9, 2, 4)
        y = e + (y1 - e) * u; rise = np.clip(u / .62, 0, 1); rise = rise ** 1.35; fall = np.clip((u - .70) / .30, 0, 1)
        z = H * rise * np.sqrt(np.clip(1 - fall ** 2.6, 0, 1)) * (1 + .10 * K.noise(x * 2.2, y * 2.2, 12)) + .006 - .16 * fall ** 6 * (.4 + side)
        P[i, :, 0] = x; P[i, :, 1] = y; P[i, :, 2] = z
    g = Geo(); g.grid(P); g.obj('sill_snow', S['snow'], c)
    q = np.random.default_rng(3); g = Geo()       # loose crumbs blown onto the desk
    for i in range(150):
        x = q.uniform(-3, 3); y = 7.95 - abs(q.normal(0, .55)); r = q.uniform(.008, .032) * (1 if abs(x) > .9 else .6)
        g.ball(r, (x, y, r * .5), 0, 6, 4, (1, 1, .7))
    g.obj('sill_crumbs', S['snow'], c)

# ------------------------------------------------------------------ window
def window(c):
    W = S['white']
    g = Geo()                                              # jambs, head, casing
    for s in (-1, 1):
        g.box((.16, .98, 7.2), (s * 3.27, 7.95, 3.5)); g.box((.10, .10, 7), (s * 3.16, 7.72, 3.5)); g.box((.10, .08, 7), (s * 3.16, 8.0, 3.5)); g.box((.10, .10, 7), (s * 3.16, 8.28, 3.5))
        g.box((.74, .16, 7.9), (s * 3.62, 7.44, 3.95)); g.box((.14, .10, 7.9), (s * 3.92, 7.36, 3.95)); g.box((.08, .07, 7.9), (s * 3.42, 7.36, 3.95)); g.box((.9, .22, .6), (s * 3.62, 7.42, .3))
    g.box((6.7, .98, .16), (0, 7.95, 7.07)); g.box((8.1, .18, .85), (0, 7.43, 7.55)); g.box((8.4, .32, .16), (0, 7.36, 8.05)); g.box((8.1, .24, .08), (0, 7.38, 7.2))
    g.obj('window_casing', W, c, True, .025)
    def sash(name, z0, z1, y, bottom):
        g = Geo(); d = .15; st = .26; w = 3.12
        for s in (-1, 1): g.box((st, d, z1 - z0), (s * (w - st / 2), y, (z0 + z1) / 2))
        g.box((2 * w, d, bottom), (0, y, z0 + bottom / 2)); g.box((2 * w, d, .24), (0, y, z1 - .12))
        a0, a1, b0, b1 = -w + st, w - st, z0 + bottom, z1 - .24
        for k in (1, 2): g.box((.10, d * .8, b1 - b0), (a0 + (a1 - a0) * k / 3, y, (b0 + b1) / 2))
        g.box((a1 - a0, d * .8, .10), (0, y, (b0 + b1) / 2)); g.obj(name, W, c, True, .022)
        me = bpy.data.meshes.new(name + '_glass'); V, F, uv = [], [], []
        for i in range(3):
            for j in range(2):
                x0, x1 = a0 + (a1 - a0) * i / 3, a0 + (a1 - a0) * (i + 1) / 3; q0, q1 = b0 + (b1 - b0) * j / 2, b0 + (b1 - b0) * (j + 1) / 2; n = len(V)
                V += [(x0, y, q0), (x1, y, q0), (x1, y, q1), (x0, y, q1)]; F.append((n, n + 1, n + 2, n + 3)); uv += [(0, 0), (1, 0), (1, 1), (0, 1)]
        me.from_pydata(V, [], F); u = me.uv_layers.new(); u.data.foreach_set('uv', np.array(uv, float).ravel()); me.materials.append(S['frost']); K.link(bpy.data.objects.new(name + '_glass', me), c)
    sash('sash_upper', 3.4, 7.0, 8.14, .26); sash('sash_lower', 3.4, 6.95, 7.86, .36)
    for x in (-1.5, 1.5):                                  # sash lifts and the latch
        g = Geo(); g.box((.5, .03, .13), (x, 7.775, 3.56)); g.tube([(x - .17, 7.77, 3.56), (x - .15, 7.67, 3.55), (x, 7.64, 3.545), (x + .15, 7.67, 3.55), (x + .17, 7.77, 3.56)], .028, 0, 8); g.obj('sash_lift', S['brass'], c, True, .008)
    g = Geo(); g.box((.42, .14, .05), (0, 7.80, 6.98)); g.tube([(0, 7.8, 7.0), (0, 7.8, 7.08)], .08, 0, 14); g.tube([(-.02, 7.8, 7.07), (.22, 7.72, 7.10)], [.04, .03], 0, 10); g.ball(.055, (.25, 7.71, 7.10)); g.obj('sash_latch', S['brass'], c, True, .008)
    # curtain rod, rings, curtains
    g = Geo(); g.tube([(-6.6, 6.98, 8.75), (6.6, 6.98, 8.75)], .075, 0, 14); [g.ball(.17, (s * 6.7, 6.98, 8.75), 0, 16, 10) for s in (-1, 1)]
    for s in (-1, 1): g.tube([(s * 5.9, 7.5, 8.6), (s * 5.9, 7.2, 8.6), (s * 5.9, 6.98, 8.68)], .05, 0, 8)
    g.obj('curtain_rod', S['brass'], c)
    for s in (-1, 1):
        nu, nv = 190, 90; U = np.linspace(0, 1, nu); V = np.linspace(0, 1, nv); P = np.zeros((nv, nu, 3)); tie = .60
        for j, v in enumerate(V):                          # v=0 top .. 1 bottom
            z = 8.62 - v * (8.62 - .05); k = math.exp(-((v - tie) / .13) ** 2); d2 = max(0, (v - tie) / (1 - tie)) ** .8
            a = 2.25 + .9 * (min(1, v / tie) ** 2.2) if v < tie else 3.15 + .28 * d2 - .0; b = 6.35 - (1.75 * (min(1, v / tie) ** 2.4) if v < tie else 1.75 - 1.05 * d2)
            a += .42 * (1 - abs(v - tie) / .6 if abs(v - tie) < .6 else 0); amp = (.15 + .06 * v) * (1 - .45 * k); a += (.48 * K_sm(v, .30, .62) if s > 0 else 0); b += (.25 * K_sm(v, .30, .62) if s > 0 else 0)   # right one is drawn aside for camera C
            f = U * 9.5 + .16 * np.sin(v * 5 + U * 7); w = np.sin(TAU * f) + .32 * np.sin(TAU * f * 2.07 + 1.3) + .25 * np.sin(TAU * U * 3.1 + v * 3)
            P[j, :, 0] = s * (a + (b - a) * (U + .010 * np.cos(TAU * f) * 1.4)); P[j, :, 1] = 7.04 - amp * w * .62 - .10 * k * np.sin(PI * U); P[j, :, 2] = z + .12 * k * (U - .5) + (.035 * np.sin(TAU * f) * (v > .97))
        g = Geo(); g.grid(P); g.obj('curtain_%s' % ('L' if s < 0 else 'R'), S['linen'], c)
        a = np.linspace(0, TAU, 30); zt = 8.62 - tie * 8.57; g = Geo()
        g.tube(np.stack([s * (4.1 + (.36 if s > 0 else 0) + .62 * np.cos(a)), 7.0 + .28 * np.sin(a), zt + .10 * np.cos(a) * 1.0], 1), .055, 0, 8); g.tube([(s * 4.62 + (.36 if s > 0 else 0), 6.9, zt + .05), (s * 4.66 + (.36 if s > 0 else 0), 6.80, zt - .3), (s * 4.64 + (.36 if s > 0 else 0), 6.80, zt - .75)], [.05, .06, .10], 0, 8); g.obj('curtain_tie', S['rope'], c)
        g = Geo()
        for x in np.linspace(2.4, 6.2, 9): t = np.linspace(0, TAU, 16); g.tube(np.stack([np.full(16, s * x), 6.98 + .13 * np.cos(t), 8.72 + .13 * np.sin(t)], 1), .018, 0, 6)
        g.obj('curtain_rings', S['brass'], c)

def garland(c):
    """Pine swag under the raised sash with lights, paper snowflakes on threads, lights round the casing."""
    p = np.concatenate([arc((-3.35, 7.28, 4.15), (0, 7.28, 4.0), .95, 24), arc((0, 7.28, 4.0), (3.35, 7.28, 4.15), .95, 24)[1:]]); q = np.random.default_rng(2)
    g = Geo(); g.tube(p, .035, 1, 6); needles(g, p, 5200, .34, 0, 3, 1.0, .0075)
    for i, b in enumerate(resample(p, .16)):
        d = np.array((q.uniform(-1, 1), q.uniform(-.7, .2), q.uniform(-1, .5))); d /= np.linalg.norm(d); t = b + np.outer(np.linspace(0, .36, 5), d); g.tube(t, .012, 1, 4); needles(g, t, 85, .22, 0, 50 + i, .8, .0075)
    for x in (-1.9, -.12, .15, 1.75):
        k = p[np.argmin(abs(p[:, 0] - x))]; pine_cone(g, k + np.array((0, -.12, -.18)), .42, .17, 2, int(x * 10) + 90, rot(PI + q.uniform(-.4, .4), q.uniform(-.4, .4), 0))
    for x in np.linspace(-2.9, 2.9, 15):
        k = p[np.argmin(abs(p[:, 0] - x))]; o = k + np.array((q.uniform(-.1, .1), -.14, q.uniform(-.16, .08)))
        for _ in range(3): g.ball(.05, o + q.normal(0, .045, 3), 4, 10, 7)
    g.obj('garland', [S['needle'], S['bark'], S['cone'], S['cone2'], S['berry']], c)
    w = p + np.stack([np.zeros(len(p)), -.12 + .10 * np.sin(np.arange(len(p)) * 1.1), .12 * np.cos(np.arange(len(p)) * .9)], 1); lights_string('garland_lights', w, .36, c, .05, 5)
    n = 60; z = np.linspace(.35, 7.55, n); left = np.stack([-3.62 + .13 * np.sin(z * 2.3), np.full(n, 7.30), z], 1); top = arc((-3.6, 7.28, 7.6), (3.6, 7.28, 7.6), .22, 60); right = left[::-1] * np.array((-1, 1, 1))
    lights_string('window_lights', np.concatenate([left, top, right]), .52, c, .058, 6)
    for i, (x, z, R, y, rz) in enumerate(((-2.42, 2.45, .27, 7.62, .3), (2.55, 2.72, .24, 7.62, -.25), (-1.75, 2.98, .19, 7.60, .5), (1.9, 3.12, .17, 7.60, .1))):
        g = Geo(); flake(g, R, 6, .012, 0, i); g.obj('paper_flake_%d' % i, S['paper'], c, False, 0, (x, y, z), (PI / 2, .2 * i, rz)); K.tube('flake_thread_%d' % i, [(x, y, z + R), (x, y, 3.75)], .004, S['paper'], c, res=1)

# ------------------------------------------------------------------ things on the desk
def props(c):
    q = np.random.default_rng(9); C = S['cloth']
    # stack of old books, clock on top (left, near the window)
    z = 0
    for i, (w, d, h, m, a) in enumerate(((2.1, 1.5, .34, 2, .10), (1.95, 1.45, .26, 1, -.06), (1.8, 1.3, .38, 0, .16), (1.6, 1.15, .22, 3, -.12))):
        book('book_%d' % i, w, d, h, (-4.25 + q.uniform(-.06, .06), 5.35 + q.uniform(-.05, .05), z), a, C[m], c); z += h + .003
    clock(c, (-4.2, 5.25, z), .35)
    book('book_lean', 1.7, 1.2, .24, (-5.9, 1.9, .003), 1.25, C[4], c); book('book_lean2', 1.5, 1.1, .2, (-5.85, 1.95, .248), 1.05, C[6], c)
    mug(c, (-2.62, 3.55, 0), 2.6)
    jar(c, (-5.35, 3.55, 0))
    candle(c, 'candle_L', (-2.55, 6.35, 0), .34, .62); candle(c, 'candle_R', (4.75, 6.35, 0), .36, .80); candle(c, 'candle_R2', (5.45, 6.0, 0), .28, .5)
    gift(c, (-5.3, -.75, 0), .35, 1.7, 1.35, 1.0); gift(c, (5.95, 4.7, 0), -.25, 1.25, 1.5, 1.7, 'b'); wool(c, (-3.55, .55, .48), .48)
    # tangerines
    tangerine(c, 'tang_0', (2.72, 4.25, .29), .32, (.1, .2, 0)); tangerine(c, 'tang_1', (3.32, 4.72, .27), .30, (.3, -.2, 1)); tangerine(c, 'tang_2', (3.12, 3.92, .28), .31, (-.2, .25, 2)); peeled(c, (2.25, 3.35, 0))
    twig(c, (-2.45, 1.95, .08), 2.55, 1.7, 1); twig(c, (2.55, 6.25, .08), .30, 1.7, 2); twig(c, (-1.75, 5.35, .07), 2.1, 1.35, 3)
    # matchbox with matches
    g = Geo(); g.box((.62, .40, .012), (0, 0, .006)); g.box((.62, .40, .012), (0, 0, .154)); g.box((.62, .012, .15), (0, -.2, .08)); g.box((.62, .012, .15), (0, .2, .08)); g.box((.44, .012, .09), (0, -.208, .08), 4)
    g.box((.60, .36, .10), (.20, 0, .07), 1); g.box((.30, .24, .004), (-.06, 0, .162), 2)
    for k in range(6): g.box((.022, .20, .004), (-.06, 0, .165), 1, rot(0, 0, PI * k / 6)) if k % 1 == 0 else None
    for i in range(3): a = (.3, 1.1, -.5)[i]; R = rot(0, 0, a); o = np.array((.75 + .13 * i, -.32 - .12 * i, .014)); g.box((.44, .022, .022), o, 1, R); g.ball(.026, o + R @ np.array((.22, 0, .004)), 3, 8, 6, (1.4, 1, 1), R)
    g.obj('matchbox', [S['mbox'], S['rawwood'], S['paper'], S['lead'], S['mstrike']], c, False, .006, (2.1, 1.35, 0), (0, 0, .5))
    # scissors and paper snowflakes that somebody was cutting
    for i, (x, y, R, m) in enumerate(((3.25, 2.05, .42, 'paper'), (2.75, 2.62, .30, 'paper'), (-3.2, 2.35, .36, 'paper'))):
        g = Geo(); flake(g, R, 6, .008, 0, 20 + i); g.obj('desk_flake_%d' % i, S[m], c, False, 0, (x, y, .008 + .004 * i), (.02, .01, i * .7))
    g = Geo()
    for s in (-1, 1):
        t = np.linspace(0, TAU, 20); g.tube(np.stack([-.42 + .15 * np.cos(t), s * .15 + .10 * np.sin(t), np.full(20, .035)], 1), .028, 1, 8); g.tube([(-.28, s * .10, .035), (0, 0, .035)], [.03, .035], 0, 8)
        P = np.array([[(0, -.045, .03 + .012 * s), (0, .045, .03 + .012 * s)], [(.4, -.03 - s * .05, .03 + .012 * s), (.4, .035 - s * .05, .03 + .012 * s)], [(.8, -.005 - s * .10, .03), (.8, .0 - s * .10, .03)]]); g.grid(P, 0)
    g.ball(.035, (0, 0, .05), 1, 10, 6, (1, 1, .5)); g.obj('scissors', [S['steel'], S['brass']], c, True, 0, (3.65, 1.25, 0), (0, 0, 2.0))
    # fairy lights spilled on the desk, left side
    u = np.linspace(0, 1, 90); x = -6.4 + 4.3 * u + .35 * np.sin(u * 17); y = 6.65 - .75 * u - .55 * np.sin(u * 11 + .5) * (1 - u * .3); lights_string('desk_lights', np.stack([x, np.clip(y, 5.95, 6.9) + .0 * x, .03 + .02 * np.sin(u * 40)], 1), .40, c, .052, 8, drop=.04)
    # letter / parchment and a small star of wood
    P = np.zeros((14, 10, 3)); a, b = np.meshgrid(np.linspace(-.75, .75, 14), np.linspace(-.5, .5, 10), indexing='ij'); P[..., 0] = a; P[..., 1] = b; P[..., 2] = .012 + .10 * np.clip((a - .35) / .4, 0, 1) ** 2 + .05 * np.clip((-b - .25) / .25, 0, 1) ** 2
    g = Geo(); g.grid(P); g.obj('letter', S['pages2'], c, True, 0, (-4.6, 1.85, .0), (0, 0, .5))

def clock(c, loc, rz):
    g = Geo(); R = .52; a = np.linspace(0, TAU, 49)[:-1]
    prof = [(.0, .24), (R * .8, .24), (R * .98, .16), (R, .05), (R, -.13), (R * 1.05, -.17), (R * 1.05, -.23), (R * .96, -.25), (R * .93, -.19)]
    P = np.array([[(r * math.cos(t), y, r * math.sin(t)) for r, y in prof] for t in np.r_[a, a[:1]]]); g.grid(P, 0)
    D = np.array([[(r * math.cos(t), -.17, r * math.sin(t)) for r in (0.001, R * .94)] for t in np.r_[a, a[:1]]]); g.grid(D[::-1], 1)
    for k in range(60):
        t = TAU * k / 60; b = k % 5 == 0; L = .075 if b else .03; r = R * .84 - L / 2; g.box((L, .006, .022 if b else .008), (r * math.cos(t), -.176, r * math.sin(t)), 2, rot(0, -t, 0))
    for t, L, w in ((PI / 2 + .55, .26, .034), (PI / 2 - 1.05, .37, .022)): g.box((L, .008, w), (L / 2 * .9 * math.cos(t), -.186, L / 2 * .9 * math.sin(t)), 2, rot(0, -t, 0))
    g.ball(.03, (0, -.19, 0), 0, 10, 6, (1, .5, 1))
    for s in (-1, 1):
        d = np.array((s * .55, 0, .83)); o = d * (R + .06); RR = np.array(Vector(d).to_track_quat('Z', 'Y').to_matrix())
        t = np.linspace(0, TAU, 25); b = np.linspace(0, PI / 2, 8); H = np.array([[(.21 * math.cos(y) * math.cos(x), .21 * math.cos(y) * math.sin(x), .15 * math.sin(y)) for y in b] for x in t]); g.grid(H @ RR.T + o, 0); g.ball(.03, o + d * .16, 0); g.tube([d * R * .9, o], .025, 0, 8)
        e = np.array((s * .56, -.02, -.80)); g.tube([e * R * .95, e * R * 1.30], [.035, .05], 0, 10); g.ball(.055, e * R * 1.30, 0)
    t = np.linspace(.15 * PI, .85 * PI, 16); g.tube(np.stack([.26 * np.cos(t), 0 * t, .74 + .16 * np.sin(t)], 1), .022, 0, 8); g.tube([(0, 0, R), (0, 0, R + .20)], .016, 0, 6); g.ball(.04, (0, 0, R + .2), 0)
    g.obj('alarm_clock', [S['brass'], S['dial'], S['lead']], c, True, 0, (loc[0], loc[1], loc[2] + .60), (-.02, 0, rz))

def mug(c, loc, rz):
    pr = [(0, 0), (.30, 0), (.35, .03), (.41, .22), (.43, .5), (.42, .82), (.415, .93), (.395, .955), (.37, .93), (.375, .8), (.38, .5), (.34, .12), (0, .10)]
    K.subsurf(K.lathe('mug', pr, S['glaze'], c, 48, loc), 1)
    t = np.linspace(-1.35, 1.35, 16); p = [(loc[0] + math.cos(rz) * (.38 + .30 * math.cos(x)), loc[1] + math.sin(rz) * (.38 + .30 * math.cos(x)), loc[2] + .50 + .27 * math.sin(x)) for x in t]
    K.tube('mug_handle', p, .055, S['glaze'], c); K.lathe('cocoa', [(0, .80), (.36, .80), (.385, .815)], S['cocoa'], c, 32, loc)
    g = Geo(); [g.box((.14, .14, .11), (loc[0] + x, loc[1] + y, loc[2] + .83), 0, rot(.1 * i, .15, i)) for i, (x, y) in enumerate(((-.12, .05), (.08, .13), (.05, -.14), (-.15, -.17), (.2, -.02)))]; K.subsurf(g.obj('marshmallows', S['paper'], c, True, .03), 1)
    lathe = K.lathe('coaster', [(0, .0), (.50, .0), (.52, .02), (.50, .04), (0, .04)], S['cork'], c, 40, (loc[0], loc[1], -.001))
    for n in ('mug', 'cocoa', 'marshmallows', 'mug_handle'): bpy.data.objects[n].location.z += .04

def jar(c, loc):
    K.lathe('enamel_jar', [(0, .0), (.38, .0), (.40, .03), (.40, 1.02), (.43, 1.05), (.41, 1.08), (.375, 1.04), (.375, .06), (0, .06)], S['enamel'], c, 40, loc); K.lathe('enamel_rim', [(.40, 1.01), (.437, 1.05), (.41, 1.088), (.37, 1.05)], S['navy'], c, 40, loc)
    q = np.random.default_rng(6); cols = ['pen_navy', 'pen_green', 'pen_ochre', 'rawwood', 'pen_navy', 'pen_green', 'pen_grey']
    for i in range(9):
        a = i * 2.4; t = q.uniform(.10, .22); L = q.uniform(1.45, 2.0); d = Vector((math.cos(a) * math.sin(t), math.sin(a) * math.sin(t), math.cos(t))); e = d.to_track_quat('X', 'Z').to_euler()
        pencil('jar_pencil_%d' % i, Vector(loc) + Vector((math.cos(a) * .10, math.sin(a) * .10, .08)) + d * L / 2, e, L, .042, S[cols[i % 7]], c)
    g = Geo(); g.tube([(0, 0, .1), (-.22, .05, 1.9)], [.03, .045], 0, 8); g.tube([(-.22, .05, 1.9), (-.245, .055, 2.1)], .055, 1, 10); g.tube([(-.245, .055, 2.1), (-.27, .06, 2.28), (-.30, .062, 2.46)], [.055, .075, .01], 2, 10); g.obj('brush', [S['oak'], S['brass'], S['bark']], c, loc=loc)

def candle(c, name, loc, R, H):
    K.lathe(name + '_glass', [(0, 0), (R * .92, 0), (R, .04), (R, H * 1.55), (R * .985, H * 1.58), (R * .95, H * 1.55), (R * .95, .09), (0, .09)], S['tumbler'], c, 40, loc)
    K.lathe(name + '_wax', [(0, .095), (R * .935, .095), (R * .935, H * .98), (R * .85, H), (R * .4, H * .965), (0, H * .955)], S['wax'], c, 40, loc)
    g = Geo(); g.tube([(0, 0, H * .95), (.01, 0, H + .09)], .010, 0, 6); g.obj(name + '_wick', S['lead'], c, loc=loc)
    u = np.linspace(0, 1, 16); K.lathe(name + '_flame', [(.062 * math.sin(PI * min(1, x ** .62)) * (1 - .25 * x) + 1e-4, .30 * x) for x in u], S['flame'], c, 18, (loc[0] + .01, loc[1], loc[2] + H + .05))

def gift(c, loc, rz, w, d, h, tag='a'):
    o = K.box('gift_%s' % tag, (w, d, h), (loc[0], loc[1], h / 2), S['kraft'] if tag == 'a' else S['kraft2'], c, .035, (0, 0, rz)); g = Geo(); r = .022; e = .012
    for s in (-.018, .018):
        g.tube([(-w / 2 - e, s, .0), (-w / 2 - e, s, h + e), (w / 2 + e, s, h + e), (w / 2 + e, s, 0)], r, 0, 6); g.tube([(s, -d / 2 - e, .0), (s, -d / 2 - e, h + e), (s, d / 2 + e, h + e), (s, d / 2 + e, 0)], r, 0, 6)
    for a, L in ((.5, .42), (2.7, .40), (3.9, .36), (5.7, .38)):
        t = np.linspace(0, 1, 14); lp = np.stack([np.cos(a + .55 * np.sin(TAU * t)) * L * np.sin(PI * t), np.sin(a + .55 * np.sin(TAU * t)) * L * np.sin(PI * t), h + .03 + .16 * np.sin(PI * t) ** 1.5], 1); g.tube(lp, r, 0, 6)
    g.ball(.06, (0, 0, h + .05), 0); g.tube([(0, 0, h + .04), (.25, -.3, h + .03), (.42, -.42, h + .02)], r, 0, 6); g.obj('gift_string_%s' % tag, S['twine'] if tag == 'a' else S['rope'], c, True, 0, (loc[0], loc[1], 0), (0, 0, rz))
    g = Geo()
    for a in (1.2, 1.75, 2.2): t = np.linspace((0, 0, h + .06), (.62 * math.cos(a), .62 * math.sin(a), h + .10), 6); g.tube(t, .013, 1, 5); needles(g, t, 150, .20, 0, int(a * 10), .8)
    g.obj('gift_sprig_%s' % tag, [S['needle'], S['bark']], c, True, 0, (loc[0], loc[1], 0), (0, 0, rz))

def wool(c, loc, R):
    q = np.random.default_rng(12); g = Geo(); g.ball(R * .94, (0, 0, 0), 0, 24, 14)
    for k in range(9):
        n = Vector(q.normal(size=3)).normalized(); u = n.orthogonal().normalized(); v = n.cross(u); w = 13
        for i in range(w):
            h = (i / (w - 1) - .5) * 1.1; r = math.sqrt(max(.05, 1 - h * h)) * R; t = np.linspace(0, TAU, 40); wob = .012 * np.sin(t * 5 + i)
            p = np.outer(np.cos(t), u) * r + np.outer(np.sin(t), v) * r + np.outer(np.full(40, h * R) + wob, n); p *= ((1.0 + .012 * k * .6) * R / np.linalg.norm(p, axis=1))[:, None]; g.tube(p, .026, 0, 5, False)
    g.obj('wool_ball', S['wool'], c, loc=loc); t = np.linspace(0, 1, 60)
    for a, b in (((-.7, .5, -.15), (.75, -.35, .55)), ((-.55, -.6, .0), (.55, .75, .62))): g = Geo(); g.tube([np.array(loc) + a, np.array(loc) + b], .028, 0, 10); g.ball(.06, np.array(loc) + b, 0); g.obj('needle_knit', S['rawwood'], c)

def tangerine(c, name, loc, R, r):
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=R)
    for v in bm.verts:
        a = math.atan2(v.co.y, v.co.x); rr = math.hypot(v.co.x, v.co.y) / R; v.co.z *= .84; v.co.z -= .07 * R * math.exp(-(rr / .22) ** 2) * (1 if v.co.z > 0 else -1); k = 1 + .012 * math.sin(a * 9) * rr; v.co.x *= k; v.co.y *= k
    K.from_bm(name, bm, S['tang'], c, True, loc, r); g = Geo()
    for i in range(5): a = TAU * i / 5; g.box((.07, .035, .012), (.03 * math.cos(a), .03 * math.sin(a), R * .80), 0, rot(0, .3, a))
    g.ball(.02, (0, 0, R * .82), 0); t = np.linspace(0, 1, 9); P = np.zeros((9, 3, 3))
    for i, x in enumerate(t):
        w = .10 * math.sin(PI * x ** .8) + .002
        for j in range(3): P[i, j] = (.03 + .36 * x, (j - 1) * w, R * .82 + .10 * math.sin(x * 2.4) - .02 * (j != 1))
    g.grid(P, 0); g.obj(name + '_leaf', S['leaf'], c, loc=loc, rot=r)

def peeled(c, loc):
    g = Geo(); n = 10
    for i in range(n):
        a = TAU * i / n; w = TAU / n * .47; dr = .03 if i not in (0, 1) else .30; dz = 0; P = np.zeros((9, 7, 3))
        for x in range(9):
            ph = PI * x / 8
            for y in range(7): b = (y / 6 * 2 - 1); r = .27 * math.sin(ph) * (1 - .18 * b * b); P[x, y] = ((r + .008) * math.cos(b * w), (r + .008) * math.sin(b * w), .235 - .235 * math.cos(ph) * .98 + .02)
        if dr < .1: R = rot(0, 0, a); o = np.array((math.cos(a) * dr, math.sin(a) * dr, 0))
        else: R = rot(0, 0, 2.2 + 1.9 * i) @ rot(PI / 2, 0, 0) @ rot(0, 0, -.35); o = np.array(((.62, .12), (.42, .48))[i] + (.115,)) - R @ np.array((.13, 0, .25)) * (1, 1, 0)   # two segments lie beside it
        g.grid(P @ R.T + o, 0)
        S1 = np.stack([P[:, 0], np.stack([np.zeros(9), np.zeros(9), P[:, 0, 2]], 1)], 1); S2 = np.stack([np.stack([np.zeros(9), np.zeros(9), P[:, 0, 2]], 1), P[:, 6]], 1); g.grid(S1[:, ::-1] @ R.T + o, 0); g.grid(S2[:, ::-1] @ R.T + o, 0)
    g.obj('tang_peeled', S['pulp'], c, loc=loc, rot=(0, 0, .4)); g = Geo(); q = np.random.default_rng(8)
    for k, (x, y, a) in enumerate(((.50, -.30, .3), (.05, -.55, 2.0), (-.42, -.32, 4.0))):
        P = np.zeros((9, 7, 3))
        for i in range(9):
            for j in range(7):
                u, v = i / 8 * 2 - 1, j / 6 * 2 - 1; w = math.sqrt(max(0, 1 - u * u)) * .9 + .06; px, py = u * .30, v * w * .19; P[i, j] = (px, py, .02 + 1.7 * (px * px + py * py) + .03 * math.sin(u * 5 + k))
        R = rot(0, 0, a); g.grid(P @ R.T + (x, y, 0), 0); T = P.copy(); T[..., 2] += .025; g.grid(T[::-1] @ R.T + (x, y, 0), 1)
    g.obj('tang_peel', [S['tang'], S['pith']], c, loc=loc)

def twig(c, loc, a, L, seed):
    q = np.random.default_rng(seed); g = Geo(); d = np.array((math.cos(a), math.sin(a), 0)); s = np.array((-d[1], d[0], 0)); t = np.linspace(0, 1, 14)[:, None]
    p = d * L * (t - .5) + s * .10 * np.sin(t * 4) + np.array((0, 0, 1)) * (.02 + .07 * t); g.tube(p, np.linspace(.034, .014, 14), 1, 7); needles(g, p, int(620 * L), .30, 0, seed, .75, .0085)
    for k in range(6):
        i = 2 + 2 * k; sg = 1 if k % 2 else -1; b = p[i] + np.linspace(0, 1, 7)[:, None] * (d * .75 + s * sg * .62 + np.array((0, 0, .05))) * (.62 - .06 * k); g.tube(b, .013, 1, 5); needles(g, b, 270, .25, 0, seed * 10 + k, .75, .0085)
    v = np.concatenate(g.v); lo = -loc[2] + .006
    for A in g.v: A[:, 2] = np.where(A[:, 2] < lo, lo + (A[:, 2] - lo) * .02, A[:, 2])
    pine_cone(g, d * L * -.26 + s * .30 + np.array((0, 0, .12)), .50, .20, 2, seed, rot(PI / 2 - .1, 0, .75)); pine_cone(g, d * L * -.44 + s * -.16 + np.array((0, 0, .10)), .42, .18, 2, seed + 5, rot(PI / 2 - .15, 0, 2.2))
    g.obj('pine_twig_%d' % seed, [S['needle'], S['bark'], S['cone'], S['cone2']], c, loc=loc)

# ------------------------------------------------------------------ the room behind
def room(c):
    W = S['wains']; paper = S['wallpaper']
    K.box('floor', (48, 48, .4), (0, -16.3, -7.7), S['floor'], c, 0); K.box('ceiling', (49, 49, .5), (0, -16, 17.2), S['stuccoin'], c, 0)
    for y in (-34, -24, -14, -4): K.box('ceil_beam', (48, 1.1, 1.2), (0, y, 16.4), S['oakx'], c, .08)
    K.box('wall_W', (.5, 48, 25), (-24.25, -16.3, 4.8), paper, c, 0); K.box('wall_E', (.5, 48, 25), (24.25, -16.3, 4.8), paper, c, 0); K.box('wall_N', (49, .5, 25), (0, -40.25, 4.8), paper, c, 0)
    for n, s, l in (('L', (20.65, .5, 25), (-13.68, 7.76, 4.8)), ('R', (20.65, .5, 25), (13.68, 7.76, 4.8)), ('T', (6.8, .5, 10.3), (0, 7.76, 12.2)), ('B', (6.8, .5, 7.2), (0, 7.76, -3.95))): K.box('wall_S_' + n, s, l, paper, c, 0)
    # wainscot: frame and panel, chair rail, skirting
    def wains(name, L, loc, rz, skip=None):
        g = Geo(); n = max(1, int(L / 3.1)); w = L / n; g.box((L, .16, 8.6), (0, 0, -3.2)); g.box((L, .34, .22), (0, .10, 1.2)); g.box((L, .26, .12), (0, .06, 1.02)); g.box((L, .26, .9), (0, .06, -7.05))
        for i in range(n): x = -L / 2 + w * (i + .5); g.box((w - .75, .12, 6.4), (x, .09, -3.0)); g.box((w - 1.15, .12, 6.0), (x, .14, -3.0))
        g.obj(name, W, c, True, .035, loc, (0, 0, rz))
    wains('wains_W', 47, (-23.95, -16.3, 0), -PI / 2); wains('wains_N', 47, (0, -39.95, 0), 0); wains('wains_E', 47, (23.95, -16.3, 0), PI / 2); wains('wains_SL', 19.2, (-14.1, 7.45, 0), PI); wains('wains_SR', 19.2, (14.1, 7.45, 0), PI)
    fireplace(c); xmas(c); armchair(c); bookcase(c, (-22.2, -19, -7.5), PI / 2); bookcase(c, (3.2, -38.7, -7.5), PI, 7.5, 2)
    # frames on walls
    q = np.random.default_rng(21)
    def frame(name, w, h, loc, rz, k):
        g = Geo(); b = .32
        g.box((w, .22, b), (0, 0, h / 2)); g.box((w, .22, b), (0, 0, -h / 2)); g.box((b, .22, h + b), (w / 2, 0, 0)); g.box((b, .22, h + b), (-w / 2, 0, 0)); g.box((w, .05, h), (0, .06, 0), 1); g.box((w * .72, .06, h * .70), (0, .035, 0), 2)
        g.obj(name, [S['frame%d' % (k % 2)], S['matte'], S['art%d' % (k % 3)]], c, True, .05, loc, (0, 0, rz))
    frame('frame_0', 4.6, 3.4, (-23.85, -8.8, 5.6), PI / 2, 0); frame('frame_1', 2.6, 3.2, (-23.85, -4.4, 6.6), PI / 2, 1); frame('frame_2', 3.0, 2.3, (-23.85, 1.4, 5.0), PI / 2, 2); frame('frame_3', 2.2, 2.8, (-23.85, 4.9, 5.9), PI / 2, 3)
    frame('frame_4', 4.4, 5.6, (-5.0, -39.85, 7.2), PI, 1); frame('frame_5', 2.4, 3.0, (-8.6, 7.38, 5.2), 0, 2); frame('frame_6', 2.0, 2.0, (-11.6, 7.38, 4.4), 0, 0); frame('frame_7', 3.0, 3.8, (18.5, -39.85, 6.4), PI, 2)
    # sideboard with lamp, plant and books at the west wall
    g = Geo(); g.box((3.0, 9.4, .28), (0, 0, 6.6)); g.box((2.7, 9.0, 5.4), (0, 0, 3.7))
    for i in range(3): g.box((.16, 2.7, 4.6), (1.38, (i - 1) * 2.95, 3.7)); g.ball(.14, (1.55, (i - 1) * 2.95 + .9, 3.7), 1)
    for a in (-1, 1): [g.box((.35, .35, 1.1), (b * 1.1, a * 4.1, .5)) for b in (-1, 1)]
    g.obj('sideboard', [S['oak'], S['brass']], c, True, .05, (-22.3, -2.6, -7.5))
    zt = -.76; lamp(c, (-22.2, -5.4, zt)); g = Geo()
    for i in range(7): g.box((1.6, .34 + .05 * (i % 3), 2.0 + .3 * math.sin(i * 3)), (0, i * .43, 1.05 + .15 * math.sin(i * 3)), i % 5)
    g.obj('side_books', S['cloth'][:5], c, True, .03, (-22.3, -1.9, zt)); plant(c, (-22.2, 1.4, zt))
    lights_string('wall_lights_W', np.concatenate([arc((-23.6, -13, 4.2), (-23.6, -6, 4.0), 1.0, 20), arc((-23.6, -6, 4.0), (-23.6, 1.5, 4.0), 1.1, 20)[1:], arc((-23.6, 1.5, 4.0), (-23.6, 7.0, 4.4), .8, 16)[1:]]), 1.25, c, .10, 14, .03, mats=[S['wire'], S['bulbfar'], S['bulbfar']])
    K.lathe('rug', [(0, 0), (10.5, 0), (10.6, .12), (10.4, .22), (0, .22)], S['rug'], c, 64, (-3, -20, -7.5))

def lamp(c, loc):
    K.lathe('lamp_base', [(0, 0), (.75, 0), (.78, .1), (.4, .25), (.55, .7), (.75, 1.2), (.62, 1.75), (.22, 2.1), (.12, 2.3), (.12, 3.0), (0, 3.0)], S['glaze'], c, 32, loc); K.lathe('lamp_shade', [(1.55, 2.5), (.95, 4.3), (.92, 4.3), (1.52, 2.5)], S['shade'], c, 40, loc)

def plant(c, loc):
    K.lathe('plant_pot', [(0, 0), (.6, 0), (.8, 1.1), (.86, 1.15), (.86, 1.3), (.74, 1.3), (.7, 1.0), (0, 1.0)], S['clay'], c, 28, loc); q = np.random.default_rng(3); g = Geo()
    for i in range(38):
        a = q.uniform(0, TAU); L = q.uniform(1.2, 2.4); up = q.uniform(.5, 1.4); n = 7; P = np.zeros((n, 3, 3)); s = np.array((-math.sin(a), math.cos(a), 0))
        for k in range(n):
            u = k / (n - 1); w = .24 * math.sin(PI * min(1, u * .95 + .05)) ; p = np.array((math.cos(a) * L * u * .8, math.sin(a) * L * u * .8, 1.1 + L * up * u - L * .8 * u * u))
            for j in range(3): P[k, j] = p + s * w * (j - 1) + np.array((0, 0, .06 * (j != 1)))
        g.grid(P)
    g.obj('plant', S['leaf'], c, loc=loc)

def bookcase(c, loc, rz, W=11, seed=1):
    q = np.random.default_rng(seed); g = Geo(); H = 17; D = 2.2; n = 6
    for s in (-1, 1): g.box((.35, D, H), (s * W / 2, 0, H / 2))
    g.box((W + .7, D + .3, .4), (0, 0, H)); g.box((W, .12, H), (0, D / 2, H / 2)); b = Geo(); col = S['cloth']
    for k in range(n):
        z = .5 + k * (H - .6) / n; g.box((W, D, .22), (0, 0, z)); x = -W / 2 + .35; hh = (H - .6) / n
        while x < W / 2 - .6:
            if q.random() < .09: x += q.uniform(.6, 1.5); continue
            w = q.uniform(.22, .55); h = hh * q.uniform(.58, .86); b.box((w - .02, 1.45, h), (x + w / 2, -.15 + q.uniform(-.1, .1), z + .12 + h / 2), int(q.integers(0, 8)), rot(0, .12, 0) if q.random() < .07 else None); x += w
    g.obj('bookcase', S['oak'], c, True, .04, loc, (0, 0, rz)); b.obj('bookcase_books', col, c, True, .03, loc, (0, 0, rz))

def fireplace(c):
    q = np.random.default_rng(5); x0 = -15; g = Geo(); y = -38.6      # stones round the opening
    for k in range(13):
        z = -7.5 + k * .84; off = .5 * (k % 2)
        for i in range(-1, 8):
            x = -6 + (i + off) * 1.65; w = 1.65 * q.uniform(.95, 1)
            if abs(x + .82) > 5.9: continue
            if abs(x + .82) < 3.2 and z < 1.0: continue
            g.box((w - .10, 2.4 + q.uniform(-.15, .15), .76), (x0 + x + .82, y, z + .4), int(q.integers(0, 3)))
    g.obj('fireplace_stone', [S['stone0'], S['stone1'], S['stone2']], c, True, .10)
    g = Geo(); g.box((11.6, 2.2, 10.8), (x0, y - .3, -2.0)); g.obj('fireplace_mortar', S['stone2'], c, False)
    # opening as a glowing niche in front of the mortar block
    g = Geo(); g.box((6.4, .3, 8.6), (x0, y + .95, -3.2)); g.obj('fire_niche', S['soot'], c, False)
    K.box('mantel', (13.2, 3.4, .65), (x0, y + .3, 3.75), S['oakx'], c, .10); K.box('mantel2', (12.4, 2.9, .4), (x0, y + .2, 3.25), S['oakx'], c, .08); K.box('chimney', (8.6, 2.2, 13), (x0, -39.2, 10.6), S['stuccoin'], c, .1)
    g = Geo()                                                          # flames as layered tongues
    for i in range(16):
        x = x0 + q.uniform(-2.0, 2.0); h = q.uniform(1.2, 3.6) * (1 - abs(x - x0) / 4); n = 8; P = np.zeros((n, 3, 3)); ph = q.uniform(0, 6)
        for k in range(n):
            u = k / (n - 1); w = .42 * (1 - u) ** .7 * (.4 + 1.6 * min(1, u * 3)); cx = x + .22 * math.sin(u * 5 + ph)
            for j in range(3): P[k, j] = (cx + w * (j - 1), y + 1.35 + .4 * q.random() + .12 * (j == 1), -5.6 + h * u)
        g.grid(P, i % 2)
    g.obj('fire_flames', [S['fire'], S['fire2']], c); g = Geo()
    for a, z, b in ((-.12, -6.2, 0), (.15, -5.9, .5), (.02, -5.3, .2)): d = np.array((math.cos(a), 0, math.sin(a))); o = np.array((x0, y + 1.6 + b, z)); g.tube([o - d * 2.3, o + d * 2.3], .42, 0, 10)
    g.obj('fire_logs', S['bark'], c); g = Geo()                         # mantel dressing
    for x, h in ((-5.2, 1.5), (-4.5, 2.1), (4.4, 1.8), (5.2, 1.2), (3.7, 1.1)): g.tube([(x0 + x, y + .8, 4.05), (x0 + x, y + .8, 4.05 + h)], .24, 0, 12); g.ball(.14, (x0 + x, y + .8, 4.35 + h), 1, 10, 8, (1, 1, 2))
    g.obj('mantel_candles', [S['wax'], S['bulbfar']], c); p = np.concatenate([arc((x0 - 6.2, y + 2.05, 4.0), (x0, y + 2.05, 3.9), 1.0, 20), arc((x0, y + 2.05, 3.9), (x0 + 6.2, y + 2.05, 4.0), 1.0, 20)[1:]])
    g = Geo(); needles(g, p, 2600, .85, 0, 6, 1.1, .03); g.obj('mantel_garland', [S['needle']], c); lights_string('mantel_lights', p + np.array((0, .3, 0)), .75, c, .11, 15, .03, mats=[S['wire'], S['bulbfar'], S['bulbfar']])
    for i, x in enumerate((-2.6, 0, 2.7)):                              # stockings, muted
        g = Geo(); g.tube([(0, 0, 0), (0, 0, -1.7), (.12, 0, -2.3), (.65, 0, -2.65), (1.1, 0, -2.7)], [.42, .42, .46, .42, .30], 0, 12); g.tube([(0, 0, .25), (0, 0, -.35)], .50, 1, 12); g.obj('stocking_%d' % i, [S['cloth'][(0, 6, 5)[i]], S['wool2']], c, loc=(x0 + x, y + 1.95, 2.9))

def xmas(c):
    loc = (10.2, -22.0, -7.5); H, R = 19.5, 6.6; g = Geo(); fir(g, H, R, 7, 24, 15, 6, 0, .10, 1, .22); o = g.obj('xmas_tree', [S['xneedle'], S['bark']], c, loc=loc); q = np.random.default_rng(14)
    n = 170; g = Geo(); b = Geo(); path = []
    for i in range(n):
        u = (i + .5) / n; a = TAU * 11 * u; z = H * (.12 + .82 * u); r = R * (1 - (.12 + .82 * u)) ** .85 * q.uniform(.86, 1.0) + .15; p = np.array((r * math.cos(a), r * math.sin(a), z - .25 * r)); path.append(p); g.ball(.115 * q.uniform(.9, 1.2), p, 1 if i % 4 else 2, 8, 6)
    g.tube(np.array(path), .025, 0, 4); g.obj('xmas_lights', [S['wire'], S['bulbfar'], S['bulb2']], c, loc=loc)
    for i in range(64):
        u = q.uniform(.12, .9); a = q.uniform(0, TAU); r = R * (1 - u) ** .85 * q.uniform(.82, .98); s = .36 * q.uniform(.7, 1.15) * (1.15 - .5 * u); p = (r * math.cos(a), r * math.sin(a), H * u - .3 * r - s); b.ball(s, p, i % 4, 18, 12); b.tube([(p[0], p[1], p[2] + s * .95), (p[0], p[1], p[2] + s * 1.2)], s * .22, 0, 8)
    b.obj('xmas_baubles', [S['gilt'], S['baub1'], S['baub2'], S['baub3']], c, loc=loc); g = Geo()
    for k in range(5):
        a = PI / 2 + TAU * k / 5; e = TAU / 10; f = lambda r, t: (r * math.cos(t), 0, r * math.sin(t)); g.add([(0, .22, 0), (0, -.22, 0), f(1.05, a), f(.42, a + e), f(.42, a - e)], [(0, 2, 3), (0, 4, 2), (1, 3, 2), (1, 2, 4)], 0)
    g.obj('xmas_star', S['starm'], c, False, 0, (loc[0], loc[1], loc[2] + H + .6)); 
    for i, (x, y, w, h, m) in enumerate(((-3.2, 3.8, 3, 2.2, 'kraft'), (.4, 5.2, 2.2, 3.0, 'cloth0'), (3.4, 4.0, 2.6, 1.8, 'cloth6'))): K.box('tree_gift_%d' % i, (w, w * .8, h), (loc[0] + x, loc[1] + y, -7.5 + h / 2), S['kraft'] if m == 'kraft' else S['cloth'][int(m[-1])], c, .06, (0, 0, i * .5))

def armchair(c):
    loc = (-13.5, -17.5, -7.5); rz = 2.55; m = S['velvet']; P = [((6.0, 5.2, 1.6), (0, 0, 2.6), 0), ((5.0, 4.4, 1.3), (0, .4, 3.9), 0), ((1.35, 5.2, 4.2), (-3.0, 0, 3.4), 0), ((1.35, 5.2, 4.2), (3.0, 0, 3.4), 0), ((6.0, 1.5, 8.2), (0, -2.5, 6.4), -.14), ((1.2, 1.9, 4.4), (-2.9, -1.9, 8.2), -.1), ((1.2, 1.9, 4.4), (2.9, -1.9, 8.2), -.1)]
    T = Matrix.Translation(loc) @ Matrix.Rotation(rz, 4, 'Z')
    for i, (s, l, rx) in enumerate(P): o = K.box('armchair_%d' % i, s, (0, 0, 0), m, c, .42); o.modifiers['bev'].segments = 6; o.matrix_world = T @ Matrix.Translation(l) @ Matrix.Rotation(rx, 4, 'X')
    for x in (-2.5, 2.5):
        for y in (-2.4, 2.1): o = K.lathe('armchair_leg', [(0, 0), (.16, 0), (.3, 1.9), (0, 1.9)], S['oak'], c, 14); o.matrix_world = T @ Matrix.Translation((x, y, 0))
    n, k = 60, 40; A = np.zeros((n, k, 3))                                 # knitted throw over the back and seat
    prof = np.array([(-3.55, 5.0), (-3.6, 8.0), (-3.4, 10.4), (-2.6, 11.0), (-1.9, 10.5), (-1.75, 8.0), (-1.5, 5.6), (-.8, 4.85), (.8, 4.75), (2.4, 4.7), (2.95, 4.2), (3.0, 3.2)]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]; u = np.linspace(0, d[-1], n)
    for j in range(k):
        x = -1.7 + 2.9 * j / (k - 1); A[:, j, 0] = x + .10 * np.sin(u * 1.3); A[:, j, 1] = np.interp(u, d, prof[:, 0]) + .05 * np.sin(x * 5); A[:, j, 2] = np.interp(u, d, prof[:, 1]) + .06 * np.sin(x * 4 + u)
    g = Geo(); g.grid(A); o = g.obj('blanket', S['knit'], c); o.matrix_world = T; s = o.modifiers.new('sol', 'SOLIDIFY'); s.thickness = .16

# ------------------------------------------------------------------ outside
def ground_z(x, y):
    """Snow surface outside (vectorised). Top about -11 round (0,12), a bank against the wall, a crest in the foreground of shot D."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    z = -11.05 + .42 * np.exp(-((x) ** 2 / 9 + (y - 12.0) ** 2 / 5)) + 1.15 * np.exp(-((y - 8.4) / 1.5) ** 2) * (.72 + .35 * K.noise(x * .45, 1.7, 3)) - .30 * np.exp(-((x - 1.5) ** 2 / 14 + (y - 14.6) ** 2 / 1.6))
    # foreground crest of shot D: a wind lip, steep on the house side, soft towards the camera
    yc = 15.75 + .30 * np.sin(x * .8 + .6); d = y - yc; lip = np.where(d < 0, np.exp(-(d / .55) ** 2), np.exp(-(d / 1.9) ** 2)); hx = .50 + .85 * np.exp(-((x - 3.3) / 1.3) ** 2) + .50 * np.exp(-((x + 1.6) / 1.5) ** 2)
    z += 1.0 * hx * lip + .75 * np.exp(-((x + 5.0) / 2.2) ** 2 - ((y - 13.4) / 1.5) ** 2)
    near = np.exp(-((y - 13) / 14) ** 2 - (x / 20) ** 2)
    def dune(u): q = u - np.floor(u); e = lambda k: k * k * (3 - 2 * k); return np.where(q < .72, e(np.clip(q / .72, 0, 1)), 1 - e(np.clip((q - .72) / .28, 0, 1)))    # long windward face, steep lee to +x
    w1 = .55 * K.noise(x * .42, y * .42, 27); u1 = (.80 * x + .62 * y) / 2.35 + w1; u2 = (.95 * x + .25 * y) / .62 + 1.6 * w1 + .5 * K.noise(x, y, 30)
    m = np.clip(.62 + .55 * K.noise(x * .5 + 3, y * .5, 28), .15, 1)
    z += near * (.16 * K.noise(x * .55, y * .8, 6) + .50 * m * (dune(u1) - .5) + .055 * m * (dune(u2) - .5) + .02 * K.noise(x * 3.2 + y, y * 2.5, 7))
    k = np.clip((np.hypot(x, y - 12.07) - 1.0) / 1.0, 0, 1); k = k * k * (3 - 2 * k); z = z * k + (-11.0 + .015 * K.noise(x * 3, y * 3, 7)) * (1 - k)         # level place for the crater
    far = np.clip((y - 26) / 60, 0, 1); z += far * (1.6 * K.noise(x * .035, y * .035, 9)) + np.clip((np.hypot(x * .8, y) - 90) / 170, 0, 1) ** 1.3 * (12.5 + 4.5 * K.noise(x * .016, y * .010, 15))
    return z

def outside(c):
    q = np.random.default_rng(31); st, B, Bz = S['stucco'], S['beam'], S['beamz']
    for n, s, l in (('L', (26.8, .5, 34), (-16.6, 8.15, 5)), ('R', (26.8, .5, 34), (16.6, 8.15, 5)), ('T', (6.8, .5, 15), (0, 8.15, 14.55)), ('B', (6.8, .5, 11.7), (0, 8.15, -6.2))): K.box('facade_' + n, s, l, st, c, 0)
    def hb(x0, x1, z, h=.75): L = x1 - x0; K.box('beam_h', (L, .46 + q.uniform(0, .05), h), ((x0 + x1) / 2, 8.5, z), B, c, .06, (0, q.uniform(-.003, .003), 0))
    def vb(x, z0, z1, w=.75): K.box('beam_v', (w, .40 + q.uniform(0, .05), z1 - z0), (x, 8.48, (z0 + z1) / 2), Bz, c, .06, (0, q.uniform(-.006, .006), 0))
    hb(-30, 30, -1.25, .7); hb(-30, 30, -7.6, .85); hb(-30, 30, 8.1, .8)
    for x in (-6.4, 6.4, -12.5, 12.5, -20, 20, -27, 27): vb(x, -1.0, 7.8)
    for x in (-3.6, 3.4, -9.6, 9.8, -16, 16, -23, 23): vb(x, -7.3, -1.6)
    for x, a in ((-6.6, .55), (6.6, -.55), (12.8, .6), (-12.8, -.6)): K.box('beam_d', (.6, .36, 6.6), (x, 8.46, -4.45), Bz, c, .05, (0, a, 0))
    # stone plinth
    g = Geo(); z = -7.95
    while z > -12.2:
        h = q.uniform(.55, .95); x = -14.0 - q.uniform(0, 1)
        while x < 14:
            w = q.uniform(.6, 1.9) * (.75 + h * .4); split = h > .8 and w < 1.1 and q.random() < .5
            for zz, hh in (((z - h * .27, h * .5), (z - h * .77, h * .42)) if split else ((z - h / 2, h),)):
                y0 = 8.35 + q.uniform(-.08, .16); A = np.array([(a * (w - .10) / 2, b * .42, e * (hh - .10) / 2) for e in (-1, 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) + q.normal(0, .045, (8, 3)) * (1, .8, 1)
                g.add(A + (x + w / 2, y0, zz), [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], int(q.integers(0, 4)))
            x += w
        z -= h
    K.box('plinth_mortar', (28, .4, 5), (0, 8.42, -10), S['stone2'], c, 0)
    g.obj('plinth', [S['xstone%d' % i] for i in range(4)], c, True, .12, seg=3)
    # outer casing of the window, sill nose, shutters
    g = Geo()
    for s in (-1, 1): g.box((.42, .22, 7.5), (s * 3.42, 8.52, 3.5))
    g.box((7.6, .30, .5), (0, 8.55, 7.3)); g.box((7.9, .55, .14), (0, 8.62, 7.6)); g.box((7.3, .75, .22), (0, 8.72, -.24)); g.box((6.9, .45, .20), (0, 8.60, -.43))
    for x in (-2.6, 2.6): g.box((.22, .45, .55), (x, 8.62, -.75))
    g.obj('window_casing_out', S['white'], c, True, .03)
    for s in (-1, 1):
        g = Geo(); w, h = 2.15, 7.2
        for x in (-1, 1): g.box((.26, .16, h), (x * (w / 2 - .13), 0, 0))
        for z in (-h / 2 + .15, 0, h / 2 - .15): g.box((w, .16, .32), (0, 0, z))
        for z in np.arange(-h / 2 + .45, h / 2 - .4, .235):
            if abs(z) > .22: g.box((w - .5, .05, .24), (0, 0, z), 0, rot(.65, 0, 0))
        for z in (-2.6, 2.6): g.box((.7, .03, .16), (-s * (w / 2 - .3), .10, z), 1)
        g.obj('shutter_%s' % ('L' if s < 0 else 'R'), [S['shut'], S['iron']], c, True, .02, (s * 4.75, 8.72, 3.55), (0, 0, s * .10)); snowcap('snow_shutter', s * 4.75 - 1.05, s * 4.75 + 1.05, 8.62, 8.86, 7.15, .22, c, 40 + s, over=.02)
    snowcap('snow_beam', -14, -.0, 8.38, 8.74, -.90, .20, c, 50, .12, .04); snowcap('snow_beam', .0, 14, 8.38, 8.74, -.90, .22, c, 51, .12, .04); snowcap('snow_plinth', -14, 14, 8.38, 8.85, -7.17, .24, c, 52, .12, .05); snowcap('snow_hood', -3.95, 3.95, 8.4, 8.92, 7.66, .42, c, 53)
    icicles('icicles_sill', [(x, 9.02 + q.uniform(-.05, .02), -.34, .55 + .9 * (abs(x) > 1.3)) for x in np.r_[np.linspace(-3.5, -.9, 13), np.linspace(1.0, 3.5, 12)] + q.uniform(-.07, .07, 25)], c, 3)
    icicles('icicles_hood', [(x, 8.86, 7.55, 1.1) for x in np.linspace(-3.8, 3.8, 19) + q.uniform(-.1, .1, 19)], c, 4); icicles('icicles_beam', [(x, 8.70, -1.58, .8) for x in np.r_[np.linspace(-7.5, -3.9, 13), np.linspace(3.9, 8, 13)] + q.uniform(-.1, .1, 26)], c, 5)
    lantern(c, (-4.95, 9.55, -3.6)); woodpile(c); sled(c); ivy(c)
    # snow ground: fine near the house, coarse far away
    xs = np.concatenate([-np.geomspace(300, 14, 46), np.linspace(-13.5, 13.5, 260), np.geomspace(14, 300, 46)]); ys = np.concatenate([np.linspace(8.3, 23, 160), np.geomspace(23.4, 420, 70)]); X, Y = np.meshgrid(xs, ys, indexing='ij')
    P = np.stack([X, Y, ground_z(X, Y)], -1); g = Geo(); g.grid(P[:, ::-1]); g.obj('snow_ground', S['snowfar'], c)
    # firs: three models, instanced
    mods = []
    for i, (h, r, wh, pr, tw) in enumerate(((30, 9.5, 25, 15, 5), (24, 7.6, 22, 14, 4), (36, 9.8, 29, 14, 4))):
        g = Geo(); fir(g, h, r, 60 + i, wh, pr, tw, 0, .06, 1, .42, 1.75); o = g.obj('fir_model_%d' % i, [S['fir'], S['bark']], c); mods.append(o.data); bpy.data.objects.remove(o)
    spots = [(-15, 52, .52), (-24, 57, .66), (-33, 60, .74), (-44, 50, .70), (11.5, 58, .50), (19, 54, .62), (26, 66, .75), (37, 62, .85), (52, 58, .9), (-54, 38, .72), (-66, 46, .80), (-72, 30, .74), (-86, 52, .9), (-60, 62, .8), (-40, 78, .8), (60, 36, .9), (-7.5, 88, .5), (5, 96, .55)]
    for k in range(120):
        d = q.uniform(105, 250); a = q.uniform(-1.42, 1.42)
        if abs(math.degrees(a)) < 8 and d < 175: continue
        spots.append((d * math.sin(a), d * math.cos(a), q.uniform(.5, .95)))
    for i, (x, y, s) in enumerate(spots): o = bpy.data.objects.new('fir_%03d' % i, mods[i % 3]); o.location = (x, y, float(ground_z(x, y)) - .6); s *= q.uniform(.92, 1.08); o.scale = (s, s, s * q.uniform(.95, 1.12)); o.rotation_euler = (0, 0, q.uniform(0, 6)); K.link(o, c)
    cottages(c)
    # dusk dome
    m = M('r_sky'); geo = m.n('ShaderNodeNewGeometry'); nv = m.n('ShaderNodeVectorMath', dict(operation='NORMALIZE')); m.l(geo, 'Position', nv, 0); sp = m.n('ShaderNodeSeparateXYZ'); m.l(nv, 0, sp, 0)
    mp = m.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1.6, 1.6, 7); m.l(nv, 0, mp, 0); n = m.n('ShaderNodeTexNoise', Scale=1.4, Detail=6.0, Roughness=.55, Distortion=.4); m.l(mp, 0, n, 'Vector')
    a = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); a.inputs[1].default_value = .22; m.l(n, 'Fac', a, 0); ad = m.n('ShaderNodeMath', dict(operation='ADD')); m.l(sp, 'Z', ad, 0); ad.inputs[1].default_value = -.11; m.l(ad, 0, a, 2)
    r = m.ramp([(0, srgb('#d3c4dc')), (.05, srgb('#bcc4ea')), (.13, srgb('#8fabe0')), (.27, srgb('#5d80c4')), (.6, srgb('#2c4a90')), (1, srgb('#1a3068'))], a, 0); e = m.n('ShaderNodeEmission', Strength=.62); m.l(r, 'Color', e, 'Color'); m.surf(e); m.mat.cycles.emission_sampling = 'NONE'
    o = K.sphere('sky_dome', 460, (0, 0, 0), m.mat, c, 64, 32)

def cottages(c):
    """A few far away houses with warm windows, a hint of the town."""
    q = np.random.default_rng(77); g = Geo()
    for x, y, s, a in ((-29, 126, 1.0, .3), (-36, 146, 1.1, -.2), (30, 132, 1.05, .5), (39, 150, 1.1, -.3), (4, 168, 1.1, .1), (-62, 150, 1.2, .2), (-88, 120, 1.2, .8), (52, 160, 1.2, -.4), (-118, 92, 1.3, 1.1), (-30, 172, 1.1, 0.)):
        z = float(ground_z(x, y)) - .4; R = rot(0, 0, a); w, d, h = 9 * s, 7 * s, 5 * s; o = np.array((x, y, z)); g.box((w, d, h), o + (0, 0, h / 2), 0, R)
        V = np.array([(-w * .58, -d * .62, h * .95), (w * .58, -d * .62, h * .95), (w * .58, d * .62, h * .95), (-w * .58, d * .62, h * .95), (-w * .58, 0, h * 1.95), (w * .58, 0, h * 1.95)]); g.add(V @ R.T + o, [(0, 1, 5, 4), (2, 3, 4, 5), (0, 4, 3), (1, 2, 5), (0, 3, 2, 1)], 1); g.box((1.1 * s, 1.1 * s, 3 * s), o + R @ np.array((w * .25, 0, h * 1.9)), 0, R)
        for wx in (-.28, .05, .3): g.box((1.3 * s, .2, 1.6 * s), o + R @ np.array((wx * w, -d * .505, h * .5)), 2, R)
    g.obj('far_cottages', [S['cott'], S['snow'], S['cottwin']], c, False)

def lantern(c, loc):
    x, y, z = loc; g = Geo(); g.box((.36, .10, 1.3), (x, 8.78, z + 1.35)); g.tube([(x, 8.8, z + 1.7), (x, 9.1, z + 1.95), (x, 9.45, z + 1.9), (x, y, z + 1.62)], .045, 0, 8); g.tube([(x, 8.8, z + .95), (x, 9.2, z + 1.3), (x, 9.3, z + 1.86)], .03, 0, 8); t = np.linspace(0, TAU, 14); g.tube(np.stack([x + .09 * np.cos(t), np.full(14, y), z + 1.52 + .09 * np.sin(t)], 1), .02, 0, 6)
    g.box((.95, .95, .10), (x, y, z - .02)); g.box((.72, .72, .12), (x, y, z - .12)); g.box((1.15, 1.15, .08), (x, y, z + 1.0)); g.box((1.05, 1.05, .40), (x, y, z + 1.24), 0, None, .22)
    for a in (-1, 1):
        for b in (-1, 1): g.box((.07, .07, 1.0), (x + a * .38, y + b * .38, z + .5))
        g.box((.03, .70, .03), (x + a * .39, y, z + .62)); g.box((.70, .03, .03), (x, y + a * .39, z + .62))
    g.obj('lantern', S['iron'], c, True, .015); K.box('lantern_glass', (.74, .74, .94), (x, y, z + .5), S['lglass'], c, 0); g = Geo(); g.tube([(x, y, z + .05), (x, y, z + .38)], .10, 1, 12); g.ball(.10, (x, y, z + .56), 0, 12, 10, (1, 1, 1.9)); g.obj('lantern_flame', [S['flame'], S['wax']], c)
    g = Geo(); P = np.zeros((14, 24, 3))
    for i in range(14):
        r = i / 13; 
        for j in range(24): t = TAU * j / 23; k = 1 / max(abs(math.cos(t)), abs(math.sin(t))) ** .75; P[i, j] = (x + .62 * r * k * math.cos(t), y + .62 * r * k * math.sin(t), z + 1.08 + .50 * math.sqrt(max(0, 1 - r ** 2.6)) - .05 * r)
    g.grid(P); g.obj('lantern_snow', S['snow'], c)

def woodpile(c):
    q = np.random.default_rng(17); x0, x1 = 3.0, 10.5; g = Geo(); r0 = .46
    for k in range(6):
        x = x0 + (k % 2) * .45
        while x < x1:
            r = r0 * q.uniform(.82, 1.08); z = -11.0 + .42 + k * .80; yy = 9.55 + q.uniform(-.14, .14); n = 26; a = np.arange(n) * TAU / n; rr = r * (1 + .07 * np.sin(a * 3 + q.uniform(0, 6)) + .05 * np.sin(a * 5 + q.uniform(0, 6)))
            f = np.stack([x + rr * np.cos(a), np.full(n, yy), z + rr * np.sin(a)], 1); b = f.copy(); b[:, 1] = 8.6; g.add(np.r_[f, b], [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)], 0)
            g.add(np.r_[f * [1, 1, 1], [[x, yy + .015, z]]], [(j, n, (j + 1) % n) for j in range(n)], 1 + int(q.random() < .4)); x += r0 * 2 * .98
    o = g.obj('woodpile', [S['bark'], S['logend'], S['logend2']], c); at = o.data.attributes.new('ring', 'FLOAT', 'POINT'); v = np.ones(g.n); v[np.cumsum([len(a) for a in g.v])[1::2] - 1] = 0; at.data.foreach_set('value', v)
    snowcap('snow_woodpile', x0 - .5, x1 + .5, 8.4, 9.65, -6.28, .60, c, 61, .10, .14)

def sled(c):
    g = Geo()
    for s in (-1, 1):
        g.tube([(s * .85, 0, 0), (s * .85, 0, 4.6), (s * .85, .25, 5.3), (s * .85, .75, 5.7), (s * .85, 1.05, 5.4)], .10, 1, 10); [g.tube([(s * .85, .0, z), (s * .72, .62, z)], .07, 0, 8) for z in (1.0, 2.6, 4.2)]
    for i, x in enumerate((-.66, -.22, .22, .66)): g.box((.36, .10, 4.7 - .2 * abs(i - 1.5)), (x, .70, 2.5))
    for z in (1.0, 2.6, 4.2): g.box((1.8, .12, .24), (0, .60, z))
    g.tube([(-.85, .9, 5.6), (-.4, 1.05, 4.8), (.0, 1.0, 4.3), (.5, 1.05, 4.75), (.85, .9, 5.6)], .045, 2, 8); g.obj('sled', [S['sledw'], S['iron'], S['twine']], c, True, .03, (-5.25, 10.35, -11.0), (.27, .09, -.10))

def ivy(c):
    q = np.random.default_rng(23); g = Geo(); LF = np.array([(0, -.9, 0), (.8, -.5, .12), (.55, .1, .05), (.95, .45, .15), (.3, .5, .02), (0, 1.15, -.1), (-.3, .5, .02), (-.95, .45, .15), (-.55, .1, .05), (-.8, -.5, .12)])
    for v in range(8):
        x = (4.2, 4.9, 2.3, 5.4, 3.4, 5.9, 1.5, 6.3)[v]; top = (6.6, 7.4, -1.7, 5.4, -1.3, 7.9, -2.4, 6.5)[v]; z = -7.35; p = []
        while z < top:
            p.append((x, 8.74 + .05 * math.sin(z * 3) + (.16 if z > -.2 else 0), z)); z += .3; x += q.uniform(-.20, .20)
            if z > -1.8: x += .10 * (max(4.35 + .25 * (v % 4), x) - x) * 4
        g.tube(p, np.linspace(.055, .015, len(p)), 1, 5)
        for b in p[2:]:
            for _ in range(5):
                k = q.uniform(.10, .21); o = np.array(b) + (q.uniform(-.30, .30), q.uniform(.02, .18), q.uniform(-.2, .2)); R = rot(q.uniform(.2, 1.1), q.uniform(-.5, .5), q.uniform(-.9, .9) + PI)
                L = (LF * k) @ R.T; L = L[:, [0, 2, 1]] * (1, .6, 1); g.add(L + o, [tuple(range(10))], 0 if q.random() < .7 else 2)
            if q.random() < .5:
                o = np.array(b) + (q.uniform(-.2, .2), .10, q.uniform(0, .2))
                for _ in range(4): g.ball(q.uniform(.04, .085), o + q.normal(0, .05, 3) * (1.4, .5, .5), 3, 8, 6, (1.3, .9, .7))
    g.obj('ivy', [S['ivy'], S['bark'], S['ivy2'], S['snow']], c, True)

def materials2():
    S['frost'] = frost_glass('r_frost', 1, 1); S['tumbler'] = thin_glass('r_tumbler', '#f4fbff'); S['lglass'] = thin_glass('r_lglass', '#ffeccf')
    S['rope'] = pbr('r_rope', '#8c7a5a', .9, bump=.6, bscale=30); S['twine'] = pbr('r_twine', '#7a3a2c', .8, bump=.5, bscale=40); S['needle'] = pbr('r_needle', '#2c5136', .5, vary=.35, bscale=20); S['xneedle'] = fir_mat('r_xneedle', '#2f6a46', 0, False); S['fir'] = fir_mat('r_fir', '#1d3f44', .9)
    S['bark'] = pbr('r_bark', '#3b2a1e', .9, bump=.9, bscale=9, vary=.3); S['cone'] = pbr('r_cone', '#3f2817', .7, vary=.3, bscale=30); S['cone2'] = pbr('r_cone2', '#8a6340', .7, vary=.3, bscale=30); S['berry'] = pbr('r_berry', '#8a1f22', .25, coat=.5)
    S['paper'] = pbr('r_paper', '#ece7da', .85, sss=.1); S['pages2'] = pbr('r_pages2', '#cdbb93', .85, vary=.12, bscale=12, bump=.15); S['wax'] = pbr('r_wax', '#efe0c2', .45, sss=.5, emit='#ffa24a', estr=.32); S['flame'] = glow('r_flame', '#ffb24d', 38)
    S['glaze'] = pbr('r_glaze', '#245058', .18, coat=.6, bump=.12, bscale=14, vary=.45); S['cocoa'] = pbr('r_cocoa', '#4a2a18', .25); S['cork'] = pbr('r_cork', '#8a6a46', .9, bump=.8, bscale=40, vary=.3); S['enamel'] = pbr('r_enamel', '#cfd6d6', .2, coat=.6, vary=.08); S['navy'] = pbr('r_navy', '#1f2f55', .25, coat=.5)
    S['kraft'] = pbr('r_kraft', '#8d6c47', .75, bump=.25, bscale=7, vary=.14); S['kraft2'] = pbr('r_kraft2', '#39575c', .65, bump=.2, bscale=7, vary=.15); S['wool'] = pbr('r_wool', '#64809a', .95, sheen=.6, bump=.8, bscale=60, vary=.15); S['wool2'] = pbr('r_wool2', '#d5cdbd', .95, sheen=.5, bump=.8, bscale=20)
    S['tang'] = pbr('r_tang', '#e0701a', .38, sss=.12, bump=.45, bscale=42, vary=.12); S['pulp'] = pbr('r_pulp', '#ee9434', .4, sss=.45, bump=.3, bscale=16, vary=.14); S['pith'] = pbr('r_pith', '#e9cf98', .8, bump=.6, bscale=18, vary=.15); S['leaf'] = pbr('r_leaf', '#2f5a2c', .4, vary=.3, bscale=10)
    S['mbox'] = pbr('r_mbox', '#2f5f74', .7, vary=.1); S['mstrike'] = pbr('r_mstrike', '#3a221c', .95, bump=.8, bscale=80); S['rawwood'] = pbr('r_rawwood', '#c79a66', .65, vary=.15, bscale=25); S['steel'] = pbr('r_steel', '#a8adb3', .25, 1, vary=.15); S['lead'] = pbr('r_lead', '#1d1c20', .5); S['eraser'] = pbr('r_eraser', '#b07a72', .8); S['dial'] = pbr('r_dial', '#e4dcc4', .5, vary=.08, bscale=8)
    for n, h in (('navy', '#25406e'), ('green', '#2f5d4c'), ('ochre', '#a9762c'), ('grey', '#6c7480')): S['pen_' + n] = pbr('r_pen_' + n, h, .3, coat=.6)
    S['stuccoin'] = pbr('r_stuccoin', '#b9ab93', .9, bump=.3, bscale=3, vary=.08); S['velvet'] = pbr('r_velvet', '#3b5a60', .85, sheen=.8, vary=.15, bscale=6); S['shade'] = pbr('r_shade', '#e8c890', .9, emit='#ffb45e', estr=2.6); S['shade'].cycles.emission_sampling = 'NONE'; S['clay'] = pbr('r_clay', '#8a5a44', .8, vary=.2)
    for i, h in enumerate(('#7d7974', '#94887a', '#666a70', '#7a6a5c')): S['stone%d' % i] = pbr('r_stone%d' % i, h, .85, bump=1.0, bscale=3.2, vary=.34)
    S['soot'] = pbr('r_soot', '#1a1210', .95, emit='#ff4a10', estr=.05); S['fire'] = glow('r_fire', '#ff6a14', 5); S['fire2'] = glow('r_fire2', '#ffa43a', 7); S['baub1'] = pbr('r_baub1', '#7fa0b8', .15, 1); S['baub2'] = pbr('r_baub2', '#8c2f28', .2, .6, coat=.8); S['baub3'] = pbr('r_baub3', '#d8d2c6', .25, .5); S['starm'] = glow('r_star', '#ffd48a', 5)
    S['frame0'] = pbr('r_frame0', '#8a6a35', .4, .7, vary=.2); S['frame1'] = pbr('r_frame1', '#2b1d14', .45, vary=.2); S['matte'] = pbr('r_matte', '#cfc6b2', .9)
    for i, cc in enumerate((('#1f3b4a', '#5d8090', '#c9c2a4'), ('#2a3a2c', '#6d7f5a', '#b9a77a'), ('#3a2f45', '#74819c', '#d0c6bf'))):
        m = M('r_art%d' % i); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.7); tc = m.n('ShaderNodeTexCoord'); mp = m.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (.35, 1, 1.0); m.l(tc, 'Object', mp, 0); n = m.n('ShaderNodeTexNoise', Scale=.9, Detail=5.0, Distortion=.8); m.l(mp, 0, n, 'Vector'); m.l(m.ramp([(.32, srgb(cc[0])), (.5, srgb(cc[1])), (.66, srgb(cc[2]))], n), 'Color', p, 'Base Color'); m.surf(p); S['art%d' % i] = m.mat
    # wallpaper: quiet teal with a small sprig pattern
    m = M('r_wallpaper'); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.8); geo = m.n('ShaderNodeNewGeometry'); sp = m.n('ShaderNodeSeparateXYZ'); m.l(geo, 'Position', sp, 0); ad = m.n('ShaderNodeMath', dict(operation='ADD')); m.l(sp, 'X', ad, 0); m.l(sp, 'Y', ad, 1)
    cb = m.n('ShaderNodeCombineXYZ'); m.l(ad, 0, cb, 0); m.l(sp, 'Z', cb, 1); v = m.n('ShaderNodeTexVoronoi', dict(voronoi_dimensions='2D'), Scale=.85, Randomness=.0); wr = m.n('ShaderNodeMapping'); wr.inputs['Rotation'].default_value = (0, 0, PI / 4); m.l(cb, 0, wr, 0); m.l(wr, 0, v, 'Vector'); n = m.n('ShaderNodeTexNoise', Scale=5.0, Detail=3.0); m.l(cb, 0, n, 'Vector')
    a = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); a.inputs[1].default_value = .45; m.l(n, 'Fac', a, 0); m.l(v, 'Distance', a, 2); m.l(m.ramp([(.36, srgb('#6d8a86')), (.44, srgb('#4c6a6c')), (.62, srgb('#4a686b')), (1, srgb('#42605f'))], a, 0), 'Color', p, 'Base Color'); m.surf(p); S['wallpaper'] = m.mat
    for nm, c1, c2, sc in (('rug', '#5a2f2a', '#b09a72', .5), ('knit', '#c4b79c', '#7f8f96', 1.1)):
        m = M('r_' + nm); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.95); p.inputs['Sheen Weight'].default_value = .5; tc = m.n('ShaderNodeTexCoord'); w = m.n('ShaderNodeTexWave', dict(wave_type='RINGS' if nm == 'rug' else 'BANDS', rings_direction='Z'), Scale=sc, Distortion=1.0, Detail=2.0); m.l(tc, 'Object', w, 'Vector'); m.l(m.ramp([(.35, srgb(c1)), (.55, srgb(c2))], w), 'Color', p, 'Base Color')
        k = m.n('ShaderNodeTexVoronoi', Scale=9.0); m.l(tc, 'Object', k, 'Vector'); b = m.n('ShaderNodeBump', Strength=.8, Distance=.1); m.l(k, 'Distance', b, 'Height'); m.l(b, 0, p, 'Normal'); m.surf(p); S[nm] = m.mat
    for nm, h in (('logend', '#b98a58'), ('logend2', '#9a6b40')):
        m = M('r_' + nm); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.85); at = m.n('ShaderNodeAttribute', dict(attribute_name='ring')); geo = m.n('ShaderNodeNewGeometry'); n = m.n('ShaderNodeTexNoise', Scale=5.0, Detail=5.0); m.l(geo, 'Position', n, 'Vector')
        a = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); a.inputs[1].default_value = .22; m.l(n, 'Fac', a, 0); m.l(at, 'Fac', a, 2); b = m.n('ShaderNodeMath', dict(operation='MULTIPLY')); b.inputs[1].default_value = 42; m.l(a, 0, b, 0); si = m.n('ShaderNodeMath', dict(operation='SINE')); m.l(b, 0, si, 0); e = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); e.inputs[1].default_value = .12; m.l(si, 0, e, 0); m.l(at, 'Fac', e, 2)
        k = srgb(h); m.l(m.ramp([(.0, tuple(x * .55 for x in k[:3]) + (1,)), (.25, k), (.8, tuple(min(1, x * 1.25) for x in k[:3]) + (1,)), (1, tuple(x * .3 for x in k[:3]) + (1,))], e, 0), 'Color', p, 'Base Color'); m.surf(p); S[nm] = m.mat
    S['sledw'] = wood('r_sledw', '#5a3c26', '#a8794c', 'Z', 1.4, .5, .1); S['ivy'] = pbr('r_ivy', '#36563c', .45, vary=.35, bscale=6); S['ivy2'] = pbr('r_ivy2', '#6a4a3a', .5, vary=.35, bscale=6); S['ivy'] = snowy('r_ivy_s', S['ivy'], .75, .85); S['ivy2'] = snowy('r_ivy2_s', S['ivy2'], .75, .85); S['cott'] = pbr('r_cott', '#6a6470', .9); S['cottwin'] = glow('r_cottwin', '#ffb454', 9)
    for i in range(4): S['xstone%d' % i] = snowy('r_xstone%d' % i, S['stone%d' % i], .55, .72)
    # far snow = near snow + haze
    s = K.snow_mat('r_snowfar', '#e8f0ff', .75); t = s.node_tree; m = M.__new__(M); m.mat = s; m.t = t; m.out = [n for n in t.nodes if n.type == 'OUTPUT_MATERIAL'][0]; p = [n for n in t.nodes if n.type == 'BSDF_PRINCIPLED'][0]; m.surf(fogged(m, p, .9)); S['snowfar'] = s

def build(c, outside=True):
    materials(); materials2(); desk(c); window(c); garland(c); props(c); room(c)
    if outside: globals()['outside'](c); sill_snow(c)

# ------------------------------------------------------------------ light
def lights(c):
    L = []
    def A(*a, **k): o = K.area(*a, c=c, **k); o.visible_camera = False; L.append(o); return o
    def P(*a, **k): o = K.point(*a, c=c, **k); o.visible_camera = False; L.append(o); return o
    A('L_key', (3.9, 5.3, 7.4), (0, .7, .8), 2.4, 300, '#ffcf9e', spread=95).data.shape = 'DISK'                       # warm key, upper left of the hero (he looks +Y)
    A('L_rim', (-6.5, -5.5, 6.0), (0, 1.0, 1.0), 2.4, 330, '#ffb878').data.shape = 'DISK'                   # warm rim from the room
    A('L_window', (0, 9.7, 3.2), (0, 0, .4), 6.0, 420, '#8fb2ff', size_y=3.2)           # blue dusk through the open window
    A('L_room', (0, -20, 15), (0, -21, -7), 16, 5200, '#ffcf9f'); A('L_west', (-12, -2, 13), (-24, -4, 2), 7, 900, '#ffd9b0')
    A('L_fire', (-15, -36.2, -3.2), (-13, -20, -2), 4.5, 620, '#ff7a30'); P('L_lamp', (-22.2, -5.4, 2.6), 260, '#ffb262', r=.7)
    P('L_corner', (-19.5, -30, 9), 900, '#ffd2a2', r=2.5); P('L_tree', (8.5, -15.5, 1.5), 420, '#ffb060', r=2.0)
    P('L_candle_L', (-2.55, 6.3, .95), 8, '#ffae62', r=.10); P('L_candle_R', (4.75, 6.3, 1.15), 8, '#ffae62', r=.10)
    A('L_garland', (0, 7.0, 3.3), (0, 6.6, 0), 5.5, 26, '#ffb35c', size_y=.5)
    A('L_ceiling', (0, 1.5, 8.5), (0, 1.5, 17), 7, 2700, '#ffc98f'); A('L_panes', (0, 6.2, 5.4), (0, 9, 5.2), 5, 90, '#ffbe80', size_y=2.4)
    # outside
    A('L_dusk', (-20, 17.5, -6.2), (0, 12.6, -11.0), 3.2, 820, '#9dbaff', spread=70); A('L_sky', (6, 34, 20), (0, 9, -5), 16, 450, '#86a2f5'); A('L_facade', (-14, 26, 8), (0, 8.4, 1), 9, 1300, '#8ea8ff', spread=70)
    A('L_pool', (-4.6, 10.6, -4.9), (-3.5, 11.6, -11), .6, 34, '#ff9a42', spread=36); A('L_sled', (-9.2, 9.6, -5.2), (-5.3, 10.4, -8.4), 1.2, 80, '#ffb066', spread=70); P('L_lantern', (-4.95, 9.55, -3.02), 260, '#ffa24a', r=.14)
    for o in L:                                             # no studio rectangles inside the globe glass
        o.visible_transmission = False
        if o.name.split('.')[0] not in ('L_key', 'L_rim'): o.visible_glossy = False
    w = bpy.context.scene.world
    if w:
        w.use_nodes = True; b = [n for n in w.node_tree.nodes if n.type == 'BACKGROUND']
        if not b:
            n = w.node_tree.nodes.new('ShaderNodeBackground'); o = [x for x in w.node_tree.nodes if x.type == 'OUTPUT_WORLD'] or [w.node_tree.nodes.new('ShaderNodeOutputWorld')]; w.node_tree.links.new(n.outputs[0], o[0].inputs[0]); b = [n]
        b[0].inputs[0].default_value = (.02, .04, .10, 1); b[0].inputs[1].default_value = .3
    return L
