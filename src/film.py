"""blender -b --factory-startup -P film.py -- SHOT [--frames 0,24,48 | --step 24 | --range a-b] [--q draft|mid|final] [--out dir]
Builds one shot, bakes keys with the functions of THIS shot (no ghosts on cuts), renders the frames that are missing."""
import sys, os, time, argparse; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import act, play, hero, globe
from act import CUES as C, sm, sm5, cl, lerp
import importlib
ap = argparse.ArgumentParser(); ap.add_argument('shot'); ap.add_argument('--frames'); ap.add_argument('--step', type=int); ap.add_argument('--range'); ap.add_argument('--q', default='draft'); ap.add_argument('--out'); ap.add_argument('--save'); ap.add_argument('--noset', action='store_true'); ap.add_argument('--check', action='store_true')
A = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
S = A.shot; f0, f1 = [(round(a * 24), round(b * 24)) for n, a, b in act.SHOTS if n == S][0]
T0 = time.time(); scn = reset(); wc = col('SET'); hc = col('HERO'); fxc = col('FX')
rng = np.random.default_rng(12)
W = scn.world
try: W.use_nodes = True
except Exception: pass
bgn = [n for n in W.node_tree.nodes if n.type == 'BACKGROUND']
bgn = bgn[0] if bgn else None
if bgn: bgn.inputs[0].default_value = (.012, .022, .055, 1); bgn.inputs[1].default_value = 1

# ---------- points
def points(name, rad, mat, c=fxc):
    me = bpy.data.meshes.new(name); me.vertices.add(len(rad)); o = link(bpy.data.objects.new(name, me), c)
    a = me.attributes.new('rad', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(rad, np.float32)); me.materials.append(mat)
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree'); ng.interface.new_socket('G', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('G', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    i = ng.nodes.new('NodeGroupInput'); u = ng.nodes.new('NodeGroupOutput'); m = ng.nodes.new('GeometryNodeMeshToPoints'); at = ng.nodes.new('GeometryNodeInputNamedAttribute'); at.data_type = 'FLOAT'; at.inputs['Name'].default_value = 'rad'; sm_ = ng.nodes.new('GeometryNodeSetMaterial'); sm_.inputs['Material'].default_value = mat
    L = ng.links.new; L(i.outputs[0], m.inputs['Mesh']); L([s for s in at.outputs if s.enabled][0], m.inputs['Radius']); L(m.outputs[0], sm_.inputs['Geometry']); L(sm_.outputs[0], u.inputs[0])
    cp_ = ng.nodes.new('FunctionNodeCompare'); cp_.data_type = 'FLOAT'; cp_.operation = 'GREATER_THAN'; cp_.inputs[1].default_value = 2e-5; L([s for s in at.outputs if s.enabled][0], cp_.inputs[0]); L(cp_.outputs[0], m.inputs['Selection'])   # dead particles are removed, not shrunk
    md = o.modifiers.new('p', 'NODES'); md.node_group = ng
    def put(P, rad2=None):
        me.vertices.foreach_set('co', np.asarray(P, np.float32).ravel())
        if rad2 is not None: me.attributes['rad'].data.foreach_set('value', np.asarray(rad2, np.float32))
        me.update(); o.update_tag()
    o.visible_shadow = False
    return put
def flake_mat():
    m = M('flake'); d = m.n('ShaderNodeBsdfDiffuse'); d.inputs['Color'].default_value = (.92, .95, 1, 1); tl = m.n('ShaderNodeBsdfTranslucent'); tl.inputs['Color'].default_value = (.92, .95, 1, 1); a = m.n('ShaderNodeMixShader', Fac=.4); m.l(d, 'BSDF', a, 1); m.l(tl, 'BSDF', a, 2)
    e = m.n('ShaderNodeEmission', Strength=.05); e.inputs['Color'].default_value = (.6, .75, 1, 1); b = m.n('ShaderNodeAddShader'); m.l(a, 'Shader', b, 0); m.l(e, 'Emission', b, 1); m.surf(b); return m.mat
FM = flake_mat(); FX = []
def snowfall(name, n, lo, hi, rad, vz, sway=.12, drift=(0, 0), seed=1, keep=None, camclear=.8, scale=1.):
    r = np.random.default_rng(seed); lo, hi = np.array(lo, float), np.array(hi, float); B = lo + (hi - lo) * r.random((n, 3)); R0 = np.exp(r.uniform(math.log(rad[0]), math.log(rad[1]), n)); V = r.uniform(*vz, n); ph = r.uniform(0, 6.28, (n, 2)); w = r.uniform(.5, 1.3, (n, 2))
    put = points(name, R0, FM)
    def up(t, cp):
        P = B.copy(); P[:, 2] = lo[2] + np.mod(B[:, 2] - lo[2] - V * t, hi[2] - lo[2]); P[:, 0] = lo[0] + np.mod(B[:, 0] - lo[0] + drift[0] * t, hi[0] - lo[0]) + sway * np.sin(w[:, 0] * t * 1.7 + ph[:, 0]); P[:, 1] = lo[1] + np.mod(B[:, 1] - lo[1] + drift[1] * t, hi[1] - lo[1]) + sway * np.cos(w[:, 1] * t * 1.5 + ph[:, 1])
        ok = np.linalg.norm(P - np.array(cp), axis=1) > camclear
        if keep: ok &= keep(P)
        put(P, np.where(ok, R0, 1e-6))
    FX.append(up)
def burst(name, n, org, t0, vel, up_, rad, g, spread=.05, seed=3, delay=0., floor=None):
    r = np.random.default_rng(seed); a = r.uniform(0, 6.28, n); s = r.uniform(.15, 1, n) ** .8; V = np.stack([np.cos(a) * vel * s, np.sin(a) * vel * s, up_ * r.uniform(.25, 1, n) * (1.25 - .7 * s)], 1); O = np.array(org) + r.normal(0, spread, (n, 3)); R0 = np.exp(r.uniform(math.log(rad[0]), math.log(rad[1]), n)); D = r.uniform(0, delay, n) if delay else np.zeros(n); put = points(name, R0, FM)
    def up(t, cp):
        u = np.maximum(0, t - t0 - D)[:, None]; dr = (1 - np.exp(-1.6 * u)) / 1.6; P = O + V * dr; P[:, 2] -= .5 * g * u[:, 0] ** 2 / (1 + .5 * u[:, 0])
        vis = (t > t0 + D) & ((P[:, 2] > floor) if floor is not None else True)
        put(P, np.where(vis, R0, 1e-6))
    FX.append(up)

KEY = []                                      # functions (frame,t) that set keys
def keyed(o, f, **k):
    for q, v in k.items(): setattr(o, q, v); o.keyframe_insert(q, frame=f)
FRAMES = range(f0 - 1, f1 + 2)

if S in 'A B B2 C D'.split():
    if not A.noset: import room; room.build(wc); room.lights(wc)
    else:
        box('desk', (14, 12.4, .3), (0, 2.7, -.15), pbr('g', '#5b3a22', .5), wc, .02); box('drift', (30, 12, 1), (0, 14.5, -11.5), snow_mat('dr'), wc, .3)
        area('k', (-4, 3, 5), (0, 0, 1), 3, 700, '#ffc98f', wc); area('w', (0, 11, 4), (0, 0, 1), 5, 900, '#8fbcff', wc); area('f', (6, -4, 3), (0, 0, 1), 3, 300, '#ffb070', wc); area('o', (6, 22, 4), (0, 10, -8), 8, 5000, '#9fc4ff', wc)
    G = globe.build(hc); R = hero.build(hc, 'h'); R.root.parent = G.lvl
    for f in FRAMES:
        t = f / 24; x, y, z, ro = act.ball(max(0, t))
        keyed(G.loc, f, location=(x, y, z)); keyed(G.sh, f, rotation_euler=(ro, 0, 0))
        if t < C['bump2']: lv = ro
        elif S in ('B', 'B2'): u = t - C['bump2']; lv = -.34 * math.exp(-2.6 * u) * math.sin(6.5 * u)
        elif S == 'C': lv = .16 * sm(t, 9.7, 10.1) * (1 - sm(t, 11.2, 12.0)) + .02 * math.sin(t * 23) * sm(t, 10, 11) - .35 * sm(t, C['edge'], C['edge'] + .5)
        else: lv = -.35 - .28 * (t - 12.6)
        G.lvl.rotation_euler = (lv, (.10 * math.sin((t - 12.6) * 1.6) if S == 'D' else 0), 0); G.lvl.keyframe_insert('rotation_euler', frame=f)
        hero.pose(R, f, **play.hero_in(t, S))
        if S == 'D':
            
            for o in (list(hc.all_objects) if f in (FRAMES[0], 350, 351) else ()):      # hidden, not shrunk: tiny hair makes the renderer 20 times slower
                if o.type != 'EMPTY': keyed(o, f, hide_render=(o.name == 'breath' or t >= 14.62))
        nt = G.breath_mat.node_tree; b = .5 + .5 * math.sin(2 * math.pi * (t / 1.9)); a = (1 - sm(t, 3.9, 4.6)) if S in 'AB' else 0
        for nm, v in (('SIZE', .040 + .022 * b), ('ALPHA', (.03 + .10 * b) * a)): nt.nodes[nm].outputs[0].default_value = v; nt.nodes[nm].outputs[0].keyframe_insert('default_value', frame=f)
    pc = bpy.data.objects.get('pencil_path')
    if pc and S == 'C':
        pc.rotation_mode = 'XYZ'; l0, r0_ = tuple(pc.location), tuple(pc.rotation_euler)
        for f in FRAMES: u = max(0, f / 24 - C['pencil']); d = .55 * (1 - math.exp(-2.2 * u)); keyed(pc, f, location=(l0[0], l0[1] - d, l0[2]), rotation_euler=(r0_[0] + d / .04, r0_[1], r0_[2]))
    if S not in 'A B': G.breath.hide_render = True
    # glitter inside
    NG = n = 260; r = np.random.default_rng(8); a0 = r.uniform(0, 6.28, n); r0 = .60 * np.sqrt(r.uniform(.02, 1, n)); hh = r.uniform(.25, 1, n); vf = r.uniform(.10, .24, n); wv = r.uniform(.6, 1.5, n); Rg = r.uniform(.0022, .0048, n)
    gm = M('glit'); p_ = gm.n('ShaderNodeBsdfPrincipled', Roughness=.18, Metallic=1.0); oi = gm.n('ShaderNodeNewGeometry'); rp = gm.ramp([(0, srgb('#ffe9a8')), (.5, srgb('#ffffff')), (1, srgb('#ffc861'))], oi, 'Random Per Island'); gm.l(rp, 'Color', p_, 'Base Color'); p_.inputs['Emission Color'].default_value = (1, .85, .5, 1); p_.inputs['Emission Strength'].default_value = .5; gm.surf(p_)
    gput = points('glitter', Rg, gm.mat); bpy.data.objects['glitter'].parent = G.lvl
    ev = [(C['bump1'], .55), (C['bump2'], 1.0), (C['clunk'], .75), (9.85, .8), (C['pencil'], .7), (C['edge'], 1.0)]
    def glit(t, cp):
        lift = np.zeros(NG); sw = np.zeros(NG)
        for te, st in ev:
            if t > te: u = t - te; lift = np.maximum(lift, np.maximum(0, st * .80 * hh * (1 - math.exp(-u * 6)) - vf * u)); sw += st * 1.5 * wv * (1 - math.exp(-u * 1.1))
        if S == 'D': lift = .1 + .75 * hh + .05 * np.sin(t * 2 + a0)
        a = a0 + sw * (lift > 0) + .0; rr = r0 * (1 + .1 * np.sin(3 * a0 + t)); z = -.33 + lift; lim = np.sqrt(np.maximum(.0, .665 ** 2 - z ** 2)); rr = np.minimum(rr, lim)
        P = np.stack([rr * np.cos(a), rr * np.sin(a), z], 1)
        gput(P, np.where((lift > .002) & (t < 14.3), Rg, 1e-6))
    FX.append(glit)
    out = lambda P: P[:, 1] > 8.95 + .25 * (P[:, 2] < 0)
    if S == 'A':
        snowfall('sA', 2100, (-6, 8.6, -2), (6, 17.5, 6), (.012, .034), (.5, .95), .14, seed=2, keep=out, camclear=1.3)
        snowfall('sAi', 110, (-1.3, .3, .1), (1.3, 2.6, 2.4), (.0040, .0095), (.22, .36), .10, (.05, -.03), seed=5, keep=lambda P: (np.linalg.norm(P - np.array([0, 0, 1.04]), axis=1) > .78) & (P[:, 2] > .02), camclear=.55)
        snowfall('sAg', 95, (-.55, .70, .35), (.55, 1.25, 1.55), (.0032, .0082), (.17, .27), .045, (.02, 0), seed=15, keep=lambda P: np.linalg.norm(P - np.array([0, 0, 1.04]), axis=1) > .74, camclear=.42)
        snowfall('sAw', 90, (-3, 3.5, .1), (3, 8.6, 3.2), (.006, .016), (.3, .5), .16, seed=6, keep=lambda P: P[:, 2] > .02, camclear=1.0)
    elif S in 'B B2 C'.split():
        snowfall('sC', 3600, (-24, 9.2, -6), (9, 24, 11), (.015, .05), (.6, 1.1), .16, seed=2, keep=out)
        if S == 'C': burst('sill', 5000, (0, 8.3, .08), 12.12, 1.1, 1.5, (.003, .013), 3.2, .28, 21, .22, -.05)
        if S == 'C': snowfall('sCw', 70, (-3, 6.6, .05), (3, 8.8, 3.2), (.006, .017), (.35, .55), .16, seed=6, keep=lambda P: P[:, 2] > .02)
    else:
        snowfall('sD', 3800, (-10, 8.9, -13), (10, 20, 3), (.012, .045), (.7, 1.25), .16, seed=2, keep=out, camclear=1.4)
        gz = -11.
        U, V = 110, 26; vs = []; fs = []; r = np.random.default_rng(4); ph = r.uniform(0, 6.28, 6); csn = snow_mat('crsn', '#e6eeff', .4)
        for i in range(U):
            an = 2 * math.pi * i / U; big = 1 + .20 * math.sin(3 * an + ph[0]) + .14 * math.sin(5 * an + ph[1]) + .07 * math.sin(11 * an + ph[2])
            for j in range(V):
                b = math.pi * j / (V - 1); wd = .42 * big; rr = .52 + wd - wd * math.cos(b); zz = .24 * big * math.sin(b) ** .8 * (1 + .08 * math.sin(17 * an + 5 * b)) - .06 + (-.9 if j == 0 else 0); vs.append((rr * math.cos(an), rr * math.sin(an), zz))
        for i in range(U):
            for j in range(V - 1): fs.append((i * V + j, i * V + j + 1, ((i + 1) % U) * V + j + 1, ((i + 1) % U) * V + j))
        cr = mesh('crater', vs, fs, csn, fxc, True, (0, 12.07, gz)); cd = sphere('crdark', 1, (0, 12.07, gz + .02), pbr('crd', '#33486f', .9), fxc, 48, 8, (.56, .56, .01)); cg = point('crg', (0, 12.07, gz + .18), 4, '#ffb050', .12, fxc)
        for f in FRAMES:
            t = f / 24; k = sm(t, C['plop'] + .02, C['plop'] + .30); keyed(cr, f, scale=(max(.001, k), max(.001, k), max(.001, k))); keyed(cd, f, scale=(.56 * max(.001, k), .56 * max(.001, k), .01)); cg.data.energy = 4 * k; cg.data.keyframe_insert('energy', frame=f)
        burst('puff', 60000, (0, 12.05, gz + .1), C['plop'] - .06, 3.6, 6.8, (.0028, .013), 7.0, .26, 3, .14, gz - .6); burst('puffb', 420, (0, 12.05, gz + .1), C['plop'] - .06, 3.0, 5.6, (.016, .045), 8.0, .2, 13, .08, gz - .6)
        burst('puff2', 26000, (0, 12.05, gz + .1), C['plop'] - .02, 5.2, 3.0, (.0025, .010), 5.0, .30, 4, .16, gz - .6)
else:
    if not A.noset: import town; town.build(wc); town.lights(wc)
    else:
        town = type('T', (), {}); town.H = staticmethod(lambda x, y: np.asarray(x) * 0. + np.asarray(y) * 0.)
        box('gr', (90, 90, 1), (0, 12, -.5), snow_mat('dr'), wc, 0); area('k', (-3, 4, 4), (0, 0, 0), 3, 500, '#bcd4ff', wc); area('f', (2, 2, .8), (0, 0, .2), 1, 30, '#ffd0a0', wc); area('r', (1.5, -2.5, 1.5), (0, 0, .2), 1, 60, '#ffb070', wc)
    skyo = None
    if hasattr(town, 'sky') and not A.noset: skyo = town.sky(wc)
    R = hero.build(hc, 'h'); snow = snow_mat('esnow', '#eef3ff', .3)
    H = town.H
    for f in FRAMES:
        t = f / 24; p = play.hero_world(t, S)
        if S == 'F': p['z'] += float(H(np.array(p['x'], float), np.array(p['y'], float)))
        hero.pose(R, f, **p)
    for o in list(wc.all_objects):          # the lantern right behind the crest fights with the giant
        if S == 'F' and o.name.startswith(('town_lantern', 'town_lampglass', 'town_l_hill')) and math.hypot(o.matrix_world.translation.x - 1.5, o.matrix_world.translation.y - 5) < 1.2: bpy.data.objects.remove(o)
    # broken ball in the snow behind him
    bx, by = (-.98, -2.3) if S == 'E' else (-2.0, -2.9); bz = float(H(np.array(bx), np.array(by)))
    be = bpy.data.objects.new('brk', None); link(be, hc); be.location = (bx, by, bz + .30); be.rotation_euler = (.30, -.22, .5)
    ic = col('BROKEN'); globe.interior(ic, be)
    gs = sphere('bglass', .72, (0, 0, 0), globe.glass_mat('bg'), ic, 128, 64); so = gs.modifiers.new('s', 'SOLIDIFY'); so.thickness = .013; so.offset = -1; gs.parent = be
    hd = Vector((.75, .55, .42)).normalized(); bm = bmesh.new(); bm.from_mesh(gs.data)
    dl = []
    for fc in bm.faces:
        d = fc.calc_center_median().normalized(); an = d.angle(hd); az = math.atan2(d.z - hd.z, d.x - hd.x); jag = .50 + .13 * abs(((az * 9 / 6.283) % 1) * 2 - 1) + .07 * abs(((az * 4 / 6.283 + .3) % 1) * 2 - 1)
        if an < jag: dl.append(fc)
    bmesh.ops.delete(bm, geom=dl, context='FACES'); bm.to_mesh(gs.data); bm.free()
    for i in range(7):
        a = rng.uniform(-.2, 1.4); d = rng.uniform(.75, 1.1); x, y = bx + d * math.cos(a), by + d * math.sin(a) * .8; s = rng.uniform(.03, .07)
        tri = [(s, 0, 0), (-s * .5, s * .7, 0), (-s * .6, -s * .5, 0)]
        if math.hypot(x, y) > .42:
            o = mesh(f'shard{i}', tri, [(0, 1, 2)], bpy.data.materials['bg'], hc, False, (x, y, float(H(np.array(x), np.array(y))) + .012)); o.rotation_euler = (rng.uniform(.3, 1.2), rng.uniform(-.4, .4), rng.uniform(0, 6)); q = o.modifiers.new('s', 'SOLIDIFY'); q.thickness = .012
    if S == 'E':
        # rim of the hole + cover that bursts
        U, V = 90, 22; vs = []; fs = []; r = np.random.default_rng(4); ph = r.uniform(0, 6.28, 6)
        for i in range(U):
            a = 2 * math.pi * i / U; big = 1 + .22 * math.sin(3 * a + ph[0]) + .16 * math.sin(5 * a + ph[1]) + .08 * math.sin(11 * a + ph[2])
            for j in range(V):
                b = math.pi * j / (V - 1); wd = .075 * big; rr = .128 + wd - wd * math.cos(b) ; zz = .046 * big * math.sin(b) ** .8 * (1.0 + .10 * math.sin(17 * a + 5 * b)) - .012 + (-.10 if j == 0 else 0)
                x, y = rr * math.cos(a), rr * math.sin(a); vs.append((x, y, zz + float(H(np.array(x), np.array(y)))))
        for i in range(U):
            for j in range(V - 1): fs.append((i * V + j, i * V + j + 1, ((i + 1) % U) * V + j + 1, ((i + 1) % U) * V + j))
        rim = mesh('rim', vs, fs, snow, fxc)
        cvs = []; cfs = []; CU, CV = 96, 40                      # soft mound that melts into the ground, no hard edge
        for j in range(CV):
            q = .40 * (j / (CV - 1)) ** 1.0
            for i in range(CU):
                a = 2 * math.pi * i / CU; x, y = q * math.cos(a), q * math.sin(a); wob = 1 + .10 * math.sin(2 * a + .7) + .06 * math.sin(5 * a + 2)
                cvs.append((x, y, .080 * math.exp(-(q / (.185 * wob)) ** 3) * (1 + .16 * float(noise(x * 14 + 4, y * 14, 8))) + float(H(np.array(x), np.array(y))) + .0006 - .010 * (j / (CV - 1)) ** 4))
        for j in range(CV - 1):
            for i in range(CU): cfs.append((j * CU + i, (j + 1) * CU + i, (j + 1) * CU + (i + 1) % CU, j * CU + (i + 1) % CU))
        cov = mesh('cover', cvs, cfs, snow, fxc)
        dk = sphere('dark', 1, (0, 0, .004), pbr('holed', '#7f95c4', .9), fxc, 40, 8, (.135, .135, .004))
        for f in FRAMES:
            t = f / 24; q = 0 if t < 15.45 else .5 * sm(t, 15.45, 15.9)
            k = 1 + q * .10 * abs(math.sin((t - 15.45) * 26)) * (t > 15.45) + .5 * sm(t, 15.86, C['head'])
            on = 1 if t < C['head'] + .02 else .001; kr = sm(t, C['head'] - .13, C['head'] + .04); keyed(cov, f, scale=(on, on, k * on)); keyed(rim, f, location=(0, 0, -.07 * (1 - kr)), scale=(.80 + .20 * kr, .80 + .20 * kr, .25 + .75 * kr)); keyed(dk, f, location=(0, 0, .004 - .05 * (t < C['head'] - .02)))
        # snow on his head until he shakes
        hat = bpy.data.objects.new('hat', None); link(hat, hc); hat.parent = R.head
        for i, (x, y, z, sx, sy, sz) in enumerate([(0, .0, .162, .070, .066, .030), (.030, .024, .163, .034, .03, .024), (-.036, .010, .158, .036, .036, .026), (.004, -.03, .160, .044, .034, .026), (-.105, 0, .112, .022, .026, .016), (.104, .004, .114, .021, .024, .015)]):
            o = sphere(f'hat{i}', 1, (x, y, z), snow, hc, 40, 20, (sx, sy, sz)); o.parent = hat
            for v in o.data.vertices: v.co *= 1 + .14 * float(noise(v.co.x * 2.5 + i, v.co.y * 2.5 + v.co.z * 2 - i, 9))
        for f in FRAMES: t = f / 24; k = 1 if t < C['shake'] + .13 else .001; keyed(hat, f, scale=(k,) * 3)
        burst('pop', 5200, (0, 0, .05), C['head'] - .05, .80, 1.5, (.0009, .0052), 3.2, .055, 5, .07, -.02); burst('popb', 60, (0, 0, .06), C['head'] - .05, .6, 1.3, (.006, .012), 3.4, .05, 15, .05, -.02)
        burst('shk', 2600, (0, -.01, .225), C['shake'] + .06, .95, .55, (.0008, .0046), 2.6, .05, 6, .30, -.02)
        # THE flake
        vs = []; fs = []
        def bar(p, q, w):
            p, q = Vector(p), Vector(q); d = (q - p).normalized(); n_ = Vector((-d.y, d.x, 0)) * w; b = len(vs); th = .00075
            for z in (-th, th): vs.extend([p - n_ + Vector((0, 0, z)), p + n_ + Vector((0, 0, z)), q + n_ * .6 + Vector((0, 0, z)), q - n_ * .6 + Vector((0, 0, z))])
            fs.extend([(b, b+1, b+2, b+3), (b+7, b+6, b+5, b+4), (b, b+4, b+5, b+1), (b+1, b+5, b+6, b+2), (b+2, b+6, b+7, b+3), (b+3, b+7, b+4, b)])
        L = .0215
        for k in range(6):
            a = k * math.pi / 3; e = lambda r_, da=0: (r_ * math.cos(a + da), r_ * math.sin(a + da), 0); bar((0, 0, 0), e(L), .00135)
            for q, ln in ((.38, .0062), (.62, .0070), (.82, .0042)):
                for sg in (-1, 1): b = Vector(e(L * q)); bar(b, b + Vector((math.cos(a + sg * math.pi / 3), math.sin(a + sg * math.pi / 3), 0)) * ln, .00095)
            bar(e(L * .24), (L * .24 * math.cos(a + math.pi / 3), L * .24 * math.sin(a + math.pi / 3), 0), .0011)
        fm = pbr('crystal', '#f4faff', .15, coat=.5, emit='#bfe0ff', estr=.55); FL = mesh('FLAKE', vs, fs, fm, fxc, False)
        drop = sphere('drop', .0040, (0, 0, -5), globe.glass_mat('dropm', False), fxc, 20, 12)
        def flk(t, cp):
            nw = R.nose.matrix_world; tip = nw @ Vector((0, .98, .62)); u = (t - 16.75) / (C['flake'] - 16.75)
            nrm = (R.head.matrix_world.to_3x3() @ Vector((0, .93, .36))).normalized()
            if u < 1:
                v = 1 - u; FL.location = tip + Vector((.055 * math.sin(v * 7.5) * v ** .7, .05 * v * math.cos(v * 5) + .04 * v, .235 * v)); tilt = .55 * math.sin(v * 9) * v ** .5; q = nrm.to_track_quat('Z', 'Y').to_euler(); FL.rotation_euler = (q.x * sm(u, .8, 1) + tilt, q.y * sm(u, .8, 1) + .3 * math.cos(v * 6) * v, 2.2 * v); FL.scale = (1,) * 3 if u > -.2 else (.0001,) * 3
            else:
                k = 1 - sm(t, C['melt'] - .22, C['melt'] + .05); FL.location = tip + nrm * .0022; FL.rotation_euler = nrm.to_track_quat('Z', 'Y').to_euler(); FL.scale = (max(1e-4, k),) * 3
            d = sm(t, C['melt'] - .18, C['melt'] + .05) * (1 - sm(t, 19.0, 19.2)); drop.location = tip; drop.scale = (max(1e-4, d),) * 3
        FX.append(flk)
        hz = lambda P: P[:, 2] > H(P[:, 0], P[:, 1]) + .01
        facefree = lambda P: hz(P) & ~((np.abs(P[:, 0]) < .20) & (P[:, 1] > -.05) & (P[:, 1] < 1.5) & (P[:, 2] < .40))
        snowfall('sE', 420, (-1.6, -2.2, -.2), (1.6, .9, 1.6), (.0035, .0095), (.13, .26), .06, seed=2, keep=facefree, camclear=.5)
        snowfall('sE2', 2600, (-16, -26, -7), (16, -2, 10), (.012, .05), (.4, .8), .2, seed=3, keep=hz)
    if S == 'F':
        ins = lambda P: (np.linalg.norm(P - np.array(act.GC), axis=1) < 46.0) & (P[:, 2] > H(P[:, 0], P[:, 1]))
        snowfall('sF1', 700, (-3.5, -3, -.5), (3.5, 6, 4), (.005, .015), (.16, .32), .10, seed=2, keep=ins, camclear=.75)
        snowfall('sF2', 5200, (-40, -28, -7), (40, 52, 40), (.03, .11), (.5, 1.1), .5, seed=3, keep=ins, camclear=6)
        snowfall('sF3', 620, (-44, -32, -7), (44, 56, 56), (.16, .40), (1.6, 3.0), 1.2, seed=9, keep=ins, camclear=72)      # big slow flakes of the finished globe
        # footprints are part of the walk: small dents
        if not A.noset: import room
        K, GC = act.K, Vector(act.GC); rc = col('ROOMF')
        if not A.noset: room.build(rc, outside=True); room.lights(rc)
        else: area('kk', (-4, -4, 5), (0, 0, 1), 3, 700, '#ffc98f', rc); area('kw', (0, 8, 4), (0, 0, 1), 5, 900, '#8fbcff', rc)
        globe.cup(rc)
        sup = [box('bk1', (1.75, 1.25, .24), (.03, 1.62, .135), pbr('bkA', '#27504a', .6, bump=.3, bscale=60), rc, .02, (0, 0, .05)), box('bk1p', (1.71, 1.21, .19), (.045, 1.635, .135), pbr('bkp', '#e8d9b8', .9), rc, .0, (0, 0, .05)), box('bk2', (1.6, 1.15, .23), (-.02, 1.60, .382), pbr('bkB', '#8a5a24', .6, bump=.3, bscale=60), rc, .02, (0, 0, -.04))]
        RE = bpy.data.objects.new('ROOMSCALE', None); link(RE, rc); RE.scale = (K,) * 3; RE.location = GC - Vector((0, 0, 1.04)) * K
        bpy.context.view_layer.update()
        for o in list(rc.all_objects):
            if o is RE or o.parent: continue
            if o.type != 'LIGHT':
                bb = [o.matrix_world @ Vector(v) for v in o.bound_box]
                if max(v.y for v in bb) < -4.6 and not o.children: bpy.data.objects.remove(o); continue
            o.parent = RE
        for o in rc.all_objects:
            if o.type == 'LIGHT' and not o.data.get('k'): o.data['k'] = 1; o.data.energy *= (K * K if o.data.type != 'SUN' else 1)
        tm = {m_.name for o in list(wc.all_objects) + list(fxc.all_objects) if o.type == 'MESH' for m_ in o.data.materials if m_}
        for m_ in {m_ for o in rc.all_objects if o.type == 'MESH' for m_ in o.data.materials if m_}:      # room materials measure distances in room units
            if m_.name in tm or not m_.node_tree: continue
            nt = m_.node_tree
            for g_ in [n_ for n_ in nt.nodes if n_.type == 'NEW_GEOMETRY']:
                tos = [l_.to_socket for l_ in g_.outputs['Position'].links]
                if not tos: continue
                s1 = nt.nodes.new('ShaderNodeVectorMath'); s1.operation = 'SUBTRACT'; s1.inputs[1].default_value = tuple(RE.location); s2 = nt.nodes.new('ShaderNodeVectorMath'); s2.operation = 'SCALE'; s2.inputs['Scale'].default_value = 1 / K
                nt.links.new(g_.outputs['Position'], s1.inputs[0]); nt.links.new(s1.outputs[0], s2.inputs[0])
                for q_ in tos: nt.links.new(s2.outputs[0], q_)
        Q = hero.build(hc, 'g'); GE = bpy.data.objects.new('GE', None); link(GE, hc); GE.scale = (K,) * 3; GE.location = RE.location; Q.root.parent = GE
        for f in FRAMES:
            p = play.giant(f / 24); p.update(scale=3.05, x=0, y=1.055, z=.50); hero.pose(Q, f, **p)
        bg = globe.shell('BIGGLASS', act.GR, .8, globe.glass_mat('biggl', False), rc, 192, 96); bg.location = GC
        # snow outside of the real window, in room units
        r = np.random.default_rng(3); n = 2600; lo = np.array([-14, 9.2, -5]); hi = np.array([14, 22, 9]); B = lo + (hi - lo) * r.random((n, 3)); Rf = r.uniform(.014, .040, n) * K; Vf = r.uniform(.6, 1.1, n); pf = r.uniform(0, 6, n); fput = points('sR', Rf, FM); off = np.array(RE.location)
        def upr(t, cp):
            P = B.copy(); P[:, 2] = lo[2] + np.mod(B[:, 2] - lo[2] - Vf * t, hi[2] - lo[2]); P[:, 0] += .15 * np.sin(t * 1.3 + pf); fput(P * K + off)
        FX.append(upr)
        if skyo is None: skyo = bpy.data.objects.get('sky')
        fades = [m_.node_tree.nodes['FADE'] for m_ in bpy.data.materials if m_.node_tree and 'FADE' in m_.node_tree.nodes]
        def fade(t, cp):
            k = 1 - sm(t, C['sky0'], C['sky1'])
            for n_ in fades: n_.outputs[0].default_value = k
            if hasattr(town, 'set_haze'): town.set_haze(k); town.set_fill(1 - k)
            vis = t > C['sky0'] - .02
            for o in rc.objects: o.hide_render = not vis
            for o in hc.objects:
                if o.name.startswith('g') and o.name[1:2] not in ('l',): o.hide_render = not vis
            if skyo is not None and hasattr(skyo, 'hide_render'): skyo.hide_render = k < .001
        FX.append(fade)

def only_hero(l, objs):
    c = bpy.data.collections.new('LL_' + l.name)
    for o in objs: c.objects.link(o)
    l.light_linking.receiver_collection = c
for o in wc.all_objects:
    if o.type == 'LIGHT' and S != 'F': o.visible_glossy = False
HO = [o for o in hc.objects if o.name.startswith('h') and o.type != 'EMPTY']
if S in 'A B B2 C D'.split():
    hk = area('LK', (1.2, 6.5, 2.6), (0, .4, .9), 1.6, 1, '#dbe8ff', fxc); hr = area('LR', (-2.4, -1.4, 2.6), (0, .4, .9), .8, 1, '#ffb868', fxc)
    pw = dict(A=(26, 22), B=(26, 22), B2=(24, 22), C=(24, 20), D=(14, 0))[S]
    for l, w in ((hk, pw[0]), (hr, pw[1])): l.data.energy = w; only_hero(l, HO); l.parent = G.loc; l.location.z -= 1.04
    for l in (hk, hr): l.visible_camera = False; l.visible_transmission = False; l.visible_glossy = False
if S in ('E', 'F'):
    if S == 'E': hk = area('LK', (-.9, 1.5, .75), (0, 0, .15), .5, 7.5, '#ffd9a6', fxc); hr = area('LR', (.8, -.9, .7), (0, 0, .15), .4, 2.2, '#cfe2ff', fxc)
    else: hk = area('LK', (-1.6, .9, .9), (0, -.1, .15), .6, 2.6, '#ffb468', fxc); hr = area('LR', (1.4, -1.6, 1.4), (0, -.1, .15), .8, 2.2, '#ffe2bd', fxc)
    for l in (hk, hr): only_hero(l, HO); l.visible_camera = False; l.visible_transmission = False; l.visible_glossy = False
if S == 'A' and os.environ.get('DBG'):
    for l in (hk, hr):
        if l.name in os.environ['DBG']: l.data.energy = 0
if S == 'F':
    rl = bpy.data.collections.new('LL_room')
    for o in list(rc.all_objects) + [o for o in hc.objects if o.name.startswith('g')]:
        if o.type not in ('LIGHT', 'EMPTY'): rl.objects.link(o)
    for o in list(rc.all_objects):
        if o.type == 'LIGHT':
            o.light_linking.receiver_collection = rl
            if o.name.startswith(('L_key', 'L_rim', 'L_ceiling')): o.visible_glossy = False
    tl = bpy.data.collections.new('LL_town')
    for o in list(wc.all_objects) + list(fxc.all_objects) + [o for o in hc.objects if not o.name.startswith('g')]:
        if o.type not in ('LIGHT', 'EMPTY') and o.name not in tl.objects: tl.objects.link(o)
    for o in list(wc.all_objects):
        if o.type == 'LIGHT' and o.data.type == 'SUN': o.light_linking.receiver_collection = tl; o.light_linking.blocker_collection = tl      # the room must not throw a shadow on the town when it appears
    mn = bpy.data.lights['town_moon']; me0 = mn.energy
    # a little of the warm room on the miniature, so that it belongs to the desk
    wl = area('WARM', (-95, -70, 120), (0, 12, 0), 60, 0, '#cddcff', fxc); wl.visible_camera = False; wl.visible_glossy = False; wl.light_linking.receiver_collection = tl; wl.light_linking.blocker_collection = tl
    for f in FRAMES: t = f / 24; k = sm(t, C['sky0'], C['sky1']); wl.data.energy = 26000 * k; wl.data.keyframe_insert('energy', frame=f); mn.energy = me0 * (1 - .5 * k); mn.keyframe_insert('energy', frame=f); hk.data.energy = 2.6 + 9 * k; hk.data.keyframe_insert('energy', frame=f); hr.data.energy = 2.2 + 9 * k; hr.data.keyframe_insert('energy', frame=f)
cam = camera()
def bake_cam():
    for f in range(f0 - 1, f1 + 2):
        c = act.cam(f / 24, S); set_camera(cam, c)
        for q in ('location', 'rotation_quaternion'): cam.keyframe_insert(q, frame=f)
        cam.data.keyframe_insert('lens', frame=f)
        if cam.data.dof.use_dof: cam.data.dof.keyframe_insert('focus_distance', frame=f); cam.data.dof.keyframe_insert('aperture_fstop', frame=f)
bake_cam()
# linear keys everywhere
for ac in bpy.data.actions:
    for ly in ac.layers:
        for st in ly.strips:
            for cb in st.channelbags:
                for fc in cb.fcurves:
                    fc.keyframe_points.foreach_set('interpolation', [1] * len(fc.keyframe_points))
if A.check:
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get(); bad = {}
    if S in 'A B B2 C D'.split():
        inn = [o for o in hc.objects if o.type == 'MESH' and (o.parent == G.lvl or (o.parent and o.parent.name == 'cot')) and o.name not in ('ground', 'breath') and not o.name.startswith('h')]
        scn.frame_set(f0); L = G.lvl.matrix_world.inverted(); vs = []; ps = []; nm = []
        for o in inn:
            e = o.evaluated_get(dg); m = e.to_mesh(); b = len(vs); T = L @ o.matrix_world; vs += [T @ v.co for v in m.vertices]; ps += [[b + i for i in p.vertices] for p in m.polygons]; nm += [o.name] * len(m.polygons); e.to_mesh_clear()
        IB = BVHTree.FromPolygons(vs, ps); mr = 0
        for f in range(f0, f1):
            scn.frame_set(f); L = G.lvl.matrix_world.inverted(); hit = {}; rr = 0
            for o in HO:
                if o.type != 'MESH' or o.hide_render: continue
                e = o.evaluated_get(dg); m = e.to_mesh(); T = L @ o.matrix_world; v2 = [T @ v.co for v in m.vertices]; r2 = max(v.length for v in v2)
                if r2 > .708: hit['GLASS ' + o.name] = round(r2 - .708, 3)
                for a_, b_ in IB.overlap(BVHTree.FromPolygons(v2, [list(p.vertices) for p in m.polygons])): hit[nm[a_] + '/' + o.name] = 1
                e.to_mesh_clear()
            for k_, v_ in hit.items(): bad.setdefault(k_, []).append((f, v_))
    for k_, v_ in bad.items(): print('HIT', k_, 'frames', v_[0][0], '-', v_[-1][0], 'n', len(v_), 'max', max(x[1] for x in v_))
    print('CHECK', S, 'pairs', len(bad)); sys.exit()
Qs = dict(draft=(960, 540, 24, .06), tiny=(640, 360, 12, .1), mid=(1920, 1080, 48, .03), final=(1920, 1080, int(os.environ.get('SPP', 96)), float(os.environ.get('THR', .02))))[A.q]
s = cycles(Qs[2], Qs[0], Qs[1], Qs[3]); s.render.use_motion_blur = True; s.render.motion_blur_shutter = .5
s.render.motion_blur_position = 'CENTER'
if os.environ.get('BN'): db, gb, mb, tb = map(int, os.environ['BN'].split(',')); s.cycles.diffuse_bounces = db; s.cycles.glossy_bounces = gb; s.cycles.max_bounces = mb; s.cycles.transparent_max_bounces = tb
cam.data.clip_start = .02 if S != 'F' else .05; cam.data.clip_end = 40000
out = A.out or os.path.join(os.path.dirname(HERE), 'prev', 'film_' + A.q); os.makedirs(out, exist_ok=True)
if A.frames: fr = [int(x) for x in A.frames.split(',')]
elif A.range: a, b = map(int, A.range.split('-')); fr = list(range(a, b + 1))
else: fr = list(range(f0, f1))
if A.step:                                       # coarse to fine
    o = []; st = A.step
    while st >= 1: o += [f for f in fr if (f - f0) % st == 0 and f not in o]; st //= 2
    fr = o if A.q == 'final' else [f for f in fr if (f - f0) % A.step == 0]
print('BUILD', round(time.time() - T0, 1), 's', len(bpy.data.objects), 'objects', flush=True)
if A.save: bpy.ops.wm.save_as_mainfile(filepath=A.save)
for f in fr:
    fn = os.path.join(out, f'{f:05d}.png')
    if A.q == 'final' and os.path.exists(fn): continue
    t1 = time.time(); scn.frame_set(f); cp = tuple(cam.matrix_world.translation)
    for u in FX: u(f / 24, cp)
    s.render.filepath = fn[:-4] + '.tmp.png'; bpy.ops.render.render(write_still=True); os.replace(fn[:-4] + '.tmp.png', fn)
    print('FRAME', f, round(time.time() - t1, 1), flush=True)
