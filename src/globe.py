"""Small snow globe: cup, glass shell (rolls), level interior with a cottage. Ball space: centre at the origin."""
from common import *
R = .72; GZ = -.34     # ground height inside

def glass_mat(name='glass', frost=True, tint='#f4fbff'):
    m = M(name); lp = m.n('ShaderNodeLightPath')
    g = m.n('ShaderNodeBsdfGlass', Roughness=0.0, IOR=1.45); g.inputs['Color'].default_value = srgb(tint)
    tr = m.n('ShaderNodeBsdfTransparent'); tr.inputs['Color'].default_value = (.97, .985, 1, 1)
    mx = m.n('ShaderNodeMath', dict(operation='MAXIMUM')); m.l(lp, 'Is Shadow Ray', mx, 0); m.l(lp, 'Is Diffuse Ray', mx, 1)
    last = g
    if frost:
        tc = m.n('ShaderNodeTexCoord'); d = m.n('ShaderNodeBsdfDiffuse', Roughness=.8); d.inputs['Color'].default_value = (.85, .92, 1, 1)
        a = m.n('ShaderNodeTexVoronoi', dict(feature='DISTANCE_TO_EDGE'), Scale=9.0); b = m.n('ShaderNodeTexNoise', Scale=3.2, Detail=6.0, Roughness=.65)
        w = m.n('ShaderNodeTexNoise', Scale=6.0, Detail=5.0); mixv = m.n('ShaderNodeMixRGB', Fac=.16)
        m.l(tc, 'Object', b, 'Vector'); m.l(tc, 'Object', w, 'Vector'); m.l(tc, 'Object', mixv, 1); m.l(w, 'Color', mixv, 2); m.l(mixv, 'Color', a, 'Vector')
        r1 = m.ramp([(0, (1, 1, 1, 1)), (.035, (0, 0, 0, 1))], a, 'Distance'); r2 = m.ramp([(.56, (0, 0, 0, 1)), (.70, (1, 1, 1, 1))], b)
        # only two frosty caps left and right (|x| large), so the rolling axis sides show the spin and the front stays clean
        sx = m.n('ShaderNodeSeparateXYZ'); m.l(tc, 'Object', sx, 'Vector'); ab = m.n('ShaderNodeMath', dict(operation='ABSOLUTE')); m.l(sx, 'X', ab, 0)
        mr = m.n('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = .30; mr.inputs['From Max'].default_value = .66; m.l(ab, 'Value', mr, 'Value')
        p1 = m.n('ShaderNodeMath', dict(operation='MULTIPLY')); m.l(r1, 'Color', p1, 0); m.l(r2, 'Color', p1, 1)
        p1b = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); m.l(p1, 'Value', p1b, 0); p1b.inputs[1].default_value = .55; m.l(r2, 'Color', p1b, 2)
        p2 = m.n('ShaderNodeMath', dict(operation='MULTIPLY')); m.l(p1b, 'Value', p2, 0); m.l(mr, 'Result', p2, 1)
        p3 = m.n('ShaderNodeMath', dict(operation='MULTIPLY', use_clamp=True)); m.l(p2, 'Value', p3, 0); p3.inputs[1].default_value = .17
        x = m.n('ShaderNodeMixShader'); m.l(p3, 'Value', x, 'Fac'); m.l(g, 'BSDF', x, 1); m.l(d, 'BSDF', x, 2); last = x
    y = m.n('ShaderNodeMixShader'); m.l(mx, 'Value', y, 'Fac'); m.t.links.new(last.outputs[0], y.inputs[1]); m.l(tr, 'BSDF', y, 2)
    m.surf(y); return m.mat

def shell(name, r, th, mat, c, seg=128, rings=64):
    a = sphere(name, r, (0, 0, 0), mat, c, seg, rings)
    bm = bmesh.new(); bm.from_mesh(a.data); b = bmesh.new(); bmesh.ops.create_uvsphere(b, u_segments=seg, v_segments=rings, radius=r - th)
    bmesh.ops.reverse_faces(b, faces=b.faces); me = bpy.data.meshes.new('tmp'); b.to_mesh(me); b.free(); bm.from_mesh(me); bm.to_mesh(a.data); bm.free(); a.data.shade_smooth(); bpy.data.meshes.remove(me)
    return a

def cup(c):
    w = M('cupwood'); p = w.n('ShaderNodeBsdfPrincipled', Roughness=.38); p.inputs['Coat Weight'].default_value = .35; p.inputs['Coat Roughness'].default_value = .2
    tc = w.n('ShaderNodeTexCoord'); mp = w.n('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1.2, 1.2, 9); w.l(tc, 'Object', mp, 'Vector')
    nz = w.n('ShaderNodeTexNoise', Scale=3.5, Detail=9.0, Distortion=1.2); w.l(mp, 'Vector', nz, 'Vector')
    r = w.ramp([(.28, srgb('#3a1a0c')), (.5, srgb('#6e3517')), (.72, srgb('#94532a'))], nz); w.l(r, 'Color', p, 'Base Color')
    b = w.n('ShaderNodeBump', Strength=.15, Distance=.01); w.l(nz, 'Fac', b, 'Height'); w.l(b, 'Normal', p, 'Normal'); w.surf(p)
    brass = pbr('brass', '#c8923c', .24, 1, bump=.08, bscale=30, vary=.1)
    pr = [(0, 0), (.60, 0), (.625, .015), (.63, .045), (.61, .07), (.575, .085), (.56, .11), (.575, .14), (.57, .165), (.52, .20), (.475, .245), (.455, .29), (.462, .33), (.49, .36), (.505, .385), (.50, .41), (.475, .425), (.44, .425)]
    inner = [(rr, 1.04 - math.sqrt(.735 ** 2 - rr ** 2)) for rr in (.41, .33, .22, .11, 0)]
    a = lathe('cup', pr + inner, w.mat, c, 96)
    t = lathe('cupband', [(.571, .100), (.584, .104), (.588, .125), (.584, .146), (.571, .150)], brass, c, 96)
    # brass studs round the foot
    for i in range(28):
        an = 2 * math.pi * i / 28; sphere(f'stud{i}', .0095, (.462 * math.cos(an), .462 * math.sin(an), .30), brass, c, 12, 8)
    f = lathe('cupfelt', [(.40, .423), (.43, .431), (.47, .430), (.478, .424)], pbr('felt', '#7a1f1c', .95, sheen=.6), c, 64)
    return a

def pine(name, h, r, c, par, loc, snow, green, seed=0, snowy=.8):
    """layered little fir: many drooping needles as thin cones is heavy, so ruffled skirts with snow on top"""
    rng = np.random.default_rng(seed); vs = []; fs = []; vs2 = []; fs2 = []
    tiers = 6; seg = 44
    for k in range(tiers):
        u = k / tiers; z0 = h * (.14 + .80 * u); z1 = z0 + h * .34 * (1 - .35 * u); r0 = r * (1 - u) ** .85 + .008; ph = rng.uniform(0, 6)
        for (V, F, off, rs, cut) in ((vs, fs, 0, 1, 0.), (vs2, fs2, .006, .84, .40)):
            base = len(V)
            for j in range(7):
                q = j / 6; q = cut + (1 - cut) * q if cut else q
                for i in range(seg):
                    a = 2 * math.pi * i / seg; ruf = 1 + (1 - q) * (.15 * math.sin(a * 11 + ph + 5 * u) + .10 * math.sin(a * 19 + ph * 3) + .05 * math.sin(a * 4 + 2 * ph) + (0 if not cut else .10 * math.sin(a * 5 + ph) + .08 * math.sin(a * 3 - ph)))
                    rr = r0 * (1 - q) ** .9 * ruf * rs; zz = z0 + (z1 - z0) * q - .05 * h * (1 - q) ** 3 + off * (1 if q > cut else .2)
                    V.append((rr * math.cos(a), rr * math.sin(a), zz))
            for j in range(6):
                for i in range(seg): F.append((base + j * seg + i, base + j * seg + (i + 1) % seg, base + (j + 1) * seg + (i + 1) % seg, base + (j + 1) * seg + i))
    a = mesh(name, vs, fs, green, c, True, loc); a.parent = par; s = a.modifiers.new('s', 'SOLIDIFY'); s.thickness = .006
    b = mesh(name + 's', vs2, fs2, snow, c, True, loc); b.parent = par; s = b.modifiers.new('s', 'SOLIDIFY'); s.thickness = .014; s.offset = 1
    t = tube(name + 't', [(0, 0, -.02), (0, 0, h * .3)], r * .10, bpy.data.materials.get('bark') or pbr('bark', '#3c2414', .9, bump=.5), c); t.parent = par; t.location = loc
    return a

def cottage(c, par, loc, yaw, snow):
    e = bpy.data.objects.new('cot', None); link(e, c); e.parent = par; e.location = loc; e.rotation_euler = (0, 0, yaw)
    wall = pbr('cotwall', '#d9c3a0', .85, bump=.5, bscale=40, vary=.12); timb = pbr('cottimb', '#4a2a18', .8, bump=.4, bscale=50); win = emit_mat('cotwin', '#ffb347', 7)
    roof = pbr('cotroof', '#7d3a2a', .8, bump=.4, bscale=60, vary=.15); door = pbr('cotdoor', '#2f5d57', .55, bump=.2, bscale=40); stone = pbr('cotstone', '#7b7470', .9, bump=.8, bscale=35, vary=.25)
    W, D, Hh, Rr = .20, .21, .150, .125
    def ad(o): o.parent = e; return o
    # gable body as one mesh, front looks +X
    v = [(-W/2, -D/2, 0), (W/2, -D/2, 0), (W/2, D/2, 0), (-W/2, D/2, 0), (-W/2, -D/2, Hh), (W/2, -D/2, Hh), (W/2, D/2, Hh), (-W/2, D/2, Hh), (-W/2, 0, Hh + Rr), (W/2, 0, Hh + Rr)]
    f = [(0, 3, 2, 1), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 9, 5), (3, 0, 4, 8, 7), (4, 5, 9, 8), (6, 7, 8, 9)]
    bevel(ad(mesh('cotbody', v, f, wall, c, False)), .004, 2)
    ang = math.atan2(Rr, D / 2); ln = math.hypot(Rr, D / 2) + .045
    for s in (-1, 1):
        cy = s * (D / 4 + .012); cz = Hh + Rr / 2 - .006
        ad(box('cotrf', (W + .06, ln, .012), (0, cy, cz), roof, c, .004, (-s * ang, 0, 0)))
        # soft snow slab
        n = 26; vs = []; fs = []; rg = np.random.default_rng(5 + s)
        ph = rg.uniform(0, 6, 4)
        for i in range(n + 1):
            for j in range(n + 1):
                x = (i / n - .5); y = (j / n - .5); ed = (1 - abs(2 * x) ** 6) * (1 - abs(2 * y) ** 6)
                wv = .012 * math.sin(9 * x + ph[0]) * (y * s < -.2)
                vs.append((x * (W + .072), y * (ln + .008) + (wv if y * s < -.3 else 0) * -1, .006 + (.034 + .007 * math.sin(7 * x + ph[1]) + .006 * math.sin(8 * y + ph[2])) * max(0, ed) ** .5))
        for i in range(n):
            for j in range(n): k = i * (n + 1) + j; fs.append((k, k + n + 1, k + n + 2, k + 1))
        o = ad(mesh('cotsn', vs, fs, snow, c, True, (0, cy, cz))); o.rotation_euler = (-s * ang, 0, 0)
    ad(tube('cotridge', [(-W / 2 - .034, 0, Hh + Rr + .020), (0, 0, Hh + Rr + .026), (W / 2 + .034, 0, Hh + Rr + .020)], .019, snow, c))
    # front
    X = W / 2
    ad(box('cotdoorf', (.010, .064, .098), (X, -.045, .047), timb, c, .003)); ad(box('cotdoor', (.012, .050, .088), (X + .002, -.045, .044), door, c, .003))
    ad(sphere('knob', .0036, (X + .011, -.028, .045), bpy.data.materials.get('brass') or pbr('brass', '#c8923c', .24, 1), c, 12, 8))
    wr = ad(lathe('wreath', [(.0125, -.004), (.0165, -.002), (.0165, .002), (.0125, .004), (.0085, .002), (.0085, -.002), (.0125, -.004)], pbr('wre', '#2f5b2c', .9, bump=1, bscale=200), c, 24, (X + .011, -.045, .068))); wr.rotation_euler = (0, math.pi / 2, 0)
    def window(y, z, w, h):
        ad(box('wf', (.010, w + .014, h + .014), (X, y, z), timb, c, .002)); ad(box('wg', (.011, w, h), (X + .0015, y, z), win, c, 0))
        ad(box('wm', (.013, .0035, h), (X + .002, y, z), timb, c, 0)); ad(box('wm', (.013, w, .0035), (X + .002, y, z), timb, c, 0))
        ad(tube('ws', [(X + .009, y - w / 2 - .008, z - h / 2 - .003), (X + .010, y, z - h / 2 - .001), (X + .009, y + w / 2 + .008, z - h / 2 - .003)], .0055, snow, c))
    window(.050, .062, .054, .050); window(0, .185, .040, .042)
    for s, yy in ((1, D / 2),):       # side window towards +Y
        o = ad(box('wf2', (.060, .010, .060), (-.01, yy, .075), timb, c, .002)); ad(box('wg2', (.046, .011, .046), (-.01, yy + .0015, .075), win, c, 0)); ad(box('wm2', (.0035, .013, .046), (-.01, yy + .002, .075), timb, c, 0)); ad(box('wm2', (.046, .013, .0035), (-.01, yy + .002, .075), timb, c, 0))
    for y in (-D / 2, D / 2): ad(box('post', (.014, .014, Hh), (X, y, Hh / 2), timb, c, .003))
    ad(box('beam', (.013, D + .01, .013), (X, 0, Hh), timb, c, .003))
    ad(box('chim', (.040, .040, .12), (-.045, .045, Hh + Rr - .005), stone, c, .005)); ad(sphere('chims', 1, (-.045, .045, Hh + Rr + .058), snow, c, 20, 12, (.027, .027, .012)))
    ad(box('step', (.045, .075, .014), (X + .022, -.045, .004), stone, c, .004))
    point('cotl', (0, 0, 0), .06, '#ffb050', .02, c).parent = e; bpy.data.objects['cotl'].location = (X + .07, .01, .07)
    return e

def interior(c, par):
    snow = snow_mat('insnow', '#eef3ff', .2); green = pbr('fir', '#2c5a3a', .85, bump=.7, bscale=120, vary=.25)
    # ground: heightfield disc that meets the glass, and the white bulk below
    rg = math.sqrt((R - .022) ** 2 - GZ ** 2); vs = [(0, 0, GZ)]; fs = []; nr, ns = 34, 96
    def gh(x, y):
        path = math.exp(-(x / .17) ** 4); m = .040 * math.exp(-((x + .34) ** 2 + (y - .05) ** 2) / .05) + .035 * math.exp(-((x - .42) ** 2 + (y + .1) ** 2) / .03)
        return GZ + (1 - path) * (m + .012 * float(noise(x * 9, y * 9, 4))) + path * .0015 * float(noise(x * 20, y * 20, 5))
    for i in range(1, nr + 1):
        for j in range(ns):
            a = 2 * math.pi * j / ns; rr = rg * i / nr; x, y = rr * math.cos(a), rr * math.sin(a); z = gh(x, y); lim = math.sqrt(max(.01, (R - .018) ** 2 - z * z)); k = min(1, lim / max(rr, 1e-6)); vs.append((x * k, y * k, z))
    for j in range(ns): fs.append((0, 1 + j, 1 + (j + 1) % ns))
    for i in range(nr - 1):
        for j in range(ns): b = 1 + i * ns; fs.append((b + j, b + ns + j, b + ns + (j + 1) % ns, b + (j + 1) % ns))
    b = 1 + (nr - 1) * ns; last = b
    for q in range(1, 15):
        th = math.asin(-GZ / (R - .018)) + (math.pi / 2 - math.asin(-GZ / (R - .018))) * q / 14; st = len(vs)
        for j in range(ns): a = 2 * math.pi * j / ns; vs.append(((R - .018) * math.cos(th) * math.cos(a), (R - .018) * math.cos(th) * math.sin(a), -(R - .018) * math.sin(th)))
        for j in range(ns): fs.append((last + j, st + j, st + (j + 1) % ns, last + (j + 1) % ns))
        last = st
    g = mesh('ground', vs, fs, snow, c); g.parent = par
    cottage(c, par, (-.325, .0, GZ + .028), .22, snow)
    pine('p1', .40, .105, c, par, (-.40, .27, GZ + .01), snow, green, 1); pine('p2', .27, .080, c, par, (-.22, .43, GZ), snow, green, 2)
    pine('p3', .33, .090, c, par, (-.30, -.33, GZ + .01), snow, green, 3); pine('p4', .19, .062, c, par, (.32, -.47, GZ), snow, green, 4); pine('p5', .23, .07, c, par, (-.12, -.54, GZ), snow, green, 5)
    # lamp post
    dk = pbr('iron', '#20242a', .5, .7); px, py = -.175, .235
    t = tube('post', [(px, py, GZ - .01), (px, py, GZ + .165), (px + .012, py, GZ + .188), (px + .036, py, GZ + .188)], .0055, dk, c); t.parent = par
    a = lathe('lcap', [(0, .018), (.018, .006), (.020, .002), (.004, .002)], dk, c, 20, (px + .036, py, GZ + .166)); a.parent = par
    a = sphere('lbulb', 1, (px + .036, py, GZ + .154), emit_mat('lampm', '#ffc56b', 22), c, 16, 10, (.011, .011, .015)); a.parent = par
    p = point('lampl', (px + .036, py, GZ + .150), .08, '#ffb45a', .015, c); p.parent = par; p.visible_camera = False; bpy.data.objects['cotl'].visible_camera = False; bpy.data.objects['cotl'].visible_transmission = False; p.visible_transmission = False
    # crooked fence by the cottage
    for i in range(6):
        x = -.17 - .012 * i * (i % 2); y = -.17 - .032 * i; b = box('pk', (.008, .016, .052), (x + .02, y, GZ + .026), pbr('pick', '#8a5a36', .85, bump=.4) if i == 0 else bpy.data.materials['pick'], c, .002, (.05 * (-1) ** i, .06 * math.sin(i * 2), .1)); b.parent = par
    b = box('rail', (.006, .19, .009), (-.158, -.25, GZ + .036), bpy.data.materials['pick'], c, .002, (.02, 0, .13)); b.parent = par
    return snow

def build(c):
    G = type('G', (), {})()
    pbrass = cup(c)
    G.loc = bpy.data.objects.new('Gloc', None); link(G.loc, c); G.lvl = bpy.data.objects.new('Glvl', None); link(G.lvl, c); G.lvl.parent = G.loc
    G.sh = shell('glass', R, .012, glass_mat(), c); G.sh.parent = G.loc; G.sh.rotation_mode = 'XYZ'
    interior(c, G.lvl)
    # breath on the glass: patch just inside the front, faint
    m = M('breath'); tc = m.n('ShaderNodeTexCoord'); ln = m.n('ShaderNodeVectorMath', dict(operation='LENGTH')); m.l(tc, 'Object', ln, 0)
    v = m.n('ShaderNodeValue'); v.name = 'SIZE'; v.outputs[0].default_value = .08
    dv = m.n('ShaderNodeMath', dict(operation='DIVIDE')); m.l(ln, 'Value', dv, 0); m.l(v, 'Value', dv, 1)
    nz = m.n('ShaderNodeTexNoise', Scale=60.0, Detail=4.0); m.l(tc, 'Object', nz, 'Vector')
    ad = m.n('ShaderNodeMath', dict(operation='MULTIPLY_ADD')); m.l(nz, 'Fac', ad, 0); ad.inputs[1].default_value = .35; m.l(dv, 'Value', ad, 2)
    r = m.ramp([(.45, (1, 1, 1, 1)), (1.15, (0, 0, 0, 1))], ad, 'Value'); al = m.n('ShaderNodeValue'); al.name = 'ALPHA'; al.outputs[0].default_value = .3
    mu = m.n('ShaderNodeMath', dict(operation='MULTIPLY')); m.l(r, 'Color', mu, 0); m.l(al, 'Value', mu, 1)
    d = m.n('ShaderNodeBsdfTranslucent'); d.inputs['Color'].default_value = (.9, .95, 1, 1); d2 = m.n('ShaderNodeBsdfDiffuse'); d2.inputs['Color'].default_value = (.9, .95, 1, 1); a1 = m.n('ShaderNodeAddShader'); m.l(d, 'BSDF', a1, 0); m.l(d2, 'BSDF', a1, 1)
    tr = m.n('ShaderNodeBsdfTransparent'); x = m.n('ShaderNodeMixShader'); m.l(mu, 'Value', x, 'Fac'); m.l(tr, 'BSDF', x, 1); m.l(a1, 'Shader', x, 2); m.surf(x)
    n = 24; vs = []; fs = []; rr = R - .0135; cz = -.168; cy = math.sqrt(rr * rr - cz * cz)
    for i in range(n + 1):
        for j in range(n + 1):
            X = (i / n - .5) * .34; Z = (j / n - .5) * .30; p = Vector((X, cy, cz + Z)).normalized() * rr; vs.append((p.x, p.y - cy, p.z - cz))
    for i in range(n):
        for j in range(n): k = i * (n + 1) + j; fs.append((k, k + n + 1, k + n + 2, k + 1))
    G.breath = mesh('breath', vs, fs, m.mat, c, True, (0, cy, cz)); G.breath.parent = G.lvl; G.breath_mat = m.mat
    return G
