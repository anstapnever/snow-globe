"""The felt creature. Feet at z=0, looks +Y, .30 BU tall. Static furry parts moved only by transforms."""
from common import *

HEAD_C = Vector((0, 0, .203)); HEAD_R = np.array([.103, .093, .088]); NECK = Vector((0, 0, .128))
BODY_C = np.array([0, 0, .085]); BODY_R = np.array([.079, .071, .066])
SH = .062, .0, .108           # shoulder
ARM_L = .066

def fur_mat(name='fur', dark=False):
    m = M(name)
    a = m.n('ShaderNodeAttribute', dict(attribute_name='col', attribute_type='GEOMETRY'))
    h = m.n('ShaderNodeBsdfHairPrincipled', dict(parametrization='COLOR'))
    for k, v in dict(Roughness=.38).items(): h.inputs[k].default_value = v
    for k in ('Radial Roughness', 'Random Color', 'Random Roughness', 'Coat'):
        if k in h.inputs: h.inputs[k].default_value = {'Radial Roughness': .55, 'Random Color': .0, 'Random Roughness': .1, 'Coat': .0}[k]
    m.l(a, 'Color', h, 'Color')
    d = m.n('ShaderNodeBsdfDiffuse'); m.l(a, 'Color', d, 'Color')
    x = m.n('ShaderNodeMixShader', Fac=.6); m.l(h, 'BSDF', x, 1); m.l(d, 'BSDF', x, 2); m.surf(x); return m.mat

def headskin_mat(tag):
    m = M(tag + 'hskin'); a = m.n('ShaderNodeAttribute', dict(attribute_name='col')); p = m.n('ShaderNodeBsdfPrincipled', Roughness=.9); m.l(a, 'Color', p, 'Base Color'); m.surf(p); return m.mat

def surf_samples(verts, faces, n, rng):
    v = np.asarray(verts); f = np.asarray(faces)
    t = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]) if f.shape[1] == 4 else f
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    nn = np.cross(b - a, c - a); ar = np.linalg.norm(nn, axis=1); p = ar / ar.sum()
    i = rng.choice(len(t), n, p=p); r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    P = (1 - r1)[:, None] * a[i] + (r1 * (1 - r2))[:, None] * b[i] + (r1 * r2)[:, None] * c[i]
    return P

def hair(name, P, Nrm, length, color, mat, c, comb=(0, 0, -.35), rad=.00042, curl=.35, seed=1, pts=5, clump=.5):
    """P roots, Nrm normals, length (n,), color (n,3) linear."""
    rng = np.random.default_rng(seed); n = len(P)
    comb = np.broadcast_to(np.asarray(comb, float), P.shape)
    # clumps: hairs share a direction noise by position
    q = P * 85
    cn = np.stack([np.sin(q[:, 1] * 1.7 + 3 * np.sin(q[:, 2] * .9) + k * 2.1) * np.cos(q[:, 0] * 1.3 + k + 2 * np.sin(q[:, 1] * .7)) for k in range(3)], 1)
    d = Nrm + comb + clump * .5 * cn + rng.normal(0, .16, (n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    tang = np.cross(d, rng.normal(0, 1, (n, 3))); tang /= np.linalg.norm(tang, axis=1)[:, None] + 1e-9
    s = np.linspace(0, 1, pts)
    L = length[:, None]
    X = np.zeros((n, pts, 3))
    for k, u in enumerate(s):
        X[:, k] = P - Nrm * .002 + d * L * u + (comb * .55 + tang * curl) * L * u * u
    cu = bpy.data.hair_curves.new(name); cu.add_curves([pts] * n)
    cu.attributes['position'].data.foreach_set('vector', X.astype(np.float32).ravel())
    r = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT')
    r.data.foreach_set('value', np.tile(rad * (1 - .75 * s ** 1.5), n).astype(np.float32))
    ca = cu.attributes.new('col', 'FLOAT_COLOR', 'CURVE')
    v = np.clip(color * rng.uniform(.82, 1.14, (n, 1)), 0, 1)
    ca.data.foreach_set('color', np.concatenate([v, np.ones((n, 1))], 1).astype(np.float32).ravel())
    cu.materials.append(mat)
    return link(bpy.data.objects.new(name, cu), c)

def ellipsoid(cx, r, seg=48, rings=32, shape=None):
    """returns verts, quads(with tris at the poles skipped), used for fur and skin"""
    v = []; f = []
    for j in range(rings + 1):
        a = -math.pi / 2 + math.pi * j / rings
        for i in range(seg):
            b = 2 * math.pi * i / seg
            d = np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])
            p = d * r
            if shape: p = shape(p, d)
            v.append(p + cx)
    for j in range(rings):
        for i in range(seg):
            k = (i + 1) % seg; f.append((j * seg + i, j * seg + k, (j + 1) * seg + k, (j + 1) * seg + i))
    return np.array(v), np.array(f)

def lin(h): return np.array(srgb(h)[:3])
def ss(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)

HONEY, CREAM, DEEP, PINK, RED = lin('#ffc648'), lin('#fff0c8'), lin('#ee9420'), lin('#ff7a5c'), lin('#e02a22')

def head_shape(p, d):
    # soft square-ish bun, cheeks fuller at the bottom, flat face plane
    k = 1 + .05 * (1 - d[2] ** 2) * (d[2] < .1) * (1 - abs(d[2] + .3))
    q = p * np.array([k, k, 1.]); q[1] = q[1] if q[1] < .078 else .078 + (q[1] - .078) * .55
    return q
def body_shape(p, d):
    k = 1 + .10 * max(0, -d[2]) - .05 * max(0, d[2]); return p * np.array([k, k, 1.])

def face_point(x, z, off=0.):
    """point on the head surface (front) for face coordinates x,z in head space"""
    r = HEAD_R; zc = z - HEAD_C.z
    k = max(0., 1 - (x / r[0]) ** 2 - (zc / r[2]) ** 2); y = r[1] * math.sqrt(k)
    y = y if y < .078 else .078 + (y - .078) * .55
    n = Vector((x / r[0] ** 2, y / r[1] ** 2 * 1.4, zc / r[2] ** 2)).normalized()
    return Vector((x, y, z)) + n * off, n

EYE_X, EYE_Z = .042, .203
class Rig: pass

def empty(name, parent, loc=(0, 0, 0), c=None):
    e = bpy.data.objects.new(name, None); e.empty_display_size = .01; link(e, c); e.parent = parent; e.location = loc
    return e

def build(c, tag='h', hairs=1.0, seed=3):
    rng = np.random.default_rng(seed); R = Rig(); R.tag = tag
    fur = fur_mat(tag + 'fur')
    skin = pbr(tag + 'skin', '#d98a1a', .9); redm = pbr(tag + 'red', '#b81e1a', .85, sheen=.4)
    R.root = empty(tag + 'root', None, c=c); R.root.rotation_mode = 'XYZ'
    R.tilt = empty(tag + 'tilt', R.root, c=c); R.sq = empty(tag + 'sq', R.tilt, c=c)
    R.head = empty(tag + 'head', R.sq, NECK, c)
    H = lambda p: tuple(Vector(p) - NECK)          # head space -> local of head empty
    parts = []
    def put(o, par, loc=None):
        o.parent = par
        if loc is not None: o.location = loc
        parts.append(o); return o
    # ----- head
    v, f = ellipsoid(np.array(HEAD_C), HEAD_R * .985, 64, 40, head_shape)
    sk = mesh(tag + 'headskin', v - np.array(NECK), f, headskin_mat(tag), c); put(sk, R.head)
    fr_ = ss((v[:, 1] - HEAD_C.y) / HEAD_R[1], .1, .6); mz_ = fr_ * np.exp(-((v[:, 0] / .050) ** 2 + ((v[:, 2] - .163) / .028) ** 2) ** 1.6)
    vc = lin('#e59a26') + (lin('#f6dfae') - lin('#e59a26')) * mz_[:, None]
    ca = sk.data.color_attributes.new('col', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.concatenate([vc, np.ones((len(vc), 1))], 1).astype(np.float32).ravel())
    n = int(105000 * hairs); P = surf_samples(v, f, n, rng)
    q = (P - np.array(HEAD_C)) / HEAD_R; N = q / HEAD_R; N /= np.linalg.norm(N, axis=1)[:, None]
    front = ss(N[:, 1], .1, .5)
    de = np.minimum(np.hypot((P[:, 0] - EYE_X) / .0225, (P[:, 2] - EYE_Z) / .0275), np.hypot((P[:, 0] + EYE_X) / .0225, (P[:, 2] - EYE_Z) / .0275))
    dm = np.hypot(P[:, 0] / .030, (P[:, 2] - .160) / .015); dn = np.hypot(P[:, 0] / .014, (P[:, 2] - .181) / .011)
    prox = np.minimum(np.minimum(de, dm * 1.0), dn)
    L = rng.uniform(.010, .0165, n)
    fl = ss(prox, .9, 2.0); L = np.where(front > .3, L * (.22 + .78 * fl), L)
    keep = ~((front > .3) & ((de < .93) | (dn < .8)))
    top = ss(q[:, 2], .75, 1.0); L = L * (1 + .7 * top * (np.hypot(P[:, 0], P[:, 1]) < .03))   # a little tuft
    muz = front * np.exp(-((P[:, 0] / .050) ** 2 + ((P[:, 2] - .163) / .028) ** 2) ** 1.6)
    col = HONEY + (DEEP - HONEY) * (ss(-q[:, 2], -.2, 1) * .35)[:, None]
    col = col + (CREAM - col) * (muz * .95)[:, None]
    chk = front * np.exp(-(((np.abs(P[:, 0]) - .069) / .0165) ** 2 + ((P[:, 2] - .172) / .0125) ** 2))
    col = col + (PINK - col) * (chk * .75)[:, None]
    comb = np.stack([P[:, 0] * 2.2, -.12 * np.ones(n), -.42 + .55 * top], 1)
    comb[:, 0] += .35 * np.sign(P[:, 0]) * np.exp(-(P[:, 0] / .012) ** 2) * front * 0
    o = hair(tag + 'headfur', (P - np.array(NECK))[keep], N[keep], L[keep], col[keep], fur, c, comb[keep], seed=5); put(o, R.head)
    # ----- body
    v, f = ellipsoid(BODY_C, BODY_R * .985, 48, 30, body_shape); put(mesh(tag + 'bodyskin', v, f, skin, c), R.sq)
    n = int(60000 * hairs); P = surf_samples(v, f, n, rng); q = (P - BODY_C) / BODY_R; N = q / BODY_R; N /= np.linalg.norm(N, axis=1)[:, None]
    bel = ss(N[:, 1], .2, .8) * np.exp(-((P[:, 0] / .05) ** 2 + ((P[:, 2] - .075) / .042) ** 2) ** 1.5)
    col = HONEY + (DEEP - HONEY) * (ss(-q[:, 2], -.1, 1) * .5)[:, None]; col = col + (CREAM - col) * (bel * .92)[:, None]
    put(hair(tag + 'bodyfur', P, N, rng.uniform(.009, .015, n), col, fur, c, (0, 0, -.55), seed=6), R.sq)
    # ----- eyes
    black = pbr(tag + 'eye', '#070505', .06, coat=1.0); hi = emit_mat(tag + 'hi', '#ffffff', 5.0); hi2 = emit_mat(tag + 'hi2', '#bcd8ff', 1.6)
    R.eyes = []; R.happy = []; R.brows = []
    brown = pbr(tag + 'brow', '#5a2c08', .9)
    for s in (-1, 1):
        p, nn = face_point(s * EYE_X, EYE_Z, -.004); e = empty(tag + f'eye{s}', R.head, H(p), c)
        q0 = nn.to_track_quat('Y', 'Z'); e.rotation_mode = 'QUATERNION'; e.rotation_quaternion = q0
        b = sphere(tag + f'ball{s}', 1, (0, 0, 0), black, c, 40, 24, (.0195, .0125, .0245)); b.parent = e
        g = empty(tag + f'gl{s}', e, (0, 0, 0), c)
        a = sphere(tag + f'h1{s}', .0056, (-.0062, .0102, .0088), hi, c, 16, 10, (1, .45, 1.15)); a.parent = g
        a = sphere(tag + f'h2{s}', .0028, (.0070, .0104, -.0085), hi2, c, 12, 8, (1, .45, 1)); a.parent = g
        R.eyes.append((e, g, q0, Vector(H(p)), s))
        # happy arc
        pts = [((k / 10 - .5) * .040, .0125 - .012 * abs(k / 10 - .5) ** 2 * 4 * .5, .010 - .017 * (2 * (k / 10 - .5)) ** 2) for k in range(11)]
        a = tube(tag + f'hap{s}', pts, .0030, black, c, radii=[.55 + .45 * math.sin(math.pi * k / 10) for k in range(11)]); a.parent = R.head
        a.location = H(p); a.rotation_mode = 'QUATERNION'; a.rotation_quaternion = q0; R.happy.append(a)
        # brow
        p2, n2 = face_point(s * .043, .2445, .0065)
        pts = [((k / 8 - .5) * .026, 0, .0030 - .0036 * (2 * (k / 8 - .5)) ** 2) for k in range(9)]
        a = tube(tag + f'brow{s}', pts, .0027, brown, c, radii=[.5 + .5 * math.sin(math.pi * (k + .6) / 9.2) for k in range(9)]); a.parent = R.head
        a.rotation_mode = 'QUATERNION'; q2 = n2.to_track_quat('Y', 'Z'); R.brows.append((a, Vector(H(p2)), q2, s))
    # nose, mouths
    p, nn = face_point(0, .181, .003)
    R.nose = sphere(tag + 'nose', 1, H(p), pbr(tag + 'nosem', '#7a2a18', .25, coat=.6), c, 28, 18, (.0105, .0065, .0075)); R.nose.parent = R.head
    dark = pbr(tag + 'mouth', '#4a1a08', .7); inn = pbr(tag + 'mouthin', '#5e1010', .5); tong = pbr(tag + 'tongue', '#e0635a', .45)
    p, nn = face_point(0, .160, .0042); mp = Vector(H(p)); R.mouth = {}
    def arc(w, d, z0=0): return [((k / 12 - .5) * w, -.0010 - .004 * (2 * (k / 12 - .5)) ** 2, z0 + d * ((2 * (k / 12 - .5)) ** 2)) for k in range(13)]
    rr = [.6 + .4 * math.sin(math.pi * k / 12) for k in range(13)]
    for nm, pts in dict(smile=arc(.024, .0055, -.002), flat=arc(.018, .0004), sad=arc(.020, -.0045, .002)).items():
        a = tube(tag + 'm_' + nm, pts, .0021, dark, c, radii=rr); a.parent = R.head; a.location = mp; R.mouth[nm] = a
    a = sphere(tag + 'm_o', 1, mp, inn, c, 24, 14, (.0062, .0040, .0078)); a.parent = R.head; R.mouth['o'] = a
    # open smile: half disc with a tongue
    e = empty(tag + 'm_open', R.head, mp, c)
    vv = [(0, 0, 0)] + [(.0145 * math.cos(-math.pi * k / 20), .0010 - .003 * math.cos(-math.pi * k / 20) ** 2, .0135 * math.sin(-math.pi * k / 20)) for k in range(21)]
    a = mesh(tag + 'mo1', [(x, y, z + .004) for x, y, z in vv], [(0, k + 1, k + 2) for k in range(20)], inn, c); a.parent = e
    sol = a.modifiers.new('s', 'SOLIDIFY'); sol.thickness = .003; sol.offset = 0
    a = sphere(tag + 'mo2', 1, (0, .0012, -.0052), tong, c, 20, 12, (.0072, .0022, .0036)); a.parent = e; R.mouth['open'] = e
    # ----- earmuffs
    band = [(.1085 * math.cos(a), -.004, .203 + .101 * math.sin(a)) for a in np.linspace(math.radians(12), math.radians(168), 41)]
    a = tube(tag + 'band', [H(p) for p in band], .0052, pbr(tag + 'bandm', '#8e1512', .45, coat=.3), c); a.parent = R.head
    for s in (-1, 1):
        cc = np.array([s * .1065, -.002, .207]); rr2 = np.array([.023, .036, .036])
        v, f = ellipsoid(cc, rr2, 32, 20); a = mesh(tag + f'muff{s}', v - np.array(NECK), f, redm, c); a.parent = R.head
        n = int(15000 * hairs); P = surf_samples(v, f, n, rng); N = (P - cc) / rr2 ** 2; N /= np.linalg.norm(N, axis=1)[:, None]
        a = hair(tag + f'muffur{s}', P - np.array(NECK), N, rng.uniform(.009, .017, n), np.tile(RED, (n, 1)), fur, c, (0, 0, -.05), rad=.0004, curl=.6, seed=7 + s); a.parent = R.head
    # ----- scarf: knitted ring + tail
    U, V = 420, 40; vs = []; fs = []
    for i in range(U):
        a = 2 * math.pi * i / U
        for j in range(V):
            b = 2 * math.pi * j / V
            st = a / (2 * math.pi) * 34; row = b / (2 * math.pi) * 8
            vv_ = (st + .45 * abs(2 * (row % 1) - 1)) % 1
            kn = (math.sin(math.pi * (row % 1)) ** .7) * (.35 + .65 * math.sin(math.pi * vv_) ** .8)
            th = .0120 + .0062 * kn; hh = .0190 + .0055 * kn
            wob = .0035 * math.sin(3 * a + .7) + .002 * math.sin(7 * a)
            rx = .0745 + th * math.cos(b); ry = .0665 + th * math.cos(b)
            vs.append((rx * math.cos(a), ry * math.sin(a), .126 + hh * math.sin(b) + wob))
    for i in range(U):
        for j in range(V): fs.append((i * V + j, ((i + 1) % U) * V + j, ((i + 1) % U) * V + (j + 1) % V, i * V + (j + 1) % V))
    knit = pbr(tag + 'knit', '#c2221b', .9, sheen=.6, bump=.3, bscale=260, vary=.12)
    R.scarf = put(mesh(tag + 'scarf', vs, fs, knit, c), R.sq)
    def fuzz(vs, fs, n, nm, par, loc=(0, 0, 0)):
        vs = np.array(vs); P = surf_samples(vs, fs, n, rng); cen = vs.mean(0)
        a_ = np.arctan2(P[:, 1], P[:, 0]); C0 = np.stack([.0745 * np.cos(a_), .0665 * np.sin(a_), np.full(n, .126)], 1) if nm == 'sf' else np.stack([cen[0] * np.ones(n), cen[1] * np.ones(n), P[:, 2]], 1)
        N = P - C0; N /= np.linalg.norm(N, axis=1)[:, None]
        h = hair(tag + nm, P, N, rng.uniform(.003, .008, n), np.tile(RED * 1.15, (n, 1)), fur, c, (0, 0, 0), rad=.00022, curl=1.0, seed=11); h.parent = par; h.location = loc
    fuzz(vs, fs, int(14000 * hairs), 'sf', R.sq)
    # tail hangs from a knot, front left. Bend modifier gives the flex.
    R.tail = empty(tag + 'tail', R.sq, (-.040, .0725, .114), c)
    vs = []; fs = []; nu, nv = 70, 36; TL = .078
    nu, nv = 110, 64
    for i in range(nu):
        s = i / (nu - 1); wdt = .0175 + .0045 * s
        for j in range(nv):
            b = 2 * math.pi * j / nv; cx = math.copysign(abs(math.cos(b)) ** .55, math.cos(b)); cy = math.copysign(abs(math.sin(b)) ** .8, math.sin(b))
            colm = (cx + 1) * 2.0; rr_ = (s * 9 + .45 * abs(2 * (colm % 1) - 1)) % 1
            kn = (math.sin(math.pi * (colm % 1)) ** .7) * (.3 + .7 * math.sin(math.pi * rr_) ** .8)
            endc = min(1, (1 - s) * 20 + .5) * min(1, s * 14 + .6)
            vs.append((cx * wdt * endc, cy * (.0040 + .0032 * kn) * endc, -TL * s))
    for i in range(nu - 1):
        for j in range(nv): fs.append((i * nv + j, i * nv + (j + 1) % nv, (i + 1) * nv + (j + 1) % nv, (i + 1) * nv + j))
    fs.append(tuple(range(nv))[::-1]); fs.append(tuple((nu - 1) * nv + j for j in range(nv)))
    a = mesh(tag + 'tailm', vs, fs, knit, c); a.parent = R.tail
    R.bend = a.modifiers.new('bend', 'SIMPLE_DEFORM'); R.bend.deform_method = 'BEND'; R.bend.deform_axis = 'X'; R.bend.angle = 0
    for k in range(6):       # fringe
        x = (k / 5 - .5) * .036
        fr = tube(tag + f'fr{k}', [(x, 0, -TL + .002), (x * 1.08, .001, -TL - .007), (x * 1.15, -.001, -TL - .014)], .0019, knit, c); fr.parent = R.tail
    a = sphere(tag + 'knot', 1, (-.040, .0735, .121), knit, c, 28, 18, (.0185, .0105, .0135)); a.parent = R.sq
    v, f = ellipsoid(np.array([-.040, .0735, .121]), np.array([.0190, .0110, .0140]), 28, 18); n = int(2600 * hairs); P = surf_samples(v, f, n, rng); N = P - np.array([-.040, .0735, .121]); N /= np.linalg.norm(N, axis=1)[:, None]
    a = hair(tag + 'knotf', P, N, rng.uniform(.004, .009, n), np.tile(RED, (n, 1)), fur, c, (0, 0, -.2), rad=.0003, curl=.9, seed=23); a.parent = R.sq
    # ----- arms with mittens
    R.arms = []
    ra = .0172
    for s in (-1, 1):
        e = empty(tag + f'arm{s}', R.sq, (s * SH[0], SH[1], SH[2]), c); e.rotation_mode = 'QUATERNION'
        prof = [(0, -.026)] + [(ra * math.sin(a), -.010 - ra * math.cos(a)) for a in np.linspace(.2, math.pi / 2, 8)] + [(ra, .02), (ra, ARM_L * .70), (ra * .9, ARM_L * .78), (0, ARM_L * .80)]
        a = lathe(tag + f'armm{s}', prof, skin, c, 28); a.parent = e
        vv = np.array([v_.co for v_ in a.data.vertices]); ff = [tuple(p.vertices) for p in a.data.polygons if len(p.vertices) == 4]
        n = int(9000 * hairs); P = surf_samples(vv, ff, n, rng); N = P * np.array([1, 1, 0]); N[:, 2] = np.minimum(0, P[:, 2] + .01) ; N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
        a = hair(tag + f'armfur{s}', P, N, rng.uniform(.006, .011, n), np.tile(HONEY, (n, 1)), fur, c, (0, 0, .6), seed=13 + s); a.parent = e
        # mitten: +Z is the direction of the hand
        mt = np.array([0, 0, ARM_L * .92]); rm = np.array([.0205, .0165, .0245])
        v, f = ellipsoid(mt, rm, 32, 20); a = mesh(tag + f'mit{s}', v, f, redm, c); a.parent = e
        n = int(7000 * hairs); P = surf_samples(v, f, n, rng); N = (P - mt) / rm ** 2; N /= np.linalg.norm(N, axis=1)[:, None]
        a = hair(tag + f'mitfur{s}', P, N, rng.uniform(.003, .006, n), np.tile(RED, (n, 1)), fur, c, (0, 0, .3), rad=.00035, seed=17 + s); a.parent = e
        a = sphere(tag + f'thumb{s}', 1, (-s * .0195, .002, ARM_L * .80), redm, c, 20, 14, (.0085, .0085, .0135)); a.rotation_euler = (0, -s * .55, 0); a.parent = e; a.scale = (.0075, .0075, .0125)
        cuff = lathe(tag + f'cuff{s}', [(.0165, ARM_L * .50), (.0215, ARM_L * .51), (.0232, ARM_L * .565), (.0215, ARM_L * .62), (.0165, ARM_L * .63)], pbr(tag + 'cuffm', '#f3e6d2', .95, sheen=.5, bump=.6, bscale=200), c, 32); cuff.parent = e
        R.arms.append((e, s))
    # ----- legs with little felt boots
    R.legs = []; boot = pbr(tag + 'boot', '#7c1613', .9, sheen=.5, bump=.4, bscale=150)
    for s in (-1, 1):
        e = empty(tag + f'leg{s}', R.tilt, (s * .036, 0, .048), c)
        a = lathe(tag + f'legm{s}', [(0, -.040), (.023, -.040), (.0245, -.02), (.0235, .0), (.020, .015), (0, .018)], boot, c, 28); a.parent = e
        a = sphere(tag + f'foot{s}', 1, (0, .010, -.034), boot, c, 28, 18, (.0265, .0365, .0145)); a.parent = e
        a = lathe(tag + f'bcuff{s}', [(.022, -.012), (.0275, -.010), (.029, -.003), (.0275, .004), (.022, .005)], bpy.data.materials[tag + 'cuffm'], c, 32); a.parent = e
        R.legs.append((e, s))
    R.hi = [hi, hi2]
    return R

DEF = dict(x=0, y=0, z=0, yaw=0, pitch=0, roll=0, sq=0, hyaw=0, hpitch=0, hroll=0, eye=1, happy=0, lx=0, lz=0, brow=0, bang=0,
           mouth='smile', msize=1., tail=0, tbend=0, armL=(-.55, .15, -.8), armR=(.55, .15, -.8), legL=0, legR=0, footL=0, footR=0, breathe=0, scale=1., cross=0, press=0)

def pose(R, frame, **kw):
    """Set and key every channel at a frame. Angles in radians. pitch>0 leans forward (+Y). hyaw>0 turns to his left (-X)."""
    p = dict(DEF); p.update(kw)
    def key(o, *paths):
        for q in paths: o.keyframe_insert(q, frame=frame)
    r = R.root; r.location = (p['x'], p['y'], p['z']); r.rotation_euler = (0, 0, p['yaw']); r.scale = (p['scale'],) * 3; key(r, 'location', 'rotation_euler', 'scale')
    R.tilt.rotation_euler = (-p['pitch'], p['roll'], 0); key(R.tilt, 'rotation_euler')
    s = p['sq'] + p['breathe']; R.sq.scale = (1 - s * .5, 1 - s * .5, 1 + s); key(R.sq, 'scale')
    R.head.rotation_mode = 'XYZ'; R.head.rotation_euler = (-p['hpitch'], p['hroll'], p['hyaw']); key(R.head, 'rotation_euler')
    op = max(.07, p['eye']); hap = p['happy'] > .5
    for e, g, q0, loc, sd in R.eyes:
        e.scale = (1 + .10 * (1 - op), 1, op) if not hap else (.001,) * 3
        lx = p['lx'] - sd * 1.0 * p['cross']; lz = p['lz'] - .7 * p['cross']; e.location = loc + q0 @ Vector((lx * .0065, 0, lz * .005)); g.location = (lx * .0034, 0, lz * .0034)
        g.scale = (1, 1, 1) if op > .35 else (.001,) * 3; key(e, 'scale', 'location'); key(g, 'location', 'scale')
    for a in R.happy: a.scale = (1, 1, 1) if hap else (.001,) * 3; key(a, 'scale')
    for a, loc, q2, sd in R.brows:
        a.location = loc + Vector((0, -.0015 * max(0, p['brow']), p['brow'] * .011)); a.rotation_quaternion = q2 @ Quaternion((0, 1, 0), sd * -p['bang']); key(a, 'location', 'rotation_quaternion')
    for nm, a in R.mouth.items():
        k = p['msize'] if nm == p['mouth'] else .001; a_s = {'o': (.0062, .0040, .0078)}.get(nm, (1, 1, 1)); a.scale = tuple(k * q for q in a_s); key(a, 'scale')
    R.tail.rotation_euler = (p['tail'], p['tail'] * .3, .35); key(R.tail, 'rotation_euler'); R.bend.angle = p['tbend']; R.bend.keyframe_insert('angle', frame=frame)
    for (e, sd), d in zip(R.arms, (p['armL'], p['armR'])):
        d = Vector(d); L = d.length; n = d.normalized()
        e.rotation_quaternion = n.to_track_quat('Z', 'Y'); e.location = Vector((sd * SH[0], SH[1], SH[2])) + n * (.0 if L <= 1 else (L - 1) * ARM_L); key(e, 'rotation_quaternion', 'location')
    for (e, sd), a, up in zip(R.legs, (p['legL'], p['legR']), (p['footL'], p['footR'])):
        e.rotation_euler = (a, 0, -sd * .12); e.location = (sd * .036, 0, .048 + up); key(e, 'rotation_euler', 'location')
