"""Shared helpers. 1 BU = 10 cm. Everything deterministic."""
import bpy, bmesh, math, sys, os
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion
HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 24

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.fps = FPS
    s.unit_settings.scale_length = .1
    w = bpy.data.worlds.new('World'); s.world = w
    return s

def col(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c

def link(o, c=None):
    (c or bpy.context.scene.collection).objects.link(o); return o

def mesh(name, verts, faces, mat=None, c=None, smooth=True, loc=(0, 0, 0)):
    m = bpy.data.meshes.new(name)
    m.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces]); m.update()
    if smooth: m.shade_smooth()
    o = bpy.data.objects.new(name, m); o.location = loc
    if mat: m.materials.append(mat)
    return link(o, c)

def from_bm(name, bm, mat=None, c=None, smooth=True, loc=(0, 0, 0), rot=(0, 0, 0)):
    m = bpy.data.meshes.new(name); bm.to_mesh(m); bm.free()
    if smooth: m.shade_smooth()
    if mat: m.materials.append(mat)
    o = bpy.data.objects.new(name, m); o.location = loc; o.rotation_euler = rot
    return link(o, c)

def bevel(o, w=.02, seg=3, angle=35):
    b = o.modifiers.new('bev', 'BEVEL'); b.width = w; b.segments = seg
    b.limit_method = 'ANGLE'; b.angle_limit = math.radians(angle); b.harden_normals = False
    return o

def subsurf(o, lv=2):
    s = o.modifiers.new('sub', 'SUBSURF'); s.levels = lv; s.render_levels = lv; return o

def box(name, size, loc=(0, 0, 0), mat=None, c=None, bev=.03, rot=(0, 0, 0)):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    o = from_bm(name, bm, mat, c, True, loc, rot)
    if bev: bevel(o, bev)
    return o

def lathe(name, prof, mat=None, c=None, seg=64, loc=(0, 0, 0), rot=(0, 0, 0)):
    """prof: list of (r, z) from bottom to top, spun round Z."""
    v, f = [], []; n = len(prof)
    for i in range(seg):
        a = 2 * math.pi * i / seg
        for r, z in prof: v.append((r * math.cos(a), r * math.sin(a), z))
    for i in range(seg):
        j = (i + 1) % seg
        for k in range(n - 1): f.append((i * n + k, j * n + k, j * n + k + 1, i * n + k + 1))
    o = mesh(name, v, f, mat, c, True, loc); o.rotation_euler = rot
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); o.data.shade_smooth()
    return o

def sphere(name, r=1, loc=(0, 0, 0), mat=None, c=None, seg=48, rings=24, scale=(1, 1, 1)):
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=r)
    o = from_bm(name, bm, mat, c, True, loc); o.scale = scale; return o

def tube(name, pts, r=.02, mat=None, c=None, closed=False, res=6, radii=None):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r; cu.bevel_resolution = res; cu.use_fill_caps = True
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1); sp.use_cyclic_u = closed
    for i, p in enumerate(pts):
        sp.points[i].co = (*p, 1); sp.points[i].radius = 1 if radii is None else radii[i]
    sp.use_smooth = True
    if mat: cu.materials.append(mat)
    return link(bpy.data.objects.new(name, cu), c)

# ---------- materials
def srgb(h):
    h = h.lstrip('#'); v = [int(h[i:i+2], 16) / 255 for i in (0, 2, 4)]
    return tuple((x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4) for x in v) + (1,)

class M:
    """Tiny node helper: m = M('name'); m.n('ShaderNodeTexNoise', Scale=4) ; m.l(a, 'Fac', b, 'Factor')"""
    def __init__(s, name):
        s.mat = bpy.data.materials.new(name); s.mat.use_nodes = True
        s.t = s.mat.node_tree; s.t.nodes.clear()
        s.out = s.t.nodes.new('ShaderNodeOutputMaterial')
    def n(s, typ, props=None, **inp):
        x = s.t.nodes.new(typ)
        for k, v in (props or {}).items(): setattr(x, k, v)
        for k, v in inp.items(): x.inputs[k.replace('_', ' ')].default_value = v
        return x
    def l(s, a, ao, b, bi):
        s.t.links.new(a.outputs[ao], b.inputs[bi])
    def surf(s, node, out=0): s.t.links.new(node.outputs[out], s.out.inputs['Surface'])
    def ramp(s, stops, src=None, out='Fac', interp='LINEAR'):
        r = s.n('ShaderNodeValToRGB'); e = r.color_ramp.elements; r.color_ramp.interpolation = interp
        while len(e) > 1: e.remove(e[-1])
        e[0].position, e[0].color = stops[0]
        for p, cc in stops[1:]:
            k = e.new(p); k.color = cc
        if src: s.l(src, out, r, 'Fac')
        return r

def pbr(name, color, rough=.5, metal=0, coat=0, sheen=0, sss=0, bump=0, bscale=20, vary=0, emit=None, estr=0, spec=.5):
    """Principled with optional noise bump and value variation."""
    m = M(name); p = m.n('ShaderNodeBsdfPrincipled')
    c = srgb(color) if isinstance(color, str) else color
    p.inputs['Base Color'].default_value = c
    for k, v in {'Roughness': rough, 'Metallic': metal, 'Coat Weight': coat, 'Sheen Weight': sheen, 'Subsurface Weight': sss, 'Specular IOR Level': spec}.items():
        p.inputs[k].default_value = v
    if sss: p.inputs['Subsurface Radius'].default_value = (.12, .08, .06); p.inputs['Subsurface Scale'].default_value = .3
    if bump or vary:
        tc = m.n('ShaderNodeTexCoord'); nz = m.n('ShaderNodeTexNoise', Scale=bscale, Detail=5.0); m.l(tc, 'Object', nz, 'Vector')
        if bump:
            b = m.n('ShaderNodeBump', Strength=bump, Distance=.02); m.l(nz, 'Fac', b, 'Height'); m.l(b, 'Normal', p, 'Normal')
        if vary:
            nz2 = m.n('ShaderNodeTexNoise', Scale=bscale * .15, Detail=4.0); m.l(tc, 'Object', nz2, 'Vector')
            r = m.ramp([(.3, tuple(x * (1 - vary) for x in c[:3]) + (1,)), (.7, tuple(min(1, x * (1 + vary)) for x in c[:3]) + (1,))], nz2)
            m.l(r, 'Color', p, 'Base Color')
    if emit:
        p.inputs['Emission Color'].default_value = srgb(emit); p.inputs['Emission Strength'].default_value = estr
    m.surf(p); return m.mat

def snow_mat(name='snow', tint='#eaf1ff', bump=.35):
    m = M(name); p = m.n('ShaderNodeBsdfPrincipled'); p.inputs['Base Color'].default_value = srgb(tint)
    p.inputs['Roughness'].default_value = .55; p.inputs['Subsurface Weight'].default_value = .25
    p.inputs['Subsurface Radius'].default_value = (.10, .13, .18); p.inputs['Subsurface Scale'].default_value = .25
    tc = m.n('ShaderNodeTexCoord')
    a = m.n('ShaderNodeTexNoise', Scale=2.5, Detail=8.0, Roughness=.62); m.l(tc, 'Object', a, 'Vector')
    g = m.n('ShaderNodeTexNoise', Scale=90.0, Detail=2.0); m.l(tc, 'Object', g, 'Vector')
    b1 = m.n('ShaderNodeBump', Strength=bump, Distance=.06); m.l(a, 'Fac', b1, 'Height')
    b2 = m.n('ShaderNodeBump', Strength=.25, Distance=.006); m.l(g, 'Fac', b2, 'Height'); m.l(b1, 'Normal', b2, 'Normal')
    m.l(b2, 'Normal', p, 'Normal'); m.surf(p); return m.mat

def emit_mat(name, color, strength):
    m = M(name); e = m.n('ShaderNodeEmission', Strength=strength); e.inputs['Color'].default_value = srgb(color); m.surf(e); return m.mat

# ---------- lights, camera, render
def area(name, loc, target, size, power, color='#ffffff', c=None, size_y=None, spread=180):
    l = bpy.data.lights.new(name, 'AREA'); l.energy = power; l.color = srgb(color)[:3]; l.size = size; l.spread = math.radians(spread)
    if size_y: l.shape = 'RECTANGLE'; l.size_y = size_y
    o = bpy.data.objects.new(name, l); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return link(o, c)

def point(name, loc, power, color='#ffb060', r=.05, c=None):
    l = bpy.data.lights.new(name, 'POINT'); l.energy = power; l.color = srgb(color)[:3]; l.shadow_soft_size = r
    o = bpy.data.objects.new(name, l); o.location = loc; return link(o, c)

def camera():
    cd = bpy.data.cameras.new('cam'); o = bpy.data.objects.new('cam', cd); link(o)
    cd.sensor_width = 36; cd.clip_start = .02; cd.clip_end = 4000
    o.rotation_mode = 'QUATERNION'; bpy.context.scene.camera = o; return o

def set_camera(o, c):
    """c = act.cam(t): dict pos,target,lens,fstop,focus,roll"""
    p = Vector(c['pos']); d = Vector(c['target']) - p
    o.location = p; o.rotation_quaternion = d.to_track_quat('-Z', 'Y')
    o.data.lens = c['lens']; o.data.dof.use_dof = c.get('fstop', 0) > 0
    if o.data.dof.use_dof:
        o.data.dof.aperture_fstop = c['fstop'] / 10   # 1 BU = 10 cm
        o.data.dof.focus_distance = c.get('focus') or d.length

def cycles(samples=96, w=1920, h=1080, thr=.02):
    s = bpy.context.scene; s.render.engine = 'CYCLES'
    pr = bpy.context.preferences.addons['cycles'].preferences
    pr.compute_device_type = 'OPTIX'; pr.get_devices()
    for d in pr.devices: d.use = d.type == 'OPTIX'
    c = s.cycles; c.device = 'GPU'; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = thr
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_use_gpu = True
    c.max_bounces = 8; c.diffuse_bounces = 3; c.glossy_bounces = 4; c.transmission_bounces = 8; c.transparent_max_bounces = 16; c.volume_bounces = 0
    c.sample_clamp_indirect = 6; c.caustics_reflective = False; c.caustics_refractive = False
    r = s.render; r.resolution_x = w; r.resolution_y = h; r.resolution_percentage = 100; r.use_persistent_data = True
    r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGB'; r.image_settings.color_depth = '16' if w > 1000 else '8'
    s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Medium High Contrast'
    return s

def still(path, t, camobj, cam, samples=24, w=960, h=540):
    """Preview: put camera to act.cam(t) and render one picture."""
    s = cycles(samples, w, h, .05); set_camera(camobj, cam); s.render.filepath = path
    bpy.ops.render.render(write_still=True)

def noise(x, y, seed=0):
    """cheap smooth 2D noise in numpy, about -1..1"""
    r = np.random.default_rng(seed); out = 0
    for k in range(7):
        a = r.uniform(0, 6.283); f = .55 * 1.35 ** k; ph = r.uniform(0, 6.283)
        out = out + np.sin((np.cos(a) * x + np.sin(a) * y) * f + ph + 1.3 * np.sin((np.sin(a) * x - np.cos(a) * y) * f * .7 + ph * 2)) / (1 + .35 * k)
    return out / 3.2
