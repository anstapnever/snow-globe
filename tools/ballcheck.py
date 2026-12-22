"""blender -b --factory-startup -P tools/ballcheck.py
The rolling globe (a sphere) against every object of the room, frame by frame. Prints what it touches and how deep."""
import bpy, os, sys, math; sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')); import numpy as np, act, room
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
c = bpy.data.collections.new('R'); bpy.context.scene.collection.children.link(c); room.build(c, True); bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get(); P = []; N = []
for o in c.all_objects:
    if o.type != 'MESH' or o.hide_render or o.name in ('sky_dome',): continue
    m = o.evaluated_get(dg).to_mesh(); a = np.empty(len(m.vertices) * 3, np.float32); m.vertices.foreach_get('co', a); a = a.reshape(-1, 3); M = np.array(o.matrix_world); a = a @ M[:3, :3].T + M[:3, 3]
    k = (abs(a[:, 0]) < 1.6) & (a[:, 2] > -.2) & (a[:, 2] < 2.2) & (a[:, 1] > -1.5) & (a[:, 1] < 12.5); a = a[k]
    if len(a): P.append(a); N += [o.name] * len(a)
P = np.concatenate(P); N = np.array(N); bad = {}
for i in range(int(7.0 * 24), int(12.7 * 24)):
    t = i / 24; b = np.array(act.ball(t)[:3]); r = .72; d = np.linalg.norm(P - b, axis=1)
    for n in np.unique(N[d < r - .015]): x = float((r - d[N == n]).max()); bad.setdefault(n, []).append((t, x))
for n, l in bad.items(): print('BALL', n, '%.2f-%.2f' % (l[0][0], l[-1][0]), 'depth %.3f' % max(x[1] for x in l))
print('DONE verts', len(P))
