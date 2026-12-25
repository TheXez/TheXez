"""High sculpt -> low-poly mesh, UVs, baked textures, rig, weights.
usage: lowpoly.py <hi.npz> <outdir> <tris> <texsize>"""
import bpy, sys, os, math, time, numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sculpt as Z
src, out, TRIS, TEX = sys.argv[1], os.path.abspath(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out + '/textures', exist_ok=True)
t0 = time.time(); log = lambda *a: print(f'[{time.time()-t0:5.1f}s]', *a, flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene; S.unit_settings.system = 'METRIC'

def mesh(name, v, f, c=None):
    me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co', v.astype(np.float32).ravel())
    me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel().astype(np.int32))
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, 3, dtype=np.int32)); me.update(calc_edges=True)
    if c is not None:
        a = me.color_attributes.new('Col', 'BYTE_COLOR', 'POINT'); a.data.foreach_set('color_srgb', np.c_[c, np.ones(len(v))].astype(np.float32).ravel())
    me.shade_smooth(); o = bpy.data.objects.new(name, me); S.collection.objects.link(o); return o
def only(*obs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs: o.select_set(True)
    bpy.context.view_layer.objects.active = obs[-1]

d = np.load(src); hi = mesh('high', d['v'], d['f'], d['c'])
low = hi.copy(); low.data = hi.data.copy(); low.name = low.data.name = 'SuperZombie'; S.collection.objects.link(low)
only(low)
# collapse everything to a clean mid mesh, then give head / hands / body their own polygon budget
import bmesh
m = low.modifiers.new('d', 'DECIMATE'); m.ratio = 60000 / len(d['f']); bpy.ops.object.modifier_apply(modifier='d')
def region(c):
    q = abs(c[0])
    if np.linalg.norm(np.array(c) - Z.HD) < .165: return 'head'
    return 'hand' if q > .775 and c[2] < 1.15 else 'body'
share = {'head': .20, 'hand': .22, 'body': .58}
bpy.context.tool_settings.mesh_select_mode = (False, False, True)
for k, fr in share.items():
    sel = np.array([region(p.center) == k for p in low.data.polygons])
    low.data.polygons.foreach_set('select', sel)
    low.data.edges.foreach_set('select', np.zeros(len(low.data.edges), bool)); low.data.vertices.foreach_set('select', np.zeros(len(low.data.vertices), bool))
    bpy.ops.object.mode_set(mode='EDIT'); bm = bmesh.from_edit_mesh(low.data)
    bm.faces.ensure_lookup_table()
    for f, s_ in zip(bm.faces, sel): f.select_set(bool(s_))
    bmesh.update_edit_mesh(low.data); bpy.ops.mesh.decimate(ratio=TRIS * fr / sel.sum()); bpy.ops.object.mode_set(mode='OBJECT'); log(k, int(sel.sum()), '-> total', len(low.data.polygons))
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.quads_convert_to_tris(); bpy.ops.object.mode_set(mode='OBJECT')
low.data.color_attributes.remove(low.data.color_attributes[0])
low.data.validate(); log('decimated to', len(low.data.polygons), 'tris')

# UVs: more texture space for the head
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=math.radians(76), island_margin=.0, area_weight=.3)
bpy.ops.object.mode_set(mode='OBJECT')
me = low.data; uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv); F = len(lv) // 3
key = np.unique(np.c_[lv, np.round(uv * 1e5).astype(np.int64)], axis=0, return_inverse=True)[1].ravel()
_, lab = connected_components(coo_matrix((np.ones(F * 2), (np.r_[key[0::3], key[1::3]], np.r_[key[1::3], key[2::3]])), (key.max() + 1,) * 2), False)
il = lab[key]; cen = np.stack([np.bincount(il, co[lv][:, k]) / np.bincount(il) for k in range(3)], 1)
sc = np.where(np.linalg.norm(cen - Z.HD, axis=1) < .19, 1.9, 1.0); ic = np.stack([np.bincount(il, uv[:, k]) / np.bincount(il) for k in (0, 1)], 1)
uv = (uv - ic[il]) * sc[il][:, None] + ic[il]; me.uv_layers[0].data.foreach_set('uv', uv.astype(np.float32).ravel())
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.pack_islands(margin=4 / TEX, margin_method='FRACTION', rotate=True, scale=True, shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT')
only(low); bpy.ops.object.shade_smooth_by_angle(angle=math.radians(62)); me.uv_layers[0].name = 'UVMap'; log('uv islands', il.max() + 1)

# bake
S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.use_denoising = False
mh = bpy.data.materials.new('hi'); mh.use_nodes = True; nt = mh.node_tree; nt.nodes.clear()
vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = 'Col'; em = nt.nodes.new('ShaderNodeEmission'); om = nt.nodes.new('ShaderNodeOutputMaterial')
nt.links.new(vc.outputs[0], em.inputs[0]); nt.links.new(em.outputs[0], om.inputs[0]); hi.data.materials.append(mh)
mat = bpy.data.materials.new('SuperZombie'); mat.use_nodes = True; nt = mat.node_tree; me.materials.clear(); me.materials.append(mat); N = nt.nodes
tn = N.new('ShaderNodeTexImage'); N.active = tn
def img(n, data): i = bpy.data.images.new(n, TEX, TEX, alpha=False, is_data=data, float_buffer=False); return i
I = {'col': img('b_col', False), 'nrm': img('SuperZombie_Normal', True), 'ao': img('b_ao', True)}
only(hi, low); kw = dict(use_selected_to_active=True, cage_extrusion=.02, max_ray_distance=.06, margin=8)
for k, ty, spp in (('col', 'EMIT', 2), ('nrm', 'NORMAL', 4), ('ao', 'AO', 14)):
    tn.image = I[k]; S.cycles.samples = spp; bpy.ops.object.bake(type=ty, **kw); log('baked', k)
px = lambda i: np.array(i.pixels[:], np.float32).reshape(TEX, TEX, 4)
c, a, n = px(I['col']), px(I['ao'])[..., :1], px(I['nrm'])
# texels whose bake ray missed the sculpt: take the colour of the nearest sculpt vertex, flat normal, open AO
pi = bpy.data.images.new('pos', TEX, TEX, alpha=False, is_data=True, float_buffer=True); tn.image = pi; only(low); S.cycles.samples = 1
bpy.ops.object.bake(type='POSITION', use_selected_to_active=False, margin=8); P = px(pi)[..., :3]; bpy.data.images.remove(pi)
from scipy.spatial import cKDTree
covered = np.abs(P).sum(-1) > 1e-6; miss = covered & (c[..., :3].max(-1) < .012)
_, ix = cKDTree(d['v']).query(P[miss], workers=4); c[miss, :3] = d['c'][ix]; n[miss, :3] = (.5, .5, 1); a[miss] = np.maximum(a[miss], .75)
log('bake misses repaired: %.2f%% of used texels' % (100 * miss.sum() / covered.sum()), '| uv coverage %.0f%%' % (100 * covered.mean()))
g = np.clip(a, 0, 1)
nv3 = n[..., :3] * 2 - 1; nv3 /= np.maximum(np.linalg.norm(nv3, axis=-1, keepdims=True), 1e-6)
bad = covered & (nv3[..., 2] < .05); log('inverted normals: %.2f%% -> flattened' % (100 * bad.sum() / covered.sum())); nv3[bad | ~covered] = (0, 0, 1)
nv3[..., 2] = np.maximum(nv3[..., 2], .35); nv3 /= np.linalg.norm(nv3, axis=-1, keepdims=True); n[..., :3] = nv3 * .5 + .5
a[bad] = np.maximum(a[bad], .6)
from scipy.ndimage import gaussian_filter
lum = c[..., :3].mean(-1); sharp = lum - gaussian_filter(lum, 3)
base = np.clip(c[..., :3] * (.48 + .52 * g) * 1.42 + .35 * sharp[..., None], 0, 1)      # old-school diffuse: shading painted in
wet = np.clip((c[..., 0] - c[..., 1:3].max(-1)) * 5 - .25, 0, 1)                          # blood is shinier
rough = np.clip(.80 - .42 * wet - .06 * (lum - .4), .25, .95)
def save(name, arr, data):
    i = bpy.data.images.new(name, TEX, TEX, alpha=False, is_data=data); i.pixels = np.dstack([arr, np.ones((TEX, TEX))]).astype(np.float32).ravel()
    i.filepath_raw = f'{out}/textures/{name}.png'; i.file_format = 'PNG'; i.save(); return i
ib = save('SuperZombie_BaseColor', base, False); io = save('SuperZombie_ORM', np.dstack([a[..., 0], rough, np.zeros_like(rough)]), True)
bpy.data.images.remove(I['nrm']); inn = save('SuperZombie_Normal', n[..., :3], True)
N.remove(tn); B = N['Principled BSDF']
def tex(i, x, y): t = N.new('ShaderNodeTexImage'); t.image = i; t.location = (x, y); return t
L = nt.links; L.new(tex(ib, -600, 300).outputs[0], B.inputs['Base Color']); to = tex(io, -900, 0); sp = N.new('ShaderNodeSeparateColor'); sp.location = (-600, 0)
L.new(to.outputs[0], sp.inputs[0]); L.new(sp.outputs[1], B.inputs['Roughness']); L.new(sp.outputs[2], B.inputs['Metallic'])
nm = N.new('ShaderNodeNormalMap'); nm.location = (-300, -300); L.new(tex(inn, -600, -300).outputs[0], nm.inputs['Color']); L.new(nm.outputs[0], B.inputs['Normal'])
bpy.data.objects.remove(hi); bpy.data.materials.remove(mh)

# rig
ar = bpy.data.objects.new('Armature', bpy.data.armatures.new('Armature')); S.collection.objects.link(ar); only(ar); bpy.ops.object.mode_set(mode='EDIT')
E = ar.data.edit_bones
def bone(n, h, t, p=None, con=False, deform=True):
    b = E.new(n); b.head = Vector(h); b.tail = Vector(t); b.use_deform = deform
    if p: b.parent = E[p]; b.use_connect = con
bone('Root', (0, 0, 0), (0, .25, 0), deform=False)
bone('Hips', (0, .03, 1.05), (0, .03, 1.19), 'Root'); bone('Spine', (0, .03, 1.19), (0, .04, 1.38), 'Hips', True); bone('Spine1', (0, .04, 1.38), (0, .05, 1.58), 'Spine', True)
bone('Spine2', (0, .05, 1.58), (0, .02, 1.84), 'Spine1', True); bone('Neck', (0, .02, 1.84), (0, -.06, 1.99), 'Spine2', True); bone('Head', (0, -.06, 1.99), (0, -.07, 2.20), 'Neck', True)
bone('Jaw', (0, -.075, 1.995), (0, -.205, 1.935), 'Head')
for s, sx in (('Left', 1), ('Right', -1)):
    M = lambda p: (p[0] * sx, p[1], p[2])
    bone(s + 'Shoulder', M((.05, .02, 1.80)), M(Z.SH), 'Spine2'); bone(s + 'Arm', M(Z.SH), M(Z.EL), s + 'Shoulder', True); bone(s + 'ForeArm', M(Z.EL), M(Z.WR), s + 'Arm', True)
    bone(s + 'Hand', M(Z.WR), M(Z.WR + Z.ha * .12), s + 'ForeArm', True)
    for nme, (b0, p1, p2, p3, tip, _) in zip(('Index', 'Middle', 'Ring', 'Pinky', 'Thumb'), Z.FG):
        bone(f'{s}Hand{nme}1', M(b0), M(p1), s + 'Hand'); bone(f'{s}Hand{nme}2', M(p1), M(p2), f'{s}Hand{nme}1', True); bone(f'{s}Hand{nme}3', M(p2), M(tip), f'{s}Hand{nme}2', True)
    bone(s + 'UpLeg', M(Z.HIP), M(Z.KN), 'Hips'); bone(s + 'Leg', M(Z.KN), M(Z.AN), s + 'UpLeg', True)
    bone(s + 'Foot', M(Z.AN), M((.245, -.115, .035)), s + 'Leg', True); bone(s + 'ToeBase', M((.245, -.115, .035)), M((.25, -.20, .03)), s + 'Foot', True)
for b in E: b.roll = 0
bpy.ops.object.mode_set(mode='OBJECT')

# weights: distance to bone segments, limited by region, smoothed over the mesh, max 4 per vertex
nv = len(me.vertices); co = np.empty(nv * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
bs = [b for b in ar.data.bones if b.use_deform]; names = [b.name for b in bs]
def seg(p, a, b): a = np.array(a); b = np.array(b); t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1); return np.linalg.norm(p - a - t[:, None] * (b - a), axis=1)
D = np.stack([seg(co, b.head_local, b.tail_local) for b in bs], 1)
rad = lambda n: .015 if 'Hand' in n and n[-1].isdigit() else .07 if 'Arm' in n or 'Foot' in n or 'Toe' in n else .05 if 'Hand' in n else .10 if 'Leg' in n else .13 if n.startswith(('Hips', 'Spine')) else .08
D = D / np.array([rad(n) for n in names])
x, z = co[:, 0], co[:, 2]; h = co - Z.HD
for j, n in enumerate(names):
    if n.startswith('Left'): D[x < -.0, j] = 1e3
    if n.startswith('Right'): D[x > .0, j] = 1e3
    if n.endswith(('Leg', 'Foot', 'ToeBase')): D[z > 1.12, j] = 1e3
    if n.startswith('Spine') or n.endswith('Shoulder'): D[z < 1.0, j] = 1e3
    if n == 'Head': D[:, j] = np.where(np.linalg.norm(h, axis=1) < .155, .01, 1e3)
    if n == 'Neck': D[np.linalg.norm(co - np.array([0, -.03, 1.93]), axis=1) > .20, j] = 1e3
    if n == 'Jaw': D[:, j] = np.where((h[:, 2] < -.068 + .28 * np.clip(h[:, 1] + .06, 0, 1)) & (h[:, 1] < -.015) & (np.abs(h[:, 0]) < .085) & (h[:, 2] > -.155), .001, 1e3)
W = 1 / (D + 1e-3) ** 4; W /= W.sum(1, keepdims=True)
ed = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get('vertices', ed); ed = ed.reshape(-1, 2)
A = coo_matrix((np.ones(len(ed) * 2), (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), (nv, nv)).tocsr(); deg = np.asarray(A.sum(1));
rigid = (np.linalg.norm(h, axis=1) < .15) | ((np.abs(x) > .80) & (z < 1.12))
for _ in range(3): Wn = .5 * W + .5 * (A @ W) / np.maximum(deg, 1); W = np.where(rigid[:, None], .85 * W + .15 * Wn, Wn)
th = np.sort(W, 1)[:, -4][:, None]; W = np.where((W >= th) & (W > .01), W, 0); W /= W.sum(1, keepdims=True)
for j, n in enumerate(names):
    vg = low.vertex_groups.new(name=n)
    for i in np.nonzero(W[:, j])[0]: vg.add([int(i)], float(W[i, j]), 'REPLACE')
low.parent = ar; md = low.modifiers.new('Armature', 'ARMATURE'); md.object = ar
log('rigged', len(names), 'deform bones; max influences', int((W > 0).sum(1).max()))
bpy.ops.wm.save_as_mainfile(filepath=out + '/SuperZombie.blend', compress=True)
log('tris', len(me.polygons), 'verts', nv, 'size', np.ptp(co, 0).round(3))

# export
only(low, ar)
bpy.ops.export_scene.gltf(filepath=out + '/SuperZombie.glb', export_format='GLB', use_selection=True, export_tangents=True, export_animations=False)
bpy.ops.export_scene.fbx(filepath=out + '/SuperZombie.fbx', use_selection=True, object_types={'ARMATURE', 'MESH'}, path_mode='COPY', embed_textures=True, add_leaf_bones=False, bake_anim=False, mesh_smooth_type='FACE', use_tspace=True)
log('exported')
