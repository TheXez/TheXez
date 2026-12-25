import bpy,sys,numpy as np,bmesh
out=sys.argv[1]
for ext in('glb','fbx'):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    (bpy.ops.import_scene.gltf if ext=='glb' else bpy.ops.import_scene.fbx)(filepath=f'{out}/SuperZombie.{ext}')
    ms=[o for o in bpy.data.objects if o.type=='MESH' and o.vertex_groups];ar=[o for o in bpy.data.objects if o.type=='ARMATURE'];o=ms[0];me=o.data;me.calc_loop_triangles()
    co=np.array([o.matrix_world@v.co for v in me.vertices]);w=np.array([sum(g.weight for g in v.groups) for v in me.vertices]);k=max(sum(g.weight>1e-4 for g in v.groups) for v in me.vertices)
    uv=np.array([l.uv[:] for l in me.uv_layers[0].data]);bm=bmesh.new();bm.from_mesh(me);bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=1e-5)
    print('CHECK',ext,'tris',len(me.loop_triangles),'verts',len(me.vertices),'height %.3f minz %.3f'%(np.ptp(co[:,2]),co[:,2].min()),'bones',len(ar[0].data.bones),'maxinf',k,'weights %.3f-%.3f'%(w.min(),w.max()),'uv %.3f-%.3f'%(uv.min(),uv.max()),'nonmanifold edges',sum(not e.is_manifold for e in bm.edges),'zero-area',sum(f.calc_area()<1e-10 for f in bm.faces),'images',[(i.name,tuple(i.size)) for i in bpy.data.images if i.size[0]],'mats',len(o.material_slots))
