"""shots.py file.blend outprefix shot[,shot] res samples   shots: front q back face wire pose"""
import bpy,sys,math,numpy as np
from mathutils import Vector,Matrix,Quaternion
f,out,shots,res,spp=sys.argv[1],sys.argv[2],sys.argv[3].split(','),int(sys.argv[4]),int(sys.argv[5])
bpy.ops.wm.open_mainfile(filepath=f);S=bpy.context.scene;ob=bpy.data.objects['SuperZombie'];ar=bpy.data.objects['Armature'];ar.hide_render=True
def rot(n,axis,deg):   # rotate about an armature-space axis at the bone head
    bpy.context.view_layer.update();b=ar.pose.bones[n];h=b.matrix.translation.copy()
    b.matrix=Matrix.Translation(h)@Matrix.Rotation(math.radians(deg),4,axis)@Matrix.Translation(-h)@b.matrix
def attack():
    X,Y,Z=Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1))
    rot('Hips',X,8);rot('Spine',X,8);rot('Spine1',X,8);rot('Spine2',Z,-14);rot('Neck',X,-8);rot('Head',X,-10);rot('Head',Z,12);rot('Jaw',X,14)
    rot('RightArm',Z,38);rot('RightArm',X,-48);rot('RightForeArm',X,-50);rot('RightHand',X,-12)
    rot('LeftArm',X,-18);rot('LeftForeArm',X,-52);rot('LeftArm',Y,8)
    rot('LeftUpLeg',X,-38);rot('LeftLeg',X,42);rot('LeftFoot',X,-12);rot('RightUpLeg',X,14);rot('RightLeg',X,22);rot('RightFoot',X,-20)
    for s in('Left','Right'):
        for g in('Index','Middle','Ring','Pinky'):rot(f'{s}Hand{g}1',X,12)
S.render.engine='CYCLES';S.cycles.samples=spp;S.cycles.use_denoising=True;S.view_settings.view_transform='AgX';S.view_settings.look='AgX - Medium High Contrast'
w=bpy.data.worlds.new('w');S.world=w;w.use_nodes=True;bg=w.node_tree.nodes['Background'];bg.inputs[0].default_value=(.23,.26,.30,1);bg.inputs[1].default_value=.75
def area(loc,e,size,col):
    l=bpy.data.objects.new('l',bpy.data.lights.new('l','AREA'));l.data.energy=e;l.data.size=size;l.data.color=col;l.location=loc;l.rotation_euler=(Vector((0,0,1.3))-Vector(loc)).to_track_quat('-Z','Y').to_euler();S.collection.objects.link(l);return l
rig=[area((-2.4,-3.2,3.4),330,1.2,(1,.93,.84)),area((3,-2,1.8),70,2,(.75,.85,1)),area((2.2,3,3),330,1,(.65,.8,1)),area((-2.6,2.6,2.4),160,1,(1,.8,.62))]
piv=bpy.data.objects.new('p',None);S.collection.objects.link(piv)
for l in rig:l.parent=piv
fl=bpy.data.meshes.new('fl');fl.from_pydata([(-90,-90,0),(90,-90,0),(90,90,0),(-90,90,0)],[],[(0,1,2,3)]);fo=bpy.data.objects.new('fl',fl);S.collection.objects.link(fo)
m=bpy.data.materials.new('fl');m.use_nodes=True;m.node_tree.nodes['Principled BSDF'].inputs[0].default_value=(.11,.115,.12,1);m.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=.9;fl.materials.append(m)
c=bpy.data.objects.new('c',bpy.data.cameras.new('c'));S.collection.objects.link(c);S.camera=c;c.data.lens=70
for s in shots:
    ang,tg,dist,h={'front':(0,(0,0,1.12),4.9,.15),'q':(35,(0,0,1.12),4.9,.25),'back':(180,(0,0,1.12),4.9,.15),'side':(90,(0,0,1.12),4.9,.15),'face':(24,(0,-.1,1.98),1.75,.05),'wire':(-35,(0,0,1.12),4.9,.25),'pose':(-28,(0,-.15,1.05),4.9,.1)}[s]
    if s=='pose':
        attack();bpy.context.view_layer.update();e=ob.evaluated_get(bpy.context.evaluated_depsgraph_get());ar.location.z-=min((e.matrix_world@v.co).z for v in e.data.vertices)
    if s=='wire':
        wm=bpy.data.materials.new('wm');wm.use_nodes=True;nt=wm.node_tree;wn=nt.nodes.new('ShaderNodeWireframe');wn.inputs[0].default_value=.0022;mx=nt.nodes.new('ShaderNodeMix');mx.data_type='RGBA'
        mx.inputs[6].default_value=(.42,.44,.46,1);mx.inputs[7].default_value=(.02,.05,.08,1);nt.links.new(wn.outputs[0],mx.inputs[0]);nt.links.new(mx.outputs[2],nt.nodes['Principled BSDF'].inputs[0]);old=ob.data.materials[0];ob.data.materials[0]=wm
        ob.data.shade_flat()
    r=math.radians(ang);tg=Vector(tg);piv.rotation_euler=(0,0,r);c.location=tg+Vector((math.sin(r)*dist,-math.cos(r)*dist,h));c.rotation_euler=(tg-c.location).to_track_quat('-Z','Y').to_euler()
    S.render.resolution_x=int(res*(1 if s=='face' else .86));S.render.resolution_y=res;S.render.filepath=f'{out}{s}.png';bpy.ops.render.render(write_still=True)
    if s=='wire':ob.data.materials[0]=old;ob.data.shade_smooth()
