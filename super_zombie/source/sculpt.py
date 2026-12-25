"""Super zombie high-detail sculpt, defined as a signed distance field.
usage: sculpt.py <voxel_m> <out.npz>"""
import sys, numpy as np, time
from multiprocessing import Pool
F=np.float32
rng=np.random.default_rng(7)
LAT=rng.random((32,32,32)).astype(F)
def noise(p,f,o=0.):
    q=p*f+o; i=np.floor(q).astype(np.int32); t=q-i; t=t*t*(3-2*t); i&=31; j=(i+1)&31
    x,y,z=i.T; X,Y,Z=j.T; a,b,c=t.T
    l=lambda u,v,w:u+(v-u)*w
    return l(l(l(LAT[x,y,z],LAT[X,y,z],a),l(LAT[x,Y,z],LAT[X,Y,z],a),b),
             l(l(LAT[x,y,Z],LAT[X,y,Z],a),l(LAT[x,Y,Z],LAT[X,Y,Z],a),b),c)
def fbm(p,f,n=3,o=0.):
    s=0;a=.5
    for k in range(n): s=s+a*noise(p,f*2**k,o+k*7.3); a*=.5
    return s/(1-.5**n)
def su(a,b,k):
    h=np.maximum(k-np.abs(a-b),0)/k; return np.minimum(a,b)-h*h*k*.25
def ss(a,b,k): return -su(-a,b,k)       # a minus b
def cone(p,a,b,ra,rb):
    a=np.array(a,F);b=np.array(b,F);ba=b-a;pa=p-a
    h=np.clip(pa@ba/(ba@ba),0,1)
    return np.linalg.norm(pa-h[:,None]*ba,axis=1)-(ra+(rb-ra)*h)
def ell(p,c,r,axis=None,front=(0,-1,0)):
    """ellipsoid; if axis given, r=(side,front,along axis)"""
    q=p-np.array(c,F)
    if axis is not None:
        w=np.array(axis,float);w/=np.linalg.norm(w)
        u=np.cross(np.array(front,float),w);u/=np.linalg.norm(u);v=np.cross(w,u)
        q=q@np.stack([u,v,w],1).astype(F)
    r=np.array(r,F);k0=np.linalg.norm(q/r,axis=1);k1=np.linalg.norm(q/(r*r),axis=1)+1e-9
    return k0*(k0-1)/k1
V=lambda *a:np.array(a,float)
lerp=lambda a,b,t:a+(b-a)*t
SH,EL,WR=V(.345,.03,1.74),V(.575,.06,1.42),V(.775,-.03,1.13)
HIP,KN,AN=V(.135,.02,1.03),V(.195,-.02,.57),V(.215,.05,.12)
HD=V(0,-.115,2.06)
# --- finger layout: (base, dir) in hand frame
ha=(WR-EL)/np.linalg.norm(WR-EL)             # along hand
hf=np.array([-.45,-.89,0.]);hf-=ha*(hf@ha);hf/=np.linalg.norm(hf)   # knuckle spread (thumb side = front)
hn=np.cross(ha,hf)                            # palm / back normal
if hn[0]>0: hn=-hn                            # palm faces inward
def fingers():
    out=[]
    for i,(s,L) in enumerate([(.047,.115),(.016,.13),(-.016,.12),(-.046,.10)]):
        b=WR+ha*.125+hf*s; d1=ha+hf*s*3+hn*.10; d1/=np.linalg.norm(d1)
        d2=ha+hf*s*2+hn*.55; d2/=np.linalg.norm(d2); d3=ha+hf*s+hn*1.1; d3/=np.linalg.norm(d3)
        p1=b+d1*L*.45;p2=p1+d2*L*.33;p3=p2+d3*L*.24
        out.append((b,p1,p2,p3,p3+(d3+hn*.2)*.05,.0215-.0015*(i==3)))
    b=WR+ha*.035+hf*.045;d=ha*.65+hf*.75+hn*.25;d/=np.linalg.norm(d)
    p1=b+d*.055;p2=p1+(d+ha*.3)*.04;p3=p2+(ha+hn*.3+hf*.2)*.028
    out.append((b,p1,p2,p3,p3+(ha+hn*.4)*.042,.025)); return out
FG=fingers()

def arm(q):
    ax=EL-SH; fx=WR-EL
    d=cone(q,SH,EL,.092,.066)
    d=su(d,ell(q,lerp(SH,EL,.02)+V(.022,0,.0),(.105,.118,.145),ax),.03)                 # deltoid
    d=su(d,ell(q,lerp(SH,EL,.56)+V(-.012,-.052,0),(.06,.055,.135),ax),.018)              # biceps
    d=su(d,ell(q,lerp(SH,EL,.50)+V(.02,.058,.01),(.068,.058,.16),ax),.018)               # triceps
    d=su(d,cone(q,EL,WR,.062,.042),.035)
    d=su(d,ell(q,lerp(EL,WR,.27)+V(.022,-.028,.012),(.045,.05,.135),fx),.018)            # brachioradialis
    d=su(d,ell(q,lerp(EL,WR,.30)+V(-.018,.018,-.012),(.048,.052,.14),fx),.018)           # flexors
    d=su(d,ell(q,EL+V(.008,.05,.0),(.03,.03,.04),ax),.03)                                # olecranon
    for s in(-.018,.006): d=su(d,cone(q,lerp(EL,WR,.62)+hf*s-hn*.028,WR+hf*s-hn*.03,.008,.007),.012)
    d=su(d,ell(q,WR+ha*.075,(.036,.066,.082),ha,hf) if False else hand(q),.03)
    return d
def hand(q):
    r=q-(WR+ha*.07); u=np.stack([r@hf,r@hn,r@ha],1).astype(F)
    d=ell(u,(0,0,0),(.066,.034,.085))
    d=su(d,ell(u,(.036,.014,-.02),(.028,.025,.045)),.015)
    for (b,p1,p2,p3,_,rr) in FG:
        f=su(cone(q,b,p1,rr,rr*.88),cone(q,p1,p2,rr*.92,rr*.8),.008); f=su(f,cone(q,p2,p3,rr*.85,rr*.7),.008)
        f=su(f,np.linalg.norm(q-p1,axis=1)-rr*1.06,.008)
        f=su(f,np.linalg.norm(q-b+hn*.006,axis=1)-rr*1.08,.01)
        f=su(f,cone(q,b-hn*.022,WR+ha*.02-hn*.024,.007,.006),.01)
        d=su(d,f,.012)
    return d
def claws(q):
    d=np.full(len(q),9,F)
    for (_,_,p2,p3,t,rr) in FG: d=np.minimum(d,cone(q,p3+(p3-p2)*.1,t,rr*.62,.0025))
    return d
def leg(q):
    ax=KN-HIP; s=AN-KN
    d=cone(q,HIP,KN,.118,.075)
    d=su(d,ell(q,lerp(HIP,KN,.45)+V(.03,-.05,0),(.075,.07,.22),ax),.02)
    d=su(d,ell(q,lerp(HIP,KN,.72)+V(-.035,-.035,0),(.05,.05,.11),ax),.02)
    d=su(d,ell(q,lerp(HIP,KN,.5)+V(0,.055,0),(.085,.07,.22),ax),.02)
    d=su(d,ell(q,KN+V(0,-.055,0),(.048,.035,.055)),.03)
    d=su(d,cone(q,KN,AN,.07,.043),.04)
    d=su(d,ell(q,lerp(KN,AN,.28)+V(.026,.05,0),(.047,.055,.135),s),.018)
    d=su(d,ell(q,lerp(KN,AN,.31)+V(-.028,.045,0),(.045,.055,.14),s),.018)
    d=su(d,cone(q,lerp(KN,AN,.1)+V(0,-.05,0),AN+V(0,-.028,.03),.022,.018),.03)
    d=su(d,cone(q,lerp(KN,AN,.6)+V(0,.05,0),AN+V(0,.045,-.03),.018,.018),.03)
    for sx in(-.038,.04): d=su(d,np.linalg.norm(q-(AN+V(sx,0,0)),axis=1)-.022,.025)
    # foot
    T=V(.25,-.135,.035)
    d=su(d,ell(q,AN+V(0,.045,-.075),(.047,.055,.048)),.04)
    d=su(d,cone(q,AN+V(.0,-.01,-.03),T+V(0,.02,.005),.052,.036),.045)
    d=su(d,ell(q,T+V(0,.02,-.002),(.068,.06,.034)),.03)
    for i,(o,r,L) in enumerate([(-.05,.024,.052),(-.018,.0175,.052),(.009,.0165,.045),(.033,.0155,.036),(.055,.0145,.024)]):
        b=T+V(o,-.02+.006*i,-.004);t=b+V(o*.12+.006,-L,-.010+.0)
        d=su(d,su(cone(q,b,t,r*.92,r),np.linalg.norm(q-t,axis=1)-r*1.05,.006),.010)
    return np.maximum(d,-q[:,2]+.001)
def toenails(q):
    d=np.full(len(q),9,F);T=V(.25,-.135,.035)
    for i,(o,r,L) in enumerate([(-.05,.024,.052),(-.018,.0175,.052),(.009,.0165,.045),(.033,.0155,.036),(.055,.0145,.024)]):
        t=T+V(o*1.12+.006,-.02+.006*i-L,-.004);d=np.minimum(d,cone(q,t+V(0,-.004,r*.55),t+V(0,-r-.012,-.004),r*.6,.003))
    return d
def torso(q):       # mirrored
    d=ell(q,(0,.03,1.58),(.262,.178,.29))
    d=su(d,ell(q,(0,.02,1.21),(.20,.14,.25)),.07)
    d=su(d,ell(q,(0,.03,1.04),(.215,.16,.15)),.06)
    d=su(d,ell(q,(.235,.075,1.50),(.075,.115,.24),(.22,0,1)),.03)                  # lats
    d=su(d,ell(q,(.125,.155,1.70),(.135,.075,.17)),.03)                             # upper back
    d=su(d,cone(q,(.055,.135,1.12),(.06,.165,1.50),.05,.05),.025)                   # erectors
    d=su(d,cone(q,(.05,.05,1.93),(.29,.05,1.82),.075,.062),.05)                     # traps
    d=su(d,ell(q,(.150,-.115,1.665),(.155,.068,.098),(-.35,0,1)),.022)              # pecs
    for z,w in((1.445,.05),(1.355,.052),(1.265,.052),(1.165,.05)):
        d=su(d,ell(q,(.050,-.104+.022*(z>1.4),z),(w,.036,.052)),.030)                # abs
    d=su(d,ell(q,(.165,-.045,1.22),(.048,.09,.15),(.2,0,1)),.045)                    # obliques
    for i in range(4):                                                              # serratus
        d=su(d,ell(q,(.214-.012*i,-.070-.004*i,1.535-.055*i),(.020,.075,.024),(0,.5,1)),.045)
    d=su(d,cone(q,(.03,-.105,1.79),(.29,-.02,1.835),.017,.02),.05)               # clavicle
    d=su(d,ell(q,(.225,-.025,1.755),(.14,.095,.085)),.05)                            # fill under clavicle
    d=su(d,cone(q,(0,.0,1.80),(0,-.065,2.0),.118,.086),.07)                        # neck
    d=su(d,cone(q,(.028,-.125,1.80),(.075,-.05,2.01),.019,.022),.035)               # sternomastoid
    return d
def head(q):
    p=q-HD.astype(F)
    d=ell(p,(0,.015,.045),(.083,.108,.098))
    d=su(d,ell(p,(0,-.045,-.02),(.066,.062,.085)),.04)
    d=su(d,cone(p,(.010,-.102,.024),(.064,-.070,.036),.019,.017),.018)              # brow
    d=su(d,cone(p,(.058,-.070,-.022),(.080,-.005,-.012),.016,.013),.018)            # cheekbone
    d=su(d,cone(p,(.078,.005,-.045),(.060,-.045,-.112),.022,.021),.025)             # jaw side
    d=su(d,cone(p,(0,-.092,-.122),(.045,-.066,-.115),.024,.021),.022)               # chin
    d=su(d,ell(p,(0,-.10,-.038),(.036,.028,.020)),.018)                             # muzzle
    d=ss(d,ell(p,(.034,-.112,.004),(.023,.030,.017)),.012)                          # sockets
    d=ss(d,ell(p,(.071,-.052,-.060),(.018,.034,.026)),.022)                         # sunken cheek
    d=su(d,cone(p,(0,-.100,.022),(0,-.118,-.008),.010,.011),.012)                   # nose stub
    d=ss(d,ell(p,(.008,-.128,-.016),(.0065,.016,.011)),.005)                        # nasal cavity
    d=ss(d,ell(p,(0,-.108,-.073),(.043,.052,.0255)),.008)                           # open mouth
    d=su(d,ell(p,(.086,.022,-.005),(.009,.022,.030)),.012)                          # ear
    d=ss(d,ell(p,(.096,.014,-.004),(.008,.012,.016)),.008)
    return d
def eyes(q): return np.linalg.norm(q-(HD+V(.033,-.085,.003)).astype(F),axis=1)-.0150
def teeth(q):
    p=q-HD.astype(F); d=np.full(len(q),9,F)
    for i in range(5):
        x=.005+.0092*i; y=-.116+.55*x*x/.045; L=.021 if i!=2 else .031
        d=np.minimum(d,cone(p,(x,y,-.046),(x*.97,y-.004,-.046-L),.0056,.0022))
        L=.019 if i!=3 else .028
        d=np.minimum(d,cone(p,(x*.95+.001,y+.006,-.102),(x*.95,y,-.102+L),.0054,.0022))
    return d
WC=V(-.150,-.120,1.435)
def growths(p):     # asymmetric tumours on right shoulder / back / arm (world space, x<0)
    d=np.full(len(p),9,F)
    for c,r in(((-.34,.06,1.875),.062),((-.265,.105,1.90),.05),((-.405,.085,1.83),.05),((-.30,.16,1.83),.058),((-.445,.02,1.79),.036),((-.21,.17,1.86),.04),
               ((.20,.20,1.60),.04),((.245,.18,1.55),.03),((-.62,.10,1.44),.034),((-.655,.075,1.385),.028)):
        d=su(d,np.linalg.norm(p-np.array(c,F),axis=1)-r,.02)
    return d
SP=[((-.33,.07,1.88),(-.42,.15,2.07),.027),((-.26,.12,1.90),(-.29,.24,2.05),.023),((-.41,.09,1.83),(-.53,.17,1.96),.023),((-.21,.17,1.85),(-.20,.30,1.95),.018),
    ((-.625,.10,1.43),(-.70,.23,1.47),.021),((-.665,.07,1.35),(-.77,.17,1.37),.017),((-.70,.045,1.29),(-.80,.12,1.29),.014)]
SP+=[((0,.185,z),(0,.215+l,z+.05),.021) for z,l in((1.80,.075),(1.70,.085),(1.60,.08),(1.50,.065),(1.40,.045))]
def spikes(p):
    d=np.full(len(p),9,F)
    for a,b,r in SP: d=np.minimum(d,cone(p,a,b,r,.002))
    return d
def ribs(p):
    d=np.full(len(p),9,F)
    for i in range(5):
        z0=1.52-.043*i; pts=[]
        for t in np.linspace(-.1,1.45,7):
            sc=1-.10*(i>2)*(i-2)
            pts.append(V(-.232*np.sin(t)*sc,.03-.160*np.cos(t)*sc,z0+.035*t-.02))
        for a,b in zip(pts,pts[1:]): d=np.minimum(d,cone(p,a,b,.0125,.0125))
    return d
def hem(p):         # torn trouser leg height
    a=np.arctan2(p[:,1],np.abs(p[:,0])-.2); s=p[:,0]>0
    base=np.where(s,.34,.52); q=np.stack([np.cos(a)*1.3+s*5,np.sin(a)*1.3,0*a],1).astype(F)
    return base+.13*(noise(q,2.3)-.5)+.06*(noise(q,7.)-.5)
def pants(p,q):
    d=ell(q,(0,.03,1.035),(.232,.178,.155))
    l=su(cone(q,HIP+V(.005,0,0),KN,.142,.103),cone(q,KN,AN+V(0,.01,0),.103,.092),.05)
    l=su(l,ell(q,lerp(HIP,KN,.45)+V(.02,-.035,0),(.1,.092,.23),KN-HIP),.03)
    d=su(d,l,.05)
    w=np.sin((p[:,2]+.35*np.abs(p[:,1])+.10*noise(p,6.))*62+3*noise(p,5.,3.))       # wrinkles
    fold=np.exp(-((p[:,2]-.60)/.10)**2)+.6*np.exp(-((p[:,2]-.93)/.08)**2)+.25
    d=d-.0055*w*fold-.012*(fbm(p,9.,2)-.5)
    d=su(d,np.maximum(np.abs(np.linalg.norm(q[:,:2]-V(.215,.02).astype(F),axis=1)-.0)-.02,9),.01)
    d=np.maximum(d,p[:,2]-1.125-.012*np.sin(p[:,0]*9))
    d=np.maximum(d,hem(p)-p[:,2])
    hole=ell(p,(-.215,-.13,.80),(.05,.09,.07)); d=np.maximum(d,-(hole+.03*(noise(p,30.)-.5)))
    hole=ell(p,(.20,-.13,.585),(.052,.09,.045)); return np.maximum(d,-(hole+.03*(noise(p,32.)-.5)))
def belt(p,q):
    r=np.sqrt((q[:,0]/.238)**2+((q[:,1]-.03)/.184)**2); d=(r-1)*.2
    d=np.maximum(np.abs(d)-.010,np.abs(p[:,2]-1.095-.012*np.sin(p[:,0]*9))-.024)
    return d
def groups(p,detail=True):
    q=p.copy(); q[:,0]=np.abs(q[:,0]); right=p[:,0]<0
    a=arm(q); infl=np.where(right,.020*np.clip((q[:,0]-.27)/.12,0,1)*np.clip((.93-q[:,0])/.1,.25,1),0).astype(F)
    a=a-infl
    b=su(torso(q),a,.035); b=su(b,leg(q),.04); b=su(b,head(q),.03); b=su(b,growths(p),.02)
    if detail:
        n=fbm(p,14.,3); v=np.abs(noise(p,11.,5.)-.5)+.35*np.abs(noise(p,27.,9.)-.5)
        limb=np.clip((q[:,0]-.22)/.1,0,1)*(p[:,2]>1.0)+.45*(p[:,2]>1.4)
        hm=np.clip(np.linalg.norm(p-HD.astype(F),axis=1)/.14-.7,.40,1)
        b=b-.007*(n-.5)*hm-.0042*np.exp(-(v/.035)**2)*np.minimum(limb,1)*hm-.0022*(noise(p,70.)-.5)
        h=p-HD.astype(F); fh=np.exp(-((h[:,2]-.075)/.035)**2)*np.clip(-h[:,1]/.05,0,1)*(np.abs(h[:,0])<.09)*(np.linalg.norm(h,axis=1)<.17)
        b=b+.0026*np.sin(h[:,2]*330+7*noise(p,16.)+14*np.abs(h[:,0]))*fh*noise(p,30.,2.)                      # forehead creases
        sc=np.clip((h[:,2]-.02)/.05,0,1)*(np.linalg.norm(h,axis=1)<.2); b=b+.006*np.clip(noise(p,24.,17.)-.62,0,1)*sc*3   # scalp rot pits
    for c,e,r in(((.06,-.20,1.74),(.25,-.17,1.58),.010),((.10,-.21,1.755),(.285,-.15,1.61),.009),((.02,-.20,1.72),(.20,-.19,1.555),.009),((.42,-.10,1.72),(.52,-.06,1.55),.011)):
        b=ss(b,cone(p,c,e,r,r*.5),.012)
    wound=ell(p,WC,(.105,.115,.105))+.035*(noise(p,18.)-.5)
    b=ss(b,wound,.012)
    core=np.maximum(ell(p,(0,.045,1.45),(.190,.125,.26)),-9)-.012*(fbm(p,26.,2,3.)-.5)      # raw flesh under the wound
    rb=np.maximum(ribs(p),wound-.02)
    f=np.maximum(core,wound-.02)
    claw=np.minimum(claws(q)-.4*infl*(q[:,0]>.8),toenails(q))
    bone=np.minimum(np.minimum(spikes(p)-.003*(noise(p,45.)-.5),rb),claw)
    return dict(skin=b,flesh=f,bone=bone,teeth=teeth(q),eye=eyes(q),pants=pants(p,q),belt=belt(p,q)),wound
def sdf(p):
    g,_=groups(p); d=su(g['skin'],g['flesh'],.006); d=su(d,g['bone'],.005)
    for k in('teeth','eye','pants','belt'): d=np.minimum(d,g[k])
    return d
LO=np.array([-1.08,-.42,-.03],F);HI=np.array([1.08,.40,2.30],F);B=16
def block(a):
    o,h,n=a
    g=np.stack(np.meshgrid(*[np.arange(n)*h]*3,indexing='ij'),-1).reshape(-1,3).astype(F)
    pts=(g[None]+o[:,None]).reshape(-1,3); return sdf(pts).astype(F).reshape(-1,n,n,n)
def build(h):
    from skimage.measure import marching_cubes
    N=np.ceil((HI-LO)/h/B).astype(int); vol=np.full(N*B,.05,F)
    I=np.stack(np.meshgrid(*[np.arange(n) for n in N],indexing='ij'),-1).reshape(-1,3); O=(LO+I*B*h).astype(F)
    with Pool(4) as P:
        c=np.concatenate(P.map(sdf,np.array_split(O+B*h/2,16)))
        keep=np.abs(c)<B*h*.9+.03; I2,O2=I[keep],O[keep]
        for i,o in zip(I[~keep],c[~keep]):
            vol[i[0]*B:i[0]*B+B,i[1]*B:i[1]*B+B,i[2]*B:i[2]*B+B]=o
        ch=np.array_split(np.arange(len(O2)),max(4,len(O2)//24))
        for ix,r in zip(ch,P.imap(block,[(O2[c],h,B) for c in ch])):
            for i,b in zip(I2[ix],r): vol[i[0]*B:i[0]*B+B,i[1]*B:i[1]*B+B,i[2]*B:i[2]*B+B]=b
        v,f,_,_=marching_cubes(vol,0,spacing=(h,)*3); v=(v+LO).astype(F); f=f[:,::-1]
        # keep the largest connected piece
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as cc
        n,l=cc(coo_matrix((np.ones(len(f)*2),(np.r_[f[:,0],f[:,1]],np.r_[f[:,1],f[:,2]])),(len(v),)*2),False)
        big=np.bincount(l); m=big[l]>max(200,.0005*len(v)); print('pieces',n,'kept',(big>max(200,.0005*len(v))).sum())
        idx=np.cumsum(m)-1; f=idx[f[m[f[:,0]]]]; v=v[m]
        col=np.concatenate(P.map(colour,np.array_split(v,32)))
    return v,f,col
def mix(a,b,t): t=np.clip(t,0,1)[:,None]; return a*(1-t)+b*t
C=lambda h:np.array([int(h[i:i+2],16)/255 for i in(0,2,4)],F)
def colour(p):
    """painted albedo (sRGB)"""
    g,w=groups(p); q=p.copy();q[:,0]=np.abs(q[:,0])
    names=list(g); D=np.stack([g[k] for k in names]); m=np.array(names)[np.argmin(D,0)]
    n1,n2,n3=fbm(p,5.,4),fbm(p,17.,4,4.),fbm(p,60.,3,8.)
    s=mix(C('8d9180')[None],C('6c7466')[None],(n1-.38)*3.5)
    s=mix(s,C('a39a86')[None],(n2-.52)*3); s=mix(s,C('5d4a55')[None],(fbm(p,8.,3,11.)-.56)*5)
    v=np.abs(noise(p,11.,5.)-.5)+.35*np.abs(noise(p,27.,9.)-.5)
    limb=np.clip((q[:,0]-.22)/.1,0,1)*(p[:,2]>1.0)+.5*(p[:,2]>1.4)
    s=mix(s,C('3f4350')[None],.62*np.exp(-(v/.045)**2)*np.minimum(limb,1))
    h=p-HD.astype(F); sc=np.clip((h[:,2]-.02)/.05,0,1)*(np.linalg.norm(h,axis=1)<.2); s=mix(s,C('5a211b')[None],sc*(noise(p,24.,17.)-.6)*7)
    s=mix(s,C('4a4438')[None],(fbm(p,11.,4,31.)-.55)*4)
    s=mix(s,C('7d4a48')[None],.8*np.clip(1-growths(p)/.018,0,1)*(.4+n2))
    hd=np.linalg.norm((p-(HD+V(0,-.10,-.07)))/V(.075,.07,.055),axis=1).astype(F)
    s=mix(s,C('4a0f0c')[None],(1.35-hd+1.2*(n2-.5))*1.6)                                 # bloody mouth
    es=np.linalg.norm(q-(HD+V(.034,-.10,.004)).astype(F),axis=1); s=mix(s,C('2b2326')[None],(1-(es-.018)/.022)*.85)
    ha_=np.clip((q[:,0]-.80)/.10,0,1)*(p[:,2]<1.15); s=mix(s,C('4b1512')[None],ha_*(n2*2.2-.45))   # bloody hands
    ft=np.clip((.13-p[:,2])/.13,0,1); s=mix(s,C('38312a')[None],ft*(.55+n2*.6))
    wd=mix(C('6e1a14')[None],C('35100d')[None],(n2-.35)*3)
    s=mix(s,wd,1-(w-.002)/(.022+.03*n2))                                                    # wound rim
    for c,e in(((.06,-.20,1.74),(.25,-.17,1.58)),((.10,-.21,1.755),(.285,-.15,1.61)),((.02,-.20,1.72),(.20,-.19,1.555)),((.42,-.10,1.72),(.52,-.06,1.55))):
        s=mix(s,wd,1.25-(cone(p,c,e,.010,.005))/(.010+.012*n2))
    drip=np.clip(1.25-np.abs(p[:,0]+.13+.03*(noise(p*V(1,1,.15).astype(F),40.)-.5))/.085,0,1)*(p[:,1]<0)*np.clip((1.40-p[:,2])/.05,0,1)*np.clip((p[:,2]-1.08)/.2,0,1)
    s=mix(s,C('4a120e')[None],drip*(noise(p*V(1,1,.12).astype(F),55.)*2-.75))
    c=s
    c=np.where((m=='flesh')[:,None],mix(C('7a1d17')[None],C('2f0b0a')[None],(n2-.35)*3),c)
    tip=np.zeros(len(p),F)
    b=mix(C('b5a689')[None],C('5e4a36')[None],(n2-.4)*3); b=mix(b,C('5a1712')[None],(n1-.52)*4)
    cl=(claws(q)<.03)|(toenails(q)<.015); b=np.where(cl[:,None],mix(C('4a4034')[None],C('241d18')[None],n2*1.3),b)
    c=np.where((m=='bone')[:,None],b,c)
    c=np.where((m=='teeth')[:,None],mix(C('b9a878')[None],C('5b2a1c')[None],(n3-.35)*2.4),c)
    e=mix(C('d8c98a')[None],C('8f2a1c')[None],(n3-.4)*2.5)
    ir=np.linalg.norm(q-(HD+V(.033,-.0998,.003)).astype(F),axis=1); e=mix(e,C('e8a01c')[None],(.0085-ir)/.002); e=mix(e,C('120a06')[None],(.0036-ir)/.0012)
    c=np.where((m=='eye')[:,None],e,c)
    pt=mix(C('3b4148')[None],C('2a2d30')[None],(n1-.36)*3.5); pt=mix(pt,C('5b5c58')[None],(n2-.55)*3.5)
    pt=mix(pt,C('4d4132')[None],(.8-p[:,2])/.5*(.25+n2)); pt=mix(pt,C('3a1512')[None],(fbm(p,6.,3,21.)-.55)*7)
    pt=mix(pt,C('77766c')[None],(1-(p[:,2]-hem(p))/.022)*.7*(n3+.3))
    seam=np.abs(q[:,1]-.02)<.004; pt=mix(pt,C('1b1d20')[None],seam*.7*(q[:,0]>.12)); pt=pt*(.93+.14*(np.sin(p[:,2:3]*900)*.5+.5))
    c=np.where((m=='pants')[:,None],pt,c)
    bl=mix(C('3a281b')[None],C('1f1611')[None],(n2-.3)*2.5); buck=(np.abs(p[:,0])<.038)&(p[:,1]<0); bl=np.where(buck[:,None],mix(C('8a8272')[None],C('4d3a28')[None],(n2-.35)*3),bl)
    c=np.where((m=='belt')[:,None],bl,c)
    return np.clip(c,0,1).astype(F)
if __name__=='__main__':
    import os; os.environ['OMP_NUM_THREADS']='1'
    t=time.time(); v,f,c=build(float(sys.argv[1])); np.savez(sys.argv[2],v=v,f=f,c=c); print(len(v),len(f),v.min(0),v.max(0),round(time.time()-t,1),'s')
