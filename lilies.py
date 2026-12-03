#!/usr/bin/env python3
"""NOCTURNE — procedural stargazer lilies. No image assets or 3D engine.
Install: python -m pip install numpy pillow numba
Run: python lilies.py --width 1800 --height 2000 --output lilies.png
"""
import argparse, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from numba import njit

PI=np.pi

def unit(v):
    v=np.asarray(v,dtype=float); return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)

def basis(n):
    n=unit(n); x=unit(np.cross([0,1,0] if abs(n[1])<.98 else [1,0,0],n)); y=np.cross(n,x); return x,y,n

def mix(a,b,f): return np.asarray(a)*(1-f[...,None])+np.asarray(b)*f[...,None]

def smooth(a,b,v):
    q=np.clip((v-a)/(b-a),0,1);return q*q*(3-2*q)

class Scene:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed); self.v=[];self.n=[];self.uv=[];self.f=[];self.m=[];self.tex=[];self.hairs=[];self.offset=0
    def texture(self,c):
        c=np.asarray(c); self.tex.append(np.clip(c,0,255).astype(np.uint8)); return len(self.tex)-1
    def solid(self,c):return self.texture(np.broadcast_to(c,(256,256,3)))
    def mesh(self,p,mat,flip=False):
        h,w=p.shape[:2]; du=np.gradient(p,axis=0);dv=np.gradient(p,axis=1);n=unit(np.cross(dv,du) if flip else np.cross(du,dv));
        a=np.arange(h*w).reshape(h,w); q=a[:-1,:-1].ravel(); r=a[1:,:-1].ravel(); s=a[1:,1:].ravel(); t=a[:-1,1:].ravel();f=np.stack([np.stack([q,r,s],1),np.stack([q,s,t],1)],1).reshape(-1,3)
        u,v=np.meshgrid(np.linspace(0,1,h),np.linspace(0,1,w),indexing='ij');self.v.append(p.reshape(-1,3));self.n.append(n.reshape(-1,3));self.uv.append(np.stack([u,v],-1).reshape(-1,2));self.f.append(f+self.offset);self.m.append(np.full(len(f),mat,np.int32));self.offset+=h*w
    def tube(self,points,radii,mat,segments=16):
        points=np.asarray(points); tangent=unit(np.gradient(points,axis=0)); x=unit(np.cross(tangent,np.tile([0,0,1.],(len(points),1)))); bad=np.linalg.norm(x,axis=1)<.1;x[bad]=[1,0,0];y=unit(np.cross(tangent,x));a=np.linspace(0,2*PI,segments+1);r=np.broadcast_to(radii,(len(points),));p=points[:,None,:]+r[:,None,None]*(np.cos(a)[None,:,None]*x[:,None,:]+np.sin(a)[None,:,None]*y[:,None,:]);self.mesh(p,mat,True)
    def ellipsoid(self,center,axis,length,width,depth,mat):
        x,y,z=basis(axis);t=np.linspace(.001,PI-.001,30);a=np.linspace(0,2*PI,41);p=np.asarray(center)+np.cos(t)[:,None,None]*length*z+np.sin(t)[:,None,None]*(np.cos(a)[None,:,None]*width*x+np.sin(a)[None,:,None]*depth*y);self.mesh(p,mat,True)
    def petal_texture(self,variant,outer):
        rng=self.rng; t,s=np.meshgrid(np.linspace(0,1,256),np.linspace(-1,1,256),indexing='ij'); a=np.abs(s)
        # Dark carmine throat, satin rose surface, narrow ivory margins.
        core=np.array([187,19,65])+variant; edge=np.array([249,157,193]);
        c=mix(core,edge,smooth(.22,.93,a)*.85);c=mix(c,[255,231,236],smooth(.83,1,a)*.90)
        c=mix(c,[107,130,46],(1-smooth(.04,.36,t))*(1-smooth(.13,.78,a))*.94)
        c=mix(c,[235,192,105],np.exp(-((t-.19)/.19)**2)*np.exp(-(s/.20)**2)*.63)
        c=mix(c,[242,96,139],smooth(.37,.94,t)*.36)
        # Fine longitudinal striations; branching veins follow the growing petal.
        wave=np.sin(s*74+5*np.sin(t*7+s*3))+0.4*np.sin(s*155-t*15)
        c+=wave[...,None]*np.array([5.5,3.2,4.1]);c+=rng.normal(0,2.8,(256,256,1)); c+=np.sin(s*35+3*np.sin(t*9))[...,None]*np.array([5,2,3])
        c=mix(c,[252,160,164],np.exp(-(s/.032)**2)*.42*(1-smooth(.65,1,t)))
        # Speckles, weighted toward the throat and central bands, irregular sizes.
        for _ in range(215 if not outer else 170):
            u=rng.beta(2.4,3.4)*.84+.08; v=np.clip(rng.normal(0,.43),-.84,.84)
            if rng.random()<.25 and abs(v)<.12:continue
            ru=rng.uniform(.002,.010);rv=rng.uniform(.004,.026);i0=max(0,int((u-ru*3)*255));i1=min(256,int((u+ru*3)*255)+2);j0=max(0,int((v-rv*3+1)*127.5));j1=min(256,int((v+rv*3+1)*127.5)+2)
            sl=np.s_[i0:i1,j0:j1];d=((t[sl]-u)/ru)**2+((s[sl]-v)/rv)**2;f=np.clip(1.45-d,0,1)*rng.uniform(.55,.94);c[sl]=mix(c[sl],[83,14,43],f)
        return self.texture(c)
    def leaf_texture(self,light=False):
        t,s=np.meshgrid(np.linspace(0,1,256),np.linspace(-1,1,256),indexing='ij');c=mix([26,75,43],[87,141,69],(1-np.abs(s))*.8);c=mix(c,[133,166,80],np.exp(-(s/.035)**2)*.72); veins=np.exp(-((np.sin(15*(t-np.abs(s)*.23)))/.11)**2)*.14;c=mix(c,[108,150,82],veins);c+=self.rng.normal(0,2,(256,256,1));return self.texture(c)
    def leaf(self,start,end,width,mat,roll=0):
        start=np.asarray(start);end=np.asarray(end); d=end-start; side=unit(np.cross(d,[0,0,1]));t,s=np.meshgrid(np.linspace(0,1,60),np.linspace(-1,1,29),indexing='ij');w=width*np.sin(PI*t)**.85+.001; p=start+t[...,None]*d+(s*w)[...,None]*side; p[...,2]+=.24*np.sin(PI*t)-.18*s*s*np.sin(PI*t)+roll*s*np.sin(PI*t);p[...,1]+=.12*np.sin(PI*t);self.mesh(p,mat)
    def flower(self,center,normal,size,rotation,variant):
        rng=self.rng; center=np.array(center);bx,by,bz=basis(normal)
        def world(p):return center+size*(p[...,0,None]*bx+p[...,1,None]*by+p[...,2,None]*bz)
        for k in range(6):
            outer=k%2==0; ang=rotation+k*PI/3+rng.uniform(-.075,.075);rad=np.array([np.cos(ang),np.sin(ang),0]);side=np.array([-np.sin(ang),np.cos(ang),0]);L=rng.uniform(1.02,1.13)*(1.04 if outer else 1);W=rng.uniform(.27,.34)*(1 if outer else 1.22);bend=rng.uniform(-.07,.07);curl=rng.uniform(.34,.54)
            def petal(t,s):
                w=W*(np.sin(PI*t)**.78)*(1+.14*np.sin(PI*t*2))+.013*(1-t)+.001
                r=.035+L*(t+.10*np.sin(PI*t))-.13*t**8
                q=s*w*(1+.055*np.sin(15*t+3*s));q+=bend*t*t+.035*np.sin(t*PI*1.4)
                z=.52*np.sin(PI*t*.88)-curl*t**5 + .085*(1 if not outer else -1)*np.sin(PI*t)
                z+=.22*s*s*np.sin(PI*t)**.9+.050*np.sin(19*t+3*s)*np.abs(s)**3*np.sin(PI*t)+.08*s*t*t
                return world(r[...,None]*rad+q[...,None]*side+z[...,None]*np.array([0,0,1]))
            t,s=np.meshgrid(np.linspace(0,1,100),np.linspace(-1,1,51),indexing='ij');p=petal(t,s);mat=self.petal_texture(np.array(variant)+rng.normal(0,3),outer);self.mesh(p,mat)
            # Sparse silky marginal trichomes, deliberately subtle.
            for e in [-1,1]:
                for tt in np.linspace(.12,.985,240):
                    if rng.random()<.13:continue
                    a=petal(np.array(tt),np.array(float(e)));b=petal(np.array(tt),np.array(e*.94));v=unit(a-b);end=a+v*rng.uniform(.009,.056)*size+bz*rng.uniform(-.018,.035)*size; self.hairs.append((a,end,rng.uniform(.12,.54)))
        throat=self.solid([131,147,51]);self.ellipsoid(world(np.array([0.,0.,.025])),bz,.080*size,.095*size,.095*size,throat)
        filament=self.solid([220,222,127]);pollen=self.solid([194,104,37]);pollen_tip=self.solid([232,160,60]); stigma=self.solid([143,170,72]);
        for k in range(6):
            a=rotation+PI/6+k*PI/3;rd=np.array([np.cos(a),np.sin(a),0]);sd=np.array([-np.sin(a),np.cos(a),0]);t=np.linspace(0,1,35);length=rng.uniform(.32,.45);p=(.045+length*t**1.45)[:,None]*rd+(.025*np.sin(PI*t))[:,None]*sd+(.04+.64*t-.12*t*t)[:,None]*[0,0,1];self.tube(world(p),size*(.013-.005*t),filament,12);tip=world(p[-1]);axis=unit(np.cos(a+.5)*bx+np.sin(a+.5)*by+.26*bz);self.ellipsoid(tip,axis,.087*size,.029*size,.024*size,pollen)
            # tiny golden pollen grains on anther surface
            ax,ay,az=basis(axis)
            for _ in range(18):
                th=rng.uniform(0,2*PI);u=rng.uniform(-.9,.9);cp=tip+size*(u*.083*az+np.sqrt(1-u*u)*(.029*np.cos(th)*ax+.024*np.sin(th)*ay));self.ellipsoid(cp,bz,.0035*size,.004*size,.004*size,pollen_tip)
        t=np.linspace(0,1,36);p=np.stack([.10*t*t,-.07*t*t,.03+.76*t],1);self.tube(world(p),size*(.021-.009*t),filament,14);tip=world(p[-1]);
        for a in np.linspace(0,2*PI,3,endpoint=False):self.ellipsoid(tip+size*.024*(np.cos(a)*bx+np.sin(a)*by),bz,.025*size,.027*size,.027*size,stigma)
    def bud(self,start,end,size,mat):
        start=np.array(start);end=np.array(end);d=end-start; x,y,z=basis(d);t,a=np.meshgrid(np.linspace(0,1,65),np.linspace(0,2*PI,81),indexing='ij');r=size*(.015+.145*np.sin(PI*t)**.8)*(1+.09*np.cos(6*a));p=start+t[...,None]*d+r[...,None]*(np.cos(a)[...,None]*x+np.sin(a)[...,None]*y);self.mesh(p,mat,True)

def bezier(a,b,c,d,n=70):
    t=np.linspace(0,1,n)[:,None];return (1-t)**3*np.array(a)+3*(1-t)**2*t*np.array(b)+3*(1-t)*t*t*np.array(c)+t**3*np.array(d)

@njit(cache=True)
def depthpass(p,f,w,h):
    z=np.full((h,w),-1e9,np.float32)
    for tri in f:
        a,b,c=p[tri[0]],p[tri[1]],p[tri[2]]; x0=max(0,int(math.floor(min(a[0],b[0],c[0]))));x1=min(w-1,int(math.ceil(max(a[0],b[0],c[0]))));y0=max(0,int(math.floor(min(a[1],b[1],c[1]))));y1=min(h-1,int(math.ceil(max(a[1],b[1],c[1]))));den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
        if abs(den)<1e-8:continue
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/den;v=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/den; q=1-u-v
                if min(u,v,q)<-1e-5:continue
                dz=u*a[2]+v*b[2]+q*c[2]
                if dz>z[y,x]:z[y,x]=dz
    return z

@njit(cache=True)
def render(p,f,n,uv,materials,textures,shadowp,shadow,light,w,h):
    z=np.full((h,w),-1e9,np.float32);im=np.zeros((h,w,3),np.float32);mask=np.zeros((h,w),np.uint8)
    for ti in range(len(f)):
        ia,ib,ic=f[ti];a,b,c=p[ia],p[ib],p[ic]; x0=max(0,int(math.floor(min(a[0],b[0],c[0]))));x1=min(w-1,int(math.ceil(max(a[0],b[0],c[0]))));y0=max(0,int(math.floor(min(a[1],b[1],c[1]))));y1=min(h-1,int(math.ceil(max(a[1],b[1],c[1]))));den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
        if abs(den)<1e-8:continue
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/den;v=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/den;q=1-u-v
                if min(u,v,q)<-1e-5:continue
                dz=u*a[2]+v*b[2]+q*c[2]
                if dz<=z[y,x]:continue
                z[y,x]=dz;mask[y,x]=1
                nx=u*n[ia,0]+v*n[ib,0]+q*n[ic,0];ny=u*n[ia,1]+v*n[ib,1]+q*n[ic,1];nz=u*n[ia,2]+v*n[ib,2]+q*n[ic,2];ln=math.sqrt(nx*nx+ny*ny+nz*nz)+1e-9;nx/=ln;ny/=ln;nz/=ln
                if nz<0:nx=-nx;ny=-ny;nz=-nz
                tu=(u*uv[ia,0]+v*uv[ib,0]+q*uv[ic,0])*255;tv=(u*uv[ia,1]+v*uv[ib,1]+q*uv[ic,1])*255;ii=max(0,min(254,int(tu)));jj=max(0,min(254,int(tv)));fu=tu-ii;fv=tv-jj;mat=materials[ti]
                sx=u*shadowp[ia,0]+v*shadowp[ib,0]+q*shadowp[ic,0];sy=u*shadowp[ia,1]+v*shadowp[ib,1]+q*shadowp[ic,1];sz=u*shadowp[ia,2]+v*shadowp[ib,2]+q*shadowp[ic,2];vis=0.
                for dy in (-8,-4,0,4,8):
                    for dx in (-8,-4,0,4,8):
                        xx=int(sx)+dx; yy=int(sy)+dy
                        if xx<0 or yy<0 or xx>=shadow.shape[1] or yy>=shadow.shape[0] or shadow[yy,xx]<sz+.020:vis+=1/25
                lam=max(0.,nx*light[0]+ny*light[1]+nz*light[2]);fill=max(0.,nx*.55+ny*.12+nz*.82);rim=(1-nz)**2.1;halfz=light[2]+1;hl=math.sqrt(light[0]**2+light[1]**2+halfz**2);spec=max(0.,(nx*light[0]+ny*light[1]+nz*halfz)/hl)**28
                shade=.30+.70*lam*(.42+.58*vis)+.24*fill
                for k in range(3):
                    base=(1-fu)*((1-fv)*textures[mat,ii,jj,k]+fv*textures[mat,ii,jj+1,k])+fu*((1-fv)*textures[mat,ii+1,jj,k]+fv*textures[mat,ii+1,jj+1,k]);trans=max(0.,1-lam)*rim; rose=textures[mat,ii,jj,0]>textures[mat,ii,jj,1]*1.25; scatter=(44 if k==0 else 12 if k==1 else 25)*trans if rose else 8*trans; im[y,x,k]=min(255,base*shade+(20 if k==0 else 21 if k==1 else 34)*rim+spec*vis*28+scatter)
    return im,z,mask

def build(seed):
    s=Scene(seed);stem=s.solid([45,91,47]);leaf=s.leaf_texture(); root=np.array([.08,-2.24,-.18]);flowers=[((-.92,.88,.16),(-.18,.19,1),.94,.18,(6,-1,2)),((.85,.36,.35),(.22,.05,1),1.02,.49,(0,0,5)),((-.48,-.86,.63),(-.15,-.30,1),.92,.75,(-9,-1,-3))]
    for i,(c,n,sz,rot,var) in enumerate(flowers):
        end=np.array(c)-unit(n)*.09; p=bezier(root,root+[-.22+i*.16,.85,-.15],end+[-.30+i*.12,-.72,-.21],end);s.tube(p,np.linspace(.047,.038,len(p)),stem)
    for a,b,w,r in [([.04,-1.95,-.12],[1.20,-1.18,-.24],.15,.08),([-.04,-1.76,-.16],[-1.48,-1.25,-.12],.18,-.07),([.20,-1.48,-.16],[1.35,-.77,-.22],.19,-.09),([.1,-1.1,-.26],[-1.45,.03,-.24],.17,.12),([.32,-.68,-.22],[1.64,.15,-.34],.16,.10),([-.15,.05,-.2],[-.43,1.62,-.15],.17,.1),([.26,-.18,-.25],[.12,.94,-.15],.16,-.04),([.00,-2.15,-.12],[-.69,-1.56,.02],.12,.12)]:s.leaf(a,b,w,leaf,r)
    # Two unopened buds complete the asymmetrical composition.
    for start,end,size in [([.39,1.27,-.12],[.65,2.04,-.16],.83),([1.23,-.62,-.04],[1.65,-1.22,.06],.85)]:
        p=bezier(root,root+[.38,.9,-.3],np.array(start)+[.02,-.5,-.12],start);s.tube(p,np.linspace(.036,.023,len(p)),stem)
        t,a=np.meshgrid(np.linspace(0,1,256),np.linspace(0,2*PI,256),indexing='ij');cc=mix([62,111,48],[159,183,92],(.5+.5*np.cos(6*a))*.48+smooth(.25,.88,t)*.28);cc=mix(cc,[213,134,131],smooth(.55,1,t)*(.45 if end[1]<0 else .13));cc+=s.rng.normal(0,2,(256,256,1));s.bud(start,end,size,s.texture(cc))
    for args in flowers:s.flower(*args)
    return s

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--width',type=int,default=1800);ap.add_argument('--height',type=int,default=2000);ap.add_argument('--output',default='lilies.png');ap.add_argument('--seed',type=int,default=73);ap.add_argument('--supersample',type=int,default=2);ap.add_argument('--transparent',action='store_true');args=ap.parse_args();
    if min(args.width,args.height)<64 or not 1<=args.supersample<=4:ap.error("dimensions must be >=64 and supersample 1–4")
    s=build(args.seed)
    v=np.ascontiguousarray(np.concatenate(s.v));n=np.ascontiguousarray(np.concatenate(s.n));uv=np.ascontiguousarray(np.concatenate(s.uv));f=np.ascontiguousarray(np.concatenate(s.f));m=np.concatenate(s.m);tex=np.stack(s.tex);w=args.width*args.supersample;h=args.height*args.supersample;scale=min(w/4.65,h/4.8);p=v.copy();p[:,0]=v[:,0]*scale+w/2;p[:,1]=-v[:,1]*scale+h/2-.02*scale
    light=unit([-.55,.75,1.]);lx,ly,lz=basis(light);sp=np.stack([v@lx,v@ly,v@lz],1);sw=max(1800,min(3200,max(w,h)));ss=sw/5.8;sp[:,0]=sp[:,0]*ss+sw/2;sp[:,1]=-sp[:,1]*ss+sw/2;shadow=depthpass(sp,f,sw,sw);im,z,mask=render(p,f,n,uv,m,tex,sp,shadow,light,w,h)
    # Hairline detail is depth-tested so it never appears through foreground petals.
    base=Image.fromarray(np.clip(im,0,255).astype(np.uint8),'RGB');hair=Image.new('RGBA',(w,h));draw=ImageDraw.Draw(hair)
    for a,b,alpha in s.hairs:
        aa=np.array([a[0]*scale+w/2,-a[1]*scale+h/2-.02*scale]);bb=np.array([b[0]*scale+w/2,-b[1]*scale+h/2-.02*scale]);x,y=np.round(aa).astype(int)
        if 0<=x<w and 0<=y<h and a[2]>=z[y,x]-.025:
            for t0,t1 in zip(np.linspace(0,1,7)[:-1],np.linspace(0,1,7)[1:]):
                pt=aa+(bb-aa)*t1; xx,yy=np.round(pt).astype(int); depth=a[2]+(b[2]-a[2])*t1
                if 0<=xx<w and 0<=yy<h and depth>=z[yy,xx]-.025:
                    draw.line([tuple(aa+(bb-aa)*t0),tuple(pt)],fill=(247,213,247,int(alpha*255*(1-.55*t1))),width=max(1,args.supersample))
    if args.transparent:
        base.putalpha(Image.fromarray(mask*255));base=Image.alpha_composite(base,hair)
    else:
        # Dark, near-black studio backdrop with a restrained plum vignette.
        yy,xx=np.ogrid[:h,:w];g=np.exp(-(((xx-w*.5)/(w*.42))**2+((yy-h*.44)/(h*.45))**2)*2);bg=np.zeros((h,w,3),np.uint8)
        for k,(lo,hi) in enumerate([(4,13),(5,7),(9,19)]):bg[:,:,k]=(lo+(hi-lo)*g).astype(np.uint8)
        bg[mask>0]=np.asarray(base)[mask>0];halo=hair.filter(ImageFilter.GaussianBlur(max(1,2*args.supersample))); halo.putalpha(halo.getchannel("A").point(lambda a:int(a*.65))); base=Image.alpha_composite(Image.alpha_composite(Image.fromarray(bg).convert('RGBA'),halo),hair).convert('RGB')
    base=base.resize((args.width,args.height),Image.Resampling.LANCZOS);base.save(args.output,optimize=True);print(f'Saved {args.output} ({args.width} × {args.height}), {len(f):,} triangles.')

if __name__=='__main__':main()
