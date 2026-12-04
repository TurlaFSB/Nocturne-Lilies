"""PRISM: multi-light deferred botanical shading and optical fiber geometry."""
import numpy as np
import cv2
from numba import njit
import lilies as L
import aurora

@njit(cache=True)
def gbuffer(p,f,n,uv,mats,tex,w,h):
    z=np.full((h,w),-1e9,np.float32); C=np.zeros((h,w,3),np.float32); N=np.zeros_like(C)
    for ti in range(len(f)):
        ia,ib,ic=f[ti];a,b,c=p[ia],p[ib],p[ic]
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-8:continue
        for y in range(max(0,int(np.floor(min(a[1],b[1],c[1])))),min(h-1,int(np.ceil(max(a[1],b[1],c[1]))))+1):
            for x in range(max(0,int(np.floor(min(a[0],b[0],c[0])))),min(w-1,int(np.ceil(max(a[0],b[0],c[0]))))+1):
                u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/den;v=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/den;q=1-u-v
                if min(u,v,q)<-1e-5:continue
                d=u*a[2]+v*b[2]+q*c[2]
                if d<=z[y,x]:continue
                z[y,x]=d
                nn=u*n[ia]+v*n[ib]+q*n[ic];nn/=np.sqrt(np.sum(nn*nn))+1e-9
                if nn[2]<0:nn=-nn
                N[y,x]=nn
                tu=min(254.999,max(0.,(u*uv[ia,0]+v*uv[ib,0]+q*uv[ic,0])*255));tv=min(254.999,max(0.,(u*uv[ia,1]+v*uv[ib,1]+q*uv[ic,1])*255))
                i,j=int(tu),int(tv);s,t=tu-i,tv-j;m=mats[ti]
                for k in range(3):C[y,x,k]=((1-s)*((1-t)*tex[m,i,j,k]+t*tex[m,i,j+1,k])+s*((1-t)*tex[m,i+1,j,k]+t*tex[m,i+1,j+1,k]))/255
    return z,C,N

@njit(cache=True)
def visibility(P,depth,w,h):
    out=np.zeros((h,w),np.float32)
    for y in range(h):
        for x in range(w):
            px,py,pz=P[y,x]
            if pz<-1e8:continue
            for dy in (-7,-3,0,3,7):
                for dx in (-7,-3,0,3,7):
                    xx=int(px)+dx;yy=int(py)+dy
                    if xx<0 or yy<0 or xx>=depth.shape[1] or yy>=depth.shape[0] or depth[yy,xx]<=pz+.024:out[y,x]+=.04
    return out

def render(p,f,n,uv,mats,textures,shadowp,shadow,light,w,h):
    z,C,N=gbuffer(p,f,n,uv,mats,textures,w,h);mask=z>-1e8
    scale=min(w/4.65,h/4.8);yy,xx=np.mgrid[:h,:w].astype(np.float32)
    P=np.stack([(xx+.5-w/2)/scale,-(yy+.5-h/2+.02*scale)/scale,np.where(mask,z,0)],-1)
    V=p.copy();V[:,0]=(p[:,0]-w/2)/scale;V[:,1]=-(p[:,1]-h/2+.02*scale)/scale
    color=C**2.2;rose=(C[...,0]>C[...,1]*1.18)&(C[...,0]>.30)
    lum=C@np.array([.299,.587,.114],np.float32);high=lum-cv2.GaussianBlur(lum,(0,0),max(.6,w/1800))
    bump=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))*rose*.26
    N[...,0]+=cv2.Sobel(high,cv2.CV_32F,1,0,ksize=3)*bump;N[...,1]-=cv2.Sobel(high,cv2.CV_32F,0,1,ksize=3)*bump
    N/=np.maximum(np.linalg.norm(N,axis=2,keepdims=True),1e-6)
    occ=np.zeros((h,w),np.float32);safe=np.where(mask,z,-10).astype(np.float32)
    for dist in (.025,.055,.105):
        step=max(1,round(dist*scale))
        for ox,oy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]:
            delta=np.roll(safe,(step*oy,step*ox),(0,1))-safe;slope=(N[...,0]*ox-N[...,1]*oy)*dist/np.maximum(N[...,2],.25)
            occ+=np.clip((delta+slope-.012)/(.06+dist),0,1)*mask
    ao=1-.44*np.clip(occ/8,0,1);R=color*(.075+.11*ao[...,None]);nv=np.clip(N[...,2],.03,1);rough=np.where(rose,.38,.44).astype(np.float32);a2=rough**4
    for direction,tint,intensity in [((-.65,.82,1.25),(1,.91,.96),1.35),((.95,.18,.55),(.67,.78,1),.47),((-.15,-.85,-.45),(1,.32,.57),.75)]:
        d=L.unit(direction).astype(np.float32);x,y,_=L.basis(d);sw=1800
        vp=np.stack([V@x,V@y,V@d],1);vp[:,:2]*=sw/5.8;vp[:,1]*=-1;vp[:,:2]+=sw/2;depth=L.depthpass(vp,f,sw,sw)
        sp=np.stack([P@x,P@y,P@d],-1).astype(np.float32);sp[~mask,2]=-1e9;sp[...,:2]*=sw/5.8;sp[...,1]*=-1;sp[...,:2]+=sw/2
        vis=visibility(sp,depth,w,h);signed=N@d;nl=np.clip(signed,0,1);H=L.unit(d+[0,0,1]).astype(np.float32);nh=np.clip(N@H,0,1);F=.035+.965*(1-max(0,float(H[2])))**5
        D=a2/(np.pi*(nh*nh*(a2-1)+1)**2+1e-7);k=(rough+1)**2/8;G=nv/(nv*(1-k)+k)*nl/(nl*(1-k)+k);spec=D*G*F/(4*nv*np.maximum(nl,.015)+1e-6)
        diff=np.clip((signed+.19)/1.19,0,1)*(.16+.84*vis)*ao;trans=np.clip(-signed,0,1)*(.2+.8*vis)*rose*(.22+.36*(1-nv))
        R+=(color*diff[...,None]+spec[...,None]*nl[...,None]*vis[...,None]*.85+color*trans[...,None]*np.array([1.4,.46,.74],np.float32))*np.asarray(tint,np.float32)*intensity
    R=np.maximum(R,0)*1.03;im=np.clip(R*(1+.22*R)/(1+R*.55+R*R*.07),0,1)**(1/2.2)*255;im[~mask]=0
    return im.astype(np.float32),z,mask.astype(np.uint8)

original_flower=L.Scene.flower

def flower(self,center,normal,size,rotation,variant):
    if center[1]>.6:normal=(-.29,.39,1);rotation=.10;size*=1.04
    elif center[1]>0:normal=(.38,.18,1);rotation=.37;size*=1.01
    else:normal=(-.32,-.50,1);rotation=.91;size*=1.03
    first=len(self.v);original_flower(self,center,normal,size,rotation,variant)
    axis=L.unit(normal);rng=np.random.default_rng(int((center[1]+2)*1000)+41)
    for i in range(first,first+6):
        p=self.v[i].reshape(100,51,3);t,s=np.meshgrid(np.linspace(0,1,100),np.linspace(-1,1,51),indexing='ij');mid=p[:,25:26,:].copy();p[:]=mid+(p-mid)*(1+.08*np.sin(np.pi*t)[...,None])
        displacement=(rng.uniform(-.13,.11)*t**3+.062*np.sin(12*t+2.3*s)*np.abs(s)**3*np.sin(np.pi*t)+.045*np.sin(24*t)*s*s*np.sin(np.pi*t))*size
        p[:]+=displacement[...,None]*axis;self.n[i]=L.unit(np.cross(np.gradient(p,axis=0),np.gradient(p,axis=1))).reshape(-1,3)

def petal_texture(self,variant,outer):
    rng=self.rng;t,s=np.meshgrid(np.linspace(0,1,256),np.linspace(-1,1,256),indexing='ij');a=np.abs(s)
    wav=np.sin(3*np.pi*t+2*s)+.36*np.sin(9*t-5*s)
    c=L.mix(np.array([151,9,57])+variant,[224,19,93],L.smooth(.10,.82,t)*.72+.12*(1-a))
    c=L.mix(c,[247,82,152],L.smooth(.16,.92,a)*.74)
    c=L.mix(c,[255,221,236],L.smooth(.84,1,a)*.86)
    throat=(1-L.smooth(.10,.48,t))*(1-L.smooth(.10,.73,a));c=L.mix(c,[156,183,32],throat*.98)
    stripe=np.exp(-(s/.15)**2)*(1-L.smooth(.23,.72,t));c=L.mix(c,[246,216,70],stripe*.63)
    grain=np.sin(88*s+4*np.sin(t*8+s*5))+.46*np.sin(155*s+9*t)+.33*np.sin(35*s-5*t)
    c+=grain[...,None]*[5.2,2.1,3.5]+wav[...,None]*[6,2,4]+rng.normal(0,2.2,(256,256,1))
    for _ in range(280 if not outer else 230):
        u=rng.beta(2.1,2.8)*.84+.075;v=np.clip(rng.normal(0,.43),-.87,.87)
        ru=rng.uniform(.003,.012);rv=rng.uniform(.006,.025);i0=max(0,int((u-ru*3)*255));i1=min(256,int((u+ru*3)*255)+2);j0=max(0,int((v-rv*3+1)*127.5));j1=min(256,int((v+rv*3+1)*127.5)+2)
        sl=np.s_[i0:i1,j0:j1];du=(t[sl]-u)/ru;dv=(s[sl]-v)/rv;d=du*du+dv*dv;spot=np.clip(1.55-d,0,1)*rng.uniform(.66,.97)
        c[sl]=L.mix(c[sl],[58,7,32],spot)
        glint=np.exp(-((du+.68)**2+(dv-.24)**2)*2.8)*spot*.36;c[sl]=L.mix(c[sl],[250,126,165],glint)
    return self.texture(c)

original_splat=aurora.splat

def optical_splat(paths,power,z,w,h):
    # Keep thin fiber structure visible; reserve stronger radiance for diffraction glints.
    return original_splat(paths,power*(.73 if len(paths)>1000 else 1.05),z,w,h)

if __name__=='__main__':
    L.Scene.flower=flower;L.Scene.petal_texture=petal_texture;L.render=render;aurora.splat=optical_splat;aurora.main()
