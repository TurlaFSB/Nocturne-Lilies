#!/usr/bin/env python3
"""NOCTURNE AURORA: geometry-anchored optical fiber renderer, no image inputs."""
import argparse
import numpy as np
import cv2
from PIL import Image
from numba import njit
import lilies as L

@njit(cache=True)
def splat(paths, power, z, w, h):
    out=np.zeros((h,w),np.float32)
    for i in range(len(paths)):
        for j in range(paths.shape[1]-1):
            a,b=paths[i,j],paths[i,j+1]
            dx,dy,dz=b-a
            length=np.sqrt(dx*dx+dy*dy)
            steps=max(1,int(np.ceil(length*1.5)))
            for k in range(steps):
                t=(k+.5)/steps; x=a[0]+dx*t; y=a[1]+dy*t; zz=a[2]+dz*t
                ix=int(np.floor(x)); iy=int(np.floor(y))
                if ix<0 or iy<0 or ix>=w-1 or iy>=h-1:continue
                f=power[i]*(.95-.45*(j+t)/(paths.shape[1]-1))*min(1.,length/steps)
                for yy in range(2):
                    for xx in range(2):
                        if zz>=z[iy+yy,ix+xx]-.012:
                            out[iy+yy,ix+xx]+=f*(1-abs(x-ix-xx))*(1-abs(y-iy-yy))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=2000);p.add_argument('--height',type=int,default=2200)
    p.add_argument('--seed',type=int,default=73);p.add_argument('--supersample',type=int,default=2)
    p.add_argument('--output',default='aurora.png');a=p.parse_args()
    if min(a.width,a.height)<64 or not 1<=a.supersample<=3:p.error('Invalid dimensions or supersampling')
    rng=np.random.default_rng(a.seed+7919); scene=L.build(a.seed)
    w,h=a.width*a.supersample,a.height*a.supersample; scale=min(w/4.65,h/4.8)
    def project(v):
        p=v.copy();p[...,0]=v[...,0]*scale+w/2;p[...,1]=-v[...,1]*scale+h/2-.02*scale;return p
    v=np.concatenate(scene.v); f=np.concatenate(scene.f); n=np.concatenate(scene.n); uv=np.concatenate(scene.uv)
    light=L.unit([-.62,.72,1.]);lx,ly,lz=L.basis(light);sp=np.stack([v@lx,v@ly,v@lz],1)
    sw=2400;sp[:,:2]*=sw/5.8;sp[:,1]*=-1;sp[:,:2]+=sw/2
    shadow=L.depthpass(sp,f,sw,sw);im,z,mask=L.render(project(v),f,n,uv,np.concatenate(scene.m),np.stack(scene.tex),sp,shadow,light,w,h)
    paths=[];powers=[];anchors=[];t=np.linspace(0,1,16)[:,None]
    def add(a,b,c,d,power):
        paths.append((1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d);powers.append(power)
    def visible(p):
        x,y,zz=project(p);ix,iy=round(x),round(y)
        return 0<=ix<w and 0<=iy<h and zz>=z[iy,ix]-.018
    for verts in scene.v:
        if len(verts)==5100: grid=verts.reshape(100,51,3); petal=True
        elif len(verts)==1740: grid=verts.reshape(60,29,3);petal=False
        else:continue
        rows,cols=grid.shape[:2]
        for side in [0,cols-1]:
            inner=2 if side==0 else cols-3
            for s in np.linspace(.13,.985,340 if petal else 110):
                i=s*(rows-1);j=min(rows-2,int(i));q=i-j
                root=grid[j,side]*(1-q)+grid[j+1,side]*q
                inside=grid[j,inner]*(1-q)+grid[j+1,inner]*q
                root=root+np.array([0,0,.008]); tangent=L.unit(grid[min(rows-1,j+2),side]-grid[max(0,j-2),side]);normal=L.unit(root-inside)
                if not visible(root):continue
                if petal and rng.random()<.12:anchors.append((root,tangent,normal))
                for _ in range(3 if petal else 1):
                    length=rng.uniform(.012,.085 if petal else .04)*(2.4 if rng.random()<.08 else 1)
                    end=root+length*(normal*rng.uniform(.3,1)+tangent*rng.uniform(-1.1,1.1)+[0,0,rng.uniform(-.3,.65)])
                    add(root,root+length*(normal*.5+tangent*rng.uniform(-.6,.6)),end-length*.24*tangent,end,rng.uniform(.09,.36) if petal else rng.uniform(.06,.18))
        # Thin surface fibers follow the actual longitudinal petal/leaf geometry.
        for col in np.linspace(2,cols-3,24 if petal else 12).astype(int):
            for start in rng.integers(8,rows-13,4):
                end=min(rows-1,start+rng.integers(5,15)); curve=grid[np.linspace(start,end,16).astype(int),col]+[0,0,.014]
                paths.append(curve);powers.append(rng.uniform(.035,.12))
    if anchors:
        pts=np.array([a[0] for a in anchors]);
        for root,tan,norm in anchors:
            if rng.random()>.35:continue
            delta=pts-root;dist=np.linalg.norm(delta,axis=1)
            ids=np.flatnonzero((dist>.12)&(dist<.85)&(delta@norm>.04))
            if not len(ids):continue
            target=pts[rng.choice(ids)];d=target-root;mid=(root+target)/2
            mx,my,_=project(mid);ix,iy=round(mx),round(my)
            if not (0<=ix<w and 0<=iy<h) or mask[iy,ix] or not visible(mid+[0,0,.035]):continue
            for _ in range(4):
                lift=np.array([rng.uniform(-.035,.035),rng.uniform(-.12,.12),rng.uniform(.025,.11)])
                add(root,root+d*.22+lift,target-d*.25+lift,target,rng.uniform(.035,.13))
    flux=splat(project(np.array(paths)),np.array(powers),z,w,h)
    # Diffraction spikes on visible fiber anchors; emission remains in HDR until tone mapping.
    stars=np.zeros((h,w),np.float32); starpaths=[]; starpower=[]
    if anchors:
        for idx in rng.choice(len(anchors),min(58,len(anchors)),replace=False):
            pos=anchors[idx][0]+[0,0,.035]; x,y,zz=project(pos); ix,iy=round(x),round(y)
            if not (0<=ix<w and 0<=iy<h):continue
            stars[iy,ix]+=rng.uniform(4,8)*a.supersample
            rad=rng.uniform(.023,.075); phase=rng.uniform(-.14,.14)
            for k in range(8):
                angle=k*np.pi/4+phase; ray=np.array([np.cos(angle),np.sin(angle),.02])*rad*(1 if k%2==0 else .4)
                starpaths.append(pos+t*ray);starpower.append(1.5 if k%2==0 else .55)
    if starpaths:stars+=splat(project(np.array(starpaths)),np.array(starpower),z,w,h)
    # Energy-limited bloom: thin white cores, cool violet near-field, soft blue falloff.
    s=w/1000; f0=flux+stars; f1=cv2.GaussianBlur(f0,(0,0),max(.65,.8*s));f2=cv2.GaussianBlur(f0,(0,0),max(1,2.9*s))
    base=np.clip(im/255,0,1);base=base**2.2
    rose=(im[:,:,0]>im[:,:,1]*1.25)&(im[:,:,0]>65)
    base[rose]*=[1.12,.74,1.15]
    emission=f0[...,None]*np.array([.62,.73,1.0])+f1[...,None]*np.array([.48,.34,1.1])+f2[...,None]*np.array([.23,.13,.68])
    result=1-(1-np.clip(base,0,1))*np.exp(-emission*1.45)
    out=Image.fromarray(np.uint8(np.clip(result**(1/2.2)*255,0,255)))
    out.resize((a.width,a.height),Image.Resampling.LANCZOS).save(a.output,optimize=True)
    print(f'{len(f):,} triangles; {len(paths):,} 3D fiber curves; {len(starpaths)//8} diffraction sources; {a.width}x{a.height}')

if __name__=='__main__':main()
