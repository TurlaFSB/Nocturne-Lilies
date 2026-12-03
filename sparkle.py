#!/usr/bin/env python3
"""Fiber-optic post-renderer. Input must be the procedural lilies.py output."""
import argparse
import cv2
import numpy as np
from PIL import Image, ImageDraw


def render(source, seed=73):
    rgb=np.array(source.convert('RGB')); h,w=rgb.shape[:2]; u=w/1000
    rng=np.random.default_rng(seed)
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    rose=(r>65)&(r>g*1.22)&(r>b*.99)&(r-g>21)
    green=(g>38)&(g>r*1.12)&(g>b*1.18)
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,round(5*u)|1),)*2)
    mask=cv2.morphologyEx(rose.astype('uint8')*255,cv2.MORPH_CLOSE,k)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,k)
    foliage=cv2.morphologyEx(green.astype('uint8')*255,cv2.MORPH_CLOSE,k)
    base=rgb.astype(np.float32)
    base[rose]=np.clip(base[rose]*[1.10,.69,1.16],0,255)
    base[green]=np.clip(base[green]*[.91,1.20,.85],0,255)
    base[rgb.max(2)<30]=0
    # Separate light buffers; all fiber paths are sampled quadratic curves.
    fiber=Image.new('L',(w,h)); silk=Image.new('L',(w,h)); stars=Image.new('L',(w,h))
    fd,sd,gd=map(ImageDraw.Draw,(fiber,silk,stars))
    def curve(draw,a,c,b,level):
        t=np.linspace(0,1,12)[:,None]; p=(1-t)**2*a+2*t*(1-t)*c+t*t*b
        draw.line([tuple(x) for x in p],fill=int(level),width=max(1,round(.55*u)))
    def star(p,rad):
        x,y=p;rad*=u
        for angle,m in [(0,1),(np.pi/2,.85),(np.pi/4,.46),(-np.pi/4,.46)]:
            v=np.array([np.cos(angle),np.sin(angle)])*rad*m
            for sign in (-1,1):
                for j in range(9):
                    a=p+sign*v*j/9; b=p+sign*v*(j+1)/9
                    gd.line([tuple(a),tuple(b)],fill=int(235*(1-j/9)**1.7),width=max(1,round(.65*u)))
        rr=max(.8,u*1.25);gd.ellipse((x-rr,y-rr,x+rr,y+rr),fill=255)
    anchors=[]
    for m,plant in [(mask,False),(foliage,True)]:
        contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            p=contour[:,0,:].astype(float); n=len(p)
            if n<95*u:continue
            step=max(1,round((3 if plant else 1.2)*u)); span=max(2,round(5*u))
            for i in range(0,n,step):
                a=p[i]; tangent=p[(i+span)%n]-p[(i-span)%n]; tangent/=max(np.linalg.norm(tangent),1e-6)
                normal=np.array([-tangent[1],tangent[0]]);x,y=np.rint(a+normal*5*u).astype(int)
                if 0<=x<w and 0<=y<h and m[y,x]:normal=-normal
                if not plant and rng.random()<.20:anchors.append((a,tangent,normal))
                for _ in range(2 if plant else 5):
                    length=rng.uniform(3,12 if plant else 28)*u*(2 if rng.random()<.09 else 1)
                    v=normal*rng.uniform(.2,1)+tangent*rng.uniform(-1.4,1.4)
                    end=a+length*v; control=a+length*(normal*.28+tangent*rng.uniform(-.9,.9))
                    curve(fd,a,control,end,rng.uniform(32,104) if plant else rng.uniform(50,170))
                if rng.random()<(.012 if plant else .025):star(a,rng.uniform(5,18))
    # Silk spans neighboring petal contours, following slightly curved paths.
    if anchors:
        pts=np.array([x[0] for x in anchors])
        for a,tan,norm in anchors:
            if rng.random()<.44:continue
            delta=pts-a;dist=np.linalg.norm(delta,axis=1)
            ids=np.flatnonzero((dist>24*u)&(dist<190*u)&(delta@norm>8*u)&(np.abs(delta[:,1])<75*u))
            if not len(ids):continue
            b=pts[rng.choice(ids)]; mid=(a+b)*.5
            xx,yy=np.rint(mid).astype(int)
            if not (0<=xx<w and 0<=yy<h) or mask[yy,xx]:continue
            for _ in range(3):
                c=mid+np.array([rng.uniform(-12,12),rng.uniform(-20,20)])*u
                curve(sd,a,c,b,rng.uniform(30,105))
            if rng.random()<.025:star(mid,rng.uniform(3,9))
    # Internal veins and pale folds catch short highlights.
    edges=cv2.Canny(cv2.GaussianBlur(rgb,(3,3),0),55,115)
    ys,xs=np.nonzero((edges>0)&(cv2.erode(mask,k)>0)&(r>135)&(rgb[:,:,2]>65))
    if len(xs):
        for i in rng.choice(len(xs),min(len(xs),round(2000*u)),replace=False):
            a=np.array([xs[i],ys[i]],float); ang=rng.uniform(0,2*np.pi); v=np.array([np.cos(ang),np.sin(ang)])*rng.uniform(2,9)*u
            curve(fd,a,a+v*.45,a+v,rng.uniform(20,82))
            if rng.random()<.007:star(a,rng.uniform(3,8))
    f,t,s=[np.asarray(im,dtype=np.float32)/255 for im in (fiber,silk,stars)]
    core=np.clip(f*.78+t*.63+s,0,1)
    halo=cv2.GaussianBlur(core,(0,0),max(.7,1.6*u)); wide=cv2.GaussianBlur(core,(0,0),max(1,5*u))
    light=core[...,None]*np.array([221,229,255],np.float32)+halo[...,None]*np.array([190,164,255],np.float32)*.95+wide[...,None]*np.array([111,72,220],np.float32)*.95
    out=255-(255-base)*(1-np.clip(light/255,0,1))
    return Image.fromarray(np.clip(out,0,255).astype('uint8'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input');p.add_argument('output');p.add_argument('--seed',type=int,default=73);a=p.parse_args()
    render(Image.open(a.input),a.seed).save(a.output,optimize=True)
