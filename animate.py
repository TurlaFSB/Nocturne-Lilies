#!/usr/bin/env python3
"""Render a looping light-painting reveal of the procedural bouquet.
Usage: python animate.py --input lilies.png --output lilies.gif
This is a 2D reveal of the rendered 3D artwork, not a biological growth simulation.
"""
import argparse
import numpy as np
from PIL import Image

def smooth(a,b,x):
    q=np.clip((x-a)/(b-a),0,1);return q*q*(3-2*q)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',default='lilies.png');p.add_argument('--output',default='lilies.gif');p.add_argument('--width',type=int,default=680);a=p.parse_args()
    im=Image.open(a.input).convert('RGB');im=im.resize((a.width,round(im.height*a.width/im.width)),Image.Resampling.LANCZOS);rgb=np.array(im,dtype=np.float32);h,w=rgb.shape[:2];y,x=np.mgrid[0:h,0:w];x=x/w;y=y/h
    # Match the layout of the default procedural scene. The whole composition
    # emerges from the stem, then light sweeps outward from each flower's throat.
    bg=np.zeros_like(rgb);g=np.exp(-(((x-.5)/.42)**2+((y-.44)/.45)**2)*2)
    for k,(lo,hi) in enumerate([(4,13),(5,7),(9,19)]):bg[:,:,k]=lo+(hi-lo)*g
    centers=[(.30,.33),(.68,.43),(.40,.66)];dist=np.stack([np.sqrt(((x-cx)*1.1)**2+(y-cy)**2) for cx,cy in centers]);nearest=dist.argmin(0);r=dist.min(0);rose=(rgb[:,:,0]>rgb[:,:,1]*1.25)&(rgb[:,:,0]>40);floral=(r<.23)&(rose|((rgb[:,:,0]>rgb[:,:,2]*1.18)&(rgb[:,:,0]>65)&(r<.11)))
    rank=np.where(floral,.28+nearest*.11+r*1.43,.08+(1-y)*.43);rank+=.018*np.sin(x*52+y*19);frames=[]
    for t in np.linspace(0,1,39):
        reveal=smooth(rank-.045,rank+.065,t);glow=np.exp(-((t-rank)/.035)**2)*reveal*.13;out=bg+(rgb-bg)*reveal[...,None]+glow[...,None]*np.array([170,105,180]);frames.append(Image.fromarray(np.clip(out,0,255).astype('uint8')))
    frames.extend([im]*2);dur=[75]*39+[850,850]
    # Cross-fade to black before restarting for a seamless loop.
    for alpha in np.linspace(1,0,9)[1:]:frames.append(Image.fromarray(np.clip(bg+(rgb-bg)*alpha,0,255).astype('uint8')));dur.append(75)
    if a.output.lower().endswith('.gif'):
        palette=im.quantize(colors=256,method=Image.Quantize.MEDIANCUT);frames=[f.quantize(palette=palette,dither=Image.Dither.ORDERED) for f in frames];frames[0].save(a.output,save_all=True,append_images=frames[1:],duration=dur,loop=0,optimize=True,disposal=1)
    else:frames[0].save(a.output,save_all=True,append_images=frames[1:],duration=dur,loop=0,quality=90,method=4)
    print(f'Saved {a.output}: {w} x {h}, {len(frames)} frames')
if __name__=='__main__':main()