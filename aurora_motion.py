#!/usr/bin/env python3
"""Seamless optical shimmer for the procedural Aurora render."""
import argparse
import cv2
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',default='aurora.png');p.add_argument('--output',default='aurora.gif')
    p.add_argument('--width',type=int,default=680);p.add_argument('--frames',type=int,default=72);a=p.parse_args()
    if a.width<64 or a.frames<12:p.error('Invalid animation dimensions or frame count')
    im=Image.open(a.input).convert('RGB');im=im.resize((a.width,round(im.height*a.width/im.width)),Image.Resampling.LANCZOS)
    rgb=np.asarray(im,dtype=np.float32)/255;h,w=rgb.shape[:2];y,x=np.mgrid[:h,:w];x=x.astype(np.float32)/w;y=y.astype(np.float32)/h
    # Isolate cold luminous fiber pixels instead of animating plant pigments.
    r,g,b=rgb.transpose(2,0,1);fiber=np.clip((b-r*.65-g*.15-.12)*2.8,0,1)*np.clip((b-.20)*2.0,0,1)
    glow=cv2.GaussianBlur(fiber,(0,0),2.5);light=np.array([.50,.61,1.],np.float32)
    phi=19*x+24*y+1.8*np.sin(12*x-8*y);phi2=36*x-14*y+2*np.sin(9*y)
    frames=[];palette=im.quantize(colors=256,method=Image.Quantize.MEDIANCUT)
    for i in range(a.frames):
        t=2*np.pi*i/a.frames
        pulse=.5+.5*np.sin(phi-t*2);pulse2=(.5+.5*np.cos(phi2+t*3))**9
        factor=(.25*pulse+.75*pulse2-.13)*fiber
        bloom=(.12*pulse+.21*pulse2)*glow
        out=np.clip(rgb*(1+factor[...,None])+bloom[...,None]*light,0,1)
        frame=Image.fromarray(np.uint8(out*255+.5));frames.append(frame.quantize(palette=palette,dither=Image.Dither.ORDERED))
    frames[0].save(a.output,save_all=True,append_images=frames[1:],duration=70,loop=0,optimize=True,disposal=1)
    print(f'{a.output}: {w}x{h}, {len(frames)} generated frames, seamless optical shimmer')

if __name__=='__main__':main()
