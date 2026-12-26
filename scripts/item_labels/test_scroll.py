"""Offline regression. Supply the compact, expanded and bag PNGs in that order."""
import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import recognizer as r


def frames(src,mode,delta):
    view=src.copy()
    # Move only the list, leaving the fixed toolbar exactly where it was.
    if mode=='S':
        view[605:695,27:-35]=0
        if delta>=0:
            view[605:695,27+delta:-35]=src[605:695,27:-35-delta]
        else:
            view[605:695,27:-35+delta]=src[605:695,27-delta:-35]
    elif mode=='E':
        start=360 if r.plant_tab(view,mode) else 312
        view[start:699,:-28]=0
        if delta>=0:
            view[start+delta:699,:-28]=src[start:699-delta,:-28]
        else:
            view[start:699+delta,:-28]=src[start-delta:699,:-28]
    else:
        view[60:630,-425:-95]=r.PANEL
        if delta>=0:
            view[60+delta:630,-425:-95]=src[60:630-delta,-425:-95]
        else:
            view[60:630+delta,-425:-95]=src[60-delta:630,-425:-95]
    return view


def run(engine,src,mode,occlusion=False):
    src=cv2.resize(src,(1280,720),interpolation=cv2.INTER_AREA)
    tracker=r.Tracker(engine)
    expect=engine.recognize(src)[1]
    assert len(expect)=={'S':14,'E':56,'B':32}[mode], (mode,len(expect))
    assert tracker.handle(src,'-')==mode
    assert tracker.handle(src,mode).startswith(mode+'|')
    # The same item grid without its toolbar must not activate labels.
    neg=src.copy()
    anchor={'S':560,'E':270,'B':680}[mode]
    neg[anchor-61:anchor+18,-202:]=0
    assert tracker.handle(neg,mode)=='-' and tracker.handle(neg,'-')=='-'
    assert not tracker.names
    old=tracker.track(src,mode)
    nested=r.plant_tab(src,mode)
    times=[]
    total=hit=wrong=0
    path=[1,4,9,15,24,36,51,69,87,95,80,54,43,31,22,7,1,0]
    if occlusion:
        path+=[32,69,35,0,49,87,26,0]
    for delta in path+[-i for i in path]:
        current=frames(src,mode,delta)
        if occlusion:
            # Reproduce the preceding frame's coloured label over moving artwork.
            for x,y,name in old:
                cy=y-44
                tint=engine.flowers.colors.get(name,'2b2f2b')
                current[cy-7:cy+8,x-29:x+29]=list(bytes.fromhex(tint))[::-1]
                current[cy-4:cy+5:2,x-26:x+26]=220
        begin=time.perf_counter()
        found=tracker.handle(current,mode)
        times.append(1000*(time.perf_counter()-begin))
        answer=[(int(x),int(y),name[8:] if name.startswith('#') else name) for x,y,name in (s.split(',') for s in found.split('|')[1:])]
        old=answer
        for x,y,name in expect:
            x+=delta if mode=='S' else 0
            y+=delta if mode!='S' else 0
            inside={'S':69<=x<=1204,'E':(395 if nested else 354)<=y<=665,'B':96<=y<=607}
            if not inside[mode]:
                continue
            total+=1
            own=[n for a,b,n in answer if abs(x-a)<=3 and abs(y-b)<=3]
            if name in own:
                hit+=1
            elif own:
                wrong+=1
                print('Name mismatch',mode,delta,x,y,name,own)
        if not answer:
            print('Empty grid',mode,delta)
    if occlusion:
        mode+=' (overlay)'
    print('%s   matched=%s/%s   wrong=%s   median=%.2fms   p95=%.2fms   lookups=%s' %
          (mode,hit,total,wrong,np.median(times),np.percentile(times,95),tracker.misses))
    assert hit/total>(.99 if occlusion else .95) and not wrong


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('images',nargs=3)
    p.add_argument('--plants',help='expanded plant screen with trees and buds')
    args=p.parse_args()
    matcher=r.Matcher(Path(sys.executable).resolve().parents[1])
    for mode,image in zip('SEB',args.images):
        src=cv2.imdecode(np.fromfile(image,np.uint8),cv2.IMREAD_COLOR)
        run(matcher,src,mode)
        if mode=='E':
            run(matcher,src,mode,True)
    if args.plants:
        src=cv2.imdecode(np.fromfile(args.plants,np.uint8),cv2.IMREAD_COLOR)
        run(matcher,src,'E')
        run(matcher,src,'E',True)
