"""Offline collection and flower recognition. SPDX-License-Identifier: AGPL-3.0-only
The swatches, bag glyphs and flower feature/digit methods are derived from
MaaPetit client/src/utils/flowerHybrid.ts, agent/next/l2/backpack.py and
agent/flower_vision.py. No game interaction or background scanning.
"""
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

# Only the atlas's two plant stages get swatches. Never infer them from
# colour words in a generic food, picked flower, planter or furniture name.
SWATCHES = {
    '紫罗兰': '8458c9',
    '堇紫': '5a3f9c',
    '奶桃': 'f7b6a8',
    '奶黄': 'f7e7a8',
    '嫣夜': '504282',
    '嫣紫': 'a855c9',
    '嫣红': 'd63e78',
    '宝蓝': '4c96e6',
    '寒霜': 'dceeff',
    '摇蓝': '4c96e6',
    '星什': '2f3d73',
    '星漫': '7aa7f5',
    '朝颜': 'a873ce',
    '浅粉': 'f49a96',
    '浅紫': 'd9c2ee',
    '浅蓝': '88c9f9',
    '淡粉': 'f8bdd0',
    '淡蓝': '88c9f9',
    '灿黄': 'f4b728',
    '炽橙': 'f27830',
    '炽金': 'e89d22',
    '炽霞': 'e86652',
    '玉金': 'b4c964',
    '瑰茶': 'a84d3a',
    '紫霞': 'a478c4',
    '绮霞': 'e86652',
    '绯粉': 'e35d8a',
    '蓝白': '7cb5f2',
    '雀黄': 'f7df65',
    '雾绒': '2b2633',
    '霞粉': 'f07fa4',
    '青夏': '9ad85c',
    '香槟': 'ead2a8',
    '鹅黄': 'f4e684',
    '黑绒': '2b2633',
    '橘': 'ee8833',
    '橙': 'ee8833',
    '白': 'f4f6f9',
    '粉': 'f398b8',
    '紫': '8458c9',
    '红': 'dc4545',
    '绿': '4aa865',
    '蓝': '4b8be8',
    '青': '3cb8a8',
    '黄': 'f5d24e',
}
GLYPHS = {
    "0": "ccccccccdcc988acceda31129dfc505505cfa13ab22bf905bc30ae805bc40ae914bb31afb317704cfd811119efdc9669dffdeeeeefffeffffffff",
    "1": "ccccddcccccca9cdcdc85239ddab52019dd9ca9319dcaddb419dc9cdb419dc9cdb419dcccdb419ddacdb529ddacdc99bddccdddddddeccccccdef",
    "2": "789bcccccaa878bcdda63215bdba767318dacbcc717dcdddb628ddcdb725cdddb625adddb50269bdd9201337cdb88888adddddddddeeccccccdef",
    "3": "accccccccccbaabddcc73225addb655307dccbcc716dbddb733addcca4139deddcb824cfc9ab813bea423216dfc85457cefddccddeffcccefffff",
    "4": "bbcdccddcbccca9cddccc922bddcca401adddb6332bddc93752bdda448529de7124204ae9655315becccc63aefdddda9cefccddddeffcccefffff",
    "5": "78abbbbaaaa88889bcc810115bcc803779ddc80489bddc812216cddb898219ecccdc508ec979711aec721106cfcb9779cefcddddefffcccefffff",
    "6": "b7788abaaa8bba9bcc8a95349ceba3368bdfc616abdefb325449dfa214404cfa229a21beb428922bfc822216dfcc9667cefbddddefffcefffffff",
    "7": "dddddcddddaaaaaacec633324bec877404cfddcd717dfdcdc32befccd915dffcdc529effcda24cfffdd617dfffdd97cefffdeedeffffeffffffff",
    "8": "cccccccccdc9768cdcc910106ceb506602bec615714cfca20107dfb624524bfb22ac518eb3067208ec711105cfdca879dffcceeeffffcefffffff",
    "9": "ccccccccdccb9abdddc93114adeb305405cea12aa22aea217600aec601201aedc97614cfdcb9418efc94216cffda669cfffddddeffffeffffffff",
}
GLYPH = [np.array([int(v,16) for v in t],np.float32).reshape(13,9) for t in GLYPHS.values()]
BASE = np.array([75,83,90],np.float32)


def _features(crops):
    f = crops[:,3:26,4:28].astype(np.float32) - BASE
    f += 1.2*(f-f.mean(axis=-1,keepdims=True))
    return f.reshape(len(f),-1)


class Flowers:
    def __init__(self,data):
        with np.load(data/'flower_inventory.npz',allow_pickle=False) as atlas:
            self.names=[]
            self.colors={}
            for name in atlas['names'].tolist():
                color=next((v for prefix,v in SWATCHES.items() if name.startswith(prefix)),None)
                for stage in (('苞' if name.endswith('冰凌花') else '花苞'),'株'):
                    self.names.append(name+stage)
                    if color:
                        self.colors[name+stage]=color
            self.tiles=atlas['icons']
            f=_features(self.tiles)
            self.bank=f.T.copy()
            self.energy=np.square(f).sum(1)

    def load_plants(self,pack):
        # Keep the full-resolution flower atlas for conservative retries.
        # The small bank checks nine alignments for all new cells in one pass.
        names=list(self.names)
        tiles=list(self.tiles)
        if pack.is_file():
            with np.load(pack,allow_pickle=False) as plants:
                tree=plants['icons'].astype(np.float32)
                alpha=tree[:,:,:,3:]/255
                blended=tree[:,:,:,:3]*alpha+BASE*(1-alpha)
                tiles.extend(blended.astype(np.uint8))
                names.extend(plants['names'].tolist())
        self.plant_names=names
        yy,xx=np.mgrid[:24,:24]
        keep=(yy>=3)&(yy<20)&(xx>=3)&(xx<21)
        y,x=np.where(keep)
        self.offsets=np.array([((y+j)*26+x+i) for j in range(3) for i in range(3)])
        refs=np.stack([cv2.resize(t,(24,24),interpolation=cv2.INTER_AREA)[keep] for t in tiles])
        bank=self.colored(refs)
        self.pictures=bank.T.copy()
        self.norm=np.square(bank).sum(1)

    @staticmethod
    def colored(samples):
        b,g,r=cv2.split(samples.astype(np.float32)-BASE)
        mid=(b+g+r)*.4
        return cv2.merge((b*2.2-mid,g*2.2-mid,r*2.2-mid)).reshape(len(samples),-1)

    def plants(self,view,slots,build):
        if not slots:
            return {}
        side=75 if build else 60
        small=np.empty((len(slots),26,26,3),np.uint8)
        for i,(x,y,bg) in enumerate(slots):
            patch=cv2.getRectSubPix(view,(side,side),(x-.5,y-.5))
            if not build or abs(int(bg[0])-75)>8:
                tint=bg.astype(float)
                patch[cv2.inRange(patch,tint-14,tint+14)!=0]=BASE
            cv2.resize(patch,(26,26),dst=small[i],interpolation=cv2.INTER_AREA)
        patches=small.reshape(len(slots),-1,3)[:,self.offsets].reshape(len(slots)*9,-1,3)
        f=self.colored(patches)
        scores=2*(f@self.pictures)/(np.square(f).sum(1)[:,None]+self.norm)
        scores=scores.reshape(len(slots),9,-1).max(1)
        top=np.argpartition(-scores,1,axis=1)[:,:2]
        result={}
        for i,(a,b) in enumerate(top):
            value=scores[i,a]
            if value>=.87 and value-scores[i,b]>.014:
                result[i]=self.plant_names[a],value
            elif value>=.74 and a<len(self.names):
                flower=self.identify(view,*slots[i],build)
                if flower:
                    result[i]=flower,.9
        return result

    def identify(self,view,x,y,bg,build):
        # Test the full coloured flower silhouette. Ignore lower-right counts.
        side=69 if build else 55
        tile=cv2.getRectSubPix(view,(side+10,side+10),(x-.5,y-.5))
        if not build or not np.array_equal(bg,BASE):
            # Only strip the flat slot background. Leave actual petals untouched.
            tile[np.max(np.abs(tile.astype(np.float32)-bg),axis=2)<14]=BASE
        step=2 if build else 1
        crops=[cv2.resize(tile[j:j+side,i:i+side],(32,32),interpolation=cv2.INTER_AREA)
               for j in range(1,10,step) for i in range(1,10,step)]
        f=_features(np.stack(crops))
        scores=(2*(f@self.bank)/(np.square(f).sum(1)[:,None]+self.energy)).max(0)
        a,b=np.argsort(-scores)[:2]
        if scores[a]>=.89 and scores[a]-scores[b]>=.012:
            return self.names[a]
        return None


def _mask(image,low,high):
    return cv2.inRange(image,np.array(low,np.uint8),np.array(high,np.uint8))


def _boxes(mask):
    return sorted((tuple(cv2.boundingRect(c)) for c in cv2.findContours(
        mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]),key=lambda rect:rect[0])


class Quantities:
    def __init__(self,data,ocr):
        self.ocr=ocr
        with np.load(data/'flower_ui.npz',allow_pickle=False) as ui:
            self.digits=ui['digits'].astype(np.int16)
            self.codes=ui['labels']

    def build(self,view,x,y):
        roi=view[y+15:y+33,x-6:x+33]
        mask=_mask(roi,(126,143,149),(186,206,215))
        boxes=[b for b in _boxes(mask) if 9<=b[3]<=15 and b[1]>=1]
        if not boxes or not 26<=boxes[-1][0]+boxes[-1][2]/2<=32:
            return None
        # Read the contiguous, right-aligned glyphs. A light trunk or pot
        # can otherwise be mistaken for a preceding digit.
        first=len(boxes)-1
        while first>0:
            left,top,w,h=boxes[first-1]
            if not (8<=boxes[first][0]-left<=12 and abs(boxes[-1][1]-top)<=1):
                break
            first-=1
        value=0
        for left,top,w,h in boxes[first:]:
            digit=cv2.resize(roi[top:top+h,left:left+w,1],(8,12),interpolation=cv2.INTER_AREA)
            errors=np.abs(self.digits-digit).mean(axis=(1,2))
            best=errors.argmin()
            code=int(self.codes[best])
            if errors[best]>28 or errors[self.codes!=code].min()-errors[best]<2:
                return None
            value=value*10+code
        return value or None

    def bag(self,view,x,y):
        # Only dark digits surrounded by a pale stroke qualify. A stack of one
        # has no glyph in the bag. If there is an ambiguous mark, skip it.
        roi=view[y+7:y+27,x+7:x+30]
        mask=_mask(roi,(33,45,60),(106,120,140))
        parts=_boxes(mask)
        parts=[(l,t,w,h) for l,t,w,h in parts if l>=2 and 2<=t<=9 and 3<=w<=8 and 7<=h<=11]
        gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY).astype(np.float32)
        if not parts or parts[-1][0]<8:
            if max(cv2.matchTemplate(gray,g,cv2.TM_CCOEFF_NORMED).max() for g in GLYPH)<.68:
                return 1
            return None
        l,t,w,h=parts[-1]
        if not 11<=l+w/2<=18:
            return None
        pair=len(parts)>=2 and 6<=l-parts[-2][0]<=10 and abs(t-parts[-2][1])<=1
        if pair:
            l0,t0,w0,h0=parts[-2]
            if l0+w0/2>10 or l+w/2<13:
                return None
        else:
            l0=l
        if t+h>=19 or (gray[t+h:t+h+2,l0:l+w]>175).mean()<.45:
            return None
        if all(ww<=4 for _,_,ww,_ in parts[-2:]) and pair:
            return 11
        patch=roi[t-2:t+h+2,max(0,l0-2):l+w+2]
        text=self.ocr.read(patch)
        if text.isdecimal() and len(text)==(2 if pair else 1) and not text.startswith('0'):
            return int(text)
        return None


class LocalOCR:
    """Single-line, on-demand CPU OCR, using only MaaPetit's existing recognition model."""
    def __init__(self,root):
        self.root=root
        self.net=None
        self.failed=False

    def read(self,patch):
        if self.failed or not patch.size:
            return ''
        try:
            if self.net is None:
                os.environ['MAAPETIT_ORT_DML']='0'
                from maapetit.agent.ort_ctypes import create_ort_session
                folder=self.root/'resource/model/ocr'
                self.keys=['']+(folder/'keys.txt').read_text('utf8').splitlines()+[' ']
                self.net=create_ort_session((folder/'rec.onnx').read_bytes(),
                    dll_path=self.root/'maafw/onnxruntime_maa.dll',intra_op_threads=2)
                if self.net is None:
                    self.failed=True
                    return ''
            width=max(24,round(48*patch.shape[1]/patch.shape[0]))
            image=cv2.resize(patch,(width,48),interpolation=cv2.INTER_CUBIC)
            data=np.ascontiguousarray((image.astype(np.float32)/127.5-1).transpose(2,0,1)[None])
            scores=self.net.run(data,record=False)[0]
            if scores.shape[1]!=len(self.keys):
                return ''
            ids=scores.argmax(1)
            chars=[]
            for i,k in enumerate(ids):
                if k and (not i or k!=ids[i-1]):
                    if scores[i,k]<.93:
                        return ''
                    chars.append(self.keys[k])
            return ''.join(chars).strip()
        except (ImportError,OSError,RuntimeError,ValueError):
            self.failed=True
            return ''


def shop_areas(view):
    # Geometry relative to the centre of the purchase dialogue, normalized
    # to a height of 720. Inspect an NPC badge, a name and a separate price.
    c=view.shape[1]//2
    badge=view[489:522,c-280:c-195]
    if cv2.countNonZero(_mask(badge,(99,164,199),(161,220,248)))<1470:
        return None
    paper=view[570:649,c-264:c+233]
    if cv2.countNonZero(_mask(paper,(190,215,216),(236,253,255)))<paper.shape[0]*paper.shape[1]*.60:
        return None
    cyan=_mask(paper,(159,146,40),(214,205,126))
    x,y,w,h=cv2.boundingRect(cyan[:36])
    if w<24 or h<13 or h>28 or x+w>490 or cv2.countNonZero(cyan[38:76,:220])<48:
        return None
    left=c-264+x
    top=570+y
    return (view[493:520,c-263:c-213],view[top-3:top+h+3,left-3:left+w+3],left+w//2,top-18)


class Collection:
    """Last confirmed positive observations. A scan is never a complete inventory."""
    def __init__(self,root,filename=None,seed=None):
        self.path=filename
        self.ocr=LocalOCR(root)
        self.counts=Quantities(root/'resource/data',self.ocr)
        self.known={}
        self.shop_key=None
        self.offer=''
        self.unsaved=False
        self.reset()
        if filename and filename.is_file():
            try:
                doc=json.loads(filename.read_text('utf8'))
                if isinstance(doc,dict) and doc.get('version')==1:
                    seed=doc.get('items')
            except (OSError,ValueError):
                self.unsaved=True
        if isinstance(seed,dict):
            self.known={n:q for n,q in seed.items() if isinstance(n,str) and type(q) is int and 0<q<10000}

    def reset(self):
        self.previous={}
        self.previous_layout=None
        self.sample_time=0
        self.last_patch={}

    def save(self):
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            temp=self.path.with_suffix('.tmp')
            temp.write_text(json.dumps(dict(version=1,items=self.known),ensure_ascii=False,
                                       sort_keys=True),encoding='utf8')
            os.replace(temp,self.path)
            self.unsaved=False
        except OSError:
            self.unsaved=True

    def clear(self):
        self.reset()
        self.known.clear()
        self.save()

    def observe(self,view,mode,labels,now=None):
        # No number recognition while scrolling. Verify two independent
        # stationary views before updating a count. Never add across frames.
        if mode not in ('B','S','E') or not labels:
            self.reset()
            return
        layout=(mode,tuple(labels))
        if layout!=self.previous_layout:
            self.reset()
            self.previous_layout=layout
            return
        now=time.monotonic() if now is None else now
        if now-self.sample_time<.13:
            return
        self.sample_time=now
        read=self.counts.bag if mode=='B' else self.counts.build
        seen={}
        for x,y,name in labels:
            key=(x,y,name)
            crop=view[y+7:y+33,x-6:x+33]
            cached=self.last_patch.get(key)
            if cached is not None and np.array_equal(cached[0],crop) and cached[2]>=2:
                qty=cached[1]
            else:
                qty=read(view,x,y)
                self.last_patch[key]=(crop.copy(),qty,1 if not cached or qty!=cached[1] else cached[2]+1)
            if qty:
                # Only stacks in the same frame may contribute to a sum.
                seen[name]=seen.get(name,0)+qty
        changed={n:q for n,q in seen.items() if q==self.previous.get(n) and self.known.get(n)!=q}
        self.previous=seen
        if changed:
            self.known.update(changed)
            self.save()

    def shop(self,areas):
        if areas is None or not self.known:
            return '-'
        npc,title,x,y=areas
        key=(npc.tobytes(),title.tobytes())
        if key!=self.shop_key:
            self.shop_key=key
            self.offer=self.ocr.read(title) if self.ocr.read(npc)=='格连' else ''
        count=self.known.get(self.offer)
        if count and self.offer:
            return f'G|{x},{y},【已拥有：{count}】'
        return 'G'
