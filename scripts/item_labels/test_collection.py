"""Regression tests. Uses only the packaged assets plus optional local PNGs.
Usage: python test_collection.py [compact.png expanded.png bag.png flowers.png shop.png [plants.png]]
"""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from collection_view import Collection, Flowers, shop_areas
import recognizer as r

ROOT=Path(sys.executable).resolve().parents[1]
if not (ROOT/'resource/data/flower_ui.npz').is_file():
    ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'resource/data'
SHOTS=[]


class InventoryTests(unittest.TestCase):
    def test_stability_persistence_and_clear(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'inventory.json'
            memory=Collection(ROOT,path)
            frame=np.zeros((700,1280,3),np.uint8)
            entries=[(100,500,'台灯')]
            setattr(memory.counts,'build',lambda v,x,y: int(v[y+20,x+20,0]) or None)
            for i,n in enumerate([2,2,3,3,3,0,0,0]):
                frame[520,120,0]=n
                memory.observe(frame,'E',entries,now=i+1)
                if i<3:
                    self.assertFalse(memory.known)
            self.assertEqual(memory.known,{'台灯':3})
            memory.observe(frame,'E',[],now=20)
            saved=Collection(ROOT,path)
            self.assertEqual(saved.known,{'台灯':3})
            saved.clear()
            self.assertFalse(Collection(ROOT,path).known)

    def test_pixel_cache_tracks_content_and_stays_bounded(self):
        tracker=r.Tracker(None)
        rng=np.random.default_rng(135)
        frame=rng.integers(0,256,(700,1280,3),dtype=np.uint8)
        for step in (0,0,8,11,16,22):
            slots=[(69.5+87*x,366.5+87*y+step,r.BASE) for y in range(4) for x in range(14)]
            actual=tracker.fingerprints(frame,slots,'E')
            np.testing.assert_array_equal(actual,r.thumbnails(frame,slots,'E'))
            self.assertLessEqual(len(tracker.fingerprints_cache),112)
        frame[380:400,59:80]=0
        np.testing.assert_array_equal(tracker.fingerprints(frame,slots,'E'),r.thumbnails(frame,slots,'E'))
        tracker.reset()
        self.assertFalse(tracker.fingerprints_cache)

    def test_integer_fingerprints_match_interpolated_crops(self):
        rng=np.random.default_rng(12)
        frame=rng.integers(0,256,(700,1280,3),dtype=np.uint8)
        for mode,edge in [('S',58),('B',44)]:
            slots=[(float(x),409.,r.BASE) for x in range(120,1100,73)]
            expected=np.stack([cv2.resize(cv2.getRectSubPix(frame,(edge,edge),(x-.5,y-.5)),
                                  (12,12),interpolation=cv2.INTER_AREA) for x,y,_ in slots])
            expected[:,:3,:3]=0
            expected[:,9:,7:]=0
            expected[:,9:,:3]=0
            np.testing.assert_array_equal(expected.reshape(len(slots),-1),r.thumbnails(frame,slots,mode))

    def test_no_counts_from_moving_labels(self):
        memory=Collection(ROOT)
        frame=np.zeros((700,1280,3),np.uint8)
        setattr(memory.counts,'build',lambda *args: 4)
        for offset in range(10):
            memory.observe(frame,'S',[(190+offset,650,'小床')],now=offset+1)
        self.assertFalse(memory.known)

    def test_shop_positive_only(self):
        memory=Collection(ROOT,seed={'蓝色星球仪':2,'餐桌':0,'餐椅':-1})
        self.assertEqual(memory.known,{'蓝色星球仪':2})
        self.assertEqual(memory.shop(None),'-')
        for npc,offer,want in [('格连','蓝色星球仪','G|500,560,【已拥有：2】'),
                               ('格连','星球仪','G'),('其他','蓝色星球仪','G'),
                               ('格连','餐桌','G'),('格连','510','G')]:
            memory.shop_key=None
            replies=iter((npc,offer))
            setattr(memory.ocr,'read',lambda _: next(replies))
            blank=np.zeros((20,60,3),np.uint8)
            self.assertEqual(memory.shop((blank,blank,500,560)),want)

    def test_plant_only_palette(self):
        flowers=Flowers(DATA)
        self.assertEqual(len(flowers.colors),186)
        self.assertEqual(flowers.colors['粉月季花苞'],flowers.colors['粉月季株'])
        self.assertNotEqual(flowers.colors['红向日葵株'],flowers.colors['黄向日葵株'])
        for name in ['黄向日葵','青雏菊','双色雏菊盆栽','红向日葵墙纸']:
            self.assertNotIn(name,flowers.colors)


class ReplayTests(unittest.TestCase):
    def test_expanded_plants(self):
        if len(SHOTS)<6:
            self.skipTest("requires expanded plant screenshot")
        engine=r.Matcher(ROOT)
        frame=SHOTS[5]
        tracker=r.Tracker(engine)
        labels=tracker.track(frame,'E')
        names=[n for _,_,n in labels]
        self.assertEqual(len(labels),56)
        self.assertEqual(names[:15],(
            '银杏树 杉树 李树 禾夏花树苗 猴面包树 芒果树苗 芒果树 牛油果树苗 牛油果树 仙人掌 '
            '灌木丛 小龙舌兰丛 龙舌兰丛 沙漠玫瑰丛 南天竹丛').split())
        self.assertEqual(names[-14:],(
            '白冰凌花株 红向日葵花苞 黄向日葵花苞 绿向日葵花苞 紫帝王花花苞 白帝王花花苞 红帝王花花苞 '
            '橘朱顶红花苞 红朱顶红花苞 白朱顶红花苞 橙美人蕉花苞 紫大花马齿苋花苞 蓝百子莲花苞 紫百子莲花苞').split())
        self.assertTrue(all(abs(y-665)<=1 for _,y,_ in labels[-14:]))
        self.assertTrue(all(n in engine.flowers.colors for n in names[15:]))
        self.assertTrue(all(n not in engine.flowers.colors for n in names[:15]))
        counts=Collection(ROOT).counts
        self.assertEqual([counts.build(frame,x,y) for x,y,_ in labels],[
            10,5,14,1,8,2,51,2,2,8,8,3,83,4,8,2,7,8,1,3,3,19,26,30,10,29,15,7,
            4,8,14,10,12,22,4,68,45,10,13,4,4,4,36,14,11,31,13,7,16,7,6,5,1,5,3,1])
        other=tracker.track(SHOTS[1],'E')
        self.assertEqual(len(other),56)
        self.assertIn('暖黄台灯',[n for _,_,n in other])
        self.assertFalse(set(names).intersection(n for _,_,n in other))

    def test_inventory_then_shop(self):
        if not SHOTS:
            self.skipTest("requires five local screenshots")
        memory=Collection(ROOT)
        engine=r.Matcher(ROOT)
        tracker=r.Tracker(engine,memory)
        verified=[
            [2,1,1,1,1,1,1,5,9,2,1,1,1,1],
            [1,1,1,1,2,1,6,1,1,1,2,1,1,1,1,10,1,1,2,1,1,1,1,1,1,1,1,1,
             1,1,1,1,1,2,1,1,1,1,1,1,1,1,1,1,1,1,2,3,2,1,1,2,1,1,1,1],
            [1,1,1,1,1,1,1,1,1,3,2,4,2,2,1,1,2,1,8,11,7,7,83,98,73,99,1,1,1,1,1,3],
            [10,29,15,7,4,8,14,10,12,22,4,68,45,10]]
        for i,mode in enumerate('SEBS'):
            frame=SHOTS[i]
            self.assertEqual(tracker.handle(frame,'-'),mode)
            labels=tracker.track(frame,mode)
            self.assertEqual(len(labels),len(verified[i]))
            read=memory.counts.bag if mode=='B' else memory.counts.build
            self.assertEqual([read(frame,x,y) for x,y,_ in labels],verified[i])
            for j in range(4):
                memory.observe(frame,mode,labels,now=1+j)
            if i==3:
                self.assertEqual(sum('向日葵' in t for x,y,t in labels),3)
                self.assertEqual(memory.known.get('紫帝王花株'),68)
                self.assertTrue(all(t in engine.flowers.colors for x,y,t in labels))
        self.assertNotIn('蓝色星球仪',memory.known)
        areas=shop_areas(SHOTS[4])
        self.assertIsNotNone(areas)
        self.assertEqual(memory.shop(areas),'G')
        self.assertEqual(memory.offer,'蓝色星球仪')
        memory.known['蓝色星球仪']=2
        self.assertIn('【已拥有：2】',tracker.handle(SHOTS[4],'-'))
        self.assertEqual(tracker.handle(SHOTS[0],'G'),'-')


if __name__=='__main__':
    if len(sys.argv) in (6,7):
        SHOTS.extend(cv2.resize(cv2.imdecode(np.fromfile(p,np.uint8),1),(1280,720),
                                interpolation=cv2.INTER_AREA) for p in sys.argv[1:])
        del sys.argv[1:]
    unittest.main()
