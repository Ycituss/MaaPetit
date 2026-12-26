"""Make a local recognition atlas, using the same BWIKI source as MaaPetit's flowers.
Only the development/build step makes HTTP requests. A game session is offline.
SPDX-License-Identifier: AGPL-3.0-only
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

import cv2
import numpy as np

TREES='银杏树 杉树 苹果树 李树 竹子 禾夏花树 塔法花树 猴面包树 龙血树 芒果树 牛油果树 仙人掌 迎客松'.split()
BUSHES='灌木丛 栀子花丛 杜鹃花丛 龙舌兰丛 沙漠玫瑰丛 鹤望兰丛 南天竹丛'.split()
NAMES=[name+suffix for name in TREES for suffix in ('','苗','幼苗')]
NAMES[NAMES.index('苹果树幼苗')]='苹果树树苗'
NAMES.extend([n for b in BUSHES for n in (b,'小'+b,('灌木苗' if b=='灌木丛' else b+'苗'))])
API='https://wiki.biligame.com/xbgd/api.php'


def get(url):
    host=urlsplit(url)
    if host.scheme!='https' or host.hostname not in ('wiki.biligame.com','patchwiki.biligame.com'):
        raise ValueError('Unexpected host')
    for attempt in range(3):
        try:
            with urlopen(url,timeout=12) as response:
                return response.read(3000000)
        except OSError:
            if attempt==2:
                raise
            time.sleep(1.5+attempt)


def locate(names):
    urls={}
    for start in range(0,len(names),30):
        query=urlencode(dict(action='query',format='json',prop='imageinfo',iiprop='url',
            titles='|'.join('File:'+n+'.png' for n in names[start:start+30])))
        pages=json.loads(get(API+'?'+query))['query']['pages']
        for page in pages.values():
            name=page['title'].split(':',1)[-1].removesuffix('.png')
            if name in names and page.get('imageinfo'):
                urls[name]=page['imageinfo'][0]['url']
    return urls


def build(cache,output):
    cache.mkdir(parents=True,exist_ok=True)
    index=cache/'sources.json'
    urls=json.loads(index.read_text('utf8')) if index.exists() else locate(NAMES)
    if index.exists() and set(NAMES)-urls.keys():
        urls.update(locate(sorted(set(NAMES)-urls.keys())))
    index.write_text(json.dumps(urls,ensure_ascii=False,indent=2),encoding='utf8')

    def tile(name):
        url=urls[name]
        f=cache/(hashlib.sha256(url.encode()).hexdigest()+'.png')
        if not f.exists():
            f.write_bytes(get(url))
        icon=cv2.imdecode(np.frombuffer(f.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
        if icon is None or icon.ndim!=3 or icon.shape[2]!=4:
            raise ValueError(name)
        return cv2.resize(icon,(48,48),interpolation=cv2.INTER_AREA)

    labels=[n for n in NAMES if n in urls]
    with ThreadPoolExecutor(max_workers=4) as workers:
        icons=np.stack(list(workers.map(tile,labels)))
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,names=np.asarray(labels),icons=icons)
    tmp.replace(output)
    print('Included',len(labels),'Missing',[n for n in NAMES if n not in urls])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    build(args.cache,args.output)
