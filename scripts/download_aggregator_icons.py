"""Resume a bounded, named BWIKI icon cache without adding binary Git assets."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://patchwiki.biligame.com/images/xbgd/'
MAX_BYTES = 2 * 1024 * 1024
PATH = re.compile(r'^[0-9a-f]/[0-9a-f]{2}/[A-Za-z0-9_-]+\.(?:png|webp|jpe?g)$')


def valid_image(data):
    return (data.startswith(b'\x89PNG\r\n\x1a\n') or data.startswith(b'\xff\xd8\xff')
            or len(data) >= 12 and data[:4] == b'RIFF' and data[8:12] == b'WEBP')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--delay-ms', type=int, default=20)
    parser.add_argument('--out', type=Path, default=ROOT / 'cache/aggregator/icons')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if not 1 <= args.workers <= 6 or args.delay_ms < 0 or args.limit is not None and args.limit < 1:
        parser.error('workers must be 1..6, delay nonnegative, limit positive')
    paths = json.loads((ROOT / 'client/src/data/aggregatorWikiIcons.json').read_text(encoding='utf-8'))
    args.out.mkdir(parents=True, exist_ok=True)
    throttle = threading.Lock()
    next_start = 0.0

    def download(entry):
        nonlocal next_start
        name, rel = entry
        if (not PATH.fullmatch(rel) or '..' in name or re.search(r'[\x00-\x1f\x7f/\\<>:"|?*]', name)
                or name.endswith(('.', ' ')) or name.split('.')[0].upper() in
                {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}):
            return 'failed', name, 'invalid name/path'
        target = args.out / f'{name}.{rel.rsplit(".", 1)[1]}'
        temp = target.with_suffix(f'.{threading.get_ident()}.tmp')
        try:
            if target.is_file() and 0 < target.stat().st_size <= MAX_BYTES:
                with target.open('rb') as existing:
                    if valid_image(existing.read(12)):
                        return 'skipped', name, ''
            with throttle:
                delay = max(0.0, next_start - time.monotonic())
                next_start = max(time.monotonic(), next_start) + args.delay_ms / 1000
            if delay:
                time.sleep(delay)
            request = urllib.request.Request(BASE + rel, headers={'User-Agent': 'Obsyc-IconCache/1.0'})
            with urllib.request.urlopen(request, timeout=25) as response:
                if response.geturl() != BASE + rel:
                    raise ValueError('unexpected redirect')
                data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES or not valid_image(data):
                raise ValueError('invalid or oversized image')
            temp.write_bytes(data)
            os.replace(temp, target)
            return 'downloaded', name, ''
        except Exception as error:
            temp.unlink(missing_ok=True)
            return 'failed', name, str(error)

    entries = list(paths.items())[:args.limit]
    counts = {'downloaded': 0, 'skipped': 0, 'failed': 0}
    failures = []
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result, name, reason in pool.map(download, entries):
            counts[result] += 1
            if result == 'failed':
                failures.append({'name': name, 'reason': reason})
            if sum(counts.values()) % 250 == 0:
                print(json.dumps(counts), flush=True)
    files = [p for p in args.out.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'}]
    print(json.dumps({**counts, 'selected': len(entries), 'localFiles': len(files),
                      'diskBytes': sum(p.stat().st_size for p in files),
                      'seconds': round(time.monotonic() - started, 2), 'failures': failures},
                     ensure_ascii=False), flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
