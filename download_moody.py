"""Download the official Small/Large archives on Windows, preserving resumable prefixes.

Install requests in the Python environment and run:
    python download_moody.py --root E:/moody/data
Only use a trusted .zip.part prefix of the pinned official version.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from urllib.parse import urlsplit
import zipfile

import requests


HOST = 'https://www.kaggle.com/api/v1/datasets/download/physionet/physionetchallenge2026data'
SOURCES = {
    'Small': (HOST, 129818473924, 'ab890cbdb7e77e40ac204aafb63c29b8'),
    'Large': (HOST+'largeversion', 774936324918, '65a92556667b441eae01b8fda4938239'),
}
BLOCK = 12*1024**2
LOCAL = threading.local()


def log(*parts):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *parts, flush=True)


def check_range(r, start, end, total, etag):
    return (r.status_code == 206 and r.headers.get('Content-Range') ==
            f'bytes {start}-{end}/{total}' and r.headers.get('ETag','').strip('"') == etag
            and r.headers.get('Content-Encoding', 'identity') == 'identity')


class Source:
    def __init__(self, release):
        self.endpoint, self.total, self.etag = SOURCES[release]
        self.lock = threading.Lock()
        self.url = None
        self.stop = threading.Event()

    def refresh(self, previous):
        with self.lock:
            if self.url == previous:
                with requests.get(self.endpoint, stream=True, timeout=(15,30)) as r:
                    if not (r.status_code == 200 and urlsplit(r.url).scheme == 'https'
                            and urlsplit(r.url).hostname == 'storage.googleapis.com'
                            and r.headers.get('ETag','').strip('"') == self.etag
                            and int(r.headers.get('Content-Length',0)) == self.total):
                        raise ValueError('Unexpected metadata or unavailable dataset')
                    self.url = r.url
            return self.url

    def block(self, start, end):
        if not hasattr(LOCAL,'session'):
            LOCAL.session = requests.Session()
        headers = {'Range':f'bytes={start}-{end}', 'If-Range':'"'+self.etag+'"',
                   'Accept-Encoding':'identity'}
        attempt = 0
        while not self.stop.is_set():
            status = 0
            try:
                link = self.url or self.refresh(None)
                with LOCAL.session.get(link, stream=True, headers=headers,
                                       timeout=(10,40), allow_redirects=False) as r:
                    status = r.status_code
                    if check_range(r,start,end,self.total,self.etag):
                        data = r.content
                        if len(data) == end-start+1:
                            return data
                if status in (401,403,404,410):
                    self.refresh(link)
            except (requests.RequestException, ValueError, OSError):
                pass  # Never log signed URLs or authorization details.
            attempt += 1
            if attempt in (1,3) or attempt % 10 == 0:
                log('retry',start,'status',status,'attempt',attempt)
            self.stop.wait(max(30 if status == 429 else 0, min(90, 2**min(7,attempt))))
        raise InterruptedError


def ordered(source, start, workers):
    with ThreadPoolExecutor(workers) as pool:
        pending = deque()
        try:
            while start < source.total or pending:
                while start < source.total and len(pending) < workers*2:
                    end = min(source.total,start+BLOCK)-1
                    pending.append(pool.submit(source.block,start,end))
                    start = end+1
                yield pending.popleft().result()
        finally:
            source.stop.set()
            for item in pending:
                item.cancel()


def save(path, **state):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2), encoding='utf-8')
    for retry in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if retry == 9:
                raise
            time.sleep(.25)


def transfer(root, release, workers):
    src = Source(release)
    final = root/f'Moody2026-{release}.zip'
    part = final.with_suffix('.zip.part')
    report = root/f'Moody2026-{release}.status.json'
    if final.exists():
        if (final.stat().st_size == src.total and report.is_file() and
                json.loads(report.read_text()).get('verified_md5') == src.etag):
            log(release,'already complete')
            return
        raise FileExistsError('Will not overwrite an existing ZIP')
    if part.is_symlink() or part.is_junction():
        raise ValueError('Invalid destination')
    prefix = part.stat().st_size if part.exists() else 0
    if prefix > src.total:
        raise ValueError('Unexpected local size')
    if shutil.disk_usage(root).free < src.total-prefix+20_000_000_000:
        raise OSError('Insufficient free space')
    log(release,'resume at',prefix,'of',src.total,'workers',workers)
    digest = hashlib.md5(usedforsecurity=False)
    if prefix:
        with part.open('rb') as inp:
            # Check remote alignment before appending to any existing prefix.
            for pos in sorted({0,prefix//2,max(0,prefix-65536)}):
                inp.seek(pos)
                length = min(prefix-pos,65536)
                if inp.read(length) != src.block(pos,pos+length-1):
                    raise ValueError('Local prefix is not aligned with official file')
            inp.seek(0)
            check = hashlib.sha256()
            for buf in iter(lambda: inp.read(4<<20), b''):
                digest.update(buf)
                check.update(buf)
            log(release,'prefix verified locally',prefix,check.hexdigest())
    with part.open('ab') as out:
        if out.tell() != prefix:
            raise ValueError('Local file changed')
        t0 = last = time.monotonic()
        previous = prefix
        for data in ordered(src,prefix,workers):
            if out.write(data) != len(data):
                raise OSError('Partial local write')
            digest.update(data)
            now = time.monotonic()
            if now-last >= 10 or out.tell() == src.total:
                out.flush()
                n = out.tell()
                speed = (n-previous)/max(.001,now-last)/1e6
                avg = (n-prefix)/max(.001,now-t0)/1e6
                log(release,n,f'{n/src.total:.3%}',f'{speed:.2f} MB/s',f'avg {avg:.2f} MB/s')
                save(report, release=release, pid=os.getpid(), downloaded=n,
                     total=src.total, mb_per_s=round(speed,2), mean_mb_per_s=round(avg,2),
                     updated=time.time(), state='downloading')
                previous,last = n,now
        out.flush()
        os.fsync(out.fileno())
    if part.stat().st_size != src.total or digest.hexdigest() != src.etag:
        raise ValueError('Size or MD5 mismatch; retained .part for diagnosis')
    with zipfile.ZipFile(part) as z:
        if 'demographics.csv' not in z.namelist():
            raise ValueError('Unexpected archive contents')
    part.rename(final)
    save(report, release=release, downloaded=src.total, total=src.total,
         verified_md5=src.etag, updated=time.time(), state='complete')
    log(release,'size, MD5 and ZIP directory verified')


if __name__ == '__main__':
    import msvcrt
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--release', choices=['Small','Large','both'],default='both')
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error('Select 1 to 24 workers')
    args.root.mkdir(exist_ok=True,parents=True)
    with (args.root/'.moody-transfer.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for v in SOURCES if args.release == 'both' else [args.release]:
            transfer(args.root,v,args.workers)
