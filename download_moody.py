"""Download the official Small/Large archives on Windows, preserving resumable prefixes.

Install requests in the Python environment and run:
    python download_moody.py --root E:/moody/data
Only use a trusted .zip.part prefix of the pinned official version.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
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
BLOCK = 4*1024**2
LOCAL = threading.local()
LOG_LOCK = threading.Lock()


def log(*parts):
    with LOG_LOCK:
        print(time.strftime('%Y-%m-%d %H:%M:%S'), *parts, flush=True)


def check_range(r, start, end, total, etag):
    return (r.status_code == 206 and r.headers.get('Content-Range') ==
            f'bytes {start}-{end}/{total}' and r.headers.get('ETag','').strip('"') == etag
            and r.headers.get('Content-Encoding', 'identity') == 'identity')


class Source:
    def __init__(self, release, mixed=False):
        self.endpoint, self.total, self.etag = SOURCES[release]
        self.mixed = mixed
        self.lock = threading.Lock()
        self.url = None
        self.stop = threading.Event()

    def refresh(self, previous):
        with self.lock:
            if self.url == previous:
                with requests.Session() as api:
                    # Mixed mode starts with a direct connection to the public dataset.
                    api.trust_env = not self.mixed
                    try:
                        response = api.get(self.endpoint, stream=True, timeout=(10,20))
                    except requests.RequestException:
                        if not self.mixed:
                            raise
                        api.trust_env = True
                        response = api.get(self.endpoint, stream=True, timeout=(10,20))
                with response as r:
                    if not (r.status_code == 200 and urlsplit(r.url).scheme == 'https'
                            and urlsplit(r.url).hostname == 'storage.googleapis.com'
                            and r.headers.get('ETag','').strip('"') == self.etag
                            and int(r.headers.get('Content-Length',0)) == self.total):
                        raise ValueError('Unexpected metadata or unavailable dataset')
                    self.url = r.url
            return self.url

    def block(self, start, end, superseded=None):
        if not hasattr(LOCAL,'session'):
            LOCAL.session = requests.Session()
        if self.mixed and not hasattr(LOCAL,'direct'):
            LOCAL.direct = requests.Session()
            LOCAL.direct.trust_env = False
        direct_first = self.mixed and (threading.current_thread().name.startswith('rescue')
                                       or (start//BLOCK) % 3 != 0)
        chunks = []
        offset = start
        attempt = 0
        while not self.stop.is_set() and not (superseded and superseded.is_set()):
            status = 0
            try:
                link = self.url or self.refresh(None)
                headers = {'Range':f'bytes={offset}-{end}', 'If-Range':'"'+self.etag+'"',
                           'Accept-Encoding':'identity'}
                direct = self.mixed and (direct_first != bool(attempt % 2))
                session = LOCAL.direct if direct else LOCAL.session
                with session.get(link, stream=True, headers=headers,
                                 timeout=(10,12), allow_redirects=False) as r:
                    status = r.status_code
                    if check_range(r,offset,end,self.total,self.etag):
                        started = time.monotonic()
                        for buf in r.iter_content(64*1024):
                            if superseded and superseded.is_set():
                                raise InterruptedError
                            if offset+len(buf) > end+1:
                                chunks.clear()
                                offset = start
                                break
                            chunks.append(buf)
                            offset += len(buf)
                            if time.monotonic()-started > min(20+attempt*15,120):
                                break
                        if offset == end+1:
                            return b''.join(chunks)
                        if offset-start < 64*1024:
                            chunks.clear()
                            offset = start
                if status in (401,403,404,410):
                    self.refresh(link)
            except InterruptedError:
                raise
            except (requests.RequestException, ValueError, OSError):
                pass  # Never log signed URLs or authorization details.
            if offset == end+1:
                offset = start
                chunks.clear()
            attempt += 1
            if attempt in (1,3) or attempt % 10 == 0:
                log('retry',start,'status',status,'attempt',attempt)
            self.stop.wait(max(30 if status == 429 else 0, min(30, 2**min(5,attempt-1))))
        raise InterruptedError


def ordered(source, start, workers, rescue=0):
    # Let a spare connection retry the oldest unfinished block while subsequent
    # requests keep running. Only the main iterator can commit a winning buffer.
    with ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(max(1,rescue),thread_name_prefix='rescue') as spare:
        pending = deque()
        try:
            while start < source.total or pending:
                while start < source.total and len(pending) < workers*6:
                    end = min(source.total,start+BLOCK)-1
                    done = threading.Event()
                    first = pool.submit(source.block,start,end,done) if rescue else pool.submit(source.block,start,end)
                    pending.append((first,start,end,done))
                    start = end+1
                first,a,b,done = pending.popleft()
                if rescue and not first.done() and not wait([first],timeout=2).done:
                    retry = spare.submit(source.block,a,b,done)
                    winner = next(iter(wait([first,retry],return_when=FIRST_COMPLETED).done))
                    done.set()
                    retry.cancel()
                    first.cancel()
                else:
                    winner = first
                yield winner.result()
        finally:
            source.stop.set()
            for item,_,_,event in pending:
                event.set()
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


def catch_up(path, digest, start, limit, cancel, delay):
    """Hash a frozen, already flushed prefix while the writer appends past it."""
    if cancel.wait(delay):
        return start
    with path.open('rb') as inp:
        inp.seek(start)
        while start < limit and not cancel.is_set():
            data = inp.read(min(8<<20, limit-start))
            if not data:
                raise OSError('Short read in local prefix')
            digest.update(data)
            start += len(data)
    return start


def transfer(root, release, workers, hash_delay=0, rescue=0, mixed=False, source=None):
    src = source if source is not None else Source(release, mixed)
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
    cancel = threading.Event()
    with ThreadPoolExecutor(1) as hasher, part.open('ab') as out:
        if out.tell() != prefix:
            raise ValueError('Local file changed')
        t0 = last = time.monotonic()
        previous = prefix
        future = hasher.submit(catch_up,part,digest,0,prefix,cancel,
                               hash_delay if prefix < src.total else 0) if prefix else None
        try:
            for data in ordered(src,prefix,workers,rescue):
                if future is not None and future.done():
                    hashed = future.result()
                    out.flush()
                    if out.tell() - hashed <= BLOCK:
                        hashed = catch_up(part,digest,hashed,out.tell(),cancel,0)
                        future = None
                        log(release,'local MD5 caught up at',hashed)
                    else:
                        future = hasher.submit(catch_up,part,digest,hashed,out.tell(),cancel,0)
                if out.write(data) != len(data):
                    raise OSError('Partial local write')
                if future is None:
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
                         updated=time.time(), state='checking' if n==src.total else 'downloading')
                    previous,last = n,now
            out.flush()
            os.fsync(out.fileno())
            if future is not None:
                catch_up(part,digest,future.result(),out.tell(),cancel,0)
        finally:
            cancel.set()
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
    parser.add_argument('--rescue', type=int, choices=range(5), default=0)
    parser.add_argument('--mixed',action='store_true',help='Use both direct and environment-configured sessions for the public archive')
    parser.add_argument('--hash-delay', type=int, default=0,
                        help='Defer local prefix scan by this many seconds while the disk is busy')
    parser.add_argument('--release', choices=['Small','Large','both'],default='both')
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error('Select 1 to 24 workers')
    args.root.mkdir(exist_ok=True,parents=True)
    with (args.root/'.moody-transfer.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for v in SOURCES if args.release == 'both' else [args.release]:
            transfer(args.root,v,args.workers,args.hash_delay,args.rescue,args.mixed)
