"""Resume Large across responding DNS addresses of the official HTTPS host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit
import urllib3
import download_moody as dm


class FastSource(dm.Source):
    def __init__(self):
        super().__init__('Large', True)
        self.ctx = ssl.create_default_context()
        self.host = 'storage.googleapis.com'
        self.nodes = []
        self.state = threading.local()
        self.counter = 0
        self.mu = threading.Lock()
        self.pause_until = 0.

    def connect(self, addr):
        return urllib3.HTTPSConnectionPool(
            addr,443,server_hostname=self.host,assert_hostname=self.host,
            ssl_context=self.ctx,timeout=urllib3.Timeout(connect=8,read=14), retries=False)

    def request(self, pool, a, b, link, stop):
        parsed = urlsplit(link)
        if parsed.hostname != self.host or parsed.scheme != 'https':
            raise ValueError('unexpected origin')
        headers = {'Host':self.host,'Accept-Encoding':'identity',
                   'Range':f'bytes={a}-{b}','If-Range':'"'+self.etag+'"'}
        r = pool.urlopen('GET', parsed.path+'?'+parsed.query,headers=headers,
                         preload_content=False,redirect=False)
        try:
            if r.status == 429:
                self.pause_until = time.monotonic()+60
            if r.status in (401,403,410):
                self.refresh(link)
            if (r.status != 206 or r.headers.get('Content-Range') != f'bytes {a}-{b}/{self.total}'
                    or r.headers.get('ETag','').strip('"') != self.etag
                    or r.headers.get('Content-Encoding','identity') != 'identity'):
                raise ValueError('unexpected range')
            body = bytearray()
            for buf in r.stream(65536):
                if self.stop.is_set() or (stop and stop.is_set()):
                    raise InterruptedError
                body.extend(buf)
                if len(body)>b-a+1:
                    raise ValueError('oversize range')
            if len(body)!=b-a+1:
                raise ValueError('truncated range')
            return body
        finally:
            r.close()
            r.release_conn()

    def probe(self, pair):
        i, ip = pair
        start = time.monotonic()
        try:
            with self.connect(ip) as pool:
                a = 250000000000+i*524288
                self.request(pool,a,a+524287,self.url,None)
            return (time.monotonic()-start,ip)
        except Exception:
            return (float('inf'),ip)

    def select(self):
        self.refresh(None)
        ips = sorted({x[4][0] for x in socket.getaddrinfo(
            self.host,443,socket.AF_INET,socket.SOCK_STREAM)})
        with ThreadPoolExecutor(12) as executor:
            results = sorted(executor.map(self.probe,enumerate(ips)))
        good = [ip for t,ip in results if t < 15]
        if not good:
            raise RuntimeError('No verified range sources')
        self.nodes = good[:4]+good[:8]
        dm.log('verified HTTPS endpoints',len(good),'fastest seconds',round(results[0][0],2))

    def block(self, start, end, superseded=None):
        for attempt in range(5):
            if self.stop.is_set() or (superseded and superseded.is_set()):
                raise InterruptedError
            self.stop.wait(max(0,self.pause_until-time.monotonic()))
            if getattr(self.state,'pool',None) is None:
                with self.mu:
                    ip=self.nodes[self.counter % len(self.nodes)]
                    self.counter+=1
                self.state.pool=self.connect(ip)
            t = time.monotonic()
            try:
                data = self.request(self.state.pool,start,end,self.url,superseded)
                if time.monotonic()-t>16:
                    self.state.pool.close()
                    self.state.pool=None
                return data
            except InterruptedError:
                raise
            except Exception:
                self.state.pool.close()
                self.state.pool=None
                self.stop.wait(min(3,.25*(2**attempt)))
        return super().block(start,end,superseded)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=36)
    args=parser.parse_args()
    src=FastSource()
    src.select()
    dm.BLOCK=1024**2
    dm.log('ready for lock')
    with (args.root/'.moody-transfer.lock').open('a+b') as lock:
        lock.seek(0)
        for _ in range(300):
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError('writer lock busy')
        dm.transfer(args.root,'Large',args.workers,hash_delay=60,rescue=4,source=src)
