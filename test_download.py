"""Offline tests for the range downloader. No study data or credentials needed."""
import hashlib
import io
import threading
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import download_moody as dm


class TransferTest(unittest.TestCase):
    def test_fast_range(self):
        from fast_large import FastSource
        from unittest.mock import Mock
        src = FastSource()
        src.total, src.etag = 10, 'v'
        url='https://storage.googleapis.com/example'
        pool=Mock()
        r=pool.urlopen.return_value
        r.status=206
        r.headers={'Content-Range':'bytes 2-5/10','ETag':'"v"'}
        r.stream.return_value=[b'ab',b'cd']
        self.assertEqual(src.request(pool,2,5,url,None),b'abcd')
        self.assertEqual(pool.urlopen.call_args.kwargs['headers']['Host'],src.host)
        self.assertEqual(pool.urlopen.call_args.kwargs['headers']['Range'],'bytes=2-5')
        r.stream.return_value=[b'ab']
        with self.assertRaises(ValueError):
            src.request(pool,2,5,url,None)
        r.headers['ETag']='changed'
        with self.assertRaises(ValueError):
            src.request(pool,2,5,url,None)
        with self.assertRaises(ValueError):
            src.request(pool,2,5,'https://example.org/example',None)

    def test_mixed_resume_inside_range(self):
        import requests
        def response(first, data):
            r = requests.Response()
            r.status_code = 206
            r.headers.update({'Content-Range':f'bytes {first}-65537/65538','ETag':'"v"'})
            r._content=data
            r._content_consumed=True
            return r
        src=dm.Source('Large',mixed=True)
        src.total,src.url,src.etag=65538,'local','v'
        with patch.object(dm,'LOCAL') as local, patch.object(src.stop,'wait'), patch.object(dm,'log'):
            local.session.get.return_value=response(0,b'a'*65536)
            local.direct.get.return_value=response(65536,b'xy')
            self.assertEqual(src.block(0,65537),b'a'*65536+b'xy')
            self.assertEqual(local.direct.get.call_args.kwargs['headers']['Range'],'bytes=65536-65537')

    def test_hedged_head_block_commits_once(self):
        calls = []
        def block(a,b,event):
            calls.append(a)
            if a == 0 and calls.count(0) == 1:
                event.wait(5)
                raise InterruptedError
            return bytes(range(a,b+1))
        src = SimpleNamespace(total=25,block=block,stop=threading.Event())
        with patch.object(dm,'BLOCK',4):
            self.assertEqual(b''.join(dm.ordered(src,0,2,1)),bytes(range(25)))
        self.assertEqual(calls.count(0),2)

    def test_hash_only_flushed_prefix(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'partial'
            p.write_bytes(b'abcdef')
            digest = hashlib.md5(usedforsecurity=False)
            n = dm.catch_up(p,digest,0,3,threading.Event(),0)
            self.assertEqual(n,3)
            self.assertEqual(digest.digest(),hashlib.md5(b'abc',usedforsecurity=False).digest())
            dm.catch_up(p,digest,n,6,threading.Event(),0)
            self.assertEqual(digest.digest(),hashlib.md5(b'abcdef',usedforsecurity=False).digest())
    def test_bounds_and_version(self):
        r = SimpleNamespace(status_code=206, headers={'Content-Range': 'bytes 3-4/8', 'ETag': '"abc"'})
        self.assertTrue(dm.check_range(r, 3, 4, 8, 'abc'))
        self.assertFalse(dm.check_range(r, 3, 5, 8, 'abc'))
        self.assertFalse(dm.check_range(r, 3, 4, 8, 'changed'))
        r.status_code = 200
        self.assertFalse(dm.check_range(r, 3, 4, 8, 'abc'))

    def test_refresh_and_retry(self):
        import requests
        def response(status, data):
            r = requests.Response()
            r.status_code = status
            r.headers.update({'Content-Range':'bytes 0-2/3','ETag':'"version"'})
            r._content = data
            r._content_consumed = True
            return r
        src = dm.Source('Small')
        src.url, src.total, src.etag = 'expired', 3, 'version'
        with patch.object(dm, 'LOCAL') as local, patch.object(src.stop, 'wait'), \
                patch.object(src, 'refresh', side_effect=lambda old: setattr(src,'url','fresh')), \
                patch.object(dm,'log'):
            local.session.get.side_effect = [response(403,b''), response(206,b'xy'), response(206,b'xyz')]
            self.assertEqual(src.block(0,2),b'xyz')
            self.assertEqual(local.session.get.call_args.args[0],'fresh')

    def test_resume_and_completion(self):
        payload = io.BytesIO()
        with ZipFile(payload,'w') as z:
            z.writestr('demographics.csv', b'example')
        blob = payload.getvalue()
        md5 = hashlib.md5(blob,usedforsecurity=False).hexdigest()
        with TemporaryDirectory() as tmp, patch.dict(dm.SOURCES, {'Test': ('fake',len(blob),md5)}), \
                patch.object(dm,'BLOCK',11), patch.object(dm,'log'), \
                patch.object(dm.shutil,'disk_usage',return_value=SimpleNamespace(free=10**12)), \
                patch.object(dm.Source,'block',lambda self,i,j:blob[i:j+1]):
            root = Path(tmp)
            partial = root/'Moody2026-Test.zip.part'
            partial.write_bytes(b'BAD')
            with self.assertRaises(ValueError):
                dm.transfer(root,'Test',3)
            self.assertEqual(partial.read_bytes(),b'BAD')
            partial.write_bytes(blob[:19])
            dm.transfer(root,'Test',3)
            self.assertFalse(partial.exists())
            self.assertEqual((root/'Moody2026-Test.zip').read_bytes(),blob)
            self.assertEqual(json.loads((root/'Moody2026-Test.status.json').read_text())['verified_md5'],md5)
            dm.transfer(root,'Test',3)


if __name__ == '__main__':
    unittest.main()
