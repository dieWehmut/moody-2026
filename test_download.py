"""Offline tests for the range downloader. No study data or credentials needed."""
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import download_moody as dm


class TransferTest(unittest.TestCase):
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
