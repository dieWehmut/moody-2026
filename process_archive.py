"""One job per completed archive. Run sequentially on the local data disk."""
from pathlib import Path
from zipfile import ZipFile
import sys
import json
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from unpack_moody import inventory, unpack

ROOT = Path(__file__).resolve().parent


def main(archive):
    import msvcrt
    archive = archive.resolve()
    if archive.suffix.lower() != '.zip':
        raise ValueError('Only completed ZIP files are supported')
    with ZipFile(archive) as z:
        version, files = inventory(z)
    work = ROOT/'work'
    work.mkdir(exist_ok=True)
    with (work/'archive.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        marker = work/(version+'.complete.json')
        if marker.exists():
            try:
                saved = json.loads(marker.read_text())
            except json.JSONDecodeError:
                saved = {}
            if (saved == dict(version=version,members=len(files),complete=True)
                    and all((work/'waveforms'/f'{version}_waveform_{key}.csv').is_file()
                            for key in ('scores','coverage'))):
                print('Already completed',version)
                return
        # Read each freshly CRC-checked file while it is still in the OS cache.
        from waveforms import cache_record
        cache = archive.parent/'caisr'/version/'waveform_cache_v2'
        cache.mkdir(exist_ok=True)
        pending = None
        available = {i.filename for i in files}
        def enqueue(psg):
            nonlocal pending
            site = psg.parent.name
            ann = psg.parents[2]/'algorithmic_annotations'/site/(psg.stem+'_caisr_annotations.edf')
            if not ann.exists() and ann.relative_to(psg.parents[2]).as_posix() in available:
                return  # Deferred to the post-extraction collection pass.
            if pending:
                pending.result()
            pending = pool.submit(cache_record, psg, ann, cache/(site+'_'+psg.stem+'.json'))
        with ThreadPoolExecutor(1) as pool:
            unpack(archive,archive.parent,enqueue)
            if pending:
                pending.result()
        subprocess.run([sys.executable,'-u',str(ROOT/'waveforms.py'),str(archive.parent),
                        version,'--out',str(work/'waveforms')],cwd=ROOT,check=True)
        temp = marker.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(version=version,members=len(files),complete=True)))
        temp.replace(marker)
        print('DONE',version,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    main(p.parse_args().archive)
