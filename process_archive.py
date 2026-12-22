"""One job per completed archive. Run sequentially on the local data disk."""
from pathlib import Path
from zipfile import ZipFile
import sys
import json
import argparse
import subprocess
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
            print('Already completed',version)
            return
        unpack(archive,archive.parent)
        subprocess.run([sys.executable,'-u',str(ROOT/'waveforms.py'),str(archive.parent),
                        version,'--out',str(work/'waveforms')],cwd=ROOT,check=True)
        marker.write_text(json.dumps(dict(version=version,members=len(files),complete=True)))
        print('DONE',version,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    main(p.parse_args().archive)
