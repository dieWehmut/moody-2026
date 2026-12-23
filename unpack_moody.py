"""Extract a completed official ZIP into a private NTFS directory, retaining the original."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile, is_zipfile
import zlib

STATS = {'small': (1103,1090,1097), 'large': (6600,6530,6581)}
FOLDERS = ('physiological_data','algorithmic_annotations','human_annotations')
# Leave room for other activity and for a pending Large download if Small finishes first.
RESERVE = 65_000_000_000
PATTERN = re.compile(r'(physiological_data|algorithmic_annotations|human_annotations)/(I0002|I0006|S0001)/[A-Za-z0-9_-]+\.edf', re.I)


def inventory(z):
    files = [i for i in z.infolist() if not i.is_dir()]
    names = {i.filename.lower() for i in files}
    if len(names) != len(files) or 'demographics.csv' not in names:
        raise ValueError('Ambiguous or missing ZIP entries')
    counts = tuple(sum(n.startswith(k+'/') for n in names) for k in FOLDERS)
    version = next((k for k,v in STATS.items() if counts == v), None)
    if version is None:
        raise ValueError(f'Unrecognized release counts {counts}')
    for i in files:
        if i.filename.lower() not in ('demographics.csv','icd_codes_ci.csv') and not PATTERN.fullmatch(i.filename):
            raise ValueError('Unexpected ZIP member')
        if i.file_size > 10_000_000_000 or i.flag_bits & 1:
            raise ValueError('Unexpected file size or encryption')
    return version, files


def extract_one(z, info, target):
    for parent in [target, *target.parents]:
        if parent.is_symlink() or parent.is_junction():
            raise ValueError('Unexpected link in destination')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        crc = 0
        with target.open('rb') as f:
            for block in iter(lambda: f.read(4<<20), b''):
                crc = zlib.crc32(block, crc)
        if target.stat().st_size != info.file_size or crc != info.CRC:
            raise ValueError('Existing file differs, no overwrite')
        return
    temp = target.with_suffix(target.suffix+'.moody-part')
    if temp.is_symlink() or temp.is_junction():
        raise ValueError('Unexpected partial link')
    if temp.is_file():
        # This reserved name belongs only to this extraction job.
        temp.unlink()
    with z.open(info) as src, temp.open('xb') as dst:
        shutil.copyfileobj(src, dst, length=4<<20)  # reads through EOF and verifies ZIP CRC
    if temp.stat().st_size != info.file_size:
        raise ValueError('Incomplete member')
    temp.rename(target)


def unpack(archive, root, on_record=None):
    if archive.suffix.lower() != '.zip' or not is_zipfile(archive):
        raise ValueError('Expected a completed ZIP')
    with ZipFile(archive) as z:
        v, files = inventory(z)
        meta = z.read('demographics.csv')
        if meta != (root/'caisr'/v/'demographics.csv').read_bytes():
            raise ValueError('Metadata mismatch')
        dest = root/'unpacked'/v
        dest.mkdir(parents=True, exist_ok=True)
        if dest.is_junction() or dest.is_symlink():
            raise ValueError('Unexpected extraction root')
        progress = root/('extract-'+v+'.json')
        key = hashlib.sha256(str([(i.filename,i.file_size,i.CRC) for i in files]).encode()).hexdigest()
        state = json.loads(progress.read_text()) if progress.is_file() else {}
        print(v, 'verified archive inventory',len(files),flush=True)
        if state and state['key'] != key:
            raise ValueError('Archive changed')
        start = state.get('done',0)
        for k,info in enumerate(files,1):
            target = dest/info.filename
            if k <= start and target.is_file() and target.stat().st_size == info.file_size:
                if on_record and info.filename.startswith('physiological_data/'):
                    on_record(target)
                continue
            if k % 10 == 1 or info.file_size > 5_000_000:
                pending = 0
                if v == 'small' and not any(f.stat().st_size == 774936324918 for f in root.glob('*.zip')):
                    pending = 774936324918
                if shutil.disk_usage(root).free < RESERVE + pending + info.file_size:
                    raise RuntimeError('Space reserve reached. Keep both archives and resume after allocating space.')
            extract_one(z,info,target)
            if on_record and info.filename.startswith('physiological_data/'):
                on_record(target)
            if k % 25 == 0 or k == len(files):
                tmp = progress.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(key=key,done=k,total=len(files),version=v)))
                tmp.replace(progress)
                print(v,k,'/',len(files),flush=True)
        print(v,'complete',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    unpack(args.archive, args.archive.resolve().parent)
