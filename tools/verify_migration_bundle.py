"""Verify the portable bundle and inspect its research archives without inference."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def inventory(root):
    # Only mutable runtime caches are excluded. Validation reports and existing
    # research are part of the immutable delivery manifest.
    return sorted(p for p in root.rglob('*') if p.is_file() and
        not p.relative_to(root).as_posix().startswith('_migration/cache/') and
        p.relative_to(root).as_posix() not in ['_migration/BUNDLE_MANIFEST.json','_migration/BUNDLE_MANIFEST.sha256'])


def seal(root):
    manifest=root/'_migration/BUNDLE_MANIFEST.json'
    if manifest.exists():raise FileExistsError('Delivery manifest already exists; do not silently reseal changed data')
    rows=[dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in inventory(root)]
    copied=json.JSONDecoder().decode((root/'_migration/SOURCE_COPY_MANIFEST.json').read_text(encoding='utf-8'))
    by_path={r['path']:r for r in rows}
    for original in copied['project_files']+copied['python_files']:
        current=by_path.get(original['bundle_relative'])
        if current is None or current['sha256']!=original['sha256'] or current['bytes']!=original['bytes']:
            raise ValueError('Original copied file changed before delivery: '+original['bundle_relative'])
    manifest.write_text(json.dumps(dict(schema_version=1,files=rows),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    manifest.with_suffix('.sha256').write_text(digest(manifest)+'\n',encoding='ascii')
    return dict(files=len(rows),bytes=sum(r['bytes'] for r in rows),manifest_sha256=digest(manifest))


def verify(root, data=False):
    manifest=root/'_migration/BUNDLE_MANIFEST.json'
    if digest(manifest)!=manifest.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Delivery manifest checksum mismatch')
    document=json.loads(manifest.read_text(encoding='utf-8'))
    missing=[];changed=[]
    for r in document['files']:
        p=(root/r['path']).resolve()
        if not p.is_relative_to(root):raise ValueError('Manifest path escaped bundle')
        if not p.is_file():missing.append(r['path'])
        elif p.stat().st_size!=r['bytes'] or digest(p)!=r['sha256']:changed.append(r['path'])
    if missing or changed:raise ValueError(json.dumps(dict(missing=missing,changed=changed),ensure_ascii=False))
    result=dict(files_verified=len(document['files']),missing=missing,changed=changed)
    if data:
        import numpy as np
        import soundfile as sf
        import scipy
        import h5py
        import tkinter as tk
        sys.path.insert(0,str(root))
        from tools.evaluate_context_zero import load_protocol,verify_capsule
        protocol_path=root/'analysis/20261208_context_zero_frozen/protocol.json'
        protocol=load_protocol(protocol_path);verify_capsule(protocol)
        if (protocol_path.parent/'first_evaluation.json').exists():
            result['zero_test_claim_exists']=True
        else:result['zero_test_claim_exists']=False
        recordings=[]
        for p in sorted((root/'recordings').glob('*/audio.wav')):
            info=sf.info(p);recordings.append(dict(session=p.parent.name,frames=info.frames,rate=info.samplerate,channels=info.channels))
        archives=[]
        for folder in ['analysis','models']:
            for p in sorted((root/folder).rglob('*.npz')):
                with np.load(p,allow_pickle=False) as z:
                    shapes={k:list(z[k].shape) for k in z.files}
                archives.append(dict(file=p.relative_to(root).as_posix(),arrays=shapes))
        json_count=0
        for folder in ['analysis','models','recordings','data']:
            for p in (root/folder).rglob('*.json'):
                json.loads(p.read_text(encoding='utf-8-sig'));json_count+=1
        hrtf=[]
        for p in sorted((root/'data/hrtf').glob('*.sofa')):
            with h5py.File(p,'r') as f:keys=list(f.keys())
            meta=json.loads(p.with_suffix('.source.json').read_text(encoding='utf-8'))
            assert digest(p)==meta['sha256'];hrtf.append(dict(file=p.name,datasets=keys))
        paths=[Path(p).resolve() for p in sys.path if p]
        outside=[str(p) for p in paths if not p.is_relative_to(root)]
        if outside:raise ValueError('Portable Python has outside sys.path entries: '+repr(outside))
        result.update(python=sys.version,base_prefix=sys.base_prefix,sys_path_outside_bundle=outside,
            numpy=np.__version__,scipy=scipy.__version__,tcl=tk.Tcl().eval('info patchlevel'),
            json_files_read=json_count,recordings=recordings,npz_archives=archives,hrtf=hrtf,frozen_zero_capsule_valid=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal',action='store_true');parser.add_argument('--data',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=seal(ROOT) if args.seal else verify(ROOT,args.data)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['recordings','npz_archives','hrtf']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
