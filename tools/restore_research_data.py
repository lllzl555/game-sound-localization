"""Restore the disclosed data snapshot without replacing Git or current code."""
from pathlib import Path, PurePosixPath
import argparse
import shutil
import tempfile
import zipfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parts',type=Path,required=True,help='Folder containing both downloaded .zip.00N files')
    parser.add_argument('--destination',type=Path,default=Path.cwd())
    args=parser.parse_args();destination=args.destination.resolve()
    parts=sorted(args.parts.glob('sound_dected_transfer_20261209.zip.[0-9][0-9][0-9]'))
    if len(parts)!=2 or [p.suffix for p in parts]!=['.001','.002']:
        raise ValueError('Download both .zip.001 and .zip.002 into the selected folder first')
    destination.mkdir(parents=True,exist_ok=True)
    allowed={'recordings','analysis','releases','test-results','logs'}
    with tempfile.TemporaryFile(suffix='.zip') as joined:
        for path in parts:
            with path.open('rb') as source:shutil.copyfileobj(source,joined)
        joined.seek(0)
        copied=0
        with zipfile.ZipFile(joined) as archive:
            for member in archive.infolist():
                path=PurePosixPath(member.filename)
                if member.is_dir() or len(path.parts)<2:continue
                relative=PurePosixPath(*path.parts[1:])
                if relative.parts[0] not in allowed and not (relative.parts[0]=='models' and relative.suffix=='.npz'):
                    continue
                target=(destination/str(relative)).resolve()
                if not target.is_relative_to(destination):raise ValueError('Unsafe archive path')
                if target.exists():
                    raise FileExistsError('Existing research file will not be overwritten: '+str(target))
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(member) as source,target.open('xb') as output:shutil.copyfileobj(source,output)
                copied+=1
    print(f'Restored {copied} research files to {destination}')


if __name__=='__main__':main()
