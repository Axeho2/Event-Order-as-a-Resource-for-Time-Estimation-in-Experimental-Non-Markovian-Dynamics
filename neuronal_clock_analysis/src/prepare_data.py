#!/usr/bin/env python3
"""Extract the uploaded Dryad archive into the analysis raw/ directory."""
import argparse
import io
from pathlib import Path
import zipfile

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive',type=Path)
parser.add_argument('--destination',type=Path,default=Path(__file__).resolve().parents[1]/'raw')
args=parser.parse_args()
with zipfile.ZipFile(args.archive) as outer:
    for name in ('SPONT_recordings.zip','BIC_recordings.zip','APV_recordings.zip'):
        with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
            for member in inner.infolist():
                path=Path(member.filename)
                if member.is_dir() or member.filename.startswith('__MACOSX/'):
                    continue
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError('Unsafe archive member')
                target=args.destination/name[:-4]/path
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(inner.read(member))
        print(name)

