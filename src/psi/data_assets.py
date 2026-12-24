"""Download and verify the fixed annotation and text assets of the image world model and the subtask predictor."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

NAME = 'psix-data-assets'
ROOT = Path(__file__).resolve().parents[2] / '.data' / NAME
URL = f'https://huggingface.co/datasets/USC-PSI-Lab/psix-data/resolve/main/predictor/{NAME}.zip'
SHA256 = 'f8b0055bd1ffa103f4af545f032199a607b996f67277c128b875023474884681'
MANIFEST_SHA256 = '3efa5c78da1e10e913dcad8e4d3a789464c1472c5402d2622b9cbe7d5916a57a'


def verify(root: Path) -> None:
    content = (root / 'manifest.json').read_bytes()
    if hashlib.sha256(content).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f'{root}: assets manifest checksum mismatch')
    manifest = json.loads(content)
    if manifest['version'] != 1:
        raise ValueError(f'{root}: unsupported assets version')
    for name, expected in manifest['files'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError(f'unsafe asset path: {name}')
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'{root / path}: checksum mismatch; use a fresh assets directory')


def ensure_assets(root: Path = ROOT, archive: Path | None = None) -> Path:
    root = root.expanduser().absolute()
    if root.exists():
        verify(root)
        return root
    root.parent.mkdir(parents=True, exist_ok=True)
    with root.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if root.exists():
            verify(root)
            return root
        with tempfile.TemporaryDirectory(prefix=f'.{NAME}-', dir=root.parent) as temporary:
            staging = Path(temporary)
            if archive is None:
                archive = staging / 'assets.zip'
                print(f'Downloading {NAME}', flush=True)
                with urlopen(URL, timeout=120) as response, archive.open('wb') as output:
                    shutil.copyfileobj(response, output)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
                raise ValueError('assets archive SHA256 mismatch')
            with zipfile.ZipFile(archive) as bundle:
                for name in bundle.namelist():
                    path = Path(name)
                    if path.is_absolute() or '..' in path.parts or path.parts[0] != NAME:
                        raise ValueError(f'unsafe archive member: {name}')
                bundle.extractall(staging)
            verify(staging / NAME)
            (staging / NAME).rename(root)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT)
    parser.add_argument('--archive', type=Path, help='use a previously downloaded zip without network access')
    args = parser.parse_args()
    print(ensure_assets(args.out, args.archive))
