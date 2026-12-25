"""Download only frozen source UIDs. Called by prepare_human_data.py --download."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


def download(source: str, uids: list[str], raw: Path, egoverse_python: str | None) -> None:
    raw = raw.resolve()
    if any(Path(uid).is_absolute() or '..' in Path(uid).parts for uid in uids):
        raise ValueError('unsafe source UID')
    raw.mkdir(parents=True, exist_ok=True)
    if source == 'egodex':
        from remotezip import RemoteZip
        by_archive = defaultdict(list)
        for uid in uids:
            for suffix in ('.hdf5', '.mp4'):
                if not (raw / (uid + suffix)).is_file():
                    by_archive[uid.split('/')[0]].append(uid + suffix)
        for part, names in by_archive.items():
            # A pre-downloaded ZIP is much faster for the full dataset. HTTP ranges allow real
            # samples without downloading a 300 GB archive first; ZipExtFile checks each member CRC.
            local = raw / f'{part}.zip'
            archive = zipfile.ZipFile(local) if local.exists() else RemoteZip(
                f'https://ml-site.cdn-apple.com/datasets/egodex/{part}.zip', timeout=120)
            with archive:
                for name in names:
                    target = raw / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as src, target.with_suffix(target.suffix + '.partial').open('wb') as dst:
                        shutil.copyfileobj(src, dst)
                    target.with_suffix(target.suffix + '.partial').replace(target)
                    print(f'Downloaded {name}', flush=True)
        return
    missing = [uid.removeprefix('egoverse/') for uid in uids
               if not (raw / uid.removeprefix('egoverse/') / 'zarr.json').is_file()
               and not (raw / (uid.removeprefix('egoverse/') + '.zarr') / 'zarr.json').is_file()]
    if not missing:
        return
    if not egoverse_python:
        raise ValueError('EgoVerse download needs --egoverse-python from the official installed/authenticated '
                         'environment')
    # Credentials stay in the upstream environment; never copy them into release manifests.
    code = '''
import json,sys
from pathlib import Path
from urllib.parse import urlparse
from sqlalchemy import MetaData,Table,select
from egomimic.utils.aws.aws_sql import create_default_engine
from egomimic.utils.aws.aws_data_utils import load_env,get_boto3_s3_client
ids=set(json.loads(Path(sys.argv[1]).read_text()))
load_env()
engine=create_default_engine()
table=Table('episodes',MetaData(),schema='app',autoload_with=engine)
with engine.connect() as connection:
    query=select(table.c.zarr_processed_path,table.c.episode_hash).where(table.c.episode_hash.in_(sorted(ids)))
    if 'is_deleted' in table.c: query=query.where(table.c.is_deleted.is_not(True))
    paths=[(p,u) for p,u in connection.execute(query) if p]
missing=ids-{uid for _,uid in paths}
if missing: raise RuntimeError(f'{len(missing)} manifest IDs unavailable upstream; provide matching raw files. '
                                f'Examples: {sorted(missing)[:5]}')
client=get_boto3_s3_client()
for source,uid in paths:
    url=urlparse(source if source.startswith('s3://') else 's3://rldb/'+source.lstrip('/'))
    prefix=url.path.lstrip('/').rstrip('/')+'/'
    root=Path(sys.argv[2])/uid
    pages=client.get_paginator('list_objects_v2').paginate(Bucket=url.netloc,Prefix=prefix)
    objects=[o for page in pages for o in page.get('Contents',[]) if not o['Key'].endswith('/')]
    if not objects: raise RuntimeError(f'No raw objects for {uid}')
    # Write root metadata last so interrupted downloads cannot look complete.
    for obj in sorted(objects,key=lambda o:o['Key']==prefix+'zarr.json'):
        rel=Path(obj['Key'][len(prefix):])
        if rel.is_absolute() or '..' in rel.parts: raise ValueError('unsafe storage object key')
        dest=root/rel; dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.is_file() and dest.stat().st_size==obj['Size']: continue
        partial=dest.with_name(dest.name+'.partial')
        client.download_file(url.netloc,obj['Key'],str(partial))
        partial.replace(dest)
    print(f'Downloaded EgoVerse {uid}',flush=True)
'''
    with tempfile.TemporaryDirectory(prefix='psix_download_') as tmp:
        ids = Path(tmp) / 'uids.json'
        ids.write_text(json.dumps(missing))
        result = subprocess.run([egoverse_python, '-c', code, str(ids), str(raw)])
        if result.returncode:
            raise RuntimeError('EgoVerse download failed; check the upstream access or missing-UID error above')
