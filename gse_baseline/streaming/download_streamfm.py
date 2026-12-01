"""Fetch official public Drive weights with checked, resumable HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile
import requests

FILES = {'streamfm_se_predgen.ckpt': '12-sBKrfFeguiws0Xzy3bWY7XfW7jXlm1',
         'streamfm_se_predictor.ckpt': '1uFFr1WZphSjNElFCgRawOhmdTs8TpEtY'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--proxy',default='http://127.0.0.1:7890')
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    proxies={'http':a.proxy,'https':a.proxy} if a.proxy else {}
    manifest=[]
    for name,ident in FILES.items():
        dest=a.output/name
        url=f'https://drive.usercontent.google.com/download?id={ident}&export=download&confirm=t'
        if not dest.exists():
            with requests.get(url,headers={'Range':'bytes=0-0'},proxies=proxies,timeout=(15,45),stream=True) as r:
                r.raise_for_status()
                if r.status_code!=206:raise RuntimeError('Drive did not honor range request')
                total=int(r.headers['Content-Range'].rsplit('/',1)[1])
            # Reuse an interrupted gdown prefix only after its writer has stopped.
            prefixes=list(a.output.glob(name+'*.part'))
            if len(prefixes)>1:raise RuntimeError('Ambiguous gdown prefixes')
            prefix=prefixes[0] if prefixes else None
            start=prefix.stat().st_size if prefix else 0
            parts=a.output/('.'+name+'.ranges');parts.mkdir(exist_ok=True)
            def fetch(lo,hi):
                part=parts/f'{lo}-{hi}'
                if part.exists() and part.stat().st_size==hi-lo+1:return part
                for retry in range(6):
                    try:
                        with requests.get(url+f'&range_start={lo}&retry={retry}',
                                          headers={'Range':f'bytes={lo}-{hi}'},proxies=proxies,
                                          timeout=(15,45),stream=True) as r:
                            r.raise_for_status()
                            if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{total}':
                                raise RuntimeError('Range response mismatch')
                            temp=part.with_suffix('.tmp')
                            with temp.open('wb') as f:
                                for block in r.iter_content(1024*1024):f.write(block)
                            if temp.stat().st_size!=hi-lo+1:raise RuntimeError('Truncated response')
                            temp.replace(part)
                            return part
                    except (requests.RequestException,RuntimeError) as exc:
                        print('retry',name,lo,retry,type(exc).__name__,flush=True)
                        time.sleep(min(retry+1,5))
                raise RuntimeError(f'Failed range {lo}-{hi}')
            ranges=[(lo,min(lo+8*1024*1024,total)-1) for lo in range(start,total,8*1024*1024)]
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                futures=[pool.submit(fetch,*pair) for pair in ranges]
                for i,f in enumerate(as_completed(futures),1):
                    f.result();print(name,i,'/',len(ranges),'ranges complete',flush=True)
            temp=dest.with_suffix('.assembling')
            with temp.open('wb') as out:
                if prefix:
                    with prefix.open('rb') as f:shutil.copyfileobj(f,out,8*1024*1024)
                for lo,hi in ranges:
                    with (parts/f'{lo}-{hi}').open('rb') as f:shutil.copyfileobj(f,out,8*1024*1024)
            if temp.stat().st_size!=total:raise RuntimeError('Assembled size mismatch')
            with zipfile.ZipFile(temp) as z:
                if z.testzip() is not None:raise RuntimeError('Checkpoint ZIP CRC failure')
            temp.replace(dest)
        h=hashlib.sha256()
        with dest.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        manifest.append(dict(path=str(dest.resolve()),drive_id=ident,size=dest.stat().st_size,
                             sha256=h.hexdigest(),source='official Stream.FM README Google Drive folder'))
        (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('verified',name,flush=True)


if __name__=='__main__':main()
