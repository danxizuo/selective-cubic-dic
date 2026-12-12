"""按 Zenodo 文件清单下载并校验 AA5086 和 CLOVER 数据。"""
from pathlib import Path
import hashlib
import json
import requests
import time

ROOT = Path(__file__).resolve().parent / 'external'

def download(folder, entry):
    path = folder / entry['key']
    expected = entry['checksum'].split(':')[1]
    def checksum(p):
        with p.open('rb') as f:
            return hashlib.file_digest(f, 'md5').hexdigest()
    if path.exists() and checksum(path) == expected:
        return
    print('fetch', path.name, entry['size'], flush=True)
    partial = path.with_suffix('.part')
    url = entry['links']['self']
    for retry in range(4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            with requests.get(url, headers={'Range':f'bytes={offset}-'} if offset else {},
                              stream=True, timeout=(20,90)) as r:
                r.raise_for_status()
                with partial.open('ab' if r.status_code==206 else 'wb') as out:
                    for chunk in r.iter_content(1024*1024):
                        out.write(chunk)
            if checksum(partial) == expected:
                partial.replace(path)
                print('verified', path.name, flush=True)
                return
            if partial.stat().st_size >= entry['size']:
                partial.unlink()
            raise ValueError('文件校验失败')
        except (requests.RequestException, ValueError) as e:
            print(str(e), flush=True)
            if retry == 3: raise
            time.sleep(4*(retry+1))

if __name__ == '__main__':
    for record, names in [(1312836,['timeSeries.zip','1e-1mac01.zip']),
                          (7564984,['data-sheet.pdf','dic_data.pdf','RAW_DATA.zip','DIC_DATA.zip','images.zip'])]:
        folder=ROOT/str(record)
        folder.mkdir(exist_ok=True,parents=True)
        meta=folder/'record.json'
        if not meta.exists():
            r=requests.get(f'https://zenodo.org/api/records/{record}',timeout=30)
            r.raise_for_status()
            meta.write_bytes(r.content)
        files={x['key']:x for x in json.loads(meta.read_bytes())['files']}
        for name in names:
            download(folder,files[name])
