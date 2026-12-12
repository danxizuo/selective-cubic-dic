"""OLEN 本轮分析使用的目录和表格。所有命令均从项目根目录执行。"""
from pathlib import Path
import csv
import hashlib
import json
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
BASE=ROOT/'runs/v2'
OUT=ROOT/'runs/olen'
CACHE=ROOT/'tmp/olen'
PAPER=ROOT/'output/OLEN'
for folder in (OUT,CACHE,PAPER):
    folder.mkdir(exist_ok=True,parents=True)
def read(name,folder=OUT):
    with (folder/name).open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))
def write(name,rows,folder=OUT):
    rows=list(rows)
    if not rows: raise ValueError('没有可写入的记录 '+name)
    with (folder/name).open('w',encoding='utf-8-sig',newline='') as fp:
        table=csv.DictWriter(fp,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
def dump(name,value,folder=OUT):
    (folder/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,
        default=lambda x: x.tolist(), allow_nan=False),encoding='utf-8')
def sha(path):
    with Path(path).open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()
def rmse(err):
    return np.sqrt(np.mean(np.square(err)))
def delta_mse(e,q):
    cross=2*np.mean(e*q)
    inc=np.mean(q*q)
    base=rmse(e);end=rmse(e+q)
    np.testing.assert_allclose(end**2-base**2,cross+inc,rtol=1e-9,atol=1e-6)
    return dict(before=base,after=end,cross=cross,increment=inc,change=end**2-base**2)
def v2points(case):
    with np.load(BASE/'points'/(case+'.npz')) as a:
        return dict(a)
