"""下载公开试验。原图留在发布方，按清单还原所用文件和参考曲线。"""
from .common import *
from zipfile import ZipFile
from scipy.interpolate import PchipInterpolator
from fetch_data import download
from pathlib import PurePosixPath
import requests,argparse,io
import openpyxl
EXT=ROOT/'external'
DIC=ROOT/'DIC_Challenge_2D'
FILES=[
 [
  "2D Challenge 1.0 set descriptions.xlsx",
  "1vEFb6IbAhsq80PB0gbba3ozD6263aEv8",
  320058
 ],
 [
  "Sample16.zip",
  "1Sc0pPlU24UUBnOXx2esNp5U0gN2QPRP1",
  1404635
 ],
 [
  "Sample15.zip",
  "1atXVEI7cx6MlwXexrZn7MohbY_RP0mHF",
  14808750
 ],
 [
  "Sample14.zip",
  "13lG8piOhYXqMdvIFmmmRq9wzodoCAXhX",
  4468576
 ],
 [
  "Sample3.zip",
  "15KE1UcxWE7hs_SI-Bjwi0RbM6By6OkXf",
  2956685
 ],
 [
  "Star6StrainNoisy.zip",
  "13LsUQpQ35yiamECvWCPBV4ItM-mM1P8u",
  5427501
 ],
 [
  "Star4NoiseStrain.zip",
  "1TCQuvD2D6yc9F6fSNE6852ykpNis48UU",
  2715413
 ],
 [
  "Star3NoNoiseStrain.zip",
  "1EMYLMM--sWZtfO0_eSsak3eGGsU_NDze",
  1796432
 ],
 [
  "Star2Noise.zip",
  "1hVY_Ix7gwjiBqoM_LYvzRzteEx0l7Diq",
  2715457
 ]
]
COMMIT='0cda5a3dadeeb4e19a8a709f4768dece555842b6'
def cache(path,content):
    if path.exists():
        if path.read_bytes()!=content:raise ValueError('本地文件校验失败 '+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(content)
def public():
    known=json.loads((SRC/'public_sha256.json').read_text('utf8'))
    for filename,code,size in FILES:
        group='source' if filename.endswith('xlsx') else filename.split('.')[0] if filename.startswith('Sample') else filename[:5]
        use={k:v for k,v in known.items() if k.startswith(('DIC_Challenge_2D/'+group+'/') if group!='Sample16' else 'external/Sample16.zip')}
        assert use,group
        if all((ROOT/k).is_file() and sha(ROOT/k)==digest for k,digest in use.items()):continue
        path=EXT/'idics'/filename
        if not path.exists():
            print('iDICs',filename,flush=True)
            r=requests.get('https://drive.usercontent.google.com/download',params={'id':code,'export':'download','confirm':'t'},timeout=90)
            if r.status_code!=200 or len(r.content)!=size:
                raise RuntimeError(f'Download {filename} from https://drive.google.com/file/d/{code}/view and save to external/idics/')
            cache(path,r.content)
        if group in ('source','Sample16'):
            data={next(iter(use)):path.read_bytes()}
        else:
            with ZipFile(path) as z:
                by_name={PurePosixPath(s).name:s for s in z.namelist() if not s.endswith('/')}
                data={k:z.read(by_name[Path(k).name]) for k in use}
        for k,value in data.items():
            if hashlib.sha256(value).hexdigest()!=use[k]:raise ValueError(k)
            cache(ROOT/k,value)
    for k,digest in known.items():assert sha(ROOT/k)==digest,k
def xls(path,sheet):
    w=openpyxl.load_workbook(path,data_only=True,read_only=True)
    try:return list(w[sheet].values)
    finally:w.close()
def profiles():
    out=DIC/'profiles'
    out.mkdir(exist_ok=True)
    def compare_or_write(name,keys,data):
        vals=np.array(data,float)
        assert len(vals)>0
        if (out/name).exists():
            check=np.genfromtxt(out/name,delimiter=',',skip_header=1,encoding='utf-8-sig')
            np.testing.assert_allclose(vals,check,equal_nan=True,atol=3e-12,rtol=0)
        else:
            with (out/name).open('w',encoding='utf8',newline='') as fp:
                table=csv.writer(fp);table.writerow(keys)
                for line in vals:table.writerow([int(line[0]),*[v if np.isfinite(v) else '' for v in line[1:-1]],int(line[-1])])
    raw=xls(DIC/'source'/FILES[0][0],'Sample14_EulerCorrected')
    for j in (1,3,5):
        rows=[]
        for d in raw[2:]:
            if d[0] is None:continue
            rows.append([d[0],d[j],d[j+1],int(None not in (d[j],d[j+1]))])
        compare_or_write(f'Sample14_L{j}.csv',['x_ref_px','u_ref_px','exx_challenge','valid'],rows)
    data=xls(DIC/'Sample15/CommandedDisplacementLineCut.xlsx','Sheet1')
    for i in range(1,9):
        k=i*50
        assert str(data[0][i]).lower()=='k'+str(k)
        y,v=np.asarray([[s[0],s[i]] for s in data[1:] if s[0] is not None],float).T
        Y=y-v
        grid=np.arange(1000)
        vfit=PchipInterpolator(Y,v,extrapolate=False)
        derivative=vfit.derivative()(grid)
        challenge=PchipInterpolator(Y,np.r_[0.,np.diff(v)/np.diff(y)],extrapolate=False)(grid)
        rows=np.column_stack([grid,vfit(grid),challenge,derivative,np.isfinite(challenge)])
        compare_or_write(f'Sample15_K{k}.csv',['y_ref_px','v_ref_px','eyy_challenge','dv_dY_interp','valid'],rows)
def real():
    for record,names in [('1312836',['timeSeries.zip','1e-1mac01.zip','1e-1mac02.zip','1e-1mes01.zip','experiments-summary.ods']),
                         ('7564984',['RAW_DATA.zip','DIC_DATA.zip','images.zip','data-sheet.pdf','dic_data.pdf'])]:
        folder=EXT/record
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/'record.json'
        if not path.exists():
            r=requests.get('https://zenodo.org/api/records/'+record,timeout=30)
            r.raise_for_status()
            path.write_bytes(r.content)
        contents={t['key']:t for t in json.loads(path.read_bytes())['files']}
        for key in names:download(folder,contents[key])
def buaa():
    p=EXT/'buaa.zip'
    if not p.exists():
        r=requests.get('https://codeload.github.com/ZHAOJH-BUAA/dic-benchmark-dataset/zip/'+COMMIT,timeout=90)
        r.raise_for_status()
        with ZipFile(io.BytesIO(r.content)) as z:
            assert z.comment.decode()==COMMIT
        cache(p,r.content)
    with ZipFile(p) as z:assert z.comment.decode()==COMMIT and z.testzip() is None
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('groups',nargs='*',default=['public','profiles','buaa','real'])
    opts=ap.parse_args()
    for key,action in [('public',public),('profiles',profiles),('buaa',buaa),('real',real)]:
        if key in opts.groups:action();print(key,'OK',flush=True)
