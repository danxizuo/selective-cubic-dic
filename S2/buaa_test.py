"""北航模拟图像的亚像素平移和均匀拉伸。只使用第 4 组的前四个目标帧。"""
from zipfile import ZipFile
import numpy as np
import requests
from scipy.ndimage import gaussian_filter
from external_tests import image,ROOT,Tracker,TAU,OUT,original

SHA='0cda5a3dadeeb4e19a8a709f4768dece555842b6'
def pairs():
    for n in range(1,6):
        yield 'noise',n,f'1/noise_00_{n:02}.bmp',f'1/noise_03_{n:02}.bmp',.3,0
    for n in range(1,6):
        for k in range(1,11):
            base=f'2/spekcle#{n}/'
            yield 'texture',n,base+'00.bmp',base+f'{k:02}.bmp',k/10,0
    for k in range(1,5):
        yield 'tensile',k,'4/00.bmp',f'4/{k:02}.bmp',None,.002*k

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    path=ROOT/'buaa.zip'
    if not path.exists():
        r=requests.get(f'https://codeload.github.com/ZHAOJH-BUAA/dic-benchmark-dataset/zip/{SHA}',timeout=100)
        r.raise_for_status()
        path.write_bytes(r.content)
    z=ZipFile(path)
    assert z.comment.decode()==SHA
    prefix=z.namelist()[0]+'data/data#'
    y,x=np.mgrid[30:471:10,30:471:10].reshape(2,-1)
    rows=[];sensitivity=[]
    for group,n,ref,dst,u,e in pairs():
        f,g=[image(z,prefix+k) for k in (ref,dst)]
        seed=np.zeros((len(x),2))
        if group=='tensile':
            # 由图像相关搜索整像素平移，避免用标称伸长率初始化。
            for i in np.unique(x):
                a=f[30:471,i-10:i+11].astype(float).ravel()
                b=np.array([g[30:471,i+j-10:i+j+11].ravel() for j in range(-6,7)],float)
                seed[x==i,0]=np.argmax(original.d.normal(b)@original.d.normal(a[None])[0])-6
        with Tracker(f/255.,x,y) as engine:b=engine.frame(g/255.,seed,TAU)
        ok=b['status']==0
        if group=='texture':
            # 固定一次 1 px 的高斯平滑，诊断一阶迭代失败。单独报告，不影响主试验。
            with Tracker(gaussian_filter(f/255.,1),x,y,'affine') as engine:
                smoothed=engine.frame(gaussian_filter(g/255.,1),seed,TAU)
            for label,out in [('raw',b),('gaussian_1px',smoothed)]:
                mask=out['status']==0
                sensitivity.append(dict(texture=n,shift=u,preprocess=label,total=len(x),valid=int(mask.sum()),
                    limit=int((out['status']==5).sum()),disp_rmse_px=np.sqrt(np.mean((out['u'][mask]-u)**2)),
                    strain_rmse_ue=1e6*np.sqrt(np.mean(out['e'][mask]**2))))
        for method,c in [('affine',0),('cluster',1)]:
            err=(b['e']+c*b['corrected']-e)[ok]*1e6
            rows.append(dict(group=group,index=n,ref=ref,target=dst,method=method,
                             nominal_u=u,nominal_e=e,points=len(x),valid=int(ok.sum()),selected=int(b['selected'].sum())*c,
                             disp_rmse_px=np.sqrt(np.mean((b['u'][ok]-u)**2)) if u is not None else '',
                             mean_e=np.mean(err)*1e-6+e,rmse_ue=np.sqrt(np.mean(err**2))))
    original.write_csv(OUT/'buaa.csv',rows)
    original.write_csv(OUT/'buaa_sensitivity.csv',sensitivity)
    print('BUAA',len(rows)//2,'pairs')
