"""AA5086 帧间一致性、CLOVER 孔边测量与整幅图计时。先运行 fetch_data.py。"""
import io
from time import perf_counter
from zipfile import ZipFile

from benchmark import OUT,threshold,timed,Tracker,MODES,original
from fetch_data import ROOT
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

TAU=threshold()
def image(z,name):
    return cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_GRAYSCALE)

def axis_field(im):
    return np.ascontiguousarray(im.T,dtype=np.float64)/255.

def seeds(f,g,x,y,inside,factor=1):
    # x 是原图行号。光流仅用图像给出初值，与独立结果分开。
    pts=np.column_stack([y[inside],x[inside]]).astype('f')/factor
    if factor>1:
        f,g=[cv2.resize(a,None,fx=1/factor,fy=1/factor,interpolation=cv2.INTER_AREA) for a in (f,g)]
    pos,status,_=cv2.calcOpticalFlowPyrLK(f,g,pts,None,winSize=(31,31),maxLevel=4)
    delta=(pos-pts)*factor
    delta[status.ravel()==0]=0
    seed=np.full((len(x),2),np.nan)
    seed[inside]=delta[:,::-1]
    return seed

def valid(b):
    return (b['status']==0)&(b['zncc']>=.90)

def get_fit(engine,f,g,x,y):
    m=np.ones(len(x),bool)
    b=engine.frame(axis_field(g),seeds(f,g,x,y,m),TAU)
    return {k:v.copy() for k,v in b.items()}

def aa():
    z=ZipFile(ROOT/'1312836/1e-1mac01.zip')
    names=sorted(k for k in z.namelist() if k.endswith('.png'))
    ztime=ZipFile(ROOT/'1312836/timeSeries.zip')
    raw=np.loadtxt(io.BytesIO(ztime.read('timeSeries/1e-1mac01_timeSeries.dat')))
    assert len(names)==126 and len(raw)==125
    # 保留时间序列原始编号。图像与记录数不同，不根据编号偏移推测载荷。
    np.savetxt(OUT/'aa_series.csv',raw,delimiter=',',header='index,time,force_raw,crosshead_mm,stress_MPa,axial_strain',comments='')
    ys,xs=np.arange(220,421,10),np.arange(490,1261,10)
    x,y=[v.ravel() for v in np.meshgrid(xs,ys)]
    shape=len(ys),len(xs)
    rows=[];checks=[];history=[]
    f=image(z,names[0])
    for i in range(125):
        g=image(z,names[i+1])
        with Tracker(axis_field(f),x,y) as eng:
            b=get_fit(eng,f,g,x,y)
            if i<124: direct=get_fit(eng,f,image(z,names[i+2]),x,y)
        ok=valid(b)
        e=b['e']+b['corrected']
        ax=np.where(ok,e,np.nan).reshape(shape)
        history.append(np.stack([np.where(ok,b[k],np.nan).reshape(shape)
                                 for k in ('e','corrected','u','v','zncc')]))
        rows.append(dict(start=i,end=i+1,points=len(x),converged=int((b['status']==0).sum()),
                         valid=int(ok.sum()),selected=int(b['selected'].sum()),used=int((ok&(b['selected']==1)).sum()),
                         median_ue=np.median(e[ok])*1e6 if ok.any() else '',
                         p95_ue=np.percentile(e[ok],95)*1e6 if ok.any() else '',
                         p99_ue=np.percentile(e[ok],99)*1e6 if ok.any() else ''))
        if i:
            # 在上一帧变形后的位置取下一步结果。两次增量按变形梯度矩阵相乘。
            pos=[(y+prev['v']-ys[0])/10,(x+prev['u']-xs[0])/10]
            def interp(v):
                return map_coordinates(np.where(ok,v,np.nan).reshape(shape),pos,order=1,cval=np.nan)
            vx=interp(b['uy'])*prev['vx']
            du=prev['u']+interp(b['u'])-long['u']
            dv=prev['v']+interp(b['v'])-long['v']
            shared=valid(prev)&valid(long)&np.isfinite(du+dv+vx)
            for name,c in [('affine',0),('cluster',1)]:
                residual=(1+prev['e']+c*prev['corrected'])*(1+interp(b['e']+c*b['corrected']))+vx-1
                residual-=long['e']+c*long['corrected']
                checks.append(dict(start=i-1,end=i+1,method=name,points=len(x),common=int(shared.sum()),
                                   strain_median_abs_ue=np.median(abs(residual[shared]))*1e6 if shared.any() else '',
                                   strain_rmse_ue=np.sqrt(np.mean(residual[shared]**2))*1e6 if shared.any() else '',
                                   vector_median_px=np.median(np.hypot(du[shared],dv[shared])) if shared.any() else ''))
        if i<124:prev,long=b,direct
        f=g
    original.write_csv(OUT/'aa_pairs.csv',rows)
    original.write_csv(OUT/'aa_consistency.csv',checks)
    np.savez_compressed(OUT/'aa_maps.npz',fields=history,x=xs,y=ys)
    print('AA5086',len(rows),'pairs',sum(r['valid'] for r in rows),'valid',flush=True)

def clover_mesh(x,y,height):
    z=ZipFile(ROOT/'7564984/DIC_DATA.zip')
    raw=z.read('mesh-pixel.vtk').decode().splitlines()
    pts=np.loadtxt(raw[5:13431])[:,:2]
    faces=np.loadtxt(raw[13433:13433+25508],dtype=int)[:,1:]
    # 原网格从左下起算，按一基像素中心映射到零基图像坐标。
    px,py=y+1,height-x
    # 对每个原始三角形，在其最小外接矩形中检查网格点，保留原单元连接关系。
    corners=pts[faces]
    origin=corners[:,0]
    inv=np.linalg.inv((corners[:,1:]-origin[:,None,:]).transpose(0,2,1))
    ids=np.full(len(px),-1)
    xx,yy=np.unique(px),np.unique(py)
    start=np.ceil((corners.min(axis=1)-[xx[0],yy[0]])/10).astype(int)
    spans=np.ceil(np.ptp(corners,axis=1).max(axis=0)/10).astype(int)+1
    for i in range(spans[0]):
        for j in range(spans[1]):
            cx,cy=(start+[i,j]).T
            pos=(cx>=0)&(cx<len(xx))&(cy>=0)&(cy<len(yy))
            idx=cx*len(yy)+len(yy)-1-cy
            xy=np.column_stack((xx[0]+10*cx,yy[0]+10*cy))
            uv=np.einsum('nij,nj->ni',inv,xy-origin)
            use=pos&(uv.min(axis=1)>=-1e-8)&(uv.sum(axis=1)<=1+1e-8)
            ids[idx[use]]=np.flatnonzero(use)
    delta=np.column_stack((px,py))-origin[ids]
    uv=np.einsum('nij,nj->ni',inv[ids],delta)
    weights=np.column_stack((1-uv.sum(axis=1),uv))
    np.testing.assert_allclose(np.einsum('ni,nij->nj',weights[ids>=0],corners[ids[ids>=0]]),
                               np.column_stack((px,py))[ids>=0],atol=1e-6)
    edges=np.concatenate([faces[:,[j,(j+1)%3]] for j in range(3)])
    edges,n=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    border=pts[np.unique(edges[n==1])]
    holes=border[(border[:,0]>745)&(border[:,0]<5867)&(border[:,1]>53)&(border[:,1]<4197)]
    dist=cKDTree(holes).query(np.column_stack((px,py)))[0]
    roi=(ids>=0)&(dist>=35)
    ring=roi&(dist<150)
    def compare(frame):
        def load(axis):
            data=np.loadtxt(io.BytesIO(z.read('u'+axis+'.csv')),delimiter=',',skiprows=1,
                            usecols=[0,1,frame-8])
            np.testing.assert_allclose(data[:,:2],(pts-[3306,2125])*.00859,atol=2e-5)
            values=data[faces[ids],2]/.00859
            disp=np.sum(weights*values,axis=1)
            strain=np.sum(inv[ids,:,1]*(values[:,1:]-values[:,:1]),axis=1)
            return disp,strain
        ux,uy=load('x'),load('y')
        return ux[0],-uy[0],uy[1]
    return roi,ring,compare

def clover():
    folder=ROOT/'7564984'
    z=ZipFile(folder/'images.zip')
    load=lambda i:image(z,f'Trefle_1-{i:05}_0.tif')
    f=load(0)
    sync=np.loadtxt(io.BytesIO(ZipFile(folder/'RAW_DATA.zip').read('synchronized-data.csv')),
                    delimiter=',',skiprows=1,usecols=[0,1,2,3])
    x,y=[v.ravel() for v in np.meshgrid(np.arange(250,4251,10),np.arange(850,5751,10))]
    roi,ring,compare=clover_mesh(x,y,len(f))
    print('CLOVER grid',len(x),'material',roi.sum(),'ring',ring.sum(),flush=True)
    rows=[];times=[];raw=[]
    for i in [10,69,70,71]:
        g=load(i)
        t=perf_counter()
        seed=seeds(f,g,x,y,roi,2)
        init_ms=(perf_counter()-t)*1000
        fg,gg=axis_field(f),axis_field(g)
        with Tracker(fg,x,y) as engine:
            a=engine.frame(gg,seed,TAU)
            data={k:v.copy() for k,v in a.items()}
        np.savez_compressed(OUT/f'clover_{i}.npz',**data,x=x,y=y,roi=roi,ring=ring,seed=seed)
        if i<=70: ux,uy,ey=compare(i)
        ok=valid(data)
        for tag,area in [('material',roi),('rim',ring)]:
            mask=ok&area
            for name,c in [('affine',0),('cluster',1)]:
                e=data['e']+c*data['corrected']
                row=dict(frame=i,region=tag,method=name,points=int(area.sum()),valid=int(mask.sum()),
                         solved=int(((data['status']==0)&area).sum()),selected=int(np.sum(data['selected'][area]))*c,
                         used=int(np.sum(data['selected'][mask]))*c,load_N=sync[i,3],init_ms=init_ms,
                         median_ue=np.median(e[mask])*1e6,p95_ue=np.percentile(e[mask],95)*1e6,
                         vector_median_px='',vector_p95_px='',strain_median_abs_ue='',strain_p95_abs_ue='')
                if i<=70:
                    diff=np.hypot(ux-data['v'],uy-data['u'])[mask]
                    de=abs(ey-e)[mask]*1e6
                    row.update(vector_median_px=np.median(diff),vector_p95_px=np.percentile(diff,95),
                               strain_median_abs_ue=np.median(de),strain_p95_abs_ue=np.percentile(de,95))
                rows.append(row)
        original.write_csv(OUT/'clover.csv',rows)
        print(i,rows[-1],flush=True)
        if i==70:
            for m in MODES:
                with Tracker(fg,x,y,m) as engine:
                    b,summary,trial=timed('CLOVER70',engine,gg,seed,TAU,5,30)
                summary['failed']=int(((b['status']!=0)&roi).sum())
                times.append(dict(summary,material=int(roi.sum()),init_once_ms=init_ms))
                raw+=trial
                print(m,summary['frame_ms'],flush=True)
            original.write_csv(OUT/'clover_time.csv',times)
            original.write_csv(OUT/'clover_trials.csv',raw)
if __name__=='__main__':
    aa()
    clover()
