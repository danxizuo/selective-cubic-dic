"""独立模拟标定、系数对照和逐点误差分析。按行存放规则网格，第一坐标为测量轴。"""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import dic_order_pilot as d
import idics_pilot as original
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter, convolve

OUT = Path('runs/v2')
GATE = 5.5157043244177865e-5
R, STEP = d.R, d.STEP
T = np.arange(-R, R+1, dtype=float)
M = np.mean(T**4) / (6*np.mean(T**2))
KINDS = ['uniform', 'weak', 'band', 'tilted', 'wave']

def synthetic(seed, kind, held=False):
    """与初稿不同的纹理、位移和波长。反求参考位置，五次样条生成目标像素。"""
    rng = np.random.default_rng(seed)
    h,w=221,321
    yy,xx=np.indices((h,w),dtype=float)
    scale=3
    grain = rng.uniform(1.0, 2.0) if held else 1.55
    a=gaussian_filter(rng.normal(size=(h*scale,w*scale)),grain*scale)
    a=.5+.26*np.tanh(a/a.std())
    noise=np.where(yy<h/2,.003,.017)
    if held:
        noise=np.where(yy<h/2,.006,.021)
    width=10 if held else 14
    k=2*np.pi/(67 if held else 90)
    phase=rng.uniform(-np.pi,np.pi)
    def motion(x,y):
        t=x-w//2
        u=.36+.001*t
        e=np.full_like(t,.001,dtype=float)
        if kind in ('wave','weak'):
            amp=.055 if kind=='weak' else .52
            u+=amp*np.sin(k*t+phase)
            e+=amp*k*np.cos(k*t+phase)
        if kind in ('band','tilted'):
            b=.6 if kind=='tilted' else 0.
            c=np.sqrt(1-b*b)
            z=np.tanh((c*t+b*(y-h//2)+phase*3)/width)
            u+=.78*z
            e+=.78*c*(1-z*z)/width
        return u,e
    v=-.31
    x=xx-.36
    for _ in range(7):
        u,e=motion(x,yy-v)
        x-=(x+u-xx)/(1+e)
    g=map_coordinates(a,[(yy-v)*scale,x*scale],order=5,mode='reflect')
    f=a[::scale,::scale]+noise*rng.normal(size=(h,w))
    g+=noise*rng.normal(size=(h,w))
    y,x=np.mgrid[30:h-30:STEP,30:w-30:STEP].reshape(2,-1)
    u,e=motion(x,y)
    return f,g,x,y,dict(et=e,ut=u,vt=np.full(len(x),v))

def cpu_fields(f,coeff,x,y,initial,quad=False):
    """额外保存残差估计的斜率噪声和三次修正噪声。此处计算全场供离线对照。"""
    def block(idx):
        original.set_grid(x[idx],y[idx],f.shape)
        tile=f[d.YY,d.XX]
        norm=np.linalg.norm(tile-tile.mean(axis=1,keepdims=True),axis=1,keepdims=True)
        fh=d.normal(tile)
        J=d.jacobians(f)
        A=J[:,:,[0,1,2,6,7,8]]
        p0=np.zeros((d.N,2,3))
        p0[:,:,0]=initial[idx]
        p,r,n=d.solve(coeff,fh,norm,A,p0)
        de,ratio=d.strain_step(J,fh,r,norm,p)
        inv=np.linalg.inv(A.transpose(0,2,1)@A)
        se=norm[:,0]/R*np.sqrt(inv[:,1,1]*np.sum(r*r,axis=1)/(r.shape[1]-8))
        sd=np.divide(abs(de),ratio,out=np.zeros_like(de),where=ratio>0)
        res=[p[:,0,0],p[:,1,0],p[:,0,1]/R,n,de,se,sd]
        if quad:
            p2,_,n2=d.solve(coeff,fh,norm,J,np.pad(p,((0,0),(0,0),(0,3))))
            res.extend([p2[:,0,0],p2[:,1,0],p2[:,0,1]/R,n2])
        return np.column_stack(res)
    fields='u v e n1 de se sd u2 v2 e2 n2'.split()
    a=np.vstack([block(slice(i,i+128)) for i in range(0,len(x),128)])
    return dict(zip(fields,a.T),x=x,y=y)

def prediction(e,nx):
    # 垂直于测量轴的五行分别做二阶差分。边界只复制已有的内侧值。
    grid=e.reshape(-1,nx)
    ax=-M*np.pad(np.diff(grid,2,axis=1),((0,0),(1,1)),mode='edge')/STEP**2
    p=np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(ax,((2,2),(0,0)),mode='edge'),5,axis=0),axis=-1)
    return p.ravel()

def features(a):
    e=a['e']
    original.set_grid(a['x'],a['y'],(0,0))
    curv,fd=d.strain_curvature(e)
    p=prediction(e,len(np.unique(a['x'])))
    return curv,fd,p

def choose(score,eligible,cap):
    idx=np.flatnonzero(eligible & np.isfinite(score))
    mask=np.zeros(len(score),bool)
    mask[idx[np.argsort(-score[idx],kind='stable')[:cap]]]=True
    return mask

def support(curv,p,se,nx,tau):
    z2=(p/np.maximum(se,1e-15))**2
    strong=(curv>GATE)&np.isfinite(z2)&(z2>tau**2)
    def local(v):
        return convolve(v.reshape(-1,nx),np.ones((3,3)),mode='constant').ravel()
    n=local(strong.astype(int))
    energy=local(np.where(strong,z2,0.))
    return np.where(n>=3,1-n*tau**2/np.maximum(energy,1e-30),0.)

def strategies(a,tau,cap=.20):
    curv,fd,p=features(a)
    e,de,se,sd=(a[k] for k in ('e','de','se','sd'))
    n=int(len(e)*cap)
    sel=choose(curv,curv>GATE,n)
    zero=np.zeros(len(e),bool)
    yield 'affine',zero,np.zeros_like(e)
    if 'e2' in a: yield 'quadratic',zero,a['e2']-e
    yield 'all_cubic',~zero,de
    yield 'legacy',sel,np.where(sel,de,0)
    yield 'fd',sel,np.where(sel,fd,0)
    yield 'fixed_half',sel,np.where(sel,.5*de,0)
    noise=np.maximum(0,1-2*sd**2/np.maximum(de**2,1e-30))
    agree=np.where(p*de>0,np.sign(de)*np.minimum(abs(de),2*abs(p)),0.)
    yield 'noise',sel,np.where(sel,noise*de,0)
    yield 'direction',sel,np.where(sel,agree,0)
    score=p**2-(tau*se)**2
    keep=choose(score,(curv>GATE)&(score>0),n)
    yield 'rank_only',keep,np.where(keep,de,0)
    yield 'single',keep,np.where(keep,agree*np.maximum(score,0)/np.maximum(p*p,1e-30),0.)
    w=support(curv,p,se,len(np.unique(a['x'])),tau)
    keep=choose(w*p*p,(curv>GATE)&(w>0),n)
    yield 'cluster',keep,np.where(keep,w*de,0.)
    yield 'adaptive',keep,np.where(keep,w*agree,0.)

def metrics(case,method,a,mask,q,valid=None):
    e=a['e']
    if valid is None: valid=np.isfinite(e)&np.isfinite(q)&np.isfinite(a['et'])
    err=(e[valid]-a['et'][valid])*1e6
    inc=q[valid]*1e6
    cross=np.mean(2*err*inc)
    sq=np.mean(inc*inc)
    rmse=np.sqrt(np.mean((err+inc)**2))
    base=np.sqrt(np.mean(err**2))
    np.testing.assert_allclose(rmse**2,base**2+cross+sq,rtol=1e-10,atol=1e-5)
    return dict(case=case,method=method,points=len(e),valid=int(valid.sum()),
                failed=int((~valid).sum()),selected=int(mask.sum()),
                corrected=0 if method=='quadratic' else int(np.count_nonzero(inc)),
                refined=len(e) if method=='quadratic' else 0,
                rmse_ue=rmse,base_ue=base,change_pct=100*(rmse/base-1) if base else '',
                bias_ue=np.mean(err+inc),cross_ue2=cross,increment_ue2=sq)

def simulate(config):
    kind,seed,held,tau=config
    f,g,x,y,truth=synthetic(seed,kind,held)
    a=cpu_fields(f,spline_filter(g),x,y,np.zeros((len(x),2)),quad=tau is not None)
    if tau is None:
        p=features(a)[2]
        return abs(p)/np.maximum(a['se'],1e-15)
    a.update(truth)
    return [dict(metrics(kind,m,a,sel,q),seed=seed) for m,sel,q in strategies(a,tau)]

def summarize(rows):
    for kind in KINDS:
        values={m:round(np.mean([r['rmse_ue'] for r in rows if r['case']==kind and r['method']==m]),1)
                for m in dict.fromkeys(r['method'] for r in rows)}
        print(kind,values,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--held',action='store_true')
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    params=OUT/'calibration.json'
    with ProcessPoolExecutor(args.workers) as pool:
        if not args.held:
            z=np.concatenate(list(pool.map(simulate,[('uniform',i,False,None) for i in range(100,120)])))
            tau=float(np.quantile(z,.999))
            params.write_text(json.dumps(dict(tau=tau,curv=GATE,quantile=.999,seeds='100..119',
                                             n=len(z),cap=.20),indent=2))
        else:
            tau=json.loads(params.read_text())['tau']
        print('threshold',tau,flush=True)
        seeds=range(9000,9020) if args.held else range(500,510)
        configs=[(k,i,args.held,tau) for k in KINDS for i in seeds]
        rows=[r for group in pool.map(simulate,configs) for r in group]
        original.write_csv(OUT/('held.csv' if args.held else 'development.csv'),rows)
        summarize(rows)
