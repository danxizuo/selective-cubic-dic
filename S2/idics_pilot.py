"""复现 iDICs 试算。运行 python idics_pilot.py --workers 2
每个进程按单图对分块求解。完整的候选修正仅用于离线比较精度。
"""
import argparse, csv, sys, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import dic_order_pilot as d
import numpy as np
from scipy.ndimage import spline_filter
from DIC_Challenge_2D.load_pair import load_pair

BASE = Path(__file__).resolve().parent
CASES = (['Sample14_L5', 'Sample15_K250','Star3_deformed','Star4_deformed','Star4_noise',
          'Sample14_L1','Sample14_L3'] +
         [f'Sample15_K{k}' for k in (50,100,150,200,300,350,400)])
METHODS = ['affine', 'all_quad', 'field_gate', 'fd_gate', 'cubic_all']
STEP = 10
assert d.R == 15 and d.STEP == STEP


def set_grid(x, y, shape):
    d.H, d.W = shape
    d.cx, d.cy, d.N = x, y, len(x)
    d.XX = x[:, None] + d.dx
    d.YY = y[:, None] + d.dy


def prepare_images(case):
    f,g,truth,meta = load_pair(case)
    if case.startswith('Sample14'):
        # 原坐标 x=50..1990，y=160..420。参考值仅沿 x 改变。
        xs, ys = np.arange(50,2000,STEP), np.arange(160,421,STEP)
    else:
        f,g=f.T,g.T
        if case.startswith('Sample15'):
            # 原坐标 x=700..1290，y=50..940。
            xs,ys=np.arange(50,941,STEP),np.arange(700,1300,STEP)
        else:
            # 竖直信号用转置后的 x 采样。原图 x=40..1950，y=40..460。
            xs,ys=np.arange(40,461,STEP),np.arange(40,1951,STEP)
    f=np.ascontiguousarray(f,dtype=float)/255.
    g=np.ascontiguousarray(g,dtype=float)/255.
    x,y=np.meshgrid(xs,ys)
    x,y=x.ravel(),y.ravel()
    init=np.zeros(len(x))
    if case.startswith('Sample15'):
        # 沿原图同一行的运动近似一致。整像素初值只使用图像条带的零均值互相关。
        offsets=np.arange(-14,15)
        for i in xs:
            ref=f[ys[0]:ys[-1]+1:4,i-10:i+11].ravel()
            obs=np.array([g[ys[0]:ys[-1]+1:4,i+j-10:i+j+11].ravel() for j in offsets])
            init[x==i] = offsets[np.argmax(d.normal(obs)@d.normal(ref[None,:])[0])]
    return f,spline_filter(g,order=3),truth,x,y,init


def calc_block(f,g,fx,fy,x,y,init):
    set_grid(x,y,f.shape)
    tile=f[d.YY,d.XX]
    norm=np.linalg.norm(tile-tile.mean(axis=1,keepdims=True),axis=1,keepdims=True)
    fhat=d.normal(tile)
    a=fx[d.YY,d.XX]; b=fy[d.YY,d.XX]
    J=np.concatenate([a[...,None]*d.P.T,b[...,None]*d.P.T],axis=2)
    p0=np.zeros((len(x),2,3))
    p0[:,0,0]=init
    out=np.full((len(x),7),np.nan)
    try:
        p1,r,n1=d.solve(g,fhat,norm,J[:,:,[0,1,2,6,7,8]],p0)
        delta,_=d.strain_step(J,fhat,r,norm,p1)
        out[:,0:4]=np.column_stack([p1[:,0,0],p1[:,0,1]/d.R,delta,n1])
        p2,_,n2=d.solve(g,fhat,norm,J,np.pad(p1,((0,0),(0,0),(0,3))))
        out[:,4:]=np.column_stack([p2[:,0,0],p2[:,0,1]/d.R,n2])
        return out
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        if len(x)==1:
            print('Excluded fit', x[0],y[0],str(exc),file=sys.stderr)
            return out
        k=len(x)//2
        return np.vstack([calc_block(f,g,fx,fy,x[q],y[q],init[q]) for q in (slice(None,k),slice(k,None))])


def solve_images(case):
    f,g,truth,x,y,init=prepare_images(case)
    def gradient(axis):
        shift=lambda s: np.roll(f,s,axis=axis)
        return ((shift(2)-shift(-2))+8*(shift(-1)-shift(1)))/12
    fx,fy=gradient(1),gradient(0)
    fdata=[]
    for i in range(0,len(x),128):
        sl=slice(i,i+128)
        fdata.append(calc_block(f,g,fx,fy,x[sl],y[sl],init[sl]))
    u,e,de,n1,u2,e2,n2=np.vstack(fdata).T
    set_grid(x,y,f.shape)
    curv,fd=d.strain_curvature(e)
    return truth,dict(x=x,y=y,initial=init,u=u,e=e,de=de,n1=n1,u2=u2,e2=e2,n2=n2,curv=curv,fd=fd)


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        t=csv.DictWriter(out,fieldnames=list(rows[0]))
        t.writeheader()
        t.writerows(rows)


def evaluate(config):
    case,threshold,outdir,frac=config
    truth,res=solve_images(case)
    x,y,u,e,de,u2,e2,curv,fd=[res[k] for k in ('x','y','u','e','de','u2','e2','curv','fd')]
    eligible=np.flatnonzero((curv>threshold)&np.isfinite(de))
    sel=np.zeros(len(x),bool)
    cap=int(np.floor(frac*len(x)))
    sel[eligible[np.argsort(-curv[eligible],kind='stable')[:cap]]]=True
    valid=np.isfinite(np.stack([e,u,de,e2,u2,fd,curv])).all(axis=0)
    data={'affine':e,'all_quad':e2,'field_gate':e+sel*de,'fd_gate':e+sel*fd,'cubic_all':e+de}
    if truth is not None:
        if case.startswith('Sample14'):
            j=np.searchsorted(truth['x_ref_px'],x)
            assert (truth['x_ref_px'][j]==x).all()
            ut,et=(truth[k][j] for k in ['u_ref_px','exx_challenge'])
        else:
            j=x
            assert (truth['y_ref_px'][j]==x).all()
            ut,et=(truth[k][j] for k in ['v_ref_px','eyy_challenge'])
        valid &= (truth['valid'][j]==1)&np.isfinite(et)&np.isfinite(ut)
        res.update(ut=ut,et=et)
    elif case.endswith('_noise'):
        ut,et=np.zeros_like(e),np.zeros_like(e)
    else:ut,et=None,None
    if not valid.any():raise ValueError(case+' contains no valid points')
    assert sel.sum()<=cap
    np.savez_compressed(outdir/(case+'.npz'),**res,selected=sel,common_valid=valid)
    rmse=lambda r: np.sqrt(np.mean(r[valid]**2))
    stats=[]; waves=[]
    for name,ev in data.items():
        disp=u2 if name=='all_quad' else u
        k=sel.sum() if name in ('field_gate','fd_gate') else len(x) if name=='cubic_all' else 0
        row=dict(case=case,method=name,total=len(x),valid=int(valid.sum()),affine_ok=int(np.isfinite(e).sum()),
                 quad_ok=int(np.isfinite(e2).sum()),corrected=int(k),eligible_curvature=len(eligible),
                 motion_rmse_px='',strain_rmse_ue='',strain_bias_ue='',strain_std_zero_ue='',rmse_dv_dY_ue='',
                 median_amplitude_ratio_40_80='',median_amplitude_ratio_80_150='')
        if et is not None:
            row.update(motion_rmse_px=rmse(disp-ut),strain_rmse_ue=rmse(ev-et)*1e6,
                       strain_bias_ue=np.mean((ev-et)[valid])*1e6)
            if case.startswith('Sample15'):
                row['rmse_dv_dY_ue']=rmse(ev-truth['dv_dY_interp'][x])*1e6
            if case.endswith('_noise'):
                row['strain_std_zero_ue']=np.std(ev[valid],ddof=1)*1e6
        else:
            # 这里用已知波长的谐波拟合做探索性统计。拟合含截距，允许相位自由变化。
            med=[[],[]]
            for col in np.unique(y):
                lam=10+140*(col+1)/2000.
                if lam<40:continue
                m=valid&(y==col)
                if m.sum()<12:continue
                arg=2*np.pi*x[m]/lam
                mat=np.column_stack((np.ones(m.sum()),np.cos(arg),np.sin(arg)))
                coeff=np.linalg.lstsq(mat,ev[m],rcond=None)[0]
                ratio=np.linalg.norm(coeff[1:])/.05
                med[int(lam>=80)].append(ratio)
                waves.append(dict(case=case,method=name,x_original_px=col,period_px=lam,valid=m.sum(),amplitude_ratio=ratio))
            row.update(median_amplitude_ratio_40_80=np.median(med[0]),median_amplitude_ratio_80_150=np.median(med[1]))
        stats.append(row)
    print(case,'valid',valid.sum(),'/',len(x),'selected',sel.sum(),flush=True)
    return stats,waves


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--out',type=Path,default=BASE/'replication')
    p.add_argument('--fraction',type=float,default=.20)
    p.add_argument('--cases',nargs='+',choices=CASES,default=CASES)
    args=p.parse_args()
    if not (0<=args.fraction<=1 and args.workers>=1):p.error('check --fraction and --workers')
    outdir=args.out.resolve();outdir.mkdir(parents=True,exist_ok=True)
    cal=np.concatenate([next(d.run(i,'affine_mixed',args.fraction,None)) for i in range(5)])
    threshold=np.quantile(cal[:,3],.99)
    print('reference curvature threshold',threshold,flush=True)
    configs=[(case,threshold,outdir,args.fraction) for case in args.cases]
    if args.workers==1:results=list(map(evaluate,configs))
    else:
        with ProcessPoolExecutor(max_workers=min(len(configs),args.workers)) as pool:
            results=list(pool.map(evaluate,configs))
    write_csv(outdir/'summary.csv',[row for result in results for row in result[0]])
    waves=[row for result in results for row in result[1]]
    if waves:write_csv(outdir/'amplitude.csv',waves)
    import scipy,PIL,platform
    (outdir/'run.txt').write_text(
        f'Python {platform.python_version()}  NumPy {np.__version__}  SciPy {scipy.__version__}  Pillow {PIL.__version__}\n'
        f'CPU float64  radius {d.R}  step {d.STEP}  gate {threshold:.12g}  cap {args.fraction}\n'
        f'cases {args.cases}\n',encoding='utf-8')


if __name__=='__main__':main()
