"""用独立的样条、列主元 QR 和显式多项式复合检查数值结果。"""
from .common import *
from .tracker import Tracker
from .collect import SEEDS,public,public_cases,saved,image_pairs
from .scenes import grid
from .estimator import choose,policy,replay
from .nulls import buaa,start
from scipy.ndimage import map_coordinates,spline_filter
from scipy.linalg import lstsq
from scipy.signal import convolve2d
from benchmark import inputs
from .latency import Case
import argparse
from functools import lru_cache
R=15
Y,X=np.mgrid[-R:R+1,-R:R+1].reshape(2,-1)
I=np.ones_like(X,dtype=float)
XI=X/R;YI=Y/R
A=np.array([I,XI,YI]).T
B=np.array([XI**2,XI*YI,YI**2]).T
C=np.array([XI**3,XI**2*YI,XI*YI**2,YI**3]).T
BS=np.hstack([A,B,C])
AXES=np.array([(d-i,i) for d in range(4) for i in range(d+1)]).T

def design(f,x,y):
    i,j=y+Y,x+X
    vals=f[i,j];fc=vals-vals.mean()
    gx=(f[i,j-2]-f[i,j+2]+8*(f[i,j+1]-f[i,j-1]))/12
    gy=(f[i-2,j]-f[i+2,j]+8*(f[i+1,j]-f[i-1,j]))/12
    return fc,gx[:,None],gy[:,None]

def qr(f,coeff,x,y,h):
    fc,gx,gy=design(f,x,y)
    val=map_coordinates(coeff,[y+Y+h['v']+h['vx']*X+h['vy']*Y,x+X+h['u']+h['e']*X+h['uy']*Y],
                        order=3,mode='mirror',prefilter=False)
    gc=val-val.mean()
    rhs=gc*(np.linalg.norm(fc)/np.linalg.norm(gc))-fc
    Z=np.column_stack([I,fc,A*gx,A*gy,B*gx,B*gy,C*gx,C*gy])
    def solve(k):
        z=Z[:,:k]
        b,err,rank,_=lstsq(z,rhs,lapack_driver='gelsy')
        if rank<k:raise ValueError('QR 秩不足')
        return b
    lo,hi=solve(8),solve(22)
    r=rhs-Z[:,:8]@lo
    a=np.zeros(8)
    a[3]=(1+h['e'])/R;a[6]=h['uy']/R
    low=np.linalg.norm(lstsq(Z[:,:8].T,a,lapack_driver='gelsy')[0])
    se=low*np.linalg.norm(r)/np.sqrt(len(fc)-8)
    delta=a@(lo-hi[:8])
    high=np.linalg.norm(lstsq(Z.T,np.pad(a,(0,14)),lapack_driver='gelsy')[0])
    return dict(condition=np.linalg.cond(Z),column_condition=np.linalg.cond(Z/np.linalg.norm(Z,axis=0)),
                delta=delta,cuda=h['delta'],gap=abs(delta-h['delta']),se_qr=se,se_cuda=h['se'],
                se_gap=abs(se-h['se']),ratio=high/low)
def inspect(name,f,g,x,y,s,masks,total=72,check_iter=False):
    with Tracker(f,x,y,'residual') as tr:b=tr.frame(g,s,keep=True)
    with Tracker(f,x,y,'selected') as tr:sel=tr.frame(g,s,keep=True)
    valid=b['status']==0
    coeff=spline_filter(g,order=3,mode='mirror')
    rng=np.random.default_rng(137)
    if check_iter:
        with Tracker(f,x,y,'iterative') as tr:q=tr.frame(g,s,keep=True)
        with Tracker(f,x,y,'quadratic') as tr:q2=tr.frame(g,s,keep=True)
    masks=dict(masks)
    if np.any(sel['selected']):masks['chosen']=sel['selected']==1
    for key,m in masks.items():
        idx=np.flatnonzero(valid&m)
        for j,i in enumerate(rng.choice(idx,min(total,len(idx)),replace=False)):
            a={k:v[i] for k,v in b.items()}
            gap2=gap3=''
            if check_iter and j<10:
                for order,d in [(3,q),(2,q2)]:
                    if d['status'][i]:continue
                    h,steps=iterate(f,coeff,x[i],y[i],a,order)
                    target=np.array([d[k][i] for k in ['u','e','uy','v','vx','vy']])
                    np.testing.assert_allclose(h,target,atol=1.e-10,rtol=0)
                    assert d['steps'][i]==steps
                    if order==2:gap2=float(abs(h-target).max())
                    else:gap3=float(abs(h-target).max())
            yield dict(case=name,group=key,id=i,x=x[i],y=y[i],max_Q=gap2,max_C=gap3,**qr(f,coeff,x[i],y[i],a))

def matrix(dp):
    # 用二维多项式卷积逐项组成幂次基，再取总次数不大于阶次的项。
    n=dp.shape[1]
    axes=tuple(AXES[:,:n])
    a,b=np.zeros((2,4,4))
    a[axes]=dp[0]/R;b[axes]=dp[1]/R
    a[1,0]+=1;b[0,1]+=1
    cols=[]
    for i,j in zip(*axes):
        w=np.zeros((4,4));w[0,0]=1
        for k in range(i):w=convolve2d(w,a)[:4,:4]
        for k in range(j):w=convolve2d(w,b)[:4,:4]
        cols.append(w[axes])
    return np.stack(cols,axis=1)
def iterate(f,c,x,y,h,order):
    fc,gx,gy=design(f,x,y)
    bs=BS[:,:6 if order==2 else 10]
    J=np.column_stack([bs*gx,bs*gy])
    p=np.zeros((2,bs.shape[1]))
    p[:,:3]=[[h['u'],h['e']*R,h['uy']*R],[h['v'],h['vx']*R,h['vy']*R]]
    unit=np.zeros_like(p)
    unit[0,1]=R;unit[1,2]=R
    for it in range(1,31):
        u,v=p@bs.T
        obs=map_coordinates(c,[y+Y+v,x+X+u],order=3,mode='mirror',prefilter=False)
        gc=obs-obs.mean()
        rhs=gc*(np.linalg.norm(fc)/np.linalg.norm(gc))-fc
        inc=lstsq(J,rhs,lapack_driver='gelsy')[0].reshape(p.shape)
        if np.linalg.norm(inc)<1e-4:
            return (p[:,:3]/[1,R,R]).ravel(),it
        p=np.linalg.solve(matrix(inc),(p+unit).T).T-unit
    raise ValueError('超过迭代次数')

def qr_cases():
    from external_tests import seeds,axis_field,image
    from zipfile import ZipFile
    for k in ['Sample14_L5','Sample15_K250','Star6_deformed']:
        f,g,x,y,s,*_=inputs(k)
        yield from inspect(k,f,g,x,y,s,{'grid':np.ones(len(x),bool)},check_iter=True)
    for lab,n,key,f,g,u,e in buaa():
        if lab=='texture' and n==1 and key.endswith(('/05.bmp','/10.bmp')):
            y,x=np.mgrid[30:471:10,30:471:10].reshape(2,-1)
            yield from inspect('BUAA1_'+str(u),f/255.,g/255.,x,y,start(f,g,x,y,lab),{'valid':np.ones(len(x),bool)})
    x,y=grid()
    for lab,n,k,p,b,f,g in image_pairs(31001):
        if lab not in ['cross','band30','uniform','step'] or n!=4:continue
        yield from inspect(lab,f/255.,g/255.,x,y,np.zeros((len(x),2)),{'grid':np.ones(len(x),bool)},check_iter=True)
    with ZipFile(ROOT/'external/1312836/1e-1mac01.zip') as arc:
        names=sorted(k for k in arc.namelist() if k.endswith('.png'))
        f,g=[image(arc,names[i]) for i in [120,121]]
    x,y=[a.ravel() for a in np.meshgrid(np.arange(490,1261,10),np.arange(220,421,10))]
    all_mask=np.ones(len(x),bool)
    yield from inspect('AA120',axis_field(f),axis_field(g),x,y,seeds(f,g,x,y,all_mask),{'grid':all_mask})
    src=Case('CLOVER70')
    with np.load(OUT/'clover70.npz') as ref:
        yield from inspect('CLOVER70',src.convert(src.f,'double'),src.convert(src.g,'double'),
            src.x,src.y,src.seed,{'rim':ref['ring']&ref['ok'],'old':ref['old']&ref['ok']},total=96)
def errors(meta,a,b,mask=None):
    if mask is None:mask=np.ones(len(a['status']),bool)
    ok=mask&(a['status']==0)&(b['status']==0)
    data=dict(**meta,n=mask.sum(),n_valid=ok.sum(),status_diff=np.sum(mask&(a['status']!=b['status'])),
                mask_diff=np.sum(mask&(a['selected']!=b['selected'])),chosen=(a['selected']*mask).sum())
    for name in ['u','v','e','out','se','steps']:
        err=a[name][ok]-b[name][ok]
        data[name+'_max']=abs(err).max()
        data[name+'_rms']=rmse(err)
        data[name+'_p99']=np.percentile(abs(err),99)
    if 'et' in a:
        data.update(primary_rmse_ue=rmse(a['out'][ok]-a['et'][ok])*1e6,
                    test_rmse_ue=rmse(b['out'][ok]-a['et'][ok])*1e6)
    else:data.update(primary_rmse_ue='',test_rmse_ue='')
    return data
def precision_cases():
    for case in public_cases():
        f,g,x,y,seed,*_=inputs(case)
        a=public(case)
        for tag,settings in [('mixed',dict(precision='mixed')),('OpenMP',dict(threads=24))]:
            with Tracker(f,x,y,**settings) as tr:
                b=tr.frame(g,seed)
                row=errors(dict(series='iDICs',case=case,mode=tag,seed='',noise=''),a,b)
                if tag=='OpenMP':
                    assert row['mask_diff']==row['status_diff']==0 and row['out_max']<2e-10
                yield row
    x,y=grid()
    for s in SEEDS:
        for (name,n,k,p,b,f,g),(meta,a) in zip(image_pairs(s),saved(s)):
            assert name==meta['case'] and n==meta['noise']
            for tag,settings in [('mixed',dict(precision='mixed')),('OpenMP',dict(threads=24))]:
                with Tracker(f/255.,x,y,**settings) as tr:
                    b=tr.frame(g/255.,np.zeros((len(x),2)))
                    row=errors(dict(series='controlled',case=name,mode=tag,seed=s,noise=n),a,b)
                    if tag=='OpenMP':assert row['mask_diff']==row['status_diff']==0 and row['out_max']<2e-10
                    yield row
    src=Case('CLOVER70')
    with Tracker(src.convert(src.f,'double'),src.x,src.y) as tr:
        a=tr.frame(src.convert(src.g,'double'),src.seed,mincc=.90,keep=True)
    for tag,settings in [('mixed',dict(precision='mixed')),('OpenMP',dict(threads=24))]:
        prec=settings.get('precision','double')
        with Tracker(src.convert(src.f,prec),src.x,src.y,**settings) as tr:
            b=tr.frame(src.convert(src.g,prec),src.seed,mincc=.90)
            yield errors(dict(series='CLOVER',case=src.name,mode=tag,seed='',noise=''),a,b,src.use)

def edge_cases():
    # 初值无效、纹理常数、三次秩亏、并列排序、越界和零预算。
    size=91
    yy,xx=np.mgrid[0:size,0:size].astype(float)
    xx=(xx-45)/45;yy=(yy-45)/45
    rng=np.random.default_rng(51)
    f=rng.uniform(.15,.85,(size,size))
    y,x=np.mgrid[25:66:10,25:66:10].reshape(2,-1)
    seed=np.zeros((len(x),2))
    bad=seed.copy();bad[3,1]=np.nan;bad[7]=[0,300]
    poly=.5+.1*(xx**3+yy**3-.2*xx*yy+.1*xx*xx+.5*yy+xx*xx*yy)
    cases={}
    small=np.zeros((29,29))
    ty,tx=np.mgrid[12:17:2,12:17:2].reshape(2,-1)
    try:
        with Tracker(small,tx,ty,r=10):pass
    except RuntimeError:pass
    else:raise AssertionError('镜像延拓边界')
    for threads in [0,24]:
        with Tracker(f,x,y,threads=threads) as tr:
            z=tr.frame(f,seed,cap=0,keep=True)
            assert (z['status']==0).all() and z['selected'].sum()==0 and abs(z['out']).max()<1.e-14
            assert np.all(tr.frame(np.ones_like(f),seed)['status']==3)
            z=tr.frame(f,bad)
            assert (z['status'][[3,7]]==2).all() and (z['status']!=0).sum()==2
            for kw in [{'cap':-1.},{'tau':0},{'mincc':1.01}]:
                try:tr.frame(f,seed,**kw)
                except ValueError:continue
                raise AssertionError(kw)
        with Tracker(f*0,x,y,threads=threads) as tr:assert np.all(tr.frame(f,seed)['status']==1)
        with Tracker(poly,x,y,'residual',threads=threads) as tr:
            z=tr.frame(poly,seed)
            cases['rank_fail_'+str(threads)]=(z['status']==6).sum()
            assert cases['rank_fail_'+str(threads)]>0
    np.testing.assert_array_equal(choose(np.array([2.,1.,np.nan,1.,0.]),2),[True,True,False,False,False])
    x,y=grid()
    f=next(t for t in image_pairs(31001) if t[0]=='cross')
    with Tracker(f[-2]/255.,x,y) as tr:
        tests=[]
        for b in [0,.02,.20,1.,.2,.02]:
            z=tr.frame(f[-1]/255.,np.zeros((len(x),2)),cap=b,keep=True)
            assert z['selected'].sum()<=int(b*len(x))
            tests.append(z['out'])
        np.testing.assert_array_equal(tests[1],tests[-1])
        np.testing.assert_array_equal(tests[2],tests[-2])
    return cases
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('modes',nargs='*',default=['checks','precision','qr'])
    g=a.parse_args().modes
    if 'checks' in g:
        dump('edge_checks.json',edge_cases())
        print('edge cases passed',flush=True)
    if 'precision' in g:
        write('precision.csv',precision_cases())
        print('precision passed',flush=True)
    if 'qr' in g:
        rows=list(qr_cases())
        write('qr.csv',rows)
        print('QR',len(rows),max(x['gap'] for x in rows),max(x['se_gap'] for x in rows),flush=True)
