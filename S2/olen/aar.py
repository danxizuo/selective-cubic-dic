"""Hu 等的一阶重算平均。用逐像素 DIC 位移拟合，并在公共网格上另行计算斜率。"""
from .common import *
from .collect import image_pairs,public,saved,SEEDS
from .tracker import Tracker
from .estimator import shapes,plane
from .scores import values
from scipy.ndimage import minimum_filter
import cv2
import argparse
cv2.setNumThreads(1)
R=15
ORDER=((2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3))

def basis(r):
    t=np.arange(-r,r+1,dtype=float)
    return [np.ones_like(t),t,t**2-np.mean(t**2),t**3-np.mean(t**4)/np.mean(t**2)*t]

def average(u,e,ey,good,ind,r=R):
    """ind 指待输出网格在逐像素数组中的索引。es 在待输出像素的中心子区上算。"""
    p=basis(r)
    n=(2*r+1)**2
    valid=minimum_filter(good,size=4*r+1,mode='constant',cval=0)
    def filt(a,kx,ky):
        return cv2.sepFilter2D(a,cv2.CV_64F,kx,ky,borderType=cv2.BORDER_CONSTANT)
    def back(a,i,j):
        return filt(a,p[i][::-1],p[j][::-1])/n
    u,e,ey=[np.where(good,a,0.) for a in (u,e,ey)]
    z=back(u,0,0)+back(e,1,0)+back(ey,0,1)
    coeff=[];design=[]
    for i,j in ORDER:
        c=filt(u,p[i],p[j])/((p[i]@p[i])*(p[j]@p[j]))
        coeff.append(c[ind]);design.append(np.outer(p[j],p[i]).ravel())
        z+=back(c,i,j)
    mat=np.array(design)
    c=np.array(coeff).T
    es=np.concatenate([abs(c[i:i+512]@mat).mean(1) for i in range(0,len(c),512)])
    return np.where(valid[ind],z[ind],np.nan),es,valid[ind]

def check():
    """对三次位移场先直接做仿射投影。式 (20) 和重叠平均应复原原位移。"""
    y,x=np.mgrid[-37:38,-38:39]
    u=.01*x-.003*y+1e-3*x*y+3e-5*x**3+1e-4*x*y**2-3e-5*x*x*y-2e-4*y*y
    m2,m4=[np.mean(basis(R)[1]**k) for k in (2,4)]
    center=u+m2*(9e-5*x+1e-4*x-3e-5*y-2e-4)
    ex=.01+1e-3*y+9e-5*x*x+1e-4*y*y-6e-5*x*y+3e-5*m4/m2+1e-4*m2
    ey=-.003+1e-3*x+2e-4*x*y-3e-5*x*x-4e-4*y-3e-5*m2
    ind=np.where((abs(x)<8)&(abs(y)<7))
    ar,es,ok=average(center,ex,ey,np.ones_like(x,dtype=bool),ind)
    assert ok.all()
    np.testing.assert_allclose(ar,u[ind],rtol=0,atol=2e-13)
    direct=[]
    for a,b in zip(*ind):
        sl=np.s_[a-R:a+R+1,b-R:b+R+1]
        direct.append(abs(center[a,b]+ex[a,b]*(x[sl]-x[a,b])+ey[a,b]*(y[sl]-y[a,b])-u[sl]).mean())
    np.testing.assert_allclose(es,direct,atol=1e-13,rtol=0)
    return dict(n=len(es),max_u=float(abs(ar-u[ind]).max()),max_es=float(abs(es-direct).max()))

def evaluate(f,g,a,info,seed=None):
    # 在中心输出网格之外留出两层完整子区。图像边缘另留梯度与样条所需的像素。
    x,y=a['x'],a['y']
    lo=max(x.min()-2*R,17)
    hi=min(x.max()+2*R,f.shape[1]-18)
    bt=max(y.min()-2*R,17)
    tp=min(y.max()+2*R,f.shape[0]-18)
    yy,xx=np.mgrid[bt:tp+1,lo:hi+1]
    initial=np.zeros((xx.size,2))
    if seed is not None:
        initial[:,0]=np.interp(xx.ravel(),np.unique(x),seed[:len(np.unique(x)),0])
    with Tracker(f,xx.ravel(),yy.ravel(),'affine') as tr:
        z=tr.frame(g,initial)
        dense_ms=tr.times[-1]
    good=z['status'].reshape(xx.shape)==0
    ind=(y-bt,x-lo)
    u,e,ey=[z[k].reshape(xx.shape) for k in ('u','e','uy')]
    ar,es,valid=average(u,e,ey,good,ind)
    aar=np.where(valid,np.where(es>=.02,ar,u[ind]),np.nan)
    shape=shapes(a)
    shared=np.zeros(shape,dtype=bool)
    shared[3:-3,3:-3]=True
    shared=shared.ravel()&(a['status']==0)&(a['status2']==0)&(a['status3']==0)&(a['status_res']==0)
    disp={'A':a['u'],'Q':a['u2'],'C-iter':a['u3'],'AR':ar,'AAR':aar}
    fields=values(a)
    result={k:fields[k] for k in ('A','A-V3','A-CD','Q','Q-CD','Q-V3','proposed','field','dense','C-iter')}
    for key,m in [('AAR',aar),('AR',ar)]:
        result[key+'-V3']=plane(m.reshape(shape),10).ravel()
        result[key+'-CD']=np.gradient(m.reshape(shape),10,axis=1).ravel()
    use=shared&np.isfinite(np.stack(list(result.values()))).all(axis=0)
    if (seed is None and use.sum()!=375) or not use.any():raise ValueError((info,use.sum(),good.mean()))
    row=dict(**info,h_dense=1,requested=good.size,failed=(~good).sum(),common=use.sum(),
             triggered=(use&(es>=.02)).sum(),ic_ms=dense_ms)
    for key,v in disp.items():row['px_'+key]=rmse((v-a['ut'])[use])
    for key,v in result.items():row['ue_'+key]=1e6*rmse((v-a['et'])[use])
    return row

def main(controls=True,bench=True):
    dump('aar_check.json',check())
    if controls:
        rows=[]
        for seed in SEEDS:
            path=CACHE/f'aar_{seed}.json'
            if not path.exists():
                group=[]
                for (name,n,k,p,b,f,g),(info,a) in zip(image_pairs(seed),saved(seed)):
                    assert name==info['case'] and n==info['noise']
                    group.append(evaluate(f/255.,g/255.,a,info))
                dump(path.name,group,CACHE)
            rows.extend(json.loads(path.read_text()))
            print('AAR',seed,len(rows),flush=True)
        write('aar.csv',rows)
    if bench:
        from benchmark import inputs
        from .collect import public_cases
        cases=[s for s in public_cases() if s.startswith(('Sample14','Sample15'))]
        rows=[]
        for case in cases:
            f,g,x,y,s,*_=inputs(case)
            row=evaluate(f,g,public(case),dict(case=case),s)
            rows.append(row)
            print(case,row['common'],row['failed'],flush=True)
        write('aar_public.csv',rows)

if __name__=='__main__':main()
