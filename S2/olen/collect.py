"""先求解图像再评估。按种子保存缓存。每个方法的失败状态单独保留。"""
from .common import *
from .tracker import Tracker
from .scenes import SEEDS,CASES,NOISE,grid,Texture
from .estimator import policy,replay
import argparse

def image_pairs(seed,sweep=False):
    with np.load(CACHE/f'scene_{seed}.npz') as z:
        for name in (('step','step35','band0','band45') if sweep else CASES):
            for n in ([2] if sweep else NOISE):
                for k in range(10 if sweep else 1):
                    yield name,int(n),k,float(z['phase']),float(z['blur']),z[f'f{int(n)}'],z[f'{name}_{int(n)}_{k}']

def fit(f,g,x,y,seed,rad=15,*,modes=('selected','residual','quadratic','iterative'),precision='double',mincc=-1.,cap=.2):
    result={}
    for mode in modes:
        with Tracker(f,x,y,mode,r=rad,precision=precision) as tr:
            z=tr.frame(g,seed,cap=cap,mincc=mincc)
        if mode=='selected':
            result.update(z)
        elif mode=='affine':
            result.update({k:z[k] for k in ('u','v','e','status','steps','se')})
        elif mode=='residual':
            result.update(de=z['delta'],status_res=z['status'])
            if 'selected' in result:
                idx=(result['selected']>0)&(result['status']==0)
                np.testing.assert_allclose(z['delta'][idx],result['delta'][idx],atol=1.e-11,rtol=0)
        else:
            suffix={'iterative':'3','quadratic':'2'}[mode]
            for key in ['u','v','e','status','steps']:
                result[key+suffix]=z[key]
    return result

def bounds(mask):
    return int(np.sum(mask)),int(len(mask)-np.sum(mask))

def check_numpy(a,r,h,cc=-1.,cap=.20):
    mask=(a['status']==0)&(a['zncc']>=cc)
    params=policy(a,r,h,mask)
    out,selected=replay(a,params,cap)
    np.testing.assert_array_equal(a['selected'].astype(bool),selected)
    np.testing.assert_allclose(a['out'][mask],out[mask],rtol=0,atol=2e-10)
    return float(np.max(abs(a['out'][mask]-out[mask]))) if mask.any() else 0.

def cachefile(seed,r,h):
    return CACHE/f'fits_{seed}_r{r}_h{h}.npz'

def run_seed(seed,r,h,sweep,force=False):
    path=cachefile(seed,r,h)
    if path.exists() and not force:return
    x,y=grid(h)
    initial=np.zeros((len(x),2))
    data={}
    modes=['selected','residual']
    if not sweep:
        modes+=['quadratic']
        if h==10 and r==15:modes.append('iterative')
    for case,noise,k,phase,blur,f,g in image_pairs(seed,sweep):
        a=fit(f/255.,g/255.,x,y,initial,r,modes=modes)
        if r==15 and h==10:
            diff=check_numpy(dict(a,x=x,y=y),r,h)
            a.update(diff=diff)
        stored='u v e se se_old steps status selected pred weight mix gauge priority coherence energy out de status_res u2 v2 e2 status2 steps2 u3 v3 e3 status3 steps3 diff'.split()
        data.update({f'{case}_{noise}_{k}_{name}':a[name] for name in stored if name in a})
    np.savez(path,**data)

def saved(seed,r=15,h=10,sweep=False):
    x,y=grid(h)
    from .scenes import motion
    with np.load(cachefile(seed,r,h)) as data,np.load(CACHE/f'scene_{seed}.npz') as gen:
        phase=float(gen['phase'])
        blur=float(gen['blur'])
        for case in (('step','step35','band0','band45') if sweep else CASES):
            for noise in ([2] if sweep else NOISE):
                for k in range(10 if sweep else 1):
                    key=f'{case}_{int(noise)}_{k}_'
                    a={name[len(key):]:data[name] for name in data.files if name.startswith(key)}
                    assert a
                    off=k+.5 if sweep else None
                    u,v,e,*_=motion(x,y,case,phase,off)
                    info=dict(seed=seed,case=case,noise=int(noise),offset=off if sweep else '',phase=phase,blur=blur,r=r,h=h)
                    yield info,dict(a,x=x,y=y,ut=u,vt=v,et=e)

def named_grid(case,h):
    if case.startswith('Sample3'):
        xs=ys=np.arange(30,481,h)
    elif case.startswith('Sample14'):
        xs,ys=np.arange(50,2000,h),np.arange(160,421,h)
    elif case.startswith('Sample15'):
        xs,ys=np.arange(50,941,h),np.arange(700,1300,h)
    else:
        xs,ys=np.arange(40,461,h),np.arange(40,(3960 if case.startswith('Star6') else 1960),h)
    return tuple(a.ravel() for a in np.meshgrid(xs,ys))
def public(case,r=15,h=10,force=False):
    from benchmark import inputs,initial_guess,evaluate_truth
    path=CACHE/f'{case}_r{r}_h{h}.npz'
    if path.exists() and not force:
        with np.load(path) as z:return dict(z)
    f,g,_,_,_,_,truth,meta=inputs(case)
    x,y=named_grid(case,h)
    a=fit(f,g,x,y,initial_guess(case,f,g,x,y),r)
    a.update(evaluate_truth(case,x,truth,meta),x=x,y=y)
    if case.startswith('Sample15'):a['alternative']=truth['dv_dY_interp'][x]
    if r==15 and h==10:
        base=v2points(case)
        for k in ('x','y','u','v','e','e2','u2','de','common_valid'):
            if k=='common_valid':continue
            np.testing.assert_allclose(a[k],base[k],atol=2e-11,rtol=0)
    a['diff']=check_numpy(a,r,h)
    np.savez(path,**a)
    return a
def public_cases():
    from idics_pilot import CASES as group
    return group+[f'Sample3_{i:03}' for i in range(11)]+['Star6_deformed','Star6_noise']

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('groups',nargs='+',choices=['primary','sweep','scale','public'])
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    cfg=json.loads((OUT/'locked.json').read_text('utf8'))
    guards=json.loads((OUT/'guards.json').read_text('utf8'))['files']
    for p,h in cfg['files'].items():
        path=SRC/p
        if p in guards:
            assert sha(SRC/'locked_src'/p)==h,(p,'初始代码的校验值已改变')
            h=guards[p]
        assert sha(path)==h,(p,'已修改，请核对固定参数')
    for group in args.groups:
        if group=='public':
            for case in public_cases():
                for r in (15,10,20):
                    public(case,r,force=args.force)
                print(group,case,flush=True)
            continue
        for seed in (range(42001,42013) if group=='sweep' else SEEDS):
            if group=='scale':
                for r,h in [(10,10),(20,10),(15,5),(15,15)]:
                    run_seed(seed,r,h,False,args.force)
            else:run_seed(seed,15,10,group=='sweep',args.force)
            print(group,seed,flush=True)
