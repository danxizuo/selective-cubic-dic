"""固定额外拟合次数，比较排序方法。理论最优顺序只用于事后检查。"""
from .common import *
from .scores import interior,classic,CAPS
from .collect import saved,public,SEEDS,public_cases
from .estimator import policy,choose,replay,shapes,predictors
from scipy.ndimage import median_filter

def square_change(info,a):
    ok=interior(a)&(a['status_res']==0)
    terms=policy(a,mask=a['status']==0)
    cheap=replay(a,terms,0)[0]
    full=replay(a,terms,dense=True)[0]
    active=ok&(terms['weight']>0)
    assert np.all(active==(terms['weight']>0))
    base=(cheap-a['et'])*1e6
    step=(full-cheap)*1e6
    benefit=-step*(2*base+step)
    p=terms['pred'];w=terms['weight']
    ny,nx=shapes(a)
    v=a['e'].reshape(ny,nx)
    xy=(v[2:,2:]-v[:-2,2:]-v[2:,:-2]+v[:-2,:-2])/4
    curv=np.pad(np.diff(v,2,axis=0)[:,1:-1]**2+np.diff(v,2,axis=1)[1:-1,:]**2+2*xy**2,1).ravel()
    sp=predictors(a,mask=a['status']==0)['sp'].ravel()
    z2=p**2/np.maximum(sp*sp,1e-30)
    # 全部方法都使用同样的门限、收缩和候选集，每次恰好取 k 个候选点。
    for b in CAPS[1:]:
        result,sel=replay(a,terms,b/100)
        assert np.all(~sel|active)
        k=int(sel.sum())
        count=int(active.sum())
        rankings={'proposed':terms['priority'],'abs_pred':p*p,'weighted':(w*p)**2,
                  'hessian':curv,'normalized':z2,'oracle':benefit}
        err0=np.mean(base[ok]**2)
        def row(method,gain,positive):
            return dict(**info,cap=b,k=k,candidates=count,method=method,n=ok.sum(),
                        base_mse=err0,ms_gain=gain/ok.sum(),mse=err0-gain/ok.sum(),
                        helped=positive,rms=np.sqrt(max(0,err0-gain/ok.sum())))
        for name,order in rankings.items():
            indexes=np.flatnonzero(active)
            chosen=indexes[np.argsort(-order[indexes],kind='stable')[:k]]
            q=row(name,benefit[chosen].sum(),np.count_nonzero(benefit[chosen]>0))
            if name=='proposed':
                np.testing.assert_allclose(q['rms'],1e6*rmse((result-a['et'])[ok]),rtol=1e-12)
                assert sel[chosen].all()
            yield q
        for label,m in [('random_active',active),('random_valid',ok)]:
            rate=k/max(m.sum(),1)
            yield row(label,rate*benefit[m].sum(),rate*(benefit[m]>0).sum())

def key_rows(case):
    a=public(case)
    u=a['e']
    x=a['x'];y=a['y']
    ok=a['status']==0
    params=policy(a,mask=ok)
    cheap=replay(a,params,0)[0]
    for b in (2,20):
        _,m,w=classic(a,b/100)
        field,sel=replay(a,params,b/100)
        for name,est,mask,baseline in [('strip',u+np.where(m,w*a['de'],0),m,u),('proposed',field,sel,u),
                                       ('extra',field,sel,cheap)]:
            for domain,use in [('grid',ok),('halo',interior(a)&ok)]:
                change=((est-a['et'])**2-(baseline-a['et'])**2)*1e12
                for t in np.unique(x):
                    batch=(x==t)&use
                    if not batch.any():continue
                    picked=batch&mask
                    yield dict(case=case,cap=b,method=name,domain=domain,row=t,n=batch.sum(),
                        selected=picked.sum(),total=use.sum(),truth=np.mean(a['et'][batch])*1e6,
                        baseline=1e6*np.mean(baseline[batch]),mean=1e6*np.mean(est[batch]),
                        before=rmse((baseline-a['et'])[batch])*1e6,after=rmse((est-a['et'])[batch])*1e6,
                        delta_global=change[batch].sum()/use.sum(),worse=(picked&(change>0)).sum(),
                        better=(picked&(change<0)).sum(),selected_delta_global=change[picked].sum()/use.sum())

def checks():
    for case in public_cases():
        a=public(case)
        b=v2points(case)
        m,s,w=classic(a)
        np.testing.assert_array_equal(s,b['selected'].astype(bool))
        np.testing.assert_allclose((w*s*a['de']),b['q'],atol=5.e-12,rtol=0)
        terms=policy(a,mask=a['status']==0)
        sp=predictors(a,mask=a['status']==0)['sp'].ravel()
        low=abs(terms['pred'])<=1.5*sp
        mask=a['selected'].astype(bool)
        yield dict(case=case,n=len(m),old_count=s.sum(),count=mask.sum(),below_center_cut=(low&mask).sum(),
                   zero=(mask&(terms['pred']==0)).sum(),eligible=(terms['weight']>0).sum(),
                   changes=(abs(a['out']-a['e'])>1e-12).sum(),old_max=abs(w*s*a['de']-b['q']).max())

def main():
    write('selection_check.csv',checks())
    write('k250_rows.csv',key_rows('Sample15_K250'))
    write('rank_public.csv',(q for case in public_cases() if case.startswith(('Sample14','Sample15'))
              for q in square_change(dict(case=case),public(case))))
    rows=[]
    for seed in SEEDS:
        for info,a in saved(seed):rows.extend(square_change(info,a))
    write('rank.csv',rows)
if __name__=='__main__':main()
