"""基准图像的 GPU 求解、CPU 逐点检查、误差分解和计时。"""
import json
import platform
import subprocess
from time import perf_counter
from strain_study import (OUT,GATE,STEP,original,strategies,metrics,cpu_fields,features,support,choose)
from gpu import Tracker,TIMES,MODES
from DIC_Challenge_2D.load_pair import load_pair
import numpy as np
from scipy.ndimage import spline_filter

def threshold():
    return json.loads((OUT/'calibration.json').read_text())['tau']

def inputs(case):
    f,g,truth,meta=load_pair(case)
    if case.startswith('Sample3'):
        xs=ys=np.arange(30,481,10)
    elif case.startswith('Sample14'):
        xs,ys=np.arange(50,2000,10),np.arange(160,421,10)
    else:
        f,g=f.T,g.T
        if case.startswith('Sample15'):
            xs,ys=np.arange(50,941,10),np.arange(700,1300,10)
        else:
            xs,ys=np.arange(40,461,10),np.arange(40,f.shape[0]-40,10)
    f,g=[np.ascontiguousarray(v,dtype=float)/255 for v in (f,g)]
    x,y=[v.ravel() for v in np.meshgrid(xs,ys)]
    start=perf_counter()
    seed=initial_guess(case,f,g,x,y)
    init_ms=(perf_counter()-start)*1000
    return f,g,x,y,seed,init_ms,truth,meta

def initial_guess(case,f,g,x,y):
    seed=np.zeros((len(x),2))
    if case.startswith('Sample15'):
        xs,ys=np.unique(x),np.unique(y)
        # 与原程序使用同样的条带与整像素偏移。
        for i in xs:
            ref=f[ys[0]:ys[-1]+1:4,i-10:i+11].ravel()
            obs=np.array([g[ys[0]:ys[-1]+1:4,i+j-10:i+j+11].ravel() for j in range(-14,15)])
            seed[x==i,0]=np.argmax(original.d.normal(obs)@original.d.normal(ref[None,:])[0])-14
    return seed

def evaluate_truth(case,x,truth,meta):
    if truth is not None:
        axis='x' if case.startswith('Sample14') else 'y'
        key=axis+'_ref_px'
        j=np.searchsorted(truth[key],x)
        assert np.array_equal(truth[key][j],x) and np.all(truth['valid'][j]==1)
        return dict(et=truth['e'+axis*2+'_challenge'][j],ut=truth['u_ref_px' if axis=='x' else 'v_ref_px'][j])
    if case.endswith('_noise') or case.startswith('Sample3'):
        return dict(et=np.zeros(len(x)),ut=np.full(len(x),float(meta['u_nominal_px'])),
                    vt=np.full(len(x),float(meta['v_nominal_px'])))
    return {}

def timed(case,engine,g,seed,tau,warm,repeat):
    for i in range(warm): engine.frame(g,seed,tau)
    rows=[]
    for i in range(repeat):
        b=engine.frame(g,seed,tau)
        rows.append(dict(case=case,method=engine.mode,trial=i,**dict(zip(TIMES,engine.times))))
    times=np.array([[row[k] for k in TIMES] for row in rows])
    summary=dict(case=case,method=engine.mode,width=g.shape[1],height=g.shape[0],points=engine.n,
                 warmup=warm,repeats=repeat,**engine.prep,**dict(zip(TIMES,np.median(times,axis=0))),
                 p10_ms=np.percentile(times[:,-1],10),p90_ms=np.percentile(times[:,-1],90),
                 selected=int(b['selected'].sum()),failed=int((b['status']!=0).sum()))
    return {k:v.copy() for k,v in b.items()},summary,rows

def amplitudes(case,x,y,ev,valid,m):
    for col in np.unique(y):
        period=10+(290 if case.startswith('Star6') else 140)*(col+1)/(4000 if case.startswith('Star6') else 2000)
        mask=(y==col)&valid
        if period<40 or mask.sum()<12: continue
        phase=2*np.pi*x[mask]/period
        X=np.column_stack((np.ones(mask.sum()),np.cos(phase),np.sin(phase)))
        fit=np.linalg.lstsq(X,ev[mask],rcond=None)[0]
        yield dict(case=case,method=m,x_px=col,period_px=period,n=int(mask.sum()),amplitude_ratio=np.linalg.norm(fit[1:])/.05)

def compare(case,warm,repeat,tau):
    f,g,x,y,seed,init_ms,truth,meta=inputs(case)
    measurements={};timings=[];raw=[]
    for m in MODES:
        with Tracker(f,x,y,m) as engine:
            b,summary,rows=timed(case,engine,g,seed,tau,warm,repeat)
        measurements[m]=b
        timings.append(dict(summary,init_once_ms=init_ms))
        raw+=rows
    ok=np.logical_and.reduce([v['status']==0 for v in measurements.values()])
    first,second,focus,all3=[measurements[m] for m in MODES]
    a=dict(x=x,y=y,u=first['u'],v=first['v'],e=first['e'],n1=first['steps'],se=first['se'],
           u2=second['u'],v2=second['v'],e2=second['e'],n2=second['steps'],de=all3['delta'],
           q=focus['corrected'],w=focus['weight'],selected=focus['selected'].astype(bool),
           common_valid=ok,initial=seed[:,0],zncc=first['zncc'])
    for m,b in measurements.items():a['status_'+m]=b['status'].astype('i1')
    checks=dict(case=case,total=len(x),valid=int(ok.sum()),failed=int((~ok).sum()))
    if case in original.CASES:
        ref=np.load('replication/'+case+'.npz')
        local=np.load('runs/cpu/'+case+'.npz')
        for k in ref.files:
            np.testing.assert_allclose(local[k],ref[k],atol=1e-9,rtol=1e-10)
        for k in ('x','y','initial','u','u2','e','e2','de','n1','n2','common_valid'):
            v=ref[k]
            np.testing.assert_allclose(a[k],v,atol=1e-9,rtol=1e-10)
            checks['max_'+k]=np.max(abs(v.astype(float)-a[k]))
        cpu=cpu_fields(f,spline_filter(g),x,y,seed)
        a['sd']=cpu['sd']
        checks['max_se']=np.max(abs(cpu['se']-a['se']))
        np.testing.assert_allclose(a['se'],cpu['se'],atol=1e-10)
        _,mask,q=next(t for t in strategies(cpu,tau) if t[0]=='cluster')
        checks['mask_diff']=np.sum(mask!=a['selected'])
        checks['max_q']=np.max(abs(q-a['q']))
        np.testing.assert_array_equal(mask,a['selected'])
        np.testing.assert_allclose(q,a['q'],atol=1e-10)
    else:
        a['sd']=np.zeros(len(x))
    a.update(evaluate_truth(case,x,truth,meta))
    if 'et' in a: ok &= np.isfinite(a['et'])&np.isfinite(a['ut'])
    np.savez_compressed(OUT/'points'/(case+'.npz'),**a)
    stats=[];waves=[];budget=[]
    for m,mask,q in strategies(a,tau):
        if m=='noise' and case not in original.CASES: continue
        if m=='cluster':
            q=a['q'];mask=a['selected']
        if 'et' in a:
            rec=metrics(case,m,a,mask,q,ok)
            disp=second if m=='quadratic' else first
            du=(disp['u']-a['ut'])**2
            if 'vt' in a:du+=(disp['v']-a['vt'])**2
            rec['disp_rmse_px']=np.sqrt(np.mean(du[ok]))
            rec['alt_rmse_ue']=''
            if case.startswith('Sample15'):
                rec['alt_rmse_ue']=np.sqrt(np.mean((a['e']+q-truth['dv_dY_interp'][x])[ok]**2))*1e6
            rec['std_ue']=np.std((a['e']+q)[ok],ddof=1)*1e6
            stats.append(rec)
        else:
            waves.extend(amplitudes(case,x,y,a['e']+q,ok,m))
    if case.startswith(('Sample14','Sample15')):
        for pct in (0,2,5,10,15,20):
            for m,s,q in strategies(a,tau,pct/100):
                if m in ('legacy','cluster'):
                    budget.append(dict(metrics(case,m,a,s,q,ok),cap_pct=pct))
    print(case,checks['valid'],int(a['selected'].sum()),'max_q',checks.get('max_q','-'),flush=True)
    return timings,raw,[checks],stats,waves,budget

if __name__=='__main__':
    (OUT/'points').mkdir(exist_ok=True)
    cases=original.CASES+[f'Sample3_{i:03}' for i in range(11)]+['Star6_deformed','Star6_noise']
    keys=['timing','trials','agreement','metrics','amplitudes','budget']
    results={k:[] for k in keys}
    (OUT/'hardware.txt').write_text(platform.platform()+'\n'+subprocess.check_output(
         ['nvidia-smi','--query-gpu=name,driver_version,memory.total,compute_cap','--format=csv']).decode()+
         subprocess.check_output(['nvcc','--version']).decode(),encoding='utf8')
    # 先加载 CUDA，避免把首次建立上下文的时间计入固定参考图准备。
    f,g,x,y,seed,*_=inputs('Sample14_L5')
    with Tracker(f,x,y) as a:a.frame(g,seed,threshold())
    for c in cases:
        for k,chunk in zip(keys,compare(c,5,30,threshold())):
            results[k]+=chunk
    for k,rows in results.items():
        original.write_csv(OUT/(k+'.csv'),rows)
