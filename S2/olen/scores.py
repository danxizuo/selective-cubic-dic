"""按图像计算误差，共同有效点按比较组单独统计。"""
from .common import *
from .collect import saved,SEEDS,public,public_cases
from .estimator import controls,policy,replay,choose,shapes
from scipy.signal import correlate2d
from scipy.ndimage import minimum_filter,median_filter,convolve
import argparse
V2_THRESHOLD=5.5157043244177865e-5
V2_Z=1.511865445055733
CAPS=(0,2,5,10,15,20)

def interior(a,width=1):
    ok=(a['status']==0).reshape(shapes(a))
    return minimum_filter(ok,2*width+1,mode='constant',cval=0).ravel() if width else ok.ravel()

def classic(a,cap=.2,rows=5,gsize=3,votes=3,s0=V2_THRESHOLD,tau=V2_Z):
    # 第一轮候选规则的精确重放。只用于原有 31/10 几何。
    e=a['e'].reshape(shapes(a));de=a['de']
    dx=np.diff(e,2,axis=1)/100
    dy=np.diff(e,2,axis=0)/100
    xy=(e[2:,2:]-e[2:,:-2]-e[:-2,2:]+e[:-2,:-2])/400
    curv=np.pad(np.sqrt(dx[1:-1,:]**2+dy[:,1:-1]**2+2*xy**2),1,mode='edge').ravel()
    p=-23.966666666666665*median_filter(np.pad(dx,((0,0),(1,1)),mode='edge'),size=(rows,1),mode='nearest').ravel()
    z2=(p/np.maximum(a['se_old'],1e-15))**2
    c=curv>s0
    strong=c&(z2>tau*tau)
    win=np.ones((gsize,gsize))
    count=convolve(strong.reshape(e.shape).astype(int),win,mode='constant').ravel()
    energy=convolve(np.where(strong,z2,0.).reshape(e.shape),win,mode='constant').ravel()
    w=np.where(count>=votes,1-count*tau**2/np.maximum(energy,1e-30),0)
    # 排序在所有计算点执行，评价再取共同域。
    n=int(cap*e.size)
    def ordered(priority,eligible):
        idx=np.flatnonzero(eligible)
        chosen=np.zeros(len(priority),bool)
        chosen[idx[np.argsort(-priority[idx],kind='stable')[:n]]]=True
        return chosen
    old=ordered(w*p*p,c&(w>0))
    simple=ordered(curv,c)
    return simple,old,w

def old_fields(a):
    raw=a['e']
    curv,old,w=classic(a)
    return {'curvature':raw+np.where(curv,a['de'],0),'previous':raw+np.where(old,w*a['de'],0)}

def proposed_fields(a,r=15,h=10):
    out={'A':a['e'],'proposed':a['out']}
    if 'de' in a:
        p=policy(a,r,h,a['status']==0)
        out['raw-C']=a['e']+a['de']
        out['blend']=p['base']
        out['field']=replay(a,p,0)[0]
        out['dense']=replay(a,p,dense=True)[0]
    if 'e2' in a:out['Q']=a['e2']
    if 'e3' in a:out['C-iter']=a['e3']
    return out

def fit_cubic(u,h):
    y,x=np.mgrid[-2:3,-2:3].reshape(2,-1)
    design=np.column_stack([np.ones(25),x,y,x*x,x*y,y*y,x**3,x*x*y,x*y*y,y**3])
    weights=np.linalg.pinv(design)[1].reshape(5,5)/h
    return correlate2d(u,weights,mode='same',fillvalue=np.nan).ravel()

def values(a,h=10,r=15):
    ok=a['status']==0
    out=proposed_fields(a,r,h)
    if 'e2' in a:ok=ok&(a['status2']==0)
    gauges=controls(a,h,ok)
    for tag,key in [('A','u'),('Q','u2')]:
        if key in a:
            gauges[tag+'-poly5']=fit_cubic(np.where(ok,a[key],np.nan).reshape(shapes(a)),h)
    if h==10 and r==15:out.update(old_fields(a))
    return {**out,**gauges}

def score(info,a,methods,ok,scope):
    truth=a['et']
    for key,z in methods.items():
        if not np.isfinite(z[ok]).all():raise ValueError((info,scope,key,'掩码不完整'))
        v=(z[ok]-truth[ok])*1e6
        yield dict(**info,scope=scope,method=key,n=ok.sum(),rmse=rmse(v),bias=np.mean(v),
                   med_abs=np.median(abs(v)),std=np.std(v,ddof=1) if v.size>1 else '',p95=np.percentile(abs(v),95))

def eligible(a):
    ok=(a['status']==0)
    for st in ('status2','status3','status_res'):
        if st in a:ok&=a[st]==0
    return ok

def main_methods(a,out):
    return {k:v for k,v in out.items() if k not in ('A-V5','A-V7','Q-V5','Q-V7','A-poly5','Q-poly5')}

def comparisons(info,a):
    out=values(a)
    # 正文主比较面向独立、具有完整 3x3 支持的一阶点。
    ok=interior(a)
    yield from score(info,a,{k:out[k] for k in ['A','A-V3','proposed']},ok,'primary')
    main=main_methods(a,out)
    same=ok&eligible(a)&np.isfinite(np.stack(list(main.values()))).all(0)
    yield from score(info,a,main,same,'common')
    whole={k:v for k,v in main.items() if '-' not in k or k in ('C-iter','raw-C')}
    yield from score(info,a,whole,eligible(a),'whole')
    chosen=same&(a['selected']==1)
    if chosen.any():
        yield from score(info,a,{k:main[k] for k in ['A','blend','field','proposed','raw-C']},chosen,'selected')

def selection(info,a):
    row=dict(**info,n=len(a['e']),interior=interior(a).sum(),picked=int(a['selected'].sum()),
        weight_positive=(a['weight']>0).sum(),direct_only=(a['mix']==1).sum(),gauge_only=(a['mix']==0).sum(),
        peak_diff=float(a.get('diff',0)))
    for st in ('status','status2','status3','status_res'):
        row[st+'_fail']=(a[st]!=0).sum() if st in a else ''
    return row

def replay_budgets(info,a):
    valid=interior(a)&(a['status_res']==0)
    p=policy(a,mask=a['status']==0)
    proxy=replay(a,p,0)[0]
    for pct in CAPS:
        cap=pct*.01
        field,sel=replay(a,p,cap)
        old_curv,old,w=classic(a,cap)
        for name,z,s in [('proposed',field,sel),('previous',a['e']+w*old*a['de'],old),
                         ('curvature',a['e']+old_curv*a['de'],old_curv)]:
            m=delta_mse((a['e']-a['et'])[valid]*1e6,(z-a['e'])[valid]*1e6)
            yield dict(**info,cap=pct,method=name,picked=int(s.sum()),valid=int(valid.sum()),**m,
                       proxy=rmse((proxy-a['et'])[valid]*1e6))

def ablate(info,a):
    ok=interior(a)&(a['status_res']==0)
    for tag,kw in [('primary',{}),('axial',{'axis_only':True}),('center_1',{'center':1.}),
        ('center_2',{'center':2.}),('flat',{'flat_score':True}),('unshrunk',{'no_shrink':True}),
        ('no_gauge',{'no_mix':True}),('theta1',{'theta':1.}),('theta2',{'theta':2.}),
        ('theta2.5',{'theta':2.5}),('tau1',{'tau':1.}),('tau2',{'tau':2.}),
        ('tau2.5',{'tau':2.5}),('co3',{'win':3}),('co7',{'win':7}),
        ('energy1',{'energy_window':1}),('energy5',{'energy_window':5}),
        ('old_sigma',{})]:
        data=dict(a,se=a['se_old']) if tag=='old_sigma' else a
        params=policy(data,mask=a['status']==0,**kw)
        for pct in (2,20):
            f,sel=replay(a,params,pct/100)
            yield dict(**info,test=tag,cap=pct,n=ok.sum(),selected=sel.sum(),rmse=rmse((f-a['et'])[ok]*1e6))
    for tag,kw in [('old',{}),('no_s0',{'s0':0}),('s0_half',{'s0':V2_THRESHOLD/2}),
                   ('s0_2',{'s0':V2_THRESHOLD*2}),('rows1',{'rows':1}),('rows3',{'rows':3}),
                   ('rows7',{'rows':7}),('votes1',{'votes':1}),('votes5',{'votes':5}),
                   ('window5',{'gsize':5}),('old_z1',{'tau':1.}),('old_z2',{'tau':2.})]:
        _,m,w=classic(a,**kw)
        f=a['e']+np.where(m,w*a['de'],0)
        yield dict(**info,test=tag,cap=20,n=ok.sum(),selected=m.sum(),rmse=rmse((f-a['et'])[ok]*1e6))

def wide(info,data):
    # 所有半径共用同一 10 px 网格。将最大拟合窗口所需的 3 层边缘从各方法一致剔除。
    vals={}
    ok=None
    for r,a in data.items():
        z=values(a,10,r)
        mask=interior(a,3)&eligible(a)&np.isfinite(np.stack(list(z.values()))).all(0)
        ok=mask if ok is None else ok&mask
        vals.update({str(r)+'_'+k:v for k,v in z.items()})
    yield from score(info,data[15],vals,ok,'wide')

def analyze_seed(seed):
    tables={'controlled':[],'controlled_selection':[],'ablation':[],'controlled_budget':[],
            'scale':[],'wide':[],'phase':[]}
    if seed>42000:
        for info,a in saved(seed,sweep=True):
            tables['phase'].extend(replay_budgets(info,a))
    else:
        inputs={k:saved(seed,*k) for k in [(15,10),(10,10),(20,10),(15,5),(15,15)]}
        for dat in zip(*inputs.values()):
            info,a=dat[0]
            tables['controlled'].extend(comparisons(info,a))
            tables['controlled_selection'].append(selection(info,a))
            tables['ablation'].extend(ablate(info,a))
            tables['controlled_budget'].extend(replay_budgets(info,a))
            tables['wide'].extend(wide(info,{t['r']:b for t,b in dat if t['h']==10}))
            for t,b in dat:
                h,r=t['h'],t['r']
                mask=interior(b)&(b['status2']==0)&(b['status_res']==0)
                u,v=b['x'],b['y']
                shared=mask&(u>=60)&(u<=300)&(v>=60)&(v<=210)&(u%30==0)&(v%30==0)
                for domain,active in [('interior',mask),('matched',shared)]:
                    tables['scale'].append(dict(**t,scope=domain,n=active.sum(),total=len(u),
                        failed=(b['status']!=0).sum(),failed_q=(b['status2']!=0).sum(),selected=b['selected'].sum(),
                        affine=rmse((b['e']-b['et'])[active]*1e6),vsg=rmse((b['gauge']-b['et'])[active]*1e6),
                        proposed=rmse((b['out']-b['et'])[active]*1e6)))
            if seed==31001:np.savez_compressed(OUT/f"sample_{info['case']}_{info['noise']}.npz",**a)
    return tables

def controlled():
    from concurrent.futures import ProcessPoolExecutor
    rows={}
    with ProcessPoolExecutor(5) as pool:
        for result in pool.map(analyze_seed,(*SEEDS,*range(42001,42013))):
            for k,v in result.items():rows.setdefault(k,[]).extend(v)
    for k,v in rows.items():
        print(k,len(v),flush=True)
        write(k+'.csv',v)

def wave_rows(case,a,methods):
    # 按相同原图列拟合。幅值结果仅评价至少 4 个采样点的波长。
    lam_max,width=(300,4000) if case.startswith('Star6') else (150,2000)
    curv,old,_=classic(a)
    choices={'previous':old,'curvature':curv,'proposed':a['selected'].astype(bool)}
    cols=np.unique(a['y'])
    ny,nx=shapes(a)
    for j,c in enumerate(cols):
        lam=10+(lam_max-10)*(c+1)/width
        sl=slice(j*nx,(j+1)*nx)
        arg=2*np.pi*a['x'][sl]/lam
        mat=np.stack((np.ones_like(arg),np.cos(arg),np.sin(arg)),axis=1)
        for name,z in methods.items():
            m=eligible(a)[sl]&np.isfinite(z[sl])
            if not m.any():continue
            ratio=''
            if lam>=40 and m.sum()>=12:
                y=np.linalg.lstsq(mat[m],z[sl][m],rcond=None)[0]
                ratio=np.hypot(*y[1:])/.05
            yield dict(case=case,col=c,wavelength=lam,method=name,n=m.sum(),ratio=ratio,
                       picked=choices[name][sl].sum() if name in choices else '')

def benchmark():
    tables={k:[] for k in ['public','public_budget','public_ablation','public_wide','wave','public_selection','displacement']}
    for case in public_cases():
        data={r:public(case,r) for r in [10,15,20]}
        a=data[15]
        info=dict(case=case)
        tables['public_selection'].append(selection(info,a))
        vals=values(a)
        if 'et' in a:
            tables['public'].extend(comparisons(info,a))
            tables['public_wide'].extend(wide(info,data))
            if case.startswith(('Sample14','Sample15')):
                tables['public_budget'].extend(replay_budgets(info,a))
                tables['public_ablation'].extend(ablate(info,a))
            common=eligible(a)
            for key in ('','2','3'):
                err=(a['u'+key]-a['ut'])**2
                if 'vt' in a:err+=(a['v'+key]-a['vt'])**2
                tables['displacement'].append(dict(case=case,order=key or 1,n=common.sum(),rmse_px=np.sqrt(np.mean(err[common]))))
            if 'alternative' in a:
                tables['public'].extend(score(info,dict(a,et=a['alternative']),main_methods(a,vals),
                    interior(a)&eligible(a),'reference_derivative'))
        else:
            for r in (10,20):
                comp=values(data[r],r=r)
                for k in ['A','Q','C-iter','A-V3','Q-V3','proposed']:
                    v=comp[k].copy()
                    v[~eligible(data[r])]=np.nan
                    vals[f'r{r}_{k}']=v
            tables['wave'].extend(wave_rows(case,a,vals))
        if case in ('Sample14_L5','Sample15_K250','Star6_deformed','Star4_deformed','Star6_noise'):
            np.savez_compressed(OUT/(case+'.npz'),**a)
    for key,rows in tables.items():write(key+'.csv',rows)

if __name__=='__main__':
    controlled()
    benchmark()
