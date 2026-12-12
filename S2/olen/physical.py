"""真实试验只评价有效覆盖和一致性。全场、旧选择、新选择分开统计。"""
from .common import *
from .tracker import Tracker
from .estimator import shapes
from external_tests import (ROOT as EXTERNAL,TAU,clover_mesh,valid,image,axis_field,seeds,
                            Tracker as OldTracker)
from scipy.ndimage import map_coordinates
from zipfile import ZipFile
import io,argparse
import cv2

AA={'1e-1mac01':(490,1260,220,420,True),'1e-1mac02':(610,1550,110,310,False),
    '1e-1mes01':(210,540,120,280,False)}
LABELS=('A','V3','previous','blend','proxy','selected')
Q=('valid','interior','previous','expensive','proxy_change')
def outputs(a,b):
    ok=valid(a)&valid(b)
    np.testing.assert_allclose(a['e'][ok],b['e'][ok],atol=2e-11,rtol=0)
    # 不完整的 3x3 支持沿用原始斜率。保留完整支持的独立统计。
    blend=a['gauge']+a['mix']*(a['e']-a['gauge'])
    proxy=blend+a['weight']*a['pred']
    return dict(A=a['e'],V3=a['gauge'],previous=b['e']+b['corrected'],blend=blend,proxy=proxy,
                selected=a['out'],ok=ok,u=a['u'],v=a['v'],uy=a['uy'],vx=a['vx'],
                old=b['selected'].astype(bool),pick=a['selected'].astype(bool),
                correction=b['corrected'],w=a['weight'],steps=a['steps'],status=a['status'],cc=a['zncc'])

def affected(data):
    return {'previous':data['old'],'expensive':data['pick'],'proxy_change':data['w']>0}
def core(mask,shape):
    from scipy.ndimage import minimum_filter
    return minimum_filter(mask.reshape(shape),size=3,mode='constant',cval=0).ravel()
def statistics(row,area,errors):
    vals={**row,'n':int(area.sum())}
    for label,e in errors.items():
        z=e[area]*1e6
        vals[label+'_rms']=rmse(z) if z.size else ''
        vals[label+'_mad']=np.median(abs(z)) if z.size else ''
        vals[label+'_p95']=np.percentile(abs(z),95) if z.size else ''
        vals[label+'_sse']=z@z
    return vals
def aa_series(name):
    lo,hi,bt,tp,vertical=AA[name]
    x,y=[a.ravel() for a in np.meshgrid(np.arange(lo,hi+1,10),np.arange(bt,tp+1,10))]
    shape=shapes(dict(x=x,y=y))
    entire=np.ones(len(x),bool)
    arc=ZipFile(EXTERNAL/'1312836'/(name+'.zip'))
    names=sorted(n for n in arc.namelist() if n.lower().endswith('.png'))
    def read_frame(i):
        return image(arc,names[i])
    def axes(f):return axis_field(f) if vertical else f/255.
    def fit(eng,prior,f,g):
        seed=seeds(f,g,x,y,entire) if vertical else seeds(f,g,y,x,entire)[:,::-1].copy()
        target=axes(g)
        a=eng.frame(target,seed,mincc=.90,keep=True)
        b={k:v.copy() for k,v in prior.frame(target,seed,TAU).items()}
        return outputs(a,b)
    f,g=read_frame(0),read_frame(1)
    triples=[];pairs=[];on_grid=[]
    for i in range(len(names)-1):
        with Tracker(axes(f),x,y) as eng,OldTracker(axes(f),x,y) as prior:
            a=fit(eng,prior,f,g)
            if i+2<len(names):
                h=read_frame(i+2)
                skip=fit(eng,prior,f,h)
        ok=a['ok']
        pairs.append(dict(series=name,start=i,end=i+1,possible=len(x),valid=ok.sum(),
                        converged=(a['status']==0).sum(),low_cc=((a['status']==0)&~ok).sum(),
                        old_selected=(a['old']&ok).sum(),new_selected=(a['pick']&ok).sum(),
                        moves=((abs(a['selected']-a['A'])>1.e-12)&ok).sum(),
                        refined=((abs(a['selected']-a['proxy'])>1.e-12)&ok).sum(),
                        p95_ue=np.percentile(a['selected'][ok],95)*1e6 if ok.any() else ''))
        if i:
            pos=[(y+prev['v']-bt)/10,(x+prev['u']-lo)/10]
            def interp(v):
                return map_coordinates(np.where(ok,v,np.nan).reshape(shape),pos,order=1,cval=np.nan)
            ux_vx=interp(a['uy'])*prev['vx']
            du=prev['u']+interp(a['u'])-long['u']
            dv=prev['v']+interp(a['v'])-long['v']
            m=prev['ok']&long['ok']&np.isfinite(du+dv+ux_vx)
            err={k:(1+prev[k])*(1+interp(a[k]))+ux_vx-1-long[k] for k in LABELS}
            clean=core(prev['ok'],shape)&core(long['ok'],shape)&(interp(core(ok,shape).astype(float))>1-1e-10)
            regions={'valid':m,'interior':m&clean}
            for group in affected(a):
                touch=affected(prev)[group]|affected(long)[group]|(interp(affected(a)[group].astype(float))>0)
                regions[group]=m&touch
            for tag,area in regions.items():
                assert np.isfinite(err['selected'][area]).all()
                row=statistics(dict(series=name,start=i-1,end=i+1,scope=tag,total=len(m),
                    vector_med=np.median(np.hypot(du[area],dv[area])) if area.any() else ''),area,err)
                triples.append(row)
            if name=='1e-1mac01' and i==121:
                np.savez_compressed(OUT/'aa120.npz',x=x,y=y,**{k:prev[k] for k in ['ok','old','pick','w',*LABELS]},
                                    **{'err_'+k:v for k,v in err.items()},**{'use_'+k:v for k,v in regions.items()})
            on_grid.append(np.stack([np.where(m,err[k],np.nan) for k in LABELS]+
                          [regions['previous'].astype(float),regions['expensive'].astype(float)]).astype(np.float32))
        prev=a
        if i+2<len(names):long=skip;f,g=g,h
        if i%100==0:print(name,i,len(names),flush=True)
    write(f'aa_{name}_pairs.csv',pairs)
    write(f'aa_{name}_triples.csv',triples)
    np.savez_compressed(CACHE/f'aa_{name}_fields.npz',fields=on_grid,x=x,y=y)
    if name=='1e-1mac01':
        reference=read('aa_consistency.csv',BASE)
        for j,m in [('affine','A'),('cluster','previous')]:
            np.testing.assert_allclose([float(r['strain_rmse_ue']) for r in reference if r['method']==j],
                [r[m+'_rms'] for r in triples if r['scope']=='valid'],rtol=1e-7,atol=1e-7)
    return pairs,triples

def clover_series():
    z=ZipFile(EXTERNAL/'7564984/images.zip')
    raw=ZipFile(EXTERNAL/'7564984/RAW_DATA.zip')
    sync=np.loadtxt(io.BytesIO(raw.read('synchronized-data.csv')),delimiter=',',skiprows=1,usecols=[0,1,2,3])
    get=lambda i:image(z,f'Trefle_1-{i:05}_0.tif')
    f=get(0)
    x,y=[v.ravel() for v in np.meshgrid(np.arange(250,4251,10),np.arange(850,5751,10))]
    shape=shapes(dict(x=x,y=y))
    roi,ring,compare=clover_mesh(x,y,len(f))
    rows=[]; exposure=[]
    names={int(n.split('-')[-1].split('_')[0]) for n in z.namelist() if n.endswith('.tif')}
    assert set(range(10,72))<=names
    ref=axis_field(f)
    with Tracker(ref,x,y) as eng,OldTracker(ref,x,y) as prior:
        for frame in range(10,72):
            g=get(frame)
            if frame in [10,69,70,71]:
                with np.load(BASE/f'clover_{frame}.npz') as z0:seed=z0['seed']
            else:seed=seeds(f,g,x,y,roi,2)
            target=axis_field(g)
            a=eng.frame(target,seed,mincc=.90)
            b=prior.frame(target,seed,TAU)
            d=outputs(a,b)
            refux,refuy,refe=compare(frame) if frame<=70 else (np.full(len(x),np.nan),)*3
            err={k:d[k]-refe for k in LABELS}
            good=d['ok']&roi
            # 保留三角形内应变的原始分布，不对 UFreckles 进行平滑。
            for region,area in [('material',roi),('rim',ring)]:
                m=area&good
                for tag,use in [('valid',m),('interior',core(good,shape)&m),
                                *[(k,v&m) for k,v in affected(d).items()]]:
                    st=statistics(dict(frame=frame,area=region,scope=tag,eligible=area.sum(),
                        load=sync[frame,3],converged=((a['status']==0)&area).sum(),
                        valid=m.sum(),old_selected=(d['old']&m).sum(),new_selected=(d['pick']&m).sum(),
                        changes=(m&(abs(d['selected']-d['A'])>1e-12)).sum(),
                        disp_med=np.median(np.hypot(refux-d['v'],refuy-d['u'])[use]) if use.any() and frame<=70 else ''),
                        use,err)
                    if frame>70:
                        for key in st:
                            if key.endswith(('_rms','_mad','_p95','_sse')):st[key]=''
                    rows.append(st)
            if frame in (10,40,55,69,70,71):
                np.savez_compressed(OUT/f'clover{frame}.npz',x=x,y=y,roi=roi,ring=ring,ref=refe,**d)
            if frame<=70:
                exp=d['pick']&good
                for j in np.flatnonzero(exp):
                    exposure.append(dict(frame=frame,row=x[j],column=y[j],rim=int(ring[j]),reference=refe[j],
                                **{k:d[k][j] for k in LABELS}))
            if frame%5==0:print('CLOVER',frame,flush=True)
    write('clover.csv',rows)
    if exposure:write('clover_expensive.csv',exposure)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('groups',nargs='*',default=['aa','clover'])
    args=ap.parse_args()
    if 'aa' in args.groups:
        for name in AA:aa_series(name)
    if 'clover' in args.groups:clover_series()
