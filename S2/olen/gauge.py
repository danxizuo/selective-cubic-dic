"""辛普森积分跨 20 像素，对照两个端点的位移差。计划见 gauge_plan.md。"""
from .common import *
from .tracker import Tracker
from .collect import SEEDS,saved
from .estimator import shapes
from .physical import AA,ZipFile,image,seeds,core,axis_field,EXTERNAL
from scipy.ndimage import minimum_filter
import pandas as pd

def diagnostic(info,a,ref,valid,ok):
    n=len(a['e']);shape=shapes(a)
    m=core(valid,shape)
    m=m&np.roll(m,-1)&np.roll(m,1)&np.roll(ok,1)&np.roll(ok,-1)
    c=a['selected'].astype(bool)
    hit=(c|np.roll(c,1)|np.roll(c,-1))&m
    def simpson(x):return (np.roll(x,1)+4*x+np.roll(x,-1))/6
    def secant(x):return (np.roll(x,-1)-np.roll(x,1))/20
    base=a['gauge']+a['mix']*(a['e']-a['gauge'])
    proxy=base+a['weight']*a['pred']
    vals={'A':simpson(a['e']),'V3':simpson(a['gauge']),'Grid':simpson(proxy),'S':simpson(a['out'])}
    for label,u in ref.items():
        v=secant(u)
        for scope,mask in [('full',m),('affected',hit)]:
            row=dict(**info,reference=label,scope=scope,n=mask.sum(),selected=c.sum(),points=n)
            for k,r in vals.items():
                err=(v[mask]-r[mask])*1e6
                assert np.isfinite(err).all()
                row[k+'_sse']=err@err
                row[k+'_rms']=rmse(err) if err.size else ''
            yield row
def simulated():
    for seed in SEEDS:
        for info,a in saved(seed):
            yield from diagnostic(info,a,{'truth':a['ut']},a['status']==0,a['status2']==0)
def raw():
    for series,(lo,hi,bt,tp,vertical) in AA.items():
        x,y=[a.ravel() for a in np.meshgrid(np.arange(lo,hi+1,10),np.arange(bt,tp+1,10))]
        entire=np.ones(len(x),bool)
        with ZipFile(EXTERNAL/'1312836'/(series+'.zip')) as arc:
            names=sorted(n for n in arc.namelist() if n.lower().endswith('.png'))
            def mat(d):return axis_field(d) if vertical else d/255.
            ref=image(arc,names[0])
            check=read('aa_'+series+'_pairs.csv')
            for i,file in enumerate(names[1:]):
                deformed=image(arc,file)
                seed=seeds(ref,deformed,x,y,entire) if vertical else seeds(ref,deformed,y,x,entire)[:,::-1].copy()
                f=mat(ref);g=mat(deformed)
                fits={}
                for key,mode,r in [('A','selected',15),('Q21','quadratic',10),('Q31','quadratic',15)]:
                    with Tracker(f,x,y,mode,r) as tr:fits[key]=tr.frame(g,seed,mincc=.90,keep=True)
                valid={k:(v['status']==0)&(v['zncc']>=.90) for k,v in fits.items()}
                ok=valid['Q21']&valid['Q31']
                a=dict(fits['A'],x=x,y=y)
                assert int(a['selected'].sum())==int(check[i]['new_selected'])
                assert valid['A'].sum()==int(check[i]['valid'])
                yield from diagnostic(dict(series=series,frame=i),a,{k:v['u'] for k,v in fits.items()},valid['A'],ok)
                ref=deformed
                if i%100==0:print(series,i,flush=True)
def summarise():
    v=pd.read_csv(OUT/'gauge_controlled.csv')
    r=pd.read_csv(OUT/'gauge_aa.csv')
    results=[]
    for frame,tag in [(v,'case'),(r,'series')]:
        for (case,ref,scope),part in frame.groupby([tag,'reference','scope']):
            row=dict(dataset=case,reference=ref,scope=scope,n=part.n.sum(),frames=(part.n>0).sum())
            for key in ['A','V3','Grid','S']:
                row[key]=np.sqrt(part[key+'_sse'].sum()/row['n']) if row['n'] else ''
                row[key+'_mean']=part[key+'_rms'].mean() if row['n'] else ''
            results.append(row)
    write('gauge_summary.csv',results)
if __name__=='__main__':
    write('gauge_controlled.csv',simulated())
    write('gauge_aa.csv',raw())
    summarise()
