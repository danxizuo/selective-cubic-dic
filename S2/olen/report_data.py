"""对每对图像先计算 RMSE，同一纹理的两档噪声一起重抽样。"""
from .common import *
import pandas as pd
from .scenes import CASES
from scipy.stats import wilcoxon
RNG=31877
INDEX=np.random.default_rng(RNG).integers(0,32,(10000,32))
STUDY=tuple(CASES)
def read_frame(name,folder=OUT):
    return pd.read_csv(folder/(name+'.csv'))
def emit(tag,table):
    table.to_csv(OUT/(tag+'.csv'),index=False,encoding='utf-8-sig')

def paired(values,method,comp,field,domain):
    pair=values[method]-values[comp]
    data=pair.groupby('seed').mean().values
    assert data.shape==(32,) and pair.size==64
    ci=np.quantile(data[INDEX].mean(axis=1),[.025,.975])
    return dict(case=field,domain=domain,test=method,control=comp,n=pair.size,
        test_mean=values[method].mean(),control_mean=values[comp].mean(),change=data.mean(),
        lo=ci[0],hi=ci[1],pct=data.mean()/values[comp].mean()*100,
        better=int((pair<-1.e-7).sum()),worse=int((pair>1.e-7).sum()),tied=int((abs(pair)<=1.e-7).sum()))

def synthetic():
    frames=read_frame('controlled')
    selected=read_frame('controlled_selection')
    assert len(selected)==640 and (selected.interior==551).all()
    assert not selected[['status_fail','status2_fail','status3_fail','status_res_fail']].to_numpy().any()
    rows=[]
    for domain in ('primary','common','whole'):
        for field in STUDY:
            q=frames.query('case==@field and scope==@domain').pivot(index=['seed','noise'],columns='method',values='rmse')
            assert q.shape[0]==64
            for comp in q:
                if comp!='proposed':rows.append(paired(q,'proposed',comp,field,domain))
    wide=read_frame('wide')
    assert (wide.n==375).all()
    for field in STUDY:
        q=wide.query('case==@field').pivot(index=['seed','noise'],columns='method',values='rmse')
        aar=read_frame('aar').query('case==@field').set_index(['seed','noise'])
        for name in ['proposed','Q-CD','A-V3']:
            np.testing.assert_allclose(q['15_'+name],aar['ue_'+name].sort_index(),rtol=1e-11)
        for name in ['AR-CD','AR-V3','AAR-CD','AAR-V3']:q[name]=aar['ue_'+name]
        for comp in q:
            if comp!='15_proposed':rows.append(paired(q,'15_proposed',comp,field,'wide'))
    write('paired.csv',rows)
    ab=read_frame('ablation')
    x=ab.groupby(['cap','test','case'],sort=False)[['selected','rmse']].mean().reset_index()
    emit('ablation_summary',x)
    budget=read_frame('controlled_budget')
    emit('budget_summary',budget.groupby(['case','cap','method'],sort=False)[['before','after','change','picked']].mean().reset_index())
    phase=read_frame('phase')
    emit('phase_summary',phase.groupby(['case','offset','method','cap'],sort=False)[['picked','before','after','proxy','change']].mean().reset_index())
    emit('scale_summary',read_frame('scale').groupby(['r','h','case','scope'],sort=False)[
        ['n','total','selected','failed','failed_q','affine','vsg','proposed']].mean().reset_index())
    frames['n_pairs']=1
    emit('controlled_summary',frames.groupby(['case','scope','method'],sort=False).agg(
        {'rmse':'mean','bias':'mean','p95':'mean','n_pairs':'sum','n':'sum'}).reset_index())
    rank=read_frame('rank')
    gain=[]
    for b in [2,5,10,15,20]:
        for name in STUDY:
            group=rank.query('case==@name and cap==@b')
            scores=group.pivot(index=['seed','noise'],columns='method',values='ms_gain')
            for label in scores:
                d=scores['proposed']-scores[label]
                q=d.groupby('seed').mean().values
                ci=np.quantile(q[INDEX].mean(axis=1),[.025,.975])
                subset=group[group.method==label]
                gain.append(dict(case=name,cap=b,method=label,k=subset.k.sum(),active=subset.candidates.sum(),
                    helped=subset.helped.sum(),mg=1e-6*scores[label].mean(),contrast=1e-6*d.mean(),lo=1e-6*ci[0],hi=1e-6*ci[1]))
    write('allocation_summary.csv',gain)

def stars():
    a=read_frame('wave')
    rows=[]
    for (case,method),sub in a.groupby(['case','method']):
        bounds=[0,20,40,80,110,150]+([200,300] if case.startswith('Star6') else [])
        for l,h in zip(bounds,bounds[1:]):
            v=sub[(sub.wavelength>=l)&(sub.wavelength<h)]
            if not len(v):continue
            ratio=v.ratio.dropna()
            rows.append(dict(case=case,method=method,lo=l,hi=h,cols=len(v),usable=len(ratio),
                ratio=ratio.median() if len(ratio) else '',p25=ratio.quantile(.25) if len(ratio) else '',
                p75=ratio.quantile(.75) if len(ratio) else '',allocated=v.picked.sum() if v.picked.notna().any() else ''))
    write('star_summary.csv',rows)

def summarize_windows(data,extras):
    summary=dict(**extras,n_windows=len(data),points=int(data.n.sum()))
    for m in ['A','V3','previous','blend','proxy','selected']:
        for col in ['rms','mad','p95']:
            v=data[m+'_'+col].dropna()
            summary[m+'_'+col]=v.median() if len(v) else ''
        summary[m+'_pooled']=np.sqrt(data[m+'_sse'].sum()/data.n.sum()) if data.n.sum() else ''
    for a,b in [('previous','A'),('selected','A'),('selected','V3'),('selected','proxy')]:
        diff=data[a+'_rms']-data[b+'_rms']
        k=a+'_'+b
        summary[k+'_better']=(diff<-1.e-6).sum()
        summary[k+'_worse']=(diff>1.e-6).sum()
        summary[k+'_ties']=(abs(diff)<=1.e-6).sum()
    return summary
def experimental():
    out=[];pairs=[]
    for series in ['1e-1mac01','1e-1mac02','1e-1mes01']:
        v=read_frame('aa_'+series+'_triples')
        z=read_frame('aa_'+series+'_pairs')
        pairs.append(dict(series=series,pairs=len(z),**{k:z[k].sum() for k in
            ['possible','valid','converged','low_cc','old_selected','new_selected','moves','refined']}))
        for key,group in v.groupby('scope',sort=False):
            good=group[group.n>0]
            out.append(summarize_windows(good,dict(series=series,scope=key,domain='points',available=len(group))))
            if key not in ('valid','interior'):
                a=v[(v.scope=='valid')&v.start.isin(good.start)]
                out.append(summarize_windows(a,dict(series=series,scope=key,domain='full_affected',available=len(group))))
    write('aa_summary.csv',out)
    write('aa_counts.csv',pairs)
    z=read_frame('clover')
    summaries=[]
    for label,sub in [('transfer',z.query('11<=frame<=68')),('diagnostic',z[z.frame.isin([10,69,70])])]:
        for (area,key),t in sub.groupby(['area','scope'],sort=False):
            summaries.append(summarize_windows(t[t.n>0],dict(data=label,area=area,scope=key,frames=len(t),
                 available=t.eligible.sum(),converged=t.converged.sum(),valid=t.valid.sum(),
                 new_selected=t.new_selected.sum(),old_selected=t.old_selected.sum())))
    write('clover_summary.csv',summaries)
    a=read_frame('null_buaa')
    b=read_frame('stage')
    checks=[]
    for (g,scope,smooth),t in pd.concat([a,b]).groupby(['group','scope','smooth']):
        checks.append(dict(group=g,scope=scope,smooth=smooth,pairs=len(t),requested=t.n.sum(),valid=t.used.sum(),
                           old=t.old_picked.sum(),picked=t.picked.sum(),A=t.A_rmse.mean(),V3=t.V3_rmse.mean(),
                           estimate=t.proposed_rmse.mean(),old_rms=t.previous_rmse.mean(),
                           better=(t.proposed_rmse<t.A_rmse-1e-6).sum(),worse=(t.proposed_rmse>t.A_rmse+1e-6).sum()))
    write('null_summary.csv',checks)

def timings():
    rng=np.random.default_rng(44370)
    files=sorted(OUT.glob('time_*.csv'))
    if len(files)!=5:raise ValueError('请先完成全部计时')
    df=pd.concat([pd.read_csv(f) for f in files])
    keys=['convert_ms','initial_ms','upload_ms','spline_ms','affine_ms','decision_ms','higher_ms','return_ms','compute_ms','frame_ms','total_ms']
    totals=[];contrasts=[]
    for (case,m),t in df.groupby(['case','method'],sort=False):
        assert len(t)==30 and len(set(t.trial))==30
        dt=t.sort_values('trial')
        delta=dt[['spline_ms','affine_ms','decision_ms','higher_ms']].sum(axis=1)-dt.compute_ms
        if dt.backend.iloc[0]=='CUDA':assert abs(delta).max()<.07
        row={s:t[s].iloc[0] for s in ['case','method','group','r','backend','threads','precision','points','attempted',
              'valid','failed','selected','chosen_valid','reference_convert_ms','prep_wall_ms','prep_compute_ms','device_mib']}
        for k in keys:
            row[k]=dt[k].median()
            row[k+'_q1']=dt[k].quantile(.25)
            row[k+'_q3']=dt[k].quantile(.75)
            row[k+'_mean']=dt[k].mean()
        for name,tag in [('input','upload'),('output','return')]:
            row[name+'_GBs']=dt[name+'_bytes'].iloc[0]/(1e6*row[tag+'_ms']) if row[tag+'_ms']>0 and row['backend']=='CUDA' else ''
        totals.append(row)
    write('timing_summary.csv',totals)
    for case,t in df.groupby('case'):
        for k in ['compute_ms','frame_ms','total_ms']:
            wide=t.pivot(index='trial',columns='method',values=k)
            for lhs,rhs in [('proposed','A'),('proposed','field'),('proposed','dense'),('mixed','mixed_A'),
                        ('mixed','proposed'),('CPU','proposed'),('CPU_A','A'),('proposed','C-iter')]:
                delta=(wide[lhs]-wide[rhs]).values
                ci=np.quantile(np.median(delta[rng.integers(0,len(delta),(10000,len(delta)))],axis=1),[.025,.975])
                ispaired=not(case=='CLOVER70' and rhs=='C-iter')
                contrasts.append(dict(case=case,stage=k,lhs=lhs,rhs=rhs,ratio=wide[lhs].median()/wide[rhs].median(),
                    median_delta=np.median(delta) if ispaired else '',lo=ci[0] if ispaired else '',hi=ci[1] if ispaired else '',
                    p=wilcoxon(delta).pvalue if ispaired else ''))
    write('timing_contrasts.csv',contrasts)

def numerical():
    d=read_frame('precision')
    rows=[]
    for (series,mode),t in d.groupby(['series','mode']):
        group={k:int(t[k].sum()) for k in ['n','n_valid','status_diff','mask_diff','chosen']}
        for f in ['u','v','e','out','se','steps']:
            group[f+'_max']=t[f+'_max'].max()
            group[f+'_rms']=np.sqrt(np.average(t[f+'_rms']**2,weights=t.n_valid))
        diff=t.test_rmse_ue-t.primary_rmse_ue
        rows.append(dict(series=series,mode=mode,images=len(t),**group,mean_difference_ue=diff.mean() if diff.notna().any() else '',
             max_abs_difference_ue=abs(diff).max() if diff.notna().any() else ''))
    write('precision_summary.csv',rows)
if __name__=='__main__':
    import sys
    sel=sys.argv[1:] or ['accuracy','timings','numerical']
    if 'accuracy' in sel:synthetic();stars();experimental()
    if 'timings' in sel:timings()
    if 'numerical' in sel:numerical()
