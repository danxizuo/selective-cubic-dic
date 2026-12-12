"""Verify file checksums or recompute the numerical anchors of the article without CUDA."""
import argparse
from .common import ROOT, OUT, SRC, sha, json, np
import pandas as pd

def df(stem):
    return pd.read_csv(OUT/(stem+'.csv'))

def integrity():
    manifest=ROOT/'SHA256SUMS'
    lines=manifest.read_text('utf8').splitlines()
    for line in lines:
        digest,name=line.split('  ',1)
        assert sha(ROOT/name)==digest,name
    print('SHA-256 verified for',len(lines),'files')

def check_protocol():
    original=json.loads((OUT/'locked.json').read_bytes())['files']
    guards=json.loads((OUT/'guards.json').read_bytes())['files']
    for name,digest in original.items():
        old=(SRC/'locked_src' if name in guards else SRC)/name
        assert sha(old)==digest,name
        assert sha(SRC/name)==guards.get(name,digest),name
    for name,digest in json.loads((OUT/'width_plan.json').read_bytes())['files'].items():
        assert sha(SRC/name)==digest,name
    print('Evaluation plan, original sources and numerical guards verified')

def check_measurements():
    # Compare unrounded, per-image values on equal supports before inspecting the summaries.
    sel=df('controlled_selection')
    assert len(sel)==640 and sel.seed.nunique()==32 and (sel.interior==551).all()
    assert (sel.picked<=np.floor(sel.n*.20)).all()
    assert sel.n.sum()==416640 and sel.picked.sum()==53666
    assert sel.filter(regex='fail$').to_numpy().sum()==0
    pairs=df('controlled').query("scope=='common'")
    assert (pairs.n==551).all()
    means=pairs.pivot_table(index='case',columns='method',values='rmse')
    np.testing.assert_allclose(means.loc['band0',['A','field','proposed']],[3312,2138,1143],rtol=0,atol=.5)
    np.testing.assert_allclose(means.loc['band75',['Q-CD','proposed']],[896,1694],rtol=0,atol=.5)
    x=pairs.query("case=='band0'").pivot(index=['seed','noise'],columns='method',values='rmse')
    benefits=(x['field']-x['proposed']).groupby('seed').mean().to_numpy()
    draws=np.random.default_rng(31877).integers(0,32,(10000,32))
    ci=np.quantile(benefits[draws].mean(axis=1),[.025,.975])
    np.testing.assert_allclose(ci,[929,1058],atol=.5,rtol=0)
    print('Controlled fits',int(sel.picked.sum()),'of',int(sel.n.sum()))
    print(means[['A','A-V3','Q-CD','C-iter','field','proposed','dense']].round(1).to_string())
    phase=df('phase')
    assert len(phase.query("method=='proposed' and cap==20"))==480
    np.testing.assert_allclose(phase.change,phase.cross+phase.increment,rtol=1e-9,atol=1e-6)
    width=df('width')
    primary=width.query("method=='proposed'")
    assert len(primary)==768 and primary.seed.nunique()==16 and primary.common.sum()==423166
    assert primary.picked.sum()==33441 and primary.failed_Q21.sum()==2
    r=width.pivot_table(index=['angle','width'],columns='method',values='rmse')
    diff=r['proposed']-r['Q-CD']
    assert (diff.loc[0]<0).all() and (diff.loc[[60,75]]>0).all()
    print('Fixed-peak test verified at',len(r),'angle and width combinations')
    assert (df('aar').common==375).all()
    assert (df('scale').query("scope=='matched'").n==54).all()
    p=df('selection_check')
    assert p.n.sum()==140751 and p.old_count.sum()==12168 and p['count'].sum()==10870
    assert p.old_max.max()<5e-12
    stage=df('stage').query("scope=='interior'")
    assert len(stage)==10 and stage.picked.sum()==0
    np.testing.assert_allclose(stage[['A_rmse','proposed_rmse']].mean(),[374,329],rtol=0,atol=.5)
    hybrid=df('measured_texture').query("region=='joint'")
    assert len(hybrid)==420 and (hybrid.common==1025).all()
    for seq,count,worse in [('mac01',47,43),('mac02',254,232),('mes01',25,19)]:
        t=df('aa_1e-1'+seq+'_triples').query("scope=='expensive' & n>0")
        assert len(t)==count and (t.selected_rms>t.proxy_rms+1.e-6).sum()==worse
        print(seq,'windows with greater closure RMS than Grid',worse,'of',count)
    g=df('gauge_aa').query("series=='1e-1mac02' & scope=='affected' & n>0 & reference=='Q21'")
    assert len(g)==190 and g.n.sum()==12983 and (g.S_rms<g.A_rms).sum()==189
    rms=np.sqrt(g[['A_sse','S_sse']].sum()/g.n.sum())
    np.testing.assert_allclose(rms,[1788.8,980.2],rtol=0,atol=.05)
    c=df('clover').query("scope=='valid' & area=='material' & 11<=frame<=68")
    assert len(c)==58 and c.n.sum()==8140996 and c.new_selected.sum()==0
    assert (c.V3_rms<c.selected_rms).all()
    q=df('qr')
    assert len(q)==1344 and q.gap.max()<1.e-11 and q.se_gap.max()<1.e-11
    assert len(q.drop_duplicates(['case','x','y']))==1310
    for mode,g in df('precision').groupby('mode'):
        assert g.n.sum()==697814 and not (g.mask_diff.sum()+g.status_diff.sum())
        print(mode,'maximum absolute difference in microstrain',g.out_max.max()*1e6)
    print('Numerical comparisons verified')

def check_time():
    files=sorted(OUT.glob('time_*.csv'))
    data=pd.concat([pd.read_csv(f) for f in files])
    assert len(data)==1980 and data.warmup.eq(5).all()
    assert data.groupby(['case','method']).trial.nunique().eq(30).all()
    assert not data.duplicated(['case','group','trial','position']).any()
    t=data.groupby(['case','method'])[['compute_ms','total_ms']].median().sort_index()
    s=df('timing_summary').set_index(['case','method'])[t.columns].sort_index()
    pd.testing.assert_frame_equal(t,s,check_exact=False,atol=1.e-8,rtol=1.e-8)
    print('Median host times in ms')
    print(t.total_ms.unstack()[['A','proposed','dense','mixed','CPU']].round(2).to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',action='store_true',help='Verify the unmodified release before regenerating results.')
    args=parser.parse_args()
    if args.manifest:integrity()
    check_protocol()
    check_measurements()
    check_time()
