"""生成正文及补充材料的三线表。保留未舍入 CSV 供复核。"""
from .common import *
import pandas as pd
from .scenes import CASES
from collections import OrderedDict
def df(key):return pd.read_csv(OUT/(key+'.csv'))
def num(x,n=0):
    if pd.isna(x):return '–'
    s=f'{x:.{n}f}'
    if float(s)==0:s=f'{0:.{n}f}'
    return s.replace('-','−')
def data(t,keys,nd=0):
    return [num(t[k],nd) for k in keys]
def row_ci(v,n=0):
    if abs(v.change)<1 and n==0:n=2
    return f'{num(v.change,n)} [{num(v.lo,n)}, {num(v.hi,n)}]'
def table(name,cap,headers,width,body,notes='',size=9.5):
    assert len(headers)==len(width) and all(len(r)==len(headers) for r in body),(name,headers,body[0])
    return dict(key=name,caption=cap,head=headers,weights=width,body=body,note=notes,size=size)
ORDER=list(CASES)
LABEL=['Uniform','Weak wave','Band 0°','Band 30°','Band 60°','Band 75°','Wave','Crossed','Spot','Step']
SEQ=['1e-1mac01','1e-1mac02','1e-1mes01']
BENCH=['Sample14_L5','Sample15_K250','Star4_deformed','Star6_deformed','CLOVER70']
BN=['L5','K250','Star 4','Star 6','CLOVER 70']
SAMPLES=[f'Sample14_L{x}' for x in (1,3,5)]+[f'Sample15_K{x}' for x in range(50,401,50)]

def main_tables():
    a=df('controlled_summary').query("scope=='common'").pivot(index='case',columns='method',values='rmse')
    select=df('controlled_selection').groupby('case').picked.mean()
    b=[]
    for key,label in zip(ORDER,LABEL):
        rate=select[key]/651*100
        b.append([label,*data(a.loc[key],['A','A-V3','Q-CD','C-iter','curvature','previous','field','proposed','dense']),'<0.01' if 0<rate<.01 else num(rate,2)])
    yield table('T1','Mean axial strain RMSE (με) on the 551 interior nodes of each controlled image pair.',
        ['Field','Affine','Plane','Q–CD','Cubic IC','Curv.','Strip','Grid','Selective','Dense','Fit (%)'],
        [2.28,1.37,1.37,1.42,1.91,1.24,1.23,1.15,1.83,1.28,1.55],b,
        'Each row averages 64 image-level RMSEs. Cubic IC uses iterative cubic registration. Curv. denotes Curvature. Fit gives the percentage of all 651 requested nodes receiving a cubic residual fit in Selective. The single weak-wave selection represents 0.0024%.',9.1)
    a=df('wide').groupby(['case','method']).rmse.mean().unstack()
    hu=df('aar').groupby('case').mean(numeric_only=True)
    b=[]
    for key,label in zip(ORDER,LABEL):
        b.append([label,*data(a.loc[key],['10_A','10_A-V3','10_Q-CD','10_Q-V3','15_Q-CD']),
                  *data(hu.loc[key],['ue_AAR-CD','ue_AAR-V3']),num(a.loc[key,'15_proposed'])])
    yield table('T2','Mean axial strain RMSE (με) on a shared interior of 375 nodes for different subsets and displacement readouts.',
     ['Field','A21','P21','Q21–CD','Q21–P','Q31–CD','AAR–CD','AAR–P','Selective'],
     [2.53,1.25,1.28,1.88,1.72,1.93,2.05,1.69,1.99],b,
     'A, P and Q denote affine slope, displacement plane and quadratic registration. Numbers give subset side length in pixels. CD and P use displacements sampled at a 10 px step. AAR and Selective use 31 px subsets. The AAR registration grid has a 1 px step.',9.1)
    d=df('aa_summary').query("domain=='points'").set_index(['series','scope'])
    vals=[]
    for key in SEQ:
        for block in ['valid','expensive']:
            t=d.loc[(key,block)]
            vals.append([key[4:], 'All' if block=='valid' else 'Affected',str(int(t.n_windows)),f'{int(t.points):,}',
                       *data(t,['A_rms','V3_rms','proxy_rms','selected_rms'],1),str(int(t.selected_proxy_worse))])
    yield table('T3','Three-frame axial closure in AA5086. Entries are medians of the window RMS values (με).',
        ['Series','Nodes','Windows','Observations','Affine','Plane','Grid','Selective','Rises'],
        [1.65,1.89,1.98,2.64,1.55,1.43,1.63,1.98,1.25],vals,
        'Affected nodes use at least one selective fit in Eq. (13). Observations count node–window pairs. Rises count windows in which the RMS for Selective exceeds that for Grid by more than 0.000001 με. Three mac02 windows had no common nodes.',9.15)
    t=df('timing_summary').set_index(['case','method'])
    body=[]
    for case,name in zip(BENCH,BN):
        s=t.loc[case]
        body.append([name,f"{int(s.loc['proposed','chosen_valid']):,}",
                 *[num(s.loc[k,'compute_ms'],2) for k in ['A','proposed']],
                 *[num(s.loc[k,'total_ms'],2) for k in ['A','proposed','dense','mixed','CPU']]])
    yield table('T4','Median computation and wall times per target image (ms) for a fixed reference.',
       ['Image','Fits','A dev.','S dev.','A wall','S wall','D wall','M wall','CPU'],
       [2.46,1.24,1.65,1.66,1.65,1.67,1.66,1.66,1.61],body,
       'A, S and D denote affine, selective and dense GPU calculations in double precision. M is selective GPU processing with mixed image precision. CPU is the selective 24-thread double-precision implementation. Device times exclude transfers. Wall times include CPU preparation and transfers. Fits count valid selective nodes.',9.25)
def supplemental():
    s=df('precision_summary')
    v=[]
    for base,name in zip(['controlled','iDICs','CLOVER'],['Controlled','Challenge','CLOVER 70']):
        for engine in ['OpenMP','mixed']:
            t=s.query('series==@base and mode==@engine').iloc[0]
            fmt=lambda x:f'{x:.2e}'.replace('e-','e−')
            v.append([name,engine,str(t.images),f'{t.n:,}',fmt(t.u_max),fmt(t.out_max*1e6),fmt(t.out_rms*1e6),str(t.mask_diff)])
    yield table('S1','Numerical differences relative to the double-precision CUDA calculation.',
        ['Data','Test','Pairs','Points','Max |Δu| (px)','Max |Δε| (με)','RMS Δε (με)','Mask Δ'],
        [2.21,1.74,1.06,1.72,2.36,2.40,2.34,1.35],v,
        'OpenMP uses 24 CPU threads. Mixed refers to binary32 image operations and binary64 accumulation. Mask Δ is the count of different selection decisions. Status differences were zero. The plate comparison includes all material points before the correlation cutoff.',9)
    d=df('paired')
    rows=[]
    for c,n in zip(ORDER,LABEL):
        t=d[d.case==c]
        a=t[t.domain=='primary'].set_index('control')
        g=t[(t.domain=='common')&(t.control=='field')].iloc[0]
        rows.append([n,row_ci(a.loc['A']),row_ci(a.loc['A-V3']),row_ci(g),str(a.loc['A'].worse)])
    yield table('S2','Paired differences in image-level RMSE (με) for Selective minus each control.',
        ['Field','Against Affine','Against Plane','Against Grid','Worse'],
        [2.21,4.04,4.17,4.03,1.20],rows,
        'Brackets give pointwise 95% bootstrap intervals. Worse counts image pairs with larger RMSE than Affine out of 64, using a numerical tolerance of 0.0000001 με. Each pair of noise levels remains together when a texture is resampled.',9.2)
    d=df('controlled').query('scope=="common"')
    q=d.pivot_table(index=['case','noise'],columns='method',values='rmse')
    b=[]
    for c,n in zip(ORDER,LABEL):
        b.append([n,*[num(q.loc[(c,noise),k]) for noise in [1,4] for k in ['A','A-V3','field','proposed']]])
    yield table('S3','Mean RMSE (με) by image noise level, with 32 textures in each cell.',
       ['Field','A₁','P₁','G₁','S₁','A₄','P₄','G₄','S₄'],[2.5]+[1.52]*8,b,
       'The subscripts 1 and 4 denote the image noise standard deviation in grey levels. A, P, G and S denote Affine, Plane, Grid and Selective.')
    d=df('wide').groupby(['case','method']).rmse.mean().unstack()
    b=[]
    for c,n in zip(ORDER,LABEL):
        b.append([n,*data(d.loc[c],['15_A-CD','15_A-V3','15_A-V5','15_A-V7','15_A-poly5','15_Q-poly5','15_proposed'])])
    yield table('S4','Displacement readout and window size on the 375 common nodes. Entries are mean RMSE (με).',
        ['Field','A–CD','P3','P5','P7','A–C5','Q–C5','Selective'],[2.5,1.8,1.65,1.65,1.65,1.76,1.78,2.07],b,
        'P3, P5 and P7 fit a plane to affine displacements over the indicated square width in nodes. C5 fits a total-degree-three polynomial over 5 × 5 nodes. All registrations use 31 px subsets.')
    d=df('scale_summary')
    b=[]
    for c,n in zip(ORDER,LABEL):
        def get(scope,r,h):
            return num(d[(d.scope==scope)&(d.r==r)&(d.h==h)&(d.case==c)].proposed.iloc[0])
        b.append([n,*[get('matched',r,h) for r,h in [(10,10),(15,10),(20,10),(15,5),(15,15)]],
            *[get('interior',15,h) for h in [5,10,15]]])
    yield table('S5','Selective RMSE (με) at matched coordinates and on each grid interior.',
        ['Field','10/10','15/10','20/10','15/5','15/15','All 5','All 10','All 15'],[2.4]+[1.55]*8,b,
        'Headings of the form R/h specify radius and step in pixels at 54 matched coordinates. All columns at right use R = 15 with 2301, 551 and 228 interior nodes, respectively. Thresholds and the 20% cap are unchanged.')
    d=df('rank').query('cap==20').pivot_table(index='case',columns='method',values='rms')
    b=[[n,*data(d.loc[c],['abs_pred','weighted','normalized','hessian','proposed','oracle'],1)]
       for c,n in zip(ORDER[2:],LABEL[2:])]
    yield table('S6','Mean strain RMSE (με) for alternative rankings at the same number of fits.',
        ['Field','|p|','|wp|','|p|/s','Hessian','Eq. (11)','Oracle'],
        [2.3,1.8,1.8,1.8,1.8,2,1.8],b,
        'Each ranking uses the positive-weight candidates and the actual count from Selective at a 20% cap. The first three rank by predicted magnitude, weighted magnitude and magnitude relative to its noise scale. Hessian ranks by curvature. The oracle uses the known deformation. Uniform and weak-wave images had only one fit in total.',9.25)
    d=df('ablation_summary').query('cap==20').set_index(['test','case'])
    subset=['uniform','weak','band0','band60','cross','spot','step']
    variants=[('primary','Selective'),('axial','Axial term only'),('center_1','Centre ratio ≥ 1'),('center_2','Centre ratio ≥ 2'),
              ('flat','Omit gradient'),('unshrunk','Unit positive weight'),('no_gauge','Affine base'),('old_sigma','Six-column scale'),
              ('theta1','θ = 1'),('theta2','θ = 2'),('theta2.5','θ = 2.5'),('tau1','τ = 1'),('tau2','τ = 2'),('tau2.5','τ = 2.5'),
              ('co3','3 × 3 association'),('co7','7 × 7 association'),('energy1','1 × 1 energy'),('energy5','5 × 5 energy')]
    def lines(choices):
        return [[label,*[num(d.loc[(key,k),'rmse']) for k in subset]] for key,label in choices]
    header=['Variant','Uniform','Weak','0°','60°','Crossed','Spot','Step']
    wid=[4.1,1.96,1.49,1.37,1.43,1.83,1.39,1.45]
    yield table('S7','Single changes to the selective estimator at a 20% cap. Mean RMSE is in με.',
        header,wid,lines(variants),'Each row changes one setting. The axial variant also updates the associated variance. The centre ratio applies only to cubic eligibility. Unit positive weight replaces every positive weight by one before ranking. The affine base keeps the weight and replaces the blend by the direct slope.',9.4)
    d1=df('development_synthetic')
    d2=df('development_public').set_index('case')
    keys=['affine','quadratic','legacy','fd','rank_only','single','adaptive','cluster','all_cubic']
    b=[]
    for split,lab in [('development','D'),('held','H')]:
        for c,n in zip(['uniform','weak','band','tilted','wave'],['Uniform','Weak','Band','Tilted','Wave']):
            t=d1[(d1.split==split)&(d1.case==c)].iloc[0]
            b.append([lab+' '+n,*data(t,keys)])
    hdr=['Case','Affine','Q','Curv.','FD','Rank','Single','Clip','Strip','Raw C']
    yield table('S8','Development simulations, with the full candidate comparison in με.',
        hdr,[2.5]+[1.44]*9,b,'D denotes 10 textures per field. H denotes 20 additional textures per field examined during development. All 459 points enter each image RMSE. Curv. denotes Curvature. FD, Rank, Single, Clip and Raw C are defined in Section S4.',9.05)
    b=[]
    for case in SAMPLES:
        t=d2.loc[case]
        b.append([case.split('_')[-1],*data(t,['affine','legacy','fd','rank_only','single','adaptive','cluster','no_shrink','all_cubic'],1)])
    yield table('S9','Development rules on the full Sample 14 and 15 grids. RMSE in με.',
        ['Case','Affine','Curv.','FD','Rank','Single','Clip','Strip','Unit','Raw C'],[1.3]+[1.58]*9,b,
        'Unit uses the exact Strip mask with unit weight. The complete archive also includes the half-weight, directional, quadratic and noise-only controls. These full-grid values have a different support from the interior values in the article.',8.95)
    old=[('old','Strip'),('no_s0','No curvature floor'),('s0_half','Half curvature floor'),('s0_2','Twice curvature floor'),
         ('rows1','One row'),('rows3','Three rows'),('rows7','Seven rows'),('votes1','One vote'),
         ('votes5','Five votes'),('window5','5 × 5 voting window'),('old_z1','Ratio threshold 1'),('old_z2','Ratio threshold 2')]
    yield table('S10','Sensitivity of Strip on the controlled images. Mean RMSE in με.',
        header,wid,lines(old),'Unlike the development comparisons in Tables S8 and S9, this replay uses the 551-node interior of the new texture series. The vote count and voting window are varied independently.',9.4)
    shared=df('public').query("scope=='common'")
    q=shared.pivot(index='case',columns='method',values='rmse')
    count=shared.groupby('case').n.first()
    extra=df('public_selection').set_index('case')
    b=[[case.split('_')[-1],str(int(count.loc[case])),str(int(extra.loc[case,'picked'])),*data(q.loc[case],['A','A-V3','proposed'],1),
         *data(q.loc[case],['Q-CD','C-iter','field','dense'],1)] for case in SAMPLES]
    yield table('S11','Diagnostic Challenge profiles at a 20% cap. Errors are in με.',
        ['Case','Nodes','Fits','Affine','Plane','Selective','Q–CD','Cubic IC','Grid','Dense'],[1.25,1.35,1.05,1.63,1.65,1.93,1.54,1.88,1.63,1.63],b,
        'Nodes gives the joint interior count for all errors, including convergence of the iterative cubic control. Fits counts the full grid locations used by Selective. The joint support excludes one to three additional nodes in Sample 14.',9.05)
    stage=df('stage').query("scope=='interior'").sort_values('index')
    b=[[str(int(v['index'])),num(v.expected_u,5),num(v.mean_u,5),num(v.bias_u,5),num(v.rms_u,5),
        *data(v,['A_rmse','V3_rmse','previous_rmse','proposed_rmse'],1)] for _,v in stage.iterrows()]
    yield table('S12','Translation-stage results at the 1025 common interior nodes.',
        ['Pair','Nominal','Mean u','Bias','RMSE u','Affine','Plane','Strip','Selective'],
        [1,1.95,1.95,1.8,1.9,1.5,1.5,1.48,1.86],b,
        'Nominal is the image translation implied by the stage motion. The next three columns report the measured mean, signed bias and displacement RMSE in pixels. The last four give apparent axial strain RMSE in με. The first image is the reference for all ten pairs.',9.10)
    tab=df('aa_counts').set_index('series')
    triples=df('aa_summary').query("scope=='valid' and domain=='points'").set_index('series')
    b=[]
    for seq in SEQ:
        row=tab.loc[seq];q=triples.loc[seq]
        b.append([seq[4:],str(int(row.pairs)),f'{int(row.possible):,}',f'{int(row.valid):,}',str(int(row.new_selected)),
                 *data(q,['A_pooled','V3_pooled','proxy_pooled','selected_pooled'],1)])
    yield table('S13','Pairwise coverage and pooled three-frame closure RMS (με).',
        ['Series','Pairs','Requested','Valid','Fits','Affine','Plane','Grid','Selective'],
        [1.65,1.18,2.34,2.33,1.25,1.5,1.45,1.5,1.89],b,
        'Counts cover consecutive pairs. Pooled closure sums squared residuals over all valid node–window pairs before taking the square root. Windows share images. The pooled and median-window summaries answer different questions.',9.15)
    cl=df('clover').query('frame==70').set_index(['area','scope'])
    b=[]
    for area,alias in [('material','Material'),('rim','Rim')]:
        for group,label in [('valid','All'),('interior','Interior'),('previous','Strip fits'),('proxy_change','Positive weight')]:
            q=cl.loc[(area,group)]
            b.append([alias,label,f'{int(q.n):,}',*data(q,['A_rms','V3_rms','previous_rms','selected_rms'],1)])
    yield table('S14','RMS differences from the UFreckles axial slope at CLOVER frame 70 (με).',
        ['Region','Nodes','Count','Affine','Plane','Strip','Selective'],[2.4,3.4,2.05,1.9,1.9,1.9,2.2],b,
        'The expensive set for Selective is empty on this frame. The positive-weight rows identify the points that used a grid prediction. The rim interior requires a complete valid material stencil centred in the rim.')
    parts=df('timing_parts').set_index(['case','method'])
    b=[]
    for case,name in zip(BENCH,BN):
        for code,label in [('proposed','D'),('mixed','M')]:
            a=parts.loc[(case,code)]
            b.append([name.replace('CLOVER 70','C70')+' '+label,*data(a,['convert','initial','upload','spline','affine','decision','higher','return','residual_time','total'],2)])
    yield table('S15','Additive mean time per frame for Selective (ms).',
        ['Image','Cast','Init.','H2D','Spline','Affine','Grid','Fit','D2H','Other','Total'],
        [2.22,1.22,1.51,1.29,1.42,1.55,1.31,1.1,1.19,1.32,1.61],b,
        'D and M denote double and mixed precision. Cast includes any transpose. Init. is the CPU initial guess. H2D and D2H are the two transfer directions. Grid includes the score and sorting. Other is wall time less the preceding components. Rounding can change the sum by a few hundredths of a millisecond.',8.75)
    timing=df('timing_summary').set_index(['case','method'])
    b=[]
    for case,label in zip(BENCH,BN):
        for k,m in [('A','Affine'),('proposed','Selective'),('mixed','Mixed'),('CPU','OpenMP')]:
            a=timing.loc[(case,k)]
            b.append([label,m,*data(a,['total_ms_q1','total_ms','total_ms_q3','prep_wall_ms','reference_convert_ms'],2),
                      num(a.device_mib,1) if k!='CPU' else '–'])
    yield table('S16','Wall-time quartiles, one-time preparation and device buffers.',
        ['Image','Method','Q1','Median','Q3','Prepare','Ref. cast','MiB'],[2.5,2.12,1.6,1.8,1.6,1.9,1.95,1.62],b,
        'All times are in ms. Each quartile uses 30 runs. Prepare is one observed setup time including allocation and reference preparation. Ref. cast gives the separate reference conversion. Buffers exclude CUDA context and driver allocations.',9.15)
    b=[]
    rr=df('resources').query('r==15')
    for tag in ['double','mixed']:
        for name in ['affine','quadratic','iterative','residual','neighbors','decisions']:
            row=rr[(rr.precision==tag)&(rr.kernel==name)].iloc[0]
            b.append([tag.capitalize(),dict(affine='Affine',quadratic='Quadratic',iterative='Cubic IC',residual='Cubic fit',neighbors='Stencil',decisions='Decision')[name],
                      *data(row,['threads','regs','shared_bytes','local_bytes','active_blocks']),num(row.occupancy_bound*100,1)])
    yield table('S17','Kernel resources for a 31 px subset on the RTX 4080.',
        ['Storage','Kernel','Threads','Regs','Shared','Local','Blocks','Limit (%)'],[2.0,2.35,1.8,1.4,2.1,1.7,1.7,2.15],b,
        'Threads and shared bytes are per block. Registers and local bytes are per thread. Blocks denotes the maximum number of resident blocks per streaming multiprocessor. Limit is the corresponding theoretical occupancy. Only the mixed affine and selective paths were timed.',9.3)
    b=[]
    for case,label in zip(BENCH,BN):
        t=timing.loc[case]
        b.append([label,*[num(t.loc[k,'total_ms'],2) for k in
                  ['field','small_A','small_Q','Q','C-iter','raw-C','mixed_A','CPU_A']]])
    yield table('S18','Additional median wall times per target (ms).',
        ['Image','Grid','A21','Q21','Q31','Cubic IC','Raw C','Mix. A','CPU A'],
        [2.4,1.5,1.5,1.6,1.6,1.9,1.6,1.6,1.7],b,
        'A and Q indicate affine and quadratic fits. The numbers are subset widths in pixels. Cubic IC is the iterative control. Raw C adds a cubic increment to every converged affine slope. The last two columns report mixed-precision GPU and double-precision OpenMP affine times. Derivatives of quadratic displacements are computed separately.',9.05)
    gauge=df('gauge_summary').set_index(['dataset','reference','scope'])
    b=[]
    for key,label in zip(ORDER,LABEL):
        row=gauge.loc[(key,'truth','full')]
        b.append([label,*data(row,['A_mean','V3_mean','Grid_mean','S_mean'],1)])
    yield table('S19','Mean RMS errors over 20 px gauges on the controlled images (με).',
        ['Field','Affine','Plane','Grid','Selective'],[3,2.5,2.5,2.5,2.5],b,
        'Each image contributes 513 gauges. The endpoint difference is evaluated directly from the prescribed displacement. Each entry averages 64 image-level RMS errors.',9.25)
    b=[]
    for seq in SEQ:
        for ref in ['Q21','Q31','A']:
            for scope in ['full','affected']:
                row=gauge.loc[(seq,ref,scope)]
                b.append([seq[4:],ref,'All' if scope=='full' else 'Affected',
                          f'{int(row.n):,}',str(int(row.frames)),*data(row,['A','V3','Grid','S'],1)])
    yield table('S20','Pooled RMS disagreement over 20 px gauges in AA5086 (με).',
        ['Series','Ends','Gauges','Count','Pairs','Affine','Plane','Grid','Selective'],
        [1.65,1.26,1.77,1.91,1.20,1.87,1.91,1.91,1.96],b,
        'The second column identifies the endpoint displacements. Q21 and Q31 use quadratic fits with subset sides of 21 and 31 px. A uses the original affine fit. The counts refer to gauge observations and the number of consecutive image pairs contributing to that row.',9.0)
def tables():return {a['key']:a for a in [*main_tables(),*supplemental()]}
if __name__=='__main__':dump('tables.json',tables(),CACHE)
