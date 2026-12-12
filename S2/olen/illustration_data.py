"""将作图所需的逐点数据压缩为曲线，便于单独重画。"""
from .common import *
from .collect import SEEDS,saved,public
from .scores import interior,values,classic
from .estimator import shapes
from .scenes import CASES
from scipy.optimize import minimize_scalar
import pandas as pd

def band_profiles():
    # 保留各图像的分箱均值。只将带法向投影坐标接近的点放在同一箱内。
    rows=[]
    for seed in SEEDS:
        for info,a in saved(seed):
            case=info['case']
            if not case.startswith('band'):continue
            phi=np.deg2rad(float(case[4:]))
            d=(a['x']-180)*np.cos(phi)+(a['y']-130)*np.sin(phi)-5*info['phase']/np.pi
            box=np.floor(d/2)*2+1
            ok=interior(a)
            v=values(a)
            data={k:v[k] for k in ('A','A-V3','Q-CD','C-iter','proposed','field','dense')}
            data.update(truth=a['et'],selection=a['selected'],weight=a['weight'])
            for loc in np.unique(box[ok&(abs(box)<52)]):
                m=ok&(box==loc)
                rows.append(dict(**info,center=loc,x=np.mean(d[m]),n=m.sum(),**{k:z[m].mean() for k,z in data.items()}))
    write('band_profiles.csv',rows)
def challenge_profiles():
    rows=[]
    for case in ['Sample14_L5','Sample15_K250']:
        a=public(case)
        v=values(a)
        m=interior(a)
        for j in np.unique(a['x'][m]):
            use=m&(a['x']==j)
            r=dict(case=case,row=j,n=use.sum(),truth=a['et'][use].mean(),picked=a['selected'][use].sum())
            for k in ['A','A-V3','A-CD','Q','Q-CD','previous','curvature','field','dense','proposed']:
                r[k]=v[k][use].mean()
                r['std_'+k]=v[k][use].std(ddof=1)
            rows.append(r)
    write('challenge_profiles.csv',rows)

def wavelength():
    # 公开资料在列起点上有两种读法。固定图中振幅，再把名义波长移动一列，检查结论。
    case='Star6_deformed'
    a=public(case)
    v=values(a)
    rows=[]
    for j in np.unique(a['y']):
        idx=a['y']==j
        x=a['x'][idx]
        lam0=10+(j+1)*290/4000
        if lam0<38:continue
        def fit(lam,d):
            t=2*np.pi*x/lam
            mat=np.column_stack([np.ones(len(x)),np.cos(t),np.sin(t)])
            h=np.linalg.lstsq(mat,d,rcond=None)[0]
            return np.hypot(h[1],h[2])/.05,rmse(mat@h-d)
        opt=minimize_scalar(lambda l:fit(l,a['u'][idx])[1],bounds=(lam0-.9,lam0+.9),method='bounded')
        for r,lam in [('one',lam0),('zero',10+j*290/4000),('endpoints',10+j*290/3999)]:
            for name in ['A','proposed','previous','curvature','C-iter','field']:
                value=fit(lam,v[name][idx])[0]
                rows.append(dict(case=case,col=j,origin=r,period=lam,measured=opt.x,method=name,ratio=value))
    write('wavelength_origin.csv',rows)
def thermal():
    t=pd.read_csv(OUT/'timing_summary.csv')
    m=t[(t.backend=='CUDA')&(t.method.isin(['proposed','mixed']))].copy()
    rows=[]
    for _,r in m.iterrows():
        sample=pd.read_csv(OUT/('time_'+r['case']+'.csv'))
        pixels=sample.frame_pixels.iloc[0]
        names=['convert','initial','upload','spline','affine','decision','higher','return']
        means={k:r[k+'_ms_mean'] for k in names}
        leftover=r.total_ms_mean-sum(means.values())
        rows.append(dict(case=r['case'],method=r['method'],**means,residual_time=leftover,total=r.total_ms_mean,
                         logical_filter_GBs=4*pixels*(8 if r.precision=='double' else 4)/(r.spline_ms*1e6),
                         input_gbs=r.input_GBs,output_gbs=r.output_GBs,buffer_mib=r.device_mib))
    write('timing_parts.csv',rows)

def legacy():
    # 保存旧规则的各个分支，避免把不同的排序、门限和收缩混为一个效应。
    con=pd.read_csv(BASE/'metrics.csv')
    one=pd.read_csv(BASE/'same_mask.csv')
    output=[]
    for k,group in con[con.case.str.startswith(('Sample14','Sample15'))].groupby('case'):
        result={m:float(t.rmse_ue.iloc[0]) for m,t in group.groupby('method')}
        ss=one[one.case==k]
        result['no_shrink']=float(ss[ss.method=='no_shrink'].rmse_ue.iloc[0])
        output.append(dict(case=k,**result))
    write('development_public.csv',output)
    q=pd.read_csv(BASE/'synthetic_summary.csv')
    q.pivot(index=['split','case'],columns='method',values='rmse_ue').to_csv(OUT/'development_synthetic.csv',encoding='utf-8-sig')
if __name__=='__main__':band_profiles();challenge_profiles();wavelength();thermal();legacy()
