"""固定峰值为 2%，单独改变宽度和法向角。试验计划见 width_plan.md。"""
from .common import *
from .scenes import grid, Texture, motion, NOISE, H, W
from .collect import fit
from .scores import values, interior, eligible
from .tracker import Tracker
from scipy.ndimage import map_coordinates
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

SEEDS=range(53001,53017)
ANGLES=(0,30,60,75)
WIDTHS=(3,6,11,16,24,32)
PEAK=.02
BASELINE=.001
METHODS=['A','A-V3','Q21-CD','Q-CD','C-iter','field','proposed','dense']
F=np.array([[1.001,.003],[-.002,.9996]])
FI=np.linalg.inv(F)
XC=(W-1)/2
YC=(H-1)/2

def normal(angle):
    return np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))

def deform(x,y,c,s,offset,width):
    z=np.tanh(((x-XC)*c+(y-YC)*s-offset)/width)
    return .37+.001*(x-XC)+.003*(y-YC)+z*PEAK*width/c,-.26-.002*(x-XC)-.0004*(y-YC)

def render(t,angle,width):
    # 分离已知仿射项，在每个采样点只需求解法向距离。
    c,s=normal(angle)
    dist=t.phase*5/np.pi
    amp=PEAK*width/c
    k=(c*FI[0,0]+s*FI[1,0])*amp
    target=np.zeros_like(t.X)
    for i,j in ((-.25,-.25),(.25,-.25),(-.25,.25),(.25,.25)):
        rx=t.X+i-XC-.37
        ry=t.Y+j-YC+.26
        x0=FI[0,0]*rx+FI[0,1]*ry
        y0=FI[1,0]*rx+FI[1,1]*ry
        d0=c*x0+s*y0-dist
        d=d0.copy()
        for _ in range(6):
            z=np.tanh(d/width)
            d-=(d+k*z-d0)/(1+k*(1-z*z)/width)
        add=amp*np.tanh(d/width)
        x=x0-FI[0,0]*add+XC
        y=y0-FI[1,0]*add+YC
        u,v=deform(x,y,c,s,dist,width)
        assert max(abs(x+u-t.X-i).max(),abs(y+v-t.Y-j).max())<1.e-8
        target+=map_coordinates(t.coeff,[y*4+1.5,x*4+1.5],order=5,mode='reflect',prefilter=False)/4
    return target

def cache_path(seed):
    return CACHE/f'width_{seed}.npz'

def generate(seed):
    t=Texture(seed)
    data={'offset':t.phase*5/np.pi,'blur':t.blur}
    for angle in ANGLES:
        for width in WIDTHS:
            target=render(t,angle,width)
            for noise in NOISE:
                f,g=t.pair('uniform',noise,ideal=target)
                data[f'f{noise}']=f
                data[f'g{angle}_{width}_{noise}']=g
    np.savez(cache_path(seed),**data)
    return seed

def run_seed(seed):
    x,y=grid()
    start=np.zeros((len(x),2))
    with np.load(cache_path(seed)) as t:
        offset=float(t['offset'])
        for angle in ANGLES:
            c,s=normal(angle)
            d=(x-XC)*c+(y-YC)*s-offset
            for width in WIDTHS:
                truth=BASELINE+PEAK/np.cosh(d/width)**2
                # 单独用位移差分检验真值公式。
                step=1.e-4
                a1=deform(x+step,y,c,s,offset,width)[0]
                a2=deform(x-step,y,c,s,offset,width)[0]
                np.testing.assert_allclose((a1-a2)/(2*step),truth,rtol=0,atol=5.e-11)
                for noise in NOISE:
                    f=t[f'f{noise}']/255.
                    g=t[f'g{angle}_{width}_{noise}']/255.
                    a=fit(f,g,x,y,start)
                    a.update(x=x,y=y,et=truth)
                    with Tracker(f,x,y,'quadratic',10) as tr:
                        q=tr.frame(g,start)
                    readouts=values(a)
                    small=np.where(q['status']==0,q['u'],np.nan)
                    readouts['Q21-CD']=(np.roll(small,-1)-np.roll(small,1))/20
                    common=interior(a)&eligible(a)&(q['status']==0)
                    for key in METHODS:common&=np.isfinite(readouts[key])
                    strip=common&(abs(d)<=5)
                    assert strip.any() and common.any()
                    info=dict(seed=seed,angle=angle,width=width,fwhm=2*np.arccosh(np.sqrt(2))*width,
                              noise=noise,offset=offset,blur=float(t['blur']),requested=len(x),common=common.sum(),
                              strip=strip.sum(),picked=a['selected'].sum(),failed_A=(a['status']!=0).sum(),
                              failed_Q21=(q['status']!=0).sum(),failed_Q31=(a['status2']!=0).sum(),
                              failed_C=(a['status3']!=0).sum(),failed_res=(a['status_res']!=0).sum())
                    for key in METHODS:
                        e=readouts[key]
                        yield dict(**info,method=key,rmse=rmse((e-truth)[common])*1.e6,
                                   response=(e[strip]-BASELINE).sum()/(truth[strip]-BASELINE).sum(),
                                   near_rmse=rmse((e-truth)[strip])*1.e6)

def summarise():
    table=pd.read_csv(OUT/'width.csv')
    draws=np.random.default_rng(17043).integers(0,16,(10000,16))
    rows=[]
    for (angle,width),group in table.groupby(['angle','width']):
        for metric in ('rmse','response','near_rmse'):
            per=group.pivot_table(index='seed',columns='method',values=metric)
            assert len(group)==32*len(METHODS) and per.shape==(16,len(METHODS))
            for key in METHODS:
                values=per[key].to_numpy()
                contrast=per.proposed.to_numpy()-values
                low,high=np.quantile(values[draws].mean(axis=1),[.025,.975])
                lo,hi=np.quantile(contrast[draws].mean(axis=1),[.025,.975])
                rows.append(dict(angle=angle,width=width,fwhm=group.fwhm.mean(),common=group.common.mean(),
                    fraction=group.picked.mean()/651,method=key,metric=metric,mean=values.mean(),
                    low=low,high=high,difference=contrast.mean(),lo=lo,hi=hi))
    write('width_summary.csv',rows)
if __name__=='__main__':
    import sys
    if '--summary' not in sys.argv:
        with ProcessPoolExecutor(6) as pool:
            for seed in pool.map(generate,SEEDS):
                print('Texture',seed,flush=True)
        def cases():
            for seed in SEEDS:
                yield from run_seed(seed)
                print('Evaluated',seed,flush=True)
        write('width.csv',cases())
    summarise()
