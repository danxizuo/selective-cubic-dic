"""解析位移、连续逆映射与独立图像对。目标图生成和 DIC 求解使用不同插值阶次。"""
from .common import *
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter
H,W=261,361
SEEDS=tuple(range(31001,31033))
NOISE=(1.,4.)
CASES=('uniform','weak','band0','band30','band60','band75','sine','cross','spot','step')

def grid(step=10):
    x,y=np.meshgrid(np.arange(30,W-30,step),np.arange(30,H-30,step))
    return x.ravel(),y.ravel()

def motion(x,y,case,phase,offset=None):
    """返回第一、第二位移分量及其四个导数。所有坐标单位均为像素。"""
    X=x-(W-1)/2
    Y=y-(H-1)/2
    u=.37+.001*X+.003*Y
    v=-.26-.002*X-.0004*Y
    ux,uy,vx,vy=(np.full_like(X,b,dtype=float) for b in (.001,.003,-.002,-.0004))
    if case.startswith('band'):
        theta=np.deg2rad(float(case[4:]))
        c,s=np.cos(theta),np.sin(theta)
        d=phase*5/np.pi if offset is None else offset
        z=np.tanh((c*X+s*Y-d)/11.)
        u+=.72*z;v-=.22*z
        f=(1-z*z)/11.
        ux+=.72*c*f;uy+=.72*s*f
        vx-=.22*c*f;vy-=.22*s*f
    elif case in ('weak','sine'):
        amp,period=(.044,89.) if case=='weak' else (.46,61.)
        k=2*np.pi/period
        p=k*(.8*X+.6*Y)+phase
        u+=amp*np.sin(p)
        ux+=.8*amp*k*np.cos(p)
        uy+=.6*amp*k*np.cos(p)
    elif case=='cross':
        p=2*np.pi*X/72+phase
        q=2*np.pi*Y/85-.5*phase
        a,b=np.sin(p)*np.cos(q),np.cos(p)*np.sin(q)
        c,d=np.cos(p)*np.cos(q),np.sin(p)*np.sin(q)
        u+=.62*a;v-=.31*b
        ux+=.62*2*np.pi/72*c;uy-=.62*2*np.pi/85*d
        vx+=.31*2*np.pi/72*d;vy-=.31*2*np.pi/85*c
    elif case=='spot':
        i=X-12*np.cos(phase);j=Y-12*np.sin(phase)
        m=np.exp(-.5*((i/20)**2+(j/14)**2))
        u+=1.7*m;v-=.85*m
        ux-=1.7*m*i/400;uy-=1.7*m*j/196
        vx+=.85*m*i/400;vy+=.85*m*j/196
    elif case.startswith('step'):
        theta=np.deg2rad(float(case[4:] or '0'))
        c,s=np.cos(theta),np.sin(theta)
        d=phase*5/np.pi if offset is None else offset
        t=c*X+s*Y-d
        u+=.045*np.clip(t,-20,20)
        ux+=.045*c*(abs(t)<20);uy+=.045*s*(abs(t)<20)
    elif case!='uniform':raise ValueError(case)
    return u,v,ux,uy,vx,vy

class Texture:
    def __init__(self,seed):
        self.seed=seed
        rng=np.random.default_rng(seed)
        self.phase=rng.uniform(-np.pi,np.pi)
        self.blur=rng.uniform(1.10,2.05)
        self.scale=4
        # 4 倍采样的泊松点场。反射边界与四点像素面积积分。
        a=gaussian_filter(rng.poisson(.036,(H*4,W*4)).astype(float),self.blur*4,mode='reflect')
        a=.5-.32*np.tanh((a-a.mean())/a.std())
        self.coeff=spline_filter(a,order=5,mode='reflect')
        self.Y,self.X=np.indices((H,W),dtype=float)
        self.reference=self.render(None)
    def render(self,case,offset=None):
        im=np.zeros_like(self.X)
        for i,j in ((-.25,-.25),(.25,-.25),(-.25,.25),(.25,.25)):
            dx,dy=self.X+i,self.Y+j
            x=dx.copy();y=dy.copy()
            if case is not None:
                for _ in range(6):
                    u,v,ux,uy,vx,vy=motion(x,y,case,self.phase,offset)
                    rx,ry=x+u-dx,y+v-dy
                    det=(1+ux)*(1+vy)-vx*uy
                    x-=(rx*(1+vy)-uy*ry)/det
                    y-=(ry*(1+ux)-vx*rx)/det
                if max(np.max(abs(rx)),np.max(abs(ry)))>1e-8:raise ValueError('逆映射未收敛')
            im+=map_coordinates(self.coeff,[y*4+1.5,x*4+1.5],order=5,mode='reflect',prefilter=False)/4
        return im
    def pair(self,case,noise,offset=None,ideal=None):
        rng=np.random.default_rng([self.seed,123])
        if ideal is None: ideal=self.render(case,offset)
        # 同一个种子在各工况复用噪声实现。两帧的噪声独立。
        def encode(v):return np.clip(np.rint(v*255+noise*rng.standard_normal(v.shape)),0,255).astype(np.uint8)
        return encode(self.reference),encode(ideal)
    def truth(self,x,y,case,offset=None):
        u,v,e,uy,vx,vy=motion(x,y,case,self.phase,offset)
        return dict(ut=u,vt=v,et=e,uyt=uy,vxt=vx,vyt=vy)

def prepare_set(seed,phase_test=False):
    t=Texture(seed)
    entries=CASES if not phase_test else ('step','step35','band0','band45')
    out={'blur':t.blur,'phase':t.phase}
    for name in entries:
        for k in range(10 if phase_test else 1):
            off=(k+.5 if phase_test else None)
            ideal=t.render(name,off)
            for noise in ((2.,) if phase_test else NOISE):
                a,b=t.pair(name,noise,off,ideal)
                out['f'+str(int(noise))]=a
                out[f'{name}_{int(noise)}_{k}']=b
    path=CACHE/f'scene_{seed}.npz'
    np.savez(path,**out)
    return seed

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(6) as pool:
        jobs=[pool.submit(prepare_set,s) for s in SEEDS]
        jobs.extend(pool.submit(prepare_set,s,True) for s in range(42001,42013))
        for j in jobs:print(j.result(),flush=True)
