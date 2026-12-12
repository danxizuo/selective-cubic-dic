"""两个尺度的斜率差、二维偏差估计和选择性修正。"""
from .common import np
from scipy.ndimage import correlate1d,minimum_filter
from scipy.signal import correlate2d

def gradient_weights(size):
    """等权方窗拟合一次位移曲面，返回对中心位移的水平导数权重（单位网格）。"""
    x=np.arange(size)-size//2
    return np.broadcast_to(x,(size,size))/(size*(x@x))

def plane(u,h,size=3):
    # 仅对完整窗口计算。比较不同窗口时取共同有效域。
    b=size//2
    out=np.full_like(u,np.nan)
    out[b:-b,b:-b]=correlate2d(u,gradient_weights(size),mode='valid')/h
    return out

def shapes(a):
    return len(np.unique(a['y'])),len(np.unique(a['x']))

def fields(a,mask=None):
    shape=shapes(a)
    if mask is None:mask=np.isfinite(a['e'])
    return tuple(np.where(mask,a[k],np.nan).reshape(shape) for k in ['e','u','se'])

def predictors(a,r=15,h=10,mask=None):
    e,u,se=fields(a,mask)
    gauge=plane(u,h)
    # 垂直于差分方向按 1:2:1 平滑。3x3 中心对称的离散二阶差分。
    smooth=np.array([1,2,1])/4
    second=np.array([1,-2,1])/h**2
    grad=np.array([-1,0,1])/(2*h)
    alpha=(3*r*(r+1)-1)/30
    beta=r*(r+1)/6
    kernel=-alpha*np.outer(smooth,second)-beta*np.outer(second,smooth)
    conv=lambda k:correlate2d(e,k,mode='same',boundary='fill',fillvalue=np.nan)
    p=conv(kernel)
    gx=conv(np.outer(smooth,grad))
    gy=conv(np.outer(grad,smooth))
    spread=np.hypot(gx,gy)*h
    # 噪声归一化保留相邻子区独立的工作近似。下面的数值仅用于相对排序。
    sp=np.sqrt(correlate2d(se*se,kernel**2,mode='same',boundary='fill',fillvalue=np.nan))
    return dict(e=e,g=gauge,p=p,grad=spread,s=se,sp=sp,d=e-gauge)

def choose(score,cap):
    flat=score.ravel()
    idx=np.flatnonzero(np.isfinite(flat)&(flat>0))
    use=idx[np.argsort(-flat[idx],kind='stable')[:cap]]
    sel=np.zeros(len(flat),bool)
    sel[use]=True
    return sel.reshape(score.shape)

def variance_penalty(r):
    m2,m4,m6=[np.mean(np.arange(-r,r+1,dtype=float)**k) for k in (2,4,6)]
    return m4*m4/(m2*m6-m4*m4)+m2*m2/(m4-m2*m2)

def policy(a,r=15,h=10,mask=None,theta=1.5,tau=1.5,win=5,energy_window=3,axis_only=False,
           no_mix=False,no_shrink=False,flat_score=False,center=None):
    """三次投影只使用图像，参考位移与参考应变均不参与选点。"""
    f=predictors(a,r,h,mask)
    e,g,p,se,sp=[f[k] for k in ('e','g','p','s','sp')]
    use=np.isfinite(e+g+se)
    if axis_only:
        k=-(3*r*(r+1)-1)/(30*h*h)*np.outer([.25,.5,.25],[1.,-2.,1.])
        p=correlate2d(e,k,mode='same',fillvalue=np.nan)
        sp=np.sqrt(correlate2d(se**2,k**2,mode='same',fillvalue=np.nan))
    def weighted(v,ker):
        return correlate2d(np.where(use,v,0.),ker,mode='same')
    def mean(v):
        return weighted(v,kernel)/n
    kernel=np.ones((win,win))
    n=np.maximum(1,weighted(use,kernel))
    # 对比相邻点的直接斜率和位移平面。只保留正相关部分。
    ve=np.maximum(0,mean(e*e)-mean(e)**2)
    vg=np.maximum(0,mean(g*g)-mean(g)**2)
    cov=np.maximum(0,mean(e*g)-mean(e)*mean(g))
    signal=np.minimum(ve,cov**2/np.maximum(vg,1e-30))
    co=np.sqrt(signal/np.maximum(np.maximum(ve-signal,mean(se*se)),1e-30))
    share=np.clip((co-theta)/(2*theta),0,1)
    z2=np.where(use,p**2/np.maximum(sp**2,1e-30),0)
    filt={1:[1],3:[1,2,1],5:[1,4,6,4,1]}[energy_window]
    kernel=np.outer(filt,filt)
    n=np.maximum(1,weighted(use,kernel))
    energy=mean(z2)
    w=share**2*np.maximum(0,1-tau*tau/np.maximum(energy,1e-30))
    w=np.where(use,w,0)
    if no_shrink:w=np.where(w>0,1.,0.)
    p=np.where(use,p,0.)
    # 缺少邻点时复制本点的预测量，防止孔洞或边界生成虚假梯度。
    def neighbor(k,axis):
        v=np.roll(use,k,axis=axis)
        if axis==0:v[0 if k>0 else -1,:]=False
        else:v[:,0 if k>0 else -1]=False
        return np.where(v,np.roll(p,k,axis=axis),p)
    d2=sum(((neighbor(-1,k)-neighbor(1,k))/(2*h))**2 for k in (0,1))
    score=w*w*(p*p+(0 if flat_score else r*r*d2))-variance_penalty(r)*se*se
    if center is not None: score=np.where(z2>=center**2,score,-1)
    score=np.where(use,score,0)
    base=e if no_mix else np.where(use,g+share*(e-g),e)
    return dict(base=base.ravel(),pred=p.ravel(),weight=w.ravel(),priority=score.ravel(),
                mix=np.where(use,share,1).ravel(),coherence=np.where(use,co,0).ravel(),
                energy=np.where(use,energy,0).ravel(),gauge=np.where(use,g,e).ravel())

def replay(a,params,cap=.20,dense=False):
    selected=choose(params['priority'],int(len(a['e'])*cap))
    if dense:selected=np.ones_like(selected)
    delta=a['de'] if 'de' in a else a['delta']
    q=np.where(selected & np.isfinite(delta),delta,params['pred'])
    return params['base']+params['weight']*q,selected

def controls(a,h=10,mask=None):
    """一阶、二阶位移的有限差分和局部平面斜率，对照采用共同有效域。"""
    if mask is None:mask=np.ones(len(a['e']),bool)
    out={}
    for tag,key in [('A','u'),('Q','u2')]:
        if key not in a:continue
        u=np.where(mask,a[key],np.nan).reshape(shapes(a))
        out[tag+'-CD']=np.gradient(u,h,axis=1).ravel()
        for size in (3,5,7):
            out[tag+f'-V{size}']=plane(u,h,size).ravel()
    return out
