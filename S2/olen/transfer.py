"""对离散方窗作精确求积，检查三次投影的噪声代价及正弦响应。"""
from .common import *
from .estimator import variance_penalty
def kernels(r):
    v=np.arange(-r,r+1,dtype=float)
    x,y=np.meshgrid(v,v)
    m2,m4,m6=[np.mean(v**k) for k in [2,4,6]]
    aff=x/m2
    cx=-(m4/m2)*(x**3-m4/m2*x)/(m6-m4*m4/m2)
    cy=-x*(y**2-m2)/(m4-m2*m2)
    q=aff+cx+cy
    return x,y,aff,q,np.array([m2,m4,m6])
def test():
    rows=[]
    for r in [10,15,20]:
        x,y,a,q,m=kernels(r)
        d=np.array([(x**(u-j)*y**j).ravel() for u in range(4) for j in range(u+1)]).T
        actual=np.linalg.pinv(d)[1]*x.size
        np.testing.assert_allclose(actual,q.ravel(),rtol=0,atol=1.e-11)
        penalty=variance_penalty(r)
        np.testing.assert_allclose(np.mean(q*q)/np.mean(a*a)-1,penalty)
        np.testing.assert_allclose(np.sum(a*(q-a)),0,atol=1e-11)
        rows.append(dict(r=r,m2=m[0],m4=m[1],m6=m[2],alpha=m[1]/(6*m[0]),beta=m[0]/2,
                     penalty=penalty,ratio=np.sqrt(1+penalty),difference=abs(actual-q.ravel()).max()))
    write('ideal_tests.csv',rows)
def waves(r=15,h=10):
    x,y,aff,cubic,m=kernels(r)
    alpha=m[1]/(6*m[0]);beta=m[0]/2
    rows=[]
    for angle in [0,15,30,45,60,75]:
        t=np.deg2rad(angle)
        for period in np.arange(20,301,1.):
            a,b=2*np.pi/period*np.array([np.cos(t),np.sin(t)])
            s=np.sin(a*x+b*y)/a
            A=np.mean(aff*s)
            C=np.mean(cubic*s)
            D=np.mean(np.cos(a*x+b*y))
            gauge=D*np.sinc(a*h/np.pi)*(1+2*np.cos(b*h))/3
            g=4/h**2*(alpha*np.sin(a*h/2)**2*np.cos(b*h/2)**2+beta*np.sin(b*h/2)**2*np.cos(a*h/2)**2)
            rows.append(dict(r=r,h=h,theta=angle,period=period,affine=A,cubic=C,plane=gauge,
                             field=A*(1+g),gain=g,phase_factor=r*r/h**2*(np.sin(a*h)**2+np.sin(b*h)**2)))
    write('ideal_response.csv',rows)
def noise():
    from .collect import SEEDS,saved
    from .scores import interior
    rows=[]
    for seed in SEEDS:
        for info,a in saved(seed):
            if info['case'] not in ('uniform','weak'):continue
            m=interior(a)
            def rms(x):return rmse(x[m])*1e6
            err=a['e']-a['et']
            d=a['de']
            rows.append(dict(**info,affine=rms(err),se=rms(a['se']),old_se=rms(a['se_old']),
                        correction=rms(d),cubic=rms(err+d),proposed=rms(a['out']-a['et']),
                        sd_ratio=np.std((err+d)[m])/np.std(err[m]),cross=2e12*np.mean(err[m]*d[m])))
    write('noise_diagnostics.csv',rows)
if __name__=='__main__':test();waves();noise()
