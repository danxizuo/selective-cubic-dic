"""在实拍位移台图像上叠加已知的数字变形。该试验属于混合检验。"""
from .common import *
from .nulls import stage
from .scores import interior,values
from .collect import fit
from scipy.ndimage import map_coordinates,spline_filter
PEAK=(.001,.0025,.005,.01,.02,.04,.06)
ANGLE=(0,30,60)
L=11.
def evaluate(i,f,g,shift):
    height,width=f.shape
    x0=(width-1)/2;y0=(height-1)/2
    v,u=np.indices(g.shape,dtype=float)
    p=spline_filter(g/255.,order=5,mode='mirror')
    y,x=np.mgrid[30:height-29:10,30:width-29:10].reshape(2,-1)
    for angle in ANGLE:
        c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
        def analytic(x,y):
            z=np.tanh((c*(x-x0)+s*(y-y0))/L)
            return shift+peak*L/c*z, peak*(1-z*z)
        for size in PEAK:
            for sign in (1,-1):
                peak=sign*size
                X=u-shift
                for _ in range(6):
                    d,e=analytic(X,v)
                    X=X-(X+d-u)/(1+e)
                assert abs(X+analytic(X,v)[0]-u).max()<1e-9
                # 未变形时采样位置恰好是整数。插值在实拍目标图中进行。
                target=map_coordinates(p,[v,X+shift],order=5,mode='mirror',prefilter=False)
                target=np.clip(np.rint(target*255),0,255)/255.
                ut,et=analytic(x,y)
                a=fit(f/255.,target,x,y,np.zeros((len(x),2)))
                a.update(x=x,y=y,ut=ut,et=et)
                m=interior(a)&(a['status2']==0)&(a['status3']==0)&(a['status_res']==0)
                v0=values(a)
                m&=np.isfinite(v0['Q-CD'])&np.isfinite(v0['Q-V3'])
                for roi,reg in [('joint',m),('band',m&(abs(et)>=size/2))]:
                    yield dict(frame=i,shift=shift,angle=angle,peak=size,sign=sign,region=roi,
                        common=reg.sum(),total=len(x),valid=interior(a).sum(),picked=a['selected'].sum(),
                        picked_region=a['selected'][reg].sum(),**{key:1e6*rmse((v0[key]-et)[reg])
                        for key in ('A','Q','A-CD','A-V3','Q-CD','Q-V3','raw-C','C-iter','field','dense','proposed')})
if __name__=='__main__':
    write('measured_texture.csv',(row for args in stage() for row in evaluate(*args)))
