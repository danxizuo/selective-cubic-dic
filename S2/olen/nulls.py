"""平移、均匀拉伸和纹理敏感性。位移台使用原包内的位置表。"""
from .common import *
from .tracker import Tracker
from .scores import interior
from buaa_test import pairs,SHA
from external_tests import image,TAU,Tracker as Prior,original
from zipfile import ZipFile
from scipy.ndimage import gaussian_filter
import xml.etree.ElementTree as ET
import io,cv2
cv2.setNumThreads(1)
S16='55b1c75d254367054fdbb3c5159886688358ddf7593416dc7dcc0642b9fe3a54'

def stage():
    p=ROOT/'external/Sample16.zip'
    assert sha(p)==S16
    with ZipFile(p) as z:
        names=sorted(k for k in z.namelist() if k.endswith('.tif'))
        with ZipFile(io.BytesIO(z.read('Sample16/Stage position information.xlsx'))) as a:
            raw=ET.fromstring(a.read('xl/worksheets/sheet1.xml'))
            entries={c.get('r'):c.findtext('{*}v') for c in raw.findall('.//{*}c')}
            steps=np.array([float(entries['A'+str(i)]) for i in range(4,15)])
        f=image(z,names[0])
        for i,n in enumerate(names[1:],1):
            # 目标图的像点朝左移动，台面向右为正。用帧间增量作比较。
            yield i,f,image(z,n),-(steps[i]-steps[0])

def buaa():
    with ZipFile(ROOT/'external/buaa.zip') as z:
        assert z.comment.decode()==SHA
        path=z.namelist()[0]+'data/data#'
        for g,n,ref,tar,u,e in [*pairs(),('disputed',5,'4/00.bmp','4/05.bmp',None,.001)]:
            f,t=[image(z,path+k) for k in (ref,tar)]
            yield g,n,tar,f,t,u,e

def start(f,g,x,y,kind):
    seed=np.zeros((len(x),2))
    if kind in ['tensile','disputed']:
        for i in np.unique(x):
            a=f[30:471,i-10:i+11].astype(float).ravel()
            b=np.array([g[30:471,i+j-10:i+j+11].ravel() for j in range(-6,7)],float)
            seed[x==i,0]=np.argmax(original.d.normal(b)@original.d.normal(a[None])[0])-6
    return seed

def measure(f,g,kind,n,tar,u,e,smooth=False):
    y,x=np.mgrid[30:f.shape[0]-29:10,30:f.shape[1]-29:10].reshape(2,-1)
    s=start(f,g,x,y,kind)
    f=f/255.; g=g/255.
    if smooth:f,g=[gaussian_filter(a,1.) for a in (f,g)]
    with Tracker(f,x,y) as tr:a=tr.frame(g,s)
    with Prior(f,x,y) as tr:b=tr.frame(g,s,TAU)
    fields={'A':a['e'],'V3':a['gauge'],'proposed':a['out'],'previous':b['e']+b['corrected']}
    ok=a['status']==0
    np.testing.assert_array_equal(ok,b['status']==0)
    for region,m in [('valid',ok),('interior',interior(dict(a,x=x,y=y)))]:
        base=dict(group=kind,index=n,target=tar,smooth=int(smooth),scope=region,expected_u='' if u is None else u,expected_e=e,
            n=len(x),converged=int(ok.sum()),low_cc=int((ok&(a['zncc']<.9)).sum()),
            limit=int((a['status']==5).sum()),used=int(m.sum()),picked=int((m&(a['selected']==1)).sum()),
            old_picked=int((m&(b['selected']==1)).sum()),changed=int((m&(abs(a['e']-a['out'])>1.e-12)).sum()),
            mean_u='',bias_u='',rms_u='',u_slope='',zncc='',mean_iters='')
        if m.any():
            vals=a['u'][m]
            base.update(mean_u=np.mean(vals),bias_u=np.mean(vals)-u if u is not None else '',
                      rms_u=rmse(vals-u) if u is not None else '',u_slope=np.polyfit(x[m],vals,1)[0],
                      zncc=np.median(a['zncc'][m]),mean_iters=np.mean(a['steps'][m]))
        for label,field in fields.items():
            err=1e6*(field[m]-e)
            base[label+'_rmse']=rmse(err) if m.any() else ''
            base[label+'_mean']=field[m].mean() if m.any() else ''
            base[label+'_sse']=err@err
        yield base

def char(f,n):
    f=f.astype(float)
    smooth=gaussian_filter(f,1)
    def gradient(a):
        y,x=np.gradient(a)
        return np.mean(np.hypot(x,y))
    return dict(texture=n,mean=f.mean(),sd=f.std(),lag1=np.corrcoef(f[:,1:].ravel(),f[:,:-1].ravel())[0,1],
                lag5=np.corrcoef(f[:,5:].ravel(),f[:,:-5].ravel())[0,1],
                highpass=(f-smooth).std(),gradient=gradient(f),smooth_gradient=gradient(smooth))

def main():
    experiments=[];tex=[]
    for group,n,k,f,g,u,e in buaa():
        experiments.extend(measure(f,g,group,n,k,u,e))
        if group=='texture':
            if k.endswith('/01.bmp'):tex.append(char(f,n))
            experiments.extend(measure(f,g,group,n,k,u,e,True))
    write('null_buaa.csv',experiments)
    write('texture.csv',tex)
    for name in ['texture','tensile','noise','disputed']:
        sel=[v for v in experiments if v['group']==name and v['scope']=='valid' and not v['smooth']]
        print(name,*[sum(r[k] for r in sel) for k in ['n','used','picked','old_picked']])
    stage_rows=[]
    for i,f,g,u in stage():
        stage_rows.extend(measure(f,g,'stage',i,str(i),u,0.))
    write('stage.csv',stage_rows)
    t=[v for v in stage_rows if v['scope']=='interior']
    print('Sample16',sum(r['picked'] for r in t),np.max([abs(r['bias_u']) for r in t]))
    assert all(abs(r['bias_u'])<.1 for r in t)
    with ZipFile(ROOT/'external/buaa.zip') as z:
        path=z.namelist()[0]+'data/data#6/'
        import hashlib
        hashes=[hashlib.sha256(z.read(path+k+'.tif')).hexdigest() for k in ('0','1')]
        labels=['Reference','Deformed']
        files=ROOT/'DIC_Challenge_2D/Star2'
        assert hashes==[sha(files/('DIC_Challenge_Wave_'+lab+'_Noisy.tif')) for lab in labels]
        dump('known_overlap.json',dict(buaa6_equals_star2=hashes))

if __name__=='__main__':main()
