"""从已解码灰度图到内存中的数值结果。按随机次序依次执行各方法，不并发跑两个求解器。"""
from .common import *
from .tracker import Tracker,library,KERNELS,NAMES,STAGES
from .collect import named_grid
from external_tests import image,seeds,clover_mesh
from benchmark import inputs
from DIC_Challenge_2D.load_pair import load_pair
from zipfile import ZipFile
from time import perf_counter
from contextlib import ExitStack
import ctypes as c
import argparse,cv2,platform,subprocess
THREADS=24
cv2.setNumThreads(THREADS)
PREP=c.CDLL(str(ROOT/'build/olen/prepare.dll'))
P=c.c_void_p
I=c.c_int
PREP.convert_image.argtypes=[P,I,I,I,P,I,I]
PREP.convert_image.restype=None
PREP.guess_rows.argtypes=[P,P,I,I,I,I,I,I,P,I]
PREP.guess_rows.restype=None
CASES=['Sample14_L5','Sample15_K250','Star4_deformed','Star6_deformed','CLOVER70']
METHODS={'A':('affine',15,0,'double'),'field':('field',15,0,'double'),
    'proposed':('selected',15,0,'double'),'dense':('dense',15,0,'double'),
    'mixed':('selected',15,0,'mixed'),'mixed_A':('affine',15,0,'mixed'),
    'CPU_A':('affine',15,THREADS,'double'),'CPU':('selected',15,THREADS,'double'),
    'Q':('quadratic',15,0,'double'),'C-iter':('iterative',15,0,'double'),
    'raw-C':('residual',15,0,'double'),'small_A':('affine',10,0,'double'),
    'small_Q':('quadratic',10,0,'double')}
METHODS['A_repeat']=METHODS['A']
def elapsed(t):return (perf_counter()-t)*1e3
def convert(im,transpose,precision):
    dst=np.empty(im.shape[::-1] if transpose else im.shape,dtype=np.float32 if precision=='mixed' else np.float64)
    PREP.convert_image(im.ctypes.data,*im.shape,transpose,dst.ctypes.data,precision=='mixed',THREADS)
    return dst

class Case:
    def __init__(self,name):
        self.name=name
        self.transpose=not name.startswith('Sample14')
        self.mincc=-1.
        if name=='CLOVER70':
            with ZipFile(ROOT/'external/7564984/images.zip') as arc:
                f,g=[image(arc,f'Trefle_1-{i:05}_0.tif') for i in (0,70)]
            self.x,self.y=[a.ravel() for a in np.meshgrid(np.arange(250,4251,10),np.arange(850,5751,10))]
            self.use,_,_=clover_mesh(self.x,self.y,len(f))
            self.mincc=.90
        else:
            f,g,*_=load_pair(name)
            self.x,self.y=named_grid(name,10)
            self.use=np.ones(len(self.x),bool)
        self.f,self.g=[np.ascontiguousarray(a,dtype=np.uint8) for a in (f,g)]
        self.nx=len(np.unique(self.x));self.ny=len(np.unique(self.y))
        self.seed=self.initial()
        if name!='CLOVER70':
            f0,g0,x0,y0,s0,*_=inputs(name)
            for new,old in [(self.initial(),s0),(self.convert(self.f,'double'),f0),(self.convert(self.g,'double'),g0)]:
                np.testing.assert_array_equal(new,old)
        else:
            path=BASE/'clover_70.npz'
            if path.exists():
                with np.load(path) as z:
                    np.testing.assert_allclose(self.seed,z['seed'],rtol=0,atol=.002,equal_nan=True)
    def convert(self,img,precision):return convert(img,self.transpose,precision)
    def initial(self):
        if self.name=='CLOVER70':
            return seeds(self.f,self.g,self.x,self.y,self.use,2)
        out=np.zeros((len(self.x),2))
        if self.name.startswith('Sample15'):
            assert self.x[0]>=24 and self.x[-1]<self.f.shape[0]-24 and self.y[0]>=0 and self.y[-1]<self.f.shape[1]
            PREP.guess_rows(self.f.ctypes.data,self.g.ctypes.data,self.f.shape[1],int(self.x[0]),int(self.y[0]),
                            self.nx,self.ny,10,out.ctypes.data,THREADS)
        return out

def run_group(src,group,methods,repeat=30,warm=5):
    generators=np.random.default_rng([217,group,CASES.index(src.name)])
    with ExitStack() as context:
        engines={};sets={};rows=[]
        for name in methods:
            mode,r,threads,prec=METHODS[name]
            library(r,prec)
            t=perf_counter()
            image=src.convert(src.f,prec)
            conversion=elapsed(t)
            eng=context.enter_context(Tracker(image,src.x,src.y,mode,r,prec,threads))
            sets[name]=dict(case=src.name,group=group,method=name,backend='OpenMP' if threads else 'CUDA',
                            threads=threads,r=r,precision=prec,warmup=warm,repeats=repeat,
                            ny=src.ny,nx=src.nx,points=eng.n,attempted=src.use.sum(),frame_pixels=src.f.size,
                            reference_convert_ms=conversion,**eng.prep)
            engines[name]=eng
        for trial in range(-warm,repeat):
            order=generators.permutation(methods)
            for pos,name in enumerate(order):
                eng=engines[name]
                prec=sets[name]['precision']
                t=perf_counter()
                target=src.convert(src.g,prec)
                ctime=elapsed(t)
                t0=perf_counter()
                initial=src.initial()
                init=elapsed(t0)
                a=eng.frame(target,initial,mincc=src.mincc)
                total=elapsed(t)
                # 每轮均保留计时与有效点计数。检查和日志不计入逐帧时间。
                if trial<0:continue
                ok=(a['status']==0)&src.use
                selected=a['selected'].astype(bool)&src.use
                valid=ok&(a['zncc']>=src.mincc)
                if trial==0:
                    np.testing.assert_allclose(initial,src.seed,atol=.002,rtol=0,equal_nan=True)
                    if name in ('proposed','mixed','CPU'):
                        np.savez(CACHE/f"latency_{src.name}_{name}.npz",**a)
                up=(target.nbytes+initial.nbytes)
                down=eng.data.nbytes
                rows.append(dict(**sets[name],trial=trial,position=pos,failed=int((src.use&~ok).sum()),
                    selected=selected.sum(),valid=valid.sum(),chosen_valid=(valid&selected).sum(),
                    steps_median=float(np.median(a['steps'][ok])),convert_ms=ctime,initial_ms=init,
                    **dict(zip(STAGES,eng.times)),total_ms=total,input_bytes=up,output_bytes=down))
                del initial,target
            if trial in (-1,0,9,19,repeat-1):print(src.name,group,trial,flush=True)
        return rows

def collect(case,repeat=30,warm=5):
    src=Case(case)
    main=['A','field','proposed','dense','mixed','mixed_A','CPU_A','CPU']
    extra=['Q','C-iter','raw-C','small_A','small_Q']
    groups=[main,['A_repeat',*extra]] if case=='CLOVER70' else [main+extra]
    out=[]
    for j,methods in enumerate(groups):
        vals=run_group(src,j,methods,repeat,warm)
        out+=vals
        write(f'trials_{case}_{j}.csv',vals,CACHE)
    write(f'time_{case}.csv',out)

def hardware():
    data=[]
    for r,p in [(15,'double'),(10,'double'),(20,'double'),(15,'mixed')]:
        for name,a in zip(KERNELS,library(r,p).resources):
            data.append(dict(r=r,precision=p,kernel=name,**dict(zip('threads regs shared_bytes local_bytes active_blocks occupancy_bound'.split(),a))))
    write('resources.csv',data)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=gpu_name,driver_version,compute_cap,memory.total','--format=csv'])
    dump('environment.json',dict(platform=platform.platform(),cpu=platform.processor(),os_threads=os.cpu_count(),
        opencv=cv2.__version__,opencv_threads=cv2.getNumThreads(),requested_omp_threads=THREADS,gpu=gpu.decode(errors='replace'),
        python=platform.python_version(),cuda=subprocess.check_output(['nvcc','--version']).decode(errors='replace')))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cases',nargs='*',default=CASES)
    opts=ap.parse_args()
    hardware()
    for name in opts.cases:collect(name)
