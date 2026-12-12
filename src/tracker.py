"""Fixed-reference digital image correlation on CUDA or OpenMP."""
from pathlib import Path
import numpy as np
import ctypes as ct
from functools import lru_cache
from time import perf_counter
P,I,D=ct.c_void_p,ct.c_int,ct.c_double
A=np.ctypeslib.ndpointer(dtype=np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
MODES=['affine','quadratic','selected','residual','iterative','field','dense']
NAMES='u v e zncc se steps status delta weight selected out uy vx vy gm scale pred gauge mix priority coherence energy se_old'.split()
STAGES='upload_ms spline_ms affine_ms decision_ms higher_ms return_ms compute_ms frame_ms'.split()
KERNELS=['affine','quadratic','iterative','residual','neighbors','decisions']

@lru_cache(None)
def library(r,precision):
    if precision not in ('double','mixed') or not 8<=r<=20:
        raise ValueError('Expected double or mixed precision and radius 8 to 20')
    file=Path(__file__).resolve().parent / 'build' / f'r{r}_{precision}.dll'
    if not file.exists():
        raise FileNotFoundError(f'Build the solver with src/build.cmd {r} {precision}')
    binary=ct.CDLL(str(file))
    img=np.ctypeslib.ndpointer(dtype=np.float32 if precision=='mixed' else np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
    binary.experiment_error.restype=ct.c_char_p
    binary.experiment_create.restype=P
    binary.experiment_create.argtypes=[I]*8+[img,A,I]
    binary.experiment_run.restype=I
    binary.experiment_run.argtypes=[P,img,A,A,A,D,D,D,I,I]
    binary.experiment_free.restype=None
    binary.experiment_free.argtypes=[P,I]
    binary.experiment_info.argtypes=[A]
    info=np.zeros(3+6*len(KERNELS))
    if binary.experiment_info(info): raise RuntimeError(binary.experiment_error().decode())
    assert (int(r),4 if precision=='mixed' else 8,len(NAMES))==tuple(info[:3])
    binary.resources=info[3:].reshape(-1,6)
    return binary
class Tracker:
    """Pass zero threads for CUDA or a positive thread count for OpenMP.

    Use a rectangular grid of (x, y) pixel coordinates with the x axis
    varying fastest. Frame outputs share a buffer unless keep=True.
    """
    def __init__(self,f,x,y,mode='selected',r=15,precision='double',threads=0):
        self.handle=None
        self.mode=mode
        self.threads=int(threads)
        if threads!=self.threads or not 0<=threads<=128: raise ValueError('Expected 0 to 128 threads')
        if threads and precision!='double':raise ValueError('Use double precision for the CPU solver')
        self.dtype=np.float32 if precision=='mixed' else np.float64
        f=np.ascontiguousarray(f,dtype=self.dtype)
        self.shape=f.shape
        xs=np.unique(x);ys=np.unique(y)
        self.n=len(xs)*len(ys)
        h=int(xs[1]-xs[0]) if len(xs)>1 else 0
        if (len(f.shape)!=2 or min(len(xs),len(ys))<3 or
            not (h>0 and np.all(np.diff(xs)==h) and np.all(np.diff(ys)==h)
                and np.array_equal(x,np.tile(xs,len(ys))) and np.array_equal(y,np.repeat(ys,len(xs)))
                and xs[0]==int(xs[0]) and ys[0]==int(ys[0]))):
            raise ValueError('Use an equally spaced integer grid in row-major order with at least three rows and columns')
        self.lib=library(r,precision)
        stats=np.zeros(2)
        self.data=np.empty((self.n,len(NAMES)))
        self.times=np.empty(len(STAGES))
        start=perf_counter()
        self.handle=self.lib.experiment_create(*f.shape[::-1],int(xs[0]),int(ys[0]),len(xs),len(ys),
                                              h,MODES.index(mode),f,stats,self.threads)
        if not self.handle:raise RuntimeError(self.lib.experiment_error().decode())
        self.prep=dict(prep_wall_ms=(perf_counter()-start)*1000,prep_compute_ms=stats[0],device_mib=stats[1]/2**20)

    def frame(self,g,seed,cap=.20,theta=1.5,tau=1.5,mincc=-1.,keep=False):
        g=np.ascontiguousarray(g,dtype=self.dtype)
        seed=np.ascontiguousarray(seed,dtype=np.float64)
        if (not self.handle or g.shape!=self.shape or seed.shape!=(self.n,2) or not 0<=cap<=1 or
            not 0<theta<np.inf or not 0<tau<np.inf or not -1<=mincc<=1):
            raise ValueError('Invalid frame, starting displacement or fit parameters')
        if self.lib.experiment_run(self.handle,g,seed,self.data,self.times,theta,tau,mincc,
                                   int(self.n*cap),self.threads):
            raise RuntimeError(self.lib.experiment_error().decode())
        data=self.data.copy() if keep else self.data
        return dict(zip(NAMES,data.T))
    def close(self):
        if self.handle:
            self.lib.experiment_free(self.handle,self.threads)
            self.handle=None
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.close()
