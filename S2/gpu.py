"""CUDA 求解器的 Python 入口。输入为 [y,x] 灰度数组，初值按 (u,v) 存放。"""
from pathlib import Path
import ctypes as ct
from time import perf_counter
import numpy as np

ROOT=Path(__file__).resolve().parent
lib=ct.CDLL(str(ROOT/'build/strain_gpu.dll'))
P=ct.c_void_p
A=np.ctypeslib.ndpointer(dtype=np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
lib.dic_error.restype=ct.c_char_p
lib.dic_create.restype=P
lib.dic_create.argtypes=[ct.c_int]*7+[A,A]
lib.dic_run.argtypes=[P,A,A,A,A,ct.c_double,ct.c_double,ct.c_int]
lib.dic_run.restype=ct.c_int
lib.dic_free.argtypes=[P]
lib.dic_free.restype=None
MODES=['affine','quadratic','cluster','all_cubic']
NAMES='u v e zncc se steps status delta weight selected corrected uy vx vy gm scale'.split()
TIMES='upload_ms spline_ms affine_ms select_ms higher_ms download_ms gpu_ms frame_ms'.split()

def strain(result,shrink=True):
    """返回轴向应变。关闭系数收缩时使用同一批点的原始增量，求解失败处输出空值。"""
    q=result['corrected'] if shrink else result['selected']*result['delta']
    return np.where(result['status']==0,result['e']+q,np.nan)

class Tracker:
    def __init__(self,f,x,y,mode='cluster'):
        f=np.ascontiguousarray(f,dtype=float)
        self.shape=f.shape
        self.mode=mode
        xs=np.unique(x)
        ys=np.unique(y)
        self.n=len(xs)*len(ys)
        if not (np.all(np.diff(xs)==10) and np.all(np.diff(ys)==10)
                and np.array_equal(x,np.tile(xs,len(ys))) and np.array_equal(y,np.repeat(ys,len(xs)))
                and xs[0]==int(xs[0]) and ys[0]==int(ys[0])):
            raise ValueError('网格需按行排列，步长 10 像素')
        stats=np.empty(2)
        self.out=np.empty((self.n,len(NAMES)))
        self.times=np.empty(len(TIMES))
        start=perf_counter()
        self.handle=lib.dic_create(*f.shape[::-1],int(xs[0]),int(ys[0]),len(xs),len(ys),MODES.index(mode),f,stats)
        if not self.handle: raise RuntimeError(lib.dic_error().decode())
        self.prep=dict(prep_wall_ms=(perf_counter()-start)*1000,prep_gpu_ms=stats[0],buffer_mib=stats[1]/2**20)
    def frame(self,g,seed,tau,cap=.20,gate=5.5157043244177865e-5):
        g=np.ascontiguousarray(g,dtype=float)
        seed=np.ascontiguousarray(seed,dtype=float)
        if not self.handle or g.shape!=self.shape or seed.shape!=(self.n,2) or not 0<=cap<=1 or not tau>0:
            raise ValueError('图像、初值或参数有误')
        if lib.dic_run(self.handle,g,seed,self.out,self.times,gate,tau,int(self.n*cap)):
            raise RuntimeError(lib.dic_error().decode())
        # 下一帧会复用输出缓冲，跨帧保存时调用 copy。
        return dict(zip(NAMES,self.out.T))
    def close(self):
        if self.handle:
            lib.dic_free(self.handle)
            self.handle=None
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.close()
