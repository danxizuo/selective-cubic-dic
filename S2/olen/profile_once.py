"""只跑一帧供 Nsight Compute 采样。采样结果与正常计时分开保存。"""
from .latency import Case
from .tracker import Tracker
import sys
if __name__=='__main__':
    src=Case(sys.argv[1] if len(sys.argv)>1 else 'Star6_deformed')
    with Tracker(src.convert(src.f,'double'),src.x,src.y) as tr:
        fit=tr.frame(src.convert(src.g,'double'),src.seed,mincc=src.mincc)
        print(src.name,int(fit['selected'].sum()))
