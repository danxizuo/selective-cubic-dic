"""局部 DIC 的升阶与应变修正试验。

安装  python -m pip install numpy scipy
运行  python dic_order_pilot.py
逐次结果  python dic_order_pilot.py --csv runs.csv

图像采用解析变形和三倍采样的随机散斑。每个点先做六参数一阶 IC-GN，
再从一阶解开始做十二参数二阶 IC-GN。为同时评价所有策略，离线求出全部
二阶解，按每种策略选出的测点替换一阶解。选点时只用一阶结果和参考图。
输出的 exx 是沿 x 方向的工程应变 du/dx，位移使用二维向量误差。
affine 为全场一阶，all_quad 为全场二阶。low_ZNCC、neighbor、projection 分别优先选取
相关系数最低、相邻位移梯度变化最大、二阶残差投影占比最高的测点。
gain 为线性化估计的位移均方误差降幅。后缀 99 表示应用标定阈值，neighbor99
和 projection99 设定各自的阈值，gain99 先按投影筛查再根据预测降幅排序。
标定取 5 组均匀变形散斑（种子 0 至 4）的第 99 百分位。测试种子默认从 300 开始。
cubic 开头的策略保留一阶位移，采用三次局部模型线性化得到的中心斜率差来修正 exx。
cubic_all 为全场修正，cubic_ZNCC 优先选低相关点，cubic_field 优先选应变场曲率大的点，
cubic_score 按预测修正量的绝对值排序，cubic_gate 先通过噪声标定阈值再排序。
field_gate 采用相同的分位数规则筛选高曲率点，再用三次局部残差修正。
fd_gate 对相同的点做邻域有限差分补偿，fd_all 对全场做同一补偿。
标定使用一阶均匀变形模拟数据。
汇总 RMSE 为逐次均方根误差的平均值。二阶点数 refined 和应变修正点数 corrected 分开记录。
extra_evals 为被选点的额外二阶迭代采样轮次总和。程序离线评估所有点的候选值。
affine、band、tilted、wave 依次为均匀变形、竖直局部变形带、倾斜变形带、周期变形。
mixed 表示上下区域噪声不同，uniform 表示均匀噪声。
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter

W, H, R, STEP = 301, 201, 15, 10
TOL, MAX_EVAL = 1.e-4, 30
cy, cx = np.mgrid[30:H-30:STEP, 30:W-30:STEP].reshape(2, -1)
dy, dx = np.mgrid[-R:R+1, -R:R+1].reshape(2, -1)
YY, XX = cy[:, None] + dy, cx[:, None] + dx
X, Y = dx/R, dy/R
P = np.stack([np.ones_like(X), X, Y, X*X, X*Y, Y*Y], axis=0)
N = len(cx)
CASES = ("affine_mixed", "band_uniform", "band_mixed", "tilted_mixed", "wave_mixed")


def motion(x, y, case):
    """返回位移 u 及其导数。所有工况都叠加固定的纵向平移 v。"""
    t = x - (W-1)/2
    u = 2.25 + .001*t
    e = np.full_like(t, .001, dtype=float)
    if case.startswith("band"):
        z = np.tanh(t/14)
        u += .8*z
        e += (.8/14)*(1-z*z)
    if case.startswith("tilted"):
        z = np.tanh((.8*t+.6*(y-(H-1)/2))/14)
        u += .8*z
        e += (.8*.8/14)*(1-z*z)
    if case.startswith("wave"):
        k = 2*np.pi/100
        u += .55*np.sin(k*t)
        e += .55*k*np.cos(k*t)
    return u, e


def scene(seed, case):
    rng = np.random.default_rng(seed)
    scale = 3
    fine = gaussian_filter(rng.standard_normal((H*scale, W*scale)), 1.55*scale)
    fine = .5 + .26*np.tanh(fine/fine.std())
    yy, xx = np.indices((H,W), dtype=float)
    v = -.70
    # 由变形后像素坐标反求材料点，生成变形图。生成用五次样条，匹配用三次样条。
    x = xx-2.25
    for _ in range(6):
        u, e = motion(x, yy-v, case)
        x -= (x+u-xx)/(1+e)
    g = map_coordinates(fine, [(yy-v)*scale, x*scale], order=5, mode="reflect")
    # 上下半幅具有不同噪声，均匀条件使用相同的理论均方噪声。
    sigma = np.where(yy < H/2, .003, .017)
    if case.endswith("uniform"):
        sigma = np.sqrt(np.mean(sigma**2))
    f = fine[::scale, ::scale] + sigma*rng.standard_normal((H,W))
    g = g + sigma*rng.standard_normal((H,W))
    u, e = motion(cx, cy, case)
    return f, spline_filter(g, order=3), np.column_stack([u, np.full(N,v), e])


def jacobians(f):
    def diff(axis):
        shift = lambda s: np.roll(f, s, axis=axis)
        return ((shift(2)-shift(-2)) + 8*(shift(-1)-shift(1)))/12
    gx, gy = diff(1)[YY, XX], diff(0)[YY, XX]
    return np.concatenate([gx[:,:,None]*P.T, gy[:,:,None]*P.T], axis=2)


def normal(a):
    c = a-a.mean(axis=1, keepdims=True)
    return c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1.e-15)


def product(a,b):
    # 在基底 (1, x, y, x², xy, y²) 上将多项式乘积截到二次项。
    p = a[:, :1]*b + b[:, :1]*a
    p[:,0] *= .5
    p[:,3] += a[:,1]*b[:,1]
    p[:,4] += a[:,1]*b[:,2]+a[:,2]*b[:,1]
    p[:,5] += a[:,2]*b[:,2]
    return p


def lift(p):
    k = p.shape[-1]
    M = np.broadcast_to(np.eye(k), (len(p),k,k)).copy()
    M[:,1:3,:] += p/R
    if k == 6:
        a,b = M[:,1],M[:,2]
        M[:,3] = product(a,a)
        M[:,4] = product(a,b)
        M[:,5] = product(b,b)
    return M


def solve(g, fhat, normf, J, initial):
    """模板梯度 IC-GN。以子区半径缩放局部坐标，系数以像素计。"""
    p = initial.copy()
    k = p.shape[-1]
    basis = P[:k]
    JT = J.transpose(0,2,1)
    H0 = JT@J
    active = np.arange(N)
    iters = np.zeros(N, dtype=int)
    r = np.zeros_like(fhat)
    for step in range(1, MAX_EVAL+1):
        u,v = (p[active]@basis).transpose(1,0,2)
        coords = [YY[active]+v, XX[active]+u]
        if any(t.min()<2 or t.max()>=limit-2 for t,limit in zip(coords,(H,W))):
            raise ValueError("插值位置超出有效区域")
        sampled = map_coordinates(g, coords, order=3, prefilter=False)
        rs = normal(sampled)-fhat[active]
        r[active] = rs
        rhs = JT[active] @ (rs*normf[active])[:,:,None]
        dp = np.linalg.solve(H0[active], rhs).reshape(-1,2,k)
        done = np.linalg.norm(dp,axis=(1,2)) < TOL
        iters[active[done]] = step
        active = active[~done]
        if not len(active):
            break
        if step == MAX_EVAL:
            raise RuntimeError(f"尚有 {len(active)} 个点未收敛，需检查参数和图像")
        nxt = lift(p[active]) @ np.linalg.inv(lift(dp[~done]))
        p[active] = R*(nxt[:,1:3,:]-np.eye(k)[None,1:3,:])
    return p,r,iters


def score(J, fhat, r, normf, p1):
    # 投影掉常数、亮度及一阶几何项，再取新增二阶列的正交基。
    A = np.concatenate([np.ones_like(fhat)[:,:,None], fhat[:,:,None],
                        J[:,:,[0,1,2,6,7,8]]],axis=2)
    B = J[:,:,[3,4,5,9,10,11]]
    q1,R1 = np.linalg.qr(A,mode="reduced")
    extra = B - q1 @ (q1.transpose(0,2,1) @ B)
    q2,T = np.linalg.qr(extra,mode="reduced")
    if np.min(np.abs(np.diagonal(T,axis1=1,axis2=2))) < 1.e-9:
        raise ValueError("二阶基退化")
    coeff = (q2.transpose(0,2,1) @ r[:,:,None])[:,:,0]
    err = np.sum(r*r,axis=1)
    # 单位范数灰度残差平方和等于 2(1-ZNCC)。
    energy = np.sum(coeff**2,axis=1)
    eta = energy/np.maximum(err,1.e-25)
    # 二阶列分解为 A K + q2 T。在嵌套的局部线性最小二乘问题中，
    # 加入二阶列后，一阶系数改变量为 -K inv(T) coeff，乘 normf 还原灰度量纲。
    K = np.linalg.solve(R1, q1.transpose(0,2,1) @ B)
    center = K[:,[2,5],:] @ np.linalg.inv(T)
    F = np.eye(2)[None,:,:] + p1[:,:,1:]/R
    C = (F @ center) * normf[:,:,None]
    delta = (C @ coeff[:,:,None])[:,:,0]
    # 用全模型正交残差估计噪声方差。按局部独立同方差近似估计位移均方误差降幅。
    qa = (q1.transpose(0,2,1) @ r[:,:,None])[:,:,0]
    rem = np.maximum(0,err-energy-np.sum(qa*qa,axis=1))
    sigma2 = rem/(r.shape[1]-A.shape[2]-B.shape[2])
    var = sigma2*np.sum(C*C,axis=(1,2))
    gain = np.sum(delta*delta,axis=1)-2*var
    return err,eta,gain


def strain_step(jf,fhat,r,normf,p1):
    """用两个预计算的行向量，从一阶残差得到水平应变的一次修正。"""
    # 列顺序为常量、参考亮度、6 个一阶几何列、6 个二次列、8 个三次列。
    A = np.concatenate([np.ones_like(fhat)[:,:,None],fhat[:,:,None],
                        jf[:,:,[0,1,2,6,7,8]]],axis=2)
    cubic = np.stack([X**3,X*X*Y,X*Y*Y,Y**3],axis=1)
    Z = np.concatenate([A,jf[:,:,[3,4,5,9,10,11]],
                        jf[:,:,0:1]*cubic,jf[:,:,6:7]*cubic],axis=2)
    def slope_rows(D):
        # 取两行广义逆，分别提取 u、v 的 x 方向斜率。此处为双精度仿真。
        gram = D.transpose(0,2,1) @ D
        selected = np.broadcast_to(np.eye(D.shape[2])[:,[3,6]],(N,D.shape[2],2))
        return (D @ np.linalg.solve(gram,selected)).transpose(0,2,1)
    # 固定参考图的准备阶段。半径用于还原有量纲的局部坐标。
    L = (slope_rows(A)-slope_rows(Z)) * (normf[:,:,None]/R)
    ll = L @ L.transpose(0,2,1)
    # 一阶匹配结束后，每个测点用两个点积求增量，再乘当前仿射矩阵第一行。
    h = (p1[:,0,1:]/R + np.array([1.,0.]))[:,None,:]
    delta = (h @ (L @ r[:,:,None]))[:,0,0]
    # 根据一阶残差能量给修正量提供噪声尺度，用独立的均匀变形图标定经验阈值。
    noise2 = np.sum(r*r,axis=1)/(r.shape[1]-A.shape[2])
    scale2 = noise2*(h @ ll @ h.transpose(0,2,1))[:,0,0]
    ratio = np.abs(delta)/np.sqrt(np.maximum(scale2,1.e-30))
    return delta,ratio


def strain_curvature(exx):
    # 相邻测点的应变场曲率，用离散二阶导数构成的 Hessian 范数近似。
    e = exx.reshape(len(np.unique(cy)),len(np.unique(cx)))
    xx = np.diff(e,2,axis=1)/STEP**2
    yy = np.diff(e,2,axis=0)/STEP**2
    xy = (e[2:,2:] - e[2:,:-2] - e[:-2,2:] + e[:-2,:-2])/(4*STEP**2)
    h2 = xx[1:-1,:]**2+yy[:,1:-1]**2+2*xy**2
    # 低成本基准。均匀权方形窗口内，一阶拟合斜率的三阶截断误差近似为
    # (m4 / 6 m2) d²exx/dx² + (m2 / 2) d²exx/dy²，mk 为局部横坐标的 k 阶矩。
    grid = np.arange(-R,R+1,dtype=float)
    m2,m4 = np.mean(grid**2),np.mean(grid**4)
    fd = -m4/(6*m2)*xx[1:-1,:] - m2/2*yy[:,1:-1]
    pad = lambda arr: np.pad(arr,1,mode="edge").ravel()
    return pad(np.sqrt(h2)),pad(fd)


def run(seed, case, fraction, gates):
    f,g,truth = scene(seed,case)
    jf = jacobians(f)
    fc = f[YY,XX]
    fhat = normal(fc)
    normf = np.linalg.norm(fc-fc.mean(axis=1,keepdims=True),axis=1,keepdims=True)
    p0 = np.zeros((N,2,3)); p0[:,:,0] = [2., -1.]
    p1,res,it1 = solve(g,fhat,normf,jf[:,:,[0,1,2,6,7,8]],p0)
    err,eta,gain = score(jf,fhat,res,normf,p1)
    count = round(fraction*N)
    masks = {"affine": np.zeros(N,dtype=bool)}
    # 相邻点基准。对一阶模型的 4 个位移梯度分量沿两个方向求差分。
    ny, nx = len(np.unique(cy)), len(np.unique(cx))
    grad = (p1[:,:,1:]/R).reshape(ny,nx,4)
    gy,gx = np.gradient(grad,STEP,axis=(0,1))
    change = np.sum(gy*gy + gx*gx,axis=2).ravel()
    delta,ratio = strain_step(jf,fhat,res,normf,p1)
    curv,fd = strain_curvature(p1[:,0,1]/R)
    if gates is None:
        yield np.column_stack([change,eta,ratio,curv])
        return
    def choose(stat, eligible):
        candidates = np.flatnonzero(eligible)
        idx = candidates[np.argsort(-stat[candidates],kind="stable")[:count]]
        mask = np.zeros(N,dtype=bool)
        mask[idx] = True
        return mask
    for name,stat in (("low_ZNCC",err),("neighbor",change),("projection",eta)):
        masks[name] = choose(stat,np.ones(N,dtype=bool))
    masks["gain"] = choose(gain,gain>0)
    masks["neighbor99"] = choose(change,change>gates[0])
    masks["projection99"] = choose(eta,eta>gates[1])
    masks["gain99"] = choose(gain,(eta>gates[1]) & (gain>0))
    masks["all_quad"] = np.ones(N,dtype=bool)
    p2,_,it2 = solve(g,fhat,normf,jf,np.pad(p1,((0,0),(0,0),(0,3))))
    all_pts = np.ones(N,dtype=bool)
    corrections = {
        "cubic_all": all_pts,
        "cubic_ZNCC": masks["low_ZNCC"],
        "cubic_field": choose(curv,all_pts),
        "cubic_score": choose(np.abs(delta),all_pts),
        "field_gate": choose(curv,curv>gates[3]),
        "cubic_gate": choose(np.abs(delta),ratio>gates[2]),
    }
    corrections["fd_all"] = all_pts
    corrections["fd_gate"] = corrections["field_gate"]
    for name in corrections:
        masks[name] = np.zeros(N,dtype=bool)
    for name,mask in masks.items():
        uv = np.where(mask[:,None],p2[:,:,0],p1[:,:,0])
        strain = np.where(mask,p2[:,0,1],p1[:,0,1])/R
        corrected = corrections.get(name,np.zeros(N,dtype=bool))
        strain = strain + corrected*(fd if name.startswith("fd_") else delta)
        mse_u = np.mean(np.sum((uv-truth[:,:2])**2,axis=1))
        mse_e = np.mean((strain-truth[:,2])**2)
        yield dict(case=case,seed=seed,method=name,points=N,refined=int(mask.sum()),corrected=int(corrected.sum()),
                   uv_rmse_px=np.sqrt(mse_u),exx_rmse_microstrain=1.e6*np.sqrt(mse_e),
                   first_evals=it1.sum(),extra_evals=it2[mask].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=int,default=10)
    parser.add_argument("--first-seed",type=int,default=300)
    parser.add_argument("--fraction",type=float,default=.2)
    parser.add_argument("--csv",type=str)
    args = parser.parse_args()
    if args.runs<1 or args.first_seed<5 or not 0<=args.fraction<=1:
        parser.error("runs 应为正整数，first-seed 至少为 5，fraction 取值范围 0 到 1")
    cal = np.concatenate([next(run(i,"affine_mixed",args.fraction,None)) for i in range(5)])
    gates = np.quantile(cal,.99,axis=0)
    print(f"Calibration, 99th percentiles   gradient change {gates[0]:.6g}   projection {gates[1]:.6g}   strain score {gates[2]:.6g}   curvature {gates[3]:.6g}")
    rows = []
    print("case           method       refined  corrected   uv_RMSE_px     exx_RMSE_microstrain")
    for case in CASES:
        sub = [row for seed in range(args.first_seed,args.first_seed+args.runs) for row in run(seed,case,args.fraction,gates)]
        rows.extend(sub)
        for m in dict.fromkeys(x["method"] for x in sub):
            sel = [x for x in sub if x["method"]==m]
            u = [x["uv_rmse_px"] for x in sel]
            e = [x["exx_rmse_microstrain"] for x in sel]
            print(f"{case:14s} {m:12s} {np.mean([x['refined'] for x in sel]):5.1f}     {np.mean([x['corrected'] for x in sel]):5.1f}       {np.mean(u):.6f}         {np.mean(e):.2f}",flush=True)
    if args.csv:
        with open(args.csv,'w',newline='',encoding='utf-8') as out:
            writer = csv.DictWriter(out,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
