// GPU 与多线程 CPU 共用的网格、中心差分、位移平面及修正规则。
#pragma once
#include <cmath>
#ifndef RADIUS
#define RADIUS 15
#endif
static_assert(RADIUS>=8 && RADIUS<=20,"supported radius: 8..20");
constexpr int R=RADIUS,S=2*R+1,N=S*S,B=128;
#define HD __device__ __host__ inline
#ifdef MIXED
using Pixel=float;
using Grad=float2;
#else
using Pixel=double;
using Grad=double2;
#endif
enum {OK=0,REF_FAIL=1,OUTSIDE=2,FLAT=3,SINGULAR=4,LIMIT=5,CUBIC_FAIL=6};
enum {AFFINE=0,QUADRATIC=1,SELECTED=2,RESIDUAL=3,ITERATIVE=4,FIELD=5,DENSE=6};
struct Grid {
    int w,h,x0,y0,nx,ny,step;
    HD int x(int i) const {return x0+step*(i%nx);}
    HD int y(int i) const {return y0+step*(i/nx);}
    HD bool has(int x,int y) const {return x>=0 && y>=0 && x<nx && y<ny;}
    HD int pixel(int i,int k) const {return (y(i)+k/S-R)*w+x(i)+k%S-R;}
};
struct Fit {
    double u,v,e,zncc,se,steps,status,delta,weight,selected,out;
    double uy,vx,vy,gm,scale,pred,gauge,mix,priority,coherence,energy,se_old;
};
struct Local {
    double gauge,p,ratio2;
    int eligible;
};
// 正交多项式基下，纯三次和混合三次项在中心增加的噪声方差倍数。
constexpr double moment(int k) {
    double s=0;
    for(int i=-R;i<=R;++i){
        double a=1;
        for(int j=0;j<k;++j)a*=i;
        s+=a;
    }
    return s/S;
}
constexpr double m2=moment(2),m4=moment(4),m6=moment(6);
constexpr double alpha=m4/(6*m2),beta=m2/2;
constexpr double penalty=m4*m4/(m2*m6-m4*m4)+m2*m2/(m4-m2*m2);
constexpr double eps=1e-30;

HD Local localAt(Grid g,const Fit *a,int i,double mincc) {
    const int cx=i%g.nx,cy=i/g.nx;
    if(cx==0||cy==0||cx==g.nx-1||cy==g.ny-1)return {};
    double p=0,gauge=0,s2=0;
    for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x) {
        const Fit &b=a[i+g.nx*y+x];
        if(b.status!=OK || !(b.zncc>=mincc))return {};
        gauge+=x*b.u;
        const double k=-(alpha*(x==0?-2:1)*(y==0?2:1)+beta*(y==0?-2:1)*(x==0?2:1))/(4*g.step*g.step);
        p+=k*b.e;
        s2+=k*k*b.se*b.se;
    }
    return {gauge/(6*g.step),p,p*p/fmax(s2,eps),1};
}
HD double neighbor(const Local *b,int i,int j) {
    return b[j].eligible?b[j].p:b[i].p;
}
// 5x5 内两种斜率共同解释的变化越多，越接近一阶直接斜率。
// 三次拟合只处理超过噪声阈值且排名在预算内的点。
HD double assessPoint(Grid g,Fit *a,const Local *b,int i,double theta,double tau) {
    Fit &o=a[i];
    if(!b[i].eligible)return -1;
    const int cx=i%g.nx,cy=i/g.nx;
    double es=0,gs=0,ee=0,gg=0,eg=0,noise=0,energy=0,n=0,wt=0;
    for(int y=-2;y<=2;++y)for(int x=-2;x<=2;++x) {
        if(!g.has(cx+x,cy+y)) continue;
        int j=i+g.nx*y+x;
        if(!b[j].eligible) continue;
        // 先减中心值，避免均匀变形区的方差相消误差。
        double e=a[j].e-o.e, v=b[j].gauge-b[i].gauge;
        es+=e;gs+=v;ee+=e*e;gg+=v*v;eg+=e*v;noise+=a[j].se*a[j].se;
        ++n;
        if(x>=-1 && x<=1 && y>=-1 && y<=1) {
            double t=(x==0?2:1)*(y==0?2:1);
            wt+=t;
            energy+=t*b[j].ratio2;
        }
    }
    double ve=fmax(0.,(ee-es*es/n)/n),vg=fmax(0.,(gg-gs*gs/n)/n);
    double cov=fmax(0.,(eg-es*gs/n)/n);
    double common=fmin(ve,cov*cov/fmax(vg,eps));
    double co=sqrt(common/fmax(eps,fmax(ve-common,noise/n)));
    double lam=fmin(1.,fmax(0.,(co-theta)/(2*theta)));
    energy/=wt;
    double w=lam*lam*fmax(0.,1-tau*tau/fmax(energy,eps));
    double p=b[i].p;
    double dx=(neighbor(b,i,i+1)-neighbor(b,i,i-1))/(2*g.step);
    double dy=(neighbor(b,i,i+g.nx)-neighbor(b,i,i-g.nx))/(2*g.step);
    double priority=w*w*(p*p+R*R*(dx*dx+dy*dy))-penalty*o.se*o.se;
    o.pred=p;o.mix=lam;o.gauge=b[i].gauge;o.weight=w;o.coherence=co;
    o.priority=priority;o.energy=energy;
    o.out=o.gauge+lam*(o.e-o.gauge)+w*p;
    return priority>0?priority:-1;
}

HD void updateSlope(Fit &o,double delta,bool raw) {
    o.selected=1;
    if(!isfinite(delta)) {o.status=CUBIC_FAIL;return;}
    o.delta=delta;
    o.out=raw ? o.e+delta : o.out+o.weight*(delta-o.pred);
}
