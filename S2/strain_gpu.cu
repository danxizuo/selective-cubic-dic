// 与 dic_order_pilot.py 一致的双精度 IC-GN。每个线程块处理一个测点。
// 参考图只预计算一阶或二阶所需矩阵。三次拟合在选点之后构造。
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <memory>

namespace {
constexpr int R=15, S=31, N=S*S, B=128;
struct Grid {
    int w,h,x0,y0,nx,ny;
    __device__ int x(int i) const {return x0+10*(i%nx);}
    __device__ int y(int i) const {return y0+10*(i/nx);}
    __device__ int pixel(int i,int k) const {return (y(i)+k/S-R)*w+x(i)+k%S-R;}
};
template<int D> struct Ref {
    double mu,norm,sj[D],jf[D],inv[D*D];
};
struct Fit {
    double u,v,e,zncc,se,steps,status,delta,weight,selected,corrected;
    double uy,vx,vy,gm,scale;
};
enum {OK=0,REF_FAIL=1,OUTSIDE=2,FLAT=3,SINGULAR=4,LIMIT=5,CUBIC_FAIL=6};
__device__ inline int mirror(int x,int n) {return x<0?-x:x>=n?2*n-2-x:x;}

// 三次 B 样条预滤波。镜像延拓下逆滤波器的系数为 sqrt(3)*(sqrt(3)-2)^|k|。
template<bool Vertical>
__global__ void prefilter(const double *src,double *dst,Grid g) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.w*g.h) return;
    int n=Vertical?g.h:g.w, stride=Vertical?g.w:1, j=Vertical?i/g.w:i%g.w;
    const double *p=src+i-j*stride;
    constexpr double pole=-0.26794919243112270647;
    double val=0;
    for(int k=30;k>0;--k)
        val=pole*(val+p[mirror(j+k,n)*stride]+p[mirror(j-k,n)*stride]);
    dst[i]=1.73205080756887729353*(src[i]+val);
}
__global__ void gradient(const double *f,double2 *grad,Grid g) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,w=g.w;
    if(i>=w*g.h || i%w<2 || i%w>=w-2 || i/w<2 || i/w>=g.h-2) return;
    grad[i]={(f[i-2]-f[i+2]+8*(f[i+1]-f[i-1]))/12,
             (f[i-2*w]-f[i+2*w]+8*(f[i+w]-f[i-w]))/12};
}
__device__ inline void weights(double t,double *b) {
    double a=1-t;
    b[0]=a*a*a/6; b[1]=(4-6*t*t+3*t*t*t)/6;
    b[2]=(4-6*a*a+3*a*a*a)/6; b[3]=t*t*t/6;
}
__device__ inline double sample(const double *g,Grid im,double x,double y) {
    if(!(x>=2 && x<im.w-2 && y>=2 && y<im.h-2)) return NAN;
    int i=int(x),j=int(y);
    double a[4],b[4],out=0;
    weights(x-i,a); weights(y-j,b);
    g+=(j-1)*im.w+i-1;
    #pragma unroll
    for(int q=0;q<4;q++) {
        double s=0;
        #pragma unroll
        for(int k=0;k<4;k++) s+=g[q*im.w+k]*a[k];
        out+=s*b[q];
    }
    return out;
}
template<int K> __device__ inline void basis(double x,double y,double *a) {
    a[0]=1;a[1]=x;a[2]=y;
    if(K>=6){a[3]=x*x; a[4]=x*y; a[5]=y*y;}
    if(K>=10){a[6]=x*x*x; a[7]=x*x*y; a[8]=x*y*y; a[9]=y*y*y;}
}
// 每个线程负责下三角的一项，整个线程块共享 32 个像素的设计矩阵。
__device__ inline void pairIndex(int t,int &i,int &j) {
    i=int((sqrt(8.*t+1)-1)*.5); j=t-i*(i+1)/2;
}
template<int D>
__global__ void prepare(Grid im,const double *f,const double2 *grad,Ref<D> *out) {
    constexpr int K=D/2, C=D+2;
    __shared__ double tile[32][C+1],a[C][C],mat[D][2*D];
    int id=blockIdx.x,t=threadIdx.x,i,j;
    pairIndex(t,i,j);
    double sum=0;
    for(int start=0;start<N;start+=32) {
        if(t<32) {
            int k=start+t,loc=im.pixel(id,min(k,N-1));
            double2 v=k<N?grad[loc]:make_double2(0,0);
            double b[K]; basis<K>((k%S-R)/double(R),(k/S-R)/double(R),b);
            #pragma unroll
            for(int q=0;q<K;q++){tile[t][q]=b[q]*v.x;tile[t][q+K]=b[q]*v.y;}
            tile[t][D]=k<N?1:0;
            tile[t][D+1]=k<N?f[loc]-.5:0;
        }
        __syncthreads();
        if(i<C) {
            #pragma unroll
            for(int k=0;k<32;k++) sum+=tile[k][i]*tile[k][j];
        }
        __syncthreads();
    }
    if(i<C){a[i][j]=sum;if(i!=j)a[j][i]=sum;}
    __syncthreads();
    Ref<D>& r=out[id];
    double mu=a[D][D+1]/N,ss=a[D+1][D+1]-N*mu*mu;
    if(t==0){r.mu=.5+mu;r.norm=ss>1e-12?sqrt(ss):0;}
    if(t<D){r.sj[t]=a[t][D];r.jf[t]=a[t][D+1]-mu*a[t][D];}
    for(int l=t;l<D*D;l+=B){
        int y=l/D,x=l%D;
        mat[y][x]=a[y][x]; mat[y][x+D]=x==y;
    }
    __syncthreads();
    for(int k=0;k<D;k++) {
        double piv=mat[k][k];
        if(!(piv>1e-14)){if(t==0)r.norm=0;return;}
        __syncthreads();
        if(t<2*D && t!=k)mat[k][t]/=piv;
        __syncthreads();
        for(int l=t;l<2*D*D;l+=B) {
            int y=l/(2*D),x=l%(2*D);
            if(y!=k && x!=k) mat[y][x]-=mat[y][k]*mat[k][x];
        }
        __syncthreads();
        if(t<D)mat[t][k]=(t==k);
        __syncthreads();
    }
    for(int l=t;l<D*D;l+=B)r.inv[l]=mat[l/D][l%D+D];
}

template<int K> __device__ void product(const double *a,const double *b,double *c) {
    for(int k=0;k<K;k++)c[k]=a[0]*b[k]+b[0]*a[k];
    c[0]*=.5; c[3]+=a[1]*b[1]; c[4]+=a[1]*b[2]+a[2]*b[1]; c[5]+=a[2]*b[2];
}
// 计算 lift(p)*inv(lift(dp)) 的第 1、2 行。二阶时多项式乘积截到二次项。
template<int K> __device__ bool compose(double *p,const double *dp) {
    if(K==3) {
        double a=1+dp[1]/R,b=dp[2]/R,c=dp[4]/R,d=1+dp[5]/R,det=a*d-b*c;
        if(fabs(det)<1e-12)return false;
        for(int row=0;row<2;row++) {
            double *o=p+row*3;
            double h=o[1]/R+(row==0),v=o[2]/R+(row==1);
            double x=(h*d-v*c)/det,y=(v*a-h*b)/det;
            o[0]-=x*dp[0]+y*dp[3];o[1]=R*(x-(row==0));o[2]=R*(y-(row==1));
        }
        return true;
    }
    double m[6][6]={},a[6][8];
    m[0][0]=1;
    for(int r=0;r<2;r++)for(int j=0;j<6;j++)m[r+1][j]=dp[6*r+j]/R+(j==r+1);
    product<6>(m[1],m[1],m[3]);product<6>(m[1],m[2],m[4]);product<6>(m[2],m[2],m[5]);
    for(int i=0;i<6;i++){
        for(int j=0;j<6;j++)a[i][j]=m[j][i];
        for(int j=0;j<2;j++)a[i][6+j]=p[j*6+i]/R+(j+1==i);
    }
    for(int i=0;i<6;i++){
        int b=i;
        for(int j=i+1;j<6;j++)if(fabs(a[j][i])>fabs(a[b][i])) b=j;
        if(fabs(a[b][i])<1e-12) return false;
        if(b!=i)for(int k=i;k<8;k++){double v=a[i][k];a[i][k]=a[b][k];a[b][k]=v;}
        for(int k=i+1;k<8;k++)a[i][k]/=a[i][i];
        for(int j=0;j<6;j++)if(i!=j)
            for(int k=i+1;k<8;k++)a[j][k]-=a[j][i]*a[i][k];
    }
    for(int j=0;j<2;j++)for(int i=0;i<6;i++)p[j*6+i]=R*(a[i][6+j]-(i==j+1));
    return true;
}

template<int C> __device__ inline void warpSum(double *z) {
    for(int s=16;s;s/=2){
        #pragma unroll
        for(int j=0;j<C;j++)z[j]+=__shfl_down_sync(0xffffffff,z[j],s);
    }
}
template<int D>
__global__ void track(Grid im,const double *f,const double2 *grad,const double *g,
                      const Ref<D> *ref,const double2 *init,Fit *result) {
    constexpr int K=D/2,C=D+3;
    int id=blockIdx.x,t=threadIdx.x,lane=t%32,warp=t/32;
    const Ref<D>& r=ref[id];
    __shared__ double p[D],fc[N],gx[N],gy[N],part[C][B/32],rhs[D],dp[D];
    __shared__ Fit a;
    __shared__ int done;
    if(t==0){
        a={};done=0;
        if(D==6){a.u=init[id].x;a.v=init[id].y;}
        else a=result[id];
        a.steps=0;
        if(r.norm==0)a.status=REF_FAIL;
    }
    __syncthreads();
    if(a.status!=OK) {if(t==0)result[id]=a;return;}
    if(t<D) p[t]=0;
    __syncthreads();
    if(t==0){p[0]=a.u;p[K]=a.v;p[1]=a.e*R;p[2]=a.uy*R;p[K+1]=a.vx*R;p[K+2]=a.vy*R;}
    for(int k=t;k<N;k+=B) {
        int l=im.pixel(id,k);
        fc[k]=f[l]-r.mu;gx[k]=grad[l].x;gy[k]=grad[l].y;
    }
    __syncthreads();
    for(int it=1;it<=30;it++){
        double z[C]={};
        for(int k=t;k<N;k+=B){
            double b[K],u=0,v=0;
            int x=k%S-R,y=k/S-R;
            basis<K>(x/double(R),y/double(R),b);
            #pragma unroll
            for(int j=0;j<K;j++){u+=b[j]*p[j];v+=b[j]*p[K+j];}
            double val=sample(g,im,im.x(id)+x+u,im.y(id)+y+v)-r.mu;
            z[D]+=val;z[D+1]+=val*val;z[D+2]+=val*fc[k];
            #pragma unroll
            for(int j=0;j<K;j++){z[j]+=val*gx[k]*b[j];z[j+K]+=val*gy[k]*b[j];}
        }
        warpSum<C>(z);
        if(!lane)for(int j=0;j<C;j++)part[j][warp]=z[j];
        __syncthreads();
        if(warp==0){
            for(int j=0;j<C;j++)z[j]=lane<B/32?part[j][lane]:0;
            warpSum<C>(z);
            if(t==0){
                a.steps=it;
                double gm=z[D]/N,ss=z[D+1]-gm*z[D];
                if(!(ss>1e-12)){a.status=isfinite(ss)?FLAT:OUTSIDE;done=1;}
                else {
                    a.scale=r.norm/sqrt(ss); a.gm=gm+r.mu;
                    a.zncc=fmax(-1.,fmin(1.,z[D+2]/(sqrt(ss)*r.norm)));
                    for(int j=0;j<D;j++)rhs[j]=(z[j]-gm*r.sj[j])*a.scale-r.jf[j];
                }
            }
        }
        __syncthreads();
        if(done) break;
        if(t<D){
            double sum=0;
            #pragma unroll
            for(int j=0;j<D;j++)sum+=r.inv[t*D+j]*rhs[j];
            dp[t]=sum;
        }
        __syncthreads();
        if(t==0) {
            double n2=0;for(int j=0;j<D;j++)n2+=dp[j]*dp[j];
            if(n2<1e-8){
                a.u=p[0];a.v=p[K];a.e=p[1]/R;a.uy=p[2]/R;a.vx=p[K+1]/R;a.vy=p[K+2]/R;
                a.se=r.norm/R*sqrt(fmax(0.,2*(1-a.zncc)*r.inv[D+1]/(N-8)));
                done=1;
            } else if(it==30){a.status=LIMIT;done=1;}
            else if(!isfinite(n2)||!compose<K>(p,dp)){a.status=SINGULAR;done=1;}
        }
        __syncthreads();
        if(done)break;
    }
    if(t==0)result[id]=a;
}

struct Feature { double p,strong; int high; };
__device__ inline double strain(const Fit *a,int i){return a[i].status==OK?a[i].e:NAN;}
__global__ void score(Grid g,const Fit *a,Feature *f,double threshold,double tau) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.nx*g.ny)return;
    int x=max(1,min(g.nx-2,i%g.nx)),y=i/g.nx,h=g.nx;
    int j=max(1,min(g.ny-2,y))*h+x;
    double xx=strain(a,j-1)-2*strain(a,j)+strain(a,j+1);
    double yy=strain(a,j-h)-2*strain(a,j)+strain(a,j+h);
    double xy=(strain(a,j+h+1)-strain(a,j+h-1)-strain(a,j-h+1)+strain(a,j-h-1))*.25;
    double c=sqrt(xx*xx+yy*yy+2*xy*xy)/100;
    double b[5];
    bool valid=a[i].status==OK;
    for(int k=0;k<5;k++){
        int l=max(0,min(g.ny-1,y+k-2))*h+x;
        double v=strain(a,l-1)-2*strain(a,l)+strain(a,l+1);
        valid=valid&&isfinite(v);
        int r=k;
        while(r>0 && b[r-1]>v){b[r]=b[r-1];--r;}
        b[r]=v;
    }
    constexpr double m=(3*R*(R+1)-1)/30.;
    double p=-b[2]*m/100;
    bool high=valid && c>threshold;
    double z=p/fmax(a[i].se,1e-15);
    f[i]={p,high && z*z>tau*tau?z*z:0.,int(high)};
}
__global__ void rankPoints(Grid g,const Feature *field,Fit *a,int *keys,double *values,
                           int *count,double tau) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.nx*g.ny)return;
    int x=i%g.nx,y=i/g.nx,n=0;
    double sum=0;
    if(field[i].high){
        for(int j=max(0,y-1);j<=min(g.ny-1,y+1);j++)
            for(int k=max(0,x-1);k<=min(g.nx-1,x+1);k++){
                double z=field[j*g.nx+k].strong;
                n+=int(z>0);sum+=z;
            }
    }
    keys[i]=i;values[i]=-1;
    if(n>=3){
        double w=1-n*tau*tau/sum;
        a[i].weight=w;
        values[i]=w*field[i].p*field[i].p;
        atomicAdd(count,1);
    }
}
// 先消去常数、参考亮度和 6 个几何列，保存两个斜率，再消去 14 个高阶列。
// 只有实际入选的线程块构造 22 列。其余块在读取像素前退出。
__global__ void correct(Grid im,const double *f,const double2 *grad,const double *g,
                        const Ref<6> *ref,Fit *out,const int *indices,const int *count) {
    if(count && blockIdx.x>=*count)return;
    int id=indices?indices[blockIdx.x]:blockIdx.x,t=threadIdx.x;
    Fit &a=out[id];
    if(a.status!=OK)return;
    const Ref<6>& r=ref[id];
    __shared__ double z[32][23],mat[22][23],low[2];
    int i,j;
    pairIndex(t,i,j);
    double dot=0;
    for(int start=0;start<N;start+=32){
        if(t<32){
            int k=start+t;
            if(k<N){
                int x=k%S-R,y=k/S-R,l=im.pixel(id,k);
                double b[10];basis<10>(x/double(R),y/double(R),b);
                double u=a.u+a.e*x+a.uy*y,v=a.v+a.vx*x+a.vy*y;
                double val=sample(g,im,im.x(id)+x+u,im.y(id)+y+v);
                double2 q=grad[l];
                z[t][0]=1;z[t][1]=f[l]-r.mu;
                z[t][22]=a.scale*(val-a.gm)-z[t][1];
                #pragma unroll
                for(int k0=0;k0<10;k0++){
                    int pos=k0<3?k0+2:k0<6?k0+5:k0+8;
                    z[t][pos]=b[k0]*q.x;z[t][pos+(k0<6?3:4)]=b[k0]*q.y;
                }
            } else for(int q=0;q<23;q++)z[t][q]=0;
        }
        __syncthreads();
        if(i<23){
            #pragma unroll
            for(int k=0;k<32;k++)dot+=z[k][i]*z[k][j];
        }
        __syncthreads();
    }
    if(i<22)mat[i][j]=dot;
    if(i<23 && j<i)mat[j][i]=dot;
    __syncthreads();
    for(int k=0;k<22;k++){
        double piv=mat[k][k];
        if(!(piv>1e-14)){if(t==0){a.status=CUBIC_FAIL;a.selected=1;}return;}
        if(t>k && t<23)mat[k][t]/=piv;
        __syncthreads();
        for(int l=t;l<22*23;l+=blockDim.x){
            int row=l/23,col=l%23;
            if(row!=k && col>k) mat[row][col]-=mat[row][k]*mat[k][col];
        }
        __syncthreads();
        if(k==7 && t==0){low[0]=mat[3][22];low[1]=mat[6][22];}
        __syncthreads();
    }
    if(t==0) {
        a.selected=1;
        if(!indices)a.weight=1;
        a.delta=((1+a.e)*(low[0]-mat[3][22])+a.uy*(low[1]-mat[6][22]))/R;
        a.corrected=a.delta*a.weight;
        if(!isfinite(a.corrected)){a.status=CUBIC_FAIL;a.corrected=0;}
    }
}

void check(cudaError_t code) {
    if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));
}
template<class T> struct Buffer {
    T *p=nullptr;
    size_t bytes;
    explicit Buffer(size_t n):bytes(n*sizeof(T)){if(n)check(cudaMalloc(&p,bytes));}
    ~Buffer(){if(p)cudaFree(p);}
    void upload(const void *src){check(cudaMemcpy(p,src,bytes,cudaMemcpyHostToDevice));}
    void download(void *dst){check(cudaMemcpy(dst,p,bytes,cudaMemcpyDeviceToHost));}
};
struct Events {
    cudaEvent_t e[7]={};
    Events(){for(auto &v:e)check(cudaEventCreate(&v));}
    ~Events(){for(auto v:e)if(v)cudaEventDestroy(v);}
    void mark(int i){check(cudaEventRecord(e[i]));}
    double elapsed(int i,int j){float ms;check(cudaEventElapsedTime(&ms,e[i],e[j]));return ms;}
};
using Clock=std::chrono::steady_clock;
double duration(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}

struct Engine {
    Grid im;
    int n,pixels,mode;
    Buffer<double> f,raw,g;
    Buffer<double2> grad,seed;
    Buffer<Ref<6>> aff;
    Buffer<Ref<12>> quad;
    Buffer<Fit> result;
    Buffer<Feature> feat;
    Buffer<int> keys,sorted,count;
    Buffer<double> scores,values;
    size_t scratchBytes=0;
    std::unique_ptr<Buffer<char>> scratch;
    Events ev;
    void sort(void *ptr){
        check(cub::DeviceRadixSort::SortPairsDescending(ptr,scratchBytes,scores.p,values.p,keys.p,sorted.p,n));
    }
    Engine(Grid grid,int m,const double *ref,double *stats):
        im(grid),n(im.nx*im.ny),pixels(im.w*im.h),mode(m),
        f(pixels),raw(pixels),g(pixels),grad(pixels),seed(n),aff(n),quad(m==1?n:0),
        result(n),feat(m==2?n:0),keys(m==2?n:0),sorted(m==2?n:0),count(1),
        scores(m==2?n:0),values(m==2?n:0) {
        if(mode==2){sort(nullptr);scratch.reset(new Buffer<char>(scratchBytes));}
        ev.mark(0);
        f.upload(ref);
        gradient<<<(pixels+255)/256,256>>>(f.p,grad.p,im);
        prepare<6><<<n,B>>>(im,f.p,grad.p,aff.p);
        if(mode==1)prepare<12><<<n,B>>>(im,f.p,grad.p,quad.p);
        ev.mark(1);
        check(cudaEventSynchronize(ev.e[1]));
        stats[0]=ev.elapsed(0,1);
        stats[1]=f.bytes+raw.bytes+g.bytes+grad.bytes+seed.bytes+aff.bytes+quad.bytes+
            result.bytes+feat.bytes+keys.bytes+sorted.bytes+count.bytes+scores.bytes+values.bytes+scratchBytes;
    }
    void run(const double *img,const double *initial,double *dst,double *ms,
             double gate,double tau,int cap) {
        auto t=Clock::now();
        ev.mark(0);
        raw.upload(img);seed.upload(initial);
        ev.mark(1);
        prefilter<false><<<(pixels+255)/256,256>>>(raw.p,g.p,im);
        prefilter<true><<<(pixels+255)/256,256>>>(g.p,raw.p,im);
        ev.mark(2);
        track<6><<<n,B>>>(im,f.p,grad.p,raw.p,aff.p,seed.p,result.p);
        ev.mark(3);
        if(mode==2 && cap>0){
            check(cudaMemset(count.p,0,sizeof(int)));
            score<<<(n+255)/256,256>>>(im,result.p,feat.p,gate,tau);
            rankPoints<<<(n+255)/256,256>>>(im,feat.p,result.p,keys.p,scores.p,count.p,tau);
            sort(scratch->p);
        }
        ev.mark(4);
        if(mode==1)
            track<12><<<n,B>>>(im,f.p,grad.p,raw.p,quad.p,nullptr,result.p);
        if(mode==2 && cap>0)
            correct<<<cap,288>>>(im,f.p,grad.p,raw.p,aff.p,result.p,sorted.p,count.p);
        if(mode==3)
            correct<<<n,288>>>(im,f.p,grad.p,raw.p,aff.p,result.p,nullptr,nullptr);
        check(cudaGetLastError());
        ev.mark(5);
        result.download(dst);
        ev.mark(6);
        check(cudaEventSynchronize(ev.e[6]));
        ms[7]=duration(t);
        for(int i=0;i<6;i++)ms[i]=ev.elapsed(i,i+1);
        ms[6]=ev.elapsed(1,5);
    }
};
thread_local char lastError[512];
void report(const std::exception &e){std::snprintf(lastError,sizeof lastError,"%s",e.what());}
} // namespace

#define API extern "C" __declspec(dllexport)
API const char *dic_error(){return lastError;}
API void *dic_create(int w,int h,int x,int y,int nx,int ny,int mode,const double *ref,double *stats){
    try {
        if(nx<3||ny<3||x<R+2||y<R+2||x+10*(nx-1)>=w-R-2||y+10*(ny-1)>=h-R-2||
           mode<0||mode>3)throw std::invalid_argument("grid or mode");
        return new Engine({w,h,x,y,nx,ny},mode,ref,stats);
    }catch(const std::exception &e){report(e);return nullptr;}
}
API int dic_run(Engine *eng,const double *img,const double *seed,double *dst,double *ms,
                double gate,double tau,int cap) {
    try{
        if(cap<0||cap>eng->n)throw std::invalid_argument("cap");
        eng->run(img,seed,dst,ms,gate,tau,cap);return 0;
    }catch(const std::exception &e){report(e);return -1;}
}
API void dic_free(Engine *eng){delete eng;}
