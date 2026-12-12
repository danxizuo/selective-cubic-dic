// 逆组合迭代、位移平面和局部三次残差修正。双精度及图像混合精度。
// 参考图只预计算一阶或二阶所需矩阵。三次拟合在选点之后构造。
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <memory>
#include <vector>
#include <numeric>
#include <omp.h>
#include <cstring>

namespace {
#include "policy.cuh"
template<int D> struct Ref {
    double mu,norm,sj[D],jf[D],inv[D*D],projected[D==6?36:1];
};
HD int mirror(int x,int n) {return x<0?-x:x>=n?2*n-2-x:x;}

// 三次 B 样条预滤波。镜像延拓下逆滤波器的系数为 sqrt(3)*(sqrt(3)-2)^|k|。
template<bool Vertical>
__global__ void prefilter(const Pixel *src,Pixel *dst,Grid g) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.w*g.h) return;
    int n=Vertical?g.h:g.w, stride=Vertical?g.w:1, j=Vertical?i/g.w:i%g.w;
    const Pixel *p=src+i-j*stride;
    constexpr Pixel pole=Pixel(-0.26794919243112270647);
    Pixel val=0;
    for(int k=30;k>0;--k)
        val=pole*(val+p[mirror(j+k,n)*stride]+p[mirror(j-k,n)*stride]);
    dst[i]=Pixel(1.73205080756887729353)*(src[i]+val);
}
__global__ void gradient(const Pixel *f,Grad *grad,Grid g) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,w=g.w;
    if(i>=w*g.h || i%w<2 || i%w>=w-2 || i/w<2 || i/w>=g.h-2) return;
    grad[i]={(f[i-2]-f[i+2]+8*(f[i+1]-f[i-1]))/12,
             (f[i-2*w]-f[i+2*w]+8*(f[i+w]-f[i-w]))/12};
}
HD void weights(Pixel t,Pixel *b) {
    Pixel a=1-t;
    b[0]=a*a*a/6; b[1]=(4-6*t*t+3*t*t*t)/6;
    b[2]=(4-6*a*a+3*a*a*a)/6; b[3]=t*t*t/6;
}
HD double sample(const Pixel *g,Grid im,double x,double y) {
    if(!(x>=2 && x<im.w-2 && y>=2 && y<im.h-2)) return NAN;
    int i=int(x),j=int(y);
    Pixel a[4],b[4],out=0;
    weights(Pixel(x-i),a); weights(Pixel(y-j),b);
    g+=(j-1)*im.w+i-1;
    #ifdef __CUDA_ARCH__
    #pragma unroll
    #endif
    for(int q=0;q<4;q++) {
        Pixel s=0;
        #ifdef __CUDA_ARCH__
        #pragma unroll
        #endif
        for(int k=0;k<4;k++) s+=g[q*im.w+k]*a[k];
        out+=s*b[q];
    }
    return out;
}
template<int K> HD void basis(double x,double y,double *a) {
    a[0]=1;a[1]=x;a[2]=y;
    if(K>=6){a[3]=x*x; a[4]=x*y; a[5]=y*y;}
    if(K>=10){a[6]=x*x*x; a[7]=x*x*y; a[8]=x*y*y; a[9]=y*y*y;}
}
// 每个线程负责下三角的一项，整个线程块共享 32 个像素的设计矩阵。
__device__ inline void pairIndex(int t,int &i,int &j) {
    i=int((sqrt(8.*t+1)-1)*.5); j=t-i*(i+1)/2;
}
template<int D>
__global__ void prepare(Grid im,const Pixel *f,const Grad *grad,Ref<D> *out) {
    constexpr int K=D/2,C=D+2,PB=(D==20?256:128);
    __shared__ double tile[32][C+1],a[C][C],mat[D][2*D];
    int id=blockIdx.x,t=threadIdx.x,i,j;
    pairIndex(t,i,j);
    double sum=0;
    for(int start=0;start<N;start+=32) {
        if(t<32) {
            int k=start+t,loc=im.pixel(id,min(k,N-1));
            Grad v=k<N?grad[loc]:Grad{};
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
    for(int l=t;l<D*D;l+=PB){
        int y=l/D,x=l%D;
        mat[y][x]=a[y][x]; mat[y][x+D]=x==y;
    }
    __syncthreads();
    for(int k=0;k<D;k++) {
        double piv=mat[k][k];
        if(!(piv>1e-12*a[k][k])){if(t==0)r.norm=0;return;}
        __syncthreads();
        if(t<2*D && t!=k)mat[k][t]/=piv;
        __syncthreads();
        for(int l=t;l<2*D*D;l+=PB) {
            int y=l/(2*D),x=l%(2*D);
            if(y!=k && x!=k) mat[y][x]-=mat[y][k]*mat[k][x];
        }
        __syncthreads();
        if(t<D)mat[t][k]=(t==k);
        __syncthreads();
    }
    for(int l=t;l<D*D;l+=PB)r.inv[l]=mat[l/D][l%D+D];
    // 去除常数与参考灰度两列的投影。两次秩一更新得到 (J^T P J)^(-1)。
    if constexpr(D==6) {
        __shared__ double u[6],v[6],den;
        __syncthreads();
        if(r.norm==0)return;
        for(int rank=0;rank<2;rank++) {
            if(t<6)u[t]=rank==0?r.sj[t]/sqrt(double(N)):r.jf[t]/r.norm;
            __syncthreads();
            if(t<6){
                double res=0;
                for(int j=0;j<6;j++)res+=mat[t][6+j]*u[j];
                v[t]=res;
            }
            __syncthreads();
            if(t==0){den=1;for(int j=0;j<6;j++)den-=u[j]*v[j];}
            __syncthreads();
            if(!(den>1e-12)){if(t==0)r.norm=0;return;}
            if(t<36)mat[t/6][6+t%6]+=v[t/6]*v[t%6]/den;
            __syncthreads();
        }
        if(t<36)r.projected[t]=mat[t/6][6+t%6];
    }
}

// 多项式列的顺序为 1,x,y,xx,xy,yy,xxx,xxy,xyy,yyy。
template<int K> HD void multiply(const double *a,const double *b,double *c) {
    constexpr int degree[10]={0,1,1,2,2,2,3,3,3,3};
    constexpr int limit=K==6?2:3;
    for(int i=0;i<K;++i){
        int d=degree[i];
        for(int j=0;j<K && degree[j]+d<=limit;++j)
            c[i+j+d*degree[j]]+=a[i]*b[j];
    }
}
template<int K> HD bool compose(double *p,const double *dp) {
    if constexpr(K==3) {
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
    else {
        double m[K][K]={},a[K][K+2];
        m[0][0]=1;
        for(int r=0;r<2;r++)for(int j=0;j<K;j++)m[r+1][j]=dp[K*r+j]/R+(j==r+1);
        multiply<K>(m[1],m[1],m[3]);multiply<K>(m[1],m[2],m[4]);multiply<K>(m[2],m[2],m[5]);
        if constexpr(K==10){
            multiply<K>(m[1],m[3],m[6]);multiply<K>(m[1],m[4],m[7]);
            multiply<K>(m[1],m[5],m[8]);multiply<K>(m[2],m[5],m[9]);
        }
        for(int i=0;i<K;i++){
            for(int j=0;j<K;j++)a[i][j]=m[j][i];
            for(int j=0;j<2;j++)a[i][K+j]=p[j*K+i]/R+(j+1==i);
        }
        for(int i=0;i<K;i++){
            int b=i;
            for(int j=i+1;j<K;j++)if(fabs(a[j][i])>fabs(a[b][i]))b=j;
            if(fabs(a[b][i])<1e-12)return false;
            if(b!=i)for(int k=i;k<K+2;k++){double v=a[i][k];a[i][k]=a[b][k];a[b][k]=v;}
            for(int k=i+1;k<K+2;k++)a[i][k]/=a[i][i];
            for(int j=0;j<K;j++)if(i!=j)
                for(int k=i+1;k<K+2;k++)a[j][k]-=a[j][i]*a[i][k];
        }
        for(int j=0;j<2;j++)for(int i=0;i<K;i++)p[j*K+i]=R*(a[i][K+j]-(i==j+1));
        return true;
    }
}
// 对残差也去除 8 列投影，按当前变形梯度的首行传播到轴向斜率。
HD void noiseScale(Fit &o,const Ref<6> &r,const double *rhs) {
    double b[6],energy=r.norm*r.norm*fmax(0.,1-o.zncc*o.zncc);
    for(int j=0;j<6;j++)b[j]=rhs[j]+(1-o.zncc)*r.jf[j];
    for(int i=0;i<6;i++)for(int j=0;j<6;j++)energy-=b[i]*r.projected[i*6+j]*b[j];
    double ax=1+o.e,ay=o.uy;
    double v=ax*ax*r.projected[7]+2*ax*ay*r.projected[10]+ay*ay*r.projected[28];
    o.se=sqrt(fmax(0.,energy*v)/(N-8))/R;
    o.se_old=r.norm/R*sqrt(fmax(0.,2*(1-o.zncc)*r.inv[7]/(N-8)));
}
template<int C> __device__ inline void warpSum(double *z) {
    for(int s=16;s;s/=2){
        #pragma unroll
        for(int j=0;j<C;j++)z[j]+=__shfl_down_sync(0xffffffff,z[j],s);
    }
}
template<int D>
__global__ void track(Grid im,const Pixel *f,const Grad *grad,const Pixel *g,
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
        else if(!isfinite(a.u)||!isfinite(a.v))a.status=OUTSIDE;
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
                a.out=a.e; a.gauge=a.e; a.mix=1; if constexpr(D==6) noiseScale(a,r,rhs);
                done=1;
            } else if(it==30){a.status=LIMIT;done=1;}
            else if(!isfinite(n2)||!compose<K>(p,dp)){a.status=SINGULAR;done=1;}
        }
        __syncthreads();
        if(done)break;
    }
    if(t==0)result[id]=a;
}

__global__ void neighbors(Grid im,const Fit *a,Local *b,double mincc){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<im.nx*im.ny)b[i]=localAt(im,a,i,mincc);
}
__global__ void decisions(Grid im,Fit *a,const Local *b,double *scores,int *keys,
                          int *count,double theta,double tau) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=im.nx*im.ny)return;
    double s=assessPoint(im,a,b,i,theta,tau);
    if(scores){
        scores[i]=s;keys[i]=i;
        if(s>0)atomicAdd(count,1);
    }
}

HD void slopes(const double mat[22][23],int columns,double *result) {
    double b[22];
    for(int i=columns-1;i>=0;i--) {
        double v=mat[i][22];
        for(int j=i+1;j<columns;j++)v-=mat[i][j]*b[j];
        b[i]=v/mat[i][i];
    }
    result[0]=b[3];result[1]=b[6];
}
// 按列缩放的相对主元检查。对 Gram 矩阵的上三角做 Cholesky 分解，
// 先完成前八列，再复用分解结果求全部二十二列，不再需要对大矩阵求逆。
__global__ void correct(Grid im,const Pixel *f,const Grad *grad,const Pixel *g,
                        const Ref<6> *ref,Fit *out,const int *indices,const int *count,bool raw) {
    if(count && blockIdx.x>=*count)return;
    int id=indices?indices[blockIdx.x]:blockIdx.x,t=threadIdx.x;
    Fit &a=out[id];
    if(a.status!=OK)return;
    const Ref<6>& r=ref[id];
    __shared__ double z[32][23],mat[22][23],low[2],diag[22],pivot;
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
                Grad q=grad[l];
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
    if(i==j && i<22)mat[i][i]=diag[i]=dot;
    if(i<23 && j<i)mat[j][i]=dot;
    __syncthreads();
    for(int k=0;k<22;k++){
        if(t==0)pivot=mat[k][k];
        __syncthreads();
        if(!(pivot>1e-12*diag[k])){
            if(t==0){a.status=CUBIC_FAIL;a.selected=1;}
            return;
        }
        if(t>=k && t<23)mat[k][t]/=sqrt(pivot);
        __syncthreads();
        if(i<23 && j>k && j<22)mat[j][i]-=mat[k][j]*mat[k][i];
        __syncthreads();
        if(k==7 && t==0)slopes(mat,8,low);
        __syncthreads();
    }
    if(t==0){
        double high[2];
        slopes(mat,22,high);
        double d=((1+a.e)*(low[0]-high[0])+a.uy*(low[1]-high[1]))/R;
        updateSlope(a,d,raw);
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
    Buffer<Pixel> f,raw,g;
    Buffer<Grad> grad;
    Buffer<double2> seed;
    Buffer<Ref<6>> aff;
    Buffer<Ref<12>> quad;
    Buffer<Ref<20>> cubic;
    Buffer<Fit> result;
    Buffer<Local> local;
    Buffer<int> keys,sorted,count;
    Buffer<double> scores,values;
    size_t scratchBytes=0;
    std::unique_ptr<Buffer<char>> scratch;
    Events ev;
    void sort(void *ptr){
        check(cub::DeviceRadixSort::SortPairsDescending(ptr,scratchBytes,scores.p,values.p,keys.p,sorted.p,n));
    }
    Engine(Grid grid,int m,const Pixel *ref,double *stats):
        im(grid),n(im.nx*im.ny),pixels(im.w*im.h),mode(m),
        f(pixels),raw(pixels),g(pixels),grad(pixels),seed(n),aff(n),quad(m==QUADRATIC?n:0),
        cubic(m==ITERATIVE?n:0),result(n),local((m==SELECTED||m==FIELD||m==DENSE)?n:0),
        keys(m==SELECTED?n:0),sorted(m==SELECTED?n:0),count(1),
        scores(m==SELECTED?n:0),values(m==SELECTED?n:0) {
        if(mode==SELECTED){sort(nullptr);scratch.reset(new Buffer<char>(scratchBytes));}
        ev.mark(0);
        f.upload(ref);
        gradient<<<(pixels+255)/256,256>>>(f.p,grad.p,im);
        prepare<6><<<n,B>>>(im,f.p,grad.p,aff.p);
        if(mode==QUADRATIC)prepare<12><<<n,B>>>(im,f.p,grad.p,quad.p);
        if(mode==ITERATIVE)prepare<20><<<n,256>>>(im,f.p,grad.p,cubic.p);
        check(cudaGetLastError());
        ev.mark(1);
        check(cudaEventSynchronize(ev.e[1]));
        stats[0]=ev.elapsed(0,1);
        stats[1]=f.bytes+raw.bytes+g.bytes+grad.bytes+seed.bytes+aff.bytes+quad.bytes+cubic.bytes+
            result.bytes+local.bytes+keys.bytes+sorted.bytes+count.bytes+scores.bytes+values.bytes+scratchBytes;
    }
    void run(const Pixel *img,const double *initial,double *dst,double *ms,
             double theta,double tau,double mincc,int cap) {
        auto t=Clock::now();
        ev.mark(0);
        raw.upload(img);seed.upload(initial);
        ev.mark(1);
        prefilter<false><<<(pixels+255)/256,256>>>(raw.p,g.p,im);
        prefilter<true><<<(pixels+255)/256,256>>>(g.p,raw.p,im);
        ev.mark(2);
        track<6><<<n,B>>>(im,f.p,grad.p,raw.p,aff.p,seed.p,result.p);
        ev.mark(3);
        if(local.p){
            neighbors<<<(n+255)/256,256>>>(im,result.p,local.p,mincc);
            if(mode==SELECTED)check(cudaMemset(count.p,0,sizeof(int)));
            decisions<<<(n+255)/256,256>>>(im,result.p,local.p,scores.p,keys.p,count.p,theta,tau);
            if(mode==SELECTED && cap>0)sort(scratch->p);
        }
        ev.mark(4);
        if(mode==QUADRATIC)
            track<12><<<n,B>>>(im,f.p,grad.p,raw.p,quad.p,nullptr,result.p);
        if(mode==ITERATIVE)
            track<20><<<n,B>>>(im,f.p,grad.p,raw.p,cubic.p,nullptr,result.p);
        if(mode==SELECTED && cap>0)
            correct<<<cap,288>>>(im,f.p,grad.p,raw.p,aff.p,result.p,sorted.p,count.p,false);
        if(mode==RESIDUAL || mode==DENSE)
            correct<<<n,288>>>(im,f.p,grad.p,raw.p,aff.p,result.p,nullptr,nullptr,mode==RESIDUAL);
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

template<typename Kernel> void occupancy(Kernel kernel,int t,double *out){
    cudaFuncAttributes attr;
    check(cudaFuncGetAttributes(&attr,kernel));
    int active=0;check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,t,0));
    cudaDeviceProp props;
    check(cudaGetDeviceProperties(&props,0));
    out[0]=t;out[1]=attr.numRegs;out[2]=double(attr.sharedSizeBytes);
    out[3]=double(attr.localSizeBytes);out[4]=active;out[5]=double(active*t)/props.maxThreadsPerMultiProcessor;
}

#include "multicore.cuh"
} // namespace
#define API extern "C" __declspec(dllexport)
API const char *experiment_error(){return lastError;}
API void *experiment_create(int w,int h,int x,int y,int nx,int ny,int step,int mode,
                            const Pixel *ref,double *stats,int threads){
    try {
        // 样条镜像延拓在图像边缘取到第 30 个偏移像素。
        if(w<=30||h<=30||nx<3||ny<3||step<1||x<R+2||y<R+2||x+step*(nx-1)>=w-R-2||y+step*(ny-1)>=h-R-2||
           mode<0||mode>DENSE||threads<0||threads>128)throw std::invalid_argument("grid, mode or thread count");
        Grid grid={w,h,x,y,nx,ny,step};
        if(threads>0)return new HostEngine(grid,mode,ref,stats,threads);
        return new Engine(grid,mode,ref,stats);
    }catch(const std::exception &e){report(e);return nullptr;}
}
API int experiment_run(void *ptr,const Pixel *img,const double *seed,double *dst,double *ms,
                double theta,double tau,double mincc,int cap,int threads) {
    try{
        if(threads)static_cast<HostEngine*>(ptr)->run(img,seed,dst,ms,theta,tau,mincc,cap);
        else static_cast<Engine*>(ptr)->run(img,seed,dst,ms,theta,tau,mincc,cap);
        return 0;
    }catch(const std::exception &e){report(e);return -1;}
}
API void experiment_free(void *p,int threads){
    if(threads)delete static_cast<HostEngine*>(p);
    else delete static_cast<Engine*>(p);
}
API int experiment_info(double *dest) {
    try{
        dest[0]=R;dest[1]=sizeof(Pixel);dest[2]=sizeof(Fit)/sizeof(double);
        occupancy(track<6>,B,dest+3);occupancy(track<12>,B,dest+9);
        occupancy(track<20>,B,dest+15);occupancy(correct,288,dest+21);
        occupancy(neighbors,256,dest+27);occupancy(decisions,256,dest+33);
        return 0;
    }catch(const std::exception &e){report(e);return -1;}
}
