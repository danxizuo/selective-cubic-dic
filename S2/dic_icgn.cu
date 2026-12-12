// 局部 DIC 的亚像素细化。固定参考图、固定方形子区、一阶仿射、等权 ZNSSD。
// CUDA   nvcc -O3 -std=c++17 -arch=native dic_icgn.cu -o dic_icgn
// CPU    g++ -O3 -std=c++17 -x c++ dic_icgn.cu -o dic_icgn
// 运行   ./dic_icgn       先对照两个 CPU 算法，有可用 CUDA 设备时再对照 GPU
//
// 接入已有程序
//   1. 使用行优先的同尺寸单通道 float 图像，示例灰度范围 0 到 1。
//   2. 参考图只调用一次 gradients，每个整坐标测点调用一次 prepare。
//   3. 每帧填入变形图 g 和每个测点的初值 seed，常用整像素匹配或上一帧结果。
//   4. CUDA 端保留参考图、梯度、预计算结果与缓冲区。按 track 的调用方式批量计算。
//   5. Result.p 为测点中心位移和四个一阶导数。结合 status 与 zncc 筛选结果。
// 关键函数为 accumulate、finish、track。main() 生成可复现的合成算例。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

namespace dic {
using std::vector;
constexpr int R=15, S=2*R+1, N=S*S, B=128, MAX_IT=30;
constexpr float TOL=1e-4f;   // 增量在子区半径尺度上的二范数，单位为像素
static_assert(B%32==0 && B<=1024 && R>0);
struct Affine { float u, ux, uy, v, vx, vy; }; // u、v 单位为像素，导数为像素/像素
enum Status { RUN=0, OK=1, BAD_REF=2, OUTSIDE=3, FLAT=4, SINGULAR=5, LIMIT=6 };
struct Result { Affine p; float zncc; int steps; Status status; };
struct Ref {
    int x,y,valid;
    float mean,norm, sumJ[6], jf[6], L[21]; // H=L L^T，按行存下三角
};
HD int tri(int i,int j) { return i*(i+1)/2+j; }

// 参考图预计算。每个像素只求一次四阶中心差分。
void gradients(const float *f,int w,int h,float *fx,float *fy) {
    for (int y=2;y<h-2;y++) for (int x=2;x<w-2;x++) {
        int k=y*w+x;
        fx[k]=(f[k-2]-8*f[k-1]+8*f[k+1]-f[k+2])/12;
        fy[k]=(f[k-2*w]-8*f[k-w]+8*f[k+w]-f[k+2*w])/12;
    }
}
// 将坐标除以半径，使平移列与导数列的数值尺度接近。
HD void jac(float a,float b,int dx,int dy,float *j) {
    float x=float(dx)/R, y=float(dy)/R;
    j[0]=a; j[1]=a*x; j[2]=a*y; j[3]=b; j[4]=b*x; j[5]=b*y;
}
Ref prepare(const float *f,const float *fx,const float *fy,int w,int h,int x,int y) {
    Ref r{}; r.x=x; r.y=y;
    if(x<R+2 || y<R+2 || x>=w-R-2 || y>=h-R-2) return r;
    double sum=0, ss=0, sj[6]={}, jf[6]={}, H[6][6]={};
    for(int dy=-R;dy<=R;dy++) for(int dx=-R;dx<=R;dx++)
        sum+=f[(y+dy)*w+x+dx];
    r.mean=float(sum/N);
    for(int dy=-R;dy<=R;dy++) for(int dx=-R;dx<=R;dx++) {
        int k=(y+dy)*w+x+dx;
        double fc=double(f[k])-r.mean;
        ss+=fc*fc;
        float j[6]; jac(fx[k],fy[k],dx,dy,j);
        for(int a=0;a<6;a++) {
            sj[a]+=j[a]; jf[a]+=j[a]*fc;
            for(int b=0;b<=a;b++) H[a][b]+=double(j[a])*j[b];
        }
    }
    if(!(ss>1e-10*N)) return r;
    r.norm=float(std::sqrt(ss));
    double scale=0;
    for(int i=0;i<6;i++) scale=std::max(scale,H[i][i]);
    for(int i=0;i<6;i++) {
        r.sumJ[i]=float(sj[i]); r.jf[i]=float(jf[i]);
        for(int j=0;j<=i;j++) {
            double a=H[i][j];
            for(int k=0;k<j;k++) a-=H[i][k]*H[j][k];
            if(i==j && !(a>scale*1e-7)) return r;
            H[i][j]=(i==j)?std::sqrt(a):a/H[j][j];
            r.L[tri(i,j)]=float(H[i][j]);
        }
    }
    r.valid=1;
    return r;
}

// 可分离的 Catmull–Rom 三次卷积，4×4 邻域。
// 先拆分相对位移的整数与小数部分，保留大图上很小的亚像素增量。
HD float cubic(float a,float b,float c,float d,float t) {
    return b+0.5f*t*((c-a)+t*((2*a-5*b+4*c-d)+t*(3*(b-c)+d-a)));
}
HD bool sample(const float *g,int w,int h,int x,int y,int dx,int dy,
               const Affine &p,float &v) {
    float u=p.u+p.ux*dx+p.uy*dy, q=p.v+p.vx*dx+p.vy*dy;
    if(!(u>=1-x && u<w-2-x && q>=1-y && q<h-2-y)) return false;
    int ix=int(floorf(u)), iy=int(floorf(q));
    float tx=u-ix, ty=q-iy, row[4];
    const float *base=g+(y+iy-1)*w+x+ix-1;
    for(int n=0;n<4;n++) {
        const float *s=base+n*w;
        row[n]=cubic(s[0],s[1],s[2],s[3],tx);
    }
    v=cubic(row[0],row[1],row[2],row[3],ty);
    return true;
}

// 每个线程得到自己的 8 个部分和。第 9 项只是为了输出 ZNCC。
// g 与 fc 均已减去参考均值，平移灰度原点可减小方差计算中的相消误差。
HD void accumulate(float *z,float g,float fc,float fx,float fy,int dx,int dy) {
    z[0]+=g; z[1]+=g*g;
    float j[6]; jac(fx,fy,dx,dy,j);
    for(int a=0;a<6;a++) z[a+2]+=g*j[a];
    z[8]+=g*fc;
}
// 解两次三角方程，执行 W <- W * inverse(dW)。
// 收敛时保留本轮已计算过相关系数的参数，使位移和质量指标对应同一个位置。
HD void update(Result &o,const Ref &r,float *d) {
    for(int i=0;i<6;i++) {
        for(int j=0;j<i;j++) d[i]-=r.L[tri(i,j)]*d[j];
        d[i]/=r.L[tri(i,i)];
    }
    for(int i=5;i>=0;i--) {
        for(int j=i+1;j<6;j++) d[i]-=r.L[tri(j,i)]*d[j];
        d[i]/=r.L[tri(i,i)];
    }
    float norm2=0;
    for(int i=0;i<6;i++) norm2+=d[i]*d[i];
    if(!(norm2>=0.0f && norm2<1e20f)) { o.status=SINGULAR; return; }
    if(norm2<TOL*TOL) { o.status=OK; return; }
    if(o.steps>=MAX_IT) { o.status=LIMIT; return; }
    float a=1+d[1]/R, b=d[2]/R, c=d[4]/R, e=1+d[5]/R;
    float det=a*e-b*c;
    if(!(det>1e-6f)) { o.status=SINGULAR; return; }
    Affine p=o.p;
    float A=((1+p.ux)*e-p.uy*c)/det, Bx=(p.uy*a-(1+p.ux)*b)/det;
    float C=(p.vx*e-(1+p.vy)*c)/det, D=((1+p.vy)*a-p.vx*b)/det;
    o.p={p.u-A*d[0]-Bx*d[3],A-1,Bx,p.v-C*d[0]-D*d[3],C,D-1};
}
HD void finish(Result &o,const Ref &r,const float *z) {
    float gm=z[0]/N, ss=z[1]-gm*z[0];
    // 平坦子区的两项近似相等。按平方和给单精度累加留出舍入误差余量。
    constexpr float eps=1.1920928955078125e-7f;
    if(!(ss>1e-10f*N+32*eps*z[1])) { o.status=FLAT; o.zncc=0; return; }
    float gn=sqrtf(ss);
    o.zncc=fminf(1.0f,fmaxf(-1.0f,z[8]/(r.norm*gn)));
    float d[6];
    for(int j=0;j<6;j++) d[j]=(r.norm/gn)*(z[2+j]-gm*r.sumJ[j])-r.jf[j];
    update(o,r,d);
}

#ifdef __CUDACC__
// 每个线程束先合并 32 份部分和，再由第一个线程束合并所有线程束的结果。
__device__ inline void warp_sum(float *z) {
    #pragma unroll
    for(int offset=16;offset;offset>>=1) {
        #pragma unroll
        for(int j=0;j<9;j++) z[j]+=__shfl_down_sync(0xffffffffu,z[j],offset);
    }
}
// 启动方式为 track<<<测点数,B>>>。整个线程块共同决定何时结束。
__global__ void track(const float *f,const float *fx,const float *fy,const float *g,
                      int w,int h,const Ref *refs,const Affine *seed,Result *out) {
    int id=blockIdx.x, t=threadIdx.x, lane=t%32, warp=t/32;
    const Ref &r=refs[id];
    __shared__ float fc[N],gx[N],gy[N],part[9][B/32];
    __shared__ Result state;
    if(!r.valid) {
        if(t==0) out[id]={seed[id],0,0,BAD_REF};
        return;
    }
    if(t==0) state={seed[id],0,0,RUN};
    for(int k=t;k<N;k+=B) {
        int i=(r.y+k/S-R)*w+r.x+k%S-R;
        fc[k]=f[i]-r.mean; gx[k]=fx[i]; gy[k]=fy[i];
    }
    __syncthreads();
    for(int it=1;it<=MAX_IT;it++) {
        Affine p=state.p;
        float z[9]={};
        int bad=0;
        for(int k=t;k<N;k+=B) {
            int dx=k%S-R, dy=k/S-R;
            float v;
            if(!sample(g,w,h,r.x+dx,r.y+dy,dx,dy,p,v)) { bad=1; continue; }
            accumulate(z,v-r.mean,fc[k],gx[k],gy[k],dx,dy);
        }
        if(__syncthreads_or(bad)) {
            if(t==0) { state.status=OUTSIDE; state.steps=it; state.zncc=0; }
            break;
        }
        warp_sum(z);
        if(lane==0) for(int j=0;j<9;j++) part[j][warp]=z[j];
        __syncthreads();
        if(warp==0) {
            for(int j=0;j<9;j++) z[j]=(lane<B/32)?part[j][lane]:0;
            warp_sum(z);
            if(lane==0) { state.steps=it; finish(state,r,z); }
        }
        __syncthreads();
        if(state.status!=RUN) break;
    }
    if(t==0) out[id]=state;
}
#endif

// CPU 对照。direct=true 显式构造每个像素的残差。
// direct=false 模拟 CUDA 的分工和求和次序，检查合并公式。
Result cpu(const float *f,const float *fx,const float *fy,const float *g,
           int w,int h,const Ref &r,Affine seed,bool direct) {
    Result o{seed,0,0,r.valid?RUN:BAD_REF};
    float patch[N];
    while(o.status==RUN) {
        ++o.steps;
        float z[B][9]={};
        double sum=0;
        for(int k=0;k<N;k++) {
            int dx=k%S-R, dy=k/S-R, x=r.x+dx, y=r.y+dy, idx=y*w+x;
            float v;
            if(!sample(g,w,h,x,y,dx,dy,o.p,v)) return {o.p,0,o.steps,OUTSIDE};
            if(direct) { patch[k]=v; sum+=v; }
            else accumulate(z[k%B],v-r.mean,f[idx]-r.mean,fx[idx],fy[idx],dx,dy);
        }
        if(direct) {
            double mu=sum/N, ss=0, dot=0, rhs[6]={};
            for(float v:patch) ss+=(v-mu)*(v-mu);
            if(!(ss>1e-10*N)) return {o.p,0,o.steps,FLAT};
            double scale=r.norm/std::sqrt(ss);
            for(int k=0;k<N;k++) {
                int dx=k%S-R,dy=k/S-R,i=(r.y+dy)*w+r.x+dx;
                double gc=patch[k]-mu, fc=double(f[i])-r.mean;
                float j[6]; jac(fx[i],fy[i],dx,dy,j);
                for(int a=0;a<6;a++) rhs[a]+=j[a]*(scale*gc-fc);
                dot+=gc*fc;
            }
            o.zncc=float(dot/(r.norm*std::sqrt(ss)));
            float d[6]; for(int a=0;a<6;a++) d[a]=float(rhs[a]);
            update(o,r,d);
        } else {
            for(int base=0;base<B;base+=32)
                for(int stride=16;stride;stride/=2) for(int l=0;l<stride;l++)
                    for(int j=0;j<9;j++) z[base+l][j]+=z[base+l+stride][j];
            float tmp[32][9]={};
            for(int t=0;t<B/32;t++) for(int j=0;j<9;j++) tmp[t][j]=z[t*32][j];
            for(int stride=16;stride;stride/=2) for(int l=0;l<stride;l++)
                for(int j=0;j<9;j++) tmp[l][j]+=tmp[l+stride][j];
            finish(o,r,tmp[0]);
        }
    }
    return o;
}

#ifdef __CUDACC__
void check(cudaError_t code) {
    if(code!=cudaSuccess) {
        std::fprintf(stderr,"CUDA error: %s\n",cudaGetErrorString(code));
        std::exit(2);
    }
}
template<class T> struct Buffer {
    T *p=nullptr;
    size_t bytes;
    explicit Buffer(size_t n):bytes(n*sizeof(T)) { check(cudaMalloc(&p,bytes)); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void upload(const T *src) { check(cudaMemcpy(p,src,bytes,cudaMemcpyHostToDevice)); }
    void download(T *dst) { check(cudaMemcpy(dst,p,bytes,cudaMemcpyDeviceToHost)); }
    ~Buffer() { cudaFree(p); }
};
// 复用一份参考图和所有显存。下一帧仅需传入新图与初值。
struct Tracker {
    int w,h,n;
    Buffer<float> f,fx,fy,g;
    Buffer<Ref> refs;
    Buffer<Affine> seed;
    Buffer<Result> out;
    Tracker(int width,int height,int count,const float *ref,const float *gx,
            const float *gy,const Ref *prep)
        :w(width),h(height),n(count),f(w*h),fx(w*h),fy(w*h),g(w*h),
         refs(n),seed(n),out(n) {
        f.upload(ref); fx.upload(gx); fy.upload(gy); refs.upload(prep);
    }
    void launch() {
        track<<<n,B>>>(f.p,fx.p,fy.p,g.p,w,h,refs.p,seed.p,out.p);
        check(cudaGetLastError());
    }
    void frame(const float *image,const Affine *initial,Result *dst) {
        g.upload(image); seed.upload(initial); launch(); out.download(dst);
    }
    float kernel_time_ms(int repeat) {
        cudaEvent_t a,b;
        check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
        check(cudaEventRecord(a));
        for(int i=0;i<repeat;i++) launch();
        check(cudaEventRecord(b)); check(cudaEventSynchronize(b));
        float ms=0; check(cudaEventElapsedTime(&ms,a,b));
        check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
        return ms/repeat;
    }
};
#endif

// 合成同一连续纹理的两帧，直接按解析逆变换采样，避免用待测插值器生成真值。
double texture_value(double x,double y) {
    double t=0;
    for(int k=1;k<=36;k++) {
        double a=k*2.3999632297, freq=0.18+0.65*((k*13)%37)/36.0;
        t+=std::cos(freq*(x*std::cos(a)+y*std::sin(a))+0.73*k*k);
    }
    return 0.46+0.022*t;
}
double displacement_error(Affine p,Affine q) {
    return std::hypot(double(p.u)-q.u,double(p.v)-q.v);
}
double gradient_error(Affine p,Affine q) {
    return std::max({std::abs(double(p.ux)-q.ux),std::abs(double(p.uy)-q.uy),
                     std::abs(double(p.vx)-q.vx),std::abs(double(p.vy)-q.vy)});
}
bool report(const char *name,const vector<Result> &v,const vector<Result> &baseline,
            const vector<Affine> &truth) {
    double e2=0,maxDiff=0,maxGradDiff=0;
    int ok=0;
    for(size_t i=0;i<v.size();i++) {
        if(v[i].status!=OK || baseline[i].status!=OK) continue;
        ++ok;
        double e=displacement_error(v[i].p,truth[i]);
        e2+=e*e;
        maxDiff=std::max(maxDiff,displacement_error(v[i].p,baseline[i].p));
        maxGradDiff=std::max(maxGradDiff,gradient_error(v[i].p,baseline[i].p));
    }
    double rms=std::sqrt(e2/std::max(1,ok));
    std::printf("%s  converged %d/%zu  vector RMSE %.7f px  max difference vs direct "
                "%.8f px  max gradient difference %.8g\n",name,ok,v.size(),rms,maxDiff,maxGradDiff);
    return size_t(ok)==v.size() && rms<0.03 && maxDiff<0.0005 && maxGradDiff<0.0001;
}
} // namespace dic

#ifndef DIC_NO_MAIN
int main() {
    using namespace dic;
    constexpr int w=384,h=288;
    constexpr double a=1.001,b=0.0018,c=-0.0013,d=0.9997,tu=2.35,tv=-1.72;
    vector<float> f(w*h),g(w*h),fx(w*h),fy(w*h);
    for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
        double X=x-w/2,Y=y-h/2,det=a*d-b*c;
        f[y*w+x]=float(texture_value(X,Y));
        double sx=(d*(X-tu)-b*(Y-tv))/det, sy=(a*(Y-tv)-c*(X-tu))/det;
        g[y*w+x]=float(0.86*texture_value(sx,sy)+0.09);
    }
    gradients(f.data(),w,h,fx.data(),fy.data());
    vector<Ref> refs;
    vector<Affine> truth,seed;
    for(int y=24;y<h-24;y+=8) for(int x=24;x<w-24;x+=8) {
        double X=x-w/2,Y=y-h/2;
        refs.push_back(prepare(f.data(),fx.data(),fy.data(),w,h,x,y));
        truth.push_back({float(tu+(a-1)*X+b*Y),float(a-1),float(b),
                         float(tv+c*X+(d-1)*Y),float(c),float(d-1)});
        seed.push_back({2,0,0,-2,0,0});
    }
    int n=int(refs.size());
    vector<Result> ref(n),merged(n);
    for(int i=0;i<n;i++) {
        ref[i]=cpu(f.data(),fx.data(),fy.data(),g.data(),w,h,refs[i],seed[i],true);
        merged[i]=cpu(f.data(),fx.data(),fy.data(),g.data(),w,h,refs[i],seed[i],false);
    }
    bool pass=report("CPU direct",ref,ref,truth);
    pass=report("CPU fused ",merged,ref,truth) && pass;
#ifdef __CUDACC__
    int count=0; auto code=cudaGetDeviceCount(&count);
    if(code==cudaSuccess && count>0) {
        Tracker dev(w,h,n,f.data(),fx.data(),fy.data(),refs.data());
        vector<Result> result(n);
        dev.frame(g.data(),seed.data(),result.data());
        pass=report("GPU fused ",result,ref,truth) && pass;
        float ms=dev.kernel_time_ms(50);
        std::printf("CUDA kernel only: %.4f ms/frame, %.0f POI/s\n",ms,1000.0*n/ms);
    } else {
        std::printf("CPU checks only. CUDA device count %d (%s).\n",count,cudaGetErrorString(code));
    }
#endif
    return pass?0:1;
}
#endif
