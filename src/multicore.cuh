// OpenMP 双精度计时对照。每个线程独立处理一个子区，计算顺序与 GPU 的并行求和不同。
using std::vector;
inline void hostLine(const Pixel *src,Pixel *dst,int n,int stride) {
    constexpr double pole=-0.26794919243112270647;
    double left=0,right=0;
    for(int k=30;k>0;--k){
        left=pole*(left+src[k*stride]);
        right=pole*(right+src[(n-1-k)*stride]);
    }
    for(int j=0;j<n;++j){
        left=src[j*stride]+left;
        dst[j*stride]=Pixel(left);
        left*=pole;
    }
    for(int j=n-1;j>=0;--j){
        dst[j*stride]=Pixel(1.73205080756887729353*(dst[j*stride]+right));
        right=pole*(src[j*stride]+right);
    }
}
inline void cpuJac(Grad v,double x,double y,double *j) {
    j[0]=v.x;j[1]=x*v.x;j[2]=y*v.x;
    j[3]=v.y;j[4]=x*v.y;j[5]=y*v.y;
}
inline bool inverse6(const double H[6][6],double *dst) {
    double a[6][12]={};
    for(int i=0;i<6;++i){
        for(int j=0;j<6;++j)a[i][j]=H[i][j];
        a[i][6+i]=1;
    }
    for(int k=0;k<6;++k) {
        double v=a[k][k];
        if(!(v>1e-12*H[k][k]))return false;
        for(int j=k+1;j<12;++j)a[k][j]/=v;
        for(int i=0;i<6;++i)if(i!=k)
            for(int j=k+1;j<12;++j)a[i][j]-=a[i][k]*a[k][j];
    }
    for(int i=0;i<6;++i)for(int j=0;j<6;++j)dst[6*i+j]=a[i][6+j];
    return true;
}
struct HostEngine {
    Grid im;
    int n,pixels,mode,nthreads;
    vector<Pixel> f,tmp,g;
    vector<Grad> grad;
    vector<Ref<6>> refs;
    vector<Fit> result;
    vector<Local> field;
    vector<int> ids;
    vector<double> score;
    void prepareAt(int id) {
        Ref<6>& a=refs[id];
        double H[6][6]={},s=0;
        for(int k=0;k<N;k++)a.mu+=f[im.pixel(id,k)];
        a.mu/=N;
        for(int k=0;k<N;k++){
            int l=im.pixel(id,k);
            double fc=f[l]-a.mu;
            s+=fc*fc;
            double j[6];
            cpuJac(grad[l],(k%S-R)/double(R),(k/S-R)/double(R),j);
            for(int i=0;i<6;++i){
                a.sj[i]+=j[i];a.jf[i]+=fc*j[i];
                for(int q=0;q<6;++q)H[i][q]+=j[i]*j[q];
            }
        }
        if(!(s>1e-12) || !inverse6(H,a.inv))return;
        for(int i=0;i<6;i++)for(int j=0;j<6;j++)
            H[i][j]-=a.sj[i]*a.sj[j]/N+a.jf[i]*a.jf[j]/s;
        if(inverse6(H,a.projected))a.norm=sqrt(s);
    }
    HostEngine(Grid grid,int m,const Pixel *ref,double *stats,int threads):
        im(grid),n(im.nx*im.ny),pixels(im.w*im.h),mode(m),nthreads(threads),f(ref,ref+pixels),
        tmp(pixels),g(pixels),grad(pixels),refs(n),result(n),field(n),ids(n),score(n) {
        if(m==QUADRATIC || m==ITERATIVE)throw std::invalid_argument("CPU mode");
        const int w=im.w,h=im.h,nt=nthreads;
        (void)nt;
        auto start=Clock::now();
        #pragma omp parallel for num_threads(nt) schedule(static)
        for(int y=2;y<h-2;y++)for(int i=y*w+2;i<(y+1)*w-2;i++) {
            grad[i]={(f[i-2]-f[i+2]+8*(f[i+1]-f[i-1]))/12,
                     (f[i-2*w]-f[i+2*w]+8*(f[i+w]-f[i-w]))/12};
        }
        int count=n;
        #pragma omp parallel for num_threads(nt) schedule(static)
        for(int i=0;i<count;i++)prepareAt(i);
        stats[0]=duration(start);
        stats[1]=0;
    }
    Fit trackOne(int id,const double *seed) {
        Fit o={};o.u=seed[2*id];o.v=seed[2*id+1];
        const Ref<6>& r=refs[id];
        if(!r.norm){o.status=REF_FAIL;return o;}
        if(!isfinite(o.u+o.v)){o.status=OUTSIDE;return o;}
        double p[6]={o.u,0,0,o.v,0,0};
        int xx=im.x(id),yy=im.y(id);
        for(int it=1;it<=30;it++){
            double z[6]={},sum=0,ss=0,dot=0;
            o.steps=it;
            for(int y=-R;y<=R;y++) {
                double v=y/double(R);
                for(int x=-R;x<=R;x++){
                    int l=(yy+y)*im.w+xx+x;
                    double u=x/double(R);
                    double val=sample(g.data(),im,xx+x+(p[0]+p[1]*u+p[2]*v),
                                    yy+y+(p[3]+p[4]*u+p[5]*v))-r.mu;
                    double j[6];
                    cpuJac(grad[l],u,v,j);
                    for(int i=0;i<6;i++)z[i]+=val*j[i];
                    sum+=val;ss+=val*val;dot+=val*(f[l]-r.mu);
                }
            }
            ss-=sum*sum/N;
            // 目标子区接近常数时，串行求和的舍入误差会掩盖零方差。
            // 只在这种情况下按中心化后的灰度重算方差，判据保持不变。
            if(ss<N*1.e-12){
                double total=0;
                for(int y=-R;y<=R;++y)for(int x=-R;x<=R;++x){
                    double u=x/double(R),v=y/double(R);
                    double val=sample(g.data(),im,xx+x+(p[0]+p[1]*u+p[2]*v),
                                    yy+y+(p[3]+p[4]*u+p[5]*v))-r.mu-sum/N;
                    total+=val*val;
                }
                ss=total;
            }
            if(!(ss>1e-12)){o.status=isfinite(ss)?FLAT:OUTSIDE;return o;}
            o.gm=sum/N+r.mu;o.scale=r.norm/sqrt(ss);
            o.zncc=fmin(1.,fmax(-1.,dot/(r.norm*sqrt(ss))));
            double dp[6]={},norm2=0;
            for(int i=0;i<6;i++)z[i]=(z[i]-sum/N*r.sj[i])*o.scale-r.jf[i];
            for(int i=0;i<6;i++){
                for(int j=0;j<6;j++)dp[i]+=r.inv[i*6+j]*z[j];
                norm2+=dp[i]*dp[i];
            }
            if(norm2<1e-8){
                o.u=p[0];o.e=p[1]/R;o.uy=p[2]/R;
                o.v=p[3];o.vx=p[4]/R;o.vy=p[5]/R;
                o.out=o.gauge=o.e;o.mix=1;
                noiseScale(o,r,z);
                return o;
            }
            if(!compose<3>(p,dp)){o.status=SINGULAR;return o;}
        }
        o.status=LIMIT;return o;
    }
    void correctAt(int id) {
        Fit &o=result[id];
        if(o.status!=OK)return;
        double mat[22][23]={},low[2],high[2];
        const Ref<6> &r=refs[id];
        for(int k=0;k<N;++k) {
            int x=k%S-R,y=k/S-R,l=im.pixel(id,k);
            double u=o.u+x*o.e+y*o.uy,v=o.v+x*o.vx+y*o.vy;
            double val=sample(g.data(),im,im.x(id)+x+u,im.y(id)+y+v);
            double b[10],z[23];basis<10>(x/double(R),y/double(R),b);
            z[0]=1;z[1]=f[l]-r.mu;z[22]=o.scale*(val-o.gm)-z[1];
            for(int j=0;j<10;++j) {
                int pos=j<3?j+2:j<6?j+5:j+8;
                z[pos]=b[j]*grad[l].x;z[pos+(j<6?3:4)]=b[j]*grad[l].y;
            }
            for(int i=0;i<22;i++)for(int j=i;j<23;j++)mat[i][j]+=z[i]*z[j];
        }
        double diag[22];
        for(int i=0;i<22;++i)diag[i]=mat[i][i];
        for(int k=0;k<22;k++){
            double pivot=mat[k][k];
            if(!(pivot>1e-12*diag[k])){o.status=CUBIC_FAIL;o.selected=1;return;}
            for(int j=k;j<23;j++)mat[k][j]/=sqrt(pivot);
            for(int i=k+1;i<22;++i)for(int j=i;j<23;++j)mat[i][j]-=mat[k][i]*mat[k][j];
            if(k==7)slopes(mat,8,low);
        }
        slopes(mat,22,high);
        updateSlope(o,((1+o.e)*(low[0]-high[0])+o.uy*(low[1]-high[1]))/R,mode==RESIDUAL);
    }
    void run(const Pixel *img,const double *initial,double *dst,double *ms,
             double theta,double tau,double mincc,int cap) {
        const int w=im.w,h=im.h,nt=nthreads,count=n;
        (void)nt;
        auto start=Clock::now();
        #pragma omp parallel for num_threads(nt) schedule(static)
        for(int y=0;y<h;y++)hostLine(img+y*w,tmp.data()+y*w,w,1);
        #pragma omp parallel for num_threads(nt) schedule(static)
        for(int x=0;x<w;x++)hostLine(tmp.data()+x,g.data()+x,h,w);
        ms[0]=0;ms[1]=duration(start);
        auto t=Clock::now();
        #pragma omp parallel for num_threads(nt) schedule(dynamic,16)
        for(int i=0;i<count;i++)result[i]=trackOne(i,initial);
        ms[2]=duration(t);t=Clock::now();
        int size=0;
        if(mode==SELECTED || mode==FIELD || mode==DENSE){
            #pragma omp parallel for num_threads(nt) schedule(static)
            for(int i=0;i<count;i++)field[i]=localAt(im,result.data(),i,mincc);
            #pragma omp parallel for num_threads(nt) schedule(static)
            for(int i=0;i<count;i++)score[i]=assessPoint(im,result.data(),field.data(),i,theta,tau);
            if(mode==SELECTED){
                for(int i=0;i<count;i++)if(score[i]>0)ids[size++]=i;
                std::stable_sort(ids.begin(),ids.begin()+size,[&](int i,int j){return score[i]>score[j];});
                size=std::min(size,cap);
            }
        }
        if(mode==RESIDUAL || mode==DENSE)size=count;
        ms[3]=duration(t);t=Clock::now();
        if(size>0){
            #pragma omp parallel for num_threads(nt) schedule(dynamic,8)
            for(int i=0;i<size;i++)correctAt(mode==SELECTED?ids[i]:i);
        }
        ms[4]=duration(t);ms[6]=duration(start);t=Clock::now();
        std::memcpy(dst,result.data(),sizeof(Fit)*n);
        ms[5]=duration(t);ms[7]=duration(start);
    }
};
