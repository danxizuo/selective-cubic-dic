#include <algorithm>
#include <cmath>
#include <omp.h>

// 分块转置和灰度变换合在一起，避免在主存中创建一张大的中间图。
template<class T> void convert(const unsigned char *im,int h,int w,bool transpose,T *dest,int nth){
    constexpr int tile=32;
    if(transpose){
        #pragma omp parallel for num_threads(nth) schedule(static)
        for(int j=0;j<w;j+=tile) {
            for(int i=0;i<h;i+=tile) {
                for(int x=j;x<std::min(j+tile,w);++x){
                    for(int y=i;y<std::min(i+tile,h);++y)dest[x*h+y]=T(im[y*w+x]/255.0);
                }
            }
        }
    } else {
        #pragma omp parallel for num_threads(nth) schedule(static)
        for(int i=0;i<h*w;++i)dest[i]=T(im[i]/255.0);
    }
}
#define API extern "C" __declspec(dllexport)
API void convert_image(const unsigned char *im,int h,int w,int transpose,void *dst,int fp32,int nth){
    if(fp32)convert(im,h,w,transpose!=0,static_cast<float*>(dst),nth);
    else convert(im,h,w,transpose!=0,static_cast<double*>(dst),nth);
}

// 以原图行方向为主轴。每个中心行只搜索一次，所有列复用同一初值。
API void guess_rows(const unsigned char *f,const unsigned char *g,int width,int row0,int col0,
                    int rows,int cols,int h,double *results,int nth){
    int last=col0+h*(cols-1);
    const double size=21*((last-col0)/4+1);
    #pragma omp parallel for num_threads(nth) schedule(static)
    for(int j=0;j<rows;++j){
        int center=row0+h*j;
        double best=-2;int shift=0;
        for(int d=-14;d<=14;++d){
            double s=0,t=0,ss=0,tt=0,st=0;
            for(int y=center-10;y<=center+10;++y){
                for(int x=col0;x<=last;x+=4) {
                    double a=f[y*width+x],b=g[(y+d)*width+x];
                    s+=a;t+=b;ss+=a*a;tt+=b*b;st+=a*b;
                }
            }
            double den=(size*ss-s*s)*(size*tt-t*t);
            double cc=den>0?(size*st-s*t)/std::sqrt(den):-2;
            if(cc>best){best=cc;shift=d;}
        }
        for(int i=0;i<cols;i++){results[2*(i*rows+j)]=shift;results[2*(i*rows+j)+1]=0;}
    }
}
