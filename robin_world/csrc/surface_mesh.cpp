// Rasterize the source depth image as a textured mesh in a calibrated target camera.
// Reject depth jumps rather than stretching a foreground surface into uncovered space.
#include <algorithm>
#include <cmath>
#include <vector>
struct Vertex { float x,y,z,d; };
static void raster_impl(int w,int h,const unsigned char* rgb,const float* depth,const double* K,const double* pose,unsigned char* out,unsigned char* seen,float* depths) {
    const int n=w*h;
    std::vector<Vertex> v(n);
    std::vector<float> zbuf(n,0.f);
    for(int i=0;i<n;i++){
        double z=depth[i], x=((i%w)-K[2])*z/K[0]-pose[3], y=((i/w)-K[5])*z/K[4]-pose[7];
        double dz=z-pose[11];
        double a=pose[0]*x+pose[4]*y+pose[8]*dz, b=pose[1]*x+pose[5]*y+pose[9]*dz;
        double c=pose[2]*x+pose[6]*y+pose[10]*dz;
        auto &t=v[i];t.d=z;t.z=c>.05?1./c:0;
        t.x=K[0]*a*t.z+K[2];t.y=K[4]*b*t.z+K[5];
    }
    auto tri=[&](int ia,int ib,int ic){
        auto a=v[ia],b=v[ib],c=v[ic];
        float lo=std::min({a.d,b.d,c.d}),hi=std::max({a.d,b.d,c.d});
        if (lo<=0 || hi-lo>std::max(.085f,.028f*lo) || std::min({a.z,b.z,c.z})<=0) return;
        float ex=b.x-a.x,ey=b.y-a.y,fx=c.x-a.x,fy=c.y-a.y;
        float det=ex*fy-ey*fx;
        if(det<=.005f) return;
        int l=std::max(0,(int)std::ceil(std::min({a.x,b.x,c.x}))),r=std::min(w-1,(int)std::floor(std::max({a.x,b.x,c.x})));
        int t=std::max(0,(int)std::ceil(std::min({a.y,b.y,c.y}))),bt=std::min(h-1,(int)std::floor(std::max({a.y,b.y,c.y})));
        for(int y=t;y<=bt;y++) for(int x=l;x<=r;x++){
            float dx=x-a.x,dy=y-a.y,u=(dx*fy-dy*fx)/det,vv=(dy*ex-dx*ey)/det,s=1-u-vv;
            if(std::min({u,vv,s})<-.0001f) continue;
            s*=a.z;u*=b.z;vv*=c.z;
            int i=y*w+x;float iz=s+u+vv;
            if(iz<=zbuf[i]) continue;
            zbuf[i]=iz;seen[i]=1;
            for(int k=0;k<3;k++) out[3*i+k]=std::clamp((int)std::lround((s*rgb[ia*3+k]+u*rgb[ib*3+k]+vv*rgb[ic*3+k])/iz),0,255);
        }
    };
    for(int y=0;y<h-1;y++)for(int x=0;x<w-1;x++){int i=y*w+x;tri(i,i+1,i+w);tri(i+1,i+w+1,i+w);}
    if(depths) for(int i=0;i<n;i++) depths[i]=zbuf[i]>0 ? 1.f/zbuf[i] : 0.f;
}
extern "C" void raster(int w,int h,const unsigned char* rgb,const float* depth,const double* K,const double* pose,unsigned char* out,unsigned char* seen) {
    raster_impl(w,h,rgb,depth,K,pose,out,seen,nullptr);
}
extern "C" void raster_depth(int w,int h,const unsigned char* rgb,const float* depth,const double* K,const double* pose,unsigned char* out,unsigned char* seen,float* depths) {
    raster_impl(w,h,rgb,depth,K,pose,out,seen,depths);
}
