// Two-sided perspective-correct UV rasterizer. Pixel centers at integer coordinates.
#include <algorithm>
#include <cmath>
extern "C" void raster(int w,int h,int n,const float* vertices,const int* faces,
                       int t,const float* texture,float* out) {
    for(int k=0;k<n;k++){
        auto a=vertices+5*faces[3*k], b=vertices+5*faces[3*k+1], c=vertices+5*faces[3*k+2];
        if(std::min({a[2],b[2],c[2]})<=0) continue;
        float dx=b[0]-a[0],dy=b[1]-a[1],ex=c[0]-a[0],ey=c[1]-a[1],det=dx*ey-ex*dy;
        if(std::abs(det)<1e-8) continue;
        int x0=std::max(0,int(std::min({a[0],b[0],c[0]}))),x1=std::min(w-1,int(std::max({a[0],b[0],c[0]})));
        int y0=std::max(0,int(std::min({a[1],b[1],c[1]}))),y1=std::min(h-1,int(std::max({a[1],b[1],c[1]})));
        for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
            float u=((x-a[0])*ey-(y-a[1])*ex)/det,v=((y-a[1])*dx-(x-a[0])*dy)/det;
            if(u<0 || v<0 || u+v>1) continue;
            float r=(1-u-v)/a[2],s=u/b[2],q=v/c[2],z=r+s+q;
            auto pixel=out+4*(w*y+x);
            if(z<=pixel[3]) continue;
            int i=std::clamp(int((a[3]*r+b[3]*s+c[3]*q)*(t-1)/z+.5f),0,t-1);
            int j=std::clamp(int((a[4]*r+b[4]*s+c[4]*q)*(t-1)/z+.5f),0,t-1);
            std::copy_n(texture+3*(j*t+i),3,pixel);
            pixel[3]=z;
        }
    }
}
