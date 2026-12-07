#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr int count=5;
constexpr float half_x=.72f, half_y=.53f, dt=.08f;
struct Vec {
    float x, y;
    Vec operator+(Vec a) const { return {x+a.x,y+a.y}; }
    Vec operator-(Vec a) const { return {x-a.x,y-a.y}; }
    Vec operator*(float d) const { return {x*d,y*d}; }
};
float dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y; }
float cross(Vec a, Vec b) { return a.x*b.y-a.y*b.x; }
Vec turn(Vec a) { return {-a.y,a.x}; }
float norm(Vec a) { return std::sqrt(dot(a,a)); }
float clamp(float v,float lo,float hi) { return std::max(lo,std::min(v,hi)); }
struct Body { Vec p,v; float a,w,r,span,im,ii,damp,angular,e,mu; };

struct Contact { float depth; Vec n, a, b; };
Contact contact(const Body& a,const Body& b) {
    Contact best={0,{1,0},{0,0},{0,0}};
    const Vec da={std::cos(a.a)*a.span,std::sin(a.a)*a.span};
    const Vec db={std::cos(b.a)*b.span,std::sin(b.a)*b.span};
    for(int i=a.span>0 ? -1 : 0;i<=(a.span>0 ? 1 : 0);++i) {
        for(int j=b.span>0 ? -1 : 0;j<=(b.span>0 ? 1 : 0);++j) {
            const Vec fa=da*float(i), fb=db*float(j);
            const Vec d=(b.p+fb)-(a.p+fa);
            const float length=norm(d), penetration=a.r+b.r-length;
            if(penetration<=best.depth) continue;
            const Vec n=length>1.e-7f ? d*(1/length) : Vec{1,0};
            best={penetration,n,fa+n*(a.r-.5f*penetration),fb-n*(b.r-.5f*penetration)};
        }
    }
    return best;
}
void impulse(Body& a,Body& b,Contact c) {
    const float inv=a.im+b.im;
    if(inv<=0 || c.depth<=0) return;
    const Vec normal=c.n, tangent=turn(normal);
    auto relative=[&](){return (b.v+turn(c.b)*b.w)-(a.v+turn(c.a)*a.w);};
    auto push=[&](Vec j) {
        a.v=a.v-j*a.im; b.v=b.v+j*b.im;
        a.w-=cross(c.a,j)*a.ii; b.w+=cross(c.b,j)*b.ii;
    };
    const float va=cross(c.a,normal), vb=cross(c.b,normal);
    const float approaching=dot(relative(),normal);
    const float bounce=approaching<-.13f ? std::min(a.e,b.e) : 0;
    const float jn=std::max(0.f,-(1+bounce)*approaching/(inv+a.ii*va*va+b.ii*vb*vb));
    push(normal*jn);
    const float ta=cross(c.a,tangent), tb=cross(c.b,tangent);
    const float lim=std::sqrt(a.mu*b.mu)*jn;
    const float friction=clamp(-dot(relative(),tangent)/(inv+a.ii*ta*ta+b.ii*tb*tb),-lim,lim);
    push(tangent*friction);
    const float correction=.76f*std::max(0.f,c.depth-.00035f)/inv;
    a.p=a.p-normal*(correction*a.im); b.p=b.p+normal*(correction*b.im);
}
}

extern "C" void v52_step(int batch,const float* state,const float* geom,const float* hidden,
                         const float* action,const float* disturbance,float* out,uint8_t* hits,
                         int approximate) {
    const int sub=approximate ? 1 : 5;
    const float h=dt/sub;
    for(int ix=0;ix<batch;++ix) {
        Body body[count];
        for(int j=0;j<count;++j) {
            const float* x=state+(ix*count+j)*6;
            const float* g=geom+(ix*count+j)*2;
            const float* k=hidden+(ix*count+j)*6;
            const float span=approximate ? 0.f : g[1];
            const float r=approximate ? g[0]+.32f*g[1] : g[0];
            const float inv=j==4 ? 0.f : (j==0 ? .23f : (approximate ? .88f : k[0]));
            const float ii=(j==0 || j==4) ? 0.f : inv/(.5f*r*r+.60f*span*span);
            body[j]={{x[0],x[1]},{x[2],x[3]},x[4],x[5],r,span,inv,ii,
                     approximate ? 4.1f : k[1],approximate ? 5.f : k[2],
                     approximate ? .06f : k[3],approximate ? .42f : k[4]};
        }
        uint8_t* record=hits+ix*10;
        std::fill(record,record+10,0);
        for(int iter=0;iter<sub;++iter) {
            Vec command={action[2*ix],action[2*ix+1]};
            command=command*(.72f/std::max(1.f,norm(command)));
            Body& robot=body[0];
            robot.v=robot.v+(command-robot.v)*(1-std::exp(-h*28.0f));
            for(int j=1;j<4;++j) {
                Body& a=body[j];
                const float* k=hidden+(ix*count+j)*6;
                const float* kick=disturbance+(ix*count+j)*2;
                const float resistance=approximate ? 0.f : k[5]*std::max(0.f,1.f-std::abs(a.p.x+.12f)/.24f);
                a.v=a.v*std::exp(-h*(a.damp+resistance))+Vec{kick[0],kick[1]}*h;
                a.w*=std::exp(-h*a.angular);
            }
            for(int j=0;j<4;++j) {
                Body& a=body[j]; a.p=a.p+a.v*h; a.a+=a.w*h;
            }
            int pair=0;
            for(int i=0;i<count;++i) {
                for(int j=i+1;j<count;++j) {
                    const Contact c=contact(body[i],body[j]);
                    if(c.depth>0) { record[pair]=1; impulse(body[i],body[j],c); }
                    ++pair;
                }
            }
            for(int j=0;j<4;++j) {
                Body& a=body[j];
                const Vec span={a.span*std::cos(a.a),a.span*std::sin(a.a)};
                const float ext_x=a.r+std::abs(span.x), ext_y=a.r+std::abs(span.y);
                if(std::abs(a.p.x)>half_x-ext_x) {
                    a.p.x=std::copysign(half_x-ext_x,a.p.x);
                    if(a.p.x*a.v.x>0) a.v.x*=-a.e;
                    a.v.y*=.87f; a.w*=.77f;
                }
                if(std::abs(a.p.y)>half_y-ext_y) {
                    a.p.y=std::copysign(half_y-ext_y,a.p.y);
                    if(a.p.y*a.v.y>0) a.v.y*=-a.e;
                    a.v.x*=.87f; a.w*=.77f;
                }
            }
        }
        for(int j=0;j<count;++j) {
            const Body& a=body[j];
            float* x=out+(ix*count+j)*6;
            x[0]=a.p.x; x[1]=a.p.y; x[2]=a.v.x; x[3]=a.v.y;
            x[4]=std::remainder(a.a,6.2831853f); x[5]=a.w;
        }
    }
}
