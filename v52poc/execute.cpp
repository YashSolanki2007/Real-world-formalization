#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
struct Scalar { double value, dx, dy; bool known; };
Scalar make(double v=0.,bool known=true) { return {v,0.,0.,known}; }
Scalar op2(int op, Scalar a, Scalar b, Scalar c) {
    if(op==40) return a.known ? (a.value!=0 ? b : c) : make(0,false);
    if(op==37 && ((a.known && !a.value)||(b.known && !b.value))) return make(0);
    if(op==38 && ((a.known && a.value)||(b.known && b.value))) return make(1);
    if(!a.known || !b.known) return make(0,false);
    switch(op) {
        case 13: return {a.value+b.value,a.dx+b.dx,a.dy+b.dy,true};
        case 14: return {a.value-b.value,a.dx-b.dx,a.dy-b.dy,true};
        case 15: return {a.value*b.value,a.dx*b.value+a.value*b.dx,a.dy*b.value+a.value*b.dy,true};
        case 16: return b.value==0. ? make(0,false) : Scalar{a.value/b.value,
                          (a.dx-a.value/b.value*b.dx)/b.value,(a.dy-a.value/b.value*b.dy)/b.value,true};
        case 28: return a.value<=b.value ? a : b;
        case 29: return a.value>=b.value ? a : b;
        case 30: return !c.known || c.value<b.value ? make(0,false) : a.value<b.value ? b : a.value>c.value ? c : a;
        case 31: return make(a.value>b.value);
        case 32: return make(a.value>=b.value);
        case 33: return make(a.value<b.value);
        case 34: return make(a.value<=b.value);
        case 35: return make(a.value==b.value);
        case 36: return make(a.value!=b.value);
        case 37: return make(a.value && b.value);
        case 38: return make(a.value || b.value);
        default: return make(0,false);
    }
}
Scalar unary(int op,Scalar a) {
    if(!a.known) return a;
    double value=a.value,d=1.;
    switch(op) {
        case 17: value=-value; d=-1; break;
        case 18: break;
        case 19: d=(value>0)-(value<0); value=std::abs(value); break;
        case 20: value=(value>0)-(value<0); d=0.; break;
        case 21: d=2*value; value*=value; break;
        case 22: if(value<0) return make(0,false); value=std::sqrt(value); d=value>1e-12 ? .5/value : 0; break;
        case 23: d=std::cos(value); value=std::sin(value); break;
        case 24: d=-std::sin(value); value=std::cos(value); break;
        case 39: return make(!value);
    }
    return {value,a.dx*d,a.dy*d,true};
}
}

extern "C" void execute_batch(int batch,int width,const int32_t* code,const float* literals,
                              const float* state,const float* tick,float* output) {
    for(int i=0;i<batch;++i) {
        Scalar a[84][2]{};
        const float* x=state+i*4;
        for(int n=1;n<width;++n) {
            const size_t flat=size_t(i)*width+n;
            const int32_t* row=code+flat*9;
            const int op=row[0], typ=row[1], left=row[4], right=row[5], third=row[6];
            if(!op) continue;
            float* out=output+flat*14;
            const auto type=[&](int node){return code[(size_t(i)*width+node)*9+1];};
            const int dims=typ==1 ? 2 : 1;
            for(int j=0;j<dims;++j) {
                Scalar p=a[left][type(left)==1 ? j:0],q=a[right][type(right)==1 ? j:0],
                       r=a[third][type(third)==1 ? j:0];
                Scalar v=make(0,false);
                switch(op) {
                    case 1: v=make(literals[flat]); break;
                    case 3: v=make(x[j]); break;
                    case 4: v={x[j+2],double(j==0),double(j==1),true}; break;
                    case 5: v=make(tick[i]); break;
                    case 11: case 12: v=a[left][op-11]; break;
                    case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 24: case 39:
                        v=unary(op,p); break;
                    case 25: {
                        Scalar s=a[left][0],t=a[left][1];
                        v=unary(22,op2(13,unary(21,s),unary(21,t),make()));
                        break;
                    }
                    case 26: v=j==0 ? a[left][0] : a[right][0]; break;
                    default: break;
                }
                if(op==27)
                    v=op2(13,op2(15,a[left][0],a[right][0],make()),op2(15,a[left][1],a[right][1],make()),make());
                else if((op>=13 && op<=16)||(op>=28 && op<=38)||op==40)
                    v=op2(op,op==40 ? a[left][0] : p,q,r);
                if((op>=7 && op<=10) || (op>=41 && op<=45) || (op>=47 && op<=49)) v=p;
                if(!std::isfinite(v.value) || !std::isfinite(v.dx) || !std::isfinite(v.dy)) v=make(0,false);
                a[n][j]=v;
                out[j]=v.known ? v.value : 0;
                out[2+j]=v.known;
                out[4+j*2]=v.known ? v.dx : 0;
                out[5+j*2]=v.known ? v.dy : 0;
            }
            if(op==41 || op==42) {
                const Scalar actual=a[n][0], target=a[right][0];
                const Scalar tolerance=third ? a[third][0] : make(.13);
                out[8]=target.known ? target.value : 0;
                out[12]=tolerance.known ? tolerance.value : 0;
                out[13]=actual.known && target.known && tolerance.known;
                if(out[13]) {
                    const double delta=target.value-actual.value;
                    out[9]=delta;
                    out[10]=std::max(0.,std::abs(delta)-tolerance.value);
                    out[11]=out[10]<=1e-6;
                }
            }
        }
    }
}
