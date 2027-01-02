#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace gemv_reference{
inline float bf16(uint16_t v){uint32_t b=uint32_t(v)<<16;float f;std::memcpy(&f,&b,4);return f;}
inline uint16_t to_bf16(float f){
uint32_t b;std::memcpy(&b,&f,4);
if((b&0x7f800000u)==0x7f800000u&&(b&0x007fffffu))return uint16_t((b>>16)|0x40u);
return uint16_t((b+0x7fffu+((b>>16)&1u))>>16);
}
inline double fp8(uint8_t b){
const unsigned e=(b>>3)&15,m=b&7;
if(e==15&&m==7)return NAN;
const double v=e?std::ldexp(1.0+m/8.0,int(e)-7):std::ldexp(double(m),-9);
return(b&128)?-v:v;
}
inline uint8_t to_fp8(float x){
if(!std::isfinite(x))throw std::runtime_error("nonfinite quant");
const double a=std::min(448.0,std::abs(double(x)));
unsigned best=0;double dist=a;
for(unsigned c=1;c<=126;++c){
const double d=std::abs(fp8(uint8_t(c))-a);
if(d<dist||(d==dist&&!(c&1))){best=c;dist=d;}
}
return uint8_t(best|(std::signbit(x)?128:0));
}
inline void quantize(const std::vector<uint16_t>&x,int m,int k,int ldx,int ldq,
std::vector<uint8_t>&q,std::vector<float>&scales){
q.assign(size_t(m-1)*ldq+k,0xa5);scales.resize(size_t(k/32)*m);
for(int r=0;r<m;++r)for(int g=0;g<k/32;++g){
float amax=0;
for(int j=0;j<32;++j){
const float v=bf16(x[size_t(r)*ldx+g*32+j]);
if(!std::isfinite(v))throw std::runtime_error("nonfinite bf16");
amax=std::max(amax,std::abs(v));
}
const float s=amax>0?amax/448.0f:1.0f,inv=1.0f/s;
if(!(s>0)||!std::isfinite(inv))throw std::runtime_error("bad quant scale");
scales[size_t(g)*m+r]=s;
for(int j=0;j<32;++j)q[size_t(r)*ldq+g*32+j]=to_fp8(bf16(x[size_t(r)*ldx+g*32+j])*inv);
}
}
inline void self_test(){
if(bf16(0x3f80)!=1.0f||bf16(0xbf00)!=-0.5f||
to_bf16(1.00390625f)!=0x3f80||to_bf16(1.01171875f)!=0x3f82||
fp8(1)!=std::ldexp(1.0,-9)||fp8(0x38)!=1||fp8(0x7e)!=448||
fp8(0xfe)!=-448||!std::isnan(fp8(0x7f))||
to_fp8(1.0625f)!=0x38||to_fp8(1.1875f)!=0x3a||to_fp8(1000)!=0x7e)
throw std::runtime_error("oracle self_test");
for(unsigned c=0;c<=126;++c)
if(to_fp8(float(fp8(uint8_t(c))))!=c)throw std::runtime_error("e4m3 roundtrip");
std::vector<uint16_t>x(32,0);std::vector<uint8_t>q;std::vector<float>s;
quantize(x,1,32,32,32,q,s);
if(s[0]!=1||q!=std::vector<uint8_t>(32,0))throw std::runtime_error("zero block");
x[0]=to_bf16(std::ldexp(1.0f,-126));
bool rej=false;
try{quantize(x,1,32,32,32,q,s);}catch(const std::runtime_error&){rej=true;}
if(!rej)throw std::runtime_error("unsafe reciprocal");
}
}
