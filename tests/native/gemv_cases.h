#pragma once
#include "ominix/fp8_gemv.h"
#include <vector>
#include <cmath>
namespace gemv_cases{
inline float input_value(size_t row,size_t column,size_t k,int seed,int epoch){
const int v=int((row*19+column*17+seed*13+epoch*7)%37)-18;
const int exponent=int((row+2*((column%k)/32)+3*(column/k))%7)-3;
return std::ldexp(float(v)/16.0f*(1.0f+(epoch%3)*0.25f),exponent);
}
inline ominix_gemv_desc desc(int m,int n,int k,int groups,bool fp8,bool fold,bool swiglu,
int kw=8,int split=3,int rt=2,int lb=8){
ominix_gemv_desc d{};d.abi_version=1;d.struct_size=sizeof(d);
d.m=m;d.n=n;d.k=k;d.groups=groups;
d.input_row_stride=groups*k+8;d.output_row_stride=groups*(swiglu?n/2:n)+3;
d.mt=m<=8?1:m<=16?2:m<=32?4:m<=48?6:8;
d.rt=rt;d.kw=kw;d.grid_k=split;d.load_bytes=lb;
d.input_type=fp8;d.scale_mode=fold;d.activation=swiglu;
d.swiglu_limit=swiglu?1.25f:0.0f;
return d;
}
inline std::vector<ominix_gemv_desc>eager(){
return{
desc(1,16,32,1,false,false,false,1,1),
desc(3,48,2080,2,false,false,false,4,3),
desc(8,64,8320,1,false,true,false,8,4,1,32),
desc(9,80,1600,1,false,true,false,4,2,1,16),
desc(64,32,128,1,false,false,false,2,2),
desc(5,96,128,1,false,false,true,8,4),
desc(7,128,128,2,false,true,true,8,2,4),
desc(5,48,2080,2,true,false,false,4,3),
desc(3,96,128,1,true,false,true,8,4),
desc(17,64,128,1,true,false,false,4,2)};
}
inline ominix_gemv_desc graph_bf16(){return desc(3,48,3136,1,false,true,false,4,3,1,16);}
inline ominix_gemv_desc graph_fp8(){return desc(3,48,2080,1,true,false,false,4,3);}
}
