#include "ominix/fp8_gemv.h"
#include "sm120_fp8_block_gemv.h"
#include <cuda_runtime.h>
namespace{
ominix_gemv_status fail(ominix_gemv_error*e,int32_t s,cudaError_t c=cudaSuccess,int32_t i=-1){
if(e)*e={s,static_cast<int32_t>(c),i,0};
return s;
}
ominix_gemv_status vhost(const ominix_gemv_plan*p,const ominix_gemv_bindings*b,ominix_gemv_error*e){
return ominix_gemv_validate_bindings(p,b,e);
}
ominix_gemv_status vhost(const ominix_gemv_quant_plan*p,const ominix_gemv_bindings*b,ominix_gemv_error*e){
return ominix_gemv_validate_quant_bindings(p,b,e);
}
template<class Plan>
ominix_gemv_status check_cuda(const Plan*p,const ominix_gemv_bindings*b,cudaStream_t st,ominix_gemv_error*er){
auto s=vhost(p,b,er);
if(s!=OMINIX_GEMV_OK)return s;
int dev=-1,maj=0,min=0;unsigned fl=0;
auto e=cudaGetDevice(&dev);
if(e!=cudaSuccess)return fail(er,OMINIX_GEMV_CUDA_ERROR,e);
if(dev!=p->desc.device_ordinal)return fail(er,OMINIX_GEMV_DEVICE_MISMATCH);
if((e=cudaDeviceGetAttribute(&maj,cudaDevAttrComputeCapabilityMajor,dev))!=cudaSuccess)return fail(er,OMINIX_GEMV_CUDA_ERROR,e);
if((e=cudaDeviceGetAttribute(&min,cudaDevAttrComputeCapabilityMinor,dev))!=cudaSuccess)return fail(er,OMINIX_GEMV_CUDA_ERROR,e);
if(maj!=12||min!=0)return fail(er,OMINIX_GEMV_UNSUPPORTED_DEVICE);
if((e=cudaStreamGetFlags(st,&fl))!=cudaSuccess)return fail(er,OMINIX_GEMV_CUDA_ERROR,e);
for(uint32_t i=0;i<OMINIX_GEMV_BUFFER_COUNT;++i){
if(!p->required_bytes[i])continue;
cudaPointerAttributes at{};
if((e=cudaPointerGetAttributes(&at,b->buffers[i].data))!=cudaSuccess)
return fail(er,OMINIX_GEMV_CUDA_ERROR,e,int32_t(i));
if(at.type!=cudaMemoryTypeDevice||at.device!=dev)
return fail(er,OMINIX_GEMV_DEVICE_MISMATCH,cudaSuccess,int32_t(i));
}
return OMINIX_GEMV_OK;
}
}
extern "C" ominix_gemv_status ominix_gemv_initialize_counters(
const ominix_gemv_plan*p,const ominix_gemv_bindings*b,void*rs,ominix_gemv_error*er){
const auto st=reinterpret_cast<cudaStream_t>(rs);
auto s=check_cuda(p,b,st,er);
if(s!=OMINIX_GEMV_OK)return s;
cudaStreamCaptureStatus cap;
auto e=cudaStreamIsCapturing(st,&cap);
if(e!=cudaSuccess)return fail(er,OMINIX_GEMV_CUDA_ERROR,e);
if(cap!=cudaStreamCaptureStatusNone)return fail(er,OMINIX_GEMV_CAPTURE_FORBIDDEN);
if(p->required_bytes[OMINIX_GEMV_COUNTERS]){
e=cudaMemsetAsync(b->buffers[OMINIX_GEMV_COUNTERS].data,0,p->required_bytes[OMINIX_GEMV_COUNTERS],st);
if(e!=cudaSuccess)return fail(er,OMINIX_GEMV_CUDA_ERROR,e);
}
return fail(er,OMINIX_GEMV_OK);
}
extern "C" ominix_gemv_status ominix_gemv_quantize(
const ominix_gemv_quant_plan*p,const ominix_gemv_bindings*b,void*rs,ominix_gemv_error*er){
const auto st=reinterpret_cast<cudaStream_t>(rs);
auto s=check_cuda(p,b,st,er);
if(s!=OMINIX_GEMV_OK)return s;
const auto&d=p->desc;const auto*bf=b->buffers;
const auto e=sm120gemv::launch_quant(
static_cast<const __nv_bfloat16*>(bf[OMINIX_GEMV_X].data),(long long)d.input_row_stride,(int)d.m,(int)d.k,
static_cast<uint8_t*>(bf[OMINIX_GEMV_OUTPUT].data),(long long)d.output_row_stride,
static_cast<float*>(bf[OMINIX_GEMV_INPUT_SCALE].data),d.pdl!=0,st);
return fail(er,e==cudaSuccess?OMINIX_GEMV_OK:OMINIX_GEMV_CUDA_ERROR,e);
}
extern "C" ominix_gemv_status ominix_gemv_launch(
const ominix_gemv_plan*pl,const ominix_gemv_bindings*bi,void*rs,ominix_gemv_error*er){
const auto st=reinterpret_cast<cudaStream_t>(rs);
auto s=check_cuda(pl,bi,st,er);
if(s!=OMINIX_GEMV_OK)return s;
const auto&d=pl->desc;const auto*bf=bi->buffers;
sm120gemv::Config c{};
c.mt=(int)d.mt;c.rt=(int)d.rt;c.kw=(int)d.kw;c.gridk=(int)d.grid_k;c.gridn=(int)pl->grid_n;
c.act=d.activation==OMINIX_GEMV_SWIGLU;c.f8=d.input_type==OMINIX_GEMV_FP8_INPUT;
c.fold=d.scale_mode==OMINIX_GEMV_FOLDED_SCALES;c.lb=(int)d.load_bytes;
sm120gemv::Params p{};
p.M=(int)d.m;p.N=(int)d.n;p.K=(int)d.k;
p.n_out=(int)pl->output_columns_per_group;p.act_inter=c.act?p.n_out:0;p.swiglu_limit=d.swiglu_limit;
if(c.f8){
p.xq=static_cast<const uint8_t*>(bf[OMINIX_GEMV_X].data);
p.ldxq=(long long)d.input_row_stride;p.xq_gstride=(long long)d.k;
p.sx=static_cast<const float*>(bf[OMINIX_GEMV_INPUT_SCALE].data);p.sx_gstride=(long long)((d.k/32)*d.m);
}else{
p.x=static_cast<const __nv_bfloat16*>(bf[OMINIX_GEMV_X].data);
p.ldx=(long long)d.input_row_stride;p.x_gstride=(long long)d.k;
}
p.w=static_cast<const uint8_t*>(bf[OMINIX_GEMV_WEIGHT].data);p.w_gstride=(long long)(d.n*d.k);
p.s=static_cast<const float*>(bf[OMINIX_GEMV_WEIGHT_SCALE].data);
p.s_gstride=(long long)(((d.n+31)/32)*(d.k/32));p.s_ld=(int)(d.k/32);
p.out=static_cast<__nv_bfloat16*>(bf[OMINIX_GEMV_OUTPUT].data);
p.ldo=(long long)d.output_row_stride;p.o_gstride=(long long)pl->output_columns_per_group;
p.ws=static_cast<float*>(bf[OMINIX_GEMV_PARTIALS].data);
p.counters=static_cast<unsigned int*>(bf[OMINIX_GEMV_COUNTERS].data);
const auto e=sm120gemv::launch(p,c,(int)d.groups,d.pdl!=0,st);
return fail(er,e==cudaSuccess?OMINIX_GEMV_OK:OMINIX_GEMV_CUDA_ERROR,e);
}
