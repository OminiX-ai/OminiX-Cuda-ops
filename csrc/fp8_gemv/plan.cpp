#include "ominix/fp8_gemv.h"
#include <cmath>
#include <cstdint>
#include <limits>
static_assert(sizeof(void*)==8,"");static_assert(sizeof(ominix_gemv_desc)==112,"");static_assert(sizeof(ominix_gemv_plan)==256,"");
static_assert(sizeof(ominix_gemv_buffer)==24,"");static_assert(sizeof(ominix_gemv_bindings)==176,"");
static_assert(sizeof(ominix_gemv_quant_desc)==56,"");static_assert(sizeof(ominix_gemv_quant_plan)==184,"");
static_assert(offsetof(ominix_gemv_desc,m)==32,"");static_assert(offsetof(ominix_gemv_desc,mt)==80,"");
static_assert(offsetof(ominix_gemv_plan,required_bytes)==144,"");
namespace {
ominix_gemv_status fin(ominix_gemv_error* e,int32_t s,int32_t i=-1){if(e)*e={s,0,i,0};return s;}
constexpr uint64_t KM=static_cast<uint64_t>(INT64_MAX);
bool mul(uint64_t a,uint64_t b,uint64_t& o){if(a&&b>KM/a)return false;o=a*b;return true;}
bool add(uint64_t a,uint64_t b,uint64_t& o){if(a>KM||b>KM-a)return false;o=a+b;return true;}
bool mext(uint64_t r,uint64_t st,uint64_t w,uint64_t it,uint64_t& o){uint64_t t;return mul(r-1,st,t)&&add(t,w,t)&&mul(t,it,o);}
bool one_of(uint32_t x,uint32_t a,uint32_t b,uint32_t c,uint32_t d=0){return x==a||x==b||x==c||(d&&x==d);}
template<class P> ominix_gemv_status chk_bufs(const P* p,const P& e,ominix_gemv_error* er){
 for(uint32_t i=0;i<OMINIX_GEMV_BUFFER_COUNT;++i)
  if(p->required_bytes[i]!=e.required_bytes[i]||p->alignment[i]!=e.alignment[i])return fin(er,OMINIX_GEMV_INVALID_PLAN,int32_t(i));
 return fin(er,OMINIX_GEMV_OK);
}
template<class P> ominix_gemv_status val_views(const P* p,const ominix_gemv_bindings* bi,ominix_gemv_error* er){
 if(!bi)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT);
 if(bi->abi_version!=OMINIX_GEMV_ABI_VERSION||bi->struct_size!=sizeof(*bi))return fin(er,OMINIX_GEMV_ABI_MISMATCH);
 uint64_t beg[OMINIX_GEMV_BUFFER_COUNT]{},end[OMINIX_GEMV_BUFFER_COUNT]{};
 for(uint32_t i=0;i<OMINIX_GEMV_BUFFER_COUNT;++i){
  const auto& b=bi->buffers[i];int32_t idx=int32_t(i);
  if(b.reserved)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT,idx);
  if(!p->required_bytes[i]){if(b.data||b.bytes)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT,idx);continue;}
  if(!b.data)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT,idx);
  if(b.bytes<p->required_bytes[i])return fin(er,OMINIX_GEMV_BUFFER_TOO_SMALL,idx);
  if(b.device_ordinal!=p->desc.device_ordinal)return fin(er,OMINIX_GEMV_DEVICE_MISMATCH,idx);
  beg[i]=reinterpret_cast<uintptr_t>(b.data);
  if(beg[i]%p->alignment[i])return fin(er,OMINIX_GEMV_ALIGNMENT,idx);
  if(b.bytes>UINTPTR_MAX-beg[i])return fin(er,OMINIX_GEMV_OVERFLOW,idx);
  end[i]=beg[i]+b.bytes;
  for(uint32_t j=0;j<i;++j)if(p->required_bytes[j]&&beg[i]<end[j]&&beg[j]<end[i])return fin(er,OMINIX_GEMV_ALIAS,idx);
 }
 return fin(er,OMINIX_GEMV_OK);
}
}
extern "C" ominix_gemv_status ominix_gemv_make_plan(const ominix_gemv_desc* s,ominix_gemv_plan* out,uint64_t ob,ominix_gemv_error* er){
 if(!s||!out)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT);
 if(s->abi_version!=OMINIX_GEMV_ABI_VERSION||s->struct_size!=sizeof(*s)||ob!=sizeof(*out))return fin(er,OMINIX_GEMV_ABI_MISMATCH);
 const auto d=*s;
 if(d.reserved0||d.reserved[0]||d.reserved[1]||d.device_ordinal<0)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT);
 if(d.input_type>OMINIX_GEMV_FP8_INPUT||d.activation>OMINIX_GEMV_SWIGLU||d.scale_mode>OMINIX_GEMV_FOLDED_SCALES||d.pdl>1||!std::isfinite(d.swiglu_limit)||(d.activation==OMINIX_GEMV_LINEAR&&d.swiglu_limit!=0.0f))return fin(er,OMINIX_GEMV_INVALID_CONFIG);
 if(!d.m||d.m>64||!d.n||!d.k||d.n>INT32_MAX||d.k>INT32_MAX||d.n%16||d.k%32||!d.groups||d.groups>65535||(d.activation==OMINIX_GEMV_SWIGLU&&d.n%32))return fin(er,OMINIX_GEMV_INVALID_SHAPE);
 if(!(one_of(d.mt,1,2,4,8)||d.mt==6)||d.m>8u*d.mt||!one_of(d.rt,1,2,4)||!one_of(d.kw,1,2,4,8)||!one_of(d.load_bytes,8,16,32)||!d.grid_k||d.grid_k>65535||d.k%(4u*d.load_bytes))return fin(er,OMINIX_GEMV_INVALID_CONFIG);
 const bool f8=d.input_type==OMINIX_GEMV_FP8_INPUT,fold=d.scale_mode==OMINIX_GEMV_FOLDED_SCALES,act=d.activation==OMINIX_GEMV_SWIGLU;
 if((act&&d.rt%2)||(f8&&(d.load_bytes!=8||fold||d.rt>2))||(!f8&&!fold&&(d.load_bytes!=8||d.rt!=2))||(!f8&&fold&&d.rt==4&&(d.mt>2||d.load_bytes!=8))||(!f8&&fold&&d.load_bytes==16&&d.mt>4)||(!f8&&fold&&d.load_bytes==32&&d.mt>2))return fin(er,OMINIX_GEMV_INVALID_CONFIG);
 ominix_gemv_plan p{};p.abi_version=OMINIX_GEMV_ABI_VERSION;p.struct_size=sizeof(p);p.desc=d;
 p.output_columns_per_group=act?d.n/2:d.n;
 const uint64_t nw=8u/d.kw,cpb=nw*(act?d.rt/2:d.rt)*16;
 p.grid_n=(p.output_columns_per_group+cpb-1)/cpb;
 if(act&&d.grid_k>1&&p.output_columns_per_group%cpb)return fin(er,OMINIX_GEMV_INVALID_CONFIG);
 if(p.grid_n*cpb+(act?p.output_columns_per_group:0)>INT32_MAX)return fin(er,OMINIX_GEMV_OVERFLOW);
 p.shared_bytes=(d.kw-1u)*nw*d.rt*d.mt*128u*sizeof(float);
 if(p.shared_bytes>=48u*1024u)return fin(er,OMINIX_GEMV_INVALID_CONFIG);
 const uint64_t iw=d.groups*d.k,ow=d.groups*p.output_columns_per_group;
 if(d.input_row_stride<iw||d.output_row_stride<ow||d.input_row_stride%8)return fin(er,OMINIX_GEMV_INVALID_SHAPE);
 if(d.input_row_stride>KM||d.output_row_stride>KM)return fin(er,OMINIX_GEMV_OVERFLOW);
 auto* b=p.required_bytes;uint64_t t;
 if(!mext(d.m,d.input_row_stride,iw,f8?1:2,b[OMINIX_GEMV_X])||!mul(d.groups*d.n,d.k,b[OMINIX_GEMV_WEIGHT])||
    !mul(d.groups*((d.n+31)/32),d.k/32,t)||!mul(t,4,b[OMINIX_GEMV_WEIGHT_SCALE])||!mext(d.m,d.output_row_stride,ow,2,b[OMINIX_GEMV_OUTPUT]))return fin(er,OMINIX_GEMV_OVERFLOW);
 if(d.grid_k>1&&(!mul(d.groups*d.m*d.n,d.grid_k,t)||!mul(t,4,b[OMINIX_GEMV_PARTIALS])||!mul(d.groups*p.grid_n,4,b[OMINIX_GEMV_COUNTERS])))return fin(er,OMINIX_GEMV_OVERFLOW);
 if(f8&&!mul(d.groups*(d.k/32)*d.m,4,b[OMINIX_GEMV_INPUT_SCALE]))return fin(er,OMINIX_GEMV_OVERFLOW);
 p.alignment[OMINIX_GEMV_X]=f8?8:16;p.alignment[OMINIX_GEMV_WEIGHT]=d.load_bytes;p.alignment[OMINIX_GEMV_WEIGHT_SCALE]=4;p.alignment[OMINIX_GEMV_OUTPUT]=2;
 p.alignment[OMINIX_GEMV_PARTIALS]=b[OMINIX_GEMV_PARTIALS]?4:0;p.alignment[OMINIX_GEMV_COUNTERS]=b[OMINIX_GEMV_COUNTERS]?4:0;p.alignment[OMINIX_GEMV_INPUT_SCALE]=f8?4:0;
 *out=p;return fin(er,OMINIX_GEMV_OK);
}
extern "C" ominix_gemv_status ominix_gemv_validate_plan(const ominix_gemv_plan* p,ominix_gemv_error* er){
 if(!p)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT);
 if(p->abi_version!=OMINIX_GEMV_ABI_VERSION||p->struct_size!=sizeof(*p))return fin(er,OMINIX_GEMV_ABI_MISMATCH);
 ominix_gemv_plan e{};auto st=ominix_gemv_make_plan(&p->desc,&e,sizeof(e),er);
 if(st!=OMINIX_GEMV_OK)return st;
 if(p->output_columns_per_group!=e.output_columns_per_group||p->grid_n!=e.grid_n||p->shared_bytes!=e.shared_bytes)return fin(er,OMINIX_GEMV_INVALID_PLAN);
 return chk_bufs(p,e,er);
}
extern "C" ominix_gemv_status ominix_gemv_validate_bindings(const ominix_gemv_plan* p,const ominix_gemv_bindings* b,ominix_gemv_error* er){
 auto st=ominix_gemv_validate_plan(p,er);return st==OMINIX_GEMV_OK?val_views(p,b,er):st;
}
extern "C" ominix_gemv_status ominix_gemv_make_quant_plan(const ominix_gemv_quant_desc* s,ominix_gemv_quant_plan* out,uint64_t ob,ominix_gemv_error* er){
 if(!s||!out)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT);
 if(s->abi_version!=OMINIX_GEMV_ABI_VERSION||s->struct_size!=sizeof(*s)||ob!=sizeof(*out))return fin(er,OMINIX_GEMV_ABI_MISMATCH);
 const auto d=*s;
 if(d.reserved[0]||d.reserved[1]||d.device_ordinal<0)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT);
 if(d.pdl>1)return fin(er,OMINIX_GEMV_INVALID_CONFIG);
 if(!d.m||d.m>INT32_MAX||!d.k||d.k>INT32_MAX||d.k%32||d.input_row_stride<d.k||d.output_row_stride<d.k||d.input_row_stride%8||d.output_row_stride%8)return fin(er,OMINIX_GEMV_INVALID_SHAPE);
 if(d.input_row_stride>KM||d.output_row_stride>KM)return fin(er,OMINIX_GEMV_OVERFLOW);
 ominix_gemv_quant_plan p{};p.abi_version=OMINIX_GEMV_ABI_VERSION;p.struct_size=sizeof(p);p.desc=d;
 p.grid_x=(d.m*(d.k/8)+255)/256;
 if(p.grid_x>INT32_MAX)return fin(er,OMINIX_GEMV_INVALID_SHAPE);
 if(!mext(d.m,d.input_row_stride,d.k,2,p.required_bytes[OMINIX_GEMV_X])||!mext(d.m,d.output_row_stride,d.k,1,p.required_bytes[OMINIX_GEMV_OUTPUT])||!mul(d.m*(d.k/32),4,p.required_bytes[OMINIX_GEMV_INPUT_SCALE]))return fin(er,OMINIX_GEMV_OVERFLOW);
 p.alignment[OMINIX_GEMV_X]=16;p.alignment[OMINIX_GEMV_OUTPUT]=8;p.alignment[OMINIX_GEMV_INPUT_SCALE]=4;
 *out=p;return fin(er,OMINIX_GEMV_OK);
}
extern "C" ominix_gemv_status ominix_gemv_validate_quant_plan(const ominix_gemv_quant_plan* p,ominix_gemv_error* er){
 if(!p)return fin(er,OMINIX_GEMV_INVALID_ARGUMENT);
 if(p->abi_version!=OMINIX_GEMV_ABI_VERSION||p->struct_size!=sizeof(*p))return fin(er,OMINIX_GEMV_ABI_MISMATCH);
 ominix_gemv_quant_plan e{};auto st=ominix_gemv_make_quant_plan(&p->desc,&e,sizeof(e),er);
 if(st!=OMINIX_GEMV_OK)return st;
 if(p->grid_x!=e.grid_x)return fin(er,OMINIX_GEMV_INVALID_PLAN);
 return chk_bufs(p,e,er);
}
extern "C" ominix_gemv_status ominix_gemv_validate_quant_bindings(const ominix_gemv_quant_plan* p,const ominix_gemv_bindings* b,ominix_gemv_error* er){
 auto st=ominix_gemv_validate_quant_plan(p,er);return st==OMINIX_GEMV_OK?val_views(p,b,er):st;
}
extern "C" const char* ominix_gemv_status_string(ominix_gemv_status s){
 static const char* const k[]={"ok","invalid arg","abi mismatch","invalid shape","invalid config","overflow","invalid plan","buffer too small","misaligned","extents overlap","device mismatch","cuda error","capture forbidden","unsupported device"};
 return (s>=0&&s<14)?k[s]:"unknown";
}
