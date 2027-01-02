#include "ominix/fp8_gemv.h"
#include "gemv_reference.h"
#include "gemv_check.h"
#include "gemv_cases.h"
#include "gemv_cleanup.h"
#include "gemv_report_io.h"
#include <cuda_runtime.h>
#include <array>
#include <iomanip>
#include <iostream>
#include <locale>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
namespace{
using namespace gemv_reference;
using namespace gemv_cleanup;
using std::string;
using std::vector;
using std::to_string;
using std::ostringstream;
bool safe_to_free=true;
constexpr size_t GUARD=256;
constexpr double ATOL=gemv_check::kAbsoluteTolerance,RTOL=gemv_check::kRelativeTolerance;
const char*jb(bool v){return v?"true":"false";}
void cuda_ok(cudaError_t e,const char*w){
if(e!=cudaSuccess){safe_to_free=false;throw std::runtime_error(string(w)+": "+cudaGetErrorString(e)+" code="+to_string(int(e)));}
}
#define CUDA(c) cuda_ok((c), #c)
void native_ok(int st,const ominix_gemv_error&e,const char*w){
if(st){if(e.cuda_status)safe_to_free=false;throw std::runtime_error(string(w)+": "+ominix_gemv_status_string(st)+" st="+to_string(st)+" cu="+to_string(e.cuda_status));}
}
string quote(const string&t){
ostringstream o;o<<'"';
for(unsigned char c:t){
if(c=='"'||c=='\\')o<<'\\'<<char(c);
else if(c<32)o<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<unsigned(c)<<std::dec;
else o<<char(c);
}
return o.str()+'"';
}
template<class T>string array_json(const vector<T>&a){
ostringstream o;o<<'['<<std::setprecision(17);
for(size_t i=0;i<a.size();++i){
if(i)o<<',';
double v=double(a[i]);
if(std::isfinite(v))o<<v;else o<<"null";
}
return o.str()+']';
}
std::pair<string,string>snapshot_devices(int count,int rt,int drv){
ostringstream all;all<<'[';
string dev0="null";
for(int i=0;i<count;++i){
CUDA(cudaSetDevice(i));
cudaDeviceProp p{};CUDA(cudaGetDeviceProperties(&p,i));
size_t fb=0,tb=0;CUDA(cudaMemGetInfo(&fb,&tb));
ostringstream u,core;
for(unsigned char c:p.uuid.bytes)u<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c);
core<<"\"name\":"<<quote(p.name)<<",\"uuid\":"<<quote(u.str())
<<",\"major\":"<<p.major<<",\"minor\":"<<p.minor<<",\"runtime\":"<<rt<<",\"driver\":"<<drv;
if(i==0)dev0="{"+core.str()+"}";
if(i)all<<',';
all<<"{\"index\":"<<i<<','<<core.str()<<",\"mem_free_bytes\":"<<fb<<",\"mem_total_bytes\":"<<tb<<'}';
if(p.major!=12||p.minor!=0)throw std::runtime_error("SM120a 12.0 required dev="+to_string(i));
}
CUDA(cudaSetDevice(0));
return{dev0,all.str()+']'};
}
struct Report{
string path,device="null",devices_before="[]",devices_after="[]",fatal;
vector<string>rows,cleanup_rows;
int expected_gpus=1,visible_gpus=0;
bool ok=true,complete=false;
Accounting cleanup;
Report(string p,int eg):path(std::move(p)),expected_gpus(eg){}
bool accepted()const{return final_pass(ok,complete,fatal.empty(),rows.size(),cleanup);}
void save()const{
ostringstream f;f.exceptions(std::ios::badbit|std::ios::failbit);f.imbue(std::locale::classic());
f<<"{\"schema\":1,\"kind\":\"native_cuda_numerical\",\"complete\":"<<jb(complete)
<<",\"passed\":"<<jb(accepted())<<",\"atol\":"<<ATOL<<",\"rtol\":"<<RTOL
<<",\"expected_gpus\":"<<expected_gpus<<",\"visible_gpus\":"<<visible_gpus
<<",\"device\":"<<device<<",\"devices_before\":"<<devices_before
<<",\"devices_after\":"<<devices_after<<",\"fatal\":"<<quote(fatal)<<",\"cases\":[";
for(size_t i=0;i<rows.size();++i){if(i)f<<',';f<<rows[i];}
f<<"],\"cleanup_complete\":"<<jb(cleanup.complete())<<",\"cleanup_incomplete\":"<<jb(cleanup.incomplete)
<<",\"cleanup_owners\":"<<cleanup.owners<<",\"graph_cleanup_qualified\":false,\"cleanup\":[";
for(size_t i=0;i<cleanup_rows.size();++i){if(i)f<<',';f<<cleanup_rows[i];}
f<<"]}\n";
gemv_report_io::atomic_save(path,f.str());
}
void add(const string&nm,bool pass,const string&fields){
ok=ok&&pass;
rows.push_back("{\"name\":"+quote(nm)+",\"passed\":"+jb(pass)+fields+"}");
save();std::cout<<(pass?"PASS ":"FAIL ")<<nm<<'\n'<<std::flush;
}
};
struct CleanupOwner{
Report&report;string owner;bool closed=false;
CleanupOwner(Report&r,string l):report(r),owner(std::move(l)){report.cleanup.begin();}
~CleanupOwner(){if(!closed){report.ok=false;report.cleanup.abandon();safe_to_free=false;}}
template<class Call>void close_with(size_t bufs,Call call){
if(closed)return;
closed=true;
const auto res=close(safe_to_free,bufs,call);
report.cleanup.finish(res);report.ok=report.ok&&res.passed;
ostringstream row;
row<<"{\"owner\":"<<quote(owner)<<",\"passed\":"<<jb(res.passed)
<<",\"drained\":"<<jb(res.drained)<<",\"blocked_prior_error\":"<<jb(res.blocked_prior_error)<<",\"events\":[";
for(size_t i=0;i<res.count;++i){
if(i)row<<',';
const auto&ev=res.events[i];
row<<"{\"step\":"<<quote(name(ev.step))<<",\"index\":"<<ev.index
<<",\"status\":"<<ev.status.code<<",\"performed\":"<<jb(ev.status.performed)<<'}';
}
row<<"]}";report.cleanup_rows.push_back(row.str());report.save();
if(!res.passed)throw std::runtime_error("cleanup failed: "+owner);
}
};
template<class T>struct KeepUntilClosed{
const CleanupOwner*owner;
void operator()(T*p)const noexcept{if(owner->closed&&safe_to_free)delete p;}
};
struct Buffer{
void*base=nullptr;size_t bytes;
explicit Buffer(size_t n,cudaStream_t ow=nullptr):bytes(n){
CUDA(cudaMalloc(&base,n+2*GUARD));CUDA(cudaMemsetAsync(base,0xa5,n+2*GUARD,ow));
}
void*data()const{return static_cast<unsigned char*>(base)+GUARD;}
Status release()noexcept{
if(!base)return{};
auto st=cudaFree(base);if(st==cudaSuccess)base=nullptr;
return{int(st),true};
}
vector<unsigned char>read()const{
vector<unsigned char>h(bytes);CUDA(cudaMemcpy(h.data(),data(),bytes,cudaMemcpyDeviceToHost));return h;
}
bool guards()const{
std::array<unsigned char,GUARD>h{};
for(size_t off:{size_t(0),GUARD+bytes}){
CUDA(cudaMemcpy(h.data(),static_cast<unsigned char*>(base)+off,GUARD,cudaMemcpyDeviceToHost));
for(auto c:h)if(c!=0xa5)return false;
}
return true;
}
};
using gemv_cases::desc;
struct Work:CleanupOwner{
ominix_gemv_plan p{};ominix_gemv_bindings b{},qb{};ominix_gemv_quant_plan qp{};
std::array<std::unique_ptr<Buffer>,7>buffers;std::unique_ptr<Buffer>quant_input;
cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t executable=nullptr;
struct HostData{vector<uint16_t>x;vector<uint8_t>w,qref;vector<float>scales,sxref;};
std::unique_ptr<HostData,KeepUntilClosed<HostData>>host;
vector<uint16_t>&x;vector<uint8_t>&w;vector<uint8_t>&qref;
vector<float>&scales;vector<float>&sxref;
int seed,epoch=0;
Work(ominix_gemv_desc d,int seed_,Report&r,string label)
:CleanupOwner(r,std::move(label)),host(new HostData,{this}),
x(host->x),w(host->w),qref(host->qref),scales(host->scales),sxref(host->sxref),seed(seed_){
ominix_gemv_error e{};
native_ok(ominix_gemv_make_plan(&d,&p,sizeof(p),&e),e,"make_plan");
CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
b.abi_version=1;b.struct_size=sizeof(b);
for(unsigned i=0;i<7;++i)if(p.required_bytes[i]){
buffers[i]=std::make_unique<Buffer>(p.required_bytes[i],stream);
b.buffers[i]={buffers[i]->data(),p.required_bytes[i],0,0};
}
const auto&s=p.desc;
x.resize(size_t(s.m-1)*s.input_row_stride+s.groups*s.k,0xa5a5);
w.resize(p.required_bytes[OMINIX_GEMV_WEIGHT]);
const uint8_t codes[]={0x10,0x20,0x28,0x30,0x38,0x3c,0x40};
for(size_t i=0;i<w.size();++i)w[i]=codes[(i*11+seed*3)% 7]|(((i*13+seed)% 5<2)?128:0);
scales.resize(p.required_bytes[OMINIX_GEMV_WEIGHT_SCALE]/4);
for(size_t i=0;i<scales.size();++i){
const float ex[]={0.25f,0.5f,1.0f},ar[]={0.3f,0.7f,0.45f};
scales[i]=s.scale_mode?ex[(i+seed)% 3]:ar[(i+seed)% 3];
}
CUDA(cudaMemcpyAsync(b.buffers[1].data,w.data(),w.size(),cudaMemcpyHostToDevice,stream));
CUDA(cudaMemcpyAsync(b.buffers[2].data,scales.data(),scales.size()*4,cudaMemcpyHostToDevice,stream));
if(s.input_type){
ominix_gemv_quant_desc q{};q.abi_version=1;q.struct_size=sizeof(q);
q.m=s.m;q.k=s.groups*s.k;q.input_row_stride=q.output_row_stride=s.input_row_stride;
native_ok(ominix_gemv_make_quant_plan(&q,&qp,sizeof(qp),&e),e,"make_quant_plan");
quant_input=std::make_unique<Buffer>(qp.required_bytes[0],stream);
qb.abi_version=1;qb.struct_size=sizeof(qb);
qb.buffers[0]={quant_input->data(),qp.required_bytes[0],0,0};
qb.buffers[3]=b.buffers[0];qb.buffers[6]=b.buffers[6];
}
update(0);native_ok(ominix_gemv_initialize_counters(&p,&b,stream,&e),e,"init_counters");sync();
}
void close(){
close_with(8,[this](Step step,size_t idx)noexcept->Status{
cudaError_t st=cudaSuccess;
switch(step){
case Step::drain:return stream?Status{int(cudaStreamSynchronize(stream)),true}:Status{};
case Step::graph_exec:if(!executable)return{};st=cudaGraphExecDestroy(executable);if(st==cudaSuccess)executable=nullptr;break;
case Step::graph:if(!graph)return{};st=cudaGraphDestroy(graph);if(st==cudaSuccess)graph=nullptr;break;
case Step::buffer:{Buffer*ptr=idx==7?quant_input.get():buffers[idx].get();return ptr?ptr->release():Status{};}
case Step::stream:if(!stream)return{};st=cudaStreamDestroy(stream);if(st==cudaSuccess)stream=nullptr;break;
default:return{-4,false};
}
return{int(st),true};
});
}
void sync(){CUDA(cudaStreamSynchronize(stream));}
void update(int ep){
epoch=ep;const auto&d=p.desc;
for(size_t r=0;r<d.m;++r)for(size_t c=0;c<d.groups*d.k;++c)
x[r*d.input_row_stride+c]=to_bf16(gemv_cases::input_value(r,c,d.k,seed,ep));
CUDA(cudaMemcpyAsync(d.input_type?quant_input->data():b.buffers[0].data,x.data(),x.size()*2,cudaMemcpyHostToDevice,stream));
if(d.input_type)quantize(x,int(d.m),int(d.groups*d.k),int(d.input_row_stride),int(d.input_row_stride),qref,sxref);
}
void poison_outputs(){
const auto&d=p.desc;
CUDA(cudaMemset2DAsync(b.buffers[3].data,d.output_row_stride*2,0xff,d.groups*p.output_columns_per_group*2,d.m,stream));
if(buffers[4])CUDA(cudaMemsetAsync(b.buffers[4].data,0xff,b.buffers[4].bytes,stream));
if(d.input_type){
CUDA(cudaMemset2DAsync(b.buffers[0].data,d.input_row_stride,0x7f,d.groups*d.k,d.m,stream));
CUDA(cudaMemsetAsync(b.buffers[6].data,0xff,b.buffers[6].bytes,stream));
}
}
void launch(){
ominix_gemv_error e{};
if(p.desc.input_type)native_ok(ominix_gemv_quantize(&qp,&qb,stream,&e),e,"quantize");
native_ok(ominix_gemv_launch(&p,&b,stream,&e),e,"launch");
}
void capture(){
poison_outputs();launch();sync();
CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));launch();
CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&executable,graph, 0));
}
bool verify(Report&report,const string&name){
sync();const auto&d=p.desc;
const int m=int(d.m),n=int(d.n),k=int(d.k),g=int(d.groups),out=int(p.output_columns_per_group);
const auto raw=buffers[3]->read();
vector<double>got,expected;vector<uint16_t>bits_v;
bool pad=true,grd=true,qok=true,cok=true;
vector<uint8_t>aq;vector<float>asx;
if(d.input_type){
aq=buffers[0]->read();auto sr=buffers[6]->read();
asx.resize(sr.size()/4);std::memcpy(asx.data(),sr.data(),sr.size());
qok=aq==qref;
for(size_t i=0;i<asx.size();++i)qok=qok&&std::isfinite(asx[i])&&std::abs(asx[i]-sxref[i])<=std::abs(sxref[i])*1e-6f;
}
for(int row=0;row<m;++row)for(int grp=0;grp<g;++grp)for(int col=0;col<out;++col){
double sums[2]={0,0};
for(int part=0;part<(d.activation?2:1);++part){
int wr=col+part*out;
for(int kk=0;kk<k;++kk){
size_t xi=size_t(row)*d.input_row_stride+grp*k+kk;
double a=d.input_type?fp8(qref[xi])*sxref[size_t(grp*k/32+kk/32)*m+row]:bf16(x[xi]);
sums[part]+=a*fp8(w[(size_t(grp)*n+wr)*k+kk])*double(scales[(size_t(grp)*((n+31)/32)+wr/32)*(k/32)+kk/32]);
}
}
double res=sums[0];
if(d.activation){
double gt=std::min(sums[0],double(d.swiglu_limit)),up=std::clamp(sums[1],-double(d.swiglu_limit),double(d.swiglu_limit));
res=(gt/(1.0+std::exp(-gt)))*up;
}
res=bf16(to_bf16(float(res)));
uint16_t bits;std::memcpy(&bits,raw.data()+2*(size_t(row)*d.output_row_stride+grp*out+col),2);
bits_v.push_back(bits);got.push_back(bf16(bits));expected.push_back(res);
}
for(int row=0;row<m-1;++row)for(size_t c=size_t(g)*out;c<d.output_row_stride;++c)
pad=pad&&raw[2*(row*d.output_row_stride+c)]==0xa5&&raw[2*(row*d.output_row_stride+c)+1]==0xa5;
vector<uint32_t>counts;
if(buffers[5]){
auto r=buffers[5]->read();counts.resize(r.size()/4);std::memcpy(counts.data(),r.data(),r.size());
for(auto v:counts)cok=cok&&v==0;
}
for(const auto&ptr:buffers)if(ptr)grd=ptr->guards()&&grd;
if(quant_input)grd=quant_input->guards()&&grd;
const auto cmp=gemv_check::compare(got,expected);
const bool pass=cmp.passed()&&qok&&pad&&grd&&cok;
ostringstream f;f<<std::setprecision(17)
<<",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"groups\":"<<g
<<",\"input_fp8\":"<<d.input_type<<",\"folded\":"<<d.scale_mode<<",\"swiglu\":"<<d.activation
<<",\"split_k\":"<<d.grid_k<<",\"seed\":"<<seed<<",\"epoch\":"<<epoch
<<",\"max_abs\":"<<cmp.max_abs<<",\"max_rel\":"<<cmp.max_rel<<",\"mismatches\":"<<cmp.mismatches
<<",\"nonfinite\":"<<cmp.nonfinite<<",\"padding_ok\":"<<jb(pad)<<",\"guards_ok\":"<<jb(grd)
<<",\"counters\":"<<array_json(counts)<<",\"output_bf16_bits\":"<<array_json(bits_v)
<<",\"actual\":"<<array_json(got)<<",\"reference\":"<<array_json(expected);
if(d.input_type)f<<",\"quant_exact\":"<<jb(qok)<<",\"quant_actual\":"<<array_json(aq)
<<",\"quant_reference\":"<<array_json(qref)<<",\"scale_actual\":"<<array_json(asx)<<",\"scale_reference\":"<<array_json(sxref);
report.add(name,pass,f.str());return pass;
}
};
void rejection_tests(Report&r){
Work w(desc(1,64,128,1,false,false,false),71,r,"rejections");
ominix_gemv_error e{};vector<int>st;
auto d=w.p.desc;d.grid_k=0;ominix_gemv_plan p{};
st.push_back(ominix_gemv_make_plan(&d,&p,sizeof(p),&e));
auto b=w.b;--b.buffers[4].bytes;st.push_back(ominix_gemv_launch(&w.p,&b,w.stream,&e));
b=w.b;b.buffers[3].data=b.buffers[0].data;st.push_back(ominix_gemv_launch(&w.p,&b,w.stream,&e));
p=w.p;++p.required_bytes[3];st.push_back(ominix_gemv_launch(&p,&w.b,w.stream,&e));
CUDA(cudaStreamBeginCapture(w.stream,cudaStreamCaptureModeThreadLocal));
st.push_back(ominix_gemv_initialize_counters(&w.p,&w.b,w.stream,&e));
cudaGraph_t emp=nullptr;CUDA(cudaStreamEndCapture(w.stream,&emp));CUDA(cudaGraphDestroy(emp));w.sync();
bool unc=true;for(auto c:w.buffers[3]->read())unc=unc&&c==0xa5;
const vector<int>exp={OMINIX_GEMV_INVALID_CONFIG,OMINIX_GEMV_BUFFER_TOO_SMALL,OMINIX_GEMV_ALIAS,OMINIX_GEMV_INVALID_PLAN,OMINIX_GEMV_CAPTURE_FORBIDDEN};
r.add("native_rejections_no_output_mutation",st==exp&&unc,
",\"actual_status\":"+array_json(st)+",\"expected_status\":"+array_json(exp)+",\"output_unchanged\":"+jb(unc));
w.close();
}
void quant_edges(Report&r){
ominix_gemv_quant_desc d{};d.abi_version=1;d.struct_size=sizeof(d);
d.m=3;d.k=288;d.input_row_stride=296;d.output_row_stride=304;
ominix_gemv_quant_plan p{};ominix_gemv_error e{};
native_ok(ominix_gemv_make_quant_plan(&d,&p,sizeof(p),&e),e,"edge quant plan");
CleanupOwner cl(r,"quant_edges");
Buffer x(p.required_bytes[0]),q(p.required_bytes[3]),s(p.required_bytes[6]);
std::unique_ptr<vector<uint16_t>,KeepUntilClosed<vector<uint16_t>>>in_own(new vector<uint16_t>(p.required_bytes[0]/2,0xa5a5),{&cl});
auto&in=*in_own;
for(int row=0;row<3;++row)for(int col=0;col<288;++col)
in[row*296+col]=to_bf16(row==0?0.0f:row==1?float((col % 19)-9)*0.25f:std::ldexp(float((col % 7)-3),-100));
vector<uint8_t>exp;vector<float>sc;
quantize(in,3,288,296,304,exp,sc);
ominix_gemv_bindings b{};b.abi_version=1;b.struct_size=sizeof(b);
b.buffers[0]={x.data(),x.bytes,0,0};b.buffers[3]={q.data(),q.bytes,0,0};b.buffers[6]={s.data(),s.bytes,0,0};
CUDA(cudaMemcpy(x.data(),in.data(),x.bytes,cudaMemcpyHostToDevice));
CUDA(cudaMemset2DAsync(q.data(),d.output_row_stride,0x7f,d.k,d.m,nullptr));
CUDA(cudaMemsetAsync(s.data(),0xff,s.bytes,nullptr));
native_ok(ominix_gemv_quantize(&p,&b,nullptr,&e),e,"edge quantize");
CUDA(cudaDeviceSynchronize());
auto act=q.read();auto sb=s.read();vector<float>got(sc.size());std::memcpy(got.data(),sb.data(),sb.size());
bool grd=x.guards()&&q.guards()&&s.guards(),pass=act==exp&&grd;
for(size_t i=0;i<got.size();++i)pass=pass&&std::isfinite(got[i])&&std::abs(got[i]-sc[i])<=std::abs(sc[i])*1e-6f;
r.add("quant_zero_tails_small_normal",pass,string(",\"guards_ok\":")+jb(grd)+
",\"actual\":"+array_json(act)+",\"reference\":"+array_json(exp)+
",\"scale_actual\":"+array_json(got)+",\"scale_reference\":"+array_json(sc));
const std::array<Buffer*,3>stg={&x,&q,&s};
cl.close_with(stg.size(),[&](Step step,size_t idx)noexcept->Status{
if(step==Step::drain)return{int(cudaStreamSynchronize(nullptr)),true};
if(step==Step::buffer)return stg[idx]->release();
return{};
});
}
}
int main(int argc,char**argv){
std::string out_path;int eg=1;
for(int i=1;i<argc;++i){
std::string a=argv[i];
if(a=="--output"&&i+1<argc)out_path=argv[++i];
else if(a=="--expected-gpus"&&i+1<argc){
try{size_t pos=0;std::string v=argv[++i];eg=std::stoi(v,&pos);if(pos!=v.size()||eg<1||eg>64){eg=0;break;}}
catch(...){eg=0;break;}
}else{out_path.clear();break;}
}
if(out_path.empty()||eg<1){std::cerr<<"usage: test_gemv_cuda --output PATH [--expected-gpus N]\n";return 2;}
Report r(out_path,eg);
try{
r.save();gemv_reference::self_test();
int cnt=0,rt=0,drv=0;
CUDA(cudaGetDeviceCount(&cnt));r.visible_gpus=cnt;
if(cnt!=eg)throw std::runtime_error("visible GPUs="+std::to_string(cnt)+" expected="+std::to_string(eg));
CUDA(cudaRuntimeGetVersion(&rt));CUDA(cudaDriverGetVersion(&drv));
auto bef=snapshot_devices(cnt,rt,drv);
r.device=std::move(bef.first);r.devices_before=std::move(bef.second);r.save();
rejection_tests(r);quant_edges(r);
auto cases=gemv_cases::eager();
for(size_t i=0;i<cases.size();++i){
auto nm="eager_"+std::to_string(i);
Work w(cases[i],int(i+1),r,nm);w.poison_outputs();w.launch();w.verify(r,nm);w.close();
}
Work a(gemv_cases::graph_bf16(),101,r,"graph_bf16"),b(gemv_cases::graph_fp8(),202,r,"graph_fp8");
a.capture();b.capture();
bool sep=a.stream!=b.stream&&a.executable!=b.executable;
for(unsigned i:{3u,4u,5u})sep=sep&&a.b.buffers[i].data!=b.b.buffers[i].data;
r.add("two_graphs_disjoint_writable_storage",sep,",\"replays_per_graph\":16");
for(int ep=1;ep<=16;++ep){
a.update(ep);b.update(ep+3);a.poison_outputs();b.poison_outputs();
CUDA(cudaGraphLaunch(a.executable,a.stream));CUDA(cudaGraphLaunch(b.executable,b.stream));
a.sync();b.sync();
a.verify(r,"graph_bf16_"+std::to_string(ep));b.verify(r,"graph_fp8_"+std::to_string(ep));
}
a.close();b.close();CUDA(cudaDeviceSynchronize());
r.devices_after=snapshot_devices(cnt,rt,drv).second;
}catch(const gemv_report_io::Error&e){
std::cerr<<e.what()<<" phase="<<e.phase<<" errno="<<e.code<<" cleanup_errno="<<e.cleanup_code<<'\n';return 3;
}catch(const std::exception&e){r.fatal=e.what();r.ok=false;std::cerr<<e.what()<<'\n';}
r.complete=true;
try{r.save();}catch(const gemv_report_io::Error&e){
std::cerr<<e.what()<<" phase="<<e.phase<<" errno="<<e.code<<" cleanup_errno="<<e.cleanup_code<<'\n';return 3;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 3;}
return r.accepted()?0:1;
}
