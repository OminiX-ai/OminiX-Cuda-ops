#pragma once
#include <array>
#include <cstddef>
namespace gemv_cleanup{
enum class Step{drain,graph_exec,graph,buffer,stream,invalid};
inline const char*name(Step s){
switch(s){
case Step::drain:return "stream_drain";
case Step::graph_exec:return "graph_exec_destroy";
case Step::graph:return "graph_destroy";
case Step::buffer:return "buffer_free";
case Step::stream:return "stream_destroy";
default:return "invalid_cleanup";
}
}
struct Status{int code=0;bool performed=false;};
struct Event{Step step=Step::invalid;size_t index=0;Status status{};};
struct Result{bool passed=false,drained=false,blocked_prior_error=false;size_t count=0;std::array<Event,12>events{};};
struct Accounting{
size_t owners=0,records=0;bool all_passed=true,incomplete=false;
void begin(){++owners;}
void finish(const Result&r){++records;all_passed=all_passed&&r.passed&&r.drained&&!r.blocked_prior_error;}
void abandon(){incomplete=true;all_passed=false;}
bool complete()const{return!incomplete&&owners==14&&records==14;}
bool accepted()const{return complete()&&all_passed;}
};
inline bool final_pass(bool ok,bool comp,bool nf,size_t cs,const Accounting&cl){
return ok&&comp&&nf&&cs==45&&cl.accepted();
}
template<class Call>
Result close(bool&safe,size_t bufs,Call call){
Result r;
if(!safe){r.blocked_prior_error=true;return r;}
if(bufs>8){safe=false;r.events[r.count++]={Step::invalid,bufs,{-1,false}};return r;}
auto chk=[&](Step step,size_t idx=0){
Status st;
try{st=call(step,idx);}catch(...){st={-2,true};}
if(step==Step::drain&&!st.performed&&st.code==0)st.code=-3;
r.events[r.count++]={step,idx,st};
if(st.code!=0){safe=false;return false;}
if(step==Step::drain)r.drained=true;
return true;
};
if(!chk(Step::drain)||!chk(Step::graph_exec)||!chk(Step::graph))return r;
for(size_t i=0;i<bufs;++i)if(!chk(Step::buffer,i))return r;
if(!chk(Step::stream))return r;
r.passed=true;
return r;
}
}
