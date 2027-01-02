#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
namespace gemv_check{
constexpr double kAbsoluteTolerance=0.015;
constexpr double kRelativeTolerance=0.015;
struct Comparison{
bool size_match=false;
size_t checked=0,mismatches=0,nonfinite=0;
double max_abs=0,max_rel=0;
bool passed()const{return size_match&&checked!=0&&mismatches==0;}
};
inline Comparison compare(const std::vector<double>&actual,const std::vector<double>&reference,
double atol=kAbsoluteTolerance,double rtol=kRelativeTolerance){
Comparison c;
c.size_match=actual.size()==reference.size();
if(!c.size_match||!std::isfinite(atol)||!std::isfinite(rtol)||atol<0||rtol<0)
return c;
c.checked=actual.size();
for(size_t i=0;i<actual.size();++i){
if(!std::isfinite(actual[i])||!std::isfinite(reference[i])){
++c.nonfinite;++c.mismatches;continue;
}
const double delta=std::abs(actual[i]-reference[i]);
c.max_abs=std::max(c.max_abs,delta);
c.max_rel=std::max(c.max_rel,delta/std::max(std::abs(reference[i]),1e-9));
if(!std::isfinite(delta)||delta>atol+rtol*std::abs(reference[i]))++c.mismatches;
}
return c;
}
}
