#include "gemv_check.h"
#include "gemv_cases.h"
#include "gemv_reference.h"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}
bool unroll_and_remainder(const ominix_gemv_desc& d) {
    const auto words=d.rt*d.load_bytes/2+d.mt*(d.input_type?4:d.load_bytes/2);
    const unsigned u=words<=12?4:words<=24?2:1;
    const unsigned steps=d.k/(4*d.load_bytes), splits=d.kw*d.grid_k;
    for(unsigned i=0;i<splits;++i) {
        const unsigned iterations=steps*(i+1)/splits-steps*i/splits;
        if(iterations>=u && iterations%u!=0) return true;
    }
    return false;
}
}
int main() {
    try {
        using gemv_check::compare;
        require(compare({0,1,-2},{0,1,-2}).passed(),"exact values rejected");
        require(compare({0.014,1.029},{0,1}).passed(),"inside threshold rejected");
        require(!compare({0.016},{0}).passed(),"absolute threshold not enforced");
        require(!compare({1.031},{1}).passed(),"relative threshold not enforced");
        require(!compare({0,1,30},{0,1,3}).passed(),"last element was not checked");
        require(!compare({},{}).passed(),"empty evidence accepted");
        require(!compare({1},{1,2}).passed(),"truncated evidence accepted");
        const double nan=std::numeric_limits<double>::quiet_NaN();
        const double inf=std::numeric_limits<double>::infinity();
        require(!compare({nan},{0}).passed(),"unwritten poisoned zero output accepted");
        require(!compare({0},{nan}).passed(),"nonfinite reference accepted");
        require(!compare({inf},{inf}).passed(),"matching infinities accepted");
        require(!compare({0},{0},-1,0).passed(),"invalid tolerance accepted");
        auto errors=compare({nan,1,2},{0,1,4});
        require(errors.checked==3&&errors.mismatches==2&&errors.nonfinite==1&&errors.max_abs==2,
                "comparison metrics incorrect");
        auto cases=gemv_cases::eager();
        require(cases.size()==10,"eager coverage changed without explicit review");
        require(unroll_and_remainder(cases[1]),"BF16 eager lacks unroll/remainder coverage");
        require(unroll_and_remainder(cases[7]),"FP8 eager lacks unroll/remainder coverage");
        require(unroll_and_remainder(gemv_cases::graph_bf16()),"BF16 graph lacks unroll/remainder coverage");
        require(unroll_and_remainder(gemv_cases::graph_fp8()),"FP8 graph lacks unroll/remainder coverage");
        cases.push_back(gemv_cases::graph_bf16());cases.push_back(gemv_cases::graph_fp8());
        size_t fixture_index=0;
        for(const auto& d:cases) {
            const int seed=fixture_index<10?int(fixture_index+1):fixture_index==10?101:202;
            const int last_epoch=fixture_index++<10?0:19;
            ominix_gemv_plan p{};ominix_gemv_error e{};
            require(ominix_gemv_make_plan(&d,&p,sizeof(p),&e)==OMINIX_GEMV_OK,
                    "GPU fixture has unsupported native plan");
            require(ominix_gemv_validate_plan(&p,&e)==OMINIX_GEMV_OK,"GPU fixture plan invalid");
            if(d.input_type) {
                for(int epoch=0;epoch<=last_epoch;++epoch) {
                    std::vector<uint16_t> x((d.m-1)*d.input_row_stride+d.groups*d.k,0xa5a5);
                    for(size_t row=0;row<d.m;++row) for(size_t col=0;col<d.groups*d.k;++col)
                        x[row*d.input_row_stride+col]=gemv_reference::to_bf16(
                            gemv_cases::input_value(row,col,d.k,seed,epoch));
                    std::vector<uint8_t> q;std::vector<float> scales;
                    gemv_reference::quantize(x,int(d.m),int(d.groups*d.k),int(d.input_row_stride),
                                             int(d.input_row_stride),q,scales);
                    for(size_t row=1;row<d.m;++row)
                        require(scales[row]!=scales[row-1],"FP8 token scales indistinguishable");
                    for(size_t block=1;block<d.k/32;++block)
                        require(scales[block*d.m]!=scales[(block-1)*d.m],"FP8 block scales indistinguishable");
                    for(size_t group=1;group<d.groups;++group)
                        require(scales[group*(d.k/32)*d.m]!=scales[(group-1)*(d.k/32)*d.m],
                                "FP8 group scales indistinguishable");
                }
            }
        }
        std::cout<<"PASS CPU per-element checker mutation tests and 12 GPU fixture plans; GPU UNRUN\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
