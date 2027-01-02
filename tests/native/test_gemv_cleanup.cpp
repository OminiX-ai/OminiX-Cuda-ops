#include "gemv_cleanup.h"
#include <iostream>
#include <stdexcept>

namespace {
void require(bool value,const char* message) {if(!value) throw std::runtime_error(message);}
gemv_cleanup::Accounting account(const gemv_cleanup::Result& last) {
    gemv_cleanup::Accounting a;
    gemv_cleanup::Result success;success.passed=true;success.drained=true;
    for(size_t i=0;i<14;++i) {a.begin();a.finish(i==13?last:success);}
    return a;
}
}
int main() {
    try {
        using namespace gemv_cleanup;
        bool safe=true;
        size_t calls=0;
        const auto success=close(safe,8,[&](Step,size_t) {++calls;return Status{0,true};});
        require(success.passed&&success.drained&&safe&&calls==12,"successful close sequence failed");
        require(success.events[0].step==Step::drain&&success.events[1].step==Step::graph_exec&&
                success.events[2].step==Step::graph&&success.events[11].step==Step::stream,
                "cleanup order changed");
        for(size_t i=0;i<8;++i)
            require(success.events[3+i].step==Step::buffer&&success.events[3+i].index==i,
                    "buffer close order changed");
        require(final_pass(true,true,true,45,account(success)),"complete successful accounting rejected");
        // Inject errors at drain, graph-exec/graph destruction, each buffer free,
        // and stream destruction. No real CUDA call or GPU execution is involved.
        for(size_t failed=0;failed<12;++failed) {
            safe=true;calls=0;
            const int code=700+int(failed);
            const auto result=close(safe,8,[&](Step,size_t) {
                return Status{calls++==failed?code:0,true};
            });
            require(!result.passed&&!safe&&calls==failed+1&&result.count==calls,
                    "cleanup continued releasing resources after failure");
            require(result.events[failed].status.code==code,"raw cleanup error lost");
            require(result.drained==(failed!=0),"drain confirmation incorrect");
            require(!final_pass(true,true,true,45,account(result)),
                    "45 successful numerical cases hid cleanup failure");
            size_t later_calls=0;
            const auto blocked=close(safe,8,[&](Step,size_t) {++later_calls;return Status{0,true};});
            require(blocked.blocked_prior_error&&!blocked.passed&&later_calls==0,
                    "later owner freed resources after unconfirmed cleanup");
        }
        safe=true;calls=0;
        const auto skipped=close(safe,8,[&](Step,size_t) {++calls;return Status{};});
        require(!skipped.passed&&!safe&&calls==1&&skipped.events[0].status.code==-3,
                "skipped drain was accepted as safe");
        safe=true;calls=0;
        const auto optional=close(safe,3,[&](Step step,size_t) {
            ++calls;return Status{0,step==Step::drain||step==Step::buffer};
        });
        require(optional.passed&&safe&&calls==7,"absent graph/default-stream handles rejected");
        safe=true;
        const auto thrown=close(safe,3,[](Step,size_t)->Status {throw std::runtime_error("injected");});
        require(!thrown.passed&&!safe&&thrown.events[0].status.code==-2,"throwing cleanup callback accepted");
        safe=true;calls=0;
        const auto oversized=close(safe,9,[&](Step,size_t) {++calls;return Status{0,true};});
        require(!oversized.passed&&!safe&&calls==0,"invalid resource count released resources");
        Accounting missing;
        for(size_t i=0;i<14;++i) {missing.begin();if(i!=13) missing.finish(success);}
        require(!final_pass(true,true,true,45,missing),"omitted close produced success");
        missing.abandon();
        require(missing.incomplete&&!missing.accepted(),"abandoned owner was not recorded");
        require(!final_pass(true,true,true,44,account(success)),"missing numerical case accepted");
        require(!final_pass(false,true,true,45,account(success)),"numerical failure ignored");
        require(!final_pass(true,true,false,45,account(success)),"fatal failure ignored");
        std::cout<<"PASS CPU cleanup fault injection at 12 stages and final-result gate; GPU UNRUN\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
