#include "gemv_reference.h"
#include <iostream>
int main() {
    try {
        gemv_reference::self_test();
        std::vector<uint16_t> input(3*40,0);
        for(int row=0;row<3;++row) for(int col=0;col<32;++col)
            input[row*40+col]=gemv_reference::to_bf16(col==0?448.0f:float((col%7)-3));
        std::vector<uint8_t> output;std::vector<float> scales;
        gemv_reference::quantize(input,3,32,40,40,output,scales);
        for(int row=0;row<3;++row) {
            if(scales[row]!=1.0f) return 2;
            for(int col=0;col<32;++col)
                if(gemv_reference::fp8(output[row*40+col])!=gemv_reference::bf16(input[row*40+col])) return 3;
        }
        std::cout<<"Scalar BF16 RNE, exhaustive finite E4M3, quantization layout/zero/tiny-block oracle passed\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
