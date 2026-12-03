#include "pico2_rt.h"
uint32_t le32(const uint8_t *p){
    return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
}
static float scalar(const uint8_t *p){
    union { uint32_t u; float f; } v;
    v.u=le32(p);
    return v.f;
}
int valid_tensor(const uint8_t *p,unsigned rows){
    for(unsigned i=0;i<2*rows;i++){
        float v=scalar(p+4*i);
        if(!(v>=-1000 && v<=1000) || (i<rows && v<=0)) return 0;
    }
    return 1;
}
float dot_row(const uint8_t *p,unsigned rows,unsigned cols,unsigned row,const float *x){
    float sum=0;
    for(unsigned j=0;j<cols;j++){
        unsigned k=row*cols+j;
        int q=(p[8*rows+k/2]>>(4*(k%2)))&15;
        sum+=(q>=8?q-16:q)*x[j];
    }
    return scalar(p+4*(rows+row))+sum*scalar(p+4*row);
}
