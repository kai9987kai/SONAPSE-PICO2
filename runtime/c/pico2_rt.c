#include "pico2_rt.h"
extern unsigned width,head_offset,recurrent_offset,architecture;
static float input[55+P2_H],state[P2_H],scores[4];
float *observation(void){return input;}
float *hidden(void){return state;}
float *logits(void){return scores;}
void reset(void){for(unsigned i=0;i<P2_H;i++)state[i]=0;}
/* exp via binary range reduction and degree-six Taylor polynomial. */
static float sigmoid(float x){
    if(x>18)return 1;
    if(x< -18)return 0;
    float y=-x*1.44269504089f;
    int k=(int)(y+(y<0?-.5f:.5f));
    float r=-x-k*.69314718056f;
    union{uint32_t bits;float value;} factor;
    factor.bits=(uint32_t)(k+127)<<23;
    float p=1+r*(1+r*(.5f+r*(1.f/6+r*(1.f/24+r*(1.f/120+r/720)))));
    return 1/(1+factor.value*p);
}
static void gru_step(void){
    unsigned rows=3*width;
    const uint8_t *wi=model_buffer()+10,*wh=model_buffer()+recurrent_offset;
    for(unsigned i=0;i<width;i++){
        float gi[3],gh[3];
        for(unsigned g=0;g<3;g++){
            unsigned row=g*width+i;
            gi[g]=dot_row(wi,rows,55,row,input);
            gh[g]=dot_row(wh,rows,width,row,input+55);
        }
        float r=sigmoid(gi[0]+gh[0]),z=sigmoid(gi[1]+gh[1]);
        float candidate=2*sigmoid(2*(gi[2]+r*gh[2]))-1;
        state[i]=(1-z)*candidate+z*input[55+i];
    }
}
int step(void){
    if(!width)return -1;
    for(unsigned i=0;i<width;i++)input[55+i]=state[i];
    if(architecture==2)gru_step();
    else for(unsigned i=0;i<width;i++){
        float x=dot_row(model_buffer()+10,width,55+width,i,input);
        state[i]=x>1?1:(x< -1?-1:x);
    }
    int action=0;
    for(int i=0;i<4;i++){
        scores[i]=dot_row(model_buffer()+head_offset,4,width,(unsigned)i,state);
        if(scores[i]>scores[action])action=i;
    }
    return action;
}
