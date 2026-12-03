#include "pico2_rt.h"
static uint8_t bytes[P2_CAP];
unsigned width,head_offset,recurrent_offset,architecture;
uint8_t *model_buffer(void){return bytes;}
static unsigned tensor_size(unsigned r,unsigned c){return 8*r+(r*c+1)/2;}
int load(unsigned n){
    width=0;
    if(n<14 || n>P2_CAP || bytes[0]!='S'||bytes[1]!='N'||bytes[2]!='P'||bytes[3]!='2'||
       bytes[4]!=1||(bytes[5]!=1&&bytes[5]!=2)||bytes[6]!=55||bytes[7]!=4) return -1;
    unsigned h=bytes[8]+256u*bytes[9],kind=bytes[5];
    if(!h||h>(kind==1?128u:256u))return -2;
    unsigned rows=kind==1?h:3*h;
    unsigned next=10+tensor_size(rows,kind==1?55+h:55);
    unsigned head=next+(kind==2?tensor_size(rows,h):0);
    if(n!=head+tensor_size(4,h)+4)return -3;
    uint32_t crc=~0u;
    for(unsigned i=0;i<n-4;i++){
        crc^=bytes[i];
        for(int b=0;b<8;b++)crc=(crc>>1)^((0u-(crc&1u))&0xedb88320u);
    }
    if(~crc!=le32(bytes+n-4)||!valid_tensor(bytes+10,rows)||!valid_tensor(bytes+head,4)||
       (kind==2&&!valid_tensor(bytes+next,rows)))return -4;
    width=h;architecture=kind;head_offset=head;recurrent_offset=next;reset();return 0;
}
