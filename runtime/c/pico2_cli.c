#include "pico2_rt.h"
#include <stdio.h>
#include <string.h>
int main(int argc,char **argv){
    if(argc!=2 && argc!=3)return 2;
    int mode=0;
    if(argc==3){
        if(strcmp(argv[2],"--memory")==0)mode=1;
        else if(strcmp(argv[2],"--gated")==0)mode=2;
        else return 2;
    }
    memory_reset();
    FILE *f=fopen(argv[1],"rb");
    if(!f)return 2;
    size_t n=fread(model_buffer(),1,P2_CAP,f);
    int ok=!ferror(f) && fgetc(f)==EOF;
    fclose(f);
    if(!ok || load((unsigned)n))return 3;
    for(;;){
        for(int j=0;j<55;j++)if(scanf("%f",observation()+j)!=1)return j?4:0;
        if(mode)memory_observe(observation(),mode==2);
        printf("%d\n",step());
    }
}
