#include "pico2_rt.h"
/* Optional 60-step navigation filter. Coordinates are relative to episode start. */
#define SIDE 135
static int8_t evidence[2][SIDE*SIDE],previous[25];
static int centre,have_previous,detected;
static int cap(int x,int limit){return x>limit?limit:(x< -limit?-limit:x);}
static int offset(int i){return (i/5-2)*SIDE+i%5-2;}
static int score(int pos,const float *sensor){
    int total=0;
    for(int i=0;i<25;i++)total+=cap(evidence[0][pos+offset(i)],3)*(sensor[i]>.5f?1:-1);
    return total;
}
void memory_reset(void){
    centre=(SIDE/2)*SIDE+SIDE/2;have_previous=0;detected=0;
    for(unsigned c=0;c<2;c++)for(int i=0;i<SIDE*SIDE;i++)evidence[c][i]=0;
}
void memory_observe(float *obs,int gated){
    static const int dx[4]={0,0,-1,1},dy[4]={-1,1,0,0};
    int a=-1;
    for(int j=0;j<4;j++)if(obs[50+j]>.5f){a=j;break;}
    if(a>=0 && have_previous){
        int x=dx[a],y=dy[a],target=centre+y*SIDE+x;
        if(!detected){
            int sx=x,sy=y;
            if(previous[12+5*y+x])sx=sy=0;
            for(int i=0;i<25;i++){
                int u=i%5+sx,v=i/5+sy;
                if(u>=0 && u<5 && v>=0 && v<5 && previous[5*v+u]!=(obs[i]>.5f))detected=1;
            }
        }
        if(target%SIDE>=2 && target%SIDE<SIDE-2 && target/SIDE>=2 && target/SIDE<SIDE-2 &&
           score(target,obs)-score(centre,obs)>=cap(evidence[0][target],5))centre=target;
    }
    for(int i=0;i<25;i++)previous[i]=obs[i]>.5f;
    have_previous=1;
    for(int c=0;c<2;c++)for(int i=0;i<25;i++){
        int k=25*c+i,addr=centre+offset(i);
        int count=i==12?-12:cap(evidence[c][addr]+(obs[k]>.5f?1:-1),12);
        evidence[c][addr]=(int8_t)count;
        if(!gated || detected)obs[k]=(float)(count>0);
    }
}
