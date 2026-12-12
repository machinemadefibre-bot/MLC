#include <mlc.h>
#include <stdio.h>
#include <stdlib.h>

static void check(int status) {
    if (status!=MLC_OK) {
        fprintf(stderr,"mlc error %d\n",status);
        exit(EXIT_FAILURE);
    }
}

int main(void) {
    const float x[]={-2.f,-1.f,0.f,1.f,2.f},target[]={-5.f,-3.f,-1.f,1.f,3.f};
    const size_t count=sizeof x/sizeof *x;
    float parameters[2]={0},first[2]={0},second[2]={0};
    const mlc_dense model={1,1,parameters,parameters+1,MLC_LINEAR};
    const mlc_adamw_config optimizer={.05,.9,.999,1e-8,0,MLC_ADAMW_FLOAT};
    for (unsigned step=1;step<=300;++step) {
        float gradient[2]={0};
        for (size_t i=0;i<count;++i) {
            float y,dy,loss;
            check(mlc_dense_forward(&model,x+i,&y,NULL));
            check(mlc_huber(1,&y,target+i,(float)count,&dy,&loss));
            check(mlc_dense_backward(&model,x+i,&dy,NULL,NULL,gradient,gradient+1));
        }
        check(mlc_adamw(&optimizer,step,1.,2,parameters,first,second,NULL,gradient));
    }
    const float query=3.f;
    float y;
    check(mlc_dense_forward(&model,&query,&y,NULL));
    printf("w=%.5f b=%.5f y(3)=%.5f\n",parameters[0],parameters[1],y);
    return EXIT_SUCCESS;
}
