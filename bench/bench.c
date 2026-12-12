#include <mlc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Compare builds with identical deterministic data. All setup is untimed. */
enum { K=70, H=8, T=16, R=3*H, D=32, B=16, N=K*D+D, G=R*(K+H+2), P=N>G ? N:G };
typedef struct { float w[P],m[P],v[P],g[P]; } params;
static params p;
static float x[T*K],trace[(5*T+1)*H],y[D],s[D],target[D];
static const mlc_adamw_config config={.001,.9,.999,1e-8,.01,MLC_ADAMW_FLOAT};
static unsigned seed;
static double step;
static void fill(float *v,size_t n) {
    for (size_t i=0;i<n;++i) {
        seed=1664525u*seed+1013904223u;
        v[i]=((float)(seed>>8)/8388608.f-1.f)*.1f;
    }
}
static void check(int rc) {
    if (rc) {
        fprintf(stderr,"mlc error %d\n",rc);
        exit(EXIT_FAILURE);
    }
}
static double dense(int train,size_t k) {
    const mlc_dense l={k,D,p.w,p.w+D*k,MLC_SILU};
    if (!train) {
        check(mlc_dense_forward(&l,x,y,NULL));
        return y[0];
    }
    const size_t n=D*(k+1);
    memset(p.g,0,n*sizeof(float));
    float sum=0;
    for (size_t i=0;i<B;++i) {
        float loss;
        check(mlc_dense_forward(&l,x+i*k,y,s));
        check(mlc_huber(D,y,target,B*D,y,&loss));
        check(mlc_dense_backward(&l,x+i*k,y,s,NULL,p.g,p.g+D*k));
        sum+=loss;
    }
    check(mlc_adamw(&config,++step,1.,n,p.w,p.m,p.v,NULL,p.g));
    return sum;
}
static double recurrent(int train,size_t k) {
    const mlc_gru l={k,H,p.w,p.w+R*k,p.w+R*(k+H),p.w+R*(k+H+1)};
    const size_t n=R*(k+H+2),capacity=sizeof trace/sizeof *trace;
    check(mlc_gru_forward(&l,T,x,NULL,trace,capacity));
    const float *last=trace+5*T*H;
    if (!train) return last[0];
    float loss,dh[H];
    check(mlc_huber(H,last,target,H,dh,&loss));
    memset(p.g,0,n*sizeof(float));
    check(mlc_gru_backward(&l,T,x,trace,capacity,dh,p.g,p.g+R*k,p.g+R*(k+H),
                           p.g+R*(k+H+1),NULL));
    check(mlc_adamw(&config,++step,1.,n,p.w,p.m,p.v,NULL,p.g));
    return loss;
}
static int cmp(const void *a,const void *b) {
    const double x1=*(const double *)a,x2=*(const double *)b;
    return (x1>x2)-(x1<x2);
}
static void run(const char *name,double (*model)(int,size_t),size_t k,int train,size_t count) {
    memset(&p,0,sizeof p);
    seed=109;
    step=0;
    fill(p.w,P);
    fill(x,T*K);
    fill(target,D);
    double samples[21],sum=0;
    for (int r=-1;r<21;++r) {
        clock_t begin=clock();
        for (size_t j=0;j<count;++j) sum+=model(train,k);
        clock_t end=clock();
        if (begin==(clock_t)-1 || end<=begin) {
            fputs("Clock resolution insufficient\n",stderr);
            exit(EXIT_FAILURE);
        }
        if (r>=0) samples[r]=1e9*((double)end-(double)begin)/(CLOCKS_PER_SEC*(double)count);
    }
    qsort(samples,21,sizeof(double),cmp);
    printf("%-5s %2zu %-7s n=%zu p50=%.1f ns p95=%.1f ns checksum=%.15g\n",
           name,k,train ? "train":"predict",count,samples[10],samples[19],sum);
}
int main(void) {
    printf("mlc %s, 21 samples per case\n",mlc_version());
    for (int train=0;train<=1;++train) {
        run("dense",dense,24,train,train ? 1500:50000);
        run("dense",dense,32,train,train ? 1300:40000);
        run("gru",recurrent,14,train,train ? 1200:5000);
        run("gru",recurrent,70,train,train ? 450:2000);
    }
    return EXIT_SUCCESS;
}
