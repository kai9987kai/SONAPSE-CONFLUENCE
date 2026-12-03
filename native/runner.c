/* Fixed-shape C99 inference for a trusted, generated, embedded FP32 model. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "model.h"

static void step(const float x[D], float h[H], float logits[K]) {
    float next[H];
    for (int j=0; j<H; ++j) {
        float sum=bh[j];
        for (int i=0; i<D; ++i) sum+=x[i]*Wx[i*H+j];
        for (int i=0; i<H; ++i) sum+=h[i]*Wh[i*H+j];
        next[j]=tanhf(sum);
    }
    memcpy(h,next,sizeof(next));
    for (int j=0; j<K; ++j) {
        float sum=bo[j];
        for (int i=0; i<H; ++i) sum+=h[i]*Wo[i*K+j];
        logits[j]=sum;
    }
}

int main(int argc,char **argv) {
    float x[D]={0},h[H]={0},out[K];
    if (argc==2 && strcmp(argv[1],"--benchmark")==0) {
        const int repeats=100000;
        const clock_t start=clock();
        for (int i=0; i<repeats; ++i) {
            x[i%D]=(float)(i%11)/11.0f;
            step(x,h,out);
        }
        printf("%.9g %.9g\n",(double)(clock()-start)/CLOCKS_PER_SEC/repeats,out[0]);
        return 0;
    }
    int reset;
    while (scanf("%d",&reset)==1) {
        if(reset) memset(h,0,sizeof(h));
        for (int i=0;i<D;++i) if(scanf("%f",x+i)!=1 || !isfinite(x[i])) return 2;
        step(x,h,out);
        for (int i=0;i<K;++i) printf("%.9g ",out[i]);
        puts("");
    }
    return ferror(stdin)?1:0;
}
