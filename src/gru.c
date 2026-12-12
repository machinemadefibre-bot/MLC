#include "internal.h"

int mlc_gru_trace_size(size_t steps, size_t state, size_t *elements) {
    if (!state || !elements) return MLC_INVALID;
    const size_t limit=SIZE_MAX/sizeof(float)/state;
    if (!limit || steps>(limit-1)/5) return MLC_OVERFLOW;
    *elements=(5*steps+1)*state;
    return MLC_OK;
}

static int shape(const mlc_gru *p, size_t t, size_t capacity, size_t *n) {
    if (!p || !p->inputs) return MLC_INVALID;
    int rc=mlc_gru_trace_size(t,p->state,n);
    if (rc) return rc;
    const size_t limit=SIZE_MAX/sizeof(float);
    if (3*p->state>limit/p->inputs || 3*p->state>limit/p->state || t>limit/p->inputs)
        return MLC_OVERFLOW;
    return *n>capacity ? MLC_SHORT:MLC_OK;
}

#ifdef MLC_AVX
static MLC_AVX size_t project_steps8(const mlc_gru *l, size_t steps, const float *x, float *y) {
    const size_t k=l->inputs,stride=5*l->state,rows=3*l->state;
    enum { TILE=128 };
    size_t t=0;
    for (;t+8<=steps;t+=8) {
        for (size_t col=0;col<k;col+=TILE) {
            size_t n=k-col<TILE ? k-col:TILE;
            __m256 packed[TILE];
            const float *in=x+t*k+col;
            size_t j=0;
            for (;j+4<=n;j+=4) mlc_columns8(packed+j,in+j,k);
            for (;j<n;++j) {
                const float *p=in+j;
                packed[j]=_mm256_set_ps(p[7*k],p[6*k],p[5*k],p[4*k],p[3*k],p[2*k],p[k],p[0]);
            }
            for (size_t i=0;i+4<=rows;i+=4) {
                float *dst=y+t*stride+i;
                __m256 z[4]={0},r[4];
                if (col) mlc_columns8(z,dst,stride);
                const float *w=l->wi+i*k+col;
                for (j=0;j<n;++j)
                    for (size_t s=0;s<4;++s) z[s]+=packed[j]*w[s*k+j];
                if (col+n==k)
                    for (size_t s=0;s<4;++s) z[s]+=l->bi[i+s];
                mlc_transpose8(r,z);
                for (size_t s=0;s<4;++s)
                    _mm256_storeu2_m128(dst+(s+4)*stride,dst+s*stride,r[s]);
            }
        }
        for (size_t i=rows/4*4;i<rows;++i)
            for (size_t s=0;s<8;++s)
                y[(t+s)*stride+i]=mlc_dot(0,l->wi+i*k,x+(t+s)*k,k)+l->bi[i];
    }
    return t;
}
#endif

/* Input projections are independent of the recurrent state. Pack four or eight
 * time steps into lanes and reuse their columns across output rows. The
 * reduction for every lane still runs strictly in increasing column order. */
static void project(const mlc_gru *l, size_t steps, const float *x, float *y) {
    const size_t h=l->state,k=l->inputs,stride=5*h;
    size_t t=0;
#ifdef MLC_AVX
    if (steps>=8 && h>=2 && __builtin_cpu_supports("avx"))
        t=project_steps8(l,steps,x,y);
#endif
#ifdef MLC_SSE2
    enum { TILE=128 };
    for (;t+4<=steps;t+=4) {
        float *base=y+t*stride;
        const float *in=x+t*k;
        for (size_t col=0;col<k;col+=TILE) {
            const size_t n=k-col<TILE ? k-col:TILE;
            __m128 packed[TILE];
            size_t j=0;
            for (;j+4<=n;j+=4) {
                const float *p=in+col+j;
                __m128 a=_mm_loadu_ps(p),b=_mm_loadu_ps(p+k);
                __m128 c=_mm_loadu_ps(p+2*k),d=_mm_loadu_ps(p+3*k);
                _MM_TRANSPOSE4_PS(a,b,c,d);
                packed[j]=a; packed[j+1]=b; packed[j+2]=c; packed[j+3]=d;
            }
            for (;j<n;++j) {
                const float *p=in+col+j;
                packed[j]=_mm_set_ps(p[3*k],p[2*k],p[k],p[0]);
            }
            for (size_t i=0;i+4<=3*h;i+=4) {
                float *dst=base+i;
                __m128 a=_mm_setzero_ps(),b=a,c=a,d=a;
                if (col) {
                    a=_mm_loadu_ps(dst); b=_mm_loadu_ps(dst+stride);
                    c=_mm_loadu_ps(dst+2*stride); d=_mm_loadu_ps(dst+3*stride);
                    _MM_TRANSPOSE4_PS(a,b,c,d);
                }
                const float *w=l->wi+i*k+col;
                for (j=0;j<n;++j) {
                    a=_mm_add_ps(a,_mm_mul_ps(_mm_set1_ps(w[j]),packed[j]));
                    b=_mm_add_ps(b,_mm_mul_ps(_mm_set1_ps(w[k+j]),packed[j]));
                    c=_mm_add_ps(c,_mm_mul_ps(_mm_set1_ps(w[2*k+j]),packed[j]));
                    d=_mm_add_ps(d,_mm_mul_ps(_mm_set1_ps(w[3*k+j]),packed[j]));
                }
                _MM_TRANSPOSE4_PS(a,b,c,d);
                if (col+n==k) {
                    const __m128 bias=_mm_loadu_ps(l->bi+i);
                    a=_mm_add_ps(a,bias); b=_mm_add_ps(b,bias);
                    c=_mm_add_ps(c,bias); d=_mm_add_ps(d,bias);
                }
                _mm_storeu_ps(dst,a); _mm_storeu_ps(dst+stride,b);
                _mm_storeu_ps(dst+2*stride,c); _mm_storeu_ps(dst+3*stride,d);
            }
        }
        const size_t done=3*h/4*4;
        if (done<3*h) for (size_t j=0;j<4;++j)
            mlc_mv(3*h-done,k,l->wi+done*k,l->bi+done,in+j*k,base+j*stride+done,1);
    }
#endif
    for (;t<steps;++t) mlc_mv(3*h,k,l->wi,l->bi,x+t*k,y+t*stride,1);
}

/* The trace consists of the initial state followed by one (r,z,n,a,h)
 * tuple per step. a retains the recurrent affine for the new gate. */
int mlc_gru_forward(const mlc_gru *layer, size_t steps, const float *x,
                    const float *initial, float *trace, size_t capacity) {
    size_t n;
    int rc=shape(layer,steps,capacity,&n);
    if (rc) return rc;
    const size_t h=layer->state,k=layer->inputs;
    const mlc_span buffers[]={
        {trace,MLC_BYTES(n)},{initial,initial ? MLC_BYTES(h):0},{x,MLC_BYTES(steps*k)},
        {layer->wi,MLC_BYTES(3*h*k)},{layer->wh,MLC_BYTES(3*h*h)},
        {layer->bi,MLC_BYTES(3*h)},{layer->bh,MLC_BYTES(3*h)},{layer,sizeof *layer}
    };
    rc=MLC_CHECK(buffers,1);
    if (rc) return rc;
    if (initial) memcpy(trace,initial,MLC_BYTES(h));
    else memset(trace,0,MLC_BYTES(h));
    project(layer,steps,x,trace+h);
    for (size_t t=0;t<steps;++t) {
        float *prev=trace+t*5*h,*r=prev+h,*z=r+h,*v=z+h,*a=v+h,*out=a+h;
        for (size_t gate=0;gate<2;++gate) {
            float *s=r+gate*h;
            mlc_mv(h,h,layer->wh+gate*h*h,layer->bh+gate*h,prev,a,1);
            for (size_t i=0;i<h;++i) s[i]=mlc_sigmoid(s[i]+a[i]);
        }
        mlc_mv(h,h,layer->wh+2*h*h,layer->bh+2*h,prev,a,1);
        for (size_t i=0;i<h;++i) {
            v[i]=tanhf(v[i]+r[i]*a[i]);
            out[i]=v[i]+z[i]*(prev[i]-v[i]);
        }
    }
    return MLC_OK;
}

int mlc_gru_backward(const mlc_gru *layer, size_t steps, const float *x,
    float *trace, size_t capacity, float *dh, float *dwi, float *dwh,
    float *dbi, float *dbh, float *dx) {
    size_t n;
    int rc=shape(layer,steps,capacity,&n);
    if (rc) return rc;
    const size_t h=layer->state,k=layer->inputs;
    const mlc_span buffers[]={
        {trace,MLC_BYTES(n)},{dh,MLC_BYTES(h)},{dwi,MLC_BYTES(3*h*k)},{dwh,MLC_BYTES(3*h*h)},
        {dbi,MLC_BYTES(3*h)},{dbh,MLC_BYTES(3*h)},{dx,dx ? MLC_BYTES(steps*k):0},
        {x,MLC_BYTES(steps*k)},{layer->wi,MLC_BYTES(3*h*k)},{layer->wh,MLC_BYTES(3*h*h)},
        {layer->bi,MLC_BYTES(3*h)},{layer->bh,MLC_BYTES(3*h)},{layer,sizeof *layer}
    };
    rc=MLC_CHECK(buffers,7);
    if (rc) return rc;
    for (size_t t=steps;t--!=0;) {
        float *prev=trace+t*5*h,*r=prev+h,*z=r+h,*v=z+h,*a=v+h,*back=a+h;
        /* The forward values for this step are dead after this loop.
         * Reuse the five rows for dR, dZ, dN, dN*R and dH(t-1). */
        for (size_t i=0;i<h;++i) {
            const float dn=dh[i]*(1.f-z[i])*(1.f-v[i]*v[i]);
            const float dr=dn*a[i]*r[i]*(1.f-r[i]);
            back[i]=dh[i]*z[i];
            a[i]=dn*r[i];
            z[i]=dh[i]*(prev[i]-v[i])*z[i]*(1.f-z[i]);
            r[i]=dr;
            v[i]=dn;
        }
        for (size_t j=0;j<3*h;++j) {
            const float di=r[j],dr=j<2*h ? di:a[j-2*h];
            dbi[j]+=di;
            dbh[j]+=dr;
            mlc_add(dwi+j*k,x+t*k,di,k);
            mlc_add(dwh+j*h,prev,dr,h);
            mlc_add(back,layer->wh+j*h,dr,h);
            if (dx) mlc_add(dx+t*k,layer->wi+j*k,di,k);
        }
        memcpy(dh,back,MLC_BYTES(h));
    }
    return MLC_OK;
}
