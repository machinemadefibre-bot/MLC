#include "internal.h"

static int shape(const mlc_dense *p) {
    if (!p || !p->inputs || !p->outputs || !p->weights ||
        (p->flags&~7u) || (p->flags&3u)==3u) return MLC_INVALID;
    if (p->outputs>SIZE_MAX/sizeof(float)/p->inputs) return MLC_OVERFLOW;
    return MLC_OK;
}

int mlc_dense_forward(const mlc_dense *layer, const float *x, float *y, float *slope) {
    int rc=shape(layer);
    if (rc) return rc;
    const mlc_dense l=*layer;
    const size_t rows=l.outputs,cols=l.inputs;
    const mlc_span buffers[]={
        {y,MLC_BYTES(rows)},{slope,slope ? MLC_BYTES(rows):0},
        {x,MLC_BYTES(cols)},{l.weights,MLC_BYTES(rows*cols)},
        {l.bias,l.bias ? MLC_BYTES(rows):0},{layer,sizeof *layer}
    };
    rc=MLC_CHECK(buffers,2);
    if (rc) return rc;
    mlc_mv(rows,cols,l.weights,l.bias,x,y,l.flags&MLC_BIAS_LAST);
    const unsigned activation=l.flags&3u;
    if (activation==MLC_LINEAR) {
        if (slope) for (size_t i=0;i<rows;++i) slope[i]=1.f;
    } else {
        for (size_t i=0;i<rows;++i) {
            const float z=y[i],s=mlc_sigmoid(z);
            y[i]=z*s;
            if (slope) slope[i]=activation==MLC_SILU_ALT ? s+y[i]*(1.f-s):s*(1.f+z*(1.f-s));
        }
    }
    return MLC_OK;
}

int mlc_dense_backward(const mlc_dense *layer, const float *x, const float *dy,
    const float *slope, float *dx, float *dw, float *db) {
    int rc=shape(layer);
    if (rc) return rc;
    const mlc_dense l=*layer;
    const size_t rows=l.outputs,cols=l.inputs;
    const mlc_span buffers[]={
        {dx,dx ? MLC_BYTES(cols):0},{dw,dw ? MLC_BYTES(rows*cols):0},{db,db ? MLC_BYTES(rows):0},
        {dy,MLC_BYTES(rows)},{slope,slope ? MLC_BYTES(rows):0},{x,x || dw ? MLC_BYTES(cols):0},
        {l.weights,MLC_BYTES(rows*cols)},{l.bias,l.bias ? MLC_BYTES(rows):0},{layer,sizeof *layer}
    };
    rc=MLC_CHECK(buffers,3);
    if (rc) return rc;
    for (size_t i=0;i<rows;++i) {
        const float d=slope ? dy[i]*slope[i]:dy[i];
        if (db) db[i]+=d;
        if (dw) mlc_add(dw+i*cols,x,d,cols);
        if (dx) mlc_add(dx,l.weights+i*cols,d,cols);
    }
    return MLC_OK;
}
