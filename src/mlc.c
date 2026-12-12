#include "internal.h"
#include <float.h>

unsigned mlc_abi_version(void) { return MLC_ABI_VERSION; }
const char *mlc_version(void) { return MLC_VERSION; }

int mlc_tensor_gather(const uint8_t *input, size_t length, size_t offset,
    const size_t *shape, const size_t *stride, size_t rank, size_t width,
    uint8_t *output, size_t capacity, size_t *required) {
    if (!width || !required) return MLC_INVALID;
    if (rank>SIZE_MAX/sizeof(size_t)) return MLC_OVERFLOW;
    const mlc_span axes[]={
        {required,sizeof *required},{shape,rank*sizeof(size_t)},{stride,rank*sizeof(size_t)}
    };
    int rc=MLC_CHECK(axes,1);
    if (rc) return rc;
    for (size_t i=0;i<rank;++i) {
        if (!shape[i]) {
            *required=0;
            return MLC_DENSE;
        }
    }
    /* Compute the maximum reachable offset and dense suffix before moving
     * any bytes. Singleton axes never change the address. */
    size_t elements=1,last=0,block=1,outer=rank;
    for (size_t i=rank;i--!=0;) {
        const size_t n=shape[i],step=stride[i];
        if (elements>SIZE_MAX/n || (n>1 && step>(SIZE_MAX-last)/(n-1))) return MLC_OVERFLOW;
        last+=(n-1)*step;
        elements*=n;
        if (outer==i+1 && (n==1 || step==block)) {
            block=elements;
            outer=i;
        }
    }
    if (elements>SIZE_MAX/width || last>(SIZE_MAX-width)/width) return MLC_OVERFLOW;
    const size_t bytes=elements*width,span=(last+1)*width;
    if (offset>length || span>length-offset) return MLC_SHORT;
    if (output) {
        if (capacity<bytes) return MLC_SHORT;
        const mlc_span buffers[]={
            {output,bytes},axes[0],axes[1],axes[2],{input,offset+span}
        };
        rc=MLC_CHECK(buffers,2);
        if (rc) return rc;
        size_t chunk_bytes=block*width;
        for (size_t chunk=0;chunk<elements/block;++chunk) {
            size_t index=0,flat=chunk;
            for (size_t i=outer;i--!=0;) {
                index+=(flat%shape[i])*stride[i];
                flat/=shape[i];
            }
            memcpy(output+chunk*chunk_bytes,input+offset+index*width,chunk_bytes);
        }
    }
    *required=bytes;
    return outer ? MLC_STRIDED:MLC_DENSE;
}

int mlc_normalize(size_t n, float *x, const float *mean, const float *scale) {
    if (n>SIZE_MAX/sizeof(float)) return MLC_OVERFLOW;
    const mlc_span buffers[]={{x,MLC_BYTES(n)},{mean,MLC_BYTES(n)},{scale,MLC_BYTES(n)}};
    int rc=MLC_CHECK(buffers,1);
    if (rc) return rc;
    for (size_t i=0;i<n;++i) {
        if (!isfinite(scale[i]) || scale[i]==0 || !isfinite((x[i]-mean[i])/scale[i]))
            return MLC_NUMERIC;
    }
    for (size_t i=0;i<n;++i) x[i]=(x[i]-mean[i])/scale[i];
    return MLC_OK;
}

#ifdef MLC_SSE2
static inline __m128 residual4(const float *prediction, const float *target) {
    const __m128 t=_mm_loadu_ps(target);
    const __m128 valid=_mm_cmple_ps(_mm_andnot_ps(_mm_set1_ps(-0.f),t),_mm_set1_ps(FLT_MAX));
    return _mm_sub_ps(_mm_and_ps(valid,_mm_loadu_ps(prediction)),_mm_and_ps(valid,t));
}
#endif

int mlc_huber(size_t n, const float *prediction, const float *target, float divisor,
              float *gradient, float *loss) {
    if (n>SIZE_MAX/sizeof(float)) return MLC_OVERFLOW;
    if (!(divisor>0) || !isfinite(divisor)) return MLC_INVALID;
    const mlc_span buffers[]={
        {gradient,MLC_BYTES(n)},{loss,sizeof *loss},{target,MLC_BYTES(n)},
        {prediction,prediction==gradient ? 0:MLC_BYTES(n)}
    };
    int rc=MLC_CHECK(buffers,2);
    if (rc) return rc;
    float sum=0;
    size_t i=0;
#ifdef MLC_SSE2
    /* Clipped gradients divided by a normal divisor cannot overflow.
     * Preserve scalar summation order and validate before publishing. */
    const __m128 one=_mm_set1_ps(1.f),half=_mm_set1_ps(.5f);
    if (divisor>=FLT_MIN) for (;i+4<=n;i+=4) {
        const __m128 d=residual4(prediction+i,target+i);
        const __m128 a=_mm_andnot_ps(_mm_set1_ps(-0.f),d);
        const __m128 small=_mm_cmplt_ps(a,one);
        const __m128 e=_mm_and_ps(small,a);
        const __m128 square=_mm_mul_ps(_mm_mul_ps(half,e),e);
        float terms[4];
        _mm_storeu_ps(terms,_mm_or_ps(square,_mm_andnot_ps(small,_mm_sub_ps(a,half))));
        for (size_t j=0;j<4;++j) sum+=terms[j];
    }
#endif
    for (;i<n;++i) {
        const float e=isfinite(target[i]) ? prediction[i]-target[i]:0.f;
        sum+=fabsf(e)<1.f ? .5f*e*e:fabsf(e)-.5f;
        if (divisor<1.f && !isfinite(fminf(fabsf(e),1.f)/divisor)) return MLC_NUMERIC;
    }
    if (!isfinite(sum)) return MLC_NUMERIC;
    i=0;
#ifdef MLC_SSE2
    for (;i+4<=n;i+=4) {
        const __m128 d=residual4(prediction+i,target+i);
        const __m128 g=_mm_min_ps(one,_mm_max_ps(_mm_set1_ps(-1.f),d));
        _mm_storeu_ps(gradient+i,_mm_div_ps(g,_mm_set1_ps(divisor)));
    }
#endif
    for (;i<n;++i) {
        const float e=isfinite(target[i]) ? prediction[i]-target[i]:0.f;
        gradient[i]=(e>1.f ? 1.f:e< -1.f ? -1.f:e)/divisor;
    }
    *loss=sum;
    return MLC_OK;
}

static int angle_loss(const float y[2], float target, float weight,
                      float gradient[2], float *loss, int use_float) {
    const mlc_span buffers[]={{gradient,MLC_BYTES(2)},{loss,sizeof *loss},{y,MLC_BYTES(2)}};
    int rc=MLC_CHECK(buffers,2);
    if (rc) return rc;
    double a,b,v;
    if (use_float) {
        const float norm=y[0]*y[0]+y[1]*y[1];
        if (!isfinite(norm) || norm==0.f) return MLC_NUMERIC;
        const float e=atan2f(y[0],y[1])-target;
        const float g=weight*sinf(e)/norm;
        a=y[1]*g;
        b=-y[0]*g;
        v=(1.f-cosf(e))*weight;
    } else {
        /* Float inputs can be squared without range loss in double. Half
         * the squared distance of two unit vectors avoids subtracting
         * nearly equal cosines and resolves tiny angular differences. */
        const double u=y[0],w=y[1],len=sqrt(u*u+w*w);
        if (!isfinite(len) || !len || !isfinite(target)) return MLC_NUMERIC;
        const double x=u/len,z=w/len,s=sin(target),c=cos(target);
        const double g=weight*(x*c-z*s)/len;
        a=z*g;
        b=-x*g;
        v=.5*weight*((x-s)*(x-s)+(z-c)*(z-c));
    }
    if (!(fabs(a)<=FLT_MAX && fabs(b)<=FLT_MAX && fabs(v)<=FLT_MAX)) return MLC_NUMERIC;
    gradient[0]=(float)a;
    gradient[1]=(float)b;
    *loss=(float)v;
    return MLC_OK;
}

int mlc_angle_loss(const float y[2], float target, float weight,
                   float gradient[2], float *loss) {
    return angle_loss(y,target,weight,gradient,loss,0);
}

int mlc_angle_loss_f32(const float y[2], float target, float weight,
                       float gradient[2], float *loss) {
    return angle_loss(y,target,weight,gradient,loss,1);
}
