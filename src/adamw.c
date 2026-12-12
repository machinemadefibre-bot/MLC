#include "internal.h"
#include <float.h>

typedef struct {
    double rate, correction, retain, gradient_scale, new_first, new_second;
} coefficients;

/* A moment that rounded to zero may still matter after bias correction.
 * Only revisit such lanes. Keep harmless underflow when the final float
 * weight is unchanged. Exact cancellation of signed terms is legitimate. */
static int loses_update(const mlc_adamw_config *c, const coefficients *p,
    float w, float m, float v, float g, float wi, float mi, float hi) {
    const double d=g*p->gradient_scale;
    const int lost_first=mi==0.f && m==0.f && d!=0.;
    const int lost_second=hi==0.f && (d!=0. || (v>0.f && c->beta2!=0.));
    if (!lost_first && !lost_second) return 0;
    const double moment=lost_first ? p->new_first*d:mi;
    const double rms=lost_second ?
        hypot(sqrt(v)*sqrt(c->beta2)/p->correction,d*(sqrt(p->new_second)/p->correction)):
        sqrt(hi)/p->correction;
    if (c->flags==MLC_ADAMW_MIXED)
        return (float)(w*p->retain-p->rate*moment/(rms+c->epsilon))!=wi;
    const float numerator=(float)((float)p->rate*moment);
    const float denominator=(float)rms+(float)c->epsilon;
    return w*(float)p->retain-numerator/denominator!=wi;
}

#ifdef MLC_SSE2
/* Convert half a register at a time. Keep the float rounding of the saved
 * moments before the weight update, including in mixed precision. */
static inline __m128d widen(__m128 v, unsigned hi) {
    return _mm_cvtps_pd(hi ? _mm_movehl_ps(v,v):v);
}
static inline __m128 narrow(__m128d a, __m128d b) {
    return _mm_movelh_ps(_mm_cvtpd_ps(a),_mm_cvtpd_ps(b));
}
static inline __m128 finite4(__m128 x) {
    return _mm_cmple_ps(_mm_andnot_ps(_mm_set1_ps(-0.f),x),_mm_set1_ps(FLT_MAX));
}
#endif

#ifdef MLC_AVX
/* Eight independent float updates. The existing precise checker resumes
 * at the first block with non-finite, negative or lost-moment candidates.
 * No output is published until validation of the full array succeeds. */
static MLC_AVX size_t update8(const mlc_adamw_config *c, const coefficients *p, size_t n,
    float *restrict w, float *restrict m, float *restrict v, float *restrict maxv,
    const float *g, int commit) {
    const __m256 zero=_mm256_setzero_ps(),sign=_mm256_set1_ps(-0.f);
    const __m256 limit=_mm256_set1_ps(FLT_MAX);
    const float b1=(float)p->new_first,b2=(float)p->new_second;
    size_t i=0;
    for (;i+8<=n;i+=8) {
        const __m256 w0=_mm256_loadu_ps(w+i),m0=_mm256_loadu_ps(m+i),v0=_mm256_loadu_ps(v+i);
        const __m256 g0=_mm256_loadu_ps(g+i),d=g0*(float)p->gradient_scale;
        const __m256 mi=c->flags==MLC_ADAMW_LERP ? m0+(d-m0)*b1 : m0*(float)c->beta1+b1*d;
        const __m256 vi=v0*(float)c->beta2+b2*d*d;
        const __m256 peak=maxv ? _mm256_loadu_ps(maxv+i):zero;
        const __m256 hi=maxv ? _mm256_max_ps(peak,vi):vi;
        const __m256 denom=_mm256_sqrt_ps(hi)/(float)p->correction+(float)c->epsilon;
        const __m256 wi=w0*(float)p->retain-((float)p->rate*mi)/denom;
        if (!commit) {
            __m256 ok=_mm256_cmp_ps(v0,zero,_CMP_GE_OQ);
            if (maxv) ok=_mm256_and_ps(ok,_mm256_and_ps(
                _mm256_cmp_ps(peak,zero,_CMP_GE_OQ),_mm256_cmp_ps(peak,limit,_CMP_LE_OQ)));
            ok=_mm256_and_ps(ok,_mm256_cmp_ps(_mm256_andnot_ps(sign,vi),limit,_CMP_LE_OQ));
            ok=_mm256_and_ps(ok,_mm256_cmp_ps(_mm256_andnot_ps(sign,mi),limit,_CMP_LE_OQ));
            ok=_mm256_and_ps(ok,_mm256_cmp_ps(_mm256_andnot_ps(sign,wi),limit,_CMP_LE_OQ));
            const __m256 missing_v=_mm256_and_ps(_mm256_cmp_ps(hi,zero,_CMP_EQ_OQ),
                _mm256_cmp_ps(_mm256_or_ps(g0,v0),zero,_CMP_NEQ_UQ));
            const __m256 missing_m=_mm256_and_ps(_mm256_cmp_ps(_mm256_or_ps(mi,m0),zero,_CMP_EQ_OQ),
                _mm256_cmp_ps(g0,zero,_CMP_NEQ_UQ));
            if (_mm256_movemask_ps(_mm256_andnot_ps(_mm256_or_ps(missing_v,missing_m),ok))!=255)
                break;
        } else {
            _mm256_storeu_ps(w+i,wi);
            _mm256_storeu_ps(m+i,mi);
            _mm256_storeu_ps(v+i,vi);
            if (maxv) _mm256_storeu_ps(maxv+i,hi);
        }
    }
    return i;
}
#endif

static int update(const mlc_adamw_config *c, const coefficients *p, size_t n,
    float *restrict w, float *restrict m, float *restrict v, float *restrict maxv,
    const float *g, int commit) {
    size_t i=0;
#ifdef MLC_AVX
    if (c->flags!=MLC_ADAMW_MIXED && n>=8 && __builtin_cpu_supports("avx"))
        i=update8(c,p,n,w,m,v,maxv,g,commit);
#endif
#ifdef MLC_SSE2
    for (;i+4<=n;i+=4) {
        const __m128 w0=_mm_loadu_ps(w+i),m0=_mm_loadu_ps(m+i),v0=_mm_loadu_ps(v+i);
        const __m128 g0=_mm_loadu_ps(g+i),peak=maxv ? _mm_loadu_ps(maxv+i):_mm_setzero_ps();
        __m128 wi,mi,vi,hi;
        if (c->flags==MLC_ADAMW_MIXED) {
            __m128d mm[2],vv[2],ww[2];
            for (unsigned j=0;j<2;++j) {
                const __m128d d=_mm_mul_pd(widen(g0,j),_mm_set1_pd(p->gradient_scale));
                mm[j]=_mm_add_pd(_mm_mul_pd(widen(m0,j),_mm_set1_pd(c->beta1)),
                                 _mm_mul_pd(d,_mm_set1_pd(p->new_first)));
                vv[j]=_mm_add_pd(_mm_mul_pd(widen(v0,j),_mm_set1_pd(c->beta2)),
                                 _mm_mul_pd(_mm_mul_pd(d,_mm_set1_pd(p->new_second)),d));
            }
            mi=narrow(mm[0],mm[1]);
            vi=narrow(vv[0],vv[1]);
            hi=maxv ? _mm_max_ps(peak,vi):vi;
            for (unsigned j=0;j<2;++j) {
                const __m128d denom=_mm_add_pd(_mm_div_pd(_mm_sqrt_pd(widen(hi,j)),
                                              _mm_set1_pd(p->correction)),_mm_set1_pd(c->epsilon));
                const __m128d move=_mm_div_pd(_mm_mul_pd(_mm_set1_pd(p->rate),widen(mi,j)),denom);
                ww[j]=_mm_sub_pd(_mm_mul_pd(widen(w0,j),_mm_set1_pd(p->retain)),move);
            }
            wi=narrow(ww[0],ww[1]);
        } else {
            const __m128 d=_mm_mul_ps(g0,_mm_set1_ps((float)p->gradient_scale));
            const __m128 b1=_mm_set1_ps((float)p->new_first),b2=_mm_set1_ps((float)p->new_second);
            mi=c->flags==MLC_ADAMW_LERP ? _mm_add_ps(m0,_mm_mul_ps(_mm_sub_ps(d,m0),b1)):
                _mm_add_ps(_mm_mul_ps(m0,_mm_set1_ps((float)c->beta1)),_mm_mul_ps(b1,d));
            vi=_mm_add_ps(_mm_mul_ps(v0,_mm_set1_ps((float)c->beta2)),_mm_mul_ps(_mm_mul_ps(b2,d),d));
            hi=maxv ? _mm_max_ps(peak,vi):vi;
            const __m128 denom=_mm_add_ps(_mm_div_ps(_mm_sqrt_ps(hi),_mm_set1_ps((float)p->correction)),
                                          _mm_set1_ps((float)c->epsilon));
            const __m128 move=_mm_div_ps(_mm_mul_ps(_mm_set1_ps((float)p->rate),mi),denom);
            wi=_mm_sub_ps(_mm_mul_ps(w0,_mm_set1_ps((float)p->retain)),move);
        }
        if (!commit) {
            __m128 ok=_mm_and_ps(_mm_cmpge_ps(v0,_mm_setzero_ps()),finite4(vi));
            if (maxv) ok=_mm_and_ps(ok,_mm_and_ps(_mm_cmpge_ps(peak,_mm_setzero_ps()),finite4(peak)));
            ok=_mm_and_ps(ok,_mm_and_ps(finite4(mi),finite4(wi)));
            if (_mm_movemask_ps(ok)!=15) return MLC_NUMERIC;
            const __m128 zero=_mm_setzero_ps();
            const __m128 missing_v=_mm_and_ps(_mm_cmpeq_ps(hi,zero),
                _mm_or_ps(_mm_cmpneq_ps(g0,zero),_mm_cmpneq_ps(v0,zero)));
            const __m128 missing_m=_mm_and_ps(_mm_cmpeq_ps(mi,zero),
                _mm_and_ps(_mm_cmpeq_ps(m0,zero),_mm_cmpneq_ps(g0,zero)));
            const int mask=_mm_movemask_ps(_mm_or_ps(missing_v,missing_m));
            if (mask) {
                float nw[4],nm[4],nh[4];
                _mm_storeu_ps(nw,wi); _mm_storeu_ps(nm,mi); _mm_storeu_ps(nh,hi);
                for (unsigned j=0;j<4;++j) if (mask&(1<<j)) {
                    const size_t k=i+j;
                    if (loses_update(c,p,w[k],m[k],v[k],g[k],nw[j],nm[j],nh[j])) return MLC_NUMERIC;
                }
            }
        } else {
            _mm_storeu_ps(w+i,wi);
            _mm_storeu_ps(m+i,mi);
            _mm_storeu_ps(v+i,vi);
            if (maxv) _mm_storeu_ps(maxv+i,hi);
        }
    }
#endif
    for (;i<n;++i) {
        float wi,mi,vi,hi;
        if (c->flags==MLC_ADAMW_MIXED) {
            const double d=g[i]*p->gradient_scale;
            mi=(float)(c->beta1*m[i]+p->new_first*d);
            vi=(float)(c->beta2*v[i]+p->new_second*d*d);
            hi=maxv && maxv[i]>vi ? maxv[i]:vi;
            const double move=p->rate*mi/(sqrt(hi)/p->correction+c->epsilon);
            wi=(float)(w[i]*p->retain-move);
        } else {
            const float d=g[i]*(float)p->gradient_scale;
            const float b1=(float)p->new_first,b2=(float)p->new_second;
            mi=c->flags==MLC_ADAMW_LERP ? m[i]+(d-m[i])*b1:(float)c->beta1*m[i]+b1*d;
            vi=(float)c->beta2*v[i]+b2*d*d;
            hi=maxv && maxv[i]>vi ? maxv[i]:vi;
            const float move=(float)p->rate*mi/(sqrtf(hi)/(float)p->correction+(float)c->epsilon);
            wi=w[i]*(float)p->retain-move;
        }
        if (!commit) {
            if (!(v[i]>=0) || (maxv && (!(maxv[i]>=0) || !isfinite(maxv[i]))) ||
                !isfinite(mi) || !isfinite(vi) || !isfinite(wi)) return MLC_NUMERIC;
            if ((!hi || !mi) && loses_update(c,p,w[i],m[i],v[i],g[i],wi,mi,hi)) return MLC_NUMERIC;
        } else {
            w[i]=wi;
            m[i]=mi;
            v[i]=vi;
            if (maxv) maxv[i]=hi;
        }
    }
    return MLC_OK;
}

/* Avoid subtracting an almost unit retention coefficient from one when
 * the caller supplied a very small new-sample coefficient directly. */
static double correction(double coefficient, double step, unsigned complements) {
    if (!complements) return 1.-pow(coefficient,step);
    return coefficient==1. ? 1.:-expm1(step*log1p(-coefficient));
}

int mlc_adamw(const mlc_adamw_config *config, double step, double grad_scale, size_t n,
    float *weights, float *first, float *second, float *maximum, const float *gradient) {
    if (!config || !(step>=1.) || !isfinite(step) || !isfinite(grad_scale)) return MLC_INVALID;
    if (n>SIZE_MAX/sizeof(float)) return MLC_OVERFLOW;
    const mlc_span buffers[]={
        {weights,MLC_BYTES(n)},{first,MLC_BYTES(n)},{second,MLC_BYTES(n)},
        {maximum,maximum ? MLC_BYTES(n):0},{gradient,MLC_BYTES(n)},{config,sizeof *config}
    };
    int rc=MLC_CHECK(buffers,4);
    if (rc) return rc;
    mlc_adamw_config c=*config;
    const unsigned complements=c.flags&MLC_ADAMW_COMPLEMENTS;
    if (complements) {
        if (!(c.beta1>0. && c.beta1<=1.) || !(c.beta2>0. && c.beta2<=1.)) return MLC_INVALID;
        c.flags^=MLC_ADAMW_COMPLEMENTS;
        c.beta1=1.-config->beta1;
        c.beta2=1.-config->beta2;
    } else if (!(c.beta1>=0. && c.beta1<1.) || !(c.beta2>=0. && c.beta2<1.)) return MLC_INVALID;
    if (!(c.lr>=0.) || !(c.epsilon>0.) || !isfinite(c.epsilon) || !isfinite(c.decay) || !isfinite(c.lr) ||
        c.flags>MLC_ADAMW_LERP) return MLC_INVALID;
    const coefficients p={c.lr/correction(config->beta1,step,complements),
                          sqrt(correction(config->beta2,step,complements)),
                          1.-c.lr*c.decay,grad_scale,
                          complements ? config->beta1:1.-c.beta1,
                          complements ? config->beta2:1.-c.beta2};
    if (!isfinite(p.rate) || !isfinite(p.retain) || !(p.correction>0.) ||
        (c.flags!=MLC_ADAMW_MIXED && (p.rate>FLT_MAX || fabs(p.retain)>FLT_MAX ||
        c.epsilon>FLT_MAX || (float)c.epsilon==0.f || fabs(grad_scale)>FLT_MAX)))
        return MLC_NUMERIC;
    /* Validate all proposed values before publishing any moment or weight. */
    rc=update(&c,&p,n,weights,first,second,maximum,gradient,0);
    if (rc) return rc;
    return update(&c,&p,n,weights,first,second,maximum,gradient,1);
}
