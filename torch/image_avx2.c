#include "graph_internal.h"
#include <immintrin.h>
#include <string.h>

/* MAXPS preserves the second operand for equal values and unordered
 * comparisons. Restore NaNs from the first operand as well. */
static inline __m256 peak(__m256 newer, __m256 older) {
    return _mm256_blendv_ps(_mm256_max_ps(newer,older),newer,
                            _mm256_cmp_ps(newer,newer,_CMP_UNORD_Q));
}

static inline __m256 row_peak(const float *p) {
    __m256 x = _mm256_loadu_ps(p), y = _mm256_loadu_ps(p+8);
    __m256 left = _mm256_shuffle_ps(x,y,_MM_SHUFFLE(2,0,2,0));
    __m256 mid = _mm256_shuffle_ps(x,y,_MM_SHUFFLE(3,1,3,1));
    __m256 right = _mm256_shuffle_ps(_mm256_loadu_ps(p+1),_mm256_loadu_ps(p+9),
                                     _MM_SHUFFLE(3,1,3,1));
    return peak(right,peak(mid,left));
}

void mg_max_avx2(void *context, size_t begin, size_t end) {
    const mg_step *s = context;
    const mg_axis *a = s->axis, *b = a+1;
    size_t w = b->input, last = b->output-8;
    float *y = s->y->data + begin*a->output*b->output;
    for (size_t i=begin; i<end; ++i) {
        for (size_t r=0; r<a->output; ++r, y+=b->output) {
            const float *x = s->x->data + (i*a->input+r*a->stride)*w;
            /* Anchor the final vector to the last valid window. */
            for (size_t j=0;; j = j+8<last ? j+8 : last) {
                const float *p = x+2*j;
                __m256 v = peak(row_peak(p+2*w),peak(row_peak(p+w),row_peak(p)));
                v = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v),_MM_SHUFFLE(3,1,2,0)));
                _mm256_storeu_ps(y+j,v);
                if (j==last) break;
            }
        }
    }
}

/* A worker consumes a small panel of neighboring positions. Four output
 * channels share each input vector. Keep both pre- and post-ReLU values
 * as observable dense tensors, including on the final partial panel. */
enum { WIDTH = 24, HEIGHT = 128, DEPTH = 576 };

static void tiles(void *context, size_t begin, size_t end) {
    const conv_job *job = context;
    const mg_step *s = job->s;
    size_t pixels = s->axis[0].output * s->axis[1].output;
    size_t depth = s->batch, rows = s->n/s->k;
    const float *weights = s->w->data + job->first*depth;
    float *out = job->dst;
    float *activation = s->activation ? s->activation->data + (out-s->y->data) : NULL;
    size_t strips = (pixels+WIDTH-1)/WIDTH;
    float panel[DEPTH*WIDTH];
    for (size_t i=begin; i<end; ++i) {
        size_t col = i%strips*WIDTH, row = i/strips*HEIGHT;
        size_t count = pixels-col < WIDTH ? pixels-col : WIDTH;
        size_t stop = row+HEIGHT < rows ? row+HEIGHT : rows;
        for (size_t offset=0; offset<depth; offset+=DEPTH) {
            size_t k = depth-offset < DEPTH ? depth-offset : DEPTH;
            const float *x = job->x + offset*pixels+col;
            if (count==WIDTH) {
                for (size_t t=0; t<k; ++t)
                    memcpy(panel+t*WIDTH,x+t*pixels,WIDTH*sizeof(float));
            } else {
                for (size_t t=0; t<k; ++t) {
                    memcpy(panel+t*WIDTH,x+t*pixels,count*sizeof(float));
                    memset(panel+t*WIDTH+count,0,(WIDTH-count)*sizeof(float));
                }
            }
            for (size_t c=row; c<stop; c+=4) {
                __m256 acc[4][3];
                for (unsigned r=0; r<4; ++r)
                    for (unsigned j=0; j<3; ++j) acc[r][j]=_mm256_setzero_ps();
                const float *w = weights + c*depth+offset;
                for (size_t t=0; t<k; ++t) {
                    __m256 a = _mm256_loadu_ps(panel+t*WIDTH);
                    __m256 b = _mm256_loadu_ps(panel+t*WIDTH+8);
                    __m256 d = _mm256_loadu_ps(panel+t*WIDTH+16);
                    for (unsigned r=0; r<4; ++r) {
                        __m256 z = _mm256_broadcast_ss(w+t+r*depth);
                        acc[r][0]=_mm256_fmadd_ps(a,z,acc[r][0]);
                        acc[r][1]=_mm256_fmadd_ps(b,z,acc[r][1]);
                        acc[r][2]=_mm256_fmadd_ps(d,z,acc[r][2]);
                    }
                }
                for (unsigned r=0; r<4; ++r) {
                    __m256 bias = s->bias ? _mm256_broadcast_ss(s->bias->data+job->first+c+r)
                                          : _mm256_setzero_ps();
                    if (count == WIDTH && k == depth) {
                        size_t at = (c+r)*pixels+col;
                        for (unsigned j=0; j<3; ++j) {
                            __m256 sum = _mm256_add_ps(acc[r][j],bias);
                            _mm256_storeu_ps(out+at+j*8,sum);
                            if (activation) _mm256_storeu_ps(activation+at+j*8,
                                _mm256_max_ps(_mm256_setzero_ps(),sum));
                        }
                        continue;
                    }
                    for (unsigned j=0; j<3 && j*8<count; ++j) {
                        size_t at = (c+r)*pixels+col+j*8;
                        __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)count-8*(int)j),
                                                         _mm256_setr_epi32(0,1,2,3,4,5,6,7));
                        __m256 sum = acc[r][j];
                        if (offset) sum = _mm256_add_ps(sum,_mm256_maskload_ps(out+at,mask));
                        if (offset+k == depth) {
                            sum = _mm256_add_ps(sum,bias);
                            if (activation) _mm256_maskstore_ps(activation+at,mask,
                                _mm256_max_ps(_mm256_setzero_ps(),sum));
                        }
                        _mm256_maskstore_ps(out+at,mask,sum);
                    }
                }
            }
        }
    }
}

void mg_conv_avx2(const conv_job *job, mg_team *team) {
    const mg_step *s=job->s;
    size_t strips = (s->axis[0].output*s->axis[1].output+WIDTH-1)/WIDTH;
    size_t groups = (s->n/s->k+HEIGHT-1)/HEIGHT;
    size_t jobs = strips*groups;
    size_t span = team ? 1 + jobs/(4*team->count) : 1;
    mg_for(team,jobs,span,tiles,(void *)job);
}
