/* Included once per precision. LANES is the compile-time vector length. */
#define NR (2*LANES)
#define KC 192
#ifdef _MSC_VER
# define INLINE static __forceinline
#else
# define INLINE static inline
#endif

#ifndef TAIL
INLINE V FN(tail)(const T *p, size_t len) {
    V v = ZERO();
    memcpy(&v, p, len*sizeof(T));
    return v;
}
INLINE void FN(put_tail)(T *p, size_t len, V x) {
    memcpy(p, &x, len*sizeof(T));
}
# define TAIL FN(tail)
# define PUT_TAIL FN(put_tail)
#endif

/* Four independent dot products share one input vector. */
static void FN(dots)(size_t n, size_t k, const T *w, const T *x, T *y, unsigned add) {
    size_t i = 0;
    for (; i+4<=n; i+=4) {
        V u = ZERO(), v = ZERO(), s = ZERO(), t = ZERO();
        const T *p = w+i*k;
        size_t j = 0;
        for (; j+LANES<=k; j+=LANES) {
            V a = LOAD(x+j);
            u = MADD(a, LOAD(p+j), u);
            v = MADD(a, LOAD(p+k+j), v);
            s = MADD(a, LOAD(p+2*k+j), s);
            t = MADD(a, LOAD(p+3*k+j), t);
        }
        if (j<k) {
            size_t len = k-j;
            V a = TAIL(x+j,len);
            u = MADD(a, TAIL(p+j,len), u);
            v = MADD(a, TAIL(p+k+j,len), v);
            s = MADD(a, TAIL(p+2*k+j,len), s);
            t = MADD(a, TAIL(p+3*k+j,len), t);
        }
        y[i]   = (add ? y[i]   : 0) + FN(reduce)(u);
        y[i+1] = (add ? y[i+1] : 0) + FN(reduce)(v);
        y[i+2] = (add ? y[i+2] : 0) + FN(reduce)(s);
        y[i+3] = (add ? y[i+3] : 0) + FN(reduce)(t);
    }
    for (; i<n; ++i) {
        const T *p = w+i*k;
        V acc[8];
        for (int r=0; r<8; ++r) acc[r]=ZERO();
        size_t j = 0;
        for (; j+8*LANES<=k; j+=8*LANES)
            for (int r=0; r<8; ++r)
                acc[r] = MADD(LOAD(p+j+r*LANES),LOAD(x+j+r*LANES),acc[r]);
        V u = PLUS(PLUS(PLUS(acc[0],acc[1]),PLUS(acc[2],acc[3])),
                   PLUS(PLUS(acc[4],acc[5]),PLUS(acc[6],acc[7])));
        for (; j+LANES<=k; j+=LANES) u = MADD(LOAD(p+j), LOAD(x+j),u);
        if (j<k) u = MADD(TAIL(p+j,k-j),TAIL(x+j,k-j),u);
        y[i] = (add ? y[i] : 0) + FN(reduce)(u);
    }
}

/* For a wide matrix, walk neighboring rows of B in parallel to keep
   both the input stream and the output vector contiguous. */
static void FN(stream)(size_t n, size_t k, const T *a, const T *b, size_t stride,
                       T *c, unsigned add) {
    size_t p=0;
    for (; p+8<=k; p+=8) {
        const T *base = b+p*stride;
        V x[8];
        for (unsigned r=0; r<8; ++r) x[r]=BROADCAST(a+p+r);
        size_t j=0;
        for (; j+2*LANES<=n; j+=2*LANES) {
            V u = (add || p) ? LOAD(c+j) : ZERO();
            V v = (add || p) ? LOAD(c+j+LANES) : ZERO();
            for (unsigned r=0; r<8; ++r) {
                u = MADD(x[r],LOAD(base+r*stride+j),u);
                v = MADD(x[r],LOAD(base+r*stride+j+LANES),v);
            }
            STORE(c+j,u);
            STORE(c+j+LANES,v);
        }
        for (; j<n; j+=LANES) {
            size_t len = n-j<LANES ? n-j : LANES;
            V u = (add || p) ? TAIL(c+j,len) : ZERO();
            for (unsigned r=0; r<8; ++r) u=MADD(x[r],TAIL(base+r*stride+j,len),u);
            PUT_TAIL(c+j,len,u);
        }
    }
    for (; p<k; ++p) {
        V x = BROADCAST(a+p);
        size_t j=0;
        for (; j+LANES<=n; j+=LANES) {
            V u=(add || p) ? LOAD(c+j) : ZERO();
            STORE(c+j,MADD(x,LOAD(b+p*stride+j),u));
        }
        if (j<n) {
            V u=(add || p) ? TAIL(c+j,n-j) : ZERO();
            PUT_TAIL(c+j,n-j,MADD(x,TAIL(b+p*stride+j,n-j),u));
        }
    }
}

/* One row times a row-major matrix. Retain eight column vectors in
   registers as K advances to amortize each broadcast. */
static size_t FN(vector)(size_t n, size_t k, const T *a, const T *b, size_t stride,
                          T *c, unsigned add) {
    size_t j = 0;
    for (; j+8*LANES <= n; j+=8*LANES) {
        V acc[8];
        for (int r=0; r<8; ++r) acc[r] = add ? LOAD(c+j+r*LANES) : ZERO();
        for (size_t p=0; p<k; ++p) {
            V x = BROADCAST(a+p);
            for (int r=0; r<8; ++r) acc[r] = MADD(x,LOAD(b+p*stride+j+r*LANES),acc[r]);
        }
        for (int r=0; r<8; ++r) STORE(c+j+r*LANES,acc[r]);
    }
    return j;
}

/* With only one row there are too few independent output chains to
   hide FMA latency. Unroll four K positions before reducing the panel. */
static void FN(row_panel)(size_t k, const T *a, const T *b, size_t bp,
                          T *c, unsigned add) {
    V lo[4],hi[4];
    for (int r=0; r<4; ++r) { lo[r]=ZERO(); hi[r]=ZERO(); }
    size_t p=0;
    for (; p+4<=k; p+=4) {
        for (int r=0; r<4; ++r) {
            V x=BROADCAST(a+p+r);
            lo[r]=MADD(x,LOAD(b+(p+r)*bp),lo[r]);
            hi[r]=MADD(x,LOAD(b+(p+r)*bp+LANES),hi[r]);
        }
    }
    V s=PLUS(PLUS(lo[0],lo[1]),PLUS(lo[2],lo[3]));
    V t=PLUS(PLUS(hi[0],hi[1]),PLUS(hi[2],hi[3]));
    for (; p<k; ++p) {
        V x=BROADCAST(a+p);
        s=MADD(x,LOAD(b+p*bp),s);
        t=MADD(x,LOAD(b+p*bp+LANES),t);
    }
    STORE(c,add ? PLUS(s,LOAD(c)) : s);
    STORE(c+LANES,add ? PLUS(t,LOAD(c+LANES)) : t);
}

/* A full register block holds six rows by two vectors. rows is constant
   at each call site. Neither operand needs padding. */
INLINE void FN(tile)(unsigned rows, size_t k, const T *a, size_t ar, size_t ap,
                     const T *b, size_t bp, T *c, size_t n, unsigned add) {
    V lo[6], hi[6];
    for (unsigned r=0; r<rows; ++r) {
        lo[r] = add ? LOAD(c+r*n) : ZERO();
        hi[r] = add ? LOAD(c+r*n+LANES) : ZERO();
    }
    for (size_t p=0; p<k; ++p) {
        V x = LOAD(b+p*bp), y = LOAD(b+p*bp+LANES);
        for (unsigned r=0; r<rows; ++r) {
            V z = BROADCAST(a+p*ap+r*ar);
            lo[r] = MADD(z,x,lo[r]);
            hi[r] = MADD(z,y,hi[r]);
        }
    }
    for (unsigned r=0; r<rows; ++r) {
        STORE(c+r*n,lo[r]);
        STORE(c+r*n+LANES,hi[r]);
    }
}

static void FN(panel)(size_t m, size_t k, const T *a, size_t ar, size_t ap,
                      const T *b, size_t bp, T *c, size_t n, unsigned add) {
#define BLOCK(rows) FN(tile)(rows,k,a+i*ar,ar,ap,b,bp,c+i*n,n,add)
    size_t i=0;
    for (; i+6<=m; i+=6) BLOCK(6);
    if (i+4<=m) { BLOCK(4); i+=4; }
    if (i+2<=m) { BLOCK(2); i+=2; }
    if (i<m) BLOCK(1);
#undef BLOCK
}

/* Unpadded edges use one masked vector, preceded by one full vector
   when necessary. The fixed row count lets the compiler keep C local. */
INLINE void FN(short_tile)(unsigned rows, int wide, size_t k,
                           const T *a, size_t ar, size_t ap, const T *b,
                           size_t bp, T *c, size_t n, unsigned add, size_t width) {
    V lo[6], hi[6];
    size_t offset = wide ? LANES : 0, len = width-offset;
    for (unsigned r=0; r<rows; ++r) {
        if (wide) lo[r] = add ? LOAD(c+r*n) : ZERO();
        hi[r] = add ? TAIL(c+r*n+offset,len) : ZERO();
    }
    for (size_t p=0; p<k; ++p) {
        V x = wide ? LOAD(b+p*bp) : ZERO();
        V y = TAIL(b+p*bp+offset,len);
        for (unsigned r=0; r<rows; ++r) {
            V z = BROADCAST(a+p*ap+r*ar);
            if (wide) lo[r] = MADD(z,x,lo[r]);
            hi[r] = MADD(z,y,hi[r]);
        }
    }
    for (unsigned r=0; r<rows; ++r) {
        if (wide) STORE(c+r*n,lo[r]);
        PUT_TAIL(c+r*n+offset,len,hi[r]);
    }
}

INLINE void FN(edge)(int wide, size_t m, size_t k, const T *a, size_t ar, size_t ap,
                     const T *b, size_t bp, T *c, size_t n, unsigned add, size_t width) {
#define BLOCK(rows) FN(short_tile)(rows,wide,k,a+i*ar,ar,ap,b,bp,c+i*n,n,add,width)
    size_t i=0;
    for (; i+6<=m; i+=6) BLOCK(6);
    if (i+4<=m) { BLOCK(4); i+=4; }
    if (i+2<=m) { BLOCK(2); i+=2; }
    if (i<m) BLOCK(1);
#undef BLOCK
}

static void FN(pack)(T *out, size_t depth, size_t width, const T *b, size_t k, size_t n,
                     unsigned trans) {
    if (trans) {
        for (size_t p=0; p<depth; ++p) {
            for (size_t r=0; r<width; ++r) out[p*NR+r] = b[r*k+p];
            for (size_t r=width; r<NR; ++r) out[p*NR+r] = 0;
        }
    } else {
        for (size_t p=0; p<depth; ++p) {
            STORE(out+p*NR, LOAD(b+p*n));
            STORE(out+p*NR+LANES, LOAD(b+p*n+LANES));
        }
    }
}

void ENTRY(const mlc_product *job, size_t row, size_t end, size_t col, size_t limit) {
    const T *a = job->a, *b = job->b;
    T *c = job->c;
    size_t n = job->n, k = job->k, m = end-row, ar = job->ar, ap = job->ap;
    unsigned add = job->add;
    if (n == 1 && ap == 1) {
        FN(dots)(m,k,a+row*k,b,c+row,add);
        return;
    }
    if (job->trans_b && ap == 1 && m <= 4) {
        for (size_t i=row; i<end; ++i)
            FN(dots)(limit-col,k,b+col*k,a+i*k,c+i*n+col,add);
        return;
    }
    if (m == 1 && ap == 1) {
        /* The contiguous transposed case already used dots above. */
        if (!job->packed) {
            if (n*k >= 65536 && limit-col >= 8*LANES) {
                FN(stream)(limit-col,k,a+row*ar,b+col,n,c+row*n+col,add);
                return;
            }
            col += FN(vector)(limit-col,k,a+row*ar,b+col,n,c+row*n+col,add);
        }
        for (; col+NR<=limit; col+=NR) {
            const T *rhs = job->packed ? b+col*k : b+col;
            FN(row_panel)(k,a+row*ar,rhs,job->packed ? NR : n,c+row*n+col,add);
        }
    }
    /* Reuse the active K slice of A while traversing output columns. */
    int block_rhs = m >= 36 && n > NR && k*n > 8192;
    size_t block = job->trans_b || block_rhs ? KC : k;
    T panel[KC*NR];
    for (size_t p=0; p<k; p+=block) {
        size_t depth = k-p < block ? k-p : block;
        for (size_t j=col; j<limit; j+=NR) {
            size_t width = limit-j < NR ? limit-j : NR;
            const T *rhs;
            size_t bp;
            if (job->trans_b || (!job->packed && block_rhs && width == NR)) {
                const T *src = b + (job->trans_b ? j*k+p : p*n+j);
                FN(pack)(panel,depth,width,src,k,n,job->trans_b);
                rhs = panel;
                bp = NR;
            } else if (job->packed) {
                rhs = b + j*k + p*NR;
                bp = NR;
            } else {
                rhs = b + p*n+j;
                bp = n;
            }
            const T *lhs = a+row*ar+p*ap;
            T *dst = c+row*n+j;
            if (width == NR) FN(panel)(m,depth,lhs,ar,ap,rhs,bp,dst,n,add || p);
            else if (width > LANES)
                FN(edge)(1,m,depth,lhs,ar,ap,rhs,bp,dst,n,add || p,width);
            else
                FN(edge)(0,m,depth,lhs,ar,ap,rhs,bp,dst,n,add || p,width);
        }
    }
}

#undef LANES
#undef NR
#undef KC
#undef INLINE
#undef V
#undef T
#undef LOAD
#undef STORE
#undef ZERO
#undef BROADCAST
#undef PLUS
#undef MADD
#undef ENTRY
#undef FN
#undef TAIL
#undef PUT_TAIL
