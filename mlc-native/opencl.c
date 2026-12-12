#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include "device.h"
#include <stdio.h>
#include <string.h>

/* One in-order queue per workspace. Each work-item accumulates a 4x4
 * register tile. Transpose while loading so that each work-group reads
 * contiguous rows. Broadcast adjoints accumulate in queue order. */
#define SOURCE(...) #__VA_ARGS__
static const char source[] = "#pragma OPENCL FP_CONTRACT OFF\n" SOURCE(
__kernel void product(__global const float *a, __global const float *b,
                      __global float *c, __global const float *bias, ulong8 spec) {
    const ulong m = spec.s0, n = spec.s1, k = spec.s2;
    const int ta = spec.s6 & 1, tb = spec.s6 & 2;
    const size_t u = get_local_id(0), v = get_local_id(1);
    const size_t col = get_group_id(0)*T*4 + u, row = get_group_id(1)*T*4 + v;
    __local float4 lhs[T][T+1], rhs[T][T+1];
    a += spec.s3;
    b += spec.s4;
    float4 sum[4] = {0};
    for (ulong p = 0; p < k; p += T) {
        const size_t x = ta ? v : u, y = tb ? u : v;
        float4 av, bv;
        for (int r = 0; r < 4; ++r) {
            const size_t i = (ta ? row-v+u : row) + r*T;
            const size_t j = (tb ? col-u+v : col) + r*T;
            av[r] = i < m && p+x < k ? a[ta ? (p+x)*m+i : i*k+p+x] : 0.0f;
            bv[r] = j < n && p+y < k ? b[tb ? j*k+p+y : (p+y)*n+j] : 0.0f;
        }
        lhs[ta ? u : v][x] = av;
        rhs[y][tb ? v : u] = bv;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int t = 0; t < T; ++t) {
            float4 ar = lhs[v][t], br = rhs[t][u];
            for (int r = 0; r < 4; ++r) sum[r] += ar[r] * br;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 4; ++r) {
        for (int l = 0; l < 4; ++l) {
            size_t i = row + r*T, j = col + l*T;
            if (i < m && j < n) {
                const ulong z = spec.s5 + i*n + j;
                float value = sum[r][l];
                if (spec.s6 & 4) value += c[z];
                if (spec.s6 & 8) value += bias[j];
                c[z] = value;
            }
        }
    }
}
__kernel void reduce_bias(__global const float *dy, __global float *db, ulong count) {
    size_t i = get_global_id(0);
    float value = db[i];
    for (ulong p = i; p < count; p += get_global_size(0)) value += dy[p];
    db[i] = value;
}
);
#undef SOURCE

typedef struct {
    cl_mem mem;
    size_t capacity;
    float *shadow;
    mlc_dtype precision;
} buffer;

typedef struct {
    cl_context context;
    cl_command_queue queue;
    cl_kernel product, reduce_bias;
    size_t tile;
    buffer x, weight, bias, dy, out;
    buffer *parameters;
    size_t count;
    float *rounded;
    size_t capacity;
} stream;

static int enumerate(size_t index, cl_device_id *device, size_t *total) {
    cl_uint count = 0;
    if (clGetPlatformIDs(0, NULL, &count) || !count) return MLC_DEVICE_ERROR;
    cl_platform_id *platforms = calloc(count, sizeof *platforms);
    if (!platforms) return MLC_SHORT;
    int rc = MLC_DEVICE_ERROR;
    if (clGetPlatformIDs(count, platforms, NULL)) goto done;
    *total = 0;
    for (cl_uint i = 0; i < count; ++i) {
        cl_uint n = 0;
        cl_int err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, NULL, &n);
        if (err == CL_DEVICE_NOT_FOUND) continue;
        if (err) goto done;
        if (device && index - *total < n) {
            cl_device_id *ids = calloc(n, sizeof *ids);
            if (!ids) {
                rc = MLC_SHORT;
                goto done;
            }
            err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, n, ids, NULL);
            if (!err) {
                *device = ids[index - *total];
                rc = MLC_OK;
            }
            free(ids);
            goto done;
        }
        *total += n;
    }
    rc = device ? MLC_INVALID : MLC_OK;
done:
    free(platforms);
    return rc;
}

static size_t count_devices(void) {
    size_t n;
    return enumerate(0, NULL, &n) ? 0 : n;
}

static int describe(cl_device_id id, cl_device_info key, char *dst, size_t capacity) {
    size_t bytes;
    if (clGetDeviceInfo(id, key, 0, NULL, &bytes)) return MLC_DEVICE_ERROR;
    char *value = bytes > capacity ? malloc(bytes) : dst;
    if (!value) return MLC_SHORT;
    cl_int err = clGetDeviceInfo(id, key, bytes, value, NULL);
    if (value != dst) {
        if (!err) snprintf(dst, capacity, "%s", value);
        free(value);
    }
    return err ? MLC_DEVICE_ERROR : MLC_OK;
}

static int identify(cl_device_id id, mlc_device_info *info) {
    int rc = describe(id, CL_DEVICE_NAME, info->name, sizeof info->name);
    if (!rc) rc = describe(id, CL_DEVICE_VENDOR, info->vendor, sizeof info->vendor);
    if (!rc) rc = describe(id, CL_DRIVER_VERSION, info->driver, sizeof info->driver);
    return rc;
}

static int query(size_t index, mlc_device_info *info) {
    size_t n;
    cl_device_id id;
    int rc = enumerate(index, &id, &n);
    return rc ? rc : identify(id, info);
}

static void release(buffer *b) {
    if (b->mem) clReleaseMemObject(b->mem);
    free(b->shadow);
}

static void close_stream(mlc_device *d) {
    stream *s = d->state;
    if (!s) return;
    release(&s->x);
    release(&s->weight);
    release(&s->bias);
    release(&s->dy);
    release(&s->out);
    for (size_t i = 0; i < s->count; ++i) release(s->parameters + i);
    free(s->parameters);
    free(s->rounded);
    if (s->reduce_bias) clReleaseKernel(s->reduce_bias);
    if (s->product) clReleaseKernel(s->product);
    if (s->queue) clReleaseCommandQueue(s->queue);
    if (s->context) clReleaseContext(s->context);
    free(s);
}

static int open_stream(mlc_device *d) {
    size_t n, max_group;
    cl_device_id id;
    int rc = enumerate(d->info.index, &id, &n);
    if (!rc) rc = identify(id, &d->info);
    if (rc) return mlc_device_fail(d, rc, "OpenCL device");
    stream *s = calloc(1, sizeof *s);
    if (!s) return MLC_SHORT;
    d->state = s;
    cl_int err;
    s->context = clCreateContext(NULL, 1, &id, NULL, NULL, &err);
    if (err) return mlc_device_fail(d, err, "clCreateContext");
    s->queue = clCreateCommandQueue(s->context, id, 0, &err);
    if (err) return mlc_device_fail(d, err, "clCreateCommandQueue");
    err = clGetDeviceInfo(id, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof max_group, &max_group, NULL);
    if (err) return mlc_device_fail(d, err, "CL_DEVICE_MAX_WORK_GROUP_SIZE");
    s->tile = 16;
    while (s->tile * s->tile > max_group) s->tile /= 2;
    const char *text = source;
    cl_program program = clCreateProgramWithSource(s->context, 1, &text, NULL, &err);
    if (err) return mlc_device_fail(d, err, "clCreateProgramWithSource");
    char options[64];
    snprintf(options, sizeof options, "-cl-std=CL1.2 -DT=%zu", s->tile);
    err = clBuildProgram(program, 1, &id, options, NULL, NULL);
    if (err) {
        size_t bytes = 0;
        clGetProgramBuildInfo(program, id, CL_PROGRAM_BUILD_LOG, 0, NULL, &bytes);
        char *log = bytes ? malloc(bytes) : NULL;
        if (log && !clGetProgramBuildInfo(program, id, CL_PROGRAM_BUILD_LOG, bytes, log, NULL))
            snprintf(d->error, sizeof d->error, "clBuildProgram (%d) %s", err, log);
        else mlc_device_fail(d, err, "clBuildProgram");
        free(log);
        rc = MLC_DEVICE_ERROR;
    } else {
        s->product = clCreateKernel(program, "product", &err);
        if (!err) s->reduce_bias = clCreateKernel(program, "reduce_bias", &err);
        if (err) rc = mlc_device_fail(d, err, "clCreateKernel");
    }
    clReleaseProgram(program);
    return rc;
}

static int reserve(mlc_device *d, buffer *b, size_t bytes) {
    if (bytes <= b->capacity) return MLC_OK;
    stream *s = d->state;
    cl_int err;
    cl_mem mem = clCreateBuffer(s->context, CL_MEM_READ_WRITE, bytes, NULL, &err);
    if (err) return mlc_device_fail(d, err, "clCreateBuffer");
    release(b);
    *b = (buffer){.mem = mem, .capacity = bytes};
    return MLC_OK;
}

static int upload(mlc_device *d, buffer *b, const float *src, size_t bytes) {
    stream *s = d->state;
    cl_int err = clEnqueueWriteBuffer(s->queue, b->mem, CL_TRUE, 0, bytes, src, 0, NULL, NULL);
    if (err) return mlc_device_fail(d, err, "clEnqueueWriteBuffer");
    d->stats.uploaded += bytes;
    return MLC_OK;
}

/* Parameters are mutable through public views. Check the exact host image,
 * including NaNs and signed zero, before reusing a resident weight. */
static int operand(mlc_device *d, mlc_workspace *w, size_t id, mlc_dtype precision,
                   buffer *temp, cl_mem *mem) {
    stream *s = d->state;
    const mlc_view *t = w->views + id;
    const float *src = t->data;
    size_t bytes = t->count * sizeof(float);
    buffer *b = temp;
    /* A shared parameter may be both a rounded operand and an unrounded
     * bias in one call. Only the operand representation is cached. */
    if (precision == w->precision && w->model->layout[id].data) {
        if (!s->parameters) {
            s->parameters = calloc(w->output + 1, sizeof *s->parameters);
            if (!s->parameters) return MLC_SHORT;
            s->count = w->output + 1;
        }
        b = s->parameters + id;
    }
    int rc = reserve(d, b, bytes);
    if (rc) return rc;
    *mem = b->mem;
    if (b->shadow && b->precision == precision && !memcmp(b->shadow, src, bytes))
        return MLC_OK;
#ifdef MLC_TORCH_GRAPH_VALUES
    if (precision != MLC_F32) {
        if (bytes > s->capacity) {
            float *p = realloc(s->rounded, bytes);
            if (!p) return MLC_SHORT;
            s->rounded = p;
            s->capacity = bytes;
        }
        mlc_round_matrix(precision, src, s->rounded, t->count);
        src = s->rounded;
    }
#endif
    rc = upload(d, b, src, bytes);
    if (b != temp) {
        if (rc) {
            free(b->shadow);
            b->shadow = NULL;
        } else {
            if (!b->shadow) b->shadow = malloc(bytes);
            if (b->shadow) memcpy(b->shadow, t->data, bytes);
            b->precision = precision;
        }
    }
    return rc;
}

static int download(mlc_device *d, float *dst, size_t bytes) {
    stream *s = d->state;
    cl_int err = clEnqueueReadBuffer(s->queue, s->out.mem, CL_TRUE, 0, bytes, dst, 0, NULL, NULL);
    if (err) return mlc_device_fail(d, err, "clEnqueueReadBuffer");
    d->stats.downloaded += bytes;
    return MLC_OK;
}

static int submit(mlc_device *d, cl_kernel kernel, cl_uint count, const cl_mem *buffers,
                  size_t bytes, const void *spec, cl_uint rank,
                  const size_t *global, const size_t *local) {
    stream *s = d->state;
    cl_int err;
    for (cl_uint i = 0; i < count; ++i) {
        err = clSetKernelArg(kernel, i, sizeof(cl_mem), &buffers[i]);
        if (err) return mlc_device_fail(d, err, "clSetKernelArg buffer");
    }
    err = clSetKernelArg(kernel, count, bytes, spec);
    if (err) return mlc_device_fail(d, err, "clSetKernelArg layout");
    err = clEnqueueNDRangeKernel(s->queue, kernel, rank, NULL, global, local, 0, NULL, NULL);
    if (err) return mlc_device_fail(d, err, "clEnqueueNDRangeKernel");
    ++d->stats.kernels;
    return MLC_OK;
}

enum { X, W, Y, BIAS };
enum { TRANS_A = 1, TRANS_B = 2, ACCUMULATE = 4, WITH_BIAS = 8 };

/* All three products share a dense output buffer. Complete each destination
 * before reading the next adjoint: distinct operands may be the same node. */
static int gemm(mlc_device *d, const mlc_view *const *t, const cl_mem *mem,
                unsigned left, unsigned right, unsigned dest, unsigned flags) {
    stream *s = d->state;
    size_t bytes = t[dest]->count * sizeof(float);
    int rc = reserve(d, &s->out, bytes);
    if (rc) return rc;
    float *dst = dest == Y ? t[dest]->data : t[dest]->grad;
    if (dest != Y && (rc = upload(d, &s->out, dst, bytes))) return rc;
    const size_t n = t[dest]->shape[2];
    size_t m = t[dest]->shape[1], k = t[left]->shape[(flags & TRANS_A) ? 1 : 2];
    const size_t local[] = {s->tile, s->tile};
    size_t batches = t[Y]->shape[0];
    /* With a shared weight the leading dimensions can be folded into
     * rows (forward/dX) or the contraction dimension (dW). */
    if (t[W]->shape[0] == 1) {
        if (dest == W) k *= batches;
        else m *= batches;
        batches = 1;
    }
    size_t tile = s->tile;
    const size_t block = 4*tile;
    const size_t global[] = {((n+block-1)/block)*tile, ((m+block-1)/block)*tile};
    const cl_mem buffers[] = {mem[left], mem[right], s->out.mem, mem[BIAS]};
    for (size_t p = 0; p < batches; ++p) {
        size_t offsets[] = {mlc_product_offset(t[X], t[Y], p),
                            mlc_product_offset(t[W], t[Y], p),
                            p * t[Y]->shape[1] * t[Y]->shape[2]};
        cl_ulong spec[] = {m, n, k, offsets[left], offsets[right], offsets[dest], flags, 0};
        rc = submit(d,s->product,4,buffers,sizeof spec,spec,2,global,local);
        if (rc) return rc;
    }
    return download(d, dst, bytes);
}

static int product(mlc_device *d, mlc_workspace *w, size_t id, mlc_node op, int reverse) {
    stream *s = d->state;
    const mlc_view *v = w->views;
    const mlc_view *t[] = {v+op.a, v+op.b, v+id, op.op == MLC_AFFINE ? v+op.c : NULL};
    cl_mem mem[4] = {NULL};
    int rc = operand(d,w,op.a,w->precision,&s->x,&mem[X]);
    if (!rc) rc = operand(d,w,op.b,w->precision,&s->weight,&mem[W]);
    if (rc) return rc;
    int transpose = op.op != MLC_MATMUL;
    if (!reverse) {
        if (t[BIAS]) {
            rc = operand(d,w,op.c,MLC_F32,&s->bias,&mem[BIAS]);
            if (rc) return rc;
        }
        return gemm(d,t,mem,X,W,Y,(transpose ? TRANS_B : 0) | (t[BIAS] ? WITH_BIAS : 0));
    }
    size_t bytes = t[Y]->count * sizeof(float);
    rc = reserve(d, &s->dy, bytes);
    if (!rc) rc = upload(d,&s->dy,t[Y]->grad,bytes);
    if (rc) return rc;
    mem[Y] = s->dy.mem;
    rc = gemm(d,t,mem,Y,W,X,ACCUMULATE | (transpose ? 0 : TRANS_B));
    if (!rc) rc = gemm(d,t,mem,transpose ? Y : X,transpose ? X : Y,W,ACCUMULATE | TRANS_A);
    if (rc || !t[BIAS]) return rc;
    size_t width = t[BIAS]->count;
    bytes = width * sizeof(float);
    float *db = t[BIAS]->grad;
    rc = reserve(d, &s->out, bytes);
    if (!rc) rc = upload(d, &s->out, db, bytes);
    const cl_mem args[] = {mem[Y], s->out.mem};
    cl_ulong length = t[Y]->count;
    if (!rc) rc = submit(d,s->reduce_bias,2,args,sizeof length,&length,1,&width,NULL);
    if (!rc) rc = download(d,db,bytes);
    return rc;
}

const mlc_device_driver mlc_opencl_driver = {
    count_devices, query, open_stream, close_stream, product
};
