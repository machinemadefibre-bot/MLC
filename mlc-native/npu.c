#include "device.h"
#include <openvino/c/openvino.h>
#include <stdio.h>
#include <string.h>

/* The NPU compiler specializes immutable matrix dimensions. Both operands
 * are request inputs, so in-place parameter edits need no recompilation. */
typedef struct {
    size_t m, n, k;
    int trans_a, trans_b;
    ov_compiled_model_t *model;
    ov_infer_request_t *request;
    ov_tensor_t *input[2], *out;
    void *x, *w, *y;
} product_plan;

typedef struct {
    ov_core_t *core;
    char *device;
    product_plan **plans;
    size_t count;
} npu;

static int is_npu(const char *name) {
    return name && !strncmp(name, "NPU", 3) && (!name[3] || name[3] == '.');
}

static size_t enumerate(npu *s, mlc_device_info *info) {
    /* Query the NPU plugin directly. Enumerating all plugins initializes
     * unrelated graphics runtimes on every workspace creation. */
    char *list = NULL;
    if (ov_core_get_property(s->core, "NPU", "AVAILABLE_DEVICES", &list)) return 0;
    size_t count = 0;
    const char *p = list;
    while (p && *p) {
        p += strspn(p, " \t\r\n");
        size_t len = strcspn(p, " \t\r\n");
        if (!len) break;
        if (info && count == info->index) {
            s->device = malloc(sizeof "NPU." + len);
            if (!s->device) break;
            memcpy(s->device, "NPU.", 4);
            memcpy(s->device + 4, p, len);
            s->device[4 + len] = 0;
            char *name = NULL, *driver = NULL;
            ov_core_get_property(s->core, s->device, "FULL_DEVICE_NAME", &name);
            ov_core_get_property(s->core, s->device, "NPU_DRIVER_VERSION", &driver);
            snprintf(info->name, sizeof info->name, "%s (%s)", name ? name : "Intel", s->device);
            snprintf(info->vendor, sizeof info->vendor, "Intel");
            snprintf(info->driver, sizeof info->driver, "%s", driver ? driver : "OpenVINO");
            ov_free(driver);
            ov_free(name);
        }
        ++count;
        p += len;
    }
    ov_free(list);
    return count;
}

static size_t npu_count(void) {
    npu s = {0};
    if (ov_core_create(&s.core)) return 0;
    size_t count = enumerate(&s, NULL);
    ov_core_free(s.core);
    return count;
}

static int npu_query(size_t index, mlc_device_info *info) {
    npu s = {0};
    if (ov_core_create(&s.core)) return MLC_DEVICE_ERROR;
    info->index = index;
    enumerate(&s, info);
    int rc = s.device ? MLC_OK : MLC_INVALID;
    free(s.device);
    ov_core_free(s.core);
    return rc;
}

static int npu_open(mlc_device *d) {
    npu *s = d->state = calloc(1, sizeof *s);
    if (!s) return MLC_SHORT;
    ov_status_e rc = ov_core_create(&s->core);
    if (rc) return mlc_device_fail(d, rc, "ov_core_create");
    enumerate(s, &d->info);
    return s->device ? MLC_OK : mlc_device_fail(d, MLC_INVALID, "NPU unavailable");
}

static void release_plan(product_plan *p) {
    if (p->out) ov_tensor_free(p->out);
    if (p->input[1]) ov_tensor_free(p->input[1]);
    if (p->input[0]) ov_tensor_free(p->input[0]);
    if (p->request) ov_infer_request_free(p->request);
    if (p->model) ov_compiled_model_free(p->model);
}

static void npu_close(mlc_device *d) {
    npu *s = d->state;
    if (!s) return;
    for (size_t i = 0; i < s->count; ++i) {
        if (!s->plans[i]) continue;
        for (size_t j = 0; j < 3; ++j) release_plan(&s->plans[i][j]);
        free(s->plans[i]);
    }
    free(s->plans);
    free(s->device);
    if (s->core) ov_core_free(s->core);
    free(s);
}

/* A single opset1 MatMul lowered to in-memory OpenVINO IR. No constants,
 * serialized weights, temporary files or external conversion process. */
#define DIMS "<dim>%zu</dim><dim>%zu</dim>"
#define PORT(id) "<port id='" id "' precision='FP32'>" DIMS "</port>"
#define PARAM(id, name) \
    "<layer id='" id "' name='" name "' type='Parameter' version='opset1'>" \
    "<data shape='%zu,%zu' element_type='f32'/><output>" PORT("0") "</output></layer>"

static const char matmul_ir[] =
    "<net name='matmul' version='11'><layers>"
    PARAM("0", "X") PARAM("1", "W")
    "<layer id='2' name='Y' type='MatMul' version='opset1'>"
    "<data transpose_a='%s' transpose_b='%s'/>"
    "<input>" PORT("0") PORT("1") "</input><output>" PORT("2") "</output></layer>"
    "<layer id='3' name='out' type='Result' version='opset1'>"
    "<input>" PORT("0") "</input></layer></layers><edges>"
    "<edge from-layer='0' from-port='0' to-layer='2' to-port='0'/>"
    "<edge from-layer='1' from-port='0' to-layer='2' to-port='1'/>"
    "<edge from-layer='2' from-port='2' to-layer='3' to-port='0'/>"
    "</edges></net>";

static int build_plan(mlc_device *d, product_plan *slot, size_t m, size_t n, size_t k,
                      int ta, int tb) {
    npu *s = d->state;
    if (slot->m == m && slot->n == n && slot->k == k &&
        slot->trans_a == ta && slot->trans_b == tb) return MLC_OK;
    size_t ar = ta ? k : m, ac = ta ? m : k, br = tb ? n : k, bc = tb ? k : n;
    char xml[sizeof matmul_ir + 16 * 3 * sizeof(size_t) + 10];
    int len = snprintf(xml, sizeof xml, matmul_ir, ar, ac, ar, ac, br, bc, br, bc,
                       ta ? "true" : "false", tb ? "true" : "false",
                       ar, ac, br, bc, m, n, m, n);
    if (len < 0 || (size_t)len >= sizeof xml) return MLC_OVERFLOW;
    product_plan p = {.m=m, .n=n, .k=k, .trans_a=ta, .trans_b=tb};
    ov_model_t *model = NULL;
    char *device = NULL;
    const char *op = NULL;
    ov_status_e rc;
#define CHECK(fn, ...) do { op = #fn; rc = fn(__VA_ARGS__); if (rc) goto failed; } while (0)
    CHECK(ov_core_read_model_from_memory_buffer, s->core, xml, (size_t)len, NULL, &model);
    CHECK(ov_core_compile_model, s->core, model, s->device, 0, &p.model);
    CHECK(ov_compiled_model_get_property, p.model, "EXECUTION_DEVICES", &device);
    if (!is_npu(device)) {
        op = "Unexpected OpenVINO execution device";
        rc = GENERAL_ERROR;
        goto failed;
    }
    CHECK(ov_compiled_model_create_infer_request, p.model, &p.request);
    CHECK(ov_infer_request_get_input_tensor_by_index, p.request, 0, &p.input[0]);
    CHECK(ov_infer_request_get_input_tensor_by_index, p.request, 1, &p.input[1]);
    CHECK(ov_infer_request_get_output_tensor_by_index, p.request, 0, &p.out);
    CHECK(ov_tensor_data, p.input[0], &p.x);
    CHECK(ov_tensor_data, p.input[1], &p.w);
    CHECK(ov_tensor_data, p.out, &p.y);
#undef CHECK
    ov_free(device);
    ov_model_free(model);
    release_plan(slot);
    *slot = p;
    return MLC_OK;
failed:
    mlc_device_fail(d, rc, op);
    ov_free(device);
    if (model) ov_model_free(model);
    release_plan(&p);
    return MLC_DEVICE_ERROR;
}

static void upload(mlc_workspace *w, void *dst, const float *src, size_t count, int adjoint) {
#ifdef MLC_TORCH_GRAPH_VALUES
    if (w->matrix && !adjoint) {
        mlc_round_matrix(w->precision, src, dst, count);
        return;
    }
#else
    (void)w; (void)adjoint;
#endif
    memcpy(dst, src, count * sizeof(float));
}

static int execute(mlc_device *d, mlc_workspace *w, product_plan *p,
                   const float *a, const float *b, float *y, int adjoint) {
    size_t left = p->m * p->k, right = p->n * p->k, count = p->m * p->n;
    upload(w, p->x, a, left, adjoint == 1);
    upload(w, p->w, b, right, adjoint == 2);
    d->stats.uploaded += (left + right) * sizeof(float);
    ov_status_e rc = ov_infer_request_infer(p->request);
    if (rc) return mlc_device_fail(d, rc, "ov_infer_request_infer");
    ++d->stats.kernels;
    d->stats.downloaded += count * sizeof(float);
    const float *out = p->y;
    if (adjoint) {
        for (size_t i = 0; i < count; ++i) y[i] += out[i];
    } else memcpy(y, out, count * sizeof(float));
    return MLC_OK;
}

static int npu_product(mlc_device *d, mlc_workspace *w, size_t id, mlc_node op, int reverse) {
    npu *s = d->state;
    if (!s->plans) {
        s->plans = calloc(w->model->count, sizeof *s->plans);
        if (!s->plans) return MLC_SHORT;
        s->count = w->model->count;
    }
    if (!s->plans[id]) {
        s->plans[id] = calloc(3, sizeof(product_plan));
        if (!s->plans[id]) return MLC_SHORT;
    }
    product_plan *plan = s->plans[id];
    mlc_view *a = w->views + op.a, *b = w->views + op.b, *y = w->views + id;
    size_t n = y->shape[2], k = a->shape[2];
    /* A shared right operand permits a single GEMM over the flattened
     * row dimension, including the corresponding weight reduction. */
    size_t m = b->shape[0] == 1 ? y->count / n : y->shape[1];
    int t = op.op != MLC_MATMUL;
    int rc;
    if (reverse) {
        rc = build_plan(d, plan + 1, m, k, n, 0, !t);
        if (!rc) rc = build_plan(d, plan + 2, t ? n : k, t ? k : n, m, 1, 0);
    } else rc = build_plan(d, plan, m, n, k, 0, t);
    if (rc) return rc;
    for (size_t batch = 0, z = 0; z < y->count; ++batch, z += m*n) {
        size_t i = mlc_product_offset(a, y, batch), j = mlc_product_offset(b, y, batch);
        const float *x = a->data + i, *weight = b->data + j;
        if (reverse) {
            const float *dy = y->grad + z;
            rc = execute(d, w, plan + 1, dy, weight, a->grad + i, 1);
            if (!rc) rc = execute(d, w, plan + 2, t ? dy : x, t ? x : dy,
                                  b->grad + j, t ? 1 : 2);
        } else rc = execute(d, w, plan, x, weight, y->data + z, 0);
        if (rc) return rc;
    }
    if (op.op == MLC_AFFINE) {
        mlc_view *bias = w->views + op.c;
        for (size_t r = 0; r < y->count; r += n)
            for (size_t c = 0; c < n; ++c)
                if (reverse) bias->grad[c] += y->grad[r + c];
                else y->data[r + c] += bias->data[c];
    }
    return MLC_OK;
}

const mlc_device_driver mlc_npu_driver = {
    npu_count, npu_query, npu_open, npu_close, npu_product
};
