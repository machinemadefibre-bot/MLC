#include <mlc/torch/graph.h>
#include <stdio.h>
#include <string.h>

/* One manually specified reverse pass for the example's linear layer. */
static int fit(mlc_graph *g) {
    const mlc_tensor *x = mlc_graph_input(g, 0);
    const mlc_tensor *y = mlc_graph_output(g, 0);
    const mlc_tensor *w = mlc_graph_find(g, "weight");
    const mlc_tensor *b = mlc_graph_find(g, "bias");
    if (!x || !y || !w || !b || x->count != 3 || y->count != 1 ||
        w->count != 3 || b->count != 1) return MLC_INVALID;
    const float sample[] = {0.5f, -1.0f, 2.0f};
    memcpy(x->data, sample, sizeof sample);
    int rc = mlc_graph_run(g, 1);
    if (rc) return rc;
    printf("Before %.9g\n", y->data[0]);

    mlc_dense layer = {3, 1, w->data, b->data, MLC_LINEAR};
    float target = 0, dy, loss, dw[3] = {0}, db = 0;
    rc = mlc_huber(1, y->data, &target, 1, &dy, &loss);
    if (rc) return rc;
    rc = mlc_dense_backward(&layer, x->data, &dy, NULL, NULL, dw, &db);
    if (rc) return rc;

    mlc_adamw_config opt = {0.003, 0.9, 0.999, 1e-8, 0.01, MLC_ADAMW_LERP};
    float wm[3] = {0}, wv[3] = {0}, bm = 0, bv = 0;
    rc = mlc_adamw(&opt, 1, 1, 3, w->data, wm, wv, NULL, dw);
    if (rc) return rc;
    rc = mlc_adamw(&opt, 1, 1, 1, b->data, &bm, &bv, NULL, &db);
    if (rc) return rc;
    rc = mlc_graph_run(g, 1);
    if (!rc) printf("After  %.9g\n", y->data[0]);
    return rc;
}

int main(void) {
    char error[256];
    mlc_graph *g;
    if (mlc_graph_load("linear.pt2", &g, error, sizeof error)) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    int rc = fit(g);
    mlc_graph_free(g);
    if (rc) fprintf(stderr, "Linear example failed (%d)\n", rc);
    return rc != MLC_OK;
}
