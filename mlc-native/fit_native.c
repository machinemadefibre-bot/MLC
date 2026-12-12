#include "mlc_native.h"
#include <stdio.h>
#include <string.h>

enum { X, W, B, H, Z, SQUARE, RESIDUAL, READOUT, LOGITS, OFFSET, Y, TARGET, LOSS };
static const float inputs[] = {-1,-1, -1,1, 1,-1, 1,1};

static int fit(mlc_native **model) {
    const mlc_node graph[] = {
        {MLC_INPUT, 1,4,2}, {MLC_PARAMETER, 1,5,2}, {MLC_PARAMETER, 1,1,5},
        {MLC_AFFINE, X,W,B}, {MLC_TANH, H,0,0},
        {MLC_MUL, Z,Z,0}, {MLC_ADD, Z,SQUARE,0},
        {MLC_PARAMETER, 1,5,1}, {MLC_MATMUL, RESIDUAL,READOUT,0},
        {MLC_PARAMETER, 1,1,1}, {MLC_ADD, LOGITS,OFFSET,0},
        {MLC_INPUT, 1,4,1}, {MLC_MSE, Y,TARGET,0}
    };
    const float init[] = {0.3f,-0.4f, -0.8f,0.7f, 0.2f,0.2f, -0.3f,-0.9f, 0.7f,0.4f};
    const float target[] = {0,1,1,0};
    mlc_adamw_config opt = {0.03, 0.9, 0.999, 1e-8, 0, MLC_ADAMW_LERP};
    int rc = mlc_native_create(graph, sizeof graph / sizeof *graph, model);
    if (rc) return rc;
    memcpy(mlc_native_tensor(*model, W)->data, init, sizeof init);
    mlc_workspace *work;
    rc = mlc_workspace_create(*model, LOSS, 1, &work);
    if (rc) return rc;
    memcpy(mlc_workspace_tensor(work, X)->data, inputs, sizeof inputs);
    memcpy(mlc_workspace_tensor(work, TARGET)->data, target, sizeof target);
    const float *loss = mlc_workspace_tensor(work, LOSS)->data;
    mlc_forward(work, 1);
    printf("initial mse %.9g\n", *loss);
    for (int i = 0; i < 200; ++i) {
        mlc_backward(work, 1);
        rc = mlc_step(work, &opt);
        if (rc) break;
        mlc_forward(work, 1);
    }
    if (!rc) printf("final mse %.9g\n", *loss);
    mlc_workspace_free(work);
    return rc;
}

static int predict(mlc_native *model) {
    mlc_workspace *work;
    int rc = mlc_workspace_create(model, Y, 0, &work);
    if (rc) return rc;
    const mlc_view *x = mlc_workspace_tensor(work, X);
    const mlc_view *y = mlc_workspace_tensor(work, Y);
    if (!x || x->count != sizeof inputs / sizeof(float) || y->count != 4)
        rc = MLC_INVALID;
    else {
        memcpy(x->data, inputs, sizeof inputs);
        mlc_forward(work, 1);
        for (size_t i = 0; i < y->count; ++i) printf("%.9g\n", y->data[i]);
    }
    mlc_workspace_free(work);
    return rc;
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "train") && strcmp(argv[1], "predict"))) {
        fprintf(stderr, "Usage: fit_native train|predict model.safetensors\n");
        return 1;
    }
    mlc_native *model = NULL;
    int rc;
    if (!strcmp(argv[1], "train")) {
        rc = fit(&model);
        if (!rc) rc = mlc_native_save(model, argv[2]);
    } else rc = mlc_native_load(argv[2], &model);
    if (!rc) rc = predict(model);
    mlc_native_free(model);
    if (rc) fprintf(stderr, "MLC error %d\n", rc);
    return rc != MLC_OK;
}
