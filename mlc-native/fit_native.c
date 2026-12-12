#include "mlc_native.h"
#include <stdio.h>
#include <string.h>

enum { X, W, B, H, Z, SQUARE, RESIDUAL, READOUT, LOGITS, OFFSET, Y, TARGET, LOSS };
static const float inputs[] = {-1,-1, -1,1, 1,-1, 1,1};

static int create(mlc_native **model, mlc_workspace **work) {
    const mlc_node graph[] = {
        {MLC_INPUT, 1,4,2}, {MLC_PARAMETER, 1,5,2}, {MLC_PARAMETER, 1,1,5},
        {MLC_AFFINE, X,W,B}, {MLC_TANH, H,0,0},
        {MLC_MUL, Z,Z,0}, {MLC_ADD, Z,SQUARE,0},
        {MLC_PARAMETER, 1,5,1}, {MLC_MATMUL, RESIDUAL,READOUT,0},
        {MLC_PARAMETER, 1,1,1}, {MLC_ADD, LOGITS,OFFSET,0},
        {MLC_INPUT, 1,4,1}, {MLC_MSE, Y,TARGET,0}
    };
    const float init[] = {0.3f,-0.4f, -0.8f,0.7f, 0.2f,0.2f, -0.3f,-0.9f, 0.7f,0.4f};
    int rc = mlc_native_create(graph, sizeof graph / sizeof *graph, model);
    if (rc) return rc;
    memcpy(mlc_native_tensor(*model, W)->data, init, sizeof init);
    return mlc_workspace_create(*model, LOSS, 1, work);
}

static int fit(mlc_workspace *work, const mlc_adamw_config *opt) {
    const float target[] = {0,1,1,0};
    const mlc_view *x = mlc_workspace_tensor(work, X);
    const mlc_view *t = mlc_workspace_tensor(work, TARGET);
    const mlc_view *objective = mlc_workspace_tensor(work, LOSS);
    if (!x || !t || !objective || x->count != sizeof inputs / sizeof(float) ||
        t->count != sizeof target / sizeof(float) || objective->count != 1)
        return MLC_INVALID;
    memcpy(x->data, inputs, sizeof inputs);
    memcpy(t->data, target, sizeof target);
    const float *loss = objective->data;
    mlc_forward(work, 1);
    printf("initial mse %.9g\n", *loss);
    for (int i = 0; i < 200; ++i) {
        mlc_backward(work, 1);
        int rc = mlc_step(work, opt);
        if (rc) return rc;
        mlc_forward(work, 1);
    }
    printf("final mse %.9g\n", *loss);
    return MLC_OK;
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
    int resume = argc == 4 && !strcmp(argv[1], "resume");
    int checkpoint = argc == 3 && !strcmp(argv[1], "checkpoint");
    int train = argc == 3 && !strcmp(argv[1], "train");
    if (!resume && !checkpoint && !train && (argc != 3 || strcmp(argv[1], "predict"))) {
        fprintf(stderr, "Usage: fit_native train|predict|checkpoint file\n"
                        "       fit_native resume checkpoint output\n");
        return 1;
    }
    mlc_native *model = NULL;
    int rc;
    if (train || checkpoint || resume) {
        mlc_workspace *work = NULL;
        mlc_adamw_config opt = {0.03, 0.9, 0.999, 1e-8, 0, MLC_ADAMW_LERP};
        rc = resume ? mlc_checkpoint_load(argv[2], &model, &work) : create(&model, &work);
        if (!rc && resume) rc = mlc_workspace_optimizer(work, NULL, &opt);
        if (!rc) rc = fit(work, &opt);
        if (!rc) rc = train ? mlc_native_save(model, argv[2])
                            : mlc_checkpoint_save(work, argv[argc - 1]);
        mlc_workspace_free(work);
    } else rc = mlc_native_load(argv[2], &model);
    if (!rc) rc = predict(model);
    mlc_native_free(model);
    if (rc) fprintf(stderr, "MLC error %d\n", rc);
    return rc != MLC_OK;
}
