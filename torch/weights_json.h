#ifndef MLC_TORCH_WEIGHTS_JSON_H
#define MLC_TORCH_WEIGHTS_JSON_H

#include <stddef.h>

/* Private JSON tree. Keys are decoded UTF-8. Primitive values have
 * NUL-terminated text (decoded for strings). All nodes share one owner. */
typedef enum {
    MLC_JSON_NULL, MLC_JSON_BOOL, MLC_JSON_NUMBER, MLC_JSON_STRING,
    MLC_JSON_ARRAY, MLC_JSON_OBJECT
} mlc_json_kind;

typedef struct mlc_json {
    mlc_json_kind kind;
    const char *key, *text;
    size_t count;
    struct mlc_json *child, *next;
    struct mlc_json **index;
} mlc_json;

mlc_json *mlc_json_parse(const void *bytes, size_t length);
void mlc_json_free(mlc_json *root);
const mlc_json *mlc_json_get(const mlc_json *object, const char *key);
const mlc_json *mlc_json_at(const mlc_json *array, size_t index);
int mlc_json_size(const mlc_json *number, size_t *value); /* 1 on success */
int mw_utf8(const void *bytes, size_t length);

#endif
