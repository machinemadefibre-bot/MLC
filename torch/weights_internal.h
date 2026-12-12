#ifndef MLC_WEIGHTS_INTERNAL_H
#define MLC_WEIGHTS_INTERNAL_H
#include "weights.h"
#include <stdlib.h>
#include <string.h>

typedef struct { const uint8_t *p; size_t n; } mw_bytes;
typedef struct { mw_bytes name, data; } mw_entry;
typedef struct { mw_entry *files; size_t count; int big; } mw_archive;

static inline uint64_t mw_le(const uint8_t *p, size_t n) {
    uint64_t x = 0;
    while (n) x = (x << 8) | p[--n];
    return x;
}

mw_bytes mw_find(const mw_archive *archive, const char *dir, const char *name);
int mw_zip(mw_archive *archive, mw_bytes bytes);
mlc_weight *mw_add(mlc_weights *w, const char *name, size_t rank, size_t **axes);
int mw_pickle(mlc_weights *w, const mw_archive *archive, mw_bytes data);
#endif
