#include "weights_json.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const uint8_t *p, *end;
    char *dst;
} cursor;

int mw_utf8(const void *bytes, size_t length) {
    const uint8_t *p = bytes;
    unsigned left = 0, cp = 0, min_cp = 0;
    for (size_t i = 0; i < length; ++i) {
        unsigned c = p[i];
        if (left) {
            if ((c & 192) != 128) return 0;
            cp = (cp << 6) | (c & 63);
            if (!--left && (cp < min_cp || cp > 0x10ffff ||
                             (cp >= 0xd800 && cp <= 0xdfff))) return 0;
        } else if (c >= 128) {
            if (c < 194 || c > 244) return 0;
            static const unsigned minimum[] = {0,128,2048,65536};
            left = 1u + (c >= 224) + (c >= 240);
            min_cp = minimum[left];
            cp = c & (63u >> left);
        }
    }
    return left == 0;
}

static int peek(cursor *s) {
    while (s->p < s->end) {
        int c = *s->p;
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') return c;
        ++s->p;
    }
    return -1;
}

static int hex4(cursor *s) {
    if (s->end - s->p < 4) return -1;
    int v = 0;
    for (int i = 0; i < 4; ++i) {
        int c = *s->p++;
        if (c >= '0' && c <= '9') v = v * 16 + c - '0';
        else if ((c | 32) >= 'a' && (c | 32) <= 'f') v = v * 16 + (c | 32) - 'a' + 10;
        else return -1;
    }
    return v;
}

static int unicode_escape(cursor *s) {
    int cp = hex4(s);
    if (cp <= 0) return 0; /* Names use the C string convention. */
    if (cp >= 0xd800 && cp <= 0xdfff) {
        if (cp >= 0xdc00 || s->end - s->p < 6 || memcmp(s->p, "\\u", 2)) return 0;
        s->p += 2;
        int low = hex4(s);
        if (low < 0xdc00 || low >= 0xe000) return 0;
        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
    }
    int n = (cp >= 128) + (cp >= 2048) + (cp >= 65536);
    const uint8_t prefix[] = {0, 0xc0, 0xe0, 0xf0};
    *s->dst++ = (char)(prefix[n] | (cp >> (n * 6)));
    while (n) *s->dst++ = (char)(0x80 | ((cp >> (--n * 6)) & 63));
    return 1;
}

static const char *string_value(cursor *s) {
    const char *start = s->dst;
    ++s->p; /* opening quote */
    while (s->p < s->end) {
        int c = *s->p++;
        if (c < 32) return NULL;
        if (c == '"') {
            *s->dst++ = 0;
            return start;
        }
        if (c == '\\') {
            if (s->p == s->end) return NULL;
            c = *s->p++;
            if (c == 'u') {
                if (!unicode_escape(s)) return NULL;
                continue;
            }
            static const char escapes[] = "\"\\/bfnrt";
            const char *p = memchr(escapes, c, sizeof escapes - 1);
            if (!p) return NULL;
            c = "\"\\/\b\f\n\r\t"[p - escapes];
        }
        *s->dst++ = (char)c;
    }
    return NULL;
}

static int accept(cursor *s, int c) {
    if (s->p == s->end || *s->p != c) return 0;
    ++s->p;
    return 1;
}

static int digits(cursor *s) {
    const uint8_t *p = s->p;
    while (s->p < s->end && *s->p >= '0' && *s->p <= '9') ++s->p;
    return s->p != p;
}

static int primitive(cursor *s, mlc_json *v, int c) {
    if (c == '"') {
        v->kind = MLC_JSON_STRING;
        v->text = string_value(s);
        return v->text != NULL;
    }
    const uint8_t *start = s->p;
    if (c == 'n' || c == 't' || c == 'f') {
        const char *lit = c == 'n' ? "null" : c == 't' ? "true" : "false";
        size_t n = strlen(lit);
        if (n > (size_t)(s->end - s->p) || memcmp(s->p, lit, n)) return 0;
        s->p += n;
        v->kind = c == 'n' ? MLC_JSON_NULL : MLC_JSON_BOOL;
    } else {
        accept(s, '-');
        if (!accept(s, '0') && !digits(s)) return 0;
        if (accept(s, '.') && !digits(s)) return 0;
        if (accept(s, 'e') || accept(s, 'E')) {
            if (!accept(s, '+')) accept(s, '-');
            if (!digits(s)) return 0;
        }
        v->kind = MLC_JSON_NUMBER;
    }
    size_t n = (size_t)(s->p - start);
    v->text = memcpy(s->dst, start, n);
    s->dst += n;
    *s->dst++ = 0;
    return 1;
}

static int key_order(const void *a, const void *b) {
    return strcmp((*(mlc_json *const *)a)->key, (*(mlc_json *const *)b)->key);
}

/* Each child uses one opener or comma in the source. Primitive strings
 * fit in their quoted spans; separators supply terminators for numbers.
 * A temporary parent link in next avoids recursion even for deep graphs. */
static int parse(cursor *s, mlc_json *root, mlc_json **index) {
    mlc_json *v = root, *fresh = root + 1;
    for (;;) {
        mlc_json *parent = v->next;
        if (parent) {
            ++parent->count;
            if (parent->kind == MLC_JSON_OBJECT) {
                if (peek(s) != '"') return 0;
                v->key = string_value(s);
                if (!v->key || peek(s) != ':') return 0;
                ++s->p;
            }
        }
        int c = peek(s);
        if (c == '[' || c == '{') {
            v->kind = c == '[' ? MLC_JSON_ARRAY : MLC_JSON_OBJECT;
            ++s->p;
            if (peek(s) != c + 2) {
                v->child = fresh;
                fresh->next = v;
                v = fresh++;
                continue;
            }
            ++s->p;
        } else if (!primitive(s, v, c)) return 0;
        for (;;) {
            parent = v->next;
            v->next = NULL;
            c = peek(s);
            if (!parent) return c == -1;
            if (c == ',') {
                ++s->p;
                v->next = fresh;
                fresh->next = parent;
                v = fresh++;
                break;
            }
            if (c != (parent->kind == MLC_JSON_ARRAY ? ']' : '}')) return 0;
            ++s->p;
            v = parent;
            v->index = index;
            for (mlc_json *p = v->child; p; p = p->next) *index++ = p;
            if (v->kind == MLC_JSON_OBJECT) {
                qsort(v->index, v->count, sizeof *index, key_order);
                for (size_t i = 1; i < v->count; ++i)
                    if (!strcmp(v->index[i-1]->key, v->index[i]->key)) return 0;
            }
        }
    }
}

mlc_json *mlc_json_parse(const void *bytes, size_t length) {
    const uint8_t *p = bytes;
    if (!bytes || length > PTRDIFF_MAX || !mw_utf8(bytes,length)) return NULL;
    size_t n = 1;
    for (size_t i = 0; i < length; ++i) n += p[i] == ',' || p[i] == '[' || p[i] == '{';
    size_t width = sizeof(mlc_json) + sizeof(mlc_json *);
    if (n > (SIZE_MAX - length - 1) / width) return NULL;
    mlc_json *root = calloc(1, n * width + length + 1);
    if (!root) return NULL;
    mlc_json **index = (mlc_json **)(root + n);
    cursor s = {p, p + length, (char *)(index + n)};
    if (parse(&s, root, index)) return root;
    free(root);
    return NULL;
}

void mlc_json_free(mlc_json *root) { free(root); }

const mlc_json *mlc_json_get(const mlc_json *object, const char *key) {
    if (!object || object->kind != MLC_JSON_OBJECT) return NULL;
    size_t lo = 0, hi = object->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = strcmp(key, object->index[mid]->key);
        if (!cmp) return object->index[mid];
        if (cmp < 0) hi = mid;
        else lo = mid + 1;
    }
    return NULL;
}

const mlc_json *mlc_json_at(const mlc_json *array, size_t index) {
    if (!array || array->kind != MLC_JSON_ARRAY || index >= array->count) return NULL;
    return array->index[index];
}

int mlc_json_size(const mlc_json *number, size_t *value) {
    if (!number || number->kind != MLC_JSON_NUMBER) return 0;
    size_t x = 0;
    for (const char *p = number->text; *p; ++p) {
        unsigned d = (unsigned)(*p - '0');
        if (d > 9 || x > (SIZE_MAX - d) / 10) return 0;
        x = x * 10 + d;
    }
    *value = x;
    return 1;
}
