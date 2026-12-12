#include "weights_internal.h"
#include "weights_json.h"

/* Data-only decoder for torch.save protocol 2 through 5. Operands are
 * indices into a table, so memo aliases survive both container mutation
 * and table growth. Index zero denotes MARK. There is no object dispatch. */
enum tag {
    OTHER, INTEGER, STRING, TUPLE, MAP, LIST, STORAGE, TENSOR,
    ORDERED, REBUILD, REBUILD3, PARAMETER, UNTYPED, DTYPE
};
typedef struct { size_t *ids, n, capacity; } sequence;
typedef struct {
    enum tag tag;
    size_t value;
    const char *text;
    sequence seq;
} node;
typedef struct {
    mw_bytes src;
    char *text;
    node *items;
    size_t count, capacity;
    sequence stack, memo;
} reader;

static int extend(sequence *s, const size_t *ids, size_t n) {
    if (!n) return 1;
    if (n > SIZE_MAX/sizeof *ids - s->n) return 0;
    size_t len = s->n+n;
    if (len > s->capacity) {
        size_t cap = s->capacity * 2;
        if (cap < len || cap > SIZE_MAX/sizeof *ids) cap = len;
        size_t *p = realloc(s->ids,cap*sizeof *p);
        if (!p) return 0;
        s->ids = p;
        s->capacity = cap;
    }
    memcpy(s->ids+s->n,ids,n*sizeof *ids);
    s->n = len;
    return 1;
}

static int push(reader *r, node item) {
    if (r->count == r->capacity) {
        size_t cap = r->capacity ? r->capacity * 2 : 64;
        if (cap > SIZE_MAX/sizeof *r->items) return 0;
        node *p = realloc(r->items,cap*sizeof *p);
        if (!p) return 0;
        r->items = p;
        r->capacity = cap;
    }
    r->items[r->count++] = item;
    return extend(&r->stack,&r->count,1);
}

static node *get(const reader *r, size_t id) {
    return id ? r->items+id-1 : NULL;
}

static int is(const node *x, enum tag tag) { return x && x->tag == tag; }

static node *pop(reader *r) {
    return r->stack.n ? get(r,r->stack.ids[--r->stack.n]) : NULL;
}

static const uint8_t *take(reader *r, uint64_t bytes) {
    if (bytes > r->src.n) return NULL;
    const uint8_t *p = r->src.p;
    r->src.p += bytes;
    r->src.n -= (size_t)bytes;
    return p;
}

static int number(reader *r, size_t width, uint64_t *x) {
    const uint8_t *p = take(r,width);
    if (!p) return 0;
    *x = mw_le(p,width);
    return 1;
}

/* The opcode or length field pays for the NUL, each line includes LF. */
static const char *string(reader *r, uint64_t n) {
    const uint8_t *p = take(r,n);
    if (!p || memchr(p,0,(size_t)n) || !mw_utf8(p,(size_t)n)) return NULL;
    char *text = r->text;
    memcpy(text,p,(size_t)n);
    text[n] = 0;
    r->text += n+1;
    return text;
}

static const char *line(reader *r) {
    const uint8_t *end = memchr(r->src.p,'\n',r->src.n);
    if (!end) return NULL;
    const char *text = string(r,(size_t)(end-r->src.p));
    take(r,1);
    return text;
}

static int global(reader *r, const char *module, const char *name) {
    if (!module || !name) return 0;
    static const struct { const char *module, *name; enum tag tag; } symbols[] = {
        {"collections","OrderedDict",ORDERED},
        {"torch._utils","_rebuild_tensor",REBUILD},
        {"torch._utils","_rebuild_tensor_v2",REBUILD},
        {"torch._utils","_rebuild_tensor_v3",REBUILD3},
        {"torch._utils","_rebuild_parameter",PARAMETER},
        {"torch._utils","_rebuild_parameter_with_state",PARAMETER},
        {"torch.storage","UntypedStorage",UNTYPED}
    };
    for (size_t i = 0; i < sizeof symbols/sizeof *symbols; ++i)
        if (!strcmp(module,symbols[i].module) && !strcmp(name,symbols[i].name))
            return push(r,(node){.tag=symbols[i].tag});
    if (strcmp(module,"torch")) return 0;
    static const char *const types[] = {
        "FloatStorage","HalfStorage","BFloat16Storage","DoubleStorage","CharStorage",
        "ShortStorage","IntStorage","LongStorage","ByteStorage","uint16","uint32",
        "uint64","BoolStorage"
    };
    for (size_t i = 0; i < sizeof types/sizeof *types; ++i)
        if (!strcmp(name,types[i])) return push(r,(node){.tag=DTYPE,.value=i});
    return 0;
}

static int reduce(reader *r) {
    node *args = pop(r), *fn = pop(r);
    if (!is(args,TUPLE) || !fn) return 0;
    size_t n = args->seq.n;
    if (fn->tag == ORDERED && !n) return push(r,(node){.tag=MAP});
    if (fn->tag == PARAMETER && n && is(get(r,args->seq.ids[0]),TENSOR))
        return extend(&r->stack,args->seq.ids,1);
    /* Optional tensor metadata can change value semantics (e.g. neg).
     * Accept only the plain strided rebuild layouts. */
    if ((fn->tag == REBUILD && (n == 4 || n == 6)) || (fn->tag == REBUILD3 && n == 7))
        return push(r,(node){.tag=TENSOR,.value=(size_t)(args-r->items)+1});
    return 0;
}

static int container(reader *r, int code) {
    sequence *s = &r->stack;
    size_t start, end, mark = 0;
    /* Only TUPLE1 through TUPLE3 use non-ASCII opcodes here. */
    int small_tuple = code >= 0x85;
    if (code == 's' || code == 'a' || small_tuple) {
        size_t n = code == 's' ? 2 : code == 'a' ? 1 : (size_t)code-0x84;
        if (s->n < n) return 0;
        start = s->n-n;
    } else {
        start = s->n;
        while (start && s->ids[start-1]) --start;
        if (!start) return 0;
        mark = 1;
    }
    end = s->n;
    s->n = start-mark;
    for (size_t i = start; i < end; ++i)
        if (!s->ids[i]) return 0;
    if (code == 't' || small_tuple) {
        node tuple = {.tag=TUPLE};
        if (!extend(&tuple.seq,s->ids+start,end-start)) return 0;
        size_t previous = r->count;
        int ok = push(r,tuple);
        if (r->count == previous) free(tuple.seq.ids);
        return ok;
    }
    enum tag type = code == 'a' || code == 'e' ? LIST : MAP;
    if (!s->n || (type == MAP && (end-start)%2)) return 0;
    node *dst = get(r,s->ids[s->n-1]);
    return is(dst,type) && extend(&dst->seq,s->ids+start,end-start);
}

static int step(reader *r, int code) {
    sequence *s = &r->stack;
    uint64_t x = 0;
    const char *text;
    node *v;
    switch (code) {
    case 0x95: return number(r,8,&x) && x <= r->src.n; /* FRAME */
    case '(': {
        size_t marker = 0;
        return extend(s,&marker,1);
    }
    case 'q': case 'r': case 0x94:
        if (code != 0x94 && (!number(r,code == 'q' ? 1 : 4,&x) || x != r->memo.n))
            return 0;
        return s->n && s->ids[s->n-1] && extend(&r->memo,s->ids+s->n-1,1);
    case 'h': case 'j':
        return number(r,code == 'h' ? 1 : 4,&x) && x < r->memo.n &&
               extend(s,r->memo.ids+x,1);
    case 'N': case 0x88: case 0x89: return push(r,(node){0});
    case 'G': return take(r,8) && push(r,(node){0});
    case 'C': case 'B':
        return number(r,code == 'C' ? 1 : 4,&x) && take(r,x) && push(r,(node){0});
    case 'K': case 'M': case 'J':
        if (!number(r,code == 'K' ? 1 : code == 'M' ? 2 : 4,&x)) return 0;
        return push(r,(node){.tag=x > INT32_MAX ? OTHER : INTEGER,.value=(size_t)x});
    case 0x8a: case 0x8b: {
        if (!number(r,code == 0x8a ? 1 : 4,&x)) return 0;
        const uint8_t *p = take(r,x);
        if (!p) return 0;
        if (x > sizeof(size_t) || (x && (p[x-1] & 128))) return push(r,(node){0});
        return push(r,(node){.tag=INTEGER,.value=(size_t)mw_le(p,(size_t)x)});
    }
    case 'X': case 0x8c: case 0x8d:
        if (!number(r,code == 'X' ? 4 : code == 0x8c ? 1 : 8,&x)) return 0;
        text = string(r,x);
        return text && push(r,(node){.tag=STRING,.text=text});
    case 'c':
        text = line(r);
        return global(r,text,line(r));
    case 0x93: {
        node *name = pop(r);
        node *module = pop(r);
        return is(module,STRING) && is(name,STRING) && global(r,module->text,name->text);
    }
    case '}': return push(r,(node){.tag=MAP});
    case ']': return push(r,(node){.tag=LIST});
    case ')': return push(r,(node){.tag=TUPLE});
    case 't': case 0x85: case 0x86: case 0x87: case 's': case 'u': case 'a': case 'e':
        return container(r,code);
    case 'Q':
        v = pop(r);
        return is(v,TUPLE) && v->seq.n == 5 &&
               push(r,(node){.tag=STORAGE,.value=(size_t)(v-r->items)+1});
    case 'R': return reduce(r);
    case 'b':
        v = pop(r);
        return is(v,MAP) && s->n && is(get(r,s->ids[s->n-1]),MAP);
    default: return 0;
    }
}

static node *at(const reader *r, const node *v, size_t i) {
    return get(r,v->seq.ids[i]);
}

static int tensor(mlc_weights *w, const mw_archive *archive, const reader *r,
                  const char *name, const node *item) {
    node *args = get(r,item->value);
    node *storage = at(r,args,0), *offset = at(r,args,1);
    node *shape = at(r,args,2), *stride = at(r,args,3);
    if (!is(storage,STORAGE) || !is(offset,INTEGER) || !is(shape,TUPLE) ||
        !is(stride,TUPLE) || shape->seq.n != stride->seq.n) return 0;
    node *fields = get(r,storage->value);
    node *tag = at(r,fields,0), *type = at(r,fields,1), *id = at(r,fields,2);
    node *size = at(r,fields,4);
    if (!is(tag,STRING) || strcmp(tag->text,"storage") || !is(id,STRING) ||
        !is(size,INTEGER)) return 0;
    int raw = args->seq.n == 7;
    if (raw) {
        if (!is(type,UNTYPED)) return 0;
        type = at(r,args,6);
    }
    if (!is(type,DTYPE)) return 0;
    mlc_dtype dtype = (mlc_dtype)type->value;
    mw_bytes data = mw_find(archive,"data/",id->text);
    size_t width = raw ? 1 : mlc_dtype_size(dtype);
    if (!data.p || data.n%width || data.n/width != size->value) return 0;
    size_t *axes;
    mlc_weight *t = mw_add(w,name,shape->seq.n,&axes);
    if (!t) return 0;
    for (size_t i = 0; i < t->rank; ++i) {
        node *d = at(r,shape,i), *s = at(r,stride,i);
        if (!is(d,INTEGER) || !is(s,INTEGER)) return 0;
        axes[i] = d->value;
        axes[i+t->rank] = s->value;
    }
    t->storage = data.p;
    t->storage_bytes = data.n;
    t->dtype = dtype;
    t->offset = offset->value;
    t->big_endian = archive->big;
    return 1;
}

static int collect(mlc_weights *w, const mw_archive *archive, const reader *r) {
    if (r->stack.n != 1) return 0;
    node *root = get(r,r->stack.ids[0]);
    if (!is(root,MAP)) return 0;
    /* A wrapped state dictionary takes precedence over optimizer data. */
    for (size_t depth = 0; depth < r->count; ++depth) {
        node *next = NULL;
        for (size_t i = 0; i < root->seq.n; i += 2) {
            node *key = at(r,root,i), *value = at(r,root,i+1);
            if (is(key,STRING) && is(value,MAP) &&
                (!strcmp(key->text,"model_state_dict") || !strcmp(key->text,"state_dict") ||
                 !strcmp(key->text,"model"))) {
                next = value;
                break;
            }
        }
        if (!next) {
            size_t before = mlc_weights_count(w);
            for (size_t i = 0; i < root->seq.n; i += 2) {
                node *key = at(r,root,i), *value = at(r,root,i+1);
                if (is(value,TENSOR) &&
                    (!is(key,STRING) || !tensor(w,archive,r,key->text,value))) return 0;
            }
            return !root->seq.n || before != mlc_weights_count(w);
        }
        root = next;
    }
    return 0;
}

int mw_pickle(mlc_weights *w, const mw_archive *archive, mw_bytes data) {
    if (data.n < 3 || data.p[0] != 0x80 || data.p[1] < 2 || data.p[1] > 5 ||
        data.p[data.n-1] != '.') return 0;
    char *strings = malloc(data.n);
    if (!strings) return 0;
    reader r = {.src={data.p+2,data.n-2},.text=strings};
    int ok = 1;
    while (ok && r.src.n > 1) ok = step(&r,*take(&r,1));
    ok = ok && r.src.n == 1 && collect(w,archive,&r);
    for (size_t i = 0; i < r.count; ++i) free(r.items[i].seq.ids);
    free(r.items);
    free(r.stack.ids);
    free(r.memo.ids);
    free(strings);
    return ok;
}
