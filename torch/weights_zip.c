#include "weights_internal.h"

/* Indexed, borrowed views of the stored records written by torch.save and
 * torch.export. The central directory supplies lengths even when local
 * headers use descriptors. No member is extracted to the filesystem. */
static int order(mw_bytes a, mw_bytes b) {
    int cmp = memcmp(a.p, b.p, a.n < b.n ? a.n : b.n);
    return cmp ? cmp : (a.n > b.n) - (a.n < b.n);
}

static int compare_entry(const void *a, const void *b) {
    return order(((const mw_entry *)a)->name, ((const mw_entry *)b)->name);
}

mw_bytes mw_find(const mw_archive *archive, const char *dir, const char *name) {
    mw_bytes key = {(const uint8_t *)name, strlen(name)};
    size_t prefix = strlen(dir), lo = 0, hi = archive->count;
    while (lo < hi) {
        size_t mid = lo + (hi-lo)/2;
        mw_bytes file = archive->files[mid].name;
        int cmp = memcmp(file.p, dir, file.n < prefix ? file.n : prefix);
        if (!cmp) {
            if (file.n < prefix) cmp = -1;
            else cmp = order((mw_bytes){file.p + prefix, file.n - prefix}, key);
        }
        if (!cmp) return archive->files[mid].data;
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return (mw_bytes){0};
}

static int directory(mw_bytes bytes, mw_bytes *out, size_t *count) {
    if (bytes.n < 22) return 0;
    size_t at = bytes.n - 22;
    for (;;) {
        const uint8_t *p = bytes.p + at;
        if (mw_le(p,4) == 0x06054b50 && mw_le(p+20,2) == bytes.n-at-22) break;
        if (!at || bytes.n-at-22 == UINT16_MAX) return 0;
        --at;
    }
    const uint8_t *end = bytes.p + at;
    uint64_t n = mw_le(end+10,2), size = mw_le(end+12,4), offset = mw_le(end+16,4);
    if (at >= 20 && mw_le(end-20,4) == 0x07064b50) {
        uint64_t loc = mw_le(end-12,8);
        if (at < 76 || loc > at-76) return 0;
        const uint8_t *z64 = bytes.p + loc;
        if (mw_le(z64,4) != 0x06064b50) return 0;
        n = mw_le(z64+32,8);
        size = mw_le(z64+40,8);
        offset = mw_le(z64+48,8);
        at = (size_t)loc;
    }
    if (offset > at || size > at-offset || !n || n > size/46) return 0;
    *out = (mw_bytes){bytes.p + offset,(size_t)size};
    *count = (size_t)n;
    return 1;
}

/* ZIP64 extended information stores only fields with a 32-bit sentinel. */
static int expand64(const uint8_t *p, size_t bytes, uint64_t *fields) {
    while (bytes >= 4) {
        size_t len = (size_t)mw_le(p+2,2);
        if (len > bytes-4) return 0;
        if (mw_le(p,2) == 1) {
            p += 4;
            for (size_t i = 0; i < 3; ++i) {
                if (fields[i] == UINT32_MAX) {
                    if (len < 8) return 0;
                    fields[i] = mw_le(p,8);
                    p += 8;
                    len -= 8;
                }
            }
            return 1;
        }
        bytes -= len+4;
        p += len+4;
    }
    return 0;
}

static int record(mw_entry *file, mw_bytes *dir, mw_bytes source) {
    const uint8_t *p = dir->p;
    if (dir->n < 46 || mw_le(p,4) != 0x02014b50) return 0;
    size_t name = (size_t)mw_le(p+28,2), extra = (size_t)mw_le(p+30,2);
    size_t span = 46 + name + extra + (size_t)mw_le(p+32,2);
    if (span > dir->n || (p[8] & 1) || mw_le(p+10,2)) return 0;
    uint64_t fields[] = {mw_le(p+24,4),mw_le(p+20,4),mw_le(p+42,4)};
    if ((fields[0] == UINT32_MAX || fields[1] == UINT32_MAX || fields[2] == UINT32_MAX) &&
        !expand64(p+46+name,extra,fields)) return 0;
    uint64_t len = fields[0], at = fields[2];
    if (len != fields[1] || at > source.n || source.n-at < 30) return 0;
    const uint8_t *local = source.p + at;
    size_t header = 30 + name + (size_t)mw_le(local+28,2);
    if (mw_le(local,4) != 0x04034b50 || mw_le(local+26,2) != name ||
        header > source.n-at || len > source.n-at-header || memcmp(p+46,local+30,name))
        return 0;
    file->name = (mw_bytes){p+46,name};
    file->data = (mw_bytes){local+header,(size_t)len};
    dir->p += span;
    dir->n -= span;
    return 1;
}

int mw_zip(mw_archive *archive, mw_bytes bytes) {
    mw_bytes dir;
    if (!directory(bytes,&dir,&archive->count)) return 0;
    archive->files = calloc(archive->count,sizeof *archive->files);
    if (!archive->files) return 0;
    bytes.n = (size_t)(dir.p - bytes.p);
    for (size_t i = 0; i < archive->count; ++i)
        if (!record(archive->files+i,&dir,bytes)) return 0;
    if (dir.n) return 0;
    qsort(archive->files, archive->count, sizeof *archive->files, compare_entry);
    mw_bytes first = archive->files[0].name;
    const uint8_t *slash = memchr(first.p,'/',first.n);
    size_t prefix = slash ? (size_t)(slash-first.p)+1 : 0;
    for (size_t i = 1; i < archive->count; ++i) {
        mw_bytes current = archive->files[i].name;
        if (!order(archive->files[i-1].name,current)) return 0;
        if (current.n < prefix || memcmp(current.p,first.p,prefix)) prefix = 0;
    }
    for (size_t i = 0; i < archive->count; ++i) {
        archive->files[i].name.p += prefix;
        archive->files[i].name.n -= prefix;
    }
    mw_bytes endian = mw_find(archive,"","byteorder");
    if (endian.p) {
        archive->big = endian.n == 3 && !memcmp(endian.p,"big",3);
        if (!archive->big && (endian.n != 6 || memcmp(endian.p,"little",6))) return 0;
    }
    return 1;
}
