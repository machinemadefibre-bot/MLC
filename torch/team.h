#ifndef MLC_TORCH_TEAM_H
#define MLC_TORCH_TEAM_H

typedef void mg_range(void *arg, size_t begin, size_t end);

#include <stdlib.h>
#if defined(__STDC_NO_ATOMICS__) && !(defined(_WIN32) && defined(_MSC_VER))
#undef MLC_TORCH_THREADS
#endif
#ifdef MLC_TORCH_THREADS
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

/* Use naturally aligned pointer-width tickets on MSVC without requiring
 * experimental C atomics. The interlocked operations are full barriers.
 * Ordinary polling only needs an acquire read, not a locked write. */
#if defined(_WIN32) && defined(_MSC_VER)
typedef volatile LONG_PTR mg_ticket;
#define MG_ACQUIRE(p) ((size_t)ReadLongPtrAcquire(p))
#define MG_RELAXED(p) ((size_t)ReadLongPtrNoFence(p))
#define MG_PUBLISH(p,v) WriteLongPtrRelease((p),(LONG_PTR)(v))
#ifdef _WIN64
#define MG_CLAIM(p,i) ((size_t)InterlockedCompareExchange64((p),(LONG_PTR)((i)+1),(LONG_PTR)(i)) == (i))
#define MG_COMPLETE(p) ((void)InterlockedIncrement64(p))
#else
#define MG_CLAIM(p,i) ((size_t)InterlockedCompareExchange((p),(LONG_PTR)((i)+1),(LONG_PTR)(i)) == (i))
#define MG_COMPLETE(p) ((void)InterlockedIncrement(p))
#endif
#else
#include <stdatomic.h>
typedef atomic_size_t mg_ticket;
#define MG_ACQUIRE(p) atomic_load_explicit((p),memory_order_acquire)
#define MG_RELAXED(p) atomic_load_explicit((p),memory_order_relaxed)
#define MG_PUBLISH(p,v) atomic_store_explicit((p),(v),memory_order_release)
#define MG_CLAIM(p,i) atomic_compare_exchange_weak_explicit((p),&(i),(i)+1,memory_order_relaxed,memory_order_relaxed)
#define MG_COMPLETE(p) atomic_fetch_add_explicit((p),1,memory_order_acq_rel)
#endif

/* One work queue per invocation, shared only by the caller and its own
 * helpers. Ticket numbers never repeat within a run. The total number of
 * tickets is bounded by the storage of distinct graph tensors. */
typedef struct {
    mg_ticket next, limit, done;
    mg_range *run;
    void *arg;
    size_t start, length, step;
    unsigned count;
#ifdef _WIN32
    PTP_WORK work;
#else
    pthread_t *ids;
#endif
} mg_team;

static inline void mg_pause(void) {
#ifdef _WIN32
    YieldProcessor();
#elif defined(__i386__) || defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

/* Only a successful claim reads the descriptor. The release of limit
 * publishes it. No descriptor can be replaced until all claims finish. */
static inline void mg_drain(mg_team *team, size_t stop) {
    while (MG_ACQUIRE(&team->done) != stop) {
        size_t i = MG_RELAXED(&team->next);
        size_t limit = MG_ACQUIRE(&team->limit);
        if (i < limit) {
            if (MG_CLAIM(&team->next,i)) {
                size_t begin = (i - team->start) * team->step, end = begin + team->step;
                team->run(team->arg, begin, end < team->length ? end : team->length);
                MG_COMPLETE(&team->done);
            }
        } else mg_pause();
    }
}

#ifdef _WIN32
static void CALLBACK mg_help(PTP_CALLBACK_INSTANCE instance, void *arg, PTP_WORK task) {
    (void)instance;
    (void)task;
    mg_drain(arg, SIZE_MAX);
}
#else
static void *mg_help(void *arg) {
    mg_drain(arg, SIZE_MAX);
    return NULL;
}
#endif

static inline unsigned mg_open(mg_team *team, unsigned requested) {
#ifdef _WIN32
    unsigned n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#else
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    unsigned n = online > 0 ? (unsigned)online : 1;
#endif
    if (requested && requested < n) n = requested;
    /* Leave scheduling headroom in automatic mode. Spinning through a
     * short layer can otherwise delay a worker holding the last tile. */
    if (!requested) n -= (n+2)/3;
    if (n < 2) return 0;
#ifdef _WIN32
    team->work = CreateThreadpoolWork(mg_help, team, NULL);
    if (!team->work) return 0;
    for (unsigned i=1; i<n; ++i) SubmitThreadpoolWork(team->work);
#else
    team->ids = calloc(n-1, sizeof *team->ids);
    if (!team->ids) return 0;
    n--;
    unsigned i = 0;
    while (i<n && !pthread_create(team->ids+i, NULL, mg_help, team)) ++i;
    n = i+1;
#endif
    return team->count = n;
}

static inline void mg_close(mg_team *team) {
    MG_PUBLISH(&team->done,SIZE_MAX);
#ifdef _WIN32
    WaitForThreadpoolWorkCallbacks(team->work, TRUE);
    CloseThreadpoolWork(team->work);
#else
    while (--team->count) pthread_join(team->ids[team->count-1], NULL);
    free(team->ids);
#endif
}
#else
typedef struct { unsigned count; } mg_team;
static inline unsigned mg_open(mg_team *team, unsigned requested) {
    (void)team; (void)requested;
    return 0;
}
static inline void mg_close(mg_team *team) { (void)team; }
#endif

static inline void mg_for(mg_team *team, size_t n, size_t step, mg_range *run, void *arg) {
#ifdef MLC_TORCH_THREADS
    if (team && n > step) {
        team->start = MG_RELAXED(&team->done);
        team->run = run;
        team->arg = arg;
        team->length = n;
        team->step = step;
        size_t limit = team->start + (n-1)/step + 1;
        MG_PUBLISH(&team->limit,limit);
        mg_drain(team, limit);
        return;
    }
#else
    (void)team; (void)step;
#endif
    run(arg,0,n);
}
#undef MG_ACQUIRE
#undef MG_RELAXED
#undef MG_PUBLISH
#undef MG_CLAIM
#undef MG_COMPLETE
#endif
