#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* No allocation, file I/O, backtrace, or extra mutex on intercepted hot paths.
 * Shared ring uses release publication; the external reader checks sequence twice.
 * Records: seq, kind, tid, phase, frame, object, peer, caller, start, end,
 *          thread_cpu_ns, result, owner_acquired, reserved[3].
 */
enum { COUNT = 16384, LOCKS = 65536 };
enum { PHASE = 1, LOCK_WAIT, LOCK_HOLD, COND_WAIT, GPU_STREAM, GPU_DEVICE,
       GPU_EVENT, GPU_ALLOC, GPU_FREE, GPU_COPY, DRIVER_STREAM, DRIVER_CONTEXT,
       GPU_ALLOC_PITCH, GPU_ALLOC_ASYNC, GPU_FREE_ASYNC, GPU_COPY_2D, GPU_COPY_2D_ASYNC,
       GPU_COPY_PEER_ASYNC, GPU_COPY_SYMBOL };
typedef struct { _Atomic uint64_t seq; uint64_t v[15]; } Record;
typedef struct { uint64_t magic, version; _Atomic uint64_t head, overflow; _Atomic uint64_t writer_drops; uint64_t pad[3]; Record records[COUNT]; } Ring;
typedef struct { _Atomic uintptr_t key; _Atomic uint64_t owner, acquired, cpu, caller, frame, phase, depth; } Lock;
static Lock locks[LOCKS];
static Ring *ring;
static uintptr_t cu_lo, cu_hi;
static _Thread_local int guard;
static _Thread_local uint64_t frame_id, phase_id, phase_start, phase_cpu;
static int (*real_lock)(pthread_mutex_t *);
static int (*real_unlock)(pthread_mutex_t *);
static int (*real_trylock)(pthread_mutex_t *);
static int (*real_cond_wait)(pthread_cond_t *, pthread_mutex_t *);
static int (*real_cond_timedwait)(pthread_cond_t *, pthread_mutex_t *, const struct timespec *);

static uint64_t ns(clockid_t clock) {
  struct timespec ts;
  clock_gettime(clock, &ts);
  return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}
static uint64_t tid(void) { return syscall(SYS_gettid); }
static int tracked(uintptr_t caller) { return phase_id || (caller >= cu_lo && caller < cu_hi); }
static void record(uint64_t kind, uint64_t phase, uint64_t frame, uintptr_t object,
                   uint64_t peer, uintptr_t caller, uint64_t start, uint64_t end,
                   uint64_t cpu, int result, uint64_t acquired) {
  if (!ring) { return; }
  if (kind != PHASE && !phase && !(caller >= cu_lo && caller < cu_hi)) { return; }
  uint64_t index = atomic_fetch_add_explicit(&ring->head, 1, memory_order_relaxed);
  Record *r = &ring->records[index % COUNT];
  uint64_t previous = atomic_load_explicit(&r->seq, memory_order_acquire);
  if (previous == UINT64_MAX || !atomic_compare_exchange_strong(&r->seq, &previous, UINT64_MAX)) {
    atomic_fetch_add(&ring->writer_drops, 1);
    return;
  }
  uint64_t values[15] = {kind, tid(), phase, frame, object, peer, caller, start, end, cpu,
                        (uint64_t)(int64_t)result, acquired, 0, 0, 0};
  for (unsigned i = 0; i < 15; ++i) { r->v[i] = values[i]; }
  atomic_store_explicit(&r->seq, index + 1, memory_order_release);
}
static Lock *entry(pthread_mutex_t *mutex) {
  uintptr_t key = (uintptr_t)mutex;
  size_t hash = (key >> 3) % LOCKS;
  for (unsigned i = 0; i < 32; ++i) {
    Lock *item = &locks[(hash + i) % LOCKS];
    uintptr_t old = atomic_load(&item->key);
    if (old == key) { return item; }
    if (!old && atomic_compare_exchange_strong(&item->key, &old, key)) { return item; }
  }
  if (ring) { atomic_fetch_add(&ring->overflow, 1); }
  return NULL;
}
static void own(Lock *e, uint64_t now, uintptr_t caller) {
  if (!e) { return; }
  if (atomic_load(&e->owner) == tid()) {
    atomic_fetch_add(&e->depth, 1);
    return;
  }
  atomic_store(&e->acquired, now);
  atomic_store(&e->cpu, ns(CLOCK_THREAD_CPUTIME_ID));
  atomic_store(&e->caller, caller);
  atomic_store(&e->frame, frame_id);
  atomic_store(&e->phase, phase_id);
  atomic_store(&e->depth, 1);
  atomic_store(&e->owner, tid());
}
static void release(Lock *e) {
  if (!e || atomic_load(&e->owner) != tid()) { return; }
  if (atomic_load(&e->depth) > 1) { atomic_fetch_sub(&e->depth, 1); return; }
  uint64_t end = ns(CLOCK_MONOTONIC), start = atomic_load(&e->acquired);
  if (end - start >= 2000000) {
    record(LOCK_HOLD, atomic_load(&e->phase), atomic_load(&e->frame), atomic_load(&e->key),
           tid(), atomic_load(&e->caller), start, end,
           ns(CLOCK_THREAD_CPUTIME_ID) - atomic_load(&e->cpu), 0, start);
  }
  atomic_store(&e->owner, 0);
  atomic_store(&e->depth, 0);
}
__attribute__((constructor)) static void resolve(void) {
  ++guard;
  real_lock = dlsym(RTLD_NEXT, "pthread_mutex_lock");
  real_unlock = dlsym(RTLD_NEXT, "pthread_mutex_unlock");
  real_trylock = dlsym(RTLD_NEXT, "pthread_mutex_trylock");
  real_cond_wait = dlsym(RTLD_NEXT, "pthread_cond_wait");
  real_cond_timedwait = dlsym(RTLD_NEXT, "pthread_cond_timedwait");
  --guard;
}
/* Activated explicitly only in the diagnostic camera process, never in its
 * watchdog, tegrastats, or other children that merely inherit LD_PRELOAD. */
static int module_range(struct dl_phdr_info *info, size_t size, void *data) {
  (void)size; (void)data;
  if (!strstr(info->dlpi_name, "libcuvslam.so")) { return 0; }
  cu_lo = UINTPTR_MAX; cu_hi = 0;
  for (unsigned i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr) *p = &info->dlpi_phdr[i];
    if (p->p_type != PT_LOAD) { continue; }
    uintptr_t lo = info->dlpi_addr + p->p_vaddr, hi = lo + p->p_memsz;
    if (lo < cu_lo) { cu_lo = lo; }
    if (hi > cu_hi) { cu_hi = hi; }
  }
  return 1;
}
int b0_native_start(const char *path) {
  if (ring) { return 0; }
  int fd = open(path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (fd < 0) { return errno; }
  if (ftruncate(fd, sizeof(Ring))) { int error = errno; close(fd); return error; }
  void *p = mmap(NULL, sizeof(Ring), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) { return errno; }
  dl_iterate_phdr(module_range, NULL);
  Ring *r = p;
  r->magic = 0x42304e4154495645ULL;
  r->version = 1;
  ring = r;
  return 0;
}
void b0_phase_begin(uint64_t phase, uint64_t frame) {
  phase_id = phase; frame_id = frame;
  phase_start = ns(CLOCK_MONOTONIC); phase_cpu = ns(CLOCK_THREAD_CPUTIME_ID);
}
void b0_phase_end(void) {
  uint64_t end = ns(CLOCK_MONOTONIC);
  record(PHASE, phase_id, frame_id, 0, 0, 0, phase_start, end,
         ns(CLOCK_THREAD_CPUTIME_ID) - phase_cpu, 0, 0);
  phase_id = frame_id = 0;
}
int pthread_mutex_lock(pthread_mutex_t *mutex) {
  if (!real_lock) { resolve(); }
  if (!ring || guard || !tracked((uintptr_t)__builtin_return_address(0))) { return real_lock(mutex); }
  ++guard;
  Lock *e = entry(mutex);
  uint64_t peer = e ? atomic_load(&e->owner) : 0;
  uint64_t acquired = e ? atomic_load(&e->acquired) : 0;
  uintptr_t caller = (uintptr_t)__builtin_return_address(0);
  uint64_t start = ns(CLOCK_MONOTONIC), cpu = ns(CLOCK_THREAD_CPUTIME_ID);
  int result = real_lock(mutex);
  uint64_t end = ns(CLOCK_MONOTONIC);
  if (end - start >= 2000000) {
    record(LOCK_WAIT, phase_id, frame_id, (uintptr_t)mutex, peer, caller, start, end,
           ns(CLOCK_THREAD_CPUTIME_ID) - cpu, result, acquired);
  }
  if (!result || result == EOWNERDEAD) { own(e, end, caller); }
  --guard;
  return result;
}
int pthread_mutex_trylock(pthread_mutex_t *mutex) {
  if (!real_trylock) { resolve(); }
  int result = real_trylock(mutex);
  if (ring && !guard && tracked((uintptr_t)__builtin_return_address(0)) && (!result || result == EOWNERDEAD)) {
    ++guard; own(entry(mutex), ns(CLOCK_MONOTONIC), (uintptr_t)__builtin_return_address(0)); --guard;
  }
  return result;
}
int pthread_mutex_unlock(pthread_mutex_t *mutex) {
  if (!real_unlock) { resolve(); }
  if (ring && !guard && tracked((uintptr_t)__builtin_return_address(0))) { ++guard; release(entry(mutex)); --guard; }
  return real_unlock(mutex);
}
int pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex) {
  if (!real_cond_wait) { resolve(); }
  if (!ring || guard || !tracked((uintptr_t)__builtin_return_address(0))) { return real_cond_wait(cond, mutex); }
  Lock *e = entry(mutex);
  release(e);
  uint64_t start = ns(CLOCK_MONOTONIC), cpu = ns(CLOCK_THREAD_CPUTIME_ID);
  int result = real_cond_wait(cond, mutex);
  uint64_t end = ns(CLOCK_MONOTONIC);
  own(e, end, (uintptr_t)__builtin_return_address(0));
  if (end-start >= 2000000) {
    record(COND_WAIT, phase_id, frame_id, (uintptr_t)mutex, (uintptr_t)cond,
           (uintptr_t)__builtin_return_address(0), start, end,
           ns(CLOCK_THREAD_CPUTIME_ID)-cpu, result, 0);
  }
  return result;
}
int pthread_cond_timedwait(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *until) {
  if (!real_cond_timedwait) { resolve(); }
  if (!ring || guard || !tracked((uintptr_t)__builtin_return_address(0))) { return real_cond_timedwait(cond, mutex, until); }
  Lock *e = entry(mutex);
  release(e);
  uint64_t start = ns(CLOCK_MONOTONIC), cpu = ns(CLOCK_THREAD_CPUTIME_ID);
  int result = real_cond_timedwait(cond, mutex, until);
  uint64_t end = ns(CLOCK_MONOTONIC);
  own(e, end, (uintptr_t)__builtin_return_address(0));
  if (end-start >= 2000000) {
    record(COND_WAIT, phase_id, frame_id, (uintptr_t)mutex, (uintptr_t)cond,
           (uintptr_t)__builtin_return_address(0), start, end,
           ns(CLOCK_THREAD_CPUTIME_ID)-cpu, result, 0);
  }
  return result;
}
static void *gpu_symbol(const char *name, int driver) {
  
  ++guard;
  void *symbol = dlsym(RTLD_NEXT, name);
  --guard;
  if (symbol) {  return symbol; }
  /* Python extension dependencies are often RTLD_LOCAL. Resolve the already
   * loaded runtime by handle instead of returning an instrumentation error. */
  
  ++guard;
  void *handle = dlopen(driver ? "libcuda.so.1" : "libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
  if (!handle) { --guard; return NULL; }
  
  symbol = dlsym(handle, name);
  
  dlclose(handle);
  --guard;
  return symbol;
}
/* Resolve CUDA lazily: libcuda/libcudart need not be loaded at process start.
 * No extra synchronization/event is inserted. Return values are unchanged. */
#define GPU_WRAPPER(NAME, KIND, PARAMS, ARGS, OBJECT) \
int NAME PARAMS { \
  static _Atomic(void *) cached; \
  void *address = atomic_load(&cached); \
  if (!address) { address = gpu_symbol(#NAME, strncmp(#NAME, "cuda", 4) != 0); atomic_store(&cached, address); } \
  int (*function) PARAMS = address; \
  if (!function) { return 999; } \
  if (!ring || guard) { return function ARGS; } \
  ++guard; \
  uint64_t start = ns(CLOCK_MONOTONIC), cpu = ns(CLOCK_THREAD_CPUTIME_ID); \
  int result = function ARGS; \
  uint64_t end = ns(CLOCK_MONOTONIC); \
  if (end-start >= 2000000) { \
    record(KIND, phase_id, frame_id, (uintptr_t)(OBJECT), 0, \
           (uintptr_t)__builtin_return_address(0), start, end, \
           ns(CLOCK_THREAD_CPUTIME_ID)-cpu, result, 0); \
  } \
  --guard; return result; \
}
GPU_WRAPPER(cudaStreamSynchronize, GPU_STREAM, (void *stream), (stream), stream)
GPU_WRAPPER(cudaDeviceSynchronize, GPU_DEVICE, (void), (), 0)
GPU_WRAPPER(cudaEventSynchronize, GPU_EVENT, (void *event), (event), event)
GPU_WRAPPER(cudaMalloc, GPU_ALLOC, (void **ptr, size_t size), (ptr, size), 0)
GPU_WRAPPER(cudaFree, GPU_FREE, (void *ptr), (ptr), ptr)
GPU_WRAPPER(cudaMemcpy, GPU_COPY, (void *dst, const void *src, size_t size, int kind), (dst, src, size, kind), dst)
GPU_WRAPPER(cudaMemcpyAsync, GPU_COPY, (void *dst, const void *src, size_t size, int kind, void *stream), (dst, src, size, kind, stream), stream)
GPU_WRAPPER(cuStreamSynchronize, DRIVER_STREAM, (void *stream), (stream), stream)
GPU_WRAPPER(cuCtxSynchronize, DRIVER_CONTEXT, (void), (), 0)

GPU_WRAPPER(cudaStreamSynchronize_ptsz, GPU_STREAM, (void *stream), (stream), stream)
GPU_WRAPPER(cudaMemcpy2DAsync, GPU_COPY_2D_ASYNC, (void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, int kind, void *stream), (dst, dpitch, src, spitch, width, height, kind, stream), stream)
GPU_WRAPPER(cuEventSynchronize, GPU_EVENT, (void *event), (event), event)

/* Acquire loads matter on ARM64; Python struct reads alone are not barriers. */
uint64_t b0_ring_head(const Ring *r) {
  return atomic_load_explicit(&r->head, memory_order_acquire);
}
int b0_ring_record(const Ring *r, uint64_t index, uint64_t *out) {
  const Record *slot = &r->records[index % COUNT];
  uint64_t expected = index + 1;
  if (atomic_load_explicit(&slot->seq, memory_order_acquire) != expected) { return 0; }
  out[0] = expected;
  for (unsigned i = 0; i < 15; ++i) { out[i + 1] = slot->v[i]; }
  atomic_thread_fence(memory_order_acquire);
  return atomic_load_explicit(&slot->seq, memory_order_acquire) == expected;
}

GPU_WRAPPER(cudaMallocPitch, GPU_ALLOC_PITCH, (void **ptr, size_t *pitch, size_t width, size_t height), (ptr, pitch, width, height), 0)
GPU_WRAPPER(cudaMallocAsync, GPU_ALLOC_ASYNC, (void **ptr, size_t size, void *stream), (ptr, size, stream), stream)
GPU_WRAPPER(cudaFreeAsync, GPU_FREE_ASYNC, (void *ptr, void *stream), (ptr, stream), stream)
GPU_WRAPPER(cudaMemcpy2D, GPU_COPY_2D, (void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, int kind), (dst, dpitch, src, spitch, width, height, kind), dst)
GPU_WRAPPER(cudaMemcpyPeerAsync, GPU_COPY_PEER_ASYNC, (void *dst, int device, const void *src, int source_device, size_t size, void *stream), (dst, device, src, source_device, size, stream), stream)
GPU_WRAPPER(cudaMemcpyToSymbol, GPU_COPY_SYMBOL, (const void *symbol, const void *src, size_t size, size_t offset, int kind), (symbol, src, size, offset, kind), symbol)
