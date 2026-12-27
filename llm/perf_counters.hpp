#pragma once
// CPU-cycle and memory-access (cache-miss) instrumentation.
//
// Added to satisfy the supervisor's "more timing: CPU cycles, memory access,
// computation" request. This complements the existing wall-clock (chrono) and
// thread-CPU-time (clock_gettime) timers already in multi.cpp/inspector.cpp;
// it does not replace them.
//
// - cycles(): always available on x86/x86_64 via RDTSC. Cheap, no privileges
//   required. NOT a wall-clock substitute (frequency can scale), but gives a
//   hardware-level cost signal the supervisor asked for.
// - PerfCounters: optional Linux perf_event_open wrapper for cache references
//   and cache misses (a proxy for "memory access" work). Opens lazily and
//   fails closed: if the kernel/VM denies access (no CAP_PERFMON, perf_event
//   paranoid setting, containerized VM, etc.) available() returns false and
//   every read returns -1 rather than crashing or silently returning zero.

#include <cstdint>

#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#define NM_HAVE_RDTSC 1
#else
#define NM_HAVE_RDTSC 0
#endif

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <cstring>
#define NM_HAVE_PERF_EVENT 1
#else
#define NM_HAVE_PERF_EVENT 0
#endif

namespace nm_llm::perf {

// Monotonic CPU-cycle counter. Use only for relative deltas (end - start),
// never as an absolute measurement, and never to compare across cores.
inline std::uint64_t cycles() {
#if NM_HAVE_RDTSC
    return __rdtsc();
#else
    return 0;  // Non-x86 build: cycle counting unavailable, callers must
               // treat 0 as "not measured", not as a real reading.
#endif
}

enum class Counter { cache_references, cache_misses };

// One hardware counter, opened for the calling thread only. Not thread-safe
// across threads: each worker thread that wants counts must construct its
// own instance (matches the existing thread_local pattern in multi.cpp).
class PerfCounters {
public:
    explicit PerfCounters(Counter which) {
#if NM_HAVE_PERF_EVENT
        perf_event_attr attr{};
        attr.size = sizeof(attr);
        attr.type = PERF_TYPE_HARDWARE;
        attr.config = which == Counter::cache_misses
            ? PERF_COUNT_HW_CACHE_MISSES
            : PERF_COUNT_HW_CACHE_REFERENCES;
        attr.disabled = 1;
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        // pid=0 (calling thread), cpu=-1 (any CPU the thread runs on).
        fd_ = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0));
#endif
    }

    ~PerfCounters() {
#if NM_HAVE_PERF_EVENT
        if (fd_ >= 0) close(fd_);
#endif
    }

    PerfCounters(const PerfCounters &) = delete;
    PerfCounters & operator=(const PerfCounters &) = delete;

    bool available() const { return fd_ >= 0; }

    void reset_and_start() {
#if NM_HAVE_PERF_EVENT
        if (fd_ < 0) return;
        ioctl(fd_, PERF_EVENT_IOC_RESET, 0);
        ioctl(fd_, PERF_EVENT_IOC_ENABLE, 0);
#endif
    }

    // Stops counting and returns the count since reset_and_start(), or -1 if
    // this counter could not be opened on this machine/VM.
    long long stop_and_read() {
#if NM_HAVE_PERF_EVENT
        if (fd_ < 0) return -1;
        ioctl(fd_, PERF_EVENT_IOC_DISABLE, 0);
        long long value = 0;
        if (read(fd_, &value, sizeof(value)) != sizeof(value)) return -1;
        return value;
#else
        return -1;
#endif
    }

private:
    int fd_ = -1;
};

}  // namespace nm_llm::perf
