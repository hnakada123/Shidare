#include "cpu_time.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/resource.h>
#include <time.h>
#endif

namespace shogi {

double process_cpu_seconds() {
#ifdef _WIN32
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) {
        return -1.0;
    }
    ULARGE_INTEGER kernel_ticks{}, user_ticks{};
    kernel_ticks.LowPart = kernel.dwLowDateTime;
    kernel_ticks.HighPart = kernel.dwHighDateTime;
    user_ticks.LowPart = user.dwLowDateTime;
    user_ticks.HighPart = user.dwHighDateTime;
    return (static_cast<double>(kernel_ticks.QuadPart) +
            static_cast<double>(user_ticks.QuadPart)) / 10000000.0;
#else
#if defined(CLOCK_PROCESS_CPUTIME_ID)
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) == 0) {
        return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
    }
#endif
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        const double user_s = static_cast<double>(usage.ru_utime.tv_sec) +
                              static_cast<double>(usage.ru_utime.tv_usec) * 1e-6;
        const double sys_s = static_cast<double>(usage.ru_stime.tv_sec) +
                             static_cast<double>(usage.ru_stime.tv_usec) * 1e-6;
        return user_s + sys_s;
    }
    return -1.0;
#endif
}

}  // namespace shogi
