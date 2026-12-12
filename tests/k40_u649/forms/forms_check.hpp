// forms_check.hpp - shared counters for the per-module theory tests in tests/k40_u649/forms.
#pragma once
#include <cstdio>
static long g_checks = 0, g_fail = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; if (g_fail < 40) std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)
#define CHECK_EQ(a, b) do { ++g_checks; auto a_ = (a); auto b_ = (b); if (!(a_ == b_)) { ++g_fail; if (g_fail < 40) \
    std::printf("FAIL %s:%d  %s == %s  (0x%llx vs 0x%llx)\n", __FILE__, __LINE__, #a, #b, (unsigned long long)a_, (unsigned long long)b_); } } while (0)
static int forms_report(const char* name) {
    std::printf("%s: %ld checks, %ld failures\n", name, g_checks, g_fail);
    return g_fail == 0 && g_checks > 0 ? 0 : 1;
}
