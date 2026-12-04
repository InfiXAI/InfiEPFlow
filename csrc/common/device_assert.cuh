// Device-side assertion, free of host/Torch dependencies.
//
// Kernel headers include this directly so a `__device__` invariant does not
// drag <torch/extension.h> into every translation unit that uses it.
#pragma once

#include <cstdio>

// Printing before the trap keeps the failing condition visible; a bare trap
// only surfaces as a generic launch failure with no location.
#define INFIEPFLOW_DEVICE_ASSERT(condition)                                \
  do {                                                                  \
    if (!(condition)) {                                                 \
      printf("infiepflow device assertion failed: %s:%d, condition: %s\n", \
             __FILE__, __LINE__, #condition);                           \
      asm volatile("trap;");                                            \
    }                                                                   \
  } while (0)
