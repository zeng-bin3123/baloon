// device_launch.cuh - host-callable launcher declarations for CUDA kernels in device.cu.
// Separating the declaration lets test files and other translation units call
// launch_poison_kernel without redeclaring the __global__ kernel signature themselves.
#pragma once

#include <cstddef>

// Fills n bytes at device pointer ptr with 0xDE (uninitialised-memory sentinel).
// Wraps the __global__ poison_kernel defined in device.cu.
void launch_poison_kernel(char* ptr, size_t n);
