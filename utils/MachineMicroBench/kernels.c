/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------- kernels.c - What no ONNX model of the benchmark isolates ----===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// The few machine-model numbers that cannot be measured through a compiled
// model (src/Dialect/Mlir/MachineModel.hpp), linked with onnx-mlir's OpenMP
// runtime (libompruntime.a), the one compiled models use. The thread count
// and binding come from the environment (OMP_NUM_THREADS, OMP_PLACES):
// common.py runs it once per thread count.
//
// Output: one line "name, param, ns" per measurement, the median over REPS
// samples of about 2 ms:
//   unit, 0               one simple SIMD instruction: the work unit
//   memcpy_call, F        one memcpy call of F floats (CallGop: the fit at 0)
//   empty_region, T       entering an empty parallel region on T threads
//   memcpy_seq, B         a B-byte copy, one memcpy
//   memcpy_par_C, B       the same copy, one memcpy per C-byte chunk in a
//                         parallel loop, as emitMemcpy does
//
//===----------------------------------------------------------------------===//

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define REPS 21

// From the OpenMP runtime; declared here so that no omp.h is needed.
int omp_get_max_threads(void);

static double now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static int cmp(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// Median ns of one call of fn (est_ns, a guess of it, sizes the samples).
static double median_ns(void (*fn)(void), double est_ns) {
  long calls = est_ns > 1 ? (long)(2e6 / est_ns) : 2000000;
  calls = calls < 1 ? 1 : calls;
  double s[REPS];
  fn(); // Warm up caches and the thread pool.
  for (int r = 0; r < REPS; ++r) {
    double t0 = now_ns();
    for (long c = 0; c < calls; ++c)
      fn();
    s[r] = (now_ns() - t0) / calls;
  }
  qsort(s, REPS, sizeof(double), cmp);
  return s[REPS / 2];
}

// The work unit: 16 independent chains of 128-bit float adds, enough to
// cover the add latency, without memory traffic.
typedef float v4f __attribute__((vector_size(16)));
#define UNIT_ITERS (1L << 20)
static volatile float sink;
static void vadd16(void) {
  v4f c = {1e-7f, 2e-7f, 3e-7f, 4e-7f}, a[16];
  for (int j = 0; j < 16; ++j)
    a[j] = c;
  for (long i = 0; i < UNIT_ITERS; ++i)
    for (int j = 0; j < 16; ++j)
      a[j] += c;
  for (int j = 1; j < 16; ++j)
    a[0] += a[j];
  sink = a[0][0] + a[0][1] + a[0][2] + a[0][3];
}

static char *src, *dst;
static long bytes, chunk;
#define ROWS 4096

// ROWS memcpy calls of `bytes` each: the cost of a call.
static void memcpy_rows(void) {
  for (long r = 0; r < ROWS; ++r)
    memcpy(dst + r * bytes, src + r * bytes, bytes);
  __asm__ volatile("" ::: "memory");
}

// An empty parallel region: the cost of entering one.
static void empty_region(void) {
#pragma omp parallel
  { __asm__ volatile("" ::: "memory"); }
}

// A whole-buffer copy, sequential and in parallel chunks (as emitMemcpy).
static void memcpy_seq(void) {
  memcpy(dst, src, bytes);
  __asm__ volatile("" ::: "memory");
}

static void memcpy_par(void) {
  long n = (bytes + chunk - 1) / chunk;
#pragma omp parallel for schedule(static)
  for (long c = 0; c < n; ++c) {
    long len = bytes - c * chunk < chunk ? bytes - c * chunk : chunk;
    memcpy(dst + c * chunk, src + c * chunk, len);
  }
}

// Print every measurement, as "name, param, ns" lines.
int main(void) {
  long maxBytes = 16L << 20;
  src = malloc(maxBytes);
  dst = malloc(maxBytes);
  memset(src, 1, maxBytes);
  memset(dst, 0, maxBytes);

  // Spin ~100 ms first, so that the core runs at its full clock.
  for (double t0 = now_ns(); now_ns() - t0 < 1e8;)
    vadd16();
  printf("unit, 0, %.5f\n",
      median_ns(vadd16, 1.6 * UNIT_ITERS) / (16.0 * UNIT_ITERS));
  for (long f = 8; f <= 512; f *= 4) { // The call cost: an intercept.
    bytes = f * sizeof(float);
    printf("memcpy_call, %ld, %.5f\n", f,
        median_ns(memcpy_rows, ROWS * (5.0 + 0.05 * f)) / ROWS);
  }

  double fork = median_ns(empty_region, 1000);
  printf("empty_region, %d, %.5f\n", omp_get_max_threads(), fork);
  static const long chunks[] = {64L << 10, 256L << 10, 1L << 20};
  for (bytes = 64L << 10; bytes <= maxBytes; bytes *= 4) {
    printf("memcpy_seq, %ld, %.5f\n", bytes, median_ns(memcpy_seq, bytes / 20));
    for (int k = 0; k < 3; ++k) {
      chunk = chunks[k];
      if (chunk < bytes) // One chunk: no parallel copy.
        printf("memcpy_par_%ld, %ld, %.5f\n", chunk, bytes,
            median_ns(memcpy_par, fork + bytes / 20));
    }
  }
  return 0;
}
