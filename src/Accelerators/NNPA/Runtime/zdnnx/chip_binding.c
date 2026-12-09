/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------------- chip_binding.c -----------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Binding of the threads of zdnnx parallel regions to chips, one zAIU each.
//
//===----------------------------------------------------------------------===//

#ifdef ZDNNX_WITH_OMP

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE // sched_setaffinity, sched_getcpu
#endif

#include <omp.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#endif

#include "chip_binding.h"

#ifdef __linux__
#define ZDNNX_MAX_CHIPS 64
static pthread_once_t zdnnx_chips_once = PTHREAD_ONCE_INIT;
static int zdnnx_num_chips = 0; // 0 when binding is off.
static cpu_set_t zdnnx_chip_cpus[ZDNNX_MAX_CHIPS];
static int8_t zdnnx_cpu_chip[CPU_SETSIZE];
static __thread int zdnnx_bound_chip = -1;

// Read a sysfs CPU list such as "14-23,102-105".
static bool read_cpu_list(const char *path, cpu_set_t *set) {
  FILE *f = fopen(path, "r");
  if (!f)
    return false;
  CPU_ZERO(set);
  int lo, hi, n = 0;
  while (fscanf(f, "%d", &lo) == 1) {
    char sep = '\n';
    hi = lo;
    if (fscanf(f, "%c", &sep) == 1 && sep == '-') {
      if (fscanf(f, "%d", &hi) != 1)
        break;
      if (fscanf(f, "%c", &sep) != 1)
        sep = '\n';
    }
    for (int cpu = lo; cpu <= hi && cpu < CPU_SETSIZE; ++cpu, ++n)
      CPU_SET(cpu, set);
    if (sep != ',')
      break;
  }
  fclose(f);
  return n > 0;
}

static bool read_package_cpu_list(int cpu, cpu_set_t *set) {
  const char *files[] = {"package_cpus_list", "core_siblings_list"};
  char path[96];
  for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); ++i) {
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/%s",
        cpu, files[i]);
    if (read_cpu_list(path, set))
      return true;
  }
  return false;
}

// Find the chips that zAIU threads are bound to, from the CPUs that the
// calling thread may run on. A chip is a package in sysfs: package_cpus_list
// (Linux 5.3 and later) or core_siblings_list (older kernels, e.g. RHEL 8).
// Without hardware topology (e.g. some z/VM and KVM guests, or topology=off on
// older kernels), s390 Linux puts each CPU in its own package; binding is then
// off, as it is when all CPUs are in one package.
static void zdnnx_init_chips() {
  const char *user_bind[] = {
      "OMP_PLACES", "OMP_PROC_BIND", "GOMP_CPU_AFFINITY", "KMP_AFFINITY"};
  for (size_t i = 0; i < sizeof(user_bind) / sizeof(user_bind[0]); ++i)
    if (getenv(user_bind[i]))
      return;
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
    return;
  memset(zdnnx_cpu_chip, -1, sizeof(zdnnx_cpu_chip));
  int n = 0, max_package_cpus = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &allowed) || zdnnx_cpu_chip[cpu] >= 0)
      continue;
    cpu_set_t package;
    if (!read_package_cpu_list(cpu, &package))
      return;
    if (n == ZDNNX_MAX_CHIPS || !CPU_ISSET(cpu, &package))
      return;
    if (CPU_COUNT(&package) > max_package_cpus)
      max_package_cpus = CPU_COUNT(&package);
    CPU_AND(&zdnnx_chip_cpus[n], &package, &allowed);
    for (int c = cpu; c < CPU_SETSIZE; ++c)
      if (CPU_ISSET(c, &zdnnx_chip_cpus[n]))
        zdnnx_cpu_chip[c] = n;
    ++n;
  }
  zdnnx_num_chips = (n >= 2 && max_package_cpus >= 2) ? n : 0;
#ifdef ZDNNX_DEBUG
  printf("[zdnnx] binding zAIU threads to %d chips\n", zdnnx_num_chips);
#endif
}
#endif

int zdnnx_get_master_chip() {
#ifdef __linux__
  pthread_once(&zdnnx_chips_once, zdnnx_init_chips);
  if (zdnnx_num_chips) {
    int cpu = sched_getcpu();
    if (cpu >= 0 && cpu < CPU_SETSIZE && zdnnx_cpu_chip[cpu] >= 0)
      return zdnnx_cpu_chip[cpu];
  }
#endif
  return 0;
}

void zdnnx_bind_zaiu_thread(int master_chip) {
#ifdef __linux__
  int tid = omp_get_thread_num();
  if (!zdnnx_num_chips || tid == 0)
    return;
  int chip = (master_chip + tid) % zdnnx_num_chips;
  if (chip == zdnnx_bound_chip)
    return;
  if (sched_setaffinity(0, sizeof(cpu_set_t), &zdnnx_chip_cpus[chip]) == 0)
    zdnnx_bound_chip = chip;
#ifdef ZDNNX_DEBUG
  else
    printf("[zdnnx] sched_setaffinity failed: %s\n", strerror(errno));
#endif
#endif
}

#endif // ZDNNX_WITH_OMP
