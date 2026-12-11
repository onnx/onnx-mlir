/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------------- chip_binding.h -----------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Binding of the threads of zdnnx parallel regions to chips, one zAIU each.
//
//===----------------------------------------------------------------------===//

#ifndef ZDNNX_CHIP_BINDING_H
#define ZDNNX_CHIP_BINDING_H

#ifdef ZDNNX_WITH_OMP

// Each chip has one zAIU, used by the CPUs of that chip. Unless the user binds
// OpenMP threads, zdnnx binds the thread with team index t > 0 of each of its
// regions to the chip t places after the chip of the master. The master
// stays unbound, as it is the caller's thread. Binding through libomp
// (OMP_PROC_BIND) would also do, but then a region whose team size differs
// from the previous one costs about 10 us more. OMP_PROC_BIND=false turns
// the binding off.

// Chip of the calling thread, to pass to zdnnx_bind_zaiu_thread in the
// region that this thread starts.
int zdnnx_get_master_chip();

// Called by every thread of a zdnnx region before it uses its zAIU.
void zdnnx_bind_zaiu_thread(int master_chip);

#endif // ZDNNX_WITH_OMP

#endif // ZDNNX_CHIP_BINDING_H
