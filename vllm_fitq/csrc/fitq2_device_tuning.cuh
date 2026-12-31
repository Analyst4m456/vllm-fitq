// SPDX-License-Identifier: Apache-2.0
// Shared per-device effective SM-count tuning and query helpers.
#pragma once

namespace vllm_fitq {

// Maximum number of CUDA devices tracked in the lock-free tuning table.
inline constexpr int kFitqMaxDevices = 64;

// Return the effective SM count for CUDA device `dev` (user override if active,
// otherwise cached hardware `cudaDevAttrMultiProcessorCount`).
// Pass `dev < 0` to query the current CUDA device.
// Host-only with zero GPU synchronization; safe during CUDA Graph capture.
int fitq2_get_effective_sm_count(int dev);

// Set (when `sm_count_override > 0`) or reset (when `sm_count_override <= 0`)
// the effective SM count for CUDA device `dev` (`dev < 0` selects the current
// CUDA device). Returns the resulting effective SM count.
// Call before CUDA Graph capture so launch heuristics use a consistent SM budget
// across heterogeneous-SM ranks or custom tuning profiles.
int fitq2_set_device_tuning(int dev, int sm_count_override);

}  // namespace vllm_fitq
