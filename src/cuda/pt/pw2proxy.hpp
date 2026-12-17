#pragma once

// Batched pw2proxy launcher: one autotuned launch over a device array of
// per-level args (n_args == 1 for the windowed root). pw2proxy accumulates into
// proxy_flat, so autotune snapshots/restores the proxy buffer (`proxy_count`
// reals) around each timed run.

#include <cstddef>
#include <string_view>
#include <vector>

#include <cuda/runtime.hpp>
#include <dmk/cuda/pw2proxy_kernelargs.hpp>

namespace dmk::gpu::pt {

// `variant` separates the autotune entry of the single-box windowed root from
// the many-box per-level batch (they share n_order/n_pw/n_charge_dim but want
// different tuned configs).
template <typename Real>
void launch_pw2proxy(std::vector<dmk::gpu::PwToProxyArgs<Real>> &args_h, Real *proxy_flat, std::size_t proxy_count,
                     gpuStream_t stream, std::string_view variant = "");

} // namespace dmk::gpu::pt
