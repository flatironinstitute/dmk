#pragma once

#include "jit_compiler.hpp"
#include "jit_kernel.hpp"
#include "jit_types.hpp"
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace dmk::cuda::jit {

DeviceArchitecture query_device_architecture();

class JitCache {
  public:
    JitCache();

    std::shared_ptr<JitKernel> get_kernel_from_source(const JitKey &key, const std::string &source,
                                                      const std::string &name_expression = {});

    /// Lazy variant: `source_fn` is invoked only on a cache miss, so callers can
    /// keep source assembly off the hot (cache-hit) launch path.
    std::shared_ptr<JitKernel> get_kernel_from_source(const JitKey &key, const std::function<std::string()> &source_fn,
                                                      const std::string &name_expression = {});
    const DeviceArchitecture &device_arch() const { return device_arch_; }

    private:
    std::mutex mutex_;
    std::unordered_map<std::string, std::shared_ptr<JitKernel>> cache_;
    JitCompiler compiler_;

    const DeviceArchitecture device_arch_;
};

} // namespace dmk::cuda::jit
