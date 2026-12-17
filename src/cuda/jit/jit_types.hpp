#pragma once

#include <map>
#include <string>
#include <vector>

namespace dmk::gpu::jit {

enum class GpuVendor {
    NVIDIA,
    AMD
};

enum class GpuBackend {
    CUDA,
    HIP
};

enum class JitBackend {
    NVRTC,
    HIPRTC
};

struct DeviceArchitecture {
    GpuVendor gpu_vendor; // cuda or hip
    std::string target; // e.g. sm_120 on cuda, gfx942 on rocm
    int warp_size;
    int multiprocessor_count = 0; // NVIDIA SMs or AMD CUs. Unknown for offline targets.
};

struct JitKey {
    std::string name;
    std::string real;
    DeviceArchitecture device_arch;

    // compile time params
    std::map<std::string, int> params;

    std::map<std::string, std::string> tags; // to resolve templates
    std::string to_string() const;
};

enum class BinaryFormat {
    CUBIN,
    PTX,
    AMD_CODE_OBJECT
};

struct CompiledBinary {
    std::vector<char> image;
    std::string lowered_name;
    BinaryFormat format;
    std::string log;
};

} // namespace dmk::gpu::jit
