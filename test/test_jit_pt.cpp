#include <doctest/doctest.h>

#include "jit_test_utils.hpp"

#include <gpu/jit/jit_cache.hpp>
#include <gpu/jit/jit_compiler.hpp>
#include <gpu/jit/jit_source_utils.hpp>
#include <gpu/pt/jit_preludes.hpp>
#include <dmk/gpu/direct_kernelargs.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <type_traits>

namespace {
using namespace dmk::gpu;
using namespace dmk::gpu::jit;

// Compile the embedded sources without constructing a tree or querying a device.
// The self-correction source already has offline and launch tests in test_jit_compiler.cpp.
#ifdef DMK_TEST_HIP
const DeviceArchitecture arch{GpuVendor::AMD, "gfx942", 64};
constexpr auto expected = BinaryFormat::AMD_CODE_OBJECT;
#elif defined(DMK_TEST_CUDA)
const DeviceArchitecture arch{GpuVendor::NVIDIA, "sm_80", 32};
constexpr auto expected = BinaryFormat::CUBIN;
#endif

template <typename Real>
void check_pt_kernel(const char *file, const char *name, const std::map<std::string, int> &params,
                     const std::string &prelude = {}) {
    const JitKey key{.name = name, .real = jit_real_name<Real>(), .device_arch = arch, .params = params};
    INFO(key.to_string());
    const auto source = make_stage_source(file, key, prelude, name);
    const auto binary = JitCompiler{}.compile(source, key.name + ".cu", arch);
    INFO(binary.log);
    CHECK_FALSE(binary.image.empty());
    CHECK(binary.format == expected);
}

// A scalar 3D Laplace expansion with an unpruned, padded plane-wave slab.
constexpr int order = 9;
constexpr int n_pw = 15;
constexpr int n_pw2 = n_pw / 2 + 1;
constexpr int live_modes = n_pw * n_pw * n_pw2;
constexpr int slab = (live_modes + 31) / 32 * 32;

// Each of these two sources defines several extern "C" kernels in the same translation unit.
TEST_CASE_TEMPLATE("[JIT] compile pt/shared_state.cu", Real, float, double) {
    check_pt_kernel<Real>("pt/shared_state.cu", "PtAccumulateKernel", {{"BLOCK_SIZE", 256}});
}

TEST_CASE_TEMPLATE("[JIT] compile pt/multiply.cu", Real, float, double) {
    check_pt_kernel<Real>("pt/multiply.cu", "PtMultiplyCd2pMultiLevelKernel", {{"BLOCK_SIZE", 128}});
}

TEST_CASE_TEMPLATE("[JIT] compile pt/charge2proxy.cu", Real, float, double) {
    constexpr int it = 3, jt = 3, kt = 4, ball_r2 = 77;
    check_pt_kernel<Real>("pt/charge2proxy.cu", "PtCharge2ProxyKernel",
                          {{"N_ORDER", order},
                           {"N_CHARGE_DIM", 1},
                           {"CHUNK", 128},
                           {"I_TILE", it},
                           {"J_TILE", jt},
                           {"K_TILE", kt},
                           {"BLOCK_SIZE", 128},
                           {"SRC_UNROLL", 4},
                           {"PROXY_BALL_R2", ball_r2}},
                          pt::c2p_tile_order_prelude(order, it, jt, kt, ball_r2));
}

TEST_CASE_TEMPLATE("[JIT] compile pt/tensorprod_up.cu", Real, float, double) {
    check_pt_kernel<Real>("pt/tensorprod_up.cu", "PtTensorprodUpKernel",
                          {{"N_ORDER", order}, {"BLOCK_SIZE", 256}, {"K_TILE", 2}, {"SMEM_GLOBAL", 0}});
}

TEST_CASE_TEMPLATE("[JIT] compile pt/tensorprod.cu", Real, float, double) {
    check_pt_kernel<Real>("pt/tensorprod.cu", "PtTensorprodKernel",
                          {{"N_ORDER", order},
                           {"N_CHARGE_DIM", 1},
                           {"BLOCK_SIZE", 512},
                           {"TENSOR_Z_TILE", 2},
                           {"TENSOR_I_TILE", 2},
                           {"TENSOR_J_TILE", 4}});
}

TEST_CASE_TEMPLATE("[JIT] compile pt/proxy2pw.cu", Real, float, double) {
    check_pt_kernel<Real>("pt/proxy2pw.cu", "PtProxy2PwMultiLevelKernel",
                          {{"N_ORDER", order},
                           {"N_PW", n_pw},
                           {"N_PW2", n_pw2},
                           {"N_CHARGE_DIM", 1},
                           {"P2PW_MULTIPLY", 1},
                           {"BLOCK_SIZE", 128},
                           {"MIN_BLOCKS", 1},
                           {"SMEM_GLOBAL", 0},
                           {"PROXY2PW_Z_TILE", 4},
                           {"PROXY2PW_I_TILE", 4},
                           {"PROXY2PW_M1_TILE", 2},
                           {"PROXY2PW_M2_TILE", 4}});
}

TEST_CASE_TEMPLATE("[JIT] compile pt/shiftpw.cu", Real, float, double) {
    check_pt_kernel<Real>("pt/shiftpw.cu", "PtShiftPwKernel",
                          {{"N_PW_LIVE", live_modes}, {"N_PW_SLAB", slab}, {"N_CHARGE_DIM", 1}, {"BLOCK_SIZE", 128}});
}

TEST_CASE_TEMPLATE("[JIT] compile pt/pw2proxy.cu", Real, float, double) {
    check_pt_kernel<Real>("pt/pw2proxy.cu", "PtPwToProxyMultiLevelKernel",
                          {{"N_ORDER", order},
                           {"N_PW", n_pw},
                           {"N_PW2", n_pw2},
                           {"N_CHARGE_DIM", 1},
                           {"K2R", 2},
                           {"BLOCK_SIZE", 192},
                           {"MIN_BLOCKS", 1},
                           {"ACC_REG", 1},
                           {"PENCIL_SMEM", 1},
                           {"SMEM_GLOBAL", 0}});
}

TEST_CASE_TEMPLATE("[JIT] compile pt/eval_targets.cu", Real, float, double) {
    check_pt_kernel<Real>("pt/eval_targets.cu", "PtEvalTargetsByBoxKernel",
                          {{"DIM", 3},
                           {"EVAL_LEVEL", 1},
                           {"N_CHARGE_DIM", 1},
                           {"N_ORDER", order},
                           {"SMEM_COEFFS", 1},
                           {"BLOCK_SIZE", 256},
                           {"TARGETS_PER_THREAD", 1},
                           {"J_UNROLL", arch.gpu_vendor == GpuVendor::AMD ? 2 : order}});
}

constexpr char direct_name[] = "PtDirectKernel_laplace_3d";
constexpr int direct_block_size = 128;

template <typename Real>
std::string direct_prelude() {
    // A short polynomial instantiates the production evaluator without the CPU fitting machinery.
    return std::string("#define DMK_DIRECT_KERNEL_NAME ") + direct_name + "\n" +
           pt::emit_coeff_struct<Real>("Coeff0", {1, -0.5, 0.125}) +
           "#define DMK_DIRECT_EVALUATOR LaplacePolyEvaluator3DCuda<Coeff0, 1>\n";
}

std::map<std::string, int> direct_params(int warp_size, bool n3l = false) {
    return {{"WARP_SIZE", warp_size},  {"SRC_TILE", warp_size}, {"BLOCK_SIZE", direct_block_size},
            {"TARGETS_PER_THREAD", 1}, {"BOXES_PER_BLOCK", 1},  {"N3L", n3l},
            {"PERIODIC", 0},           {"PREFILTER", 3},        {"CULL_TILE", warp_size},
            {"EVAL_UNROLL", 4},        {"PREFILTER_STATS", 0},  {"STAGE_SRC", 0}};
}

TEST_CASE_TEMPLATE("[JIT] compile pt/direct.cu", Real, float, double) {
    auto params = direct_params(arch.warp_size);
    const auto compile = [&] { check_pt_kernel<Real>("pt/direct.cu", direct_name, params, direct_prelude<Real>()); };
    SUBCASE("warp-wide culling") { compile(); }
    SUBCASE("Newton's third law") {
        params["N3L"] = 1;
        compile();
    }
    SUBCASE("two cull groups per warp") {
        params["CULL_TILE"] = arch.warp_size / 2;
        params["PREFILTER_STATS"] = 1;
        compile();
    }
}

// A row of adjacent boxes, each holding part of an 8 x 8 x 8 integer lattice.
// The cutoff is shorter than a box width, so only adjacent boxes can interact.
constexpr int n_boxes = 200;
constexpr int per_box = 151;
constexpr int n_points = n_boxes * per_box;
constexpr int list_stride = 3;

template <typename Real>
struct DirectData {
    int work[n_boxes];
    int counts[n_boxes];
    int levels[n_boxes];
    unsigned char ifpwexp[n_boxes];
    int list_count[n_boxes];
    int list[list_stride * n_boxes];
    long xyz_offsets[n_boxes];
    long offsets[n_boxes];
    Real xyz[3 * n_points];
    Real charge[n_points];
    Real potential[n_points];
    Real rsc = 0.25;
    Real cen = -4;
    Real d2max = 53.5;
};

// Sum the directed interactions independently of the GPU's neighbor lists and pair rotation.
template <typename Real>
double direct_reference(const DirectData<Real> &data, int t) {
    const int box = t / per_box;
    const int first = std::max(0, box - 1) * per_box;
    const int end = std::min(n_boxes, box + 2) * per_box;
    double sum = 0;
    for (int s = first; s < end; ++s) {
        double r2 = 0;
        for (int k = 0; k < 3; ++k) {
            const double dx = data.xyz[3 * t + k] - data.xyz[3 * s + k];
            r2 += dx * dx;
        }
        if (r2 > 0 && r2 < data.d2max) {
            const double r = std::sqrt(r2);
            const double x = (r + data.cen) * data.rsc;
            sum += data.charge[s] * (1 - 0.5 * x + 0.125 * x * x) / r;
        }
    }
    return sum;
}

template <typename Real>
void check_direct_launch(bool n3l) {
    // Value initialization zeros the level and expansion flags and the N3L atomic accumulators.
    auto host = std::make_unique<DirectData<Real>>();
    for (int b = 0; b < n_boxes; ++b) {
        host->work[b] = b;
        host->counts[b] = per_box;
        host->offsets[b] = b * per_box;
        host->xyz_offsets[b] = 3 * host->offsets[b];
        for (int neighbor = std::max(0, b - 1); neighbor <= std::min(n_boxes - 1, b + 1); ++neighbor)
            host->list[b * list_stride + host->list_count[b]++] = neighbor;

        // The first 64 targets retain 133 sources in the next box, filling two waves plus a tail.
        for (int i = 0; i < per_box; ++i) {
            const int p = b * per_box + i;
            host->xyz[3 * p] = 8 * b + i % 8;
            host->xyz[3 * p + 1] = (i / 8) % 8;
            host->xyz[3 * p + 2] = i / 64;
            host->charge[p] = 1 + p % 5;
        }
    }

    auto device = jit_test::upload(*host);
    DirectByBoxArgs<Real> args{
        .n_work = n_boxes,
        .nlist1_stride = list_stride,
        .thresh2 = Real{1e-30},
        .direct_work = device->work,
        .target_counts = device->counts,
        .box_levels = device->levels,
        .list1_count = device->list_count,
        .list1_flat = device->list,
        .ifpwexp = device->ifpwexp,
        .src_counts = device->counts,
        .r_target_flat = device->xyz,
        .r_target_offsets = device->xyz_offsets,
        .pot_flat = device->potential,
        .pot_offsets = device->offsets,
        .r_src_flat = device->xyz,
        .r_src_offsets = device->xyz_offsets,
        .charge_flat = device->charge,
        .charge_offsets = device->offsets,
        .direct_rsc = &device->rsc,
        .direct_cen = &device->cen,
        .direct_d2max = &device->d2max,
    };

    JitCache cache;
    const int warp_size = cache.device_arch().warp_size;
    const JitKey key{.name = direct_name,
                     .real = jit_real_name<Real>(),
                     .device_arch = cache.device_arch(),
                     .params = direct_params(warp_size, n3l)};
    INFO(key.to_string());
    const auto kernel = cache.get_kernel_from_source(
        key, [&] { return make_stage_source("pt/direct.cu", key, direct_prelude<Real>(), direct_name); });

    // One (x,y,z,q) per lane and one bounding box per warp. N3L duplicates its batch for rotation.
    auto shared_bytes = (4 * direct_block_size + 6 * (direct_block_size / warp_size)) * sizeof(Real);
    if (n3l)
        shared_bytes += direct_block_size * (8 * sizeof(Real) + sizeof(long));
    kernel->launch(dim3(n_boxes), dim3(direct_block_size), shared_bytes, nullptr, args);
    REQUIRE(gpuDeviceSynchronize() == gpuSuccess);
    REQUIRE(gpuMemcpy(host->potential, device->potential, sizeof(host->potential), gpuMemcpyDeviceToHost) ==
            gpuSuccess);

    constexpr double tol = std::is_same_v<Real, float> ? 1e-5 : 1e-12;
    double max_rel_error = 0;
    int worst_target = 0;
    double worst_reference = 0;
    for (int t = 0; t < n_points; ++t) {
        // Positive charges and polynomial values give every target a positive reference.
        const double reference = direct_reference(*host, t);
        const double rel_error = std::abs((host->potential[t] - reference) / reference);
        if (!std::isfinite(rel_error))
            FAIL("Non-finite relative error at target ", t, ", expected ", reference, ", got ", host->potential[t]);
        if (rel_error >= max_rel_error) {
            max_rel_error = rel_error;
            worst_target = t;
            worst_reference = reference;
        }
    }
    INFO("Target ", worst_target, ", expected ", worst_reference, ", got ", host->potential[worst_target]);
    REQUIRE(max_rel_error <= tol);
}

TEST_CASE_TEMPLATE("[JIT] launch pt/direct.cu on 200 boxes" * doctest::skip(jit_test::no_device()), Real, float,
                   double) {
    SUBCASE("warp-wide culling") { check_direct_launch<Real>(false); }
    SUBCASE("Newton's third law") { check_direct_launch<Real>(true); }
}
} // namespace
