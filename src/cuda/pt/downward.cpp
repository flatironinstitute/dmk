#include <dmk/cuda/pt/passes.hpp>

#include "../jit/jit_cache.hpp"
#include "../jit/jit_kernel.hpp"
#include "../jit/jit_source_utils.hpp"
#include "launchers.hpp"
#include "pw2proxy.hpp"
#include "tensorprod.hpp"

#include <dmk.h>
#include <dmk/cuda/helpers.hpp>
#include <dmk/cuda/pw2proxy_kernelargs.hpp>
#include <dmk/cuda/shift_pw_kernelargs.hpp>
#include <dmk/cuda/tensorprod_kernelargs.hpp>

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dmk::cuda::pt {
namespace {

using jit::jit_real_name;
using jit::JitCache;
using jit::JitKey;

// Batched neighbor plane-wave translation (one launch, all levels).
// Assigns into each box's pw_in_pool slab, so it is idempotent (no snapshot).
template <typename Real>
void launch_shift_pw(std::vector<dmk::cuda::ShiftPwArgs<Real>> &args_h, int n_pw_live, int pw_slab, int n_charge_dim,
                     cudaStream_t stream) {
    int n_groups = 0;
    for (const auto &a : args_h)
        n_groups += a.n_groups_at_level;
    if (n_groups == 0)
        return;

    static JitCache cache;
    // Never destroyed: a static DeviceBuffer's destructor would free device memory from a
    // static destructor, by which point the CUDA context may already be gone.
    static auto &d_args = *new cuda_helpers::DeviceBuffer<dmk::cuda::ShiftPwArgs<Real>>();
    d_args.upload_async_grow(args_h.data(), args_h.size(), stream);
    const int n_args = static_cast<int>(args_h.size());

    auto launch_one = [&](const TuningParams &p, cudaStream_t st, bool compile_only) {
        JitKey key;
        key.name = "PtShiftPwKernel";
        key.real = jit_real_name<Real>();
        key.sm_major = cache.sm_major();
        key.sm_minor = cache.sm_minor();
        key.params = {{"N_PW_LIVE", n_pw_live},
                      {"N_PW_SLAB", pw_slab},
                      {"N_CHARGE_DIM", n_charge_dim},
                      {"BLOCK_SIZE", p.at("BLOCK_SIZE")}};
        auto kernel =
            cache.get_kernel_from_source(key, [&] { return make_stage_source("pt/shiftpw.cu", key, "", "PtShiftPw"); });
        const dmk::cuda::ShiftPwArgs<Real> *dev_args = d_args.data();
        int n = n_args;
        if (compile_only)
            return;
        const int n_windows = (n_pw_live + p.at("BLOCK_SIZE") - 1) / p.at("BLOCK_SIZE");
        kernel->launch(dim3(n_groups, n_windows, 1), dim3(p.at("BLOCK_SIZE"), 1, 1), 0, st, dev_args, n);
    };

    std::ostringstream tune_key;
    tune_key << "PtShiftPw|real=" << jit_real_name<Real>() << "|n_live=" << n_pw_live << "|slab=" << pw_slab
             << "|n_charge_dim=" << n_charge_dim << "|waves=" << waves_octave(n_groups);
    tune_key << "|src=" << jit::jit_source_hash("pt/shiftpw.cu");
    const std::string tk = tune_key.str();

    if (auto cfg = autotune_cached(tk)) {
        launch_one(*cfg, stream, false);
        return;
    }

    const cudaDeviceProp &prop = device_prop();
    const std::vector<TuningParameter> space{{"BLOCK_SIZE", {64, 128, 256, 512, 768}}};
    const TuningParams defaults{{"BLOCK_SIZE", 128}};
    const auto constraint = [&](const TuningParams &p) {
        const int bs = p.at("BLOCK_SIZE");
        return bs > 0 && bs <= prop.maxThreadsPerBlock && bs % 32 == 0;
    };

    autotuned_launch<Real>(tk, "PtShiftPwKernel", space, defaults, constraint, launch_one,
                           /*snapshot_base=*/static_cast<Real *>(nullptr), 0, stream, {});
}

} // namespace

template <typename Real, int DIM>
void downward(State<Real, DIM> &s, cudaStream_t stream) {
    if constexpr (DIM != 3) {
        throw std::runtime_error("pt::downward: long-range pipeline is 3D-only");
    } else {
        auto &f = s.fourier;
        auto &w = s.worklists;
        auto &sc = s.scratch;

        // ---- per-level shift_pw (-> pw_in_pool) + pw2proxy (-> proxy_downward) ----
        std::vector<dmk::cuda::ShiftPwArgs<Real>> shift_h;
        std::vector<dmk::cuda::PwToProxyArgs<Real>> pw2p_h;
        for (int L = 0; L < s.n_levels; ++L) {
            const int n_box = w.pw_eval_box_count_h[L];
            if (n_box == 0)
                continue;
            const int box_off = w.pw_eval_box_offset_h[L];
            Real *level_pw_in = sc.d_pw_in_pool.data() + w.pw_in_pool_base_h[L] * sc.pw_in_stride_reals;

            dmk::cuda::ShiftPwArgs<Real> sa;
            sa.n_groups_at_level = w.shift_group_base_h[L + 1] - w.shift_group_base_h[L];
            sa.pw_in_stride = sc.pw_in_stride_reals;
            sa.halo = w.d_shift_halo.data() + w.shift_group_base_h[L];
            sa.mode_axes = f.d_mode_axes.data();
            sa.phase = f.slab(L).phase;
            sa.pw_out_flat = sc.d_pw_out_proxy_down.data();
            sa.pw_in_pool = level_pw_in;
            shift_h.push_back(sa);

            dmk::cuda::PwToProxyArgs<Real> pa;
            pa.n_boxes_at_level = n_box;
            pa.n_order = f.n_order;
            pa.n_pw = f.n_pw;
            pa.n_pw2 = f.n_pw2;
            pa.n_charge_dim = f.n_charge_dim;
            pa.pw_in_stride = sc.pw_in_stride_reals;
            pa.box_ids = w.d_pw_eval_box_flat.data() + box_off;
            pa.pw_in_pool = level_pw_in;
            pa.pw2poly = f.slab(L).pw2poly;
            pa.pencil_slots = f.d_pencil_slots.data();
            pa.pw_slab = f.pw_slab;
            pa.proxy_flat = sc.d_proxy_coeffs_downward.data();
            pa.proxy_offsets = sc.d_proxy_offsets_downward.data();
            // Runs ahead of every p2c tensorprod below, so it is each box's first writer.
            // Level 0 is box 0, already written by the windowed root.
            pa.assign = (L == 0) ? 0 : 1;
            pw2p_h.push_back(pa);
        }

        launch_shift_pw<Real>(shift_h, f.n_pw_live, f.pw_slab, f.n_charge_dim, stream);

        // The downward proxies overwrite the outgoing PW field, so the windowed root's field becomes
        // box 0's proxies only once shift_pw has read it.
        {
            const bool split_up_down = f.n_tables_up != f.n_charge_dim;
            std::vector<dmk::cuda::PwToProxyArgs<Real>> root_pp(1);
            auto &pp = root_pp[0];
            pp.n_boxes_at_level = 1;
            pp.n_order = f.n_order;
            pp.n_pw = f.n_pw_win;
            pp.n_pw2 = f.n_pw2_win;
            pp.n_charge_dim = f.n_charge_dim;
            pp.pw_in_stride = 0;
            pp.pw_slab = f.n_pw_modes_win;
            pp.box_ids = sc.d_box0_id.data();
            pp.pw_in_pool = split_up_down ? sc.d_window_pw_form_out.data() : sc.d_window_pw_form_in.data();
            pp.pw2poly = f.d_window_pw2poly.data();
            pp.proxy_flat = sc.d_proxy_coeffs_downward.data();
            pp.proxy_offsets = sc.d_proxy_offsets_downward.data();
            // First writer of box 0 in the downward buffer.
            pp.assign = 1;
            launch_pw2proxy<Real>(root_pp, sc.d_proxy_coeffs_downward.data(), sc.d_proxy_coeffs_downward.size(), stream,
                                  "root");
        }
        launch_pw2proxy<Real>(pw2p_h, sc.d_proxy_coeffs_downward.data(), sc.d_proxy_coeffs_downward.size(), stream);

        // ---- per-level downward tensorprod (parent->child, p2c, non-atomic add) ----
        int tune_level = -1;
        for (int L = 0; L < s.n_levels; ++L)
            if (w.tp_count_h[L] && (tune_level < 0 || w.tp_count_h[L] > w.tp_count_h[tune_level]))
                tune_level = L;

        for (int L = 0; L < s.n_levels; ++L) {
            const int n_pairs = w.tp_count_h[L];
            if (n_pairs == 0)
                continue;
            const int off = w.tp_offset_h[L];
            dmk::cuda::TensorprodArgs<Real> ta;
            ta.n_pairs = n_pairs;
            ta.n_order = f.n_order;
            ta.n_charge_dim = f.n_charge_dim;
            ta.src_boxes = w.d_tp_parents.data() + off;
            ta.dst_boxes = w.d_tp_children.data() + off;
            ta.child_octants = w.d_tp_octants.data() + off;
            ta.assign_dst = w.d_tp_assign_dst.data() + off;
            ta.proxy_flat = sc.d_proxy_coeffs_downward.data();
            ta.proxy_offsets = sc.d_proxy_offsets_downward.data();
            ta.umat_flat = f.d_p2c.data();
            launch_tensorprod<Real>(ta, sc.d_proxy_coeffs_downward.size(), stream, L == tune_level,
                                    w.tp_count_h[tune_level]);
        }
    }
}

template void downward<float, 2>(State<float, 2> &, cudaStream_t);
template void downward<float, 3>(State<float, 3> &, cudaStream_t);
template void downward<double, 2>(State<double, 2> &, cudaStream_t);
template void downward<double, 3>(State<double, 3> &, cudaStream_t);

} // namespace dmk::cuda::pt
