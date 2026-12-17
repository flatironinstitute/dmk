// V2 point-tree near-field (direct) device kernel. The launcher prepends a
// prelude defining Real, the DMK_DIRECT_KERNEL_NAME symbol, the baked-literal
// coefficient struct(s), the DMK_DIRECT_EVALUATOR typedef, and the SRC_TILE /
// BLOCK_SIZE / WARP_SIZE / TARGETS_PER_THREAD constants. Coefficients are compile-time
// literals folded straight into the FMAs (no runtime coeff buffer, no AOT).
//
// Scalar potential kernels (Laplace, Sqrt-Laplace; 2D + 3D), Laplace-dipole
// (3D; 3-vector charge, scalar/gradient output) and Stokeslet / Stresslet
// velocity kernels (3D; two coeff packs diag+offdiag, Stresslet reads
// per-source normals).

#include <dmk/cuda/direct_kernelargs.hpp>
#include <dmk/cuda/poly_evaluators_device.hpp>

template <int EVAL_LEVEL, int I, typename C0, typename... Rest, typename F>
__device__ __forceinline__ void bind_yukawa_level(int idx, Real thresh2, Real d2max, Real rsc, Real cen, F &&f) {
    using Eval = YukawaPolyEvaluator3DCuda<C0, EVAL_LEVEL>;
    if constexpr (sizeof...(Rest) == 0) {
        f(Eval{thresh2, d2max, rsc, cen});
    } else if (idx == I) {
        f(Eval{thresh2, d2max, rsc, cen});
    } else {
        bind_yukawa_level<EVAL_LEVEL, I + 1, Rest...>(idx, thresh2, d2max, rsc, cen, (F &&)f);
    }
}

// Carries CHECK_MIN into the eval nest, whose lambda is generic: a second `auto` parameter
// instantiates the body once per value, at the cost of duplicating its SASS.
template <bool B>
struct BoolTag {
    static constexpr bool value = B;
};

// Hands `f` the evaluator for a source box's level. Coefficients live in the evaluator
// type, so binding here keeps the level selection out of the per-pair inner loop.
template <typename Eval>
struct LevelBinder {
    template <typename F>
    __device__ __forceinline__ static void bind(int, bool check_min, Real thresh2, Real d2max, Real rsc, Real cen,
                                               F &&f) {
        if (check_min)
            f(Eval{thresh2, d2max, rsc, cen}, BoolTag<true>{});
        else
            f(Eval{thresh2, d2max, rsc, cen}, BoolTag<false>{});
    }

    template <typename F>
    __device__ __forceinline__ static void bind_plain(int, Real thresh2, Real d2max, Real rsc, Real cen, F &&f) {
        f(Eval{thresh2, d2max, rsc, cen});
    }
};

template <int EVAL_LEVEL, int LEVEL0, typename C0, typename... Rest>
struct LevelBinder<YukawaLevelsCuda<EVAL_LEVEL, LEVEL0, C0, Rest...>> {
    template <typename F>
    __device__ __forceinline__ static void bind(int level, bool check_min, Real thresh2, Real d2max, Real rsc, Real cen,
                                               F &&f) {
        if (check_min)
            bind_yukawa_level<EVAL_LEVEL, 0, C0, Rest...>(
                level - LEVEL0, thresh2, d2max, rsc, cen,
                [&](const auto &evaluator) { f(evaluator, BoolTag<true>{}); });
        else
            bind_yukawa_level<EVAL_LEVEL, 0, C0, Rest...>(
                level - LEVEL0, thresh2, d2max, rsc, cen,
                [&](const auto &evaluator) { f(evaluator, BoolTag<false>{}); });
    }

    template <typename F>
    __device__ __forceinline__ static void bind_plain(int level, Real thresh2, Real d2max, Real rsc, Real cen, F &&f) {
        bind_yukawa_level<EVAL_LEVEL, 0, C0, Rest...>(level - LEVEL0, thresh2, d2max, rsc, cen, (F &&)f);
    }
};

// Source pre-filtering (PREFILTER != 0).
//
// A warp evaluates one broadcast source against its targets in lockstep, so it pays a
// full Horner whenever *any* lane is in range. The useful question is therefore per
// target tile, not per pair: take the tight AABB of a CULL_TILE group of lanes'
// targets, measure each source's squared distance to that box, and drop the sources no
// lane in the group can reach. A ballot and population count compact the survivors into
// shared memory so the accumulate loop stays dense and unrolled. The evaluator's own
// R2 < d2max mask remains the exact arbiter; this only removes work.
__device__ __forceinline__ Real cull_min(Real a, Real b) { return a < b ? a : b; }
__device__ __forceinline__ Real cull_max(Real a, Real b) { return a > b ? a : b; }

// Inflating the cutoff keeps the surviving set a superset of what the evaluator would
// accept even if nvrtc contracts the two R2 expressions differently, which is what
// lets PREFILTER output stay bit-identical to PREFILTER=0. A pair dropped at the
// boundary contributes below tolerance by construction, so this can go to zero.
constexpr Real kCullSlack = Real{1e-5};

// Stands in for +/-infinity when a lane holds no target: large enough to fail any
// cutoff, small enough that its square stays finite in fp32.
constexpr Real kCullFar = Real{1e18};

static_assert(WARP_SIZE == 32 || WARP_SIZE == 64);
// HIP's synchronized intrinsics take 64-bit masks even on wave32 devices.
#ifdef __AMDGCN__
using WarpMask = unsigned long long;
__device__ __forceinline__ int warp_popcount(WarpMask mask) { return __popcll(mask); }
#else
using WarpMask = unsigned;
__device__ __forceinline__ int warp_popcount(WarpMask mask) { return __popc(mask); }
#endif
constexpr WarpMask kFullWarp = ~WarpMask{0} >> (8 * sizeof(WarpMask) - WARP_SIZE);

// 16-byte load unit for the compacted source buffer, so a whole source arrives in one
// LDS.128 instead of SPATIAL_DIM + KERNEL_INPUT_DIM separate scalar loads.
struct alignas(16) CullVec {
    Real v[16 / sizeof(Real)];
};

// Newton's third law (N3L != 0). A pair of owned boxes is evaluated once, by the
// lower-numbered box, which also adds each pair's reaction onto the other box's sources.
// Summing a broadcast source's reaction across the warp costs about as much as evaluating
// the pair twice, so instead each lane carries a different source: a warp stages its cull
// survivors from every such box, one per lane. Lane l pairs its target with source
// (l + k) % WARP_SIZE at step k, handing that source's running reaction one lane down per step.
// Only for single-charge, normal-free kernels, whose reaction is the pair's own output
// with the gradient negated.
//
// The rotation, and pairing a warp's targets with a warp of nearby sources, follow
// OpenMM's GPU nonbonded kernel: P. Eastman and V. S. Pande, "Efficient nonbonded
// interactions for molecular dynamics on a graphics processing unit", J. Comput. Chem.
// 31(6):1268-1272 (2010), doi:10.1002/jcc.21413.

// Adds one lane's output; a single 16-byte RED where the hardware has one.
template <int N>
__device__ __forceinline__ void n3l_add(Real *dst, const Real (&v)[N]) {
#if __CUDA_ARCH__ >= 900
    if constexpr (sizeof(Real) == 4 && N == 4) {
        atomicAdd(reinterpret_cast<float4 *>(dst), make_float4(v[0], v[1], v[2], v[3]));
        return;
    }
#endif
#pragma unroll
    for (int k = 0; k < N; ++k)
        atomicAdd(dst + k, v[k]);
}

// Duplicate the padded batch at offset WARP_SIZE so step k reads slot lane + k.
// After a full rotation each lane holds the total reaction on the source in its own slot.
template <int VPS_PAD, typename E>
__device__ __forceinline__ void n3l_batch(const E &evaluator, Real *stg, const long *stg_out, int n,
                                          const Real (&xt)[E::SPATIAL_DIM], Real qt, Real (&vt)[E::KERNEL_OUTPUT_DIM],
                                          Real *pot) {
    constexpr int SD = E::SPATIAL_DIM;
    constexpr int KOD = E::KERNEL_OUTPUT_DIM;
    constexpr int VEC_N = 16 / sizeof(Real);
    const int lane = threadIdx.x % WARP_SIZE;

    alignas(16) Real d[VPS_PAD];
    if (lane < n) {
#pragma unroll
        for (int v = 0; v < VPS_PAD / VEC_N; ++v)
            *reinterpret_cast<CullVec *>(&d[v * VEC_N]) =
                *reinterpret_cast<const CullVec *>(stg + lane * VPS_PAD + v * VEC_N);
    } else {
        // Opposite to an idle lane's target, so the two never meet.
#pragma unroll
        for (int k = 0; k < VPS_PAD; ++k)
            d[k] = k < SD ? -kCullFar : Real{0};
    }
    const long out = lane < n ? stg_out[lane] : -1;
#pragma unroll
    for (int v = 0; v < VPS_PAD / VEC_N; ++v) {
        *reinterpret_cast<CullVec *>(stg + lane * VPS_PAD + v * VEC_N) =
            *reinterpret_cast<const CullVec *>(&d[v * VEC_N]);
        *reinterpret_cast<CullVec *>(stg + (lane + WARP_SIZE) * VPS_PAD + v * VEC_N) =
            *reinterpret_cast<const CullVec *>(&d[v * VEC_N]);
    }
    __syncwarp();

    Real j[KOD] = {};
    const int next = (lane + 1) % WARP_SIZE;
#pragma unroll EVAL_UNROLL
    for (int k = 0; k < WARP_SIZE; ++k) {
        alignas(16) Real s[VPS_PAD];
#pragma unroll
        for (int v = 0; v < VPS_PAD / VEC_N; ++v)
            *reinterpret_cast<CullVec *>(&s[v * VEC_N]) =
                *reinterpret_cast<const CullVec *>(stg + (lane + k) * VPS_PAD + v * VEC_N);
        Real dX[SD];
#pragma unroll
        for (int i = 0; i < SD; ++i)
            dX[i] = xt[i] - s[i];
        Real U[1][KOD];
        if (evaluator.template operator()<false>(U, dX)) {
#pragma unroll
            for (int c = 0; c < KOD; ++c)
                vt[c] += U[0][c] * s[SD];
            j[0] += U[0][0] * qt;
#pragma unroll
            for (int c = 1; c < KOD; ++c)
                j[c] -= U[0][c] * qt;
        }
#pragma unroll
        for (int c = 0; c < KOD; ++c)
            j[c] = __shfl_sync(kFullWarp, j[c], next);
    }
    if (out >= 0) {
#pragma unroll
        for (int c = 0; c < KOD; ++c)
            j[c] *= E::scale_factor;
        n3l_add(pot + out, j);
    }
    __syncwarp();
}

template <typename Eval, int TILE, int TARGETS, int PREFILTER, int CULL_TILE>
__device__ __forceinline__ void DirectByBoxBody(dmk::gpu::DirectByBoxArgs<Real> a) {
    static_assert(TARGETS > 0, "TARGETS_PER_THREAD must be positive");
    static_assert(TARGETS <= 4, "TARGETS_PER_THREAD must be at most 4");
    static_assert(BLOCK_SIZE % (WARP_SIZE * BOXES_PER_BLOCK) == 0, "Each box needs whole warps");
    static_assert(CULL_TILE > 0 && WARP_SIZE % CULL_TILE == 0,
                  "CULL_TILE must be a power-of-two divisor of the warp size");

    // Cull groups per warp. NSG == 1 is the warp-wide tile.
    constexpr int NSG = WARP_SIZE / CULL_TILE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int cull_group = lane / CULL_TILE;
    const WarpMask lanes_before = (WarpMask{1} << lane) - 1;

    constexpr int SPATIAL_DIM = Eval::SPATIAL_DIM;
    constexpr int KERNEL_INPUT_DIM = Eval::KERNEL_INPUT_DIM;
    constexpr int KERNEL_OUTPUT_DIM = Eval::KERNEL_OUTPUT_DIM;
    constexpr int NORMAL_DIM = Eval::NORMAL_DIM;
    constexpr Real scale_factor = Eval::scale_factor;

    constexpr int VPS = SPATIAL_DIM + KERNEL_INPUT_DIM + NORMAL_DIM;
    // Compacted sources are padded to a 16-byte multiple so one aligned vector load fetches a
    // whole source: for 3D scalar kernels VPS is already exactly 4 floats (x,y,z,q), turning
    // four scalar LDS in the innermost loop into a single LDS.128.
    constexpr int VEC_N = 16 / sizeof(Real);
    constexpr int VPS_PAD = ((VPS + VEC_N - 1) / VEC_N) * VEC_N;

    static_assert(!N3L || (PREFILTER == 3 && NSG == 1 && TARGETS == 1 && STAGE_SRC == 0 && !PERIODIC &&
                           KERNEL_INPUT_DIM == 1 && NORMAL_DIM == 0),
                  "N3L needs the warp-wide data-compacting cull, one unstaged, non-periodic target per lane, "
                  "and a single-charge kernel");

    extern __shared__ __align__(16) unsigned char smem_raw[];
    Real *smem = reinterpret_cast<Real *>(smem_raw);

    // The compacted survivor buffer is carved first so it structurally inherits smem_raw's
    // 16-byte alignment, which is what makes the vector load above legal -- ptxas cannot
    // prove alignment of a dynamically offset pointer.
    Real *s_cull_dat = nullptr;
    int *s_cull_idx = nullptr;
    [[maybe_unused]] Real *n3l_dat = nullptr;
    [[maybe_unused]] long *n3l_out = nullptr;
    if constexpr (PREFILTER == 3) {
        s_cull_dat = smem;
        smem += blockDim.x * NSG * VPS_PAD;
        if constexpr (N3L) {
            n3l_dat = smem + warp * 2 * WARP_SIZE * VPS_PAD;
            smem += blockDim.x * 2 * VPS_PAD;
            n3l_out = reinterpret_cast<long *>(smem) + warp * WARP_SIZE;
            smem += blockDim.x * sizeof(long) / sizeof(Real);
        }
    } else if constexpr (PREFILTER != 0) {
        s_cull_idx = reinterpret_cast<int *>(smem);
        smem += (blockDim.x * NSG * sizeof(int) + sizeof(Real) - 1) / sizeof(Real);
    }

    // With data compaction each source is read once per warp per chunk, not once per target,
    // so the staging tile no longer amortises anything a warp reads twice -- it only shares
    // across the block's warps, which L1 does as well. Skipping it retires both
    // __syncthreads() (the top warp stall) and frees the shared that caps occupancy. The
    // other PREFILTER modes do re-read a source per target, so they always stage.
    constexpr bool STAGE = (PREFILTER != 3) || (STAGE_SRC != 0);

    Real *s_r_src = nullptr;
    Real *s_charge = nullptr;
    Real *s_normal = nullptr;
    if constexpr (STAGE) {
        s_r_src = smem;
        smem += TILE * SPATIAL_DIM;

        s_charge = smem;
        smem += TILE * KERNEL_INPUT_DIM;

        if constexpr (NORMAL_DIM > 0) {
            s_normal = smem;
            smem += TILE * NORMAL_DIM;
        }
    }

    // Cull-group target boxes, [warp][q][group][centre..half_extent]. These live in shared
    // rather than in registers because every lane reads the same box (a broadcast,
    // conflict-free): the register version cost +9 registers per lane at CULL_TILE 32 and +25
    // at 8, which is a larger occupancy loss than the cull saves.
    Real *s_cull_box = nullptr;
    if constexpr (PREFILTER != 0) {
        s_cull_box = smem;
        smem += (blockDim.x / WARP_SIZE) * TARGETS * NSG * 2 * SPATIAL_DIM;
    }

    // Each group of BLOCK_SIZE / BOXES_PER_BLOCK threads (whole warps) takes its own target box,
    // so small boxes do not idle most of a block. Only warp collectives sync, so groups never wait.
    static_assert(BOXES_PER_BLOCK == 1 || !STAGE, "several boxes per block need the unstaged path");
    const int group_size = blockDim.x / BOXES_PER_BLOCK;
    const int gtid = threadIdx.x % group_size;
    const int trg_box_idx = blockIdx.x * BOXES_PER_BLOCK + threadIdx.x / group_size;
    if (trg_box_idx >= a.n_work) {
        return;
    }

    const int trg_box = a.direct_work[trg_box_idx];
    const int n_targets = a.target_counts[trg_box];
    if (n_targets == 0) {
        return;
    }

    const int trg_level = a.box_levels[trg_box];
    const int n_list1 = a.list1_count[trg_box];

    const Real *__restrict__ r_targets = a.r_target_flat + a.r_target_offsets[trg_box];
    Real *__restrict__ pot_targets = a.pot_flat + a.pot_offsets[trg_box];

    const int target_stride = group_size * TARGETS;
    const int n_target_rounds = (n_targets + target_stride - 1) / target_stride;

    for (int tr = 0; tr < n_target_rounds; ++tr) {
        const int t_base = tr * target_stride + gtid;

        bool active_target[TARGETS];
        int target_idx[TARGETS];
        bool any_active_target = false;
        Real xt[TARGETS][SPATIAL_DIM];

#pragma unroll
        for (int q = 0; q < TARGETS; ++q) {
            const int t = t_base + q * group_size;
            const bool active = t < n_targets;
            active_target[q] = active;
            target_idx[q] = t;
            any_active_target = any_active_target || active;
            if (active) {
#pragma unroll
                for (int k = 0; k < SPATIAL_DIM; ++k) {
                    xt[q][k] = r_targets[t * SPATIAL_DIM + k];
                }
            } else {
                // The AABB reduce reads every lane's xt, so it must not be garbage. Under N3L an
                // idle lane still evaluates pairs, so its target must be out of everyone's range.
                if constexpr (PREFILTER != 0) {
#pragma unroll
                    for (int k = 0; k < SPATIAL_DIM; ++k) {
                        xt[q][k] = N3L ? kCullFar : Real{0};
                    }
                }
            }
        }

        [[maybe_unused]] Real qt = Real{0};
        if constexpr (N3L) {
            if (active_target[0])
                qt = a.charge_flat[a.charge_offsets[trg_box] + target_idx[0]];
        }

        Real vt[TARGETS][KERNEL_OUTPUT_DIM];
#pragma unroll
        for (int q = 0; q < TARGETS; ++q) {
#pragma unroll
            for (int k = 0; k < KERNEL_OUTPUT_DIM; ++k) {
                vt[q][k] = Real{0};
            }
        }

        // Tight AABB of each cull group's targets, published to shared by the group leader.
        // A lane with no target contributes +/-kCullFar so it cannot widen the box; a group
        // that is entirely inactive collapses to an empty box that rejects every source.
        // This belongs here rather than in the source loop: the boxes depend only on the
        // target round, so publishing them per source chunk per list1 entry cost
        // 2*SPATIAL_DIM shuffles thousands of times over.
        //
        // Centre and half-extent, so the per-source test is max(0, |x - c| - h) and the abs
        // rides along as a source modifier. Rounding in c and h moves the effective box by
        // ~1 ulp, far below kCullSlack, so survivors stay a superset.
        if constexpr (PREFILTER != 0) {
#pragma unroll
            for (int q = 0; q < TARGETS; ++q) {
                Real *box = s_cull_box + ((warp * TARGETS + q) * NSG + cull_group) * 2 * SPATIAL_DIM;
#pragma unroll
                for (int k = 0; k < SPATIAL_DIM; ++k) {
                    Real vlo = active_target[q] ? xt[q][k] : kCullFar;
                    Real vhi = active_target[q] ? xt[q][k] : -kCullFar;
#pragma unroll
                    for (int d = CULL_TILE >> 1; d > 0; d >>= 1) {
                        vlo = cull_min(vlo, __shfl_xor_sync(kFullWarp, vlo, d));
                        vhi = cull_max(vhi, __shfl_xor_sync(kFullWarp, vhi, d));
                    }
                    if (lane % CULL_TILE == 0) {
                        box[k] = Real{0.5} * (vhi + vlo);
                        box[SPATIAL_DIM + k] = Real{0.5} * (vhi - vlo);
                    }
                }
            }
            __syncwarp();
        }

        // N3L survivors staged but not yet evaluated, and the level they were culled at. A
        // batch holds one level, and the extra final iteration evaluates what is left.
        [[maybe_unused]] int n_pend = 0;
        [[maybe_unused]] int pend_level = 0;
        for (int li = 0; li < n_list1 + N3L; ++li) {
            const bool last = N3L && li == n_list1;
            const int src_box = last ? trg_box : a.list1_flat[trg_box * a.nlist1_stride + li];

            int src_level = a.box_levels[src_box];
            if (a.ifpwexp[src_box] && src_box == trg_box) {
                src_level = src_level + 1;
            } else if (src_level < trg_level) {
                src_level = trg_level;
            }

            // Under the src pass target_counts holds owned sources, so it marks the boxes that
            // have a block of their own; ghosts stay one-sided.
            [[maybe_unused]] bool fwd = false;
            if constexpr (N3L) {
                const bool owned = !last && a.target_counts[src_box] > 0;
                if (owned && src_box < trg_box)
                    continue;
                fwd = owned && src_box > trg_box;
                if (n_pend > 0 && (last || (fwd && src_level != pend_level))) {
                    LevelBinder<Eval>::bind_plain(
                        pend_level, a.thresh2, a.direct_d2max[pend_level], a.direct_rsc[pend_level],
                        a.direct_cen[pend_level], [&](const auto &evaluator) {
                            n3l_batch<VPS_PAD>(evaluator, n3l_dat, n3l_out, n_pend, xt[0], qt, vt[0], a.pot_flat);
                        });
                    n_pend = 0;
                }
                if (last)
                    break;
                if (fwd)
                    pend_level = src_level;
            }

            const int n_src = a.src_counts[src_box];
            const Real *__restrict__ r_src = a.r_src_flat + a.r_src_offsets[src_box];
            const Real *__restrict__ charge = a.charge_flat + a.charge_offsets[src_box];

            const Real *__restrict__ normals = nullptr;
            if constexpr (NORMAL_DIM > 0) {
                normals = a.normal_flat + a.normal_offsets[src_box];
            }

            const Real rsc = a.direct_rsc[src_level];
            const Real cen = a.direct_cen[src_level];
            const Real d2max = a.direct_d2max[src_level];

            // PBC: a wrapped list1 entry names its own box, so the source coordinates must
            // be translated into the target's image. Constant over the tile loop.
            Real shift[SPATIAL_DIM] = {};
            if constexpr (PERIODIC) {
                const signed char *sh = a.list1_shift + (trg_box * a.nlist1_stride + li) * SPATIAL_DIM;
                for (int k = 0; k < SPATIAL_DIM; ++k)
                    shift[k] = sh[k];
            }

            LevelBinder<Eval>::bind(src_level, src_box == trg_box, a.thresh2, d2max, rsc, cen,
                                    [&](const auto &evaluator, auto check_min) {
                // Unstaged, the whole source list is one pass: nothing is shared between
                // chunks, so there is no tile to size.
                const int tile_step = STAGE ? TILE : n_src;
                for (int tile0 = 0; tile0 < n_src; tile0 += tile_step) {
                    const int rem = n_src - tile0;
                    const int tile_count = rem < tile_step ? rem : tile_step;

                    if constexpr (STAGE) {
                        // The shared layout matches the global one, so staging is a contiguous
                        // copy; only the periodic shift needs idx split into (source, component).
                        if constexpr (PERIODIC) {
                            for (int idx = threadIdx.x; idx < tile_count * SPATIAL_DIM; idx += blockDim.x)
                                s_r_src[idx] = r_src[tile0 * SPATIAL_DIM + idx] + shift[idx % SPATIAL_DIM];
                        } else {
                            for (int idx = threadIdx.x; idx < tile_count * SPATIAL_DIM; idx += blockDim.x)
                                s_r_src[idx] = r_src[tile0 * SPATIAL_DIM + idx];
                        }
                        for (int idx = threadIdx.x; idx < tile_count * KERNEL_INPUT_DIM; idx += blockDim.x)
                            s_charge[idx] = charge[tile0 * KERNEL_INPUT_DIM + idx];

                        if constexpr (NORMAL_DIM > 0) {
                            for (int idx = threadIdx.x; idx < tile_count * NORMAL_DIM; idx += blockDim.x)
                                s_normal[idx] = normals[tile0 * NORMAL_DIM + idx];
                        }

                        __syncthreads();
                    }

                    if constexpr (PREFILTER == 0) {
                        if (any_active_target) {
#pragma unroll 4
                            for (int ss = 0; ss < tile_count; ++ss) {
                                Real xs[SPATIAL_DIM];
#pragma unroll
                                for (int k = 0; k < SPATIAL_DIM; ++k) {
                                    xs[k] = s_r_src[ss * SPATIAL_DIM + k];
                                }

                                Real vs[KERNEL_INPUT_DIM];
#pragma unroll
                                for (int k = 0; k < KERNEL_INPUT_DIM; ++k) {
                                    vs[k] = s_charge[ss * KERNEL_INPUT_DIM + k];
                                }

                                Real dX[SPATIAL_DIM];
                                if constexpr (NORMAL_DIM > 0) {
                                    Real ns[NORMAL_DIM > 0 ? NORMAL_DIM : 1];
#pragma unroll
                                    for (int k = 0; k < NORMAL_DIM; ++k) {
                                        ns[k] = s_normal[ss * NORMAL_DIM + k];
                                    }
#pragma unroll
                                    for (int q = 0; q < TARGETS; ++q) {
                                        if (active_target[q]) {
#pragma unroll
                                            for (int k = 0; k < SPATIAL_DIM; ++k) {
                                                dX[k] = xt[q][k] - xs[k];
                                            }
                                            direct_eval_accumulate<check_min.value>(evaluator, vt[q], dX, vs, ns);
                                        }
                                    }
                                } else {
#pragma unroll
                                    for (int q = 0; q < TARGETS; ++q) {
                                        if (active_target[q]) {
#pragma unroll
                                            for (int k = 0; k < SPATIAL_DIM; ++k) {
                                                dX[k] = xt[q][k] - xs[k];
                                            }
                                            direct_eval_accumulate<check_min.value>(evaluator, vt[q], dX, vs);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Every lane must reach __ballot_sync, so there is no
                        // any_active_target guard here: an idle lane still tests its
                        // source and just skips the accumulate.
                        // PREFILTER == 2 keeps every source by making the threshold
                        // unreachable rather than by skipping the test, so the distance
                        // computation stays live and the runtime delta against
                        // PREFILTER == 0 is the cull overhead alone, output unchanged.
                        // The bound is derived from a runtime value so it cannot be folded.
                        const Real d2cull = (PREFILTER == 2) ? d2max * kCullFar : d2max * (Real{1} + kCullSlack);

                        // Chunk outer, target inner: the source payload below depends only on
                        // the chunk. The q loop is unrolled so xt/vt stay register-indexed.
                        for (int chunk = 0; chunk < tile_count; chunk += WARP_SIZE) {
                            const int s = chunk + lane;
                            const bool in_tile = s < tile_count;

                            // The source this lane culls, assembled in registers so the
                            // compacting store below is one aligned vector write. Its leading
                            // SPATIAL_DIM entries double as the cull coordinates. A survivor
                            // travels cull_src -> s_cull_dat -> cull_dat.
                            constexpr int CULL_SRC_N = (PREFILTER == 3) ? VPS_PAD : SPATIAL_DIM;
                            alignas(16) Real cull_src[CULL_SRC_N];
                            if (in_tile) {
                                // Unstaged, the periodic shift rides here instead of on the
                                // staging copy. `s` already indexes the whole list, since an
                                // unstaged pass has a single tile.
#pragma unroll
                                for (int k = 0; k < SPATIAL_DIM; ++k) {
                                    if constexpr (STAGE) {
                                        cull_src[k] = s_r_src[s * SPATIAL_DIM + k];
                                    } else if constexpr (PERIODIC) {
                                        cull_src[k] = r_src[s * SPATIAL_DIM + k] + shift[k];
                                    } else {
                                        cull_src[k] = r_src[s * SPATIAL_DIM + k];
                                    }
                                }
                                if constexpr (PREFILTER == 3) {
#pragma unroll
                                    for (int k = 0; k < KERNEL_INPUT_DIM; ++k)
                                        cull_src[SPATIAL_DIM + k] =
                                            STAGE ? s_charge[s * KERNEL_INPUT_DIM + k] : charge[s * KERNEL_INPUT_DIM + k];
                                    if constexpr (NORMAL_DIM > 0) {
#pragma unroll
                                        for (int k = 0; k < NORMAL_DIM; ++k)
                                            cull_src[SPATIAL_DIM + KERNEL_INPUT_DIM + k] =
                                                STAGE ? s_normal[s * NORMAL_DIM + k] : normals[s * NORMAL_DIM + k];
                                    }
                                    // The vector store writes the padding too, so it must not
                                    // be an uninitialised read.
#pragma unroll
                                    for (int k = VPS; k < CULL_SRC_N; ++k)
                                        cull_src[k] = Real{0};
                                }
                            }

                            if constexpr (N3L && !check_min.value) {
                                if (fwd) {
                                    // The in_tile load above can leave the warp split, and the
                                    // batch's shuffles would then run in their divergent fallback.
                                    __syncwarp();
                                    const Real *box = s_cull_box + warp * 2 * SPATIAL_DIM;
                                    Real d2 = Real{0};
                                    if (in_tile) {
#pragma unroll
                                        for (int k = 0; k < SPATIAL_DIM; ++k) {
                                            const Real gap =
                                                cull_max(Real{0}, fabs(cull_src[k] - box[k]) - box[SPATIAL_DIM + k]);
                                            d2 = fma(gap, gap, d2);
                                        }
                                    }
                                    const bool keep = in_tile && (d2 < d2cull);
                                    const WarpMask m = __ballot_sync(kFullWarp, keep);
                                    const int slot = n_pend + warp_popcount(m & lanes_before);
                                    const auto stage = [&](int sl) {
#pragma unroll
                                        for (int v = 0; v < VPS_PAD / VEC_N; ++v)
                                            *reinterpret_cast<CullVec *>(n3l_dat + sl * VPS_PAD + v * VEC_N) =
                                                *reinterpret_cast<const CullVec *>(&cull_src[v * VEC_N]);
                                        n3l_out[sl] = a.pot_offsets[src_box] + long(s) * KERNEL_OUTPUT_DIM;
                                    };
                                    if (keep && slot < WARP_SIZE)
                                        stage(slot);
                                    n_pend += warp_popcount(m);
                                    __syncwarp();
                                    if (n_pend >= WARP_SIZE) {
                                        n3l_batch<VPS_PAD>(evaluator, n3l_dat, n3l_out, WARP_SIZE, xt[0], qt,
                                                           vt[0], a.pot_flat);
                                        if (keep && slot >= WARP_SIZE)
                                            stage(slot - WARP_SIZE);
                                        n_pend -= WARP_SIZE;
                                        __syncwarp();
                                    }
                                    continue;
                                }
                            }

#pragma unroll
                            for (int q = 0; q < TARGETS; ++q) {
                                // One ballot per cull group: the whole warp tests its own
                                // source against group g's box, so every group gets its own
                                // survivor list built one warp at a time.
                                int my_count = 0;
                                int work_count = 0;
#pragma unroll
                                for (int g = 0; g < NSG; ++g) {
                                    const Real *box =
                                        s_cull_box + ((warp * TARGETS + q) * NSG + g) * 2 * SPATIAL_DIM;
                                    Real d2 = Real{0};
                                    if (in_tile) {
#pragma unroll
                                        for (int k = 0; k < SPATIAL_DIM; ++k) {
                                            const Real gap =
                                                cull_max(Real{0}, fabs(cull_src[k] - box[k]) - box[SPATIAL_DIM + k]);
                                            d2 = fma(gap, gap, d2);
                                        }
                                    }

                                    const bool keep = in_tile && (d2 < d2cull);
                                    const WarpMask m = __ballot_sync(kFullWarp, keep);
                                    if (keep) {
                                        const int rank = warp_popcount(m & lanes_before);
                                        const int slot = (warp * NSG + g) * WARP_SIZE + rank;
                                        if constexpr (PREFILTER == 3) {
                                            // Compact the source DATA, not its index, so the
                                            // evaluation loop addresses off its own counter
                                            // instead of chasing a shared index -- that is a
                                            // dependent LDS -> LDS chain the unroll cannot hide.
                                            Real *dst = s_cull_dat + slot * VPS_PAD;
#pragma unroll
                                            for (int v = 0; v < VPS_PAD / VEC_N; ++v)
                                                *reinterpret_cast<CullVec *>(dst + v * VEC_N) =
                                                    *reinterpret_cast<const CullVec *>(&cull_src[v * VEC_N]);
                                        } else {
                                            s_cull_idx[slot] = s;
                                        }
                                    }
                                    const int count = warp_popcount(m);
                                    if (g == cull_group) {
                                        my_count = count;
                                    }

                                    if constexpr (PREFILTER_STATS) {
                                        // The warp iterates max-over-groups times, not
                                        // mean-over-groups, so that max is the real work metric
                                        // and the only thing comparable across CULL_TILE.
                                        if (count > work_count)
                                            work_count = count;
                                        const WarpMask m_in = __ballot_sync(kFullWarp, in_tile);
                                        if (lane == 0) {
                                            atomicAdd(&a.cull_stats[0], (unsigned long long)warp_popcount(m_in));
                                            atomicAdd(&a.cull_stats[1], (unsigned long long)count);
                                        }
                                    }
                                }
                                if constexpr (PREFILTER_STATS) {
                                    if (lane == 0)
                                        atomicAdd(&a.cull_stats[5], (unsigned long long)work_count);
                                }
                                __syncwarp();

                                // What does the warp genuinely need? For each source, which
                                // lanes actually have it in range: per cull group (the cull's
                                // own ceiling), per warp (what the production kernel's per-pair
                                // branch already skips for free), and per lane-pair (the floor
                                // any granularity could ever reach).
                                if constexpr (PREFILTER_STATS) {
                                    for (int j = 0; j < WARP_SIZE; ++j) {
                                        const int ss = chunk + j;
                                        bool hit = false;
                                        if (ss < tile_count && active_target[q]) {
                                            Real d2 = Real{0};
#pragma unroll
                                            for (int k = 0; k < SPATIAL_DIM; ++k) {
                                                Real xk = STAGE ? s_r_src[ss * SPATIAL_DIM + k]
                                                                : r_src[ss * SPATIAL_DIM + k];
                                                if constexpr (!STAGE && PERIODIC)
                                                    xk += shift[k];
                                                const Real dd = xt[q][k] - xk;
                                                d2 = fma(dd, dd, d2);
                                            }
                                            hit = (d2 > a.thresh2) && (d2 < d2max);
                                        }
                                        const WarpMask m_hit = __ballot_sync(kFullWarp, hit);
                                        if (lane == 0 && ss < tile_count) {
                                            // Per group, so this is directly comparable to
                                            // cull_stats[1] at any CULL_TILE.
                                            constexpr WarpMask group_mask = kFullWarp >> (WARP_SIZE - CULL_TILE);
                                            int needed_groups = 0;
#pragma unroll
                                            for (int g = 0; g < NSG; ++g) {
                                                const WarpMask gmask = group_mask << (g * CULL_TILE);
                                                needed_groups += (m_hit & gmask) != 0u;
                                            }
                                            atomicAdd(&a.cull_stats[2], (unsigned long long)needed_groups);
                                            atomicAdd(&a.cull_stats[3], (unsigned long long)warp_popcount(m_hit));
                                            if (m_hit != 0u)
                                                atomicAdd(&a.cull_stats[4], 1ull);
                                        }
                                    }
                                }

                                // A divergent trip count is fine: each cull group reads only
                                // its own list and there is no warp-collective op inside.
                                if (active_target[q]) {
#pragma unroll EVAL_UNROLL
                                    for (int j = 0; j < my_count; ++j) {
                                        Real xs[SPATIAL_DIM];
                                        Real vs[KERNEL_INPUT_DIM];
                                        [[maybe_unused]] Real ns[NORMAL_DIM > 0 ? NORMAL_DIM : 1];
                                        const int slot = (warp * NSG + cull_group) * WARP_SIZE + j;

                                        if constexpr (PREFILTER == 3) {
                                            const Real *sp = s_cull_dat + slot * VPS_PAD;
                                            // Register copy of the shared survivor: aligned, so
                                            // a 3D scalar kernel gets one LDS.128.
                                            alignas(16) Real cull_dat[VPS_PAD];
#pragma unroll
                                            for (int v = 0; v < VPS_PAD / VEC_N; ++v)
                                                *reinterpret_cast<CullVec *>(&cull_dat[v * VEC_N]) =
                                                    *reinterpret_cast<const CullVec *>(sp + v * VEC_N);
#pragma unroll
                                            for (int k = 0; k < SPATIAL_DIM; ++k)
                                                xs[k] = cull_dat[k];
#pragma unroll
                                            for (int k = 0; k < KERNEL_INPUT_DIM; ++k)
                                                vs[k] = cull_dat[SPATIAL_DIM + k];
                                            if constexpr (NORMAL_DIM > 0) {
#pragma unroll
                                                for (int k = 0; k < NORMAL_DIM; ++k)
                                                    ns[k] = cull_dat[SPATIAL_DIM + KERNEL_INPUT_DIM + k];
                                            }
                                        } else {
                                            const int ss = s_cull_idx[slot];
#pragma unroll
                                            for (int k = 0; k < SPATIAL_DIM; ++k)
                                                xs[k] = s_r_src[ss * SPATIAL_DIM + k];
#pragma unroll
                                            for (int k = 0; k < KERNEL_INPUT_DIM; ++k)
                                                vs[k] = s_charge[ss * KERNEL_INPUT_DIM + k];
                                            if constexpr (NORMAL_DIM > 0) {
#pragma unroll
                                                for (int k = 0; k < NORMAL_DIM; ++k)
                                                    ns[k] = s_normal[ss * NORMAL_DIM + k];
                                            }
                                        }

                                        Real dX[SPATIAL_DIM];
#pragma unroll
                                        for (int k = 0; k < SPATIAL_DIM; ++k)
                                            dX[k] = xt[q][k] - xs[k];

                                        if constexpr (NORMAL_DIM > 0) {
                                            direct_eval_accumulate<check_min.value>(evaluator, vt[q], dX, vs, ns);
                                        } else {
                                            direct_eval_accumulate<check_min.value>(evaluator, vt[q], dX, vs);
                                        }
                                    }
                                }

                                // The survivor buffer is reused by the next chunk and the next
                                // q, and a lane may write any cull group's slots while another
                                // is still reading them. Independent thread scheduling does not
                                // guarantee the loop above reconverges before those stores.
                                __syncwarp();
                            }
                        }
                    }

                    // Guards the staged tile against the next iteration's overwrite; the
                    // survivor buffers are per-warp and fenced by __syncwarp above.
                    if constexpr (STAGE)
                        __syncthreads();
                }
            });
        }

#pragma unroll
        for (int q = 0; q < TARGETS; ++q) {
            if (active_target[q]) {
                if constexpr (N3L) {
                    // Other blocks add their reactions to these targets too.
#pragma unroll
                    for (int k = 0; k < KERNEL_OUTPUT_DIM; ++k)
                        vt[q][k] *= scale_factor;
                    n3l_add(pot_targets + target_idx[q] * KERNEL_OUTPUT_DIM, vt[q]);
                } else {
#pragma unroll
                    for (int k = 0; k < KERNEL_OUTPUT_DIM; ++k) {
                        pot_targets[target_idx[q] * KERNEL_OUTPUT_DIM + k] = vt[q][k] * scale_factor;
                    }
                }
            }
        }
    }
}

using Evaluator = DMK_DIRECT_EVALUATOR;
using DirectArgs = dmk::gpu::DirectByBoxArgs<Real>;

// KERNEL_START

extern "C" __global__ void __launch_bounds__(BLOCK_SIZE) DMK_DIRECT_KERNEL_NAME(DirectArgs a) {
    DirectByBoxBody<Evaluator, SRC_TILE, TARGETS_PER_THREAD, PREFILTER, CULL_TILE>(a);
}
