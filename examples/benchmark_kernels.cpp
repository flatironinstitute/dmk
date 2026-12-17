#include <dmk.h>
#include <dmk/direct.hpp>
#include <dmk/omp_wrapper.hpp>
#include <dmk/periodic_reference.hpp>
#include <dmk/util.hpp>
#include <sctl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <getopt.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef DMK_GPU_OFFLOAD
#include <cuda/runtime.hpp>
#include <dmk/cuda/helpers.hpp>
#endif

#ifdef DMK_HAVE_MPI
#include <mpi.h>
#define MYCOMM MPI_COMM_WORLD
#else
#define MYCOMM nullptr
#endif

enum class Solver { DMK, ESP, DIRECT };

struct Config {
    Solver solver = Solver::DMK;

    // Shared
    long n_src = 100'000;
    int n_dim = 3;
    char prec = 'f';
    dmk_ikernel kernel = DMK_LAPLACE;
    double fparam = 6.0;
    int n_runs = 100;
    long n_direct = 10'000;
    int log_level = DMK_LOG_OFF;
    bool with_grad = false;
    dmk_eval_path eval_path = DMK_EVAL_PATH_CPU;
    int gpu_device_id = -1;
    long seed = 0;
    dmk::util::Distribution dist = dmk::util::Distribution::Uniform;
    bool equal_charges = false;
    bool pin_host = false;

    // DMK and ESP
    double eps = 1e-5;
    bool use_periodic = false;

    // DMK and direct
    long n_trg = 0;
    int n_show_outliers = 0; // print top-N worst points per block to stderr (0 = off)
    std::string err_dump;    // per-point errors to <err_dump>_<set>.txt (empty = off)
    dmk_eval_path direct_path = DMK_EVAL_PATH_CPU;

    // DMK only
    int n_per_leaf = 280;
    bool bench_build = false;
    bool bench_eval = true;
    bool bench_update_charges = false;
    bool bench_update_points = false;
    bool device_arrays = false;

    // ESP only
    double r_c = -1.0;
    double sigma = 1.35;
    bool sigma_set = false;
    bool bench_plan = false;
    bool bench_grad = false;
    bool check_grad = false;
    bool skip_cpu_baseline = false;
    double freespace_pad = 0;
    uint32_t esp_flags = DMK_ESP_PRUNE_SOURCE | DMK_ESP_N3L | DMK_ESP_MORTON;
    int esp_bins = 2;
    int esp_stile = 0;
};

// ---------------------------------------------------------------------------
// Shared kernel traits, timing and error metrics
// ---------------------------------------------------------------------------

inline bool is_velocity_kernel(dmk_ikernel k) { return k == DMK_STOKESLET || k == DMK_STRESSLET; }
inline bool is_scalar_kernel(dmk_ikernel k) { return k == DMK_LAPLACE || k == DMK_YUKAWA || k == DMK_SQRT_LAPLACE; }
inline bool needs_normal(dmk_ikernel k) { return k == DMK_STRESSLET; }

inline dmk_eval_type get_eval_type(dmk_ikernel kernel, bool with_grad) {
    if (is_velocity_kernel(kernel))
        return DMK_VELOCITY;
    return with_grad ? DMK_POTENTIAL_GRAD : DMK_POTENTIAL;
}

struct TimingResult {
    double elapsed;
    double pts_per_sec;
    double pts_per_sec_per_rank;
    double pts_per_sec_per_thread;
};

struct ErrorMetrics {
    double l2_rel;
    double max_rel;
};

inline long local_count(long n, int np, int r) { return n / np + (r < n % np ? 1 : 0); }

TimingResult make_timing(double elapsed, long n_total, int n_per_rank, int n_threads) {
    return {elapsed, n_total / elapsed, n_per_rank / elapsed, n_per_rank / elapsed / n_threads};
}

dmk_ikernel parse_kernel(const char *s) {
    if (auto kernel = dmk::util::ikernel_from_string(s))
        return *kernel;
    throw std::runtime_error("Unknown kernel: " + std::string(s));
}

// gauge: a periodic potential is fixed only up to an additive constant, so both sides are
// mean-subtracted (over the compared components) before the error is formed. pt_diff and pt_ref,
// when given, receive each point's |computed - reference| and |reference| over those components.
template <typename Real>
ErrorMetrics compute_error(const std::vector<Real> &computed, const std::vector<Real> &reference, int rank, int np,
                           int kdim = 1, int comp_begin = 0, int comp_end = -1, bool gauge = false,
                           std::vector<double> *pt_diff = nullptr, std::vector<double> *pt_ref = nullptr) {
    if (comp_end < 0)
        comp_end = kdim;
    double local_err2 = 0.0, local_ref2 = 0.0, local_maxre = 0.0;

    const size_t n_pts = reference.size() / kdim;
    double mean_c = 0.0, mean_r = 0.0;
    if (gauge) {
        double sum_c = 0.0, sum_r = 0.0, cnt = double(n_pts) * (comp_end - comp_begin);
        for (size_t p = 0; p < n_pts; ++p)
            for (int c = comp_begin; c < comp_end; ++c) {
                sum_c += double(computed[p * kdim + c]);
                sum_r += double(reference[p * kdim + c]);
            }
#ifdef DMK_HAVE_MPI
        double buf[3] = {sum_c, sum_r, cnt}, glb[3];
        MPI_Allreduce(buf, glb, 3, MPI_DOUBLE, MPI_SUM, MYCOMM);
        sum_c = glb[0];
        sum_r = glb[1];
        cnt = glb[2];
#endif
        if (cnt > 0) {
            mean_c = sum_c / cnt;
            mean_r = sum_r / cnt;
        }
    }

    for (size_t p = 0; p < n_pts; ++p) {
        double pt_err2 = 0.0, pt_ref2 = 0.0;
        for (int c = comp_begin; c < comp_end; ++c) {
            const size_t i = p * kdim + c;
            double diff = (double(computed[i]) - mean_c) - (double(reference[i]) - mean_r);
            double ref = double(reference[i]) - mean_r;
            pt_err2 += diff * diff;
            pt_ref2 += ref * ref;
            if (std::abs(ref) > 0.0)
                local_maxre = std::max(local_maxre, std::abs(diff / ref));
        }
        local_err2 += pt_err2;
        local_ref2 += pt_ref2;
        if (pt_diff) {
            pt_diff->push_back(std::sqrt(pt_err2));
            pt_ref->push_back(std::sqrt(pt_ref2));
        }
    }

#ifdef DMK_HAVE_MPI
    double glob_err2 = 0.0, glob_ref2 = 0.0, glob_maxre = 0.0;
    MPI_Allreduce(&local_err2, &glob_err2, 1, MPI_DOUBLE, MPI_SUM, MYCOMM);
    MPI_Allreduce(&local_ref2, &glob_ref2, 1, MPI_DOUBLE, MPI_SUM, MYCOMM);
    MPI_Allreduce(&local_maxre, &glob_maxre, 1, MPI_DOUBLE, MPI_MAX, MYCOMM);
#else
    double glob_err2 = local_err2, glob_ref2 = local_ref2, glob_maxre = local_maxre;
#endif

    return {std::sqrt(glob_err2 / glob_ref2), glob_maxre};
}

template <typename Real>
double l2_rel_err(std::span<const Real> pot, const std::vector<double> &ref) {
    const int n = static_cast<int>(ref.size());
    double err2 = 0, ref2 = 0;
    for (int i = 0; i < n; ++i) {
        const double d = double(pot[i]) - ref[i];
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    return std::sqrt(err2 / ref2);
}

// ESP potentials of a charge-neutral system carry an arbitrary additive constant, so both sides are
// mean-subtracted before comparison.
template <typename Real>
double l2_rel_err_gauged(const std::vector<Real> &a, const std::vector<Real> &b) {
    const int n = static_cast<int>(std::min(a.size(), b.size()));
    if (n == 0)
        return std::numeric_limits<double>::quiet_NaN();
    double a_mean = 0, b_mean = 0;
    for (int i = 0; i < n; ++i) {
        a_mean += double(a[i]);
        b_mean += double(b[i]);
    }
    a_mean /= n;
    b_mean /= n;
    double err2 = 0, ref2 = 0;
    for (int i = 0; i < n; ++i) {
        const double d = (double(a[i]) - a_mean) - (double(b[i]) - b_mean);
        const double r = double(b[i]) - b_mean;
        err2 += d * d;
        ref2 += r * r;
    }
    return std::sqrt(err2 / ref2);
}

// ---------------------------------------------------------------------------
// DMK point tree
// ---------------------------------------------------------------------------

#ifdef DMK_GPU_OFFLOAD
// Bind before the first GPU call, which would otherwise open device 0. -1 picks by node-local rank.
int bind_gpu(int requested) {
    int n_dev = 0;
    DMK_CHECK_GPU(dmk::gpu::gpuGetDeviceCount(&n_dev));
    int dev = requested;
    if (dev < 0) {
        int local_rank = 0;
#ifdef DMK_HAVE_MPI
        MPI_Comm node;
        MPI_Comm_split_type(MYCOMM, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
        MPI_Comm_rank(node, &local_rank);
        MPI_Comm_free(&node);
#endif
        dev = local_rank % n_dev;
    }
    DMK_CHECK_GPU(dmk::gpu::gpuSetDevice(dev));
    return dev;
}
#endif

// Page-locks a caller-owned output buffer. pdmk_tree_eval takes a host pointer, so the GPU path's
// result copy is staged by the driver unless the caller's memory is already page-locked.
template <typename Real>
bool pin_host_buffer([[maybe_unused]] std::vector<Real> &buf, bool enable) {
    if (!enable || buf.empty())
        return false;
#ifdef DMK_GPU_OFFLOAD
    const auto rc = dmk::gpu::gpuHostRegister(buf.data(), buf.size() * sizeof(Real), dmk::gpu::gpuHostRegisterDefault);
    if (rc == dmk::gpu::gpuSuccess)
        return true;
    std::cerr << "warning: gpuHostRegister failed (" << dmk::gpu::gpuGetErrorString(rc) << "), continuing unpinned\n";
#else
    std::cerr << "warning: --pin needs a DMK_GPU_OFFLOAD build, continuing unpinned\n";
#endif
    return false;
}

template <typename Real>
void unpin_host_buffer([[maybe_unused]] std::vector<Real> &buf, [[maybe_unused]] bool pinned) {
#ifdef DMK_GPU_OFFLOAD
    if (pinned)
        dmk::gpu::gpuHostUnregister(buf.data());
#endif
}

/// Pinned for the buffer's lifetime in this scope. DMK uploads the inputs asynchronously from
/// whatever it is handed; page-locked they are a DMA the tree build hides, pageable they cost the
/// driver's staging copy on the host. The caller owns the buffers, so the caller registers them.
template <typename Real>
struct PinnedBuffer {
    std::vector<Real> &buf;
    bool pinned;
    PinnedBuffer(std::vector<Real> &b, bool enable) : buf(b), pinned(pin_host_buffer(b, enable)) {}
    ~PinnedBuffer() { unpin_host_buffer(buf, pinned); }
};

// Brute-force nearest-source distance to a point at r_pts[p*n_dim..]. O(n_src). Diagnostics
// only. If r_pts and r_src are the same array, also skip the self-pair (R == 0).
template <typename Real>
double nearest_source_dist(const std::vector<Real> &r_pts, int p, const std::vector<Real> &r_src, int n_dim,
                           bool same_set) {
    const int n_src = int(r_src.size() / n_dim);
    double best2 = std::numeric_limits<double>::infinity();
    for (int s = 0; s < n_src; ++s) {
        double d2 = 0.0;
        for (int d = 0; d < n_dim; ++d) {
            const double dx = double(r_pts[p * n_dim + d]) - double(r_src[s * n_dim + d]);
            d2 += dx * dx;
        }
        if (same_set && d2 == 0.0)
            continue; // self pair
        if (d2 < best2)
            best2 = d2;
    }
    return std::sqrt(best2);
}

template <typename Real>
void print_outliers(const std::vector<Real> &computed, const std::vector<Real> &reference,
                    const std::vector<Real> &r_pts, const std::vector<Real> &r_src, bool same_set,
                    const std::vector<Real> &pt_charges, int charge_dim, int n_dim, int kdim, int comp_begin,
                    int comp_end, int n_show, const std::string &label, int rank, std::ostream &os) {
    if (rank != 0 || n_show <= 0 || reference.empty() || computed.empty())
        return;

    const int n_pts = std::min(computed.size() / kdim, reference.size() / kdim);
    std::vector<std::pair<double, int>> ranked; // (|diff|, point_index)
    ranked.reserve(n_pts);
    for (int p = 0; p < n_pts; ++p) {
        double diff2 = 0.0;
        for (int c = comp_begin; c < comp_end; ++c) {
            const double d = double(computed[p * kdim + c]) - double(reference[p * kdim + c]);
            diff2 += d * d;
        }
        ranked.emplace_back(std::sqrt(diff2), p);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.first > b.first; });

    const bool has_charges = !pt_charges.empty() && charge_dim > 0;
    const int n = std::min(n_show, int(ranked.size()));
    os << "# " << label << " top " << n << " outliers (by |got - ref| over comps " << comp_begin << ".." << comp_end
       << "):\n";
    std::vector<double> nn_outliers(n);
    for (int k = 0; k < n; ++k) {
        const int p = ranked[k].second;
        const double absdiff = ranked[k].first;

        double refnorm = 0.0;
        for (int c = comp_begin; c < comp_end; ++c) {
            const double e = double(reference[p * kdim + c]);
            refnorm += e * e;
        }
        refnorm = std::sqrt(refnorm);
        const double relerr = refnorm > 0 ? absdiff / refnorm : std::numeric_limits<double>::infinity();

        const double r_nn = nearest_source_dist(r_pts, p, r_src, n_dim, same_set);
        nn_outliers[k] = r_nn;

        os << "#   [" << k << "] idx=" << p << " pos=(";
        for (int d = 0; d < n_dim; ++d)
            os << (d ? ", " : "") << double(r_pts[p * n_dim + d]);
        os << ") |diff|=" << absdiff << " |ref|=" << refnorm << " relerr=" << relerr;
        os << " r_nn_src=" << r_nn;
        os << "\n#       got=(";
        for (int c = comp_begin; c < comp_end; ++c)
            os << (c > comp_begin ? ", " : "") << double(computed[p * kdim + c]);
        os << ")\n#       ref=(";
        for (int c = comp_begin; c < comp_end; ++c)
            os << (c > comp_begin ? ", " : "") << double(reference[p * kdim + c]);
        os << ")\n";

        // If the point has an associated input vector (e.g. source dipole), print it and the
        // per-component ratio (diff_i / d_i). For an additive self-correction `c · d`, these
        // ratios should equal a single constant across all sources.
        if (has_charges) {
            os << "#       d=(";
            for (int c = 0; c < charge_dim; ++c)
                os << (c ? ", " : "") << double(pt_charges[p * charge_dim + c]);
            os << ")";
            // Ratio diff_i / d_i across the matching component range. Best when
            // (comp_end - comp_begin) == charge_dim (e.g. dipole grad: 3 grad components, 3 d).
            const int n_match = std::min(charge_dim, comp_end - comp_begin);
            if (n_match > 0) {
                os << "\n#       diff_i / d_i = (";
                for (int i = 0; i < n_match; ++i) {
                    const double d_i = double(pt_charges[p * charge_dim + i]);
                    const double diff_i =
                        double(computed[p * kdim + (comp_begin + i)]) - double(reference[p * kdim + (comp_begin + i)]);
                    const double ratio = (std::abs(d_i) > 0) ? diff_i / d_i : std::numeric_limits<double>::quiet_NaN();
                    os << (i ? ", " : "") << ratio;
                }
                os << ")";
            }
            os << "\n";
        }
    }

    // Summary: compare outlier nn-distance distribution vs the full set.
    const int sample = std::min(n_pts, 1024);
    std::vector<double> nn_all;
    nn_all.reserve(sample);
    for (int p = 0; p < sample; ++p)
        nn_all.push_back(nearest_source_dist(r_pts, p, r_src, n_dim, same_set));
    std::sort(nn_outliers.begin(), nn_outliers.end());
    std::sort(nn_all.begin(), nn_all.end());
    auto med = [](const std::vector<double> &v) { return v.empty() ? 0.0 : v[v.size() / 2]; };
    os << "#   nn_src distance summary: outliers min=" << (nn_outliers.empty() ? 0.0 : nn_outliers.front())
       << " median=" << med(nn_outliers) << " | sample(" << sample
       << ") min=" << (nn_all.empty() ? 0.0 : nn_all.front()) << " median=" << med(nn_all) << "\n";
}

// Each rank draws its own points from seed + rank. periodic: init_test_data's charges are not neutral, and a
// periodic lattice sum needs them to be, so the global per-component mean is removed, and the fixed corner
// sources are left out, since 0 and 1 - eps are periodic images of each other.
template <typename Real>
void generate_local(int n_dim, int charge_dim, long n_src, long n_trg, dmk::util::Distribution dist,
                    std::vector<Real> &r_src, std::vector<Real> &r_trg, std::vector<Real> &charges,
                    std::vector<Real> &normals, long seed, bool periodic, bool equal_charges, int rank, int np) {
    const long n_src_local = local_count(n_src, np, rank), n_trg_local = local_count(n_trg, np, rank);
    if (std::max(n_src_local, n_trg_local) > std::numeric_limits<int>::max())
        throw std::runtime_error("more than 2^31 - 1 points on one rank");
    dmk::util::init_test_data(n_dim, charge_dim, int(n_src_local), int(n_trg_local), dist, !periodic && rank == 0,
                              r_src, r_trg, normals, charges, seed + rank);
    if (equal_charges)
        std::fill(charges.begin(), charges.end(), Real(1.0 / n_src));
    if (periodic) {
        std::vector<double> sum(charge_dim, 0.0);
        for (long i = 0; i < n_src_local; ++i)
            for (int c = 0; c < charge_dim; ++c)
                sum[c] += charges[i * charge_dim + c];
#ifdef DMK_HAVE_MPI
        MPI_Allreduce(MPI_IN_PLACE, sum.data(), charge_dim, MPI_DOUBLE, MPI_SUM, MYCOMM);
#endif
        for (long i = 0; i < n_src_local; ++i)
            for (int c = 0; c < charge_dim; ++c)
                charges[i * charge_dim + c] -= Real(sum[c] / n_src);
    }
}

template <typename Real>
double run_dmk(pdmk_tree tree, Real *pot_src, Real *pot_trg) {
#ifdef DMK_HAVE_MPI
    MPI_Barrier(MYCOMM);
#endif

    double st = MY_OMP_GET_WTIME();
    int rc;
    if constexpr (std::is_same_v<Real, float>)
        rc = pdmk_tree_evalf(tree, pot_src, pot_trg);
    else
        rc = pdmk_tree_eval(tree, pot_src, pot_trg);
    double ft = MY_OMP_GET_WTIME();

    if (rc != 0) {
        std::cerr << "pdmk_tree_eval failed with rc=" << rc << ": " << pdmk_last_error_message() << "\n";
        std::exit(1);
    }
    return ft - st;
}

template <typename Real>
double run_update_charges(pdmk_tree tree, const Real *charges, const Real *normal) {
#ifdef DMK_HAVE_MPI
    MPI_Barrier(MYCOMM);
#endif

    double st = omp_get_wtime();
    int rc;
    if constexpr (std::is_same_v<Real, float>)
        rc = pdmk_tree_update_chargesf(tree, charges, normal);
    else
        rc = pdmk_tree_update_charges(tree, charges, normal);
    double ft = omp_get_wtime();

    if (rc != 0) {
        std::cerr << "pdmk_tree_update_charges failed with rc=" << rc << ": " << pdmk_last_error_message() << "\n";
        std::exit(1);
    }
    return ft - st;
}

/// The tree's own points again: the steady-state cost of binning into a kept topology.
template <typename Real>
double run_update_points(pdmk_tree tree, int n_src, const Real *r_src, const Real *charges, const Real *normal,
                         int n_trg, const Real *r_trg) {
#ifdef DMK_HAVE_MPI
    MPI_Barrier(MYCOMM);
#endif

    double st = omp_get_wtime();
    int rc;
    if constexpr (std::is_same_v<Real, float>)
        rc = pdmk_tree_update_pointsf(tree, n_src, r_src, charges, normal, n_trg, r_trg);
    else
        rc = pdmk_tree_update_points(tree, n_src, r_src, charges, normal, n_trg, r_trg);
    double ft = omp_get_wtime();

    if (rc != 0) {
        std::cerr << "pdmk_tree_update_points failed with rc=" << rc << ": " << pdmk_last_error_message() << "\n";
        std::exit(1);
    }
    return ft - st;
}

void print_build_csv_header(std::ostream &os) { os << "build_time,build_pts_s,build_pts_s_rank,build_pts_s_thread"; }

void print_build_csv_row(const TimingResult &t, std::ostream &os) {
    os << t.elapsed << "," << t.pts_per_sec << "," << t.pts_per_sec_per_rank << "," << t.pts_per_sec_per_thread;
}

void print_update_csv_header(std::ostream &os, const std::string &name) {
    os << name << "_time," << name << "_pts_s," << name << "_pts_s_rank," << name << "_pts_s_thread";
}

void print_update_csv_row(const TimingResult &t, std::ostream &os) {
    os << t.elapsed << "," << t.pts_per_sec << "," << t.pts_per_sec_per_rank << "," << t.pts_per_sec_per_thread;
}

void print_dmk_config_comment(const Config &cfg, int np, int n_threads, std::ostream &os) {
    const std::string_view kernel_str = dmk::util::to_string(cfg.kernel);
    os << "# solver:               " << (cfg.solver == Solver::DIRECT ? "direct" : "dmk") << "\n"
       << "# mpi_ranks:            " << np << "\n"
       << "# omp_threads_per_rank: " << n_threads << "\n"
       << "# n_src:                " << cfg.n_src << "\n"
       << "# n_trg:                " << cfg.n_trg << "\n"
       << "# n_dim:                " << cfg.n_dim << "\n"
       << "# boundary:             " << (cfg.use_periodic ? "periodic" : "free-space") << "\n"
       << "# kernel:               " << kernel_str << "\n"
       << "# fparam:               " << cfg.fparam << "\n"
       << "# with_grad:            " << cfg.with_grad << "\n"
       << "# precision:            " << (cfg.prec == 'd' ? "double" : "float") << "\n"
       << "# dist:                 " << int(cfg.dist) << "\n"
       << "# equal_charges:        " << cfg.equal_charges << "\n"
       << "# seed:                 " << cfg.seed << "\n"
       << "# n_runs:               " << cfg.n_runs << "\n"
       << "# n_direct:             " << cfg.n_direct << "\n"
       << "# n_show_outliers:      " << cfg.n_show_outliers << "\n"
       << "# log_level:            " << cfg.log_level << "\n"
       << "# eval_path:            " << cfg.eval_path << "\n"
       << "# direct_path:          " << cfg.direct_path << "\n"
       << "# pin_host:             " << cfg.pin_host << "\n";
    if (cfg.solver == Solver::DMK)
        os << "# eps:                  " << cfg.eps << "\n"
           << "# n_per_leaf:           " << cfg.n_per_leaf << "\n"
           << "# bench_build:          " << cfg.bench_build << "\n"
           << "# bench_eval:           " << cfg.bench_eval << "\n"
           << "# bench_update_charges: " << cfg.bench_update_charges << "\n"
           << "# bench_update_points:  " << cfg.bench_update_points << "\n"
           << "# device_arrays:        " << cfg.device_arrays << "\n";
}

struct ErrorBlock {
    bool have = false;
    ErrorMetrics pot{};
    ErrorMetrics grad{}; // only meaningful when with_grad
};

void print_csv_header_block(std::ostream &os, const std::string &prefix, bool with_grad) {
    os << "," << prefix << "_l2_rel_err," << prefix << "_max_rel_err";
    if (with_grad)
        os << "," << prefix << "_l2_rel_err_grad," << prefix << "_max_rel_err_grad";
}

void print_csv_block(std::ostream &os, const ErrorBlock &b, bool with_grad) {
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    auto emit = [&](const ErrorMetrics &e) {
        if (b.have)
            os << "," << e.l2_rel << "," << e.max_rel;
        else
            os << "," << nan << "," << nan;
    };
    emit(b.pot);
    if (with_grad)
        emit(b.grad);
}

void print_csv_header(std::ostream &os, bool with_grad, bool with_trg, const std::string &prefix = "dmk") {
    os << prefix << "_time," << prefix << "_pts_s," << prefix << "_pts_s_rank," << prefix << "_pts_s_thread";
    print_csv_header_block(os, "src", with_grad);
    if (with_trg)
        print_csv_header_block(os, "trg", with_grad);
}

void print_csv_row(const TimingResult &t, const ErrorBlock &src, const ErrorBlock *trg, bool with_grad,
                   std::ostream &os) {
    os << t.elapsed << "," << t.pts_per_sec << "," << t.pts_per_sec_per_rank << "," << t.pts_per_sec_per_thread;
    print_csv_block(os, src, with_grad);
    if (trg)
        print_csv_block(os, *trg, with_grad);
}

pdmk_params make_tree_params(const Config &cfg) {
    pdmk_params params{};
    params.eps = cfg.eps;
    params.n_dim = cfg.n_dim;
    params.n_per_leaf = cfg.n_per_leaf;
    params.log_level = cfg.log_level;
    params.kernel = cfg.kernel;
    params.eval_path = cfg.eval_path;
    params.gpu_device_id = cfg.gpu_device_id;
    params.use_periodic = cfg.use_periodic;
    params.eval_src = get_eval_type(cfg.kernel, cfg.with_grad);
    params.eval_trg = params.eval_src;
    if (cfg.kernel == DMK_YUKAWA)
        params.fparam = cfg.fparam;
    return params;
}

// Periodic reference at r_trg from every rank's sources, gathered here. eval_is_src says the evaluation points
// are this rank's leading sources, which is how the reference knows to drop the self term.
template <typename Real>
std::vector<double> periodic_reference(const Config &cfg, int n_dim, int charge_dim, const std::vector<Real> &r_src,
                                       const std::vector<Real> &charges, const std::vector<Real> &r_trg,
                                       bool eval_is_src, int rank, int np) {
    const int n_src_local = r_src.size() / n_dim;
    const int n_trg_local = r_trg.size() / n_dim;

#ifdef DMK_HAVE_MPI
    int n_src_global = 0;
    MPI_Allreduce(&n_src_local, &n_src_global, 1, MPI_INT, MPI_SUM, MYCOMM);

    auto mpi_t = std::is_same_v<Real, float> ? MPI_FLOAT : MPI_DOUBLE;

    std::vector<int> recv_cnts_r(np), recv_disp_r(np);
    std::vector<int> recv_cnts_c(np), recv_disp_c(np);
    {
        int send_cnt_r = n_src_local * n_dim;
        int send_cnt_c = n_src_local * charge_dim;
        MPI_Allgather(&send_cnt_r, 1, MPI_INT, recv_cnts_r.data(), 1, MPI_INT, MYCOMM);
        MPI_Allgather(&send_cnt_c, 1, MPI_INT, recv_cnts_c.data(), 1, MPI_INT, MYCOMM);
        recv_disp_r[0] = recv_disp_c[0] = 0;
        for (int i = 1; i < np; ++i) {
            recv_disp_r[i] = recv_disp_r[i - 1] + recv_cnts_r[i - 1];
            recv_disp_c[i] = recv_disp_c[i - 1] + recv_cnts_c[i - 1];
        }
    }

    const int src_base = recv_disp_r[rank] / n_dim;
    std::vector<Real> glb_r_src(n_src_global * n_dim);
    std::vector<Real> glb_charges(n_src_global * charge_dim);
    MPI_Allgatherv(r_src.data(), n_src_local * n_dim, mpi_t, glb_r_src.data(), recv_cnts_r.data(), recv_disp_r.data(),
                   mpi_t, MYCOMM);
    MPI_Allgatherv(charges.data(), n_src_local * charge_dim, mpi_t, glb_charges.data(), recv_cnts_c.data(),
                   recv_disp_c.data(), mpi_t, MYCOMM);
#else
    int n_src_global = n_src_local;
    const int src_base = 0;
    const auto &glb_r_src = r_src;
    const auto &glb_charges = charges;
#endif

    std::vector<double> r_src_d(glb_r_src.begin(), glb_r_src.end());
    std::vector<double> charges_d(glb_charges.begin(), glb_charges.end());
    std::vector<double> r_trg_d(r_trg.begin(), r_trg.end());

    const auto eval_level = get_eval_type(cfg.kernel, cfg.with_grad);
    const int kdim = dmk::get_kernel_output_dim(n_dim, cfg.kernel, eval_level);
    std::vector<double> pot_d(n_trg_local * kdim, 0.0);

    constexpr double L = 1.0; // the periodic cell is the tree's unit box
    if (cfg.kernel == DMK_YUKAWA) {
        // Absolutely convergent: sum free-space images out to exp(-lambda*n_img) ~ eps/100.
        const int n_img = std::max(2, int(std::ceil(std::log(100.0 / cfg.eps) / cfg.fparam)));
        if (rank == 0)
            std::cout << "# verify: periodic Yukawa image sum, n_img=" << n_img << "\n" << std::flush;
        dmk::pbc_ref::image_sum(n_dim, cfg.fparam, n_img, eval_level, n_src_global, r_src_d.data(), charges_d.data(), L,
                                n_trg_local, r_trg_d.data(), pot_d);
    } else {
        // The structure factor costs O(n_src * k_max^n_dim) to build and the real-space sum
        // O(n_eval * n_src); at benchmark sizes the mode count dominates, so the split is kept
        // low. Truncation stays at ~1e-12 either way (split * r_cut and k_max / 2 split fixed).
        const double split = 6.0 / L;
        if (rank == 0)
            std::cout << "# verify: periodic Ewald reference for " << n_trg_local << " points\n" << std::flush;
        dmk::pbc_ref::EwaldRef ewald(cfg.kernel, n_dim, n_src_global, r_src_d.data(), charges_d.data(), L, split);
#pragma omp parallel for
        for (int i = 0; i < n_trg_local; ++i) {
            double p = 0.0, grad[3] = {0, 0, 0};
            ewald.eval(&r_trg_d[size_t(i) * n_dim], eval_is_src ? src_base + i : -1, p, kdim > 1 ? grad : nullptr);
            pot_d[size_t(i) * kdim] = p;
            for (int d = 0; d + 1 < kdim; ++d)
                pot_d[size_t(i) * kdim + 1 + d] = grad[d];
        }
    }
    return pot_d;
}

// Free-space reference at every rank's r_trg, in double: each rank sums its own sources' contribution at all
// the evaluation points, and the sums are reduced back to the points' owners.
template <typename Real>
std::vector<double> freespace_reference(const Config &cfg, int n_dim, int charge_dim, const std::vector<Real> &r_src,
                                        const std::vector<Real> &charges, const std::vector<Real> &normals,
                                        const std::vector<Real> &r_trg, int rank, int np) {
    const int n_eval = r_trg.size() / n_dim;
    std::vector<int> n_eval_rank(np, n_eval);
#ifdef DMK_HAVE_MPI
    MPI_Allgather(&n_eval, 1, MPI_INT, n_eval_rank.data(), 1, MPI_INT, MYCOMM);
    const dmk_communicator self = MPI_COMM_SELF;
#else
    const dmk_communicator self = nullptr;
#endif
    std::vector<int> cnt(np), dsp(np, 0);
    for (int r = 0; r < np; ++r) {
        cnt[r] = n_eval_rank[r] * n_dim;
        if (r > 0)
            dsp[r] = dsp[r - 1] + cnt[r - 1];
    }
    const int n_all = (dsp[np - 1] + cnt[np - 1]) / n_dim;
    std::vector<double> r_all(size_t(n_all) * n_dim);
    std::copy(r_trg.begin(), r_trg.end(), r_all.begin() + dsp[rank]);
#ifdef DMK_HAVE_MPI
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, r_all.data(), cnt.data(), dsp.data(), MPI_DOUBLE, MYCOMM);
#endif

    pdmk_params params = make_tree_params(cfg);
    params.eval_path = cfg.direct_path;
    const int kdim = dmk::get_kernel_output_dim(n_dim, cfg.kernel, params.eval_trg);
    const bool with_normal = needs_normal(cfg.kernel);
    const long n_src = r_src.size() / n_dim;
    constexpr long chunk = 1 << 24;
    std::vector<double> pot_all(size_t(n_all) * kdim, 0.0), part(pot_all.size());
    for (long b = 0; b < n_src; b += chunk) {
        const long n = std::min(chunk, n_src - b);
        const std::vector<double> r(r_src.begin() + b * n_dim, r_src.begin() + (b + n) * n_dim);
        const std::vector<double> q(charges.begin() + b * charge_dim, charges.begin() + (b + n) * charge_dim);
        const std::vector<double> nrm =
            with_normal ? std::vector<double>(normals.begin() + b * n_dim, normals.begin() + (b + n) * n_dim)
                        : std::vector<double>{};
        if (pdmk_direct(self, params, int(n), r.data(), q.data(), nrm.data(), n_all, r_all.data(), nullptr,
                        part.data()) != DMK_SUCCESS)
            throw std::runtime_error(std::string("pdmk_direct failed: ") + pdmk_last_error_message());
        for (size_t i = 0; i < pot_all.size(); ++i)
            pot_all[i] += part[i];
    }

#ifdef DMK_HAVE_MPI
    for (int r = 0; r < np; ++r)
        cnt[r] = n_eval_rank[r] * kdim;
    MPI_Reduce_scatter(MPI_IN_PLACE, pot_all.data(), cnt.data(), MPI_DOUBLE, MPI_SUM, MYCOMM);
#endif
    pot_all.resize(size_t(n_eval) * kdim);
    return pot_all;
}

template <typename Real>
void run_direct(const Config &cfg, int n_dim, int charge_dim, const std::vector<Real> &r_src,
                const std::vector<Real> &charges, const std::vector<Real> &normals, const std::vector<Real> &r_trg,
                std::vector<Real> &pot, bool eval_is_src, int rank, int np) {
    const std::vector<double> pot_d =
        cfg.use_periodic ? periodic_reference(cfg, n_dim, charge_dim, r_src, charges, r_trg, eval_is_src, rank, np)
                         : freespace_reference(cfg, n_dim, charge_dim, r_src, charges, normals, r_trg, rank, np);
    pot.assign(pot_d.begin(), pot_d.end());
}

// Direct reference at the first n_direct source positions, and at target positions if requested.
template <typename Real>
void compute_reference_blocks(const Config &cfg, int charge_dim, const std::vector<Real> &r_src,
                              const std::vector<Real> &charges, const std::vector<Real> &normals,
                              const std::vector<Real> &r_trg, std::vector<Real> &pot_direct_src,
                              std::vector<Real> &pot_direct_trg, int rank, int np) {
    const int n_dim = cfg.n_dim;
    const long n_direct_global = std::min(cfg.n_direct, cfg.n_src);
    const int n_direct_per_rank = local_count(n_direct_global, np, rank);

    if (n_direct_global == cfg.n_src) {
        run_direct(cfg, n_dim, charge_dim, r_src, charges, normals, r_src, pot_direct_src, true, rank, np);
    } else {
        std::vector<Real> r_eval(r_src.begin(), r_src.begin() + size_t(n_direct_per_rank) * n_dim);
        run_direct(cfg, n_dim, charge_dim, r_src, charges, normals, r_eval, pot_direct_src, true, rank, np);
    }

    if (cfg.n_trg > 0) {
        const long n_direct_trg_global = std::min(n_direct_global, cfg.n_trg);
        const int n_direct_trg_per_rank = local_count(n_direct_trg_global, np, rank);
        std::vector<Real> r_eval(r_trg.begin(), r_trg.begin() + size_t(n_direct_trg_per_rank) * n_dim);
        run_direct(cfg, n_dim, charge_dim, r_src, charges, normals, r_eval, pot_direct_trg, false, rank, np);
    }
}

// Each compared point's |computed - reference| and |reference| over the compared components.
struct PointErrors {
    std::vector<double> diff, ref;
};

template <typename Real>
void fill_error_block(const Config &cfg, int pot_dim, const std::vector<Real> &pot, const std::vector<Real> &pot_dir,
                      ErrorBlock &out, int rank, int np, PointErrors *pot_pts = nullptr,
                      PointErrors *grad_pts = nullptr) {
    if (pot.empty() || pot_dir.empty())
        return;
    int n_compare = std::min(int(pot_dir.size()), int(pot.size()));
    n_compare = (n_compare / pot_dim) * pot_dim;
    if (n_compare == 0)
        return;
    std::vector<Real> sub(pot.begin(), pot.begin() + n_compare);
    std::vector<Real> dir_sub(pot_dir.begin(), pot_dir.begin() + n_compare);
    const auto diff = [](PointErrors *e) { return e ? &e->diff : nullptr; };
    const auto ref = [](PointErrors *e) { return e ? &e->ref : nullptr; };
    if (cfg.with_grad) {
        out.pot = compute_error(sub, dir_sub, rank, np, pot_dim, 0, 1, cfg.use_periodic, diff(pot_pts), ref(pot_pts));
        out.grad = compute_error(sub, dir_sub, rank, np, pot_dim, 1, pot_dim, false, diff(grad_pts), ref(grad_pts));
    } else {
        out.pot =
            compute_error(sub, dir_sub, rank, np, pot_dim, 0, pot_dim, cfg.use_periodic, diff(pot_pts), ref(pot_pts));
    }
    out.have = true;
}

void gather_to_root(std::vector<double> &v, [[maybe_unused]] int rank, [[maybe_unused]] int np) {
#ifdef DMK_HAVE_MPI
    const int n = int(v.size());
    std::vector<int> cnt(np), disp(np, 0);
    MPI_Gather(&n, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, MYCOMM);
    for (int i = 1; i < np; ++i)
        disp[i] = disp[i - 1] + cnt[i - 1];
    std::vector<double> all(rank == 0 ? size_t(disp[np - 1] + cnt[np - 1]) : 0);
    MPI_Gatherv(v.data(), n, MPI_DOUBLE, all.data(), cnt.data(), disp.data(), MPI_DOUBLE, 0, MYCOMM);
    v.swap(all);
#endif
}

// Per-point error quantiles: |d| / |ref|, the relative force error of particle codes (jz-fmm,
// Bonsai), and |d| / rms|ref|, which stays meaningful where signed charges nearly cancel the field.
// No colon, so CSV readers keep it a comment.
void print_error_distribution(const std::string &label, const PointErrors &e, std::ostream &os) {
    if (e.diff.empty())
        return;
    double ref2 = 0.0;
    for (double r : e.ref)
        ref2 += r * r;
    const double rms = std::sqrt(ref2 / e.ref.size());
    std::vector<double> rel, nrm;
    for (size_t i = 0; i < e.diff.size(); ++i) {
        if (e.ref[i] > 0.0)
            rel.push_back(e.diff[i] / e.ref[i]);
        nrm.push_back(e.diff[i] / rms);
    }
    const auto quantiles = [&os](std::vector<double> &v, const char *name) {
        if (v.empty())
            return;
        std::sort(v.begin(), v.end());
        os << " " << name;
        for (const char *p : {"50", "90", "99", "99.9", "99.99"})
            os << " p" << p << "=" << v[std::max<size_t>(1, size_t(std::ceil(std::atof(p) / 100 * v.size()))) - 1];
        os << " max=" << v.back();
    };
    os << "# err_dist " << label << " n=" << e.diff.size();
    quantiles(rel, "rel");
    os << " |";
    quantiles(nrm, "rms");
    os << "\n";
}

// Bracket the timed loop on the GPU path, so `nsys/ncu -c cudaProfilerApi` excludes setup and warmup.
void profiler_start([[maybe_unused]] const Config &cfg) {
#ifdef DMK_GPU_OFFLOAD
    if (cfg.eval_path == DMK_EVAL_PATH_GPU)
        dmk::gpu::gpuProfilerStart();
#endif
}

void profiler_stop([[maybe_unused]] const Config &cfg) {
#ifdef DMK_GPU_OFFLOAD
    if (cfg.eval_path == DMK_EVAL_PATH_GPU)
        dmk::gpu::gpuProfilerStop();
#endif
}

// Setup shared by the DMK and DIRECT benchmarks: per-rank inputs (optionally page-locked), the
// kernel parameters, and the untimed direct reference the error columns are formed against.
template <typename Real>
struct BenchProblem {
    int rank = 0, np = 1, n_threads = 1;
    pdmk_params params{};
    int charge_dim = 0, pot_dim = 0;
    int n_src_per_rank = 0, n_trg_per_rank = 0;
    bool with_trg = false;

    std::vector<Real> r_src, r_trg, charges, normals;
    std::vector<Real> pot_direct_src, pot_direct_trg;
    std::unique_ptr<PinnedBuffer<Real>> pin_r_src, pin_r_trg, pin_charges, pin_normals;

    explicit BenchProblem(const Config &cfg) {
#ifdef DMK_HAVE_MPI
        MPI_Comm_rank(MYCOMM, &rank);
        MPI_Comm_size(MYCOMM, &np);
#endif
        n_threads = MY_OMP_GET_MAX_THREADS();

        params = make_tree_params(cfg);
        charge_dim = dmk::get_kernel_input_dim(cfg.n_dim, params.kernel);
        pot_dim = dmk::get_kernel_output_dim(cfg.n_dim, cfg.kernel, params.eval_src);
        n_src_per_rank = local_count(cfg.n_src, np, rank);
        n_trg_per_rank = local_count(cfg.n_trg, np, rank);
        with_trg = cfg.n_trg > 0;

        generate_local<Real>(cfg.n_dim, charge_dim, cfg.n_src, cfg.n_trg, cfg.dist, r_src, r_trg, charges, normals,
                             cfg.seed, cfg.use_periodic, cfg.equal_charges, rank, np);
        // Page-lock after generation: the buffers must exist before gpuHostRegister sees them.
        pin_r_src = std::make_unique<PinnedBuffer<Real>>(r_src, cfg.pin_host);
        pin_r_trg = std::make_unique<PinnedBuffer<Real>>(r_trg, cfg.pin_host);
        pin_charges = std::make_unique<PinnedBuffer<Real>>(charges, cfg.pin_host);
        pin_normals = std::make_unique<PinnedBuffer<Real>>(normals, cfg.pin_host);
    }

    void compute_references(const Config &cfg) {
        if (cfg.n_direct <= 0 || !pot_direct_src.empty())
            return;
        compute_reference_blocks(cfg, charge_dim, r_src, charges, normals, r_trg, pot_direct_src, pot_direct_trg, rank,
                                 np);
    }

    // Error blocks vs the reference plus the CSV row. No trailing newline: callers may append
    // their own columns to the row.
    void report_eval_row(const Config &cfg, const TimingResult &t, const std::vector<Real> &pot_src,
                         const std::vector<Real> &pot_trg) const {
        ErrorBlock src_err, trg_err;
        fill_error_block(cfg, pot_dim, pot_src, pot_direct_src, src_err, rank, np);
        if (with_trg)
            fill_error_block(cfg, pot_dim, pot_trg, pot_direct_trg, trg_err, rank, np);
        if (rank == 0)
            print_csv_row(t, src_err, with_trg ? &trg_err : nullptr, cfg.with_grad, std::cout);
    }

    // Per-point error quantiles to stdout, and with --err-dump every point's errors to
    // <err_dump>_<set>.txt.
    void report_error_distribution(const Config &cfg, const std::vector<Real> &pot_src,
                                   const std::vector<Real> &pot_trg) const {
        const auto one = [&](const std::vector<Real> &pot, const std::vector<Real> &dir, const std::string &set) {
            ErrorBlock b;
            PointErrors pe, ge;
            fill_error_block(cfg, pot_dim, pot, dir, b, rank, np, &pe, cfg.with_grad ? &ge : nullptr);
            for (auto *v : {&pe.diff, &pe.ref, &ge.diff, &ge.ref})
                gather_to_root(*v, rank, np);
            if (rank != 0 || !b.have)
                return;
            print_error_distribution(cfg.with_grad ? set + " pot" : set, pe, std::cout);
            if (cfg.with_grad)
                print_error_distribution(set + " grad", ge, std::cout);
            if (cfg.err_dump.empty())
                return;
            std::ofstream f(cfg.err_dump + "_" + set + ".txt");
            f << (cfg.with_grad ? "# pot_diff pot_ref grad_diff grad_ref\n" : "# diff ref\n") << std::setprecision(9);
            for (size_t i = 0; i < pe.diff.size(); ++i) {
                f << pe.diff[i] << " " << pe.ref[i];
                if (cfg.with_grad)
                    f << " " << ge.diff[i] << " " << ge.ref[i];
                f << "\n";
            }
        };
        one(pot_src, pot_direct_src, "src");
        if (with_trg)
            one(pot_trg, pot_direct_trg, "trg");
    }

    // Top-N worst points per block against the reference, to stderr.
    void report_outliers(const Config &cfg, const std::vector<Real> &pot_src, const std::vector<Real> &pot_trg) const {
        const int n_show = cfg.n_show_outliers;
        const int n_dim = cfg.n_dim;
        const std::vector<Real> empty_charges;
        print_outliers(pot_src, pot_direct_src, r_src, r_src, /*same_set=*/true, charges, charge_dim, n_dim, pot_dim, 0,
                       cfg.with_grad ? 1 : pot_dim, n_show, "src pot", rank, std::cerr);
        if (cfg.with_grad)
            print_outliers(pot_src, pot_direct_src, r_src, r_src, /*same_set=*/true, charges, charge_dim, n_dim,
                           pot_dim, 1, pot_dim, n_show, "src grad", rank, std::cerr);
        if (with_trg) {
            print_outliers(pot_trg, pot_direct_trg, r_trg, r_src, /*same_set=*/false, empty_charges, 0, n_dim, pot_dim,
                           0, cfg.with_grad ? 1 : pot_dim, n_show, "trg pot", rank, std::cerr);
            if (cfg.with_grad)
                print_outliers(pot_trg, pot_direct_trg, r_trg, r_src, /*same_set=*/false, empty_charges, 0, n_dim,
                               pot_dim, 1, pot_dim, n_show, "trg grad", rank, std::cerr);
        }
    }
};

// Pre-sized, page-locked output buffers: the registration has to outlive every run, and pre-sizing
// keeps a reallocation out of each timed iteration.
template <typename Real>
struct PotBuffers {
    std::vector<Real> src, trg;
    std::unique_ptr<PinnedBuffer<Real>> pin_src, pin_trg;

    PotBuffers(const Config &cfg, const BenchProblem<Real> &pb) {
        src.resize(size_t(pb.n_src_per_rank) * pb.pot_dim);
        trg.resize(size_t(pb.n_trg_per_rank) * pb.pot_dim);
        pin_src = std::make_unique<PinnedBuffer<Real>>(src, cfg.pin_host);
        pin_trg = std::make_unique<PinnedBuffer<Real>>(trg, cfg.pin_host);
    }
};

template <typename Real>
void run_dmk_benchmark(Config cfg) {
    BenchProblem<Real> pb(cfg);

    const int n_dim = cfg.n_dim;
    const long n_src = cfg.n_src;
    const long n_trg = cfg.n_trg;

    // EwaldRef's 2D log split carries no self term, so it is only exact at points that are not
    // sources; this driver always verifies at sources.
    if (cfg.use_periodic && cfg.kernel == DMK_LAPLACE && n_dim == 2 && cfg.n_direct > 0) {
        if (pb.rank == 0)
            std::cout << "# note: periodic laplace in 2D has no independent reference; errors reported as nan\n";
        cfg.n_direct = 0;
    }

    // --device: inputs and results live in device memory, uploaded once here, so the timed calls carry
    // no host transfers. Results come back untimed for the error columns.
    const Real *r_src = pb.r_src.data(), *r_trg = pb.with_trg ? pb.r_trg.data() : nullptr;
    const Real *charges = pb.charges.data(), *normals = pb.normals.data();
#ifdef DMK_GPU_OFFLOAD
    dmk::gpu::helpers::DeviceBuffer<Real> d_r_src, d_r_trg, d_charges, d_normals;
    if (cfg.device_arrays) {
        pb.params.memory_space = DMK_MEMORY_DEVICE;
        d_r_src.upload(pb.r_src.data(), pb.r_src.size());
        d_r_trg.upload(pb.r_trg.data(), pb.r_trg.size());
        d_charges.upload(pb.charges.data(), pb.charges.size());
        d_normals.upload(pb.normals.data(), pb.normals.size());
        r_src = d_r_src.data();
        r_trg = pb.with_trg ? d_r_trg.data() : nullptr;
        charges = d_charges.data();
        normals = d_normals.data();
    }
#else
    if (cfg.device_arrays)
        throw std::runtime_error("--device needs a DMK_GPU_OFFLOAD build");
#endif

    auto create_tree = [&]() -> pdmk_tree {
        pdmk_tree tree;
        if constexpr (std::is_same_v<Real, float>)
            tree = pdmk_tree_createf(MYCOMM, pb.params, pb.n_src_per_rank, r_src, charges, normals, pb.n_trg_per_rank,
                                     r_trg);
        else
            tree = pdmk_tree_create(MYCOMM, pb.params, pb.n_src_per_rank, r_src, charges, normals, pb.n_trg_per_rank,
                                    r_trg);
        if (!tree)
            throw std::runtime_error(pdmk_last_error_message());
        return tree;
    };

    if (cfg.bench_build) {
        if (pb.rank == 0) {
            print_dmk_config_comment(cfg, pb.np, pb.n_threads, std::cout);
            print_build_csv_header(std::cout);
            std::cout << std::flush;
        }
        for (int run = 0; run < cfg.n_runs; ++run) {
            sctl::Profile::reset();
#ifdef DMK_HAVE_MPI
            MPI_Barrier(MYCOMM);
#endif
            double st = MY_OMP_GET_WTIME();
            pdmk_tree tree = create_tree();
            double ft = MY_OMP_GET_WTIME();
            pdmk_tree_destroy(tree);

            TimingResult t = make_timing(ft - st, n_src, pb.n_src_per_rank, pb.n_threads);

            if (run == 0) {
                if (pb.rank == 0)
                    std::cout << ",";
                pdmk_print_profile_data(MYCOMM, 'h');
                if (pb.rank == 0)
                    std::cout << "\n";
            }

            if (pb.rank == 0) {
                print_build_csv_row(t, std::cout);
                std::cout << ",";
            }
            pdmk_print_profile_data(MYCOMM, 'c');
            if (pb.rank == 0)
                std::cout << "\n" << std::flush;
        }
    }

    pdmk_tree tree = nullptr;
    if (cfg.bench_update_charges || cfg.bench_update_points || cfg.bench_eval)
        tree = create_tree();

    if (cfg.bench_update_charges) {
        if (pb.rank == 0) {
            if (!cfg.bench_build)
                print_dmk_config_comment(cfg, pb.np, pb.n_threads, std::cout);
            print_update_csv_header(std::cout, "update");
            std::cout << std::flush;
        }
        for (int run = 0; run < cfg.n_runs; ++run) {
            sctl::Profile::reset();
            const Real *normal_ptr = (cfg.kernel == DMK_STRESSLET) ? normals : nullptr;
            double dt = run_update_charges<Real>(tree, charges, normal_ptr);
            TimingResult t = make_timing(dt, n_src, pb.n_src_per_rank, pb.n_threads);

            if (run == 0) {
                if (pb.rank == 0)
                    std::cout << ",";
                pdmk_print_profile_data(MYCOMM, 'h');
                if (pb.rank == 0)
                    std::cout << "\n";
            }

            if (pb.rank == 0) {
                print_update_csv_row(t, std::cout);
                std::cout << ",";
            }
            pdmk_print_profile_data(MYCOMM, 'c');
            if (pb.rank == 0)
                std::cout << "\n" << std::flush;
        }
    }

    if (cfg.bench_update_points) {
        if (pb.rank == 0) {
            if (!cfg.bench_build && !cfg.bench_update_charges)
                print_dmk_config_comment(cfg, pb.np, pb.n_threads, std::cout);
            print_update_csv_header(std::cout, "update_points");
            std::cout << std::flush;
        }
        for (int run = 0; run < cfg.n_runs; ++run) {
            sctl::Profile::reset();
            double dt =
                run_update_points<Real>(tree, pb.n_src_per_rank, r_src, charges, normals, pb.n_trg_per_rank, r_trg);
            TimingResult t = make_timing(dt, n_src, pb.n_src_per_rank, pb.n_threads);

            if (run == 0) {
                if (pb.rank == 0)
                    std::cout << ",";
                pdmk_print_profile_data(MYCOMM, 'h');
                if (pb.rank == 0)
                    std::cout << "\n";
            }

            if (pb.rank == 0) {
                print_update_csv_row(t, std::cout);
                std::cout << ",";
            }
            pdmk_print_profile_data(MYCOMM, 'c');
            if (pb.rank == 0)
                std::cout << "\n" << std::flush;
        }
    }

    if (!cfg.bench_eval) {
        if (tree)
            pdmk_tree_destroy(tree);
        return;
    }

    // Untimed direct reference at source positions, and at target positions if requested.
    pb.compute_references(cfg);

#ifdef DMK_HAVE_MPI
    MPI_Barrier(MYCOMM);
#endif

    if (pb.rank == 0) {
        if (!cfg.bench_build && !cfg.bench_update_charges && !cfg.bench_update_points)
            print_dmk_config_comment(cfg, pb.np, pb.n_threads, std::cout);
        print_csv_header(std::cout, cfg.with_grad, pb.with_trg);
        std::cout << std::flush;
    }

    PotBuffers<Real> pot(cfg, pb);
    Real *pot_src = pot.src.data(), *pot_trg = pb.n_trg_per_rank > 0 ? pot.trg.data() : nullptr;
#ifdef DMK_GPU_OFFLOAD
    dmk::gpu::helpers::DeviceBuffer<Real> d_pot_src, d_pot_trg;
    if (cfg.device_arrays) {
        d_pot_src.resize(pot.src.size());
        d_pot_trg.resize(pot.trg.size());
        pot_src = d_pot_src.data();
        pot_trg = pb.n_trg_per_rank > 0 ? d_pot_trg.data() : nullptr;
    }
#endif
    profiler_start(cfg);
    for (int run = 0; run < cfg.n_runs; ++run) {
        sctl::Profile::reset();
        const double dt = run_dmk<Real>(tree, pot_src, pot_trg);
#ifdef DMK_GPU_OFFLOAD
        if (cfg.device_arrays) {
            DMK_CHECK_GPU(dmk::gpu::gpuMemcpy(pot.src.data(), d_pot_src.data(), d_pot_src.size_bytes(),
                                              dmk::gpu::gpuMemcpyDeviceToHost));
            if (d_pot_trg.size())
                DMK_CHECK_GPU(dmk::gpu::gpuMemcpy(pot.trg.data(), d_pot_trg.data(), d_pot_trg.size_bytes(),
                                                  dmk::gpu::gpuMemcpyDeviceToHost));
        }
#endif
        const TimingResult t = make_timing(dt, n_src + n_trg, pb.n_src_per_rank + pb.n_trg_per_rank, pb.n_threads);

        if (run == 0) {
            if (pb.rank == 0)
                std::cout << ",";
            pdmk_print_profile_data(MYCOMM, 'h');
            if (pb.rank == 0)
                std::cout << "\n";
            pb.report_outliers(cfg, pot.src, pot.trg);
        }

        pb.report_eval_row(cfg, t, pot.src, pot.trg);
        if (pb.rank == 0)
            std::cout << ",";
        pdmk_print_profile_data(MYCOMM, 'c');
        if (pb.rank == 0)
            std::cout << std::endl << std::flush;
    }
    profiler_stop(cfg);
    pb.report_error_distribution(cfg, pot.src, pot.trg);

    pdmk_tree_destroy(tree);
}

// ---------------------------------------------------------------------------
// Direct (all-pairs) sum
// ---------------------------------------------------------------------------

template <typename Real>
void direct_eval(const pdmk_params &params, int n_src, const std::vector<Real> &r_src, const std::vector<Real> &charges,
                 const std::vector<Real> &normals, int n_trg, const Real *r_trg, Real *pot_src, Real *pot_trg) {
    dmk_error rc;
    if constexpr (std::is_same_v<Real, float>)
        rc = pdmk_directf(MYCOMM, params, n_src, r_src.data(), charges.data(), normals.data(), n_trg, r_trg, pot_src,
                          pot_trg);
    else
        rc = pdmk_direct(MYCOMM, params, n_src, r_src.data(), charges.data(), normals.data(), n_trg, r_trg, pot_src,
                         pot_trg);
    if (rc != DMK_SUCCESS)
        throw std::runtime_error(std::string("pdmk_direct failed: ") + pdmk_last_error_message());
}

template <typename Real>
void run_direct_benchmark(Config cfg) {
    BenchProblem<Real> pb(cfg);

    // Untimed warm-up: the first GPU call compiles the kernel. A few targets suffice to pay for that.
    const int n_warm = std::min(pb.n_src_per_rank, 64);
    std::vector<Real> pot_warm(size_t(n_warm) * pb.pot_dim);
    direct_eval<Real>(pb.params, pb.n_src_per_rank, pb.r_src, pb.charges, pb.normals, n_warm, pb.r_src.data(), nullptr,
                      pot_warm.data());

    pb.compute_references(cfg);

    if (pb.rank == 0) {
        print_dmk_config_comment(cfg, pb.np, pb.n_threads, std::cout);
        print_csv_header(std::cout, cfg.with_grad, pb.with_trg, "direct");
        std::cout << "\n" << std::flush;
    }

    PotBuffers<Real> pot(cfg, pb);
    profiler_start(cfg);
    for (int run = 0; run < cfg.n_runs; ++run) {
#ifdef DMK_HAVE_MPI
        MPI_Barrier(MYCOMM);
#endif
        const double st = MY_OMP_GET_WTIME();
        direct_eval<Real>(pb.params, pb.n_src_per_rank, pb.r_src, pb.charges, pb.normals, pb.n_trg_per_rank,
                          pb.r_trg.data(), pot.src.data(), pb.with_trg ? pot.trg.data() : nullptr);
        const double dt = MY_OMP_GET_WTIME() - st;
        pb.report_eval_row(cfg,
                           make_timing(dt, cfg.n_src + cfg.n_trg, pb.n_src_per_rank + pb.n_trg_per_rank, pb.n_threads),
                           pot.src, pot.trg);
        if (pb.rank == 0)
            std::cout << std::endl;
        if (run == 0)
            pb.report_outliers(cfg, pot.src, pot.trg);
    }
    profiler_stop(cfg);
    pb.report_error_distribution(cfg, pot.src, pot.trg);
}

// ---------------------------------------------------------------------------
// ESP
// ---------------------------------------------------------------------------

inline dmk_eval_type esp_pot_eval_type(dmk_ikernel k) { return is_velocity_kernel(k) ? DMK_VELOCITY : DMK_POTENTIAL; }

pdmk_esp_params make_params(const Config &cfg, double r_c, dmk_eval_type eval_type, dmk_eval_path eval_path) {
    pdmk_esp_params params{};
    params.r_c = r_c;
    params.eps = cfg.eps;
    params.n_dim = cfg.n_dim;
    params.kernel = cfg.kernel;
    if (cfg.kernel == DMK_YUKAWA)
        params.fparam = cfg.fparam;
    params.log_level = cfg.log_level;
    params.eval_type = eval_type;
    params.sigma = cfg.sigma;
    params.use_periodic = cfg.use_periodic;
    params.freespace_pad = cfg.freespace_pad;
    params.esp_flags = cfg.esp_flags;
    params.esp_bins = cfg.esp_bins;
    params.esp_stile = cfg.esp_stile;
    params.eval_path = eval_path;
    params.gpu_device_id = cfg.gpu_device_id;
    return params;
}

std::string sr_summary(uint32_t esp_flags, int esp_bins, int esp_stile) {
    const bool n3l = esp_flags & DMK_ESP_N3L;
    const bool prune_source = esp_flags & DMK_ESP_PRUNE_SOURCE;
    const bool prune_tile = esp_flags & DMK_ESP_PRUNE_TILE;
    const bool morton = esp_flags & DMK_ESP_MORTON;
    std::string method = n3l ? "n3l" : prune_source ? "prune_source" : prune_tile ? "prune_tile" : "dense";
    std::string s = method + (morton ? " morton" : " bins=" + std::to_string(esp_bins));
    if (esp_stile > 0)
        s += " stile=" + std::to_string(esp_stile);
    return s;
}

template <typename Real>
pdmk_esp_plan esp_plan_create(pdmk_esp_params params) {
    pdmk_esp_plan plan;
    if constexpr (std::is_same_v<Real, float>)
        plan = pdmk_esp_plan_createf(nullptr, params);
    else
        plan = pdmk_esp_plan_create(nullptr, params);
    if (!plan) {
        std::cerr << "pdmk_esp_plan_create failed: " << pdmk_last_error_message() << "\n";
        std::exit(1);
    }
    return plan;
}

template <typename Real>
void esp_eval(pdmk_esp_plan plan, int n, const Real *r_src, const Real *charges, const Real *normal, Real *pot_src) {
    dmk_error rc;
    if constexpr (std::is_same_v<Real, float>)
        rc = pdmk_esp_evalf(nullptr, plan, n, r_src, charges, normal, pot_src);
    else
        rc = pdmk_esp_eval(nullptr, plan, n, r_src, charges, normal, pot_src);
    if (rc != DMK_SUCCESS) {
        std::cerr << "pdmk_esp_eval failed with rc=" << rc << ": " << pdmk_last_error_message() << "\n";
        std::exit(1);
    }
}

template <typename Real>
void esp_plan_destroy(pdmk_esp_plan plan) {
    if constexpr (std::is_same_v<Real, float>)
        pdmk_esp_plan_destroyf(plan);
    else
        pdmk_esp_plan_destroy(plan);
}

// Reference potential at the first n_direct sources, self-interaction excluded. False if this
// configuration has no self-contained reference.
bool compute_reference(const Config &cfg, int n, const std::vector<double> &r_src_d,
                       const std::vector<double> &charges_d, const std::vector<double> &normals_d,
                       std::vector<double> &ref) {
    const int nd = cfg.n_dim;
    const int n_cmp = std::min<long>(cfg.n_direct, n);
    constexpr double L = 1.0; // the unit box; pbc_ref and the image sum still take it explicitly

    if (!cfg.use_periodic) {
        const dmk_eval_type et = esp_pot_eval_type(cfg.kernel);
        const int out_dim = dmk::get_kernel_output_dim(nd, cfg.kernel, et);
        ref.assign(size_t(n_cmp) * out_dim, 0.0);
        std::cout << "# verify: free-space direct reference for first " << n_cmp << " of " << n << " points...\n"
                  << std::flush;
        auto fn = dmk::get_direct_evaluator<double>(cfg.kernel, et, nd, cfg.fparam);
        fn(n, r_src_d.data(), charges_d.data(), needs_normal(cfg.kernel) ? normals_d.data() : nullptr, n_cmp,
           r_src_d.data(), ref.data());
        return true;
    }

    if (cfg.kernel == DMK_LAPLACE && nd == 2) {
        std::cout << "# verify: skipping accuracy check for 2D Laplace (log gauge/self is validated in "
                     "test_esp.cpp, not self-contained here)\n"
                  << std::flush;
        return false;
    }

    ref.assign(n_cmp, 0.0);
    std::cout << "# verify: computing reference for first " << n_cmp << " of " << n << " points...\n" << std::flush;

    if (cfg.kernel == DMK_YUKAWA) {
        const double lambda = cfg.fparam;
        const int n_img = std::max(2, int(std::ceil(21.0 / (lambda * L)))); // exp(-lambda*n_img*L) ~ 1e-9
        const int mz_lo = nd == 3 ? -n_img : 0, mz_hi = nd == 3 ? n_img : 0;
#pragma omp parallel for
        for (int i = 0; i < n_cmp; ++i) {
            double pot = 0.0;
            for (int j = 0; j < n; ++j)
                for (int mx = -n_img; mx <= n_img; ++mx)
                    for (int my = -n_img; my <= n_img; ++my)
                        for (int mz = mz_lo; mz <= mz_hi; ++mz) {
                            const double d0 = r_src_d[i * nd + 0] - r_src_d[j * nd + 0] - mx * L;
                            const double d1 = r_src_d[i * nd + 1] - r_src_d[j * nd + 1] - my * L;
                            double r2 = d0 * d0 + d1 * d1;
                            if (nd == 3) {
                                const double d2 = r_src_d[i * nd + 2] - r_src_d[j * nd + 2] - mz * L;
                                r2 += d2 * d2;
                            }
                            if (r2 > 1e-28) {
                                const double r = std::sqrt(r2);
                                pot += charges_d[j] * std::exp(-lambda * r) / r;
                            }
                        }
            ref[i] = pot;
        }
    } else {
        dmk::pbc_ref::EwaldRef ewald(cfg.kernel, nd, n, r_src_d.data(), charges_d.data(), L, 15.0 / L);
#pragma omp parallel for
        for (int i = 0; i < n_cmp; ++i) {
            double pot;
            ewald.eval(&r_src_d[i * nd], i, pot, nullptr);
            ref[i] = pot;
        }
    }
    return true;
}

void print_esp_config(const Config &cfg, int n_threads, std::ostream &os) {
    os << "# n_src:       " << cfg.n_src << "\n"
       << "# n_dim:       " << cfg.n_dim << "\n"
       << "# r_c:         " << cfg.r_c << "\n"
       << "# eps:         " << cfg.eps << "\n"
       << "# kernel:      " << dmk::util::to_string(cfg.kernel) << "\n"
       << "# fparam:      " << cfg.fparam << "\n"
       << "# sigma:       " << cfg.sigma << "\n"
       << "# boundary:    " << (cfg.use_periodic ? "periodic" : "free-space") << "\n"
       << "# dist:        " << int(cfg.dist) << "\n"
       << "# seed:        " << cfg.seed << "\n"
       << "# n_runs:      " << cfg.n_runs << "\n"
       << "# n_direct:    " << cfg.n_direct << "\n"
       << "# prec:        " << (cfg.prec == 'd' ? "double" : "float") << "\n"
       << "# eval_path:   " << (cfg.eval_path == DMK_EVAL_PATH_GPU ? "gpu" : "cpu") << "\n"
       << "# bench_plan:  " << (cfg.bench_plan ? "true" : "false") << "\n"
       << "# bench_grad:  " << (cfg.bench_grad ? "true" : "false") << "\n"
       << "# check_grad:  " << (cfg.check_grad ? "true" : "false") << "\n"
       << "# log_level:   " << cfg.log_level << "\n"
       << "# short_range: " << sr_summary(cfg.esp_flags, cfg.esp_bins, cfg.esp_stile) << "\n"
       << "# omp_threads: " << n_threads << "\n"
       << "# pin_host:    " << cfg.pin_host << "\n";
    if (cfg.eval_path == DMK_EVAL_PATH_GPU)
        os << "# gpu_device:  " << cfg.gpu_device_id << "\n"
           << "# cpu_baseline:" << (cfg.skip_cpu_baseline ? "false" : "true") << "\n";
}

// Picks the r_c with the smallest l2_rel_err against the reference. Always sweeps on the CPU: this
// is an accuracy choice, not a speed one.
void init_sensible_defaults(Config &cfg, const std::vector<double> &r_src_d, const std::vector<double> &charges_d,
                            const std::vector<double> &normals_d, const std::vector<double> &ref, bool have_ref) {
    if (cfg.r_c != -1.0)
        return;

    const std::vector<double> rc_candidates = {0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.10, 0.12};

    if (!have_ref) {
        cfg.r_c = rc_candidates[rc_candidates.size() / 2];
        std::cout << "# init_sensible_defaults: no reference, defaulting to r_c=" << cfg.r_c << "\n" << std::flush;
        return;
    }

    const dmk_eval_type et = esp_pot_eval_type(cfg.kernel);
    const int out_dim = dmk::get_kernel_output_dim(cfg.n_dim, cfg.kernel, et);
    const int input_dim = dmk::get_kernel_input_dim(cfg.n_dim, cfg.kernel);
    const int n = static_cast<int>(charges_d.size()) / input_dim;
    const double *normal = needs_normal(cfg.kernel) ? normals_d.data() : nullptr;
    double best_l2 = std::numeric_limits<double>::max();
    for (double rc : rc_candidates) {
        pdmk_esp_params params = make_params(cfg, rc, et, DMK_EVAL_PATH_CPU);
        pdmk_esp_plan plan = esp_plan_create<double>(params);
        std::vector<double> pot(size_t(n) * out_dim);
        esp_eval<double>(plan, n, r_src_d.data(), charges_d.data(), normal, pot.data());
        const double l2 = l2_rel_err(std::span<const double>(pot), ref);
        esp_plan_destroy<double>(plan);

        if (l2 < best_l2) {
            best_l2 = l2;
            cfg.r_c = rc;
        }
    }

    std::cout << "# init_sensible_defaults: selected r_c=" << cfg.r_c << " (l2_rel_err=" << best_l2 << ")\n"
              << std::flush;
}

// The FD step depends on the eval path: cuFINUFFT's plan tolerance puts a noise floor under the GPU
// potential, so there the step needs step^2 << eps/step, i.e. step ~ eps^(1/3), far larger than the
// CPU's 1e-12.
double check_grad_fd(const std::vector<double> &pot_src_grad, const std::vector<double> &r_src_d,
                     const std::vector<double> &charges_d, pdmk_esp_params params, double eps, int n_sample = 20) {
    const int n = static_cast<int>(charges_d.size());
    const int nd = params.n_dim;
    const int out_dim = 1 + nd;
    n_sample = std::min(n_sample, n);
    const double step = (params.eval_path == DMK_EVAL_PATH_GPU) ? std::cbrt(eps) : 1e-12;

    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), std::default_random_engine(123));
    idx.resize(n_sample);

    params.eval_type = DMK_POTENTIAL;
    pdmk_esp_plan plan = esp_plan_create<double>(params);

    std::vector<double> r_pert = r_src_d;
    std::vector<double> pot(n);
    double err2 = 0, ref2 = 0;
    for (int i : idx) {
        for (int a = 0; a < nd; ++a) {
            r_pert[nd * i + a] = r_src_d[nd * i + a] + step;
            esp_eval<double>(plan, n, r_pert.data(), charges_d.data(), nullptr, pot.data());
            double pot_plus = pot[i];

            r_pert[nd * i + a] = r_src_d[nd * i + a] - step;
            esp_eval<double>(plan, n, r_pert.data(), charges_d.data(), nullptr, pot.data());
            double pot_minus = pot[i];

            r_pert[nd * i + a] = r_src_d[nd * i + a];

            const double g_ref = (pot_plus - pot_minus) / (2.0 * step);
            const double diff = pot_src_grad[i * out_dim + 1 + a] - g_ref;
            err2 += diff * diff;
            ref2 += g_ref * g_ref;
        }
    }

    esp_plan_destroy<double>(plan);
    return std::sqrt(err2 / ref2);
}

template <typename Real>
void warmup(const Config &cfg) {
    constexpr int nw = 100'000;
    const int input_dim = dmk::get_kernel_input_dim(cfg.n_dim, cfg.kernel);
    const dmk_eval_type et = esp_pot_eval_type(cfg.kernel);
    const int out_dim = dmk::get_kernel_output_dim(cfg.n_dim, cfg.kernel, et);
    std::vector<Real> r_w, r_trg_w, q_w, nrm_w;
    generate_local<Real>(cfg.n_dim, input_dim, nw, 0, cfg.dist, r_w, r_trg_w, q_w, nrm_w, cfg.seed, cfg.use_periodic,
                         cfg.equal_charges, 0, 1);
    if (!needs_normal(cfg.kernel))
        nrm_w.clear();
    pdmk_esp_params params = make_params(cfg, cfg.r_c, et, cfg.eval_path);
    pdmk_esp_plan plan = esp_plan_create<Real>(params);
    std::vector<Real> pot(size_t(nw) * out_dim);
    esp_eval<Real>(plan, nw, r_w.data(), q_w.data(), nrm_w.empty() ? nullptr : nrm_w.data(), pot.data());
    esp_plan_destroy<Real>(plan);
}

template <typename Real>
void run_esp_phase(const Config &cfg, int n, const std::vector<Real> &r_src, const std::vector<Real> &charges,
                   const std::vector<Real> &normals, const std::vector<double> &ref, bool have_ref,
                   dmk_eval_type eval_type, const char *phase_name) {
    const int out_dim = dmk::get_kernel_output_dim(cfg.n_dim, cfg.kernel, eval_type);
    const Real *normal = normals.empty() ? nullptr : normals.data();
    const bool on_gpu = cfg.eval_path == DMK_EVAL_PATH_GPU;
    const bool want_cpu_baseline = on_gpu && !cfg.skip_cpu_baseline;

    pdmk_esp_plan plan = esp_plan_create<Real>(make_params(cfg, cfg.r_c, eval_type, cfg.eval_path));

    std::vector<Real> pot(size_t(n) * out_dim);
    const PinnedBuffer<Real> pin_pot(pot, cfg.pin_host);

    double cpu_time = std::numeric_limits<double>::quiet_NaN();
    std::vector<Real> cpu_pot;
    if (want_cpu_baseline) {
        pdmk_esp_plan cpu_plan = esp_plan_create<Real>(make_params(cfg, cfg.r_c, eval_type, DMK_EVAL_PATH_CPU));
        cpu_pot.resize(size_t(n) * out_dim);
        const double t0 = MY_OMP_GET_WTIME();
        esp_eval<Real>(cpu_plan, n, r_src.data(), charges.data(), normal, cpu_pot.data());
        const double t1 = MY_OMP_GET_WTIME();
        cpu_time = t1 - t0;
        esp_plan_destroy<Real>(cpu_plan);
        std::cout << "# cpu_baseline_time (" << phase_name << "): " << cpu_time << " s (" << n / cpu_time << " pts/s)\n"
                  << std::flush;
    }

    esp_eval<Real>(plan, n, r_src.data(), charges.data(), normal, pot.data());

    const bool report_ref = eval_type == esp_pot_eval_type(cfg.kernel);
    const bool report_cpu = !cpu_pot.empty() && eval_type == DMK_POTENTIAL;

    std::cout << "# phase: " << phase_name << "\n";
    std::cout << "run,total_time,pts_per_s";
    if (report_ref)
        std::cout << ",l2_rel_err";
    if (report_cpu)
        std::cout << ",l2_rel_err_vs_cpu";
    std::cout << ",";
    pdmk_print_profile_data(nullptr, 'h');
    std::cout << "\n" << std::flush;

    profiler_start(cfg);
    double gpu_time_sum = 0;
    for (int run = 0; run < cfg.n_runs; ++run) {
        sctl::Profile::reset();
        const double t0 = MY_OMP_GET_WTIME();
        esp_eval<Real>(plan, n, r_src.data(), charges.data(), normal, pot.data());
        const double t1 = MY_OMP_GET_WTIME();
        gpu_time_sum += t1 - t0;

        std::cout << run << "," << (t1 - t0) << "," << n / (t1 - t0);
        if (report_ref)
            std::cout << ","
                      << (have_ref ? l2_rel_err(std::span<const Real>(pot), ref)
                                   : std::numeric_limits<double>::quiet_NaN());
        if (report_cpu)
            std::cout << "," << l2_rel_err_gauged(pot, cpu_pot);
        std::cout << ",";
        pdmk_print_profile_data(nullptr, 'c');
        std::cout << "\n" << std::flush;
    }
    profiler_stop(cfg);

    if (want_cpu_baseline) {
        const double gpu_time_avg = gpu_time_sum / cfg.n_runs;
        std::cout << "# speedup (" << phase_name << ", cpu_baseline / gpu_avg): " << (cpu_time / gpu_time_avg) << "\n"
                  << std::flush;
    }

    esp_plan_destroy<Real>(plan);
}

template <typename Real>
void run_esp_plan_bench(const Config &cfg, int n, dmk_eval_type eval_type) {
    std::cout << "# phase: plan_create\n" << "run,plan_time,pts_per_s\n" << std::flush;
    for (int run = 0; run < cfg.n_runs; ++run) {
        const double t0 = MY_OMP_GET_WTIME();
        pdmk_esp_plan plan = esp_plan_create<Real>(make_params(cfg, cfg.r_c, eval_type, cfg.eval_path));
        const double t1 = MY_OMP_GET_WTIME();
        esp_plan_destroy<Real>(plan);
        std::cout << run << "," << (t1 - t0) << "," << n / (t1 - t0) << "\n" << std::flush;
    }
}

void run_grad_check(const Config &cfg, int n, const std::vector<double> &r_src_d,
                    const std::vector<double> &charges_d) {
    constexpr int n_fd_sample = 20;
    pdmk_esp_params params = make_params(cfg, cfg.r_c, DMK_POTENTIAL_GRAD, cfg.eval_path);
    pdmk_esp_plan plan = esp_plan_create<double>(params);

    std::cout << "# phase: grad_check (FD on " << n_fd_sample << " random particles x 6 evals each; not all N)\n"
              << std::flush;
    std::vector<double> pot_d(size_t(n) * (1 + cfg.n_dim));
    esp_eval<double>(plan, n, r_src_d.data(), charges_d.data(), nullptr, pot_d.data());
    const double err = check_grad_fd(pot_d, r_src_d, charges_d, params, cfg.eps, n_fd_sample);
    std::cout << "# grad_check: l2_rel_err=" << err << "\n" << std::flush;

    esp_plan_destroy<double>(plan);
}

template <typename Real>
void run_esp_benchmark(Config cfg) {
    sctl::Profile::Enable(true);
    const int n_threads = MY_OMP_GET_MAX_THREADS();
    const int n = cfg.n_src;

    if (!is_scalar_kernel(cfg.kernel)) {
        if (cfg.use_periodic) {
            std::cout << "# note: " << dmk::util::to_string(cfg.kernel)
                      << " is free-space only in ESP; forcing free-space boundaries\n";
            cfg.use_periodic = false;
        }
        if (cfg.bench_grad || cfg.check_grad) {
            std::cout << "# note: -g/-F (gradients) apply only to the scalar kernels; ignoring\n";
            cfg.bench_grad = cfg.check_grad = false;
        }
    }

    const int input_dim = dmk::get_kernel_input_dim(cfg.n_dim, cfg.kernel);
    const bool with_normal = needs_normal(cfg.kernel);

    // Drawn at working precision and widened, so the double-precision reference sees the evaluated points.
    std::vector<Real> r_src, r_trg, charges, normals;
    generate_local<Real>(cfg.n_dim, input_dim, n, 0, cfg.dist, r_src, r_trg, charges, normals, cfg.seed,
                         cfg.use_periodic, cfg.equal_charges, 0, 1);
    if (!with_normal)
        normals.clear();
    const std::vector<double> r_src_d(r_src.begin(), r_src.end()), charges_d(charges.begin(), charges.end()),
        normals_d(normals.begin(), normals.end());

    std::vector<double> ref;
    bool have_ref = false;
    if (cfg.n_direct > 0)
        have_ref = compute_reference(cfg, n, r_src_d, charges_d, normals_d, ref);

    init_sensible_defaults(cfg, r_src_d, charges_d, normals_d, ref, have_ref);
    print_esp_config(cfg, n_threads, std::cout);

    const PinnedBuffer<Real> pin_r_src(r_src, cfg.pin_host), pin_charges(charges, cfg.pin_host),
        pin_normals(normals, cfg.pin_host);

    const dmk_eval_type pot_et = esp_pot_eval_type(cfg.kernel);
    const char *pot_phase = is_velocity_kernel(cfg.kernel) ? "eval_velocity" : "eval_potential";

    if (cfg.bench_plan)
        run_esp_plan_bench<Real>(cfg, n, cfg.bench_grad ? DMK_POTENTIAL_GRAD : pot_et);

    warmup<Real>(cfg);

    if (cfg.bench_grad) {
        run_esp_phase<Real>(cfg, n, r_src, charges, normals, ref, have_ref, DMK_POTENTIAL_GRAD, "eval_grad");
    } else {
        run_esp_phase<Real>(cfg, n, r_src, charges, normals, ref, have_ref, pot_et, pot_phase);
    }

    if (cfg.check_grad)
        run_grad_check(cfg, n, r_src_d, charges_d);
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

enum {
    OPT_SOLVER = 256,
    OPT_BENCH_BUILD,
    OPT_NO_BENCH_EVAL,
    OPT_BENCH_UPDATE_CHARGES,
    OPT_BENCH_UPDATE_POINTS,
    OPT_PERIODIC,
    OPT_PIN,
    OPT_BENCH_PLAN,
    OPT_SIGMA,
    OPT_FREESPACE_PAD,
    OPT_SKIP_CPU_BASELINE,
    OPT_GPU_DEVICE,
    OPT_PRUNE,
    OPT_N3L,
    OPT_MORTON,
    OPT_BINS,
    OPT_STILE,
    OPT_DEVICE,
    OPT_EQUAL_CHARGES,
    OPT_ERR_DUMP,
    OPT_DIRECT_PATH,
};

static const struct option long_opts[] = {
    {"solver", required_argument, nullptr, OPT_SOLVER},
    {"bench-build", no_argument, nullptr, OPT_BENCH_BUILD},
    {"no-bench-eval", no_argument, nullptr, OPT_NO_BENCH_EVAL},
    {"bench-update-charges", no_argument, nullptr, OPT_BENCH_UPDATE_CHARGES},
    {"bench-update-points", no_argument, nullptr, OPT_BENCH_UPDATE_POINTS},
    {"periodic", no_argument, nullptr, OPT_PERIODIC},
    {"pin", no_argument, nullptr, OPT_PIN},
    {"bench-plan", no_argument, nullptr, OPT_BENCH_PLAN},
    {"sigma", required_argument, nullptr, OPT_SIGMA},
    {"freespace-pad", required_argument, nullptr, OPT_FREESPACE_PAD},
    {"skip-cpu-baseline", no_argument, nullptr, OPT_SKIP_CPU_BASELINE},
    {"gpu-device", required_argument, nullptr, OPT_GPU_DEVICE},
    {"prune", required_argument, nullptr, OPT_PRUNE},
    {"n3l", required_argument, nullptr, OPT_N3L},
    {"morton", required_argument, nullptr, OPT_MORTON},
    {"bins", required_argument, nullptr, OPT_BINS},
    {"stile", required_argument, nullptr, OPT_STILE},
    {"device", no_argument, nullptr, OPT_DEVICE},
    {"equal-charges", no_argument, nullptr, OPT_EQUAL_CHARGES},
    {"err-dump", required_argument, nullptr, OPT_ERR_DUMP},
    {"direct-path", required_argument, nullptr, OPT_DIRECT_PATH},
    {nullptr, 0, nullptr, 0},
};

static const char *short_opts = "N:T:n:e:t:r:D:l:s:k:d:f:O:p:u:c:gFh?";

void print_usage(const char *argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "\n"
              << "Test driver for DMK, ESP and the direct sum on CPU and GPU. --solver picks the backend and -p\n"
              << "the eval path; options are grouped below by which solver reads them.\n"
              << "\n"
              << "  --solver dmk|esp|direct\n"
              << "                        Backend (default dmk). direct is the O(N^2) all-pairs sum (pdmk_direct)\n"
              << "  -p c|g                Eval path: (c)pu or (g)pu (default c)\n"
              << "\n"
              << "Shared:\n"
              << "  -N n_src              Number of source points (default 1e5)\n"
              << "  -d dim                2 or 3\n"
              << "  -t f|d                Precision (default float)\n"
              << "  -k kernel             laplace, sqrt_laplace, yukawa, stokeslet, stresslet, laplace_dipole\n"
              << "  -f fparam             Yukawa screening parameter (default 6.0)\n"
              << "  -r n_runs             Benchmark iterations (default 100)\n"
              << "  -D n_direct           Points compared against the reference: -1 all of them,\n"
              << "                        0 skips the reference entirely (default 10000)\n"
              << "  -l log_level          DMK log verbosity 0-6\n"
              << "  -g                    Potential + gradient.\n"
              << "  -s seed               Integer seed for random numbers\n"
              << "  -u dist               0=uniform (default), 1=lobed_sphere, 2=box_partial_facet, 3=graded_volume,\n"
              << "                        4=normal (sigma 1/12, centred)\n"
              << "  --equal-charges       Every charge 1/N, as the masses of particle codes (free-space)\n"
              << "  --gpu-device n        CUDA device id when -p g (default: node-local rank)\n"
              << "  --pin                 Page-lock the input and potential buffers (GPU path: unstaged transfers)\n"
              << "  -h                    Help\n"
              << "\n"
              << "--solver dmk and esp:\n"
              << "  -e eps                Tolerance (default 1e-5)\n"
              << "  --periodic            Periodic boundaries (default free-space)\n"
              << "\n"
              << "--solver dmk and direct:\n"
              << "  -T n_trg              Separate target points (default 0 = source self-eval only)\n"
              << "  -O n_outliers         Print top-N worst points per block to stderr (default 0 = off)\n"
              << "  --err-dump prefix     Write each compared point's |error| and |reference| to\n"
              << "                        <prefix>_src.txt (and _trg.txt); quantiles are always printed\n"
              << "  --direct-path c|g     Where the free-space reference runs: (c)pu or (g)pu (default c)\n"
              << "\n"
              << "--solver dmk only:\n"
              << "  -n n_per_leaf         DMK leaf size (default 280)\n"
              << "  --bench-build         Also benchmark tree build time\n"
              << "  --no-bench-eval       Skip eval benchmark, build only\n"
              << "  --bench-update-charges  Also benchmark pdmk_tree_update_charges\n"
              << "  --bench-update-points   Also benchmark pdmk_tree_update_points on the tree's own points;\n"
              << "                        the eval that follows then runs on the updated tree\n"
              << "  --device              Inputs and results in device memory, so no timed host transfers (-p g)\n"
              << "\n"
              << "--solver esp only:\n"
              << "  -c r_c                Real-space cutoff (default: auto-picked for accuracy)\n"
              << "  -F                    Validate gradients against a finite-difference reference.\n"
              << "                        Samples 20 random particles, not all N.\n"
              << "  --sigma s             FINUFFT upsampling factor for the long-range PSWF kernel (1.35).\n"
              << "                        Requires JIT support (-DDMK_USE_JIT=ON at configure time).\n"
              << "  --bench-plan          Also report plan creation time\n"
              << "  --freespace-pad p     Free-space FFT-grid padding per axis (default: auto 2*sqrt(n_dim))\n"
              << "  --skip-cpu-baseline   With -p g, skip the CPU reference run (no speedup or\n"
              << "                        l2_rel_err_vs_cpu reporting; faster to iterate)\n"
              << "\n"
              << "  Short-range method (default: --n3l 1 --morton 1 --prune 2):\n"
              << "  --prune N             0=dense, 1=tile-vs-tile, 2=per-source. Also selects the GPU\n"
              << "                        strategy, where 2 takes precedence over 1 and 0 is dense.\n"
              << "  --n3l N               1=Newton's-third-law reciprocal half-stencil (takes precedence\n"
              << "                        over --prune), 0=off. CPU only.\n"
              << "  --morton N            1=Morton within-cell sort, 0=octant-bin counting sort\n"
              << "  --bins N              Sub-boxes per axis for the bin sort when --morton 0. CPU only.\n"
              << "  --stile N             Source-tile width for --prune 1. CPU only.\n"
              << "\n"
              << "Output CSV columns:\n"
              << "  dmk: one table, dmk_time,dmk_pts_s,... plus per-phase profiler columns\n"
              << "       (preceded by a build_time,... table with --bench-build)\n"
              << "  direct: one table, direct_time,direct_pts_s,... plus error columns\n"
              << "  esp: one '# phase:' block per phase, run,total_time,pts_per_s[,l2_rel_err]\n"
              << "       [,l2_rel_err_vs_cpu]\n"
              << "  Per-phase profiler breakdown requires -DDMK_INSTRUMENT=ON.\n"
              << "\n"
              << "Profiling the GPU path with Nsight: each solver's timed eval loop is bracketed with\n"
              << "cudaProfilerStart/Stop, so -c cudaProfilerApi captures only that region:\n"
              << "  nsys profile -c cudaProfilerApi -o report " << argv0
              << " --solver esp -p g --skip-cpu-baseline -r 5\n";
}

Config parse_args(int argc, char *argv[]) {
    Config cfg;

    auto set_flag = [&](unsigned bit, bool on) {
        if (on)
            cfg.esp_flags |= bit;
        else
            cfg.esp_flags &= ~bit;
    };

    int opt;
    while ((opt = getopt_long(argc, argv, short_opts, long_opts, nullptr)) != -1) {
        switch (opt) {
        case OPT_SOLVER:
            if (std::strcmp(optarg, "dmk") == 0)
                cfg.solver = Solver::DMK;
            else if (std::strcmp(optarg, "esp") == 0)
                cfg.solver = Solver::ESP;
            else if (std::strcmp(optarg, "direct") == 0)
                cfg.solver = Solver::DIRECT;
            else {
                std::cerr << "Unknown solver: " << optarg << " (expected dmk, esp or direct)\n";
                std::exit(1);
            }
            break;
        case 'N':
            cfg.n_src = long(std::atof(optarg));
            break;
        case 'T':
            cfg.n_trg = long(std::atof(optarg));
            break;
        case 'O':
            cfg.n_show_outliers = std::atoi(optarg);
            break;
        case 'n':
            cfg.n_per_leaf = std::atoi(optarg);
            break;
        case 'e':
            cfg.eps = std::atof(optarg);
            break;
        case 'r':
            cfg.n_runs = std::atoi(optarg);
            break;
        case 'D':
            cfg.n_direct = long(std::atof(optarg));
            break;
        case 'l':
            cfg.log_level = std::atoi(optarg);
            break;
        case 's':
            cfg.seed = std::atol(optarg);
            break;
        case 'k':
            cfg.kernel = parse_kernel(optarg);
            break;
        case 'd':
            cfg.n_dim = std::atoi(optarg);
            if (cfg.n_dim != 2 && cfg.n_dim != 3) {
                std::cerr << "Invalid dimension: " << optarg << " (must be 2 or 3)\n";
                std::exit(1);
            }
            break;
        case 'f':
            cfg.fparam = std::atof(optarg);
            break;
        case 'c':
            cfg.r_c = std::atof(optarg);
            break;
        case 't':
            if (optarg[0] == 'd')
                cfg.prec = 'd';
            else if (optarg[0] == 'f')
                cfg.prec = 'f';
            else {
                std::cerr << "Unknown precision: " << optarg << "\n";
                std::exit(1);
            }
            break;
        case 'u':
            cfg.dist = dmk::util::Distribution(std::atoi(optarg));
            break;
        case 'p':
            if (optarg[0] == 'c')
                cfg.eval_path = DMK_EVAL_PATH_CPU;
            else if (optarg[0] == 'g')
                cfg.eval_path = DMK_EVAL_PATH_GPU;
            else {
                std::cerr << "Unknown eval_path: " << optarg << " (expected c or g)\n";
                std::exit(1);
            }
            break;
        case 'g':
            cfg.with_grad = true;
            cfg.bench_grad = true;
            break;
        case 'F':
            cfg.check_grad = true;
            break;
        case OPT_BENCH_BUILD:
            cfg.bench_build = true;
            break;
        case OPT_NO_BENCH_EVAL:
            cfg.bench_eval = false;
            break;
        case OPT_EQUAL_CHARGES:
            cfg.equal_charges = true;
            break;
        case OPT_ERR_DUMP:
            cfg.err_dump = optarg;
            break;
        case OPT_DIRECT_PATH:
            if (optarg[0] != 'c' && optarg[0] != 'g') {
                std::cerr << "Unknown direct path: " << optarg << " (expected c or g)\n";
                std::exit(1);
            }
            cfg.direct_path = optarg[0] == 'g' ? DMK_EVAL_PATH_GPU : DMK_EVAL_PATH_CPU;
            break;
        case OPT_BENCH_UPDATE_CHARGES:
            cfg.bench_update_charges = true;
            break;
        case OPT_BENCH_UPDATE_POINTS:
            cfg.bench_update_points = true;
            break;
        case OPT_PERIODIC:
            cfg.use_periodic = true;
            break;
        case OPT_PIN:
            cfg.pin_host = true;
            break;
        case OPT_DEVICE:
            cfg.device_arrays = true;
            break;
        case OPT_BENCH_PLAN:
            cfg.bench_plan = true;
            break;
        case OPT_SIGMA:
            cfg.sigma = std::atof(optarg);
            cfg.sigma_set = true;
            break;
        case OPT_FREESPACE_PAD:
            cfg.freespace_pad = std::atof(optarg);
            break;
        case OPT_SKIP_CPU_BASELINE:
            cfg.skip_cpu_baseline = true;
            break;
        case OPT_GPU_DEVICE:
            cfg.gpu_device_id = std::atoi(optarg);
            break;
        case OPT_PRUNE: {
            const int v = std::atoi(optarg);
            set_flag(DMK_ESP_PRUNE_TILE, v == 1);
            set_flag(DMK_ESP_PRUNE_SOURCE, v >= 2);
            break;
        }
        case OPT_N3L:
            set_flag(DMK_ESP_N3L, std::atoi(optarg) != 0);
            break;
        case OPT_MORTON:
            set_flag(DMK_ESP_MORTON, std::atoi(optarg) != 0);
            break;
        case OPT_BINS:
            cfg.esp_bins = std::atoi(optarg);
            break;
        case OPT_STILE:
            cfg.esp_stile = std::atoi(optarg);
            break;
        case 'h':
        case '?':
        default:
            print_usage(argv[0]);
            std::exit(0);
        }
    }

    if (cfg.n_direct < 0)
        cfg.n_direct = cfg.n_src;
    return cfg;
}

int main(int argc, char *argv[]) {
#ifdef DMK_HAVE_MPI
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
#endif

    int rc = 0;
    try {
        Config cfg = parse_args(argc, argv);
        if (cfg.equal_charges && cfg.use_periodic)
            throw std::runtime_error("--equal-charges is free-space only: a periodic sum needs neutral charges");
#ifdef DMK_GPU_OFFLOAD
        if (cfg.eval_path == DMK_EVAL_PATH_GPU || cfg.direct_path == DMK_EVAL_PATH_GPU)
            cfg.gpu_device_id = bind_gpu(cfg.gpu_device_id);
#endif

        if (cfg.solver == Solver::ESP) {
#ifdef DMK_HAVE_MPI
            int np = 1;
            MPI_Comm_size(MPI_COMM_WORLD, &np);
            if (np > 1)
                throw std::runtime_error("ESP does not support multiple MPI ranks");
#endif
#ifndef DMK_USE_JIT
            if (cfg.sigma_set)
                throw std::runtime_error("--sigma requires JIT support (recompile with -DDMK_USE_JIT=ON)");
#endif
            if (cfg.prec == 'd')
                run_esp_benchmark<double>(cfg);
            else
                run_esp_benchmark<float>(cfg);
        } else if (cfg.solver == Solver::DIRECT) {
            if (cfg.prec == 'd')
                run_direct_benchmark<double>(cfg);
            else
                run_direct_benchmark<float>(cfg);
        } else {
            if (cfg.prec == 'd')
                run_dmk_benchmark<double>(cfg);
            else
                run_dmk_benchmark<float>(cfg);
        }
    } catch (std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        rc = 1;
    }

#ifdef DMK_HAVE_MPI
    MPI_Finalize();
#endif
    return rc;
}
