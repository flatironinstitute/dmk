#ifndef DMK_H
#define DMK_H

#include <stdint.h>

#ifdef __cplusplus
#define DMK_DEFAULT(x) = x
#else
#define DMK_DEFAULT(x)
#endif

typedef enum {
    DMK_YUKAWA = 0,
    DMK_LAPLACE = 1,
    DMK_SQRT_LAPLACE = 2,
    DMK_STOKESLET = 3,
    DMK_STRESSLET = 4,
    DMK_LAPLACE_DIPOLE = 5,
} dmk_ikernel;

typedef enum {
    DMK_NO_RESULT = 0, // skip this point set; its output pointer may be NULL
    DMK_POTENTIAL = 1,
    DMK_POTENTIAL_GRAD = 2,
    DMK_VELOCITY = 3,
} dmk_eval_type;

// Selects which compute path eval() uses. The CPU path is always available.
// GPU requires the library to be built with -DDMK_GPU_OFFLOAD=ON
typedef enum {
    DMK_EVAL_PATH_CPU = 0,
    DMK_EVAL_PATH_GPU = 1,
} dmk_eval_path;

// Where the arrays given to the tree entry points live; see pdmk_params.memory_space.
typedef enum {
    DMK_MEMORY_HOST = 0,
    DMK_MEMORY_DEVICE = 1,
} dmk_memory_space;

typedef enum {
    DMK_SUCCESS = 0,              ///< no error
    DMK_ERR_INVALID_ARGUMENT = 1, ///< null ptr, negative count, eps<=0, bad dim/kernel/eval value
    DMK_ERR_INTERNAL = 2,         ///< any C++ exception caught at the boundary (detail in last-error)
} dmk_error;

typedef enum {
    DMK_LOG_TRACE = 0,
    DMK_LOG_DEBUG = 1,
    DMK_LOG_INFO = 2,
    DMK_LOG_WARN = 3,
    DMK_LOG_ERR = 4,
    DMK_LOG_CRITICAL = 5,
    DMK_LOG_OFF = 6,
} dmk_log_level;

// Debug flags
enum {
    DMK_DEBUG_OMIT_PW = 1u << 0,        ///< Don't sum in plane-wave contributions
    DMK_DEBUG_OMIT_DIRECT = 1u << 1,    ///< Don't sum in direct constributions
    DMK_DEBUG_DUMP_TREE = 1u << 2,      ///< Dump tree files to local directory
    DMK_DEBUG_FORCE_AOT = 1u << 3,      ///< Use ahead-of-time kernels, even when compiled with JIT support
    DMK_DEBUG_OVERRIDE_BETA = 1u << 4,  ///< Load beta from debug_params[0]
    DMK_DEBUG_OVERRIDE_ORDER = 1u << 5, ///< Load proxy expansion order from debug_params[1]
};

enum {
    DMK_DEBUG_BETA_SLOT = 0,
    DMK_DEBUG_ORDER_SLOT = 1,
};

typedef void *pdmk_tree;

#ifdef DMK_HAVE_MPI
#include <mpi.h>
typedef MPI_Comm dmk_communicator;
#else
typedef void *dmk_communicator;
#endif

// clang-format off
typedef struct pdmk_params {
    int n_dim DMK_DEFAULT(0);                   ///< dimension of system
    double eps DMK_DEFAULT(1e-3);               ///< target precision
    dmk_ikernel kernel DMK_DEFAULT(DMK_YUKAWA); ///< evaluation kernel
    dmk_eval_type
        eval_src DMK_DEFAULT(DMK_POTENTIAL); ///< level to compute at sources (none, potential, pot+grad, velocity)
    dmk_eval_type
        eval_trg DMK_DEFAULT(DMK_POTENTIAL); ///< level to compute at targets (none, potential, pot+grad, velocity)
    double fparam DMK_DEFAULT(6.0);          ///< param for selected potential (Yukawa lambda param)
    int use_periodic DMK_DEFAULT(false);     ///< use periodic boundary conditions (in all dimensions, currently)
    int n_per_leaf DMK_DEFAULT(200);         ///< tuning: number of particles per leaf in N-tree
    int log_level DMK_DEFAULT(6);            ///< 0: trace, 1: debug, 2: info, 3: warn, 4: err, 5: critical, 6: off
    uint32_t debug_flags DMK_DEFAULT(0);     ///< Debug params bit field, see above
    double debug_params[8] DMK_DEFAULT({0}); ///< 0: beta, 1: order, rest: placeholders
    dmk_eval_path eval_path DMK_DEFAULT(DMK_EVAL_PATH_CPU); ///< CPU / GPU
    ///< CUDA device to run on when eval_path is GPU. A process is pinned to the first device
    ///< it uses (the JIT module caches are per-device); typical MPI use is one device per rank.
    int gpu_device_id DMK_DEFAULT(0);
    ///< Where every array passed for a tree lives: the create, update_charges and update_points
    ///< inputs and the eval outputs, and likewise for pdmk/pdmkf. DMK_MEMORY_DEVICE requires
    ///< eval_path GPU and takes CUDA device (or managed) pointers on gpu_device_id, laid out as the
    ///< host arrays are. The pointers are not checked, and DMK does not wait on the caller's
    ///< streams: writes to the inputs must be complete before the call. Inputs may be reused, and
    ///< outputs are complete, once the call returns. pdmk_direct and ESP take host arrays only.
    dmk_memory_space memory_space DMK_DEFAULT(DMK_MEMORY_HOST);
} pdmk_params;
// clang-format on

#ifdef __cplusplus
extern "C" {
#endif

// pdmk_git_commit is "unknown" when built outside a git repository.
const char *pdmk_version_string(void);
void pdmk_version(int *major, int *minor, int *patch);
const char *pdmk_git_commit(void);

// Fill params with the library defaults. Always succeeds (no-op on a null pointer).
void pdmk_init_default_params(pdmk_params *params);

// Human-readable detail for the most recent failing call on the calling thread.
// Returns a NUL-terminated string (empty if no error). Valid until the next
// failing call on this thread.
const char *pdmk_last_error_message(void);

// Tree lifecycle. *_create returns an opaque handle, or NULL on failure (call
// pdmk_last_error_message for detail). All other entry points return a dmk_error
// (DMK_SUCCESS == 0 on success). The total n_src across comm must be at least its number of
// ranks; a single rank may pass none.
pdmk_tree pdmk_tree_createf(dmk_communicator comm, pdmk_params params, int n_src, const float *r_src,
                            const float *charge, const float *normal, int n_trg, const float *r_trg);
dmk_error pdmk_tree_evalf(pdmk_tree tree, float *pot_src, float *pot_trg);
pdmk_tree pdmk_tree_create(dmk_communicator comm, pdmk_params params, int n_src, const double *r_src,
                           const double *charge, const double *normal, int n_trg, const double *r_trg);

// ESP (Ewald Sum with PSWF kernels)
// Particles lie in the unit box [0, 1)^n_dim, the same convention as the tree path.

// Short-range method selection bits for pdmk_esp_params.esp_flags. The three strategies
// (source-pruning granularity, within-cell spatial sort, Newton's-third-law reciprocal) are
// independent. The default combination below is the empirically fastest.
//
// On the GPU path the pruning granularities are mutually exclusive rather than independent:
// PRUNE_SOURCE takes precedence over PRUNE_TILE, and neither bit means dense. DMK_ESP_N3L,
// esp_bins and esp_stile are CPU-only, and are reported once at plan creation if set.
enum {
    DMK_ESP_PRUNE_TILE = 1u << 0,   ///< sub-cell tile-vs-tile AABB pruning
    DMK_ESP_PRUNE_SOURCE = 1u << 1, ///< per-source point-vs-target-box pruning (finest granularity)
    DMK_ESP_N3L = 1u << 2,          ///< Newton's-third-law reciprocal (13-forward half stencil, 27-coloured)
    DMK_ESP_MORTON = 1u << 3,       ///< Morton within-cell sort (else octant-bin counting sort)
};

typedef struct pdmk_esp_params {
    double r_c DMK_DEFAULT(0.05);                       ///< real-space cutoff radius (<= 1/3)
    double eps DMK_DEFAULT(1e-6);                       ///< target precision
    int log_level DMK_DEFAULT(6);                       ///< 0: trace … 6: off (matches dmk_log_level)
    dmk_ikernel kernel DMK_DEFAULT(DMK_LAPLACE);        ///< Pair interaction to calculate
    double fparam DMK_DEFAULT(0.0);                     ///< lambda scaling in yukawa (e.g. exp(-lambda*r)/r for 3D)
    int n_dim DMK_DEFAULT(3);                           ///< spatial dimension (2 or 3)
    dmk_eval_type eval_type DMK_DEFAULT(DMK_POTENTIAL); ///< Value type from kernel to calculate
    double sigma DMK_DEFAULT(1.35);                     ///< FINUFFT upsampling factor for the long-range PSWF kernel
    int use_periodic DMK_DEFAULT(1);                    ///< 1: periodic box); 0: free-space (open) boundaries
    double freespace_pad DMK_DEFAULT(0); ///< free-space FFT-grid padding factor per axis); <=0 -> auto 2*sqrt(n_dim)
    ///< Short-range tuning); defaults are the fastest known combination.
    uint32_t esp_flags DMK_DEFAULT(DMK_ESP_PRUNE_SOURCE | DMK_ESP_N3L | DMK_ESP_MORTON);
    int esp_bins DMK_DEFAULT(2);  ///< octant-bin count per axis when DMK_ESP_MORTON is clear
    int esp_stile DMK_DEFAULT(0); ///< source-tile width for DMK_ESP_PRUNE_TILE (0 -> SIMD width)
    dmk_eval_path eval_path DMK_DEFAULT(DMK_EVAL_PATH_CPU); ///< GPU is 3D only; see esp_flags above
    int gpu_device_id DMK_DEFAULT(0);                       ///< CUDA device, when eval_path is GPU
} pdmk_esp_params;

// Does what it says :)
void pdmk_esp_init_default_params(pdmk_esp_params *params);

// Opaque plan handle (heap-allocated internally).
typedef void *pdmk_esp_plan;

// ESP is single-rank: comm must be NULL or have one rank.
pdmk_esp_plan pdmk_esp_plan_create(dmk_communicator comm, pdmk_esp_params params);
pdmk_esp_plan pdmk_esp_plan_createf(dmk_communicator comm, pdmk_esp_params params);

// normal is the per-source orientation array required by the Stresslet (DIM comps per source) and
// ignored (may be NULL) by every other kernel. pot_src is written interleaved per source,
// [pot, d/dx, ...] for the potential-family kernels and [vx, vy, vz] for the velocity kernels.
dmk_error pdmk_esp_eval(dmk_communicator comm, pdmk_esp_plan plan, int n, const double *r_src, const double *charges,
                        const double *normal, double *pot_src);
dmk_error pdmk_esp_evalf(dmk_communicator comm, pdmk_esp_plan plan, int n, const float *r_src, const float *charges,
                         const float *normal, float *pot_src);

void pdmk_esp_plan_destroy(pdmk_esp_plan plan);
void pdmk_esp_plan_destroyf(pdmk_esp_plan plan);

dmk_error pdmk_esp(dmk_communicator comm, pdmk_esp_params params, int n, const double *r_src, const double *charges,
                   const double *normal, double *pot_src);
dmk_error pdmk_espf(dmk_communicator comm, pdmk_esp_params params, int n, const float *r_src, const float *charges,
                    const float *normal, float *pot_src);

dmk_error pdmk_tree_update_charges(pdmk_tree tree, const double *charge, const double *normal);
dmk_error pdmk_tree_update_chargesf(pdmk_tree tree, const float *charge, const float *normal);

// Replace the points and their charges, with arrays as create takes them; the counts may change.
// The GPU path keeps the tree's refinement and bins the new points into its leaves, which skips
// most of a build: the points must still lie in the unit box, and as they move the leaves drift
// from n_per_leaf, which costs time, not accuracy. When to rebuild (destroy and create) is the
// caller's choice. The CPU path rebuilds on every call.
dmk_error pdmk_tree_update_points(pdmk_tree tree, int n_src, const double *r_src, const double *charge,
                                  const double *normal, int n_trg, const double *r_trg);
dmk_error pdmk_tree_update_pointsf(pdmk_tree tree, int n_src, const float *r_src, const float *charge,
                                   const float *normal, int n_trg, const float *r_trg);

void pdmk_tree_destroy(pdmk_tree tree);
dmk_error pdmk_tree_eval(pdmk_tree tree, double *pot_src, double *pot_trg);
dmk_error pdmk_print_profile_data(dmk_communicator comm, char type);

// Give the device memory DMK has cached but is not using back to the CUDA driver, so allocations made
// outside DMK can have it. Live trees and ESP plans keep theirs, as do DMK's process-wide scratch
// buffers. Synchronizes the device, and must not run while another thread is inside DMK. Does nothing
// in a build without GPU offload.
dmk_error pdmk_empty_cache(void);

dmk_error pdmk(dmk_communicator comm, pdmk_params params, int n_src, const double *r_src, const double *charge,
               const double *normal, int n_trg, const double *r_trg, double *pot_src, double *pot_trg);
dmk_error pdmkf(dmk_communicator comm, pdmk_params params, int n_src, const float *r_src, const float *charge,
                const float *normal, int n_trg, const float *r_trg, float *pot_src, float *pot_trg);

/// Direct (brute-force) evaluation of the same sum pdmk approximates: every source against
/// every target, no tree and no approximation, so the cost is O(n_src * n_trg). Intended as
/// the reference path for validating pdmk, not for production-size problems.
///
/// Reads n_dim, kernel, eval_src, eval_trg, fparam, eval_path and gpu_device_id from params;
/// eps and n_per_leaf are not used, use_periodic must be 0 and memory_space DMK_MEMORY_HOST
/// (either request is rejected rather than silently ignored). The direct kernels implement
/// DMK_POTENTIAL, DMK_POTENTIAL_GRAD and DMK_VELOCITY only.
///
/// eval_path selects CPU or GPU. Unlike the tree path the GPU direct kernel has no dimension
/// or rank restriction -- it is a plain all-pairs sum over the gathered sources -- so every
/// kernel/dimension combination below is available on either path.
///
/// Under MPI the sources are gathered across comm, so r_src/charge/normal are this rank's
/// slice while pot_src/pot_trg hold the results for this rank's own points -- the same
/// distributed convention as pdmk. Either output may be NULL to skip evaluating at that
/// point set, as with DMK_NO_RESULT; the corresponding eval type is then not validated.
/// Outputs are overwritten, not accumulated into.
dmk_error pdmk_direct(dmk_communicator comm, pdmk_params params, int n_src, const double *r_src, const double *charge,
                      const double *normal, int n_trg, const double *r_trg, double *pot_src, double *pot_trg);
/// Single-precision pdmk_direct.
dmk_error pdmk_directf(dmk_communicator comm, pdmk_params params, int n_src, const float *r_src, const float *charge,
                       const float *normal, int n_trg, const float *r_trg, float *pot_src, float *pot_trg);
#ifdef __cplusplus
}
#endif

#undef DMK_DEFAULT

#endif
