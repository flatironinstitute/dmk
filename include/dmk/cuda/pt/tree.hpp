#pragma once

/// @file
/// Point-tree GPU evaluator. `pt::Tree` owns a `device_tree::PtTree`, which holds the nodes and
/// moves particle data in and out, and a `DMKPtTree` that runs the host precompute over a host copy
/// of its nodes; the device pipeline then runs over a `pt::State`.

#include <memory>

#include <dmk.h>
#include <dmk/cuda/device_tree.hpp>
#include <dmk/cuda/pt/state.hpp>
#include <dmk/tree.hpp>
#include <sctl.hpp>

namespace dmk::cuda::pt {

/// Pin this process to one CUDA device. A negative id defers the choice to the tree, which
/// resolves it against its communicator; any other value is taken as given and must be in range.
/// The choice is made once and cannot be changed: the JIT module caches, autotune records and
/// cached device properties are function-local statics bound to the device that was current when
/// they were first touched, so one process drives one GPU (one device per rank under MPI).
void bind_gpu_device(int device_id);

/// Device storage behind the per-box metadata; defined in tree.cpp, which is the only place that
/// needs its layout.
template <typename Real, int DIM>
struct DeviceMetadata;
template <int DIM>
struct BoxStatusInputs;

template <typename Real, int DIM>
class Tree {
  public:
    Tree(const sctl::Comm &comm, const pdmk_params &params, const sctl::Vector<Real> &r_src,
         const sctl::Vector<Real> &charge, const sctl::Vector<Real> &normal, const sctl::Vector<Real> &r_trg);
    ~Tree();

    void eval();
    void desort_potentials(Real *pot_src, Real *pot_trg);
    void update_charges(const Real *charge, const Real *normal);
    /// New points and their charges, binned into the leaves the constructor refined. The topology
    /// is kept, so a leaf may hold more or fewer than n_per_leaf; every point must still lie in the
    /// unit box.
    void update_points(const sctl::Vector<Real> &r_src, const sctl::Vector<Real> &charge,
                       const sctl::Vector<Real> &normal, const sctl::Vector<Real> &r_trg);
    const sctl::Comm &GetComm() const { return tree_->comm(); }

  private:
    /// Everything that follows the points: the particle sets, the per-box metadata from their
    /// counts, and the eval state. `src` is on the device; the charges are already staged.
    void place(const Real *src, const sctl::Vector<Real> &r_trg);
    void add_particles(const Real *src, const sctl::Vector<Real> &r_trg);
    void build_metadata();
    /// Uniform mode: the metadata of a complete tree is fixed by its topology, so new points only
    /// change the per-box counts and particle offsets, and the views into the tree's storage.
    void refresh_particles();
    void fill_box_status_inputs(BoxStatusInputs<DIM> &bi, sctl::Long node_begin, sctl::Long node_end);
    /// Starts the caller's charges (and normals) across on their own stream; scatter_charges waits
    /// on them. From a page-locked buffer this is a DMA the tree build hides; a pageable buffer still
    /// costs the driver's staging copy on the host, so callers refilling one buffer should register it.
    void stage_charges(const Real *charge, const Real *normal);
    void scatter_charges();
    void bind_charges();

    std::unique_ptr<DMKPtTree<Real, DIM>> tree_;
    std::unique_ptr<device_tree::PtTree<Real, DIM>> dev_tree_;
    std::unique_ptr<DeviceMetadata<Real, DIM>> md_; ///< declared before state_, which adopts its buffers
    std::unique_ptr<State<Real, DIM>> state_;
    sctl::Long n_src_local_ = 0; ///< sources this rank last supplied, the order update_charges is given
    sctl::Long n_trg_local_ = 0; ///< targets this rank last supplied
    int charge_dof_ = 0;
    bool stresslet_ = false;
    int uniform_level_ = 0; ///< DMK_UNIFORM_LEVEL: a complete tree to this depth, 0 for adaptive
    device_tree::MemSpace space_ = device_tree::MemSpace::Host;  ///< where the caller's arrays live
    cuda_helpers::DeviceBuffer<Real> d_charge_in_, d_normal_in_; ///< the caller's arrays, user order
    cuda_helpers::DeviceEvent charge_ready_;                     ///< the staging copies have landed
    cuda_helpers::DeviceEvent charge_consumed_; ///< the tree has read them; the next staging waits on it
};

} // namespace dmk::cuda::pt
