#include <cmath>
#include <dmk.h>
#include <dmk/esp.hpp>
#include <dmk/periodic_reference.hpp>
#include <dmk/testing.hpp>
#include <dmk/util.hpp>
#include <random>
#include <span>
#include <string>
#include <vector>

// Small shared fixture for the plumbing tests (2D construction, float-vs-double, the C API).
// Accuracy is asserted by the 2000-source PBC and free-space sweeps further down, not here.
namespace {

constexpr int N = 10;
constexpr double R_C = 0.05;

const double R_SRC[30] = {0.131538,   0.686773, 0.98255,   0.45865,   0.930436, 0.753356, 0.218959, 0.526929,
                          0.0726859,  0.678865, 0.653919,  0.884707,  0.934693, 0.701191, 0.436411, 0.519416,
                          0.762198,   0.477732, 0.0345721, 0.0474645, 0.274907, 0.5297,   0.328234, 0.166507,
                          0.00769819, 0.75641,  0.897656,  0.0668422, 0.365339, 0.0605643};

const double CHARGES[10] = {0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5, 0.1, -0.1};

} // namespace

// sigma defaults to pdmk_esp_params's own default (1.35), matching every test below.
static pdmk_esp_params make_esp_params(double r_c, double eps, dmk_eval_type eval_type) {
    pdmk_esp_params params;
    pdmk_esp_init_default_params(&params);
    params.r_c = r_c;
    params.eps = eps;
    params.eval_type = eval_type;
    return params;
}

// Zero-mean triply-periodic 3D-Laplace (1/r) reference potential at each source, from the shared
// Ewald reference. Zero-meaning makes the comparison gauge-invariant (the fixtures are neutral).
static void laplace_reference(int n, const double *r_src, const double *charges, double L, double *ref_out) {
    dmk::pbc_ref::EwaldRef ewald(DMK_LAPLACE, 3, n, r_src, charges, L);
    double mean = 0;
    for (int i = 0; i < n; ++i) {
        double pot;
        ewald.eval(&r_src[i * 3], i, pot, nullptr);
        ref_out[i] = pot;
        mean += pot;
    }
    mean /= n;
    for (int i = 0; i < n; ++i)
        ref_out[i] -= mean;
}

// Analytic triply-periodic 3D-Laplace gradient reference, from the Ewald split's exact gradient (no
// finite-difference error, so the comparison can assert eps). grad_ref must hold 3*n doubles.
static void laplace_grad_reference(int n, const double *r_src, const double *charges, double L, double *grad_ref) {
    dmk::pbc_ref::EwaldRef ewald(DMK_LAPLACE, 3, n, r_src, charges, L);
    for (int i = 0; i < n; ++i) {
        double pot;
        ewald.eval(&r_src[i * 3], i, pot, &grad_ref[3 * i]);
    }
}

// L2-relative error between ESP's analytic gradients and a flat [3*n] (x,y,z per particle) reference.
static double grad_l2_rel_err(int n, std::span<double> grad_x, std::span<double> grad_y, std::span<double> grad_z,
                              const double *grad_ref) {
    double err2 = 0, ref2 = 0;
    for (int i = 0; i < n; ++i) {
        const double g_esp[3] = {grad_x[i], grad_y[i], grad_z[i]};
        for (int a = 0; a < 3; ++a) {
            const double diff = g_esp[a] - grad_ref[3 * i + a];
            err2 += diff * diff;
            ref2 += grad_ref[3 * i + a] * grad_ref[3 * i + a];
        }
    }
    return std::sqrt(err2 / ref2);
}

// Long-range isolation test.
// Particles sit on a regular n_grid^3 cubic lattice with spacing h = L/n_grid.
// r_c < h guarantees every inter-particle distance exceeds r_c, so the
// short-range direct sum contributes exactly zero.
TEST_CASE_GENERIC("[ESP] long-range only: regular grid, no short-range pairs", 1) {
    constexpr int n_grid = 4;
    constexpr int N = n_grid * n_grid * n_grid;
    constexpr double L = 1.0;
    constexpr double h = L / n_grid; // nearest-neighbour distance
    constexpr double r_c = 0.05;     // < h: guaranteed no short-range pairs
    constexpr double eps = 1e-6;
    static_assert(r_c < h, "r_c must be < grid spacing for the short-range sum to be zero");

    // Regular grid positions in [0, L)^3; 3D checkerboard ±1 charges (charge-neutral).
    double r_src[N * 3];
    double charges[N];
    for (int ix = 0; ix < n_grid; ++ix)
        for (int iy = 0; iy < n_grid; ++iy)
            for (int iz = 0; iz < n_grid; ++iz) {
                const int i = (ix * n_grid + iy) * n_grid + iz;
                r_src[3 * i + 0] = (ix + 0.5) * h;
                r_src[3 * i + 1] = (iy + 0.5) * h;
                r_src[3 * i + 2] = (iz + 0.5) * h;
                charges[i] = ((ix + iy + iz) % 2 == 0) ? 1.0 : -1.0;
            }

    double ref[N];
    laplace_reference(N, r_src, charges, L, ref);

    // --- Run ESP ---
    dmk::EspPlan<double> *plan = new dmk::EspPlan<double>(make_esp_params(r_c, eps, DMK_POTENTIAL_GRAD));
    auto esp = plan->eval(N, r_src, charges);

    // Gauge-correct ESP output and compare to the (already zero-mean) Ewald reference.
    double esp_mean = 0;
    for (int i = 0; i < N; ++i)
        esp_mean += esp.pot[i];
    esp_mean /= N;

    double err2 = 0, ref2 = 0;
    for (int i = 0; i < N; ++i) {
        const double diff = (esp.pot[i] - esp_mean) - ref[i];
        err2 += diff * diff;
        ref2 += ref[i] * ref[i];
    }
    const double l2_rel_err = std::sqrt(err2 / ref2);

    CHECK_MESSAGE(l2_rel_err < eps, "long-range-only l2_rel_err=" << l2_rel_err << " >= eps=" << eps);

    // Long-range gradients on a symmetric lattice vanish exactly, so relative error is undefined; check
    // that the residual is within eps of the natural gradient scale (potential magnitude / lattice pitch).
    double max_abs = 0, max_pot = 0;
    for (int i = 0; i < N; ++i) {
        max_abs = std::max({max_abs, std::abs(esp.grad_x[i]), std::abs(esp.grad_y[i]), std::abs(esp.grad_z[i])});
        max_pot = std::max(max_pot, std::abs(ref[i]));
    }
    const double grad_tol = eps * max_pot / h;
    CHECK_MESSAGE(max_abs < grad_tol,
                  "long-range gradients should vanish on symmetric lattice, max=" << max_abs << " tol=" << grad_tol);
    delete plan;
}

// Madelung constant test.
TEST_CASE_GENERIC("[ESP] Madelung constant: NaCl lattice, 1/r kernel", 1) {
    constexpr int n_grid = 8;
    constexpr int N = n_grid * n_grid * n_grid; // 512
    constexpr double L = 1.0;
    constexpr double h = L / n_grid; // 0.125
    constexpr double r_c = 0.05;     // < h: no short-range pairs
    constexpr double eps = 1e-4;
    constexpr double M_NaCl = 1.7475645946331821906;
    static_assert(r_c < h, "r_c must be < h for the NaCl short-range sum to be zero");

    double r_src[N * 3];
    double charges[N];
    for (int ix = 0; ix < n_grid; ++ix)
        for (int iy = 0; iy < n_grid; ++iy)
            for (int iz = 0; iz < n_grid; ++iz) {
                const int i = (ix * n_grid + iy) * n_grid + iz;
                r_src[3 * i + 0] = (ix + 0.5) * h;
                r_src[3 * i + 1] = (iy + 0.5) * h;
                r_src[3 * i + 2] = (iz + 0.5) * h;
                charges[i] = ((ix + iy + iz) % 2 == 0) ? 1.0 : -1.0;
            }

    dmk::EspPlan<double> *plan = new dmk::EspPlan<double>(make_esp_params(r_c, eps, DMK_POTENTIAL));
    auto esp = plan->eval(N, r_src, charges);

    // NaCl is charge-neutral so the mean potential is zero; gauge-correct anyway.
    double esp_mean = 0;
    for (int i = 0; i < N; ++i)
        esp_mean += esp.pot[i];
    esp_mean /= N;

    // Analytical reference: phi_i = -q_i * M_NaCl / h.
    double err2 = 0, ref2 = 0;
    for (int i = 0; i < N; ++i) {
        const double expected = -charges[i] * M_NaCl / h;
        const double diff = (esp.pot[i] - esp_mean) - expected;
        err2 += diff * diff;
        ref2 += expected * expected;
    }
    const double l2_rel_err = std::sqrt(err2 / ref2);

    CHECK_MESSAGE(l2_rel_err < eps, "Madelung l2_rel_err=" << l2_rel_err << " >= eps=" << eps << " (M_NaCl=" << M_NaCl
                                                           << ", h=" << h << ")");
    delete plan;
}

// Short-range stress test.
// N particles are packed inside a sphere of radius r_c/4, so every pairwise
// distance is at most 2*(r_c/4) = r_c/2 < r_c.

TEST_CASE_GENERIC("[ESP] short-range stress: all pairs within r_c", 1) {
    constexpr int N = 50;
    constexpr double L = 1.0;
    constexpr double r_c = 0.05;
    constexpr double eps = 1e-4;
    constexpr double sphere_r = r_c / 4.0; // max pairwise dist = 2*sphere_r = r_c/2 < r_c

    // Deterministic positions inside the sphere via rejection sampling, centred in the box.
    double r_src[N * 3];
    double charges[N];
    {
        // The cluster geometry here is deliberate, so only the draw comes from util.hpp; a
        // std::uniform_real_distribution would not reproduce across standard libraries.
        dmk::util::TestRng rng(12345);
        auto uni = [&] { return sphere_r * (2 * rng() - 1); };
        int placed = 0;
        while (placed < N) {
            double x = uni(), y = uni(), z = uni();
            if (x * x + y * y + z * z <= sphere_r * sphere_r) {
                r_src[3 * placed + 0] = x + 0.5 * L;
                r_src[3 * placed + 1] = y + 0.5 * L;
                r_src[3 * placed + 2] = z + 0.5 * L;
                charges[placed] = (placed % 2 == 0) ? 1.0 : -1.0;
                ++placed;
            }
        }
    }

    double ref[N];
    laplace_reference(N, r_src, charges, L, ref);

    std::vector<double> grad_ref(3 * N);
    laplace_grad_reference(N, r_src, charges, L, grad_ref.data());

    // --- Run ESP ---
    dmk::EspPlan<double> *plan = new dmk::EspPlan<double>(make_esp_params(r_c, eps, DMK_POTENTIAL_GRAD));
    auto esp = plan->eval(N, r_src, charges);

    double esp_mean = 0;
    for (int i = 0; i < N; ++i)
        esp_mean += esp.pot[i];
    esp_mean /= N;

    double err2 = 0, ref2 = 0;
    for (int i = 0; i < N; ++i) {
        const double diff = (esp.pot[i] - esp_mean) - ref[i];
        err2 += diff * diff;
        ref2 += ref[i] * ref[i];
    }
    const double l2_rel_err = std::sqrt(err2 / ref2);

    CHECK_MESSAGE(l2_rel_err < eps, "short-range-stress l2_rel_err=" << l2_rel_err << " >= eps=" << eps);

    const double grad_l2_err = grad_l2_rel_err(N, esp.grad_x, esp.grad_y, esp.grad_z, grad_ref.data());
    CHECK_MESSAGE(grad_l2_err < eps, "short-range-stress gradients l2_rel_err=" << grad_l2_err << " >= eps=" << eps);
    delete plan;
}

// 2D now runs under both JIT and AOT; accuracy is validated by the PBC cases below. Here we just
// confirm the 2D plan constructs and evaluates without throwing on whichever path is active.
TEST_CASE_GENERIC("[ESP] DIM=2 plan runs (JIT and AOT)", 1) {
    constexpr double eps = 1e-5;
    auto params = make_esp_params(R_C, eps, DMK_POTENTIAL);
    params.n_dim = 2;
    dmk::EspPlan<double> plan(params);
    CHECK_NOTHROW(plan.eval(N, R_SRC, CHARGES));
}

// esp_eval<float> is instantiated but was never exercised by any test before this; confirms the
// float path actually runs in float (finufftf*/complex<float> FFTs) rather than silently upcasting.
TEST_CASE_GENERIC("[ESP] float precision matches double", 1) {
    // Requesting gradients bumps the internal resolution by ~1 digit; at eps=1e-4 that lands at the
    // single-precision spread-width cap (P=8), the most float can resolve. Asking for more (e.g. 1e-5)
    // exceeds float's cap and is rejected at plan creation -- not something float can deliver.
    constexpr double eps = 1e-4;

    dmk::EspPlan<double> *plan_d = new dmk::EspPlan<double>(make_esp_params(R_C, eps, DMK_POTENTIAL_GRAD));
    auto esp_d = plan_d->eval(N, R_SRC, CHARGES);

    float r_src_f[3 * N], charges_f[N];
    for (int i = 0; i < 3 * N; ++i)
        r_src_f[i] = float(R_SRC[i]);
    for (int i = 0; i < N; ++i)
        charges_f[i] = float(CHARGES[i]);

    dmk::EspPlan<float> *plan_f = new dmk::EspPlan<float>(make_esp_params(R_C, eps, DMK_POTENTIAL_GRAD));
    auto esp_f = plan_f->eval(N, r_src_f, charges_f);

    double pot_err2 = 0, pot_ref2 = 0;
    for (int i = 0; i < N; ++i) {
        const double diff = double(esp_f.pot[i]) - esp_d.pot[i];
        pot_err2 += diff * diff;
        pot_ref2 += esp_d.pot[i] * esp_d.pot[i];
    }
    // Tolerances here are the single-precision floor (accumulated float roundoff in the FFT/spread,
    // ~1e-4 pot / ~1e-3 grad at this grid size), NOT the method eps: this only checks the float path
    // runs in float and tracks double, it is not an accuracy assertion (those are the double tests).
    const double pot_l2_rel_err = std::sqrt(pot_err2 / pot_ref2);
    CHECK_MESSAGE(pot_l2_rel_err < 1e-4, "float vs double potential l2_rel_err=" << pot_l2_rel_err);

    double f_err2 = 0, f_ref2 = 0;
    for (int i = 0; i < N; ++i) {
        const double diffs[3] = {double(esp_f.grad_x[i]) - esp_d.grad_x[i], double(esp_f.grad_y[i]) - esp_d.grad_y[i],
                                 double(esp_f.grad_z[i]) - esp_d.grad_z[i]};
        const double refs[3] = {esp_d.grad_x[i], esp_d.grad_y[i], esp_d.grad_z[i]};
        for (int a = 0; a < 3; ++a) {
            f_err2 += diffs[a] * diffs[a];
            f_ref2 += refs[a] * refs[a];
        }
    }
    const double f_l2_rel_err = std::sqrt(f_err2 / f_ref2);
    CHECK_MESSAGE(f_l2_rel_err < 1e-3, "float vs double gradient l2_rel_err=" << f_l2_rel_err);

    delete plan_d;
    delete plan_f;
}

// pdmk_esp_eval (the public C API) is not exercised by any other test; confirms it interleaves
// [pot, dx, dy, dz] per particle rather than dropping the gradient.
TEST_CASE_GENERIC("[ESP] C API pdmk_esp_eval interleaves gradients", 1) {
    constexpr double eps = 1e-6;
    pdmk_esp_params params{};
    params.r_c = R_C;
    params.eps = eps;
    params.eval_type = DMK_POTENTIAL_GRAD;

    pdmk_esp_plan plan = pdmk_esp_plan_create(nullptr, params);
    REQUIRE_MESSAGE(plan != nullptr, std::string(pdmk_last_error_message()));

    std::vector<double> pot_src(N * 4);
    CHECK_MESSAGE(pdmk_esp_eval(nullptr, plan, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_SUCCESS,
                  std::string(pdmk_last_error_message()));

    dmk::EspPlan<double> *plan_cxx = new dmk::EspPlan<double>(params);
    auto esp = plan_cxx->eval(N, R_SRC, CHARGES);

    for (int i = 0; i < N; ++i) {
        CHECK(pot_src[i * 4 + 0] == doctest::Approx(esp.pot[i]));
        CHECK(pot_src[i * 4 + 1] == doctest::Approx(esp.grad_x[i]));
        CHECK(pot_src[i * 4 + 2] == doctest::Approx(esp.grad_y[i]));
        CHECK(pot_src[i * 4 + 3] == doctest::Approx(esp.grad_z[i]));
    }

    pdmk_esp_plan_destroy(plan);
    delete plan_cxx;
}

// The ESP argument contract: every bad-argument case is refused at plan creation (NULL handle /
// DMK_ERR_INVALID_ARGUMENT) instead of surfacing as DMK_ERR_INTERNAL from inside the solver.
TEST_CASE_GENERIC("[ESP] C API argument validation", 1) {
    const pdmk_esp_params base = make_esp_params(R_C, 1e-6, DMK_POTENTIAL);
    std::vector<double> pot_src(N * 4);
    // Contents are irrelevant: every call below must be rejected before any of them is read.
    std::vector<float> r_src_f(3 * N), charges_f(N), pot_src_f(N * 4);

    SUBCASE("bad dimension is rejected by all four entry points") {
        pdmk_esp_params bad = base;
        bad.n_dim = 5;
        CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
        CHECK(std::string(pdmk_last_error_message()).size() > 0);
        CHECK(pdmk_esp_plan_createf(nullptr, bad) == nullptr);
        CHECK(pdmk_esp(nullptr, bad, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
        CHECK(pdmk_espf(nullptr, bad, N, r_src_f.data(), charges_f.data(), nullptr, pot_src_f.data()) ==
              DMK_ERR_INVALID_ARGUMENT);
    }

    SUBCASE("out-of-range eval_type is rejected") {
        pdmk_esp_params bad = base;
        bad.eval_type = dmk_eval_type(99);
        CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
        CHECK(std::string(pdmk_last_error_message()).size() > 0);
        CHECK(pdmk_esp(nullptr, bad, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
    }

    SUBCASE("r_c above 1/3 is rejected") {
        pdmk_esp_params bad = base;
        bad.r_c = 0.5;
        CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
        CHECK(std::string(pdmk_last_error_message()).size() > 0);
        CHECK(pdmk_esp(nullptr, bad, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
    }

    SUBCASE("non-positive r_c is rejected") {
        pdmk_esp_params bad = base;
        bad.r_c = 0.0;
        CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
        CHECK(pdmk_esp(nullptr, bad, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
    }

    SUBCASE("out-of-range eval_path is rejected") {
        pdmk_esp_params bad = base;
        bad.eval_path = dmk_eval_path(7);
        CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
        CHECK(std::string(pdmk_last_error_message()).size() > 0);
        CHECK(pdmk_esp(nullptr, bad, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
    }

#ifndef DMK_GPU_ESP
    SUBCASE("GPU ESP is rejected when unavailable") {
        pdmk_esp_params bad = base;
        bad.eval_path = DMK_EVAL_PATH_GPU;
        CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
        CHECK(pdmk_esp(nullptr, bad, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
    }
#endif

    SUBCASE("eps outside [1e-12, 1e-2] is rejected") {
        for (const double eps : {1e-1, 1e-13}) {
            pdmk_esp_params bad = base;
            bad.eps = eps;
            CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
            CHECK(pdmk_esp(nullptr, bad, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
        }
    }

    SUBCASE("eps below single-precision epsilon is rejected by the float entry points") {
        pdmk_esp_params bad = base;
        // At sigma=2 the spread-width cap admits eps=1e-9, so only the epsilon check rejects it.
        bad.sigma = 2.0;
        bad.eps = 1e-9;
        CHECK(pdmk_esp_plan_createf(nullptr, bad) == nullptr);
        CHECK(pdmk_espf(nullptr, bad, N, r_src_f.data(), charges_f.data(), nullptr, pot_src_f.data()) ==
              DMK_ERR_INVALID_ARGUMENT);
    }

    SUBCASE("sigma at or below 1 is rejected") {
        pdmk_esp_params bad = base;
        bad.sigma = 1.0;
        CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
        CHECK(pdmk_esp(nullptr, bad, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
    }

    SUBCASE("non-positive esp_bins is rejected when DMK_ESP_MORTON is clear") {
        pdmk_esp_params bad = base;
        bad.esp_flags &= ~DMK_ESP_MORTON;
        bad.esp_bins = 0;
        CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
        CHECK(pdmk_esp(nullptr, bad, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
    }

    // Laplace-dipole, Stokeslet and Stresslet are 3D free-space only in ESP. use_periodic and n_dim
    // are set so that exactly one of the two restrictions is violated per subcase.
    SUBCASE("dipole and Stokes kernels are rejected in 2D") {
        for (const auto kernel : {DMK_LAPLACE_DIPOLE, DMK_STOKESLET, DMK_STRESSLET}) {
            pdmk_esp_params bad = base;
            bad.kernel = kernel;
            bad.eval_type = kernel == DMK_LAPLACE_DIPOLE ? DMK_POTENTIAL : DMK_VELOCITY;
            bad.n_dim = 2;
            bad.use_periodic = 0;
            CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
            CHECK(std::string(pdmk_last_error_message()).size() > 0);
        }
    }

    SUBCASE("dipole and Stokes kernels are rejected under periodic boundaries") {
        for (const auto kernel : {DMK_LAPLACE_DIPOLE, DMK_STOKESLET, DMK_STRESSLET}) {
            pdmk_esp_params bad = base;
            bad.kernel = kernel;
            bad.eval_type = kernel == DMK_LAPLACE_DIPOLE ? DMK_POTENTIAL : DMK_VELOCITY;
            bad.n_dim = 3;
            bad.use_periodic = 1;
            CHECK(pdmk_esp_plan_create(nullptr, bad) == nullptr);
            CHECK(std::string(pdmk_last_error_message()).size() > 0);
        }
    }

    SUBCASE("Stresslet without a normal is rejected, not a segfault") {
        pdmk_esp_params stresslet = base;
        stresslet.kernel = DMK_STRESSLET;
        stresslet.eval_type = DMK_VELOCITY;
        stresslet.use_periodic = 0;
        // Free-space pads the spectral grid to ~2.2*sqrt(3); the shared R_C would make it enormous.
        stresslet.r_c = 0.25;
        std::vector<double> forces(N * 3, 1.0), vel(N * 3);
        CHECK(pdmk_esp(nullptr, stresslet, N, R_SRC, forces.data(), nullptr, vel.data()) == DMK_ERR_INVALID_ARGUMENT);

        pdmk_esp_plan plan = pdmk_esp_plan_create(nullptr, stresslet);
        REQUIRE_MESSAGE(plan != nullptr, std::string(pdmk_last_error_message()));
        CHECK(pdmk_esp_eval(nullptr, plan, N, R_SRC, forces.data(), nullptr, vel.data()) == DMK_ERR_INVALID_ARGUMENT);
        pdmk_esp_plan_destroy(plan);
    }

    SUBCASE("null plan handle is rejected") {
        CHECK(pdmk_esp_eval(nullptr, nullptr, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
        CHECK(pdmk_esp_evalf(nullptr, nullptr, N, r_src_f.data(), charges_f.data(), nullptr, pot_src_f.data()) ==
              DMK_ERR_INVALID_ARGUMENT);
    }

    SUBCASE("null arrays and negative n are rejected at eval") {
        pdmk_esp_plan plan = pdmk_esp_plan_create(nullptr, base);
        REQUIRE_MESSAGE(plan != nullptr, std::string(pdmk_last_error_message()));
        CHECK(pdmk_esp_eval(nullptr, plan, N, nullptr, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
        CHECK(pdmk_esp_eval(nullptr, plan, N, R_SRC, nullptr, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
        CHECK(pdmk_esp_eval(nullptr, plan, N, R_SRC, CHARGES, nullptr, nullptr) == DMK_ERR_INVALID_ARGUMENT);
        CHECK(pdmk_esp_eval(nullptr, plan, -1, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
        pdmk_esp_plan_destroy(plan);
    }
}

#ifdef DMK_HAVE_MPI
MPI_TEST_CASE("[ESP] C API rejects a multi-rank communicator", 2) {
    const pdmk_esp_params params = make_esp_params(R_C, 1e-6, DMK_POTENTIAL);
    std::vector<double> pot_src(N);
    CHECK(pdmk_esp_plan_create(test_comm, params) == nullptr);
    CHECK(pdmk_esp(test_comm, params, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);

    pdmk_esp_plan plan = pdmk_esp_plan_create(nullptr, params);
    REQUIRE_MESSAGE(plan != nullptr, std::string(pdmk_last_error_message()));
    CHECK(pdmk_esp_eval(test_comm, plan, N, R_SRC, CHARGES, nullptr, pot_src.data()) == DMK_ERR_INVALID_ARGUMENT);
    pdmk_esp_plan_destroy(plan);
}
#endif

// ---------------------------------------------------------------------------
// Full periodic-pipeline ESP validation. Each case draws 2000 random sources in [0,L)^n_dim, builds
// an independent periodic reference (Ewald split, or an image sum for the screened Yukawa kernel),
// runs the ESP solver on the same points and compares pot (+grad) across a precision sweep.
// sigma=1.35 cannot reach eps=1e-12, so the sweep stops at 9 digits.
namespace {

struct EspPbcParams {
    dmk_ikernel kernel;
    int n_dim;
    double fparam; // lambda (Yukawa); ignored otherwise
    bool neutral;  // neutralize charges (Laplace / Sqrt-Laplace)
    int n_img;     // image shells for the Yukawa image-sum reference (0 => Ewald reference)
    unsigned seed;
    int n_test;
};

static void run_esp_pbc(const EspPbcParams &c) {
    constexpr int n_src = 2000;
    const int n_dim = c.n_dim;
    const double L = 1.0;

    // Point sets come from util.hpp, which owns the RNG and the distributions. Graded rather than
    // uniform so cell occupancy varies.
    std::vector<double> r_src, charges, trg_unused, normals_unused;
    dmk::util::init_test_data(n_dim, 1, n_src, 0, dmk::util::Distribution::GradedVolume,
                              /*set_fixed_charges=*/false, r_src, trg_unused, normals_unused, charges, c.seed);
    if (c.neutral) {
        double s = 0;
        for (double q : charges)
            s += q;
        for (double &q : charges)
            q -= s / n_src;
    }

    // Reference pot (+grad) at the first n_test sources.
    const int n_test = c.n_test;
    std::vector<double> ref_pot(n_test), ref_grad(size_t(n_test) * n_dim);
    if (c.n_img > 0) {
        std::vector<double> ref;
        dmk::pbc_ref::image_sum(n_dim, c.fparam, c.n_img, DMK_POTENTIAL_GRAD, n_src, r_src.data(), charges.data(), L,
                                n_test, r_src.data(), ref);
        const int odim = 1 + n_dim;
        for (int i = 0; i < n_test; ++i) {
            ref_pot[i] = ref[i * odim];
            for (int d = 0; d < n_dim; ++d)
                ref_grad[i * n_dim + d] = ref[i * odim + 1 + d];
        }
    } else {
        dmk::pbc_ref::EwaldRef ewald(c.kernel, n_dim, n_src, r_src.data(), charges.data(), L);
        for (int i = 0; i < n_test; ++i) {
            double g[3];
            ewald.eval(&r_src[i * n_dim], i, ref_pot[i], g);
            for (int d = 0; d < n_dim; ++d)
                ref_grad[i * n_dim + d] = g[d];
        }
    }

    const double epses[] = {1e-3, 1e-6, 1e-9};
    for (const double eps : epses)
        for (int with_grad = 0; with_grad <= 1; ++with_grad) {
            const auto eval = with_grad ? DMK_POTENTIAL_GRAD : DMK_POTENTIAL;
            pdmk_esp_params ep{};
            ep.r_c = L / 4;
            ep.eps = eps;
            ep.n_dim = n_dim;
            ep.kernel = c.kernel;
            if (c.kernel == DMK_YUKAWA)
                ep.fparam = c.fparam;
            ep.eval_type = eval;
            ep.log_level = 6;
            dmk::EspPlan<double> plan(ep);
            auto esp = plan.eval(n_src, r_src.data(), charges.data());

            double e2p = 0, r2p = 0, e2g = 0, r2g = 0;
            for (int i = 0; i < n_test; ++i) {
                const double dp = esp.pot[i] - ref_pot[i];
                e2p += dp * dp;
                r2p += ref_pot[i] * ref_pot[i];
                if (with_grad) {
                    const double g[3] = {esp.grad_x[i], esp.grad_y[i], n_dim == 3 ? esp.grad_z[i] : 0.0};
                    for (int d = 0; d < n_dim; ++d) {
                        const double gr = ref_grad[i * n_dim + d];
                        const double dg = g[d] - gr;
                        e2g += dg * dg;
                        r2g += gr * gr;
                    }
                }
            }
            const double l2p = dmk::pbc_ref::safe_l2(e2p, r2p);
            CHECK_MESSAGE(l2p < eps,
                          "eps=" << eps << std::string(with_grad ? " pot+grad" : " pot") << " pot l2=" << l2p);
            if (with_grad) {
                const double l2g = dmk::pbc_ref::safe_l2(e2g, r2g);
                CHECK_MESSAGE(l2g < eps, "eps=" << eps << " grad l2=" << l2g);
            }
        }
}

} // namespace

TEST_CASE_GENERIC("[ESP] 3d Laplace PBC vs Ewald", 1) { run_esp_pbc({DMK_LAPLACE, 3, 0.0, true, 0, 99, 100}); }
TEST_CASE_GENERIC("[ESP] 3d Yukawa PBC vs lattice sum", 1) { run_esp_pbc({DMK_YUKAWA, 3, 6.0, false, 6, 123, 50}); }
TEST_CASE_GENERIC("[ESP] 3d Sqrt-Laplace PBC vs Ewald", 1) { run_esp_pbc({DMK_SQRT_LAPLACE, 3, 0.0, true, 0, 7, 100}); }
TEST_CASE_GENERIC("[ESP] 2d Yukawa PBC vs lattice sum", 1) { run_esp_pbc({DMK_YUKAWA, 2, 4.0, false, 8, 321, 50}); }
TEST_CASE_GENERIC("[ESP] 2d Sqrt-Laplace PBC vs Ewald", 1) { run_esp_pbc({DMK_SQRT_LAPLACE, 2, 0.0, true, 0, 54, 50}); }

// 2D Laplace (log): the ESP source potential carries a self term and a global k=0 gauge, so it is
// checked against the DMK periodic pipeline (which shares the same self convention) with the gauge
// removed. Forces are gauge-free.
TEST_CASE_GENERIC("[ESP] 2d Laplace PBC vs DMK pipeline (gauge-removed)", 1) {
    constexpr int n_dim = 2;
    constexpr int n_src = 2000;
    constexpr int n_trg = 500;
    const double L = 1.0;

    // Point sets come from util.hpp, which owns the RNG and the distributions. Graded rather than
    // uniform so cell occupancy varies.
    std::vector<double> r_src, r_trg, charges, normals_unused;
    dmk::util::init_test_data(n_dim, 1, n_src, n_trg, dmk::util::Distribution::GradedVolume,
                              /*set_fixed_charges=*/false, r_src, r_trg, normals_unused, charges, /*seed=*/88);
    std::vector<double> rnormal(size_t(n_dim) * n_src, 0.0);
    {
        double s = 0;
        for (double q : charges)
            s += q;
        for (double &q : charges)
            q -= s / n_src;
    }

    const int n_cmp = std::min(n_src, 50);
    // FIXME: The reference here is the DMK tree pipeline (not an exact sum): it is the only reference sharing
    // ESP's 2D-log self/gauge convention.
    const double epses[] = {1e-3, 1e-6, 1e-9};

#ifdef DMK_HAVE_MPI
    auto comm = test_comm;
#else
    auto comm = nullptr;
#endif

    for (const double eps : epses)
        for (int with_grad = 0; with_grad <= 1; ++with_grad) {
            const auto eval = with_grad ? DMK_POTENTIAL_GRAD : DMK_POTENTIAL;
            const int odim = with_grad ? 1 + n_dim : 1;

            // DMK periodic pipeline reference at the sources (shares ESP's log self convention).
            pdmk_params params;
            params.eps = 1e-12;
            params.n_dim = n_dim;
            params.n_per_leaf = 50;
            params.eval_src = eval;
            params.eval_trg = eval;
            params.kernel = DMK_LAPLACE;
            params.use_periodic = true;
            params.log_level = 6;
            std::vector<double> pot_src(n_src * odim), pot_trg(n_trg * odim);
            pdmk_tree tree = pdmk_tree_create(comm, params, n_src, r_src.data(), charges.data(), rnormal.data(), n_trg,
                                              r_trg.data());
            REQUIRE_MESSAGE(tree != nullptr, std::string(pdmk_last_error_message()));
            CHECK_MESSAGE(pdmk_tree_eval(tree, pot_src.data(), pot_trg.data()) == DMK_SUCCESS,
                          std::string(pdmk_last_error_message()));
            pdmk_tree_destroy(tree);

            pdmk_esp_params ep{};
            ep.r_c = L / 4;
            ep.eps = eps;
            ep.n_dim = 2;
            ep.kernel = DMK_LAPLACE;
            ep.eval_type = eval;
            ep.log_level = 6;
            dmk::EspPlan<double> plan(ep);
            auto esp = plan.eval(n_src, r_src.data(), charges.data());

            double gauge = 0, pbar = 0;
            for (int i = 0; i < n_cmp; ++i) {
                gauge += esp.pot[i] - pot_src[i * odim];
                pbar += pot_src[i * odim];
            }
            gauge /= n_cmp;
            pbar /= n_cmp;
            double e2p = 0, r2p = 0, e2g = 0, r2g = 0;
            for (int i = 0; i < n_cmp; ++i) {
                const double dp = (esp.pot[i] - pot_src[i * odim]) - gauge;
                e2p += dp * dp;
                r2p += (pot_src[i * odim] - pbar) * (pot_src[i * odim] - pbar);
                if (with_grad) {
                    const double g[2] = {esp.grad_x[i], esp.grad_y[i]};
                    for (int d = 0; d < n_dim; ++d) {
                        const double gr = pot_src[i * odim + 1 + d];
                        const double dg = g[d] - gr;
                        e2g += dg * dg;
                        r2g += gr * gr;
                    }
                }
            }
            CHECK(dmk::pbc_ref::safe_l2(e2p, r2p) < eps);
            if (with_grad)
                CHECK(dmk::pbc_ref::safe_l2(e2g, r2g) < eps);
        }
}

// ---------------------------------------------------------------------------
// Free-space (open BC) ESP validation. The reference is a bare all-pairs direct sum with no periodic
// images (DMK's free-space evaluator masks the r==0 self pair), so the comparison is absolute -- no
// zero-mean gauge. Charges are left non-neutral to exercise the free-space k=0 (net-charge) mode.

struct EspFreeParams {
    dmk_ikernel kernel;
    int n_dim;
    double fparam; // lambda (Yukawa); ignored otherwise
    unsigned seed;
    int n_test;
};

// pot (+grad) at the first n_eval sources from every source, self pair masked, no images.
static void freespace_reference(dmk_ikernel kernel, int n_dim, double lambda, dmk_eval_type eval, int n_src,
                                const double *r_src, const double *charges, int n_eval, const double *r_eval,
                                std::vector<double> &ref) {
    const int odim = (eval == DMK_POTENTIAL_GRAD) ? 1 + n_dim : 1;
    ref.assign(size_t(n_eval) * odim, 0.0);
    auto fn = dmk::get_direct_evaluator<double>(kernel, eval, n_dim, lambda);
    fn(n_src, r_src, charges, nullptr, n_eval, r_eval, ref.data());
}

static void run_esp_freespace(const EspFreeParams &c) {
    constexpr int n_src = 2000;
    const int n_dim = c.n_dim;
    const double L = 1.0;

    // Point sets come from util.hpp, which owns the RNG and the distributions. Graded rather than
    // uniform so cell occupancy varies.
    std::vector<double> r_src, charges, trg_unused, normals_unused;
    dmk::util::init_test_data(n_dim, 1, n_src, 0, dmk::util::Distribution::GradedVolume,
                              /*set_fixed_charges=*/false, r_src, trg_unused, normals_unused, charges, c.seed);

    const int n_test = c.n_test;
    std::vector<double> ref_pot(n_test), ref_grad(size_t(n_test) * n_dim, 0.0);
    {
        std::vector<double> ref;
        freespace_reference(c.kernel, n_dim, c.fparam, DMK_POTENTIAL_GRAD, n_src, r_src.data(), charges.data(), n_test,
                            r_src.data(), ref);
        const int odim = 1 + n_dim;
        for (int i = 0; i < n_test; ++i) {
            ref_pot[i] = ref[i * odim];
            for (int d = 0; d < n_dim; ++d)
                ref_grad[i * n_dim + d] = ref[i * odim + 1 + d];
        }
    }

    // Free-space grids are pad^DIM larger than periodic; cap the sweep at 6 digits to bound memory.
    const double epses[] = {1e-3, 1e-6};
    for (const double eps : epses)
        for (int with_grad = 0; with_grad <= 1; ++with_grad) {
            const auto eval = with_grad ? DMK_POTENTIAL_GRAD : DMK_POTENTIAL;
            pdmk_esp_params ep{};
            ep.r_c = L / 4;
            ep.eps = eps;
            ep.n_dim = n_dim;
            ep.kernel = c.kernel;
            if (c.kernel == DMK_YUKAWA)
                ep.fparam = c.fparam;
            ep.eval_type = eval;
            ep.log_level = 6;
            ep.use_periodic = 0;
            ep.esp_flags = 0; // dense short-range: isolates the new long-range/open-BC path from N3L/pruning
            dmk::EspPlan<double> plan(ep);
            auto esp = plan.eval(n_src, r_src.data(), charges.data());

            double e2p = 0, r2p = 0, e2g = 0, r2g = 0;
            for (int i = 0; i < n_test; ++i) {
                const double dp = esp.pot[i] - ref_pot[i];
                e2p += dp * dp;
                r2p += ref_pot[i] * ref_pot[i];
                if (with_grad) {
                    const double g[3] = {esp.grad_x[i], esp.grad_y[i], n_dim == 3 ? esp.grad_z[i] : 0.0};
                    for (int d = 0; d < n_dim; ++d) {
                        const double gr = ref_grad[i * n_dim + d];
                        const double dg = g[d] - gr;
                        e2g += dg * dg;
                        r2g += gr * gr;
                    }
                }
            }
            const double l2p = dmk::pbc_ref::safe_l2(e2p, r2p);
            CHECK_MESSAGE(l2p < eps,
                          "eps=" << eps << std::string(with_grad ? " pot+grad" : " pot") << " pot l2=" << l2p);
            if (with_grad) {
                const double l2g = dmk::pbc_ref::safe_l2(e2g, r2g);
                CHECK_MESSAGE(l2g < eps, "eps=" << eps << " grad l2=" << l2g);
            }
        }
}

TEST_CASE_GENERIC("[ESP] 3d Laplace free-space vs direct", 1) { run_esp_freespace({DMK_LAPLACE, 3, 0.0, 99, 100}); }
TEST_CASE_GENERIC("[ESP] 2d Laplace free-space vs direct", 1) { run_esp_freespace({DMK_LAPLACE, 2, 0.0, 88, 100}); }
TEST_CASE_GENERIC("[ESP] 3d Yukawa free-space vs direct", 1) { run_esp_freespace({DMK_YUKAWA, 3, 6.0, 123, 100}); }
TEST_CASE_GENERIC("[ESP] 2d Yukawa free-space vs direct", 1) { run_esp_freespace({DMK_YUKAWA, 2, 4.0, 321, 100}); }

// Sqrt-Laplace free-space (pot+grad vs the direct all-pairs reference; long-range via the
// windowed-profile symbol, short-range grad via the residual poly-derivative).
TEST_CASE_GENERIC("[ESP] 3d Sqrt-Laplace free-space vs direct", 1) {
    run_esp_freespace({DMK_SQRT_LAPLACE, 3, 0.0, 7, 100});
}
TEST_CASE_GENERIC("[ESP] 2d Sqrt-Laplace free-space vs direct", 1) {
    run_esp_freespace({DMK_SQRT_LAPLACE, 2, 0.0, 54, 100});
}

// 3D Laplace-dipole free-space. Sources carry a 3-vector dipole strength (input_dim=3); ESP reports
// the field potential and, for POTENTIAL_GRAD, its gradient. Reference
// is the direct all-pairs LaplaceDipole evaluator. Exercises dense + both prune short-range paths and
// the long-range projector u(k) = -i f(k)(k.d).
static void run_esp_freespace_dipole(unsigned seed, int n_test) {
    constexpr int n_src = 2000;
    constexpr int n_dim = 3;
    const double L = 1.0;

    // Point sets come from util.hpp, which owns the RNG and the distributions. Graded rather than
    // uniform so cell occupancy varies.
    std::vector<double> r_src, charges, trg_unused, normals_unused; // charges holds a dipole vector per source
    dmk::util::init_test_data(n_dim, n_dim, n_src, 0, dmk::util::Distribution::GradedVolume,
                              /*set_fixed_charges=*/false, r_src, trg_unused, normals_unused, charges, seed);

    std::vector<double> ref_pot(n_test), ref_grad(size_t(n_test) * n_dim, 0.0);
    {
        std::vector<double> ref;
        freespace_reference(DMK_LAPLACE_DIPOLE, n_dim, 0.0, DMK_POTENTIAL_GRAD, n_src, r_src.data(), charges.data(),
                            n_test, r_src.data(), ref);
        const int odim = 1 + n_dim;
        for (int i = 0; i < n_test; ++i) {
            ref_pot[i] = ref[i * odim];
            for (int d = 0; d < n_dim; ++d)
                ref_grad[i * n_dim + d] = ref[i * odim + 1 + d];
        }
    }

    const uint32_t flag_sets[] = {0u, DMK_ESP_PRUNE_SOURCE | DMK_ESP_MORTON, DMK_ESP_PRUNE_TILE};
    const double epses[] = {1e-3, 1e-6};
    for (const uint32_t flags : flag_sets)
        for (const double eps : epses)
            for (int with_grad = 0; with_grad <= 1; ++with_grad) {
                const auto eval = with_grad ? DMK_POTENTIAL_GRAD : DMK_POTENTIAL;
                pdmk_esp_params ep{};
                ep.r_c = L / 4;
                ep.eps = eps;
                ep.n_dim = n_dim;
                ep.kernel = DMK_LAPLACE_DIPOLE;
                ep.eval_type = eval;
                ep.log_level = 6;
                ep.use_periodic = 0;
                ep.esp_flags = flags;
                dmk::EspPlan<double> plan(ep);
                auto esp = plan.eval(n_src, r_src.data(), charges.data());

                double e2p = 0, r2p = 0, e2g = 0, r2g = 0;
                for (int i = 0; i < n_test; ++i) {
                    const double dp = esp.pot[i] - ref_pot[i];
                    e2p += dp * dp;
                    r2p += ref_pot[i] * ref_pot[i];
                    if (with_grad) {
                        const double g[3] = {esp.grad_x[i], esp.grad_y[i], esp.grad_z[i]};
                        for (int d = 0; d < n_dim; ++d) {
                            const double dg = g[d] - ref_grad[i * n_dim + d];
                            e2g += dg * dg;
                            r2g += ref_grad[i * n_dim + d] * ref_grad[i * n_dim + d];
                        }
                    }
                }
                const double l2p = dmk::pbc_ref::safe_l2(e2p, r2p);
                CHECK_MESSAGE(l2p < eps, "flags=" << flags << " eps=" << eps
                                                  << std::string(with_grad ? " pot+grad" : " pot")
                                                  << " pot l2=" << l2p);
                if (with_grad) {
                    const double l2g = dmk::pbc_ref::safe_l2(e2g, r2g);
                    CHECK_MESSAGE(l2g < eps, "flags=" << flags << " eps=" << eps << " grad l2=" << l2g);
                }
            }
}

TEST_CASE_GENERIC("[ESP] 3d Laplace-dipole free-space vs direct", 1) { run_esp_freespace_dipole(2024, 100); }

// 3D Stokeslet free-space. Sources carry a 3-vector force (input_dim=3); ESP reports the 3-vector
// velocity (output_dim=3) in esp.vel_x/y/z. Reference is the direct all-pairs Oseen evaluator. Long
// range is the Oseen projector against the PSWF-windowed biharmonic symbol (papers/stokes-ewald.pdf
// eq. 2.4b with the PSWF window); short range is the decoupled biharmonic residual. Exercises dense +
// both prune paths.
static void run_esp_freespace_stokeslet(unsigned seed, int n_test) {
    constexpr int n_src = 2000;
    constexpr int n_dim = 3;
    const double L = 1.0;

    // Point sets come from util.hpp, which owns the RNG and the distributions. Graded rather than
    // uniform so cell occupancy varies.
    // A non-neutral net force exercises the free-space zero-mode gauge (D.17).
    std::vector<double> r_src, forces, trg_unused, normals_unused; // forces holds a force vector per source
    dmk::util::init_test_data(n_dim, n_dim, n_src, 0, dmk::util::Distribution::GradedVolume,
                              /*set_fixed_charges=*/false, r_src, trg_unused, normals_unused, forces, seed);

    std::vector<double> ref(size_t(n_test) * n_dim, 0.0); // velocity (3 comps) per target
    {
        auto fn = dmk::get_direct_evaluator<double>(DMK_STOKESLET, DMK_VELOCITY, n_dim, 0.0);
        fn(n_src, r_src.data(), forces.data(), nullptr, n_test, r_src.data(), ref.data());
    }

    const uint32_t flag_sets[] = {0u, DMK_ESP_PRUNE_SOURCE | DMK_ESP_MORTON, DMK_ESP_PRUNE_TILE};
    const double epses[] = {1e-3, 1e-6};
    for (const uint32_t flags : flag_sets)
        for (const double eps : epses) {
            pdmk_esp_params ep{};
            ep.r_c = L / 4;
            ep.eps = eps;
            ep.n_dim = n_dim;
            ep.kernel = DMK_STOKESLET;
            ep.eval_type = DMK_VELOCITY;
            ep.log_level = 6;
            ep.use_periodic = 0;
            ep.esp_flags = flags;
            dmk::EspPlan<double> plan(ep);
            auto esp = plan.eval(n_src, r_src.data(), forces.data());

            const std::span<double> vel[3] = {esp.vel_x, esp.vel_y, esp.vel_z};
            double e2 = 0, r2 = 0;
            for (int i = 0; i < n_test; ++i)
                for (int d = 0; d < n_dim; ++d) {
                    const double dv = vel[d][i] - ref[i * n_dim + d];
                    e2 += dv * dv;
                    r2 += ref[i * n_dim + d] * ref[i * n_dim + d];
                }
            const double l2 = dmk::pbc_ref::safe_l2(e2, r2);
            CHECK_MESSAGE(l2 < eps, "flags=" << flags << " eps=" << eps << " velocity l2=" << l2);
        }
}

TEST_CASE_GENERIC("[ESP] 3d Stokeslet free-space vs direct", 1) { run_esp_freespace_stokeslet(31337, 100); }

static void run_esp_freespace_stresslet(unsigned seed, int n_test) {
    constexpr int n_src = 2000;
    constexpr int n_dim = 3;
    const double L = 1.0;

    // Point sets come from util.hpp, which owns the RNG and the distributions. Graded rather than
    // uniform so cell occupancy varies.
    std::vector<double> r_src, forces, normals, trg_unused;
    dmk::util::init_test_data(n_dim, n_dim, n_src, 0, dmk::util::Distribution::GradedVolume,
                              /*set_fixed_charges=*/false, r_src, trg_unused, normals, forces, seed);

    std::vector<double> ref(size_t(n_test) * n_dim, 0.0); // velocity (3 comps) per target
    {
        auto fn = dmk::get_direct_evaluator<double>(DMK_STRESSLET, DMK_VELOCITY, n_dim, 0.0);
        fn(n_src, r_src.data(), forces.data(), normals.data(), n_test, r_src.data(), ref.data());
    }

    const uint32_t flag_sets[] = {0u, DMK_ESP_PRUNE_SOURCE | DMK_ESP_MORTON, DMK_ESP_PRUNE_TILE};
    const double epses[] = {1e-3, 1e-6};
    for (const uint32_t flags : flag_sets)
        for (const double eps : epses) {
            pdmk_esp_params ep{};
            ep.r_c = L / 4;
            ep.eps = eps;
            ep.n_dim = n_dim;
            ep.kernel = DMK_STRESSLET;
            ep.eval_type = DMK_VELOCITY;
            ep.log_level = 6;
            ep.use_periodic = 0;
            ep.esp_flags = flags;
            dmk::EspPlan<double> plan(ep);
            auto esp = plan.eval(n_src, r_src.data(), forces.data(), normals.data());

            const std::span<double> vel[3] = {esp.vel_x, esp.vel_y, esp.vel_z};
            double e2 = 0, r2 = 0;
            for (int i = 0; i < n_test; ++i)
                for (int d = 0; d < n_dim; ++d) {
                    const double dv = vel[d][i] - ref[i * n_dim + d];
                    e2 += dv * dv;
                    r2 += ref[i * n_dim + d] * ref[i * n_dim + d];
                }
            const double l2 = dmk::pbc_ref::safe_l2(e2, r2);
            CHECK_MESSAGE(l2 < eps, "flags=" << flags << " eps=" << eps << " velocity l2=" << l2);
        }
}

TEST_CASE_GENERIC("[ESP] 3d Stresslet free-space vs direct", 1) { run_esp_freespace_stresslet(24601, 100); }
