#pragma once

#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace dmk::gpu::pt {

// Spatial tiles ordered live-first, as a device array baked into the JIT source. The order
// depends on the tile shape, which is a tuning parameter, so it cannot be a single uploaded
// table. Live-first makes the dead-tile test warp-uniform: threads take consecutive tiles, so
// only the warps straddling the boundary diverge, where a per-tile test diverged everywhere.
inline std::string c2p_tile_order_prelude(int n_order, int it, int jt, int kt, int ball_r2) {
    const int ti = (n_order + it - 1) / it, tj = (n_order + jt - 1) / jt, tk = (n_order + kt - 1) / kt;
    std::vector<int> live, dead;
    for (int k = 0; k < tk; ++k)
        for (int j = 0; j < tj; ++j)
            for (int i = 0; i < ti; ++i) {
                const int i0 = i * it, j0 = j * jt, k0 = k * kt;
                const int flat = i + j * ti + k * ti * tj;
                if (!ball_r2 || i0 * i0 + j0 * j0 + k0 * k0 <= ball_r2)
                    live.push_back(flat);
                else
                    dead.push_back(flat);
            }
    std::ostringstream os;
    os << "__device__ constexpr int kTileOrder[] = {";
    for (int v : live)
        os << v << ",";
    for (int v : dead)
        os << v << ",";
    os << "};\nconstexpr int N_LIVE_SPATIAL_TILES = " << live.size() << ";\n\n";
    return os.str();
}

// Emit a compile-time coefficient struct matching the horner_const<Coeffs>
// contract in pt/direct.cu (size + __device__ constexpr at(i)).
template <typename Real>
std::string emit_coeff_struct(const char *name, const std::vector<Real> &coeffs) {
    std::ostringstream ss;
    ss << std::setprecision(std::numeric_limits<Real>::max_digits10);
    ss << "struct " << name << " {\n";
    ss << "    static constexpr int size = " << coeffs.size() << ";\n";
    ss << "    __device__ static constexpr Real at(int i) {\n";
    ss << "        constexpr Real data[size] = {\n";
    for (std::size_t i = 0; i < coeffs.size(); ++i) {
        ss << "            Real{" << coeffs[i] << "}" << (i + 1 < coeffs.size() ? "," : "") << "\n";
    }
    ss << "        };\n        return data[i];\n    }\n};\n\n";
    return ss.str();
}

} // namespace dmk::gpu::pt
