#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define MAPLE_OBC2_HD __host__ __device__
#else
#define MAPLE_OBC2_HD
#endif

namespace maple_obc2 {

template <typename T>
struct PairIntegral {
    T I, dI, d2I;
    int active;
};

template <typename T>
MAPLE_OBC2_HD inline PairIntegral<T> eval_descreening(T r, T inv_r, T or_i, T sr_j, T sr_j_sq,
                                                      int order) {
    PairIntegral<T> out{T(0), T(0), T(0), 0};
    T U = r + sr_j;
    if (U - or_i < T(0)) return out;
    out.active = 1;
    T diff = std::abs(r - sr_j);
    T L = (or_i > diff) ? or_i : diff;
    T iL = T(1) / L, iU = T(1) / U, iL2 = iL * iL, iU2 = iU * iU;
    T lg = std::log(L / U), a = r - sr_j_sq * inv_r, b = iU2 - iL2;
    out.I = T(0.5) * (iL - iU + T(0.25) * a * b + T(0.5) * lg * inv_r);
    if (order >= 1) {
        T ls = (diff > or_i) ? ((r > sr_j) ? T(1) : ((r < sr_j) ? T(-1) : T(0))) : T(0);
        T inv_r2 = inv_r * inv_r, iL3 = iL2 * iL, iU3 = iU2 * iU;
        T ap = T(1) + sr_j_sq * inv_r2;
        T bp = T(-2) * iU3 + T(2) * ls * iL3;
        T lgp = ls * iL - iU;
        out.dI = T(0.5) * (-ls * iL2 + iU2 + T(0.25) * (ap * b + a * bp) +
                           T(0.5) * (lgp * inv_r - lg * inv_r2));
        if (order >= 2) {
            T inv_r3 = inv_r2 * inv_r;
            T iL4 = iL2 * iL2, iU4 = iU2 * iU2, ls2 = ls * ls;
            T app = T(-2) * sr_j_sq * inv_r3;
            T bpp = T(6) * iU4 - T(6) * ls2 * iL4;
            T lgpp = -ls2 * iL2 + iU2;
            out.d2I = T(0.5) * (T(2) * ls2 * iL3 - T(2) * iU3 +
                                T(0.25) * (app * b + T(2) * ap * bp + a * bpp) +
                                T(0.5) * (lgpp * inv_r - T(2) * lgp * inv_r2 + T(2) * lg * inv_r3));
        }
    }
    return out;
}

template <typename T>
struct Margins {
    T min_coll, min_step, min_max_switch, min_inner_kink;
};

template <typename T>
MAPLE_OBC2_HD inline void update_margins(Margins<T>& margins, T r, T or_i, T sr_j) {
    T shifted = r + sr_j - or_i;
    T step = std::abs(shifted);
    if (step < margins.min_step) margins.min_step = step;
    if (shifted >= T(0)) {
        T diff = std::abs(r - sr_j);
        T switch_margin = std::abs(or_i - diff);
        if (switch_margin < margins.min_max_switch) {
            margins.min_max_switch = switch_margin;
        }
        if (r < sr_j && switch_margin < margins.min_inner_kink) {
            margins.min_inner_kink = switch_margin;
        }
    }
}

}  // namespace maple_obc2

#undef MAPLE_OBC2_HD
