"""Strict IEEE-754 C++ native kernel for independent OBC-II/ACE E/F/H/HVP.

Compiles a shared library once into ``~/.cache/maple/`` using the host C++
compiler with ``-fno-fast-math -ffp-contract=off`` (strict IEEE-754 FP64/FP32).
Falls back cleanly to ``None`` if compilation is unavailable.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import warnings

import numpy as np

_PAIR_HEADER_SOURCE = Path(__file__).with_name("_obc2_pair.h").read_text(
    encoding="utf-8"
)

_CPP_SOURCE = r"""
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "_obc2_pair.h"

namespace {

using maple_obc2::eval_descreening;
using maple_obc2::Margins;
using maple_obc2::update_margins;

template <typename T>
struct Geom {
    std::vector<T> x, y, z, sr_sq, radius, inv_or;
    Geom(int N, const T* pos_A, const T* or_nm, const T* sr_nm)
        : x(N), y(N), z(N), sr_sq(N), radius(N), inv_or(N) {
        const T offset = T(0.009), scale_pos = T(0.1);
        for (int i = 0; i < N; ++i) {
            x[i] = pos_A[3 * i + 0] * scale_pos;
            y[i] = pos_A[3 * i + 1] * scale_pos;
            z[i] = pos_A[3 * i + 2] * scale_pos;
            sr_sq[i] = sr_nm[i] * sr_nm[i];
            radius[i] = or_nm[i] + offset;
            inv_or[i] = T(1) / or_nm[i];
        }
    }
};

template <typename T>
inline void store_status(
    bool coll, bool branch, bool born, bool pair_f, bool nonfin,
    const Margins<T>& m, uint8_t* out_failed, double* out_margins
) {
    out_failed[0] = coll ? 1 : 0;
    out_failed[1] = branch ? 1 : 0;
    out_failed[2] = born ? 1 : 0;
    out_failed[3] = pair_f ? 1 : 0;
    out_failed[4] = nonfin ? 1 : 0;
    out_margins[0] = static_cast<double>(m.min_coll);
    out_margins[1] = static_cast<double>(m.min_step);
    out_margins[2] = static_cast<double>(m.min_max_switch);
}

template <typename T>
void obc2_ef_one(
    int N, const T* pos_A, const T* q, const T* or_nm, const T* sr_nm,
    T c_self, T c_pair, int use_ace, int need_forces,
    T kink_margin, T inner_kink_margin, T kj_per_ha,
    double* out_energy, double* out_polar, double* out_nonpolar,
    T* out_forces, uint8_t* out_failed, double* out_margins
) {
    const T inf = std::numeric_limits<T>::infinity();
    const T ace_k = T(28.3919551), scale_pos = T(0.1);
    Geom<T> g(N, pos_A, or_nm, sr_nm);
    Margins<T> m{inf, inf, inf, inf};
    std::vector<T> I_sum(N, T(0));

    const size_t n_pairs = (N > 1) ? (size_t(N) * size_t(N - 1)) / 2 : 0;
    std::vector<T> p_r, p_inv_r, p_dx, p_dy, p_dz, p_dI_ij, p_dI_ji;
    if (need_forces && n_pairs > 0) {
        p_r.resize(n_pairs); p_inv_r.resize(n_pairs);
        p_dx.resize(n_pairs); p_dy.resize(n_pairs); p_dz.resize(n_pairs);
        p_dI_ij.resize(n_pairs); p_dI_ji.resize(n_pairs);
    }

    size_t pidx = 0;
    for (int i = 0; i < N; ++i) {
        const T xi = g.x[i], yi = g.y[i], zi = g.z[i];
        const T or_i = or_nm[i], sr_i = sr_nm[i], sr_i_sq = g.sr_sq[i];
        for (int j = i + 1; j < N; ++j) {
            T dx = xi - g.x[j], dy = yi - g.y[j], dz = zi - g.z[j];
            T r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < m.min_coll) m.min_coll = r;
            update_margins(m, r, or_i, sr_nm[j]);
            update_margins(m, r, or_nm[j], sr_i);
            T inv_r = (r > T(0)) ? (T(1) / r) : T(0);
            auto pij = eval_descreening(r, inv_r, or_i, sr_nm[j], g.sr_sq[j], need_forces ? 1 : 0);
            auto pji = eval_descreening(r, inv_r, or_nm[j], sr_i, sr_i_sq, need_forces ? 1 : 0);
            I_sum[i] += pij.I;
            I_sum[j] += pji.I;
            if (need_forces) {
                p_r[pidx] = r; p_inv_r[pidx] = inv_r;
                p_dx[pidx] = dx; p_dy[pidx] = dy; p_dz[pidx] = dz;
                p_dI_ij[pidx] = pij.dI; p_dI_ji[pidx] = pji.dI;
                ++pidx;
            }
        }
    }

    std::vector<T> B(N), psi(N), tanh_t(N);
    bool born_invalid = false;
    T self_e = T(0), np_e = T(0);
    for (int i = 0; i < N; ++i) {
        T p = I_sum[i] * or_nm[i], p2 = p * p;
        T tt = std::tanh(p - T(0.8) * p2 + T(4.85) * p2 * p);
        psi[i] = p; tanh_t[i] = tt;
        T denom = g.inv_or[i] - tt / g.radius[i];
        if (!std::isfinite(denom) || denom <= T(0)) born_invalid = true;
        B[i] = T(1) / denom;
        self_e += (q[i] * q[i]) / B[i];
        if (use_ace) {
            T rb = g.radius[i] / B[i], rb2 = rb * rb, ar = g.radius[i] + T(0.14);
            np_e += (ar * ar) * (rb2 * rb2 * rb2);
        }
    }
    self_e *= c_self;
    np_e = use_ace ? (ace_k * np_e) : T(0);

    std::vector<T> dE_dB;
    if (need_forces) {
        dE_dB.resize(N, T(0));
        for (int i = 0; i < N; ++i) {
            T val = -c_self * (q[i] * q[i]) / (B[i] * B[i]);
            if (use_ace) {
                T rb = g.radius[i] / B[i], rb2 = rb * rb, ar = g.radius[i] + T(0.14);
                val -= T(6) * ace_k * (ar * ar) * (rb2 * rb2 * rb2) / B[i];
            }
            dE_dB[i] = val;
        }
    }

    bool pair_f_invalid = false;
    T pair_e = T(0);
    std::vector<T> p_Vr_over_r;
    if (need_forces && n_pairs > 0) p_Vr_over_r.resize(n_pairs);

    pidx = 0;
    for (int i = 0; i < N; ++i) {
        const T Bi = B[i], qi = q[i], xi = g.x[i], yi = g.y[i], zi = g.z[i];
        for (int j = i + 1; j < N; ++j) {
            T r = need_forces ? p_r[pidx] : std::sqrt(
                (xi - g.x[j]) * (xi - g.x[j]) + (yi - g.y[j]) * (yi - g.y[j]) + (zi - g.z[j]) * (zi - g.z[j])
            );
            T r2 = r * r, P = Bi * B[j], w = r2 / (T(4) * P), E = std::exp(-w), f2 = r2 + P * E;
            if (!std::isfinite(f2) || f2 <= T(0)) pair_f_invalid = true;
            T f = std::sqrt(f2), qij = qi * q[j];
            pair_e += qij / f;
            if (need_forces) {
                T dE_df = -c_pair * qij / f2;
                T dE_dP = dE_df * (E * (T(1) + w) / (T(2) * f));
                dE_dB[i] += dE_dP * B[j];
                dE_dB[j] += dE_dP * Bi;
                p_Vr_over_r[pidx] = dE_df * (T(1) - T(0.25) * E) / f;
                ++pidx;
            }
        }
    }
    pair_e *= c_pair;
    T polar = self_e + pair_e, total = polar + np_e;

    store_status(
        m.min_coll <= kink_margin,
        (need_forces != 0) && (m.min_inner_kink <= inner_kink_margin),
        born_invalid, pair_f_invalid, !std::isfinite(total),
        m, out_failed, out_margins
    );
    *out_energy = static_cast<double>(total / kj_per_ha);
    *out_polar = static_cast<double>(polar / kj_per_ha);
    *out_nonpolar = static_cast<double>(np_e / kj_per_ha);

    if (need_forces) {
        std::vector<T> w_born(N), gx(N, T(0)), gy(N, T(0)), gz(N, T(0));
        for (int i = 0; i < N; ++i) {
            T p = psi[i], tt = tanh_t[i];
            T dB_dI = B[i] * B[i] * (T(1) - tt * tt) * (T(1) - T(1.6) * p + T(14.55) * p * p) * or_nm[i] / g.radius[i];
            w_born[i] = dE_dB[i] * dB_dI;
        }
        pidx = 0;
        for (int i = 0; i < N; ++i) {
            const T wi = w_born[i];
            for (int j = i + 1; j < N; ++j) {
                T pw = p_Vr_over_r[pidx] + (wi * p_dI_ij[pidx] + w_born[j] * p_dI_ji[pidx]) * p_inv_r[pidx];
                T fx = pw * p_dx[pidx], fy = pw * p_dy[pidx], fz = pw * p_dz[pidx];
                gx[i] += fx; gy[i] += fy; gz[i] += fz;
                gx[j] -= fx; gy[j] -= fy; gz[j] -= fz;
                ++pidx;
            }
        }
        const T fscale = -scale_pos / kj_per_ha;
        for (int i = 0; i < N; ++i) {
            out_forces[3 * i + 0] = gx[i] * fscale;
            out_forces[3 * i + 1] = gy[i] * fscale;
            out_forces[3 * i + 2] = gz[i] * fscale;
        }
    }
}

template <typename T>
void obc2_second_order(
    int N, const T* pos_A, const T* q, const T* or_nm, const T* sr_nm,
    T c_self, T c_pair, int use_ace, T kink_margin, T kj_per_ha,
    const T* direction_A, double* out_energy, T* out_forces,
    T* out_hess_or_hvp, uint8_t* out_failed, double* out_margins
) {
    const T inf = std::numeric_limits<T>::infinity();
    const T ace_k = T(28.3919551), scale_pos = T(0.1);
    const int D = 3 * N;
    Geom<T> g(N, pos_A, or_nm, sr_nm);
    Margins<T> m{inf, inf, inf, inf};
    std::vector<T> I_sum(N, T(0));
    const size_t n_pairs = (N > 1) ? (size_t(N) * size_t(N - 1)) / 2 : 0;

    std::vector<T> p_r(n_pairs), p_inv_r(n_pairs), p_ux(n_pairs), p_uy(n_pairs), p_uz(n_pairs);
    std::vector<T> p_dI_ij(n_pairs), p_dI_ji(n_pairs), p_d2I_ij(n_pairs), p_d2I_ji(n_pairs);

    size_t pidx = 0;
    for (int i = 0; i < N; ++i) {
        const T xi = g.x[i], yi = g.y[i], zi = g.z[i];
        const T or_i = or_nm[i], sr_i = sr_nm[i], sr_i_sq = g.sr_sq[i];
        for (int j = i + 1; j < N; ++j) {
            T dx = xi - g.x[j], dy = yi - g.y[j], dz = zi - g.z[j];
            T r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < m.min_coll) m.min_coll = r;
            update_margins(m, r, or_i, sr_nm[j]);
            update_margins(m, r, or_nm[j], sr_i);
            T inv_r = (r > T(0)) ? (T(1) / r) : T(0);
            auto pij = eval_descreening(r, inv_r, or_i, sr_nm[j], g.sr_sq[j], 2);
            auto pji = eval_descreening(r, inv_r, or_nm[j], sr_i, sr_i_sq, 2);
            I_sum[i] += pij.I; I_sum[j] += pji.I;
            p_r[pidx] = r; p_inv_r[pidx] = inv_r;
            p_ux[pidx] = dx * inv_r; p_uy[pidx] = dy * inv_r; p_uz[pidx] = dz * inv_r;
            p_dI_ij[pidx] = pij.dI; p_dI_ji[pidx] = pji.dI;
            p_d2I_ij[pidx] = pij.d2I; p_d2I_ji[pidx] = pji.d2I;
            ++pidx;
        }
    }

    std::vector<T> B(N), Bp(N), Bpp(N), E_B(N, T(0)), E_BB_diag(N, T(0));
    bool born_invalid = false;
    T self_e = T(0), np_e = T(0);
    for (int i = 0; i < N; ++i) {
        T p = I_sum[i] * or_nm[i], p2 = p * p;
        T tt = std::tanh(p - T(0.8) * p2 + T(4.85) * p2 * p), S = T(1) - tt * tt;
        T tp = T(1) - T(1.6) * p + T(14.55) * p2, tpp = T(-1.6) + T(29.1) * p;
        T denom = g.inv_or[i] - tt / g.radius[i];
        if (!std::isfinite(denom) || denom <= T(0)) born_invalid = true;
        T Bi = T(1) / denom, B2 = Bi * Bi, B3 = B2 * Bi;
        B[i] = Bi;
        Bp[i] = B2 * S * tp * or_nm[i] / g.radius[i];
        Bpp[i] = T(2) * Bp[i] * Bp[i] / Bi
                 + B2 * (or_nm[i] * or_nm[i] / g.radius[i]) * S * (tpp - T(2) * tt * tp * tp);
        T q2 = q[i] * q[i];
        self_e += q2 / Bi;
        E_B[i] = -c_self * q2 / B2;
        E_BB_diag[i] = T(2) * c_self * q2 / B3;
        if (use_ace) {
            T rb = g.radius[i] / Bi, rb2 = rb * rb, ar = g.radius[i] + T(0.14);
            T ace_i = ace_k * (ar * ar) * (rb2 * rb2 * rb2);
            np_e += ace_i;
            E_B[i] -= T(6) * ace_i / Bi;
            E_BB_diag[i] += T(42) * ace_i / B2;
        }
    }
    self_e *= c_self;

    bool pair_f_invalid = false;
    T pair_e = T(0);
    std::vector<T> p_Vr(n_pairs), p_Vrr(n_pairs), p_VrP(n_pairs);
    std::vector<T> M(size_t(N) * size_t(N), T(0));

    pidx = 0;
    for (int i = 0; i < N; ++i) {
        const T Bi = B[i], qi = q[i];
        for (int j = i + 1; j < N; ++j) {
            T r = p_r[pidx], r2 = r * r, Bj = B[j], P = Bi * Bj, inv_P = T(1) / P;
            T w = r2 * T(0.25) * inv_P, E = std::exp(-w), f2 = r2 + P * E;
            if (!std::isfinite(f2) || f2 <= T(0)) pair_f_invalid = true;
            T f = std::sqrt(f2), inv_f = T(1) / f, inv_f2 = inv_f * inv_f, qij = qi * q[j];
            pair_e += qij * inv_f;
            T f_r = r * (T(1) - T(0.25) * E) * inv_f;
            T f_P = T(0.5) * E * (T(1) + w) * inv_f;
            T f_rr = (T(1) - T(0.25) * E + T(0.5) * w * E - f_r * f_r) * inv_f;
            T f_rP = (-T(0.25) * r * w * E * inv_P - f_r * f_P) * inv_f;
            T f_PP = (T(0.5) * E * w * w * inv_P - f_P * f_P) * inv_f;
            T cq = c_pair * qij;
            T V_r = -cq * f_r * inv_f2, V_P = -cq * f_P * inv_f2;
            T V_rr = cq * (T(2) * f_r * f_r * inv_f - f_rr) * inv_f2;
            T V_rP = cq * (T(2) * f_r * f_P * inv_f - f_rP) * inv_f2;
            T V_PP = cq * (T(2) * f_P * f_P * inv_f - f_PP) * inv_f2;
            p_Vr[pidx] = V_r; p_Vrr[pidx] = V_rr; p_VrP[pidx] = V_rP;
            E_B[i] += V_P * Bj; E_B[j] += V_P * Bi;
            E_BB_diag[i] += V_PP * Bj * Bj; E_BB_diag[j] += V_PP * Bi * Bi;
            T M_ij = (V_P + V_PP * P) * Bp[i] * Bp[j];
            M[size_t(i) * N + j] = M_ij; M[size_t(j) * N + i] = M_ij;
            ++pidx;
        }
    }
    pair_e *= c_pair;
    T total = (self_e + pair_e) + np_e;

    bool coll = (m.min_coll <= kink_margin);
    bool branch = (m.min_step <= kink_margin) || (m.min_max_switch <= kink_margin);
    bool nonfin = !std::isfinite(total);
    store_status(coll, branch, born_invalid, pair_f_invalid, nonfin, m, out_failed, out_margins);
    if (out_energy != nullptr) *out_energy = static_cast<double>(total / kj_per_ha);
    if (coll || branch || born_invalid || pair_f_invalid || nonfin) return;

    std::vector<T> w_born(N);
    for (int i = 0; i < N; ++i) {
        w_born[i] = E_B[i] * Bp[i];
        M[size_t(i) * N + i] = E_BB_diag[i] * Bp[i] * Bp[i] + E_B[i] * Bpp[i];
    }
    const T hscale = (scale_pos * scale_pos) / kj_per_ha;

    if (direction_A != nullptr) {
        const T fscale = -scale_pos / kj_per_ha;
        std::vector<T> gx(N, T(0)), gy(N, T(0)), gz(N, T(0)), hv(D, T(0)), Jv(N, T(0)), Cv(N, T(0));
        pidx = 0;
        for (int i = 0; i < N; ++i) {
            const T wi = w_born[i], Bi = B[i], Bpi = Bp[i];
            const T vix = direction_A[3 * i], viy = direction_A[3 * i + 1], viz = direction_A[3 * i + 2];
            for (int j = i + 1; j < N; ++j) {
                T ux = p_ux[pidx], uy = p_uy[pidx], uz = p_uz[pidx], inv_r = p_inv_r[pidx];
                T dI_ij = p_dI_ij[pidx], dI_ji = p_dI_ji[pidx];
                T G = p_Vr[pidx] + wi * dI_ij + w_born[j] * dI_ji;
                T K = p_Vrr[pidx] + wi * p_d2I_ij[pidx] + w_born[j] * p_d2I_ji[pidx];
                if (out_forces != nullptr) {
                    gx[i] += G * ux; gy[i] += G * uy; gz[i] += G * uz;
                    gx[j] -= G * ux; gy[j] -= G * uy; gz[j] -= G * uz;
                }
                T dvx = vix - direction_A[3 * j], dvy = viy - direction_A[3 * j + 1], dvz = viz - direction_A[3 * j + 2];
                T dv_dot_u = dvx * ux + dvy * uy + dvz * uz;
                T g_over_r = G * inv_r, km = (K - g_over_r) * dv_dot_u;
                T hx = km * ux + g_over_r * dvx, hy = km * uy + g_over_r * dvy, hz = km * uz + g_over_r * dvz;
                hv[3 * i] += hx; hv[3 * i + 1] += hy; hv[3 * i + 2] += hz;
                hv[3 * j] -= hx; hv[3 * j + 1] -= hy; hv[3 * j + 2] -= hz;
                Jv[i] += dI_ij * dv_dot_u; Jv[j] += dI_ji * dv_dot_u;
                Cv[i] += (Bpi * p_VrP[pidx] * B[j]) * dv_dot_u;
                Cv[j] += (Bp[j] * p_VrP[pidx] * Bi) * dv_dot_u;
                ++pidx;
            }
        }
        std::vector<T> a(N, T(0));
        for (int i = 0; i < N; ++i) {
            T acc = Cv[i];
            const T* Mi = &M[size_t(i) * N];
            for (int j = 0; j < N; ++j) acc += Mi[j] * Jv[j];
            a[i] = acc;
        }
        pidx = 0;
        for (int i = 0; i < N; ++i) {
            const T ai = a[i], bi = Jv[i], Bi = B[i], Bpi = Bp[i];
            for (int j = i + 1; j < N; ++j) {
                T coeff = ai * p_dI_ij[pidx] + a[j] * p_dI_ji[pidx]
                        + bi * (Bpi * p_VrP[pidx] * B[j]) + Jv[j] * (Bp[j] * p_VrP[pidx] * Bi);
                T hx = coeff * p_ux[pidx], hy = coeff * p_uy[pidx], hz = coeff * p_uz[pidx];
                hv[3 * i] += hx; hv[3 * i + 1] += hy; hv[3 * i + 2] += hz;
                hv[3 * j] -= hx; hv[3 * j + 1] -= hy; hv[3 * j + 2] -= hz;
                ++pidx;
            }
        }
        for (int idx = 0; idx < D; ++idx) out_hess_or_hvp[idx] = hv[idx] * hscale;
        if (out_forces != nullptr) {
            for (int i = 0; i < N; ++i) {
                out_forces[3 * i] = gx[i] * fscale;
                out_forces[3 * i + 1] = gy[i] * fscale;
                out_forces[3 * i + 2] = gz[i] * fscale;
            }
        }
        return;
    }

    // Full closed-form analytical Hessian: H = H_pair + J^T M J + J^T C + C^T J
    std::vector<T> H(size_t(D) * size_t(D), T(0));
    std::vector<T> J(size_t(N) * size_t(D), T(0)), C(size_t(N) * size_t(D), T(0));
    pidx = 0;
    for (int i = 0; i < N; ++i) {
        const T wi = w_born[i], Bi = B[i], Bpi = Bp[i];
        for (int j = i + 1; j < N; ++j) {
            T u[3] = {p_ux[pidx], p_uy[pidx], p_uz[pidx]};
            T dI_ij = p_dI_ij[pidx], dI_ji = p_dI_ji[pidx];
            T G = p_Vr[pidx] + wi * dI_ij + w_born[j] * dI_ji;
            T K = p_Vrr[pidx] + wi * p_d2I_ij[pidx] + w_born[j] * p_d2I_ji[pidx];
            T g_over_r = G * p_inv_r[pidx], km = K - g_over_r;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    T blk = km * u[a] * u[b] + ((a == b) ? g_over_r : T(0));
                    H[size_t(3 * i + a) * D + (3 * i + b)] += blk;
                    H[size_t(3 * j + a) * D + (3 * j + b)] += blk;
                    H[size_t(3 * i + a) * D + (3 * j + b)] -= blk;
                    H[size_t(3 * j + a) * D + (3 * i + b)] -= blk;
                }
            T c_ij = Bpi * p_VrP[pidx] * B[j], c_ji = Bp[j] * p_VrP[pidx] * Bi;
            for (int a = 0; a < 3; ++a) {
                T j_ij = dI_ij * u[a], j_ji = dI_ji * u[a], cv_ij = c_ij * u[a], cv_ji = c_ji * u[a];
                J[size_t(i) * D + (3 * i + a)] += j_ij;  J[size_t(i) * D + (3 * j + a)] -= j_ij;
                J[size_t(j) * D + (3 * j + a)] -= j_ji;  J[size_t(j) * D + (3 * i + a)] += j_ji;
                C[size_t(i) * D + (3 * i + a)] += cv_ij; C[size_t(i) * D + (3 * j + a)] -= cv_ij;
                C[size_t(j) * D + (3 * j + a)] -= cv_ji; C[size_t(j) * D + (3 * i + a)] += cv_ji;
            }
            ++pidx;
        }
    }
    std::vector<T> Q(size_t(N) * size_t(D), T(0));
    for (int i = 0; i < N; ++i) {
        T* Qi = &Q[size_t(i) * D];
        const T* Ci = &C[size_t(i) * D];
        for (int col = 0; col < D; ++col) Qi[col] = Ci[col];
        const T* Mi = &M[size_t(i) * N];
        for (int k = 0; k < N; ++k) {
            T mik = Mi[k];
            const T* Jk = &J[size_t(k) * D];
            for (int col = 0; col < D; ++col) Qi[col] += mik * Jk[col];
        }
    }
    for (int k = 0; k < N; ++k) {
        const T *Jk = &J[size_t(k) * D], *Qk = &Q[size_t(k) * D], *Ck = &C[size_t(k) * D];
        for (int r = 0; r < D; ++r) {
            T jkr = Jk[r], ckr = Ck[r];
            T* Hr = &H[size_t(r) * D];
            for (int c = r; c < D; ++c) Hr[c] += jkr * Qk[c] + ckr * Jk[c];
        }
    }
    for (int r = 0; r < D; ++r) {
        out_hess_or_hvp[size_t(r) * D + r] = H[size_t(r) * D + r] * hscale;
        for (int c = r + 1; c < D; ++c) {
            T val = H[size_t(r) * D + c] * hscale;
            out_hess_or_hvp[size_t(r) * D + c] = val;
            out_hess_or_hvp[size_t(c) * D + r] = val;
        }
    }
}

} // namespace

#define DEFINE_OBC2_API(SFX, T) \
void obc2_ef_##SFX(int B, int N, const T* pos_A, const T* q, const T* or_nm, const T* sr_nm, \
    T c_self, T c_pair, int use_ace, int need_forces, T km, T ikm, T kj_per_ha, \
    double* out_e, double* out_p, double* out_np, T* out_f, uint8_t* out_fail, double* out_m) { \
    _Pragma("omp parallel for schedule(static) if (B >= 8)") \
    for (int b = 0; b < B; ++b) { \
        obc2_ef_one<T>(N, pos_A + size_t(b) * N * 3, q, or_nm, sr_nm, c_self, c_pair, use_ace, \
            need_forces, km, ikm, kj_per_ha, out_e + b, out_p + b, out_np + b, \
            need_forces ? (out_f + size_t(b) * N * 3) : nullptr, \
            out_fail + size_t(b) * 5, out_m + size_t(b) * 3); \
    } \
} \
void obc2_hessian_##SFX(int N, const T* pos_A, const T* q, const T* or_nm, const T* sr_nm, \
    T c_self, T c_pair, int use_ace, T km, T kj_per_ha, T* out_h, uint8_t* out_fail, double* out_m) { \
    obc2_second_order<T>(N, pos_A, q, or_nm, sr_nm, c_self, c_pair, use_ace, km, kj_per_ha, \
        nullptr, nullptr, nullptr, out_h, out_fail, out_m); \
} \
void obc2_directional_##SFX(int N, const T* pos_A, const T* q, const T* or_nm, const T* sr_nm, \
    T c_self, T c_pair, int use_ace, T km, T kj_per_ha, const T* dir_A, \
    double* out_e, T* out_f, T* out_hv, uint8_t* out_fail, double* out_m) { \
    obc2_second_order<T>(N, pos_A, q, or_nm, sr_nm, c_self, c_pair, use_ace, km, kj_per_ha, \
        dir_A, out_e, out_f, out_hv, out_fail, out_m); \
}

extern "C" {
DEFINE_OBC2_API(f64, double)
DEFINE_OBC2_API(f32, float)
}
"""

_LOAD_LOCK = threading.Lock()
_LOADED = False
_LIB: ctypes.CDLL | None = None
_P_D = ctypes.POINTER(ctypes.c_double)
_P_U8 = ctypes.POINTER(ctypes.c_uint8)


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_i = ctypes.c_int
    for sfx, c_t in (("f64", ctypes.c_double), ("f32", ctypes.c_float)):
        p_t = ctypes.POINTER(c_t)
        for name, argtypes in (
            (f"obc2_ef_{sfx}", [c_i, c_i, p_t, p_t, p_t, p_t, c_t, c_t, c_i, c_i, c_t, c_t, c_t, _P_D, _P_D, _P_D, p_t, _P_U8, _P_D]),
            (f"obc2_hessian_{sfx}", [c_i, p_t, p_t, p_t, p_t, c_t, c_t, c_i, c_t, c_t, p_t, _P_U8, _P_D]),
            (f"obc2_directional_{sfx}", [c_i, p_t, p_t, p_t, p_t, c_t, c_t, c_i, c_t, c_t, p_t, _P_D, p_t, p_t, _P_U8, _P_D]),
        ):
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = None
    return lib


def get_obc2_native_lib() -> ctypes.CDLL | None:
    """Return the compiled strict-IEEE C++ OBC-II library, or None if unavailable."""
    global _LOADED, _LIB
    if _LOADED:
        return _LIB
    with _LOAD_LOCK:
        if _LOADED:
            return _LIB
        if os.environ.get("MAPLE_OBC2_DISABLE_NATIVE", "").strip().lower() in {"1", "true", "yes", "on"}:
            _LOADED = True
            return None
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            _LOADED = True
            return None
        digest = hashlib.sha256(
            (_CPP_SOURCE + "\0" + _PAIR_HEADER_SOURCE).encode("utf-8")
        ).hexdigest()[:16]
        cache_dir = Path(os.environ.get("MAPLE_CACHE_DIR", str(Path.home() / ".cache" / "maple")))
        so_path = cache_dir / f"obc2_native_{digest}.so"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            if not so_path.is_file():
                with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
                    cpp_path, tmp_so = Path(tmp) / "obc2_native.cpp", Path(tmp) / "obc2_native.so"
                    cpp_path.write_text(_CPP_SOURCE, encoding="utf-8")
                    cpp_path.with_name("_obc2_pair.h").write_text(
                        _PAIR_HEADER_SOURCE, encoding="utf-8"
                    )
                    base = [
                        compiler, "-O3", "-std=c++17", "-shared", "-fPIC",
                        "-fno-fast-math", "-ffp-contract=off", "-march=native",
                        str(cpp_path), "-o", str(tmp_so),
                    ]
                    res = subprocess.run(base + ["-fopenmp"], capture_output=True, check=False, timeout=60)
                    if res.returncode != 0:
                        res = subprocess.run(base, capture_output=True, check=False, timeout=60)
                    if res.returncode != 0 or not tmp_so.is_file():
                        warnings.warn(
                            "Native OBC-II compilation failed; using the Torch backend. "
                            f"Compiler: {compiler}. Error: {res.stderr[-1000:]}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        _LOADED = True
                        return None
                    os.replace(tmp_so, so_path)
            _LIB = _configure_signatures(ctypes.CDLL(str(so_path)))
        except Exception as error:
            warnings.warn(
                "Native OBC-II load failed; using the Torch backend. "
                f"{type(error).__name__}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            _LIB = None
        _LOADED = True
        return _LIB


def _prep(is_fp32: bool, *arrays: np.ndarray):
    dtype = np.float32 if is_fp32 else np.float64
    p_t = ctypes.POINTER(ctypes.c_float if is_fp32 else ctypes.c_double)
    return dtype, p_t, tuple(np.ascontiguousarray(a, dtype=dtype) for a in arrays)


# ``obc2_ef`` parallelizes over geometries only for B >= 8 (``if (B >= 8)``).
NATIVE_SERIAL_BATCH = 7


def native_members_in_flight(members: int) -> int:
    """Geometries whose pair arrays are resident at once in ``obc2_ef``.

    The batch loop is OpenMP-parallel only for ``B >= 8`` (one geometry per
    thread); smaller batches run one geometry at a time.  The thread count is
    ``OMP_NUM_THREADS`` or, like libgomp, the CPUs this process may run on.
    """
    if members <= NATIVE_SERIAL_BATCH:
        return 1
    threads = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if threads.isdigit() and int(threads) > 0:
        count = int(threads)
    elif hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    else:
        count = os.cpu_count() or 1
    return min(members, count)


def native_ef(
    positions_angstrom: np.ndarray, charges: np.ndarray, or_nm: np.ndarray, sr_nm: np.ndarray,
    *, c_self: float, c_pair: float, use_ace: bool, need_forces: bool, is_fp32: bool,
    kink_margin: float, inner_kink_margin: float, kj_per_ha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray] | None:
    """Evaluate single or batched (B, N, 3) OBC-II E/F in strict IEEE FP64/FP32."""
    lib = get_obc2_native_lib()
    if lib is None:
        return None
    dtype, p_t, (pos, q, o, s) = _prep(is_fp32, positions_angstrom, charges, or_nm, sr_nm)
    if pos.ndim == 2:
        pos = pos[None, :, :]
    B, N, _ = pos.shape
    out_e, out_p, out_np = np.empty(B, dtype=np.float64), np.empty(B, dtype=np.float64), np.empty(B, dtype=np.float64)
    out_f = np.empty((B, N, 3), dtype=dtype) if need_forces else None
    out_failed, out_margins = np.empty((B, 5), dtype=np.uint8), np.empty((B, 3), dtype=np.float64)
    fn = lib.obc2_ef_f32 if is_fp32 else lib.obc2_ef_f64
    fn(
        B, N, pos.ctypes.data_as(p_t), q.ctypes.data_as(p_t), o.ctypes.data_as(p_t), s.ctypes.data_as(p_t),
        c_self, c_pair, int(use_ace), int(need_forces), kink_margin, inner_kink_margin, kj_per_ha,
        out_e.ctypes.data_as(_P_D), out_p.ctypes.data_as(_P_D), out_np.ctypes.data_as(_P_D),
        out_f.ctypes.data_as(p_t) if out_f is not None else None,
        out_failed.ctypes.data_as(_P_U8), out_margins.ctypes.data_as(_P_D),
    )
    return out_e, out_p, out_np, out_f, out_failed, out_margins


def native_hessian(
    positions_angstrom: np.ndarray, charges: np.ndarray, or_nm: np.ndarray, sr_nm: np.ndarray,
    *, c_self: float, c_pair: float, use_ace: bool, is_fp32: bool, kink_margin: float, kj_per_ha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Evaluate closed-form analytical (3N, 3N) OBC-II Hessian in Hartree/A^2."""
    lib = get_obc2_native_lib()
    if lib is None:
        return None
    dtype, p_t, (pos, q, o, s) = _prep(is_fp32, positions_angstrom, charges, or_nm, sr_nm)
    N = pos.shape[0]
    out_h = np.empty((3 * N, 3 * N), dtype=dtype)
    out_failed, out_margins = np.empty(5, dtype=np.uint8), np.empty(3, dtype=np.float64)
    fn = lib.obc2_hessian_f32 if is_fp32 else lib.obc2_hessian_f64
    fn(
        N, pos.ctypes.data_as(p_t), q.ctypes.data_as(p_t), o.ctypes.data_as(p_t), s.ctypes.data_as(p_t),
        c_self, c_pair, int(use_ace), kink_margin, kj_per_ha,
        out_h.ctypes.data_as(p_t), out_failed.ctypes.data_as(_P_U8), out_margins.ctypes.data_as(_P_D),
    )
    return out_h, out_failed, out_margins


def native_directional(
    positions_angstrom: np.ndarray, direction_angstrom: np.ndarray, charges: np.ndarray,
    or_nm: np.ndarray, sr_nm: np.ndarray,
    *, c_self: float, c_pair: float, use_ace: bool, is_fp32: bool, kink_margin: float, kj_per_ha: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Evaluate O(N^2) matrix-free OBC-II (E, F, Hv) without materializing H."""
    lib = get_obc2_native_lib()
    if lib is None:
        return None
    dtype, p_t, (pos, q, o, s, direction) = _prep(
        is_fp32, positions_angstrom, charges, or_nm, sr_nm, direction_angstrom
    )
    N = pos.shape[0]
    direction = np.ascontiguousarray(direction.reshape(3 * N), dtype=dtype)
    out_e = np.empty(1, dtype=np.float64)
    out_f, out_hv = np.empty((N, 3), dtype=dtype), np.empty(3 * N, dtype=dtype)
    out_failed, out_margins = np.empty(5, dtype=np.uint8), np.empty(3, dtype=np.float64)
    fn = lib.obc2_directional_f32 if is_fp32 else lib.obc2_directional_f64
    fn(
        N, pos.ctypes.data_as(p_t), q.ctypes.data_as(p_t), o.ctypes.data_as(p_t), s.ctypes.data_as(p_t),
        c_self, c_pair, int(use_ace), kink_margin, kj_per_ha, direction.ctypes.data_as(p_t),
        out_e.ctypes.data_as(_P_D), out_f.ctypes.data_as(p_t), out_hv.ctypes.data_as(p_t),
        out_failed.ctypes.data_as(_P_U8), out_margins.ctypes.data_as(_P_D),
    )
    return float(out_e[0]), out_f, out_hv, out_failed, out_margins
