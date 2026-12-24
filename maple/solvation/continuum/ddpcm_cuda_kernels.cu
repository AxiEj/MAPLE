// Native CUDA C++ matrix-free ddPCM kernels & GPU-resident CGS2 GMRES engine.
//
// Pure C-ABI shared library (zero PyTorch C++ ABI dependency; invoked via ctypes
// on PyTorch's active CUDA stream). Implements exact ddX 0.8.0 ddPCM equations
// for lmax=5 in IEEE-754 float32 and float64 without --use_fast_math:
//
//   1. Fused overlap partition + exposed-node compaction + D_diag + 36x36 SMEM LU
//   2. SMEM-tiled point-source Phi & RHS b = -Y^T (w * u * Phi)
//   3. Register-streaming SMEM-tiled exposed-compacted R_eps & R_eps^T (lmax=5)
//   4. Zero-l_blocks matrix-free chi>0-skipping L & L^T (lmax=5)
//   5. In-SMEM 36x36 LU preconditioner (forward & transpose)
//   6. C++ GPU-resident batched CGS2 GMRES with exact algebraic shift
//        R_eps v0 = -(4*pi/(eps-1)) b,  y = b + v0,  alpha = mu - (4*pi/(eps-1)) lam
//   7. SMEM-tiled register-streaming 1st-order gradients (D_grad, overlap_grad, phi_bwd)

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

namespace {

constexpr int Q5 = 36;
constexpr int Q6 = 49;
constexpr double PI_D = 3.14159265358979323846264338327950288;

// Exact double-precision recurrence constants for orthonormal real solid harmonics
// up to lmax=6 (sectoral[m], subdiag[m], vert_a[m][l], vert_b[m][l]).
// Values match ddpcm_triton._harmonic_recurrence_tables_np identically.
constexpr double C_SEC0 = 0.28209479177387814347403972578038629; // 1 / sqrt(4*pi)
constexpr double C_SEC1 = 1.73205080756887729352744634150587237; // sqrt(3)
constexpr double C_SEC2 = 1.11803398874989484820458683436563812; // sqrt(5/4)
constexpr double C_SEC3 = 1.08012344973464336570233099110334909; // sqrt(7/6)
constexpr double C_SEC4 = 1.06066017177982128660126654315727356; // sqrt(9/8)
constexpr double C_SEC5 = 1.04880884817015154699145351367993757; // sqrt(11/10)
constexpr double C_SEC6 = 1.04083299973306636827756455267963487; // sqrt(13/12)

constexpr double C_SUB0 = 1.73205080756887729352744634150587237; // sqrt(3)
constexpr double C_SUB1 = 2.23606797749978969640917366873127624; // sqrt(5)
constexpr double C_SUB2 = 2.64575131106459059050161575363926043; // sqrt(7)
constexpr double C_SUB3 = 3.00000000000000000000000000000000000; // sqrt(9)
constexpr double C_SUB4 = 3.31662479035539984911493273667068668; // sqrt(11)
constexpr double C_SUB5 = 3.60555127546398929311922126747049595; // sqrt(13)

// vert_a[m][l] = sqrt((2l+1)(2l-1) / ((l-m)(l+m)))
// vert_b[m][l] = sqrt((2l+1)(l-m-1)(l+m-1) / ((2l-3)(l-m)(l+m)))

__host__ __device__ constexpr double c_sqrt_iter(double x, double g, int n) {
    return n == 0 ? g : c_sqrt_iter(x, 0.5 * (g + x / g), n - 1);
}
__host__ __device__ constexpr double c_sqrt(double x) {
    return x <= 0.0 ? 0.0 : c_sqrt_iter(x, x > 1.0 ? x : 1.0, 24);
}
__host__ __device__ constexpr double VA(int m, int l) {
    return c_sqrt(double((2 * l + 1) * (2 * l - 1)) / double((l - m) * (l + m)));
}
__host__ __device__ constexpr double VB(int m, int l) {
    return c_sqrt(
        double((2 * l + 1) * (l - m - 1) * (l + m - 1)) /
        double((2 * l - 3) * (l - m) * (l + m)));
}

template <typename T>
__device__ __forceinline__ T d_rsqrt(T x);
template <>
__device__ __forceinline__ float d_rsqrt<float>(float x) {
    return rsqrtf(x);
}
template <>
__device__ __forceinline__ double d_rsqrt<double>(double x) {
    return rsqrt(x);
}

template <typename T>
__device__ __forceinline__ T d_sqrt(T x);
template <>
__device__ __forceinline__ float d_sqrt<float>(float x) {
    return sqrtf(x);
}
template <>
__device__ __forceinline__ double d_sqrt<double>(double x) {
    return sqrt(x);
}

template <typename T>
__device__ __forceinline__ T d_abs(T x);
template <>
__device__ __forceinline__ float d_abs<float>(float x) {
    return fabsf(x);
}
template <>
__device__ __forceinline__ double d_abs<double>(double x) {
    return fabs(x);
}

template <typename T>
__device__ __forceinline__ T d_fma(T a, T b, T c);
template <>
__device__ __forceinline__ float d_fma<float>(float a, float b, float c) {
    return fmaf(a, b, c);
}
template <>
__device__ __forceinline__ double d_fma<double>(double a, double b, double c) {
    return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename T, int MAX_WARPS = 8>
__device__ __forceinline__ T block_reduce_sum(T val, T* smem_buf) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem_buf[wid] = val;
    __syncthreads();
    T res = T(0);
    if (wid == 0) {
        res = (lane < nwarps) ? smem_buf[lane] : T(0);
        res = warp_reduce_sum(res);
    }
    __syncthreads();
    return res;
}

template <typename T>
__device__ __forceinline__ void block_reduce_sum3(
    T v0, T v1, T v2, T* smem_buf, T& o0, T& o1, T& o2) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    v2 = warp_reduce_sum(v2);
    if (lane == 0) {
        smem_buf[0 * 8 + wid] = v0;
        smem_buf[1 * 8 + wid] = v1;
        smem_buf[2 * 8 + wid] = v2;
    }
    __syncthreads();
    if (wid == 0) {
        T r0 = (lane < nwarps) ? smem_buf[0 * 8 + lane] : T(0);
        T r1 = (lane < nwarps) ? smem_buf[1 * 8 + lane] : T(0);
        T r2 = (lane < nwarps) ? smem_buf[2 * 8 + lane] : T(0);
        o0 = warp_reduce_sum(r0);
        o1 = warp_reduce_sum(r1);
        o2 = warp_reduce_sum(r2);
    }
    __syncthreads();
}

// Warp-segmented FP64 force accumulation by atom index (uniform warp call!).
// Since flat_atom is sorted contiguously per atom i, >90% of warps hit the
// single-atomicAdd fast path.
__device__ __forceinline__ void warp_accum_force_by_atom(
    int my_bi, double fx, double fy, double fz, double* gc_f64) {
    int lane = threadIdx.x & 31;
    int bi0 = __shfl_sync(0xffffffffu, my_bi, 0);
    if (bi0 >= 0 && __all_sync(0xffffffffu, my_bi == bi0)) {
        fx = warp_reduce_sum(fx);
        fy = warp_reduce_sum(fy);
        fz = warp_reduce_sum(fz);
        if (lane == 0) {
            atomicAdd(&gc_f64[bi0 * 3 + 0], fx);
            atomicAdd(&gc_f64[bi0 * 3 + 1], fy);
            atomicAdd(&gc_f64[bi0 * 3 + 2], fz);
        }
        return;
    }
    if (my_bi >= 0) {
        atomicAdd(&gc_f64[my_bi * 3 + 0], fx);
        atomicAdd(&gc_f64[my_bi * 3 + 1], fy);
        atomicAdd(&gc_f64[my_bi * 3 + 2], fz);
    }
}

// ============================================================================
// Pure-register solid harmonic evaluators (ZERO local arrays, ZERO spill!)
// ============================================================================

// Evaluate sum_{q=1}^{35} I_q(v) * c[q] for lmax=5 via Kelvin inversion.
// Note: c[0] is skipped because double_scale[0] == 0 identically.
template <typename T>
__device__ __forceinline__ T eval_irr_l5_dot(
    T vx, T vy, T vz, const T* __restrict__ c) {
    T r2 = vx * vx + vy * vy + vz * vz;
    T inv_r = d_rsqrt(r2);
    T inv_r2 = inv_r * inv_r;
    T tx = vx * inv_r2;
    T ty = vy * inv_r2;
    T tz = vz * inv_r2;

    T acc = T(0);
    // m = 0 (indices 2, 6, 12, 20, 30)
    T c00 = T(C_SEC0) * inv_r;
    T c10 = (T(C_SUB0) * tz) * c00;
    acc = d_fma(c10, c[2], acc);
    T c20 = d_fma(T(VA(0, 2)) * tz, c10, -(T(VB(0, 2)) * inv_r2) * c00);
    acc = d_fma(c20, c[6], acc);
    T c30 = d_fma(T(VA(0, 3)) * tz, c20, -(T(VB(0, 3)) * inv_r2) * c10);
    acc = d_fma(c30, c[12], acc);
    T c40 = d_fma(T(VA(0, 4)) * tz, c30, -(T(VB(0, 4)) * inv_r2) * c20);
    acc = d_fma(c40, c[20], acc);
    T c50 = d_fma(T(VA(0, 5)) * tz, c40, -(T(VB(0, 5)) * inv_r2) * c30);
    acc = d_fma(c50, c[30], acc);

    // m = 1 (s: 1,5,11,19,29; c: 3,7,13,21,31)
    T c11 = T(C_SEC1) * tx * c00;
    T s11 = T(C_SEC1) * ty * c00;
    acc = d_fma(c11, c[3], d_fma(s11, c[1], acc));
    T c21 = (T(C_SUB1) * tz) * c11;
    T s21 = (T(C_SUB1) * tz) * s11;
    acc = d_fma(c21, c[7], d_fma(s21, c[5], acc));
    T c31 = d_fma(T(VA(1, 3)) * tz, c21, -(T(VB(1, 3)) * inv_r2) * c11);
    T s31 = d_fma(T(VA(1, 3)) * tz, s21, -(T(VB(1, 3)) * inv_r2) * s11);
    acc = d_fma(c31, c[13], d_fma(s31, c[11], acc));
    T c41 = d_fma(T(VA(1, 4)) * tz, c31, -(T(VB(1, 4)) * inv_r2) * c21);
    T s41 = d_fma(T(VA(1, 4)) * tz, s31, -(T(VB(1, 4)) * inv_r2) * s21);
    acc = d_fma(c41, c[21], d_fma(s41, c[19], acc));
    T c51 = d_fma(T(VA(1, 5)) * tz, c41, -(T(VB(1, 5)) * inv_r2) * c31);
    T s51 = d_fma(T(VA(1, 5)) * tz, s41, -(T(VB(1, 5)) * inv_r2) * s31);
    acc = d_fma(c51, c[31], d_fma(s51, c[29], acc));

    // m = 2 (s: 4,10,18,28; c: 8,14,22,32)
    T c22 = T(C_SEC2) * (tx * c11 - ty * s11);
    T s22 = T(C_SEC2) * (tx * s11 + ty * c11);
    acc = d_fma(c22, c[8], d_fma(s22, c[4], acc));
    T c32 = (T(C_SUB2) * tz) * c22;
    T s32 = (T(C_SUB2) * tz) * s22;
    acc = d_fma(c32, c[14], d_fma(s32, c[10], acc));
    T c42 = d_fma(T(VA(2, 4)) * tz, c32, -(T(VB(2, 4)) * inv_r2) * c22);
    T s42 = d_fma(T(VA(2, 4)) * tz, s32, -(T(VB(2, 4)) * inv_r2) * s22);
    acc = d_fma(c42, c[22], d_fma(s42, c[18], acc));
    T c52 = d_fma(T(VA(2, 5)) * tz, c42, -(T(VB(2, 5)) * inv_r2) * c32);
    T s52 = d_fma(T(VA(2, 5)) * tz, s42, -(T(VB(2, 5)) * inv_r2) * s32);
    acc = d_fma(c52, c[32], d_fma(s52, c[28], acc));

    // m = 3 (s: 9,17,27; c: 15,23,33)
    T c33 = T(C_SEC3) * (tx * c22 - ty * s22);
    T s33 = T(C_SEC3) * (tx * s22 + ty * c22);
    acc = d_fma(c33, c[15], d_fma(s33, c[9], acc));
    T c43 = (T(C_SUB3) * tz) * c33;
    T s43 = (T(C_SUB3) * tz) * s33;
    acc = d_fma(c43, c[23], d_fma(s43, c[17], acc));
    T c53 = d_fma(T(VA(3, 5)) * tz, c43, -(T(VB(3, 5)) * inv_r2) * c33);
    T s53 = d_fma(T(VA(3, 5)) * tz, s43, -(T(VB(3, 5)) * inv_r2) * s33);
    acc = d_fma(c53, c[33], d_fma(s53, c[27], acc));

    // m = 4 (s: 16,26; c: 24,34)
    T c44 = T(C_SEC4) * (tx * c33 - ty * s33);
    T s44 = T(C_SEC4) * (tx * s33 + ty * c33);
    acc = d_fma(c44, c[24], d_fma(s44, c[16], acc));
    T c54 = (T(C_SUB4) * tz) * c44;
    T s54 = (T(C_SUB4) * tz) * s44;
    acc = d_fma(c54, c[34], d_fma(s54, c[26], acc));

    // m = 5 (s: 25; c: 35)
    T c55 = T(C_SEC5) * (tx * c44 - ty * s44);
    T s55 = T(C_SEC5) * (tx * s44 + ty * c44);
    acc = d_fma(c55, c[35], d_fma(s55, c[25], acc));
    return acc;
}

// Evaluate sum_{q=0}^{35} R_q(v) * c[q] for lmax=5 in pure registers.
template <typename T>
__device__ __forceinline__ T eval_reg_l5_dot(
    T vx, T vy, T vz, const T* __restrict__ c) {
    T r2 = vx * vx + vy * vy + vz * vz;
    T c00 = T(C_SEC0);
    T acc = c00 * c[0];

    // m = 0
    T c10 = (T(C_SUB0) * vz) * c00;
    acc = d_fma(c10, c[2], acc);
    T c20 = d_fma(T(VA(0, 2)) * vz, c10, -(T(VB(0, 2)) * r2) * c00);
    acc = d_fma(c20, c[6], acc);
    T c30 = d_fma(T(VA(0, 3)) * vz, c20, -(T(VB(0, 3)) * r2) * c10);
    acc = d_fma(c30, c[12], acc);
    T c40 = d_fma(T(VA(0, 4)) * vz, c30, -(T(VB(0, 4)) * r2) * c20);
    acc = d_fma(c40, c[20], acc);
    T c50 = d_fma(T(VA(0, 5)) * vz, c40, -(T(VB(0, 5)) * r2) * c30);
    acc = d_fma(c50, c[30], acc);

    // m = 1
    T c11 = (T(C_SEC1) * c00) * vx;
    T s11 = (T(C_SEC1) * c00) * vy;
    acc = d_fma(c11, c[3], d_fma(s11, c[1], acc));
    T c21 = (T(C_SUB1) * vz) * c11;
    T s21 = (T(C_SUB1) * vz) * s11;
    acc = d_fma(c21, c[7], d_fma(s21, c[5], acc));
    T c31 = d_fma(T(VA(1, 3)) * vz, c21, -(T(VB(1, 3)) * r2) * c11);
    T s31 = d_fma(T(VA(1, 3)) * vz, s21, -(T(VB(1, 3)) * r2) * s11);
    acc = d_fma(c31, c[13], d_fma(s31, c[11], acc));
    T c41 = d_fma(T(VA(1, 4)) * vz, c31, -(T(VB(1, 4)) * r2) * c21);
    T s41 = d_fma(T(VA(1, 4)) * vz, s31, -(T(VB(1, 4)) * r2) * s21);
    acc = d_fma(c41, c[21], d_fma(s41, c[19], acc));
    T c51 = d_fma(T(VA(1, 5)) * vz, c41, -(T(VB(1, 5)) * r2) * c31);
    T s51 = d_fma(T(VA(1, 5)) * vz, s41, -(T(VB(1, 5)) * r2) * s31);
    acc = d_fma(c51, c[31], d_fma(s51, c[29], acc));

    // m = 2
    T c22 = T(C_SEC2) * (vx * c11 - vy * s11);
    T s22 = T(C_SEC2) * (vx * s11 + vy * c11);
    acc = d_fma(c22, c[8], d_fma(s22, c[4], acc));
    T c32 = (T(C_SUB2) * vz) * c22;
    T s32 = (T(C_SUB2) * vz) * s22;
    acc = d_fma(c32, c[14], d_fma(s32, c[10], acc));
    T c42 = d_fma(T(VA(2, 4)) * vz, c32, -(T(VB(2, 4)) * r2) * c22);
    T s42 = d_fma(T(VA(2, 4)) * vz, s32, -(T(VB(2, 4)) * r2) * s22);
    acc = d_fma(c42, c[22], d_fma(s42, c[18], acc));
    T c52 = d_fma(T(VA(2, 5)) * vz, c42, -(T(VB(2, 5)) * r2) * c32);
    T s52 = d_fma(T(VA(2, 5)) * vz, s42, -(T(VB(2, 5)) * r2) * s32);
    acc = d_fma(c52, c[32], d_fma(s52, c[28], acc));

    // m = 3
    T c33 = T(C_SEC3) * (vx * c22 - vy * s22);
    T s33 = T(C_SEC3) * (vx * s22 + vy * c22);
    acc = d_fma(c33, c[15], d_fma(s33, c[9], acc));
    T c43 = (T(C_SUB3) * vz) * c33;
    T s43 = (T(C_SUB3) * vz) * s33;
    acc = d_fma(c43, c[23], d_fma(s43, c[17], acc));
    T c53 = d_fma(T(VA(3, 5)) * vz, c43, -(T(VB(3, 5)) * r2) * c33);
    T s53 = d_fma(T(VA(3, 5)) * vz, s43, -(T(VB(3, 5)) * r2) * s33);
    acc = d_fma(c53, c[33], d_fma(s53, c[27], acc));

    // m = 4
    T c44 = T(C_SEC4) * (vx * c33 - vy * s33);
    T s44 = T(C_SEC4) * (vx * s33 + vy * c33);
    acc = d_fma(c44, c[24], d_fma(s44, c[16], acc));
    T c54 = (T(C_SUB4) * vz) * c44;
    T s54 = (T(C_SUB4) * vz) * s44;
    acc = d_fma(c54, c[34], d_fma(s54, c[26], acc));

    // m = 5
    T c55 = T(C_SEC5) * (vx * c44 - vy * s44);
    T s55 = T(C_SEC5) * (vx * s44 + vy * c44);
    acc = d_fma(c55, c[35], d_fma(s55, c[25], acc));
    return acc;
}

// Two independent FP32 FMAs sharing only the harmonic value. A zero
// grid weight skips that member, even if its partner has nonzero weight.
__device__ __forceinline__ float2 d_fma(float2 w, float v, float2 acc) {
    return make_float2(w.x == 0 ? acc.x : fmaf(w.x, v, acc.x),
                       w.y == 0 ? acc.y : fmaf(w.y, v, acc.y));
}

// Accumulate weight * I_q(v) for q=1..35 into 36-element register array acc[36].
template <typename T, typename Weight>
__device__ __forceinline__ void accum_irr_l5(
    T vx, T vy, T vz, Weight wt, Weight acc[Q5]) {
    T r2 = vx * vx + vy * vy + vz * vz;
    T inv_r = d_rsqrt(r2);
    T inv_r2 = inv_r * inv_r;
    T tx = vx * inv_r2;
    T ty = vy * inv_r2;
    T tz = vz * inv_r2;

    T c00 = T(C_SEC0) * inv_r;
    // m = 0
    T c10 = (T(C_SUB0) * tz) * c00;
    acc[2] = d_fma(wt, c10, acc[2]);
    T c20 = d_fma(T(VA(0, 2)) * tz, c10, -(T(VB(0, 2)) * inv_r2) * c00);
    acc[6] = d_fma(wt, c20, acc[6]);
    T c30 = d_fma(T(VA(0, 3)) * tz, c20, -(T(VB(0, 3)) * inv_r2) * c10);
    acc[12] = d_fma(wt, c30, acc[12]);
    T c40 = d_fma(T(VA(0, 4)) * tz, c30, -(T(VB(0, 4)) * inv_r2) * c20);
    acc[20] = d_fma(wt, c40, acc[20]);
    T c50 = d_fma(T(VA(0, 5)) * tz, c40, -(T(VB(0, 5)) * inv_r2) * c30);
    acc[30] = d_fma(wt, c50, acc[30]);

    // m = 1
    T c11 = T(C_SEC1) * tx * c00;
    T s11 = T(C_SEC1) * ty * c00;
    acc[3] = d_fma(wt, c11, acc[3]);
    acc[1] = d_fma(wt, s11, acc[1]);
    T c21 = (T(C_SUB1) * tz) * c11;
    T s21 = (T(C_SUB1) * tz) * s11;
    acc[7] = d_fma(wt, c21, acc[7]);
    acc[5] = d_fma(wt, s21, acc[5]);
    T c31 = d_fma(T(VA(1, 3)) * tz, c21, -(T(VB(1, 3)) * inv_r2) * c11);
    T s31 = d_fma(T(VA(1, 3)) * tz, s21, -(T(VB(1, 3)) * inv_r2) * s11);
    acc[13] = d_fma(wt, c31, acc[13]);
    acc[11] = d_fma(wt, s31, acc[11]);
    T c41 = d_fma(T(VA(1, 4)) * tz, c31, -(T(VB(1, 4)) * inv_r2) * c21);
    T s41 = d_fma(T(VA(1, 4)) * tz, s31, -(T(VB(1, 4)) * inv_r2) * s21);
    acc[21] = d_fma(wt, c41, acc[21]);
    acc[19] = d_fma(wt, s41, acc[19]);
    T c51 = d_fma(T(VA(1, 5)) * tz, c41, -(T(VB(1, 5)) * inv_r2) * c31);
    T s51 = d_fma(T(VA(1, 5)) * tz, s41, -(T(VB(1, 5)) * inv_r2) * s31);
    acc[31] = d_fma(wt, c51, acc[31]);
    acc[29] = d_fma(wt, s51, acc[29]);

    // m = 2
    T c22 = T(C_SEC2) * (tx * c11 - ty * s11);
    T s22 = T(C_SEC2) * (tx * s11 + ty * c11);
    acc[8] = d_fma(wt, c22, acc[8]);
    acc[4] = d_fma(wt, s22, acc[4]);
    T c32 = (T(C_SUB2) * tz) * c22;
    T s32 = (T(C_SUB2) * tz) * s22;
    acc[14] = d_fma(wt, c32, acc[14]);
    acc[10] = d_fma(wt, s32, acc[10]);
    T c42 = d_fma(T(VA(2, 4)) * tz, c32, -(T(VB(2, 4)) * inv_r2) * c22);
    T s42 = d_fma(T(VA(2, 4)) * tz, s32, -(T(VB(2, 4)) * inv_r2) * s22);
    acc[22] = d_fma(wt, c42, acc[22]);
    acc[18] = d_fma(wt, s42, acc[18]);
    T c52 = d_fma(T(VA(2, 5)) * tz, c42, -(T(VB(2, 5)) * inv_r2) * c32);
    T s52 = d_fma(T(VA(2, 5)) * tz, s42, -(T(VB(2, 5)) * inv_r2) * s32);
    acc[32] = d_fma(wt, c52, acc[32]);
    acc[28] = d_fma(wt, s52, acc[28]);

    // m = 3
    T c33 = T(C_SEC3) * (tx * c22 - ty * s22);
    T s33 = T(C_SEC3) * (tx * s22 + ty * c22);
    acc[15] = d_fma(wt, c33, acc[15]);
    acc[9] = d_fma(wt, s33, acc[9]);
    T c43 = (T(C_SUB3) * tz) * c33;
    T s43 = (T(C_SUB3) * tz) * s33;
    acc[23] = d_fma(wt, c43, acc[23]);
    acc[17] = d_fma(wt, s43, acc[17]);
    T c53 = d_fma(T(VA(3, 5)) * tz, c43, -(T(VB(3, 5)) * inv_r2) * c33);
    T s53 = d_fma(T(VA(3, 5)) * tz, s43, -(T(VB(3, 5)) * inv_r2) * s33);
    acc[33] = d_fma(wt, c53, acc[33]);
    acc[27] = d_fma(wt, s53, acc[27]);

    // m = 4
    T c44 = T(C_SEC4) * (tx * c33 - ty * s33);
    T s44 = T(C_SEC4) * (tx * s33 + ty * c33);
    acc[24] = d_fma(wt, c44, acc[24]);
    acc[16] = d_fma(wt, s44, acc[16]);
    T c54 = (T(C_SUB4) * tz) * c44;
    T s54 = (T(C_SUB4) * tz) * s44;
    acc[34] = d_fma(wt, c54, acc[34]);
    acc[26] = d_fma(wt, s54, acc[26]);

    // m = 5
    T c55 = T(C_SEC5) * (tx * c44 - ty * s44);
    T s55 = T(C_SEC5) * (tx * s44 + ty * c44);
    acc[35] = d_fma(wt, c55, acc[35]);
    acc[25] = d_fma(wt, s55, acc[25]);
}

// Accumulate weight * R_q(v) for q=0..35 into 36-element register array acc[36].
template <typename T>
__device__ __forceinline__ void accum_reg_l5(
    T vx, T vy, T vz, T wt, T acc[Q5]) {
    T r2 = vx * vx + vy * vy + vz * vz;
    T c00 = T(C_SEC0);
    acc[0] = d_fma(wt, c00, acc[0]);

    // m = 0
    T c10 = (T(C_SUB0) * vz) * c00;
    acc[2] = d_fma(wt, c10, acc[2]);
    T c20 = d_fma(T(VA(0, 2)) * vz, c10, -(T(VB(0, 2)) * r2) * c00);
    acc[6] = d_fma(wt, c20, acc[6]);
    T c30 = d_fma(T(VA(0, 3)) * vz, c20, -(T(VB(0, 3)) * r2) * c10);
    acc[12] = d_fma(wt, c30, acc[12]);
    T c40 = d_fma(T(VA(0, 4)) * vz, c30, -(T(VB(0, 4)) * r2) * c20);
    acc[20] = d_fma(wt, c40, acc[20]);
    T c50 = d_fma(T(VA(0, 5)) * vz, c40, -(T(VB(0, 5)) * r2) * c30);
    acc[30] = d_fma(wt, c50, acc[30]);

    // m = 1
    T c11 = (T(C_SEC1) * c00) * vx;
    T s11 = (T(C_SEC1) * c00) * vy;
    acc[3] = d_fma(wt, c11, acc[3]);
    acc[1] = d_fma(wt, s11, acc[1]);
    T c21 = (T(C_SUB1) * vz) * c11;
    T s21 = (T(C_SUB1) * vz) * s11;
    acc[7] = d_fma(wt, c21, acc[7]);
    acc[5] = d_fma(wt, s21, acc[5]);
    T c31 = d_fma(T(VA(1, 3)) * vz, c21, -(T(VB(1, 3)) * r2) * c11);
    T s31 = d_fma(T(VA(1, 3)) * vz, s21, -(T(VB(1, 3)) * r2) * s11);
    acc[13] = d_fma(wt, c31, acc[13]);
    acc[11] = d_fma(wt, s31, acc[11]);
    T c41 = d_fma(T(VA(1, 4)) * vz, c31, -(T(VB(1, 4)) * r2) * c21);
    T s41 = d_fma(T(VA(1, 4)) * vz, s31, -(T(VB(1, 4)) * r2) * s21);
    acc[21] = d_fma(wt, c41, acc[21]);
    acc[19] = d_fma(wt, s41, acc[19]);
    T c51 = d_fma(T(VA(1, 5)) * vz, c41, -(T(VB(1, 5)) * r2) * c31);
    T s51 = d_fma(T(VA(1, 5)) * vz, s41, -(T(VB(1, 5)) * r2) * s31);
    acc[31] = d_fma(wt, c51, acc[31]);
    acc[29] = d_fma(wt, s51, acc[29]);

    // m = 2
    T c22 = T(C_SEC2) * (vx * c11 - vy * s11);
    T s22 = T(C_SEC2) * (vx * s11 + vy * c11);
    acc[8] = d_fma(wt, c22, acc[8]);
    acc[4] = d_fma(wt, s22, acc[4]);
    T c32 = (T(C_SUB2) * vz) * c22;
    T s32 = (T(C_SUB2) * vz) * s22;
    acc[14] = d_fma(wt, c32, acc[14]);
    acc[10] = d_fma(wt, s32, acc[10]);
    T c42 = d_fma(T(VA(2, 4)) * vz, c32, -(T(VB(2, 4)) * r2) * c22);
    T s42 = d_fma(T(VA(2, 4)) * vz, s32, -(T(VB(2, 4)) * r2) * s22);
    acc[22] = d_fma(wt, c42, acc[22]);
    acc[18] = d_fma(wt, s42, acc[18]);
    T c52 = d_fma(T(VA(2, 5)) * vz, c42, -(T(VB(2, 5)) * r2) * c32);
    T s52 = d_fma(T(VA(2, 5)) * vz, s42, -(T(VB(2, 5)) * r2) * s32);
    acc[32] = d_fma(wt, c52, acc[32]);
    acc[28] = d_fma(wt, s52, acc[28]);

    // m = 3
    T c33 = T(C_SEC3) * (vx * c22 - vy * s22);
    T s33 = T(C_SEC3) * (vx * s22 + vy * c22);
    acc[15] = d_fma(wt, c33, acc[15]);
    acc[9] = d_fma(wt, s33, acc[9]);
    T c43 = (T(C_SUB3) * vz) * c33;
    T s43 = (T(C_SUB3) * vz) * s33;
    acc[23] = d_fma(wt, c43, acc[23]);
    acc[17] = d_fma(wt, s43, acc[17]);
    T c53 = d_fma(T(VA(3, 5)) * vz, c43, -(T(VB(3, 5)) * r2) * c33);
    T s53 = d_fma(T(VA(3, 5)) * vz, s43, -(T(VB(3, 5)) * r2) * s33);
    acc[33] = d_fma(wt, c53, acc[33]);
    acc[27] = d_fma(wt, s53, acc[27]);

    // m = 4
    T c44 = T(C_SEC4) * (vx * c33 - vy * s33);
    T s44 = T(C_SEC4) * (vx * s33 + vy * c33);
    acc[24] = d_fma(wt, c44, acc[24]);
    acc[16] = d_fma(wt, s44, acc[16]);
    T c54 = (T(C_SUB4) * vz) * c44;
    T s54 = (T(C_SUB4) * vz) * s44;
    acc[34] = d_fma(wt, c54, acc[34]);
    acc[26] = d_fma(wt, s54, acc[26]);

    // m = 5
    T c55 = T(C_SEC5) * (vx * c44 - vy * s44);
    T s55 = T(C_SEC5) * (vx * s44 + vy * c44);
    acc[35] = d_fma(wt, c55, acc[35]);
    acc[25] = d_fma(wt, s55, acc[25]);
}

// Accumulate weighted irregular solid harmonics l=1..6 (Q6=49) into acc[49] (acc[0]=0).
template <typename T>
__device__ __forceinline__ void accum_irr_l6(T vx, T vy, T vz, T wt, T* acc) {
    T r2 = vx * vx + vy * vy + vz * vz;
    T inv_r = d_rsqrt(r2);
    T inv_r2 = inv_r * inv_r;
    T tx = vx * inv_r2;
    T ty = vy * inv_r2;
    T tz = vz * inv_r2;

    T c00 = T(C_SEC0) * inv_r;
    // m = 0
    T c10 = (T(C_SUB0) * tz) * c00;
    acc[2] = d_fma(wt, c10, acc[2]);
    T c20 = d_fma(T(VA(0, 2)) * tz, c10, -(T(VB(0, 2)) * inv_r2) * c00);
    acc[6] = d_fma(wt, c20, acc[6]);
    T c30 = d_fma(T(VA(0, 3)) * tz, c20, -(T(VB(0, 3)) * inv_r2) * c10);
    acc[12] = d_fma(wt, c30, acc[12]);
    T c40 = d_fma(T(VA(0, 4)) * tz, c30, -(T(VB(0, 4)) * inv_r2) * c20);
    acc[20] = d_fma(wt, c40, acc[20]);
    T c50 = d_fma(T(VA(0, 5)) * tz, c40, -(T(VB(0, 5)) * inv_r2) * c30);
    acc[30] = d_fma(wt, c50, acc[30]);
    T c60 = d_fma(T(VA(0, 6)) * tz, c50, -(T(VB(0, 6)) * inv_r2) * c40);
    acc[42] = d_fma(wt, c60, acc[42]);

    // m = 1
    T c11 = T(C_SEC1) * tx * c00, s11 = T(C_SEC1) * ty * c00;
    acc[3] = d_fma(wt, c11, acc[3]); acc[1] = d_fma(wt, s11, acc[1]);
    T c21 = (T(C_SUB1) * tz) * c11, s21 = (T(C_SUB1) * tz) * s11;
    acc[7] = d_fma(wt, c21, acc[7]); acc[5] = d_fma(wt, s21, acc[5]);
    T c31 = d_fma(T(VA(1, 3)) * tz, c21, -(T(VB(1, 3)) * inv_r2) * c11);
    T s31 = d_fma(T(VA(1, 3)) * tz, s21, -(T(VB(1, 3)) * inv_r2) * s11);
    acc[13] = d_fma(wt, c31, acc[13]); acc[11] = d_fma(wt, s31, acc[11]);
    T c41 = d_fma(T(VA(1, 4)) * tz, c31, -(T(VB(1, 4)) * inv_r2) * c21);
    T s41 = d_fma(T(VA(1, 4)) * tz, s31, -(T(VB(1, 4)) * inv_r2) * s21);
    acc[21] = d_fma(wt, c41, acc[21]); acc[19] = d_fma(wt, s41, acc[19]);
    T c51 = d_fma(T(VA(1, 5)) * tz, c41, -(T(VB(1, 5)) * inv_r2) * c31);
    T s51 = d_fma(T(VA(1, 5)) * tz, s41, -(T(VB(1, 5)) * inv_r2) * s31);
    acc[31] = d_fma(wt, c51, acc[31]); acc[29] = d_fma(wt, s51, acc[29]);
    T c61 = d_fma(T(VA(1, 6)) * tz, c51, -(T(VB(1, 6)) * inv_r2) * c41);
    T s61 = d_fma(T(VA(1, 6)) * tz, s51, -(T(VB(1, 6)) * inv_r2) * s41);
    acc[43] = d_fma(wt, c61, acc[43]); acc[41] = d_fma(wt, s61, acc[41]);

    // m = 2
    T c22 = T(C_SEC2) * (tx * c11 - ty * s11);
    T s22 = T(C_SEC2) * (tx * s11 + ty * c11);
    acc[8] = d_fma(wt, c22, acc[8]); acc[4] = d_fma(wt, s22, acc[4]);
    T c32 = (T(C_SUB2) * tz) * c22, s32 = (T(C_SUB2) * tz) * s22;
    acc[14] = d_fma(wt, c32, acc[14]); acc[10] = d_fma(wt, s32, acc[10]);
    T c42 = d_fma(T(VA(2, 4)) * tz, c32, -(T(VB(2, 4)) * inv_r2) * c22);
    T s42 = d_fma(T(VA(2, 4)) * tz, s32, -(T(VB(2, 4)) * inv_r2) * s22);
    acc[22] = d_fma(wt, c42, acc[22]); acc[18] = d_fma(wt, s42, acc[18]);
    T c52 = d_fma(T(VA(2, 5)) * tz, c42, -(T(VB(2, 5)) * inv_r2) * c32);
    T s52 = d_fma(T(VA(2, 5)) * tz, s42, -(T(VB(2, 5)) * inv_r2) * s32);
    acc[32] = d_fma(wt, c52, acc[32]); acc[28] = d_fma(wt, s52, acc[28]);
    T c62 = d_fma(T(VA(2, 6)) * tz, c52, -(T(VB(2, 6)) * inv_r2) * c42);
    T s62 = d_fma(T(VA(2, 6)) * tz, s52, -(T(VB(2, 6)) * inv_r2) * s42);
    acc[44] = d_fma(wt, c62, acc[44]); acc[40] = d_fma(wt, s62, acc[40]);

    // m = 3
    T c33 = T(C_SEC3) * (tx * c22 - ty * s22);
    T s33 = T(C_SEC3) * (tx * s22 + ty * c22);
    acc[15] = d_fma(wt, c33, acc[15]); acc[9] = d_fma(wt, s33, acc[9]);
    T c43 = (T(C_SUB3) * tz) * c33, s43 = (T(C_SUB3) * tz) * s33;
    acc[23] = d_fma(wt, c43, acc[23]); acc[17] = d_fma(wt, s43, acc[17]);
    T c53 = d_fma(T(VA(3, 5)) * tz, c43, -(T(VB(3, 5)) * inv_r2) * c33);
    T s53 = d_fma(T(VA(3, 5)) * tz, s43, -(T(VB(3, 5)) * inv_r2) * s33);
    acc[33] = d_fma(wt, c53, acc[33]); acc[27] = d_fma(wt, s53, acc[27]);
    T c63 = d_fma(T(VA(3, 6)) * tz, c53, -(T(VB(3, 6)) * inv_r2) * c43);
    T s63 = d_fma(T(VA(3, 6)) * tz, s53, -(T(VB(3, 6)) * inv_r2) * s43);
    acc[45] = d_fma(wt, c63, acc[45]); acc[39] = d_fma(wt, s63, acc[39]);

    // m = 4
    T c44 = T(C_SEC4) * (tx * c33 - ty * s33);
    T s44 = T(C_SEC4) * (tx * s33 + ty * c33);
    acc[24] = d_fma(wt, c44, acc[24]); acc[16] = d_fma(wt, s44, acc[16]);
    T c54 = (T(C_SUB4) * tz) * c44, s54 = (T(C_SUB4) * tz) * s44;
    acc[34] = d_fma(wt, c54, acc[34]); acc[26] = d_fma(wt, s54, acc[26]);
    T c64 = d_fma(T(VA(4, 6)) * tz, c54, -(T(VB(4, 6)) * inv_r2) * c44);
    T s64 = d_fma(T(VA(4, 6)) * tz, s54, -(T(VB(4, 6)) * inv_r2) * s44);
    acc[46] = d_fma(wt, c64, acc[46]); acc[38] = d_fma(wt, s64, acc[38]);

    // m = 5
    T c55 = T(C_SEC5) * (tx * c44 - ty * s44);
    T s55 = T(C_SEC5) * (tx * s44 + ty * c44);
    acc[35] = d_fma(wt, c55, acc[35]); acc[25] = d_fma(wt, s55, acc[25]);
    T c65 = (T(C_SUB5) * tz) * c55, s65 = (T(C_SUB5) * tz) * s55;
    acc[47] = d_fma(wt, c65, acc[47]); acc[37] = d_fma(wt, s65, acc[37]);

    // m = 6
    T c66 = T(C_SEC6) * (tx * c55 - ty * s55);
    T s66 = T(C_SEC6) * (tx * s55 + ty * c55);
    acc[48] = d_fma(wt, c66, acc[48]); acc[36] = d_fma(wt, s66, acc[36]);
}

// Accumulate regular solid harmonics l<=5 with TWO weights into accA[36], accB[36] simultaneously.
template <typename T>
__device__ __forceinline__ void accum_reg_l5_pair(
    T vx, T vy, T vz, T wtA, T wtB, T* accA, T* accB) {
    T r2 = vx * vx + vy * vy + vz * vz;
#define ACC2(val, idx) do { \
    accA[(idx)] = d_fma(wtA, (val), accA[(idx)]); \
    accB[(idx)] = d_fma(wtB, (val), accB[(idx)]); \
} while (0)
    T c00 = T(C_SEC0);
    ACC2(c00, 0);
    T c10 = (T(C_SUB0) * vz) * c00; ACC2(c10, 2);
    T c20 = d_fma(T(VA(0, 2)) * vz, c10, -(T(VB(0, 2)) * r2) * c00); ACC2(c20, 6);
    T c30 = d_fma(T(VA(0, 3)) * vz, c20, -(T(VB(0, 3)) * r2) * c10); ACC2(c30, 12);
    T c40 = d_fma(T(VA(0, 4)) * vz, c30, -(T(VB(0, 4)) * r2) * c20); ACC2(c40, 20);
    T c50 = d_fma(T(VA(0, 5)) * vz, c40, -(T(VB(0, 5)) * r2) * c30); ACC2(c50, 30);

    T c11 = (T(C_SEC1) * c00) * vx, s11 = (T(C_SEC1) * c00) * vy;
    ACC2(c11, 3); ACC2(s11, 1);
    T c21 = (T(C_SUB1) * vz) * c11, s21 = (T(C_SUB1) * vz) * s11;
    ACC2(c21, 7); ACC2(s21, 5);
    T c31 = d_fma(T(VA(1, 3)) * vz, c21, -(T(VB(1, 3)) * r2) * c11);
    T s31 = d_fma(T(VA(1, 3)) * vz, s21, -(T(VB(1, 3)) * r2) * s11);
    ACC2(c31, 13); ACC2(s31, 11);
    T c41 = d_fma(T(VA(1, 4)) * vz, c31, -(T(VB(1, 4)) * r2) * c21);
    T s41 = d_fma(T(VA(1, 4)) * vz, s31, -(T(VB(1, 4)) * r2) * s21);
    ACC2(c41, 21); ACC2(s41, 19);
    T c51 = d_fma(T(VA(1, 5)) * vz, c41, -(T(VB(1, 5)) * r2) * c31);
    T s51 = d_fma(T(VA(1, 5)) * vz, s41, -(T(VB(1, 5)) * r2) * s31);
    ACC2(c51, 31); ACC2(s51, 29);

    T c22 = T(C_SEC2) * (vx * c11 - vy * s11), s22 = T(C_SEC2) * (vx * s11 + vy * c11);
    ACC2(c22, 8); ACC2(s22, 4);
    T c32 = (T(C_SUB2) * vz) * c22, s32 = (T(C_SUB2) * vz) * s22;
    ACC2(c32, 14); ACC2(s32, 10);
    T c42 = d_fma(T(VA(2, 4)) * vz, c32, -(T(VB(2, 4)) * r2) * c22);
    T s42 = d_fma(T(VA(2, 4)) * vz, s32, -(T(VB(2, 4)) * r2) * s22);
    ACC2(c42, 22); ACC2(s42, 18);
    T c52 = d_fma(T(VA(2, 5)) * vz, c42, -(T(VB(2, 5)) * r2) * c32);
    T s52 = d_fma(T(VA(2, 5)) * vz, s42, -(T(VB(2, 5)) * r2) * s32);
    ACC2(c52, 32); ACC2(s52, 28);

    T c33 = T(C_SEC3) * (vx * c22 - vy * s22), s33 = T(C_SEC3) * (vx * s22 + vy * c22);
    ACC2(c33, 15); ACC2(s33, 9);
    T c43 = (T(C_SUB3) * vz) * c33, s43 = (T(C_SUB3) * vz) * s33;
    ACC2(c43, 23); ACC2(s43, 17);
    T c53 = d_fma(T(VA(3, 5)) * vz, c43, -(T(VB(3, 5)) * r2) * c33);
    T s53 = d_fma(T(VA(3, 5)) * vz, s43, -(T(VB(3, 5)) * r2) * s33);
    ACC2(c53, 33); ACC2(s53, 27);

    T c44 = T(C_SEC4) * (vx * c33 - vy * s33), s44 = T(C_SEC4) * (vx * s33 + vy * c33);
    ACC2(c44, 24); ACC2(s44, 16);
    T c54 = (T(C_SUB4) * vz) * c44, s54 = (T(C_SUB4) * vz) * s44;
    ACC2(c54, 34); ACC2(s54, 26);

    T c55 = T(C_SEC5) * (vx * c44 - vy * s44), s55 = T(C_SEC5) * (vx * s44 + vy * c44);
    ACC2(c55, 35); ACC2(s55, 25);
#undef ACC2
}

// Evaluate regular P_k (l<=5), grad_v P_k (l<=4), and HVP (nabla^2 P_k) dot_v (l<=3) simultaneously!
template <typename T>
__device__ __forceinline__ void eval_reg_l5_val_grad_hvp(
    T vx, T vy, T vz,
    const T* __restrict__ xs,
    const T* __restrict__ gx, const T* __restrict__ gy, const T* __restrict__ gz,
    const T* __restrict__ hx_c, const T* __restrict__ hy_c, const T* __restrict__ hz_c,
    T& pk, T& gxp, T& gyp, T& gzp, T& hxp, T& hyp, T& hzp) {
    T r2 = vx * vx + vy * vy + vz * vz;
    T c00 = T(C_SEC0);
    pk  = c00 * xs[0];
    gxp = c00 * gx[0];  gyp = c00 * gy[0];  gzp = c00 * gz[0];
    hxp = c00 * hx_c[0]; hyp = c00 * hy_c[0]; hzp = c00 * hz_c[0];

#define DOT7(val, idx) do { \
    pk  = d_fma((val), xs[(idx)], pk); \
    gxp = d_fma((val), gx[(idx)], gxp); \
    gyp = d_fma((val), gy[(idx)], gyp); \
    gzp = d_fma((val), gz[(idx)], gzp); \
    hxp = d_fma((val), hx_c[(idx)], hxp); \
    hyp = d_fma((val), hy_c[(idx)], hyp); \
    hzp = d_fma((val), hz_c[(idx)], hzp); \
} while (0)
#define DOT4H(val, idx) do { \
    pk  = d_fma((val), xs[(idx)], pk); \
    gxp = d_fma((val), gx[(idx)], gxp); \
    gyp = d_fma((val), gy[(idx)], gyp); \
    gzp = d_fma((val), gz[(idx)], gzp); \
} while (0)

    // m = 0
    T c10 = (T(C_SUB0) * vz) * c00; DOT7(c10, 2);
    T c20 = d_fma(T(VA(0, 2)) * vz, c10, -(T(VB(0, 2)) * r2) * c00); DOT7(c20, 6);
    T c30 = d_fma(T(VA(0, 3)) * vz, c20, -(T(VB(0, 3)) * r2) * c10); DOT7(c30, 12);
    T c40 = d_fma(T(VA(0, 4)) * vz, c30, -(T(VB(0, 4)) * r2) * c20); DOT4H(c40, 20);
    T c50 = d_fma(T(VA(0, 5)) * vz, c40, -(T(VB(0, 5)) * r2) * c30); pk = d_fma(c50, xs[30], pk);

    // m = 1
    T c11 = (T(C_SEC1) * c00) * vx, s11 = (T(C_SEC1) * c00) * vy;
    DOT7(c11, 3); DOT7(s11, 1);
    T c21 = (T(C_SUB1) * vz) * c11, s21 = (T(C_SUB1) * vz) * s11;
    DOT7(c21, 7); DOT7(s21, 5);
    T c31 = d_fma(T(VA(1, 3)) * vz, c21, -(T(VB(1, 3)) * r2) * c11);
    T s31 = d_fma(T(VA(1, 3)) * vz, s21, -(T(VB(1, 3)) * r2) * s11);
    DOT7(c31, 13); DOT7(s31, 11);
    T c41 = d_fma(T(VA(1, 4)) * vz, c31, -(T(VB(1, 4)) * r2) * c21);
    T s41 = d_fma(T(VA(1, 4)) * vz, s31, -(T(VB(1, 4)) * r2) * s21);
    DOT4H(c41, 21); DOT4H(s41, 19);
    T c51 = d_fma(T(VA(1, 5)) * vz, c41, -(T(VB(1, 5)) * r2) * c31);
    T s51 = d_fma(T(VA(1, 5)) * vz, s41, -(T(VB(1, 5)) * r2) * s31);
    pk = d_fma(c51, xs[31], d_fma(s51, xs[29], pk));

    // m = 2
    T c22 = T(C_SEC2) * (vx * c11 - vy * s11), s22 = T(C_SEC2) * (vx * s11 + vy * c11);
    DOT7(c22, 8); DOT7(s22, 4);
    T c32 = (T(C_SUB2) * vz) * c22, s32 = (T(C_SUB2) * vz) * s22;
    DOT7(c32, 14); DOT7(s32, 10);
    T c42 = d_fma(T(VA(2, 4)) * vz, c32, -(T(VB(2, 4)) * r2) * c22);
    T s42 = d_fma(T(VA(2, 4)) * vz, s32, -(T(VB(2, 4)) * r2) * s22);
    DOT4H(c42, 22); DOT4H(s42, 18);
    T c52 = d_fma(T(VA(2, 5)) * vz, c42, -(T(VB(2, 5)) * r2) * c32);
    T s52 = d_fma(T(VA(2, 5)) * vz, s42, -(T(VB(2, 5)) * r2) * s32);
    pk = d_fma(c52, xs[32], d_fma(s52, xs[28], pk));

    // m = 3
    T c33 = T(C_SEC3) * (vx * c22 - vy * s22), s33 = T(C_SEC3) * (vx * s22 + vy * c22);
    DOT7(c33, 15); DOT7(s33, 9);
    T c43 = (T(C_SUB3) * vz) * c33, s43 = (T(C_SUB3) * vz) * s33;
    DOT4H(c43, 23); DOT4H(s43, 17);
    T c53 = d_fma(T(VA(3, 5)) * vz, c43, -(T(VB(3, 5)) * r2) * c33);
    T s53 = d_fma(T(VA(3, 5)) * vz, s43, -(T(VB(3, 5)) * r2) * s33);
    pk = d_fma(c53, xs[33], d_fma(s53, xs[27], pk));

    // m = 4
    T c44 = T(C_SEC4) * (vx * c33 - vy * s33), s44 = T(C_SEC4) * (vx * s33 + vy * c33);
    DOT4H(c44, 24); DOT4H(s44, 16);
    T c54 = (T(C_SUB4) * vz) * c44, s54 = (T(C_SUB4) * vz) * s44;
    pk = d_fma(c54, xs[34], d_fma(s54, xs[26], pk));

    // m = 5
    T c55 = T(C_SEC5) * (vx * c44 - vy * s44), s55 = T(C_SEC5) * (vx * s44 + vy * c44);
    pk = d_fma(c55, xs[35], d_fma(s55, xs[25], pk));
#undef DOT7
#undef DOT4H
}

// Evaluate irregular harmonic dot products up to lmax=6 (Q6=49) for 3 gradient channels.
template <typename T>
__device__ __forceinline__ void eval_irr_l6_dot3(
    T vx, T vy, T vz,
    const T* __restrict__ gx,
    const T* __restrict__ gy,
    const T* __restrict__ gz,
    T& ox, T& oy, T& oz) {
    T r2 = vx * vx + vy * vy + vz * vz;
    T inv_r = d_rsqrt(r2);
    T inv_r2 = inv_r * inv_r;
    T tx = vx * inv_r2;
    T ty = vy * inv_r2;
    T tz = vz * inv_r2;
    ox = T(0); oy = T(0); oz = T(0);

#define DOT3(val, idx) do { \
    ox = d_fma((val), gx[(idx)], ox); \
    oy = d_fma((val), gy[(idx)], oy); \
    oz = d_fma((val), gz[(idx)], oz); \
} while (0)

    T c00 = T(C_SEC0) * inv_r;
    // m = 0 (2, 6, 12, 20, 30, 42)
    T c10 = (T(C_SUB0) * tz) * c00;
    DOT3(c10, 2);
    T c20 = d_fma(T(VA(0, 2)) * tz, c10, -(T(VB(0, 2)) * inv_r2) * c00);
    DOT3(c20, 6);
    T c30 = d_fma(T(VA(0, 3)) * tz, c20, -(T(VB(0, 3)) * inv_r2) * c10);
    DOT3(c30, 12);
    T c40 = d_fma(T(VA(0, 4)) * tz, c30, -(T(VB(0, 4)) * inv_r2) * c20);
    DOT3(c40, 20);
    T c50 = d_fma(T(VA(0, 5)) * tz, c40, -(T(VB(0, 5)) * inv_r2) * c30);
    DOT3(c50, 30);
    T c60 = d_fma(T(VA(0, 6)) * tz, c50, -(T(VB(0, 6)) * inv_r2) * c40);
    DOT3(c60, 42);

    // m = 1 (s: 1,5,11,19,29,41; c: 3,7,13,21,31,43)
    T c11 = T(C_SEC1) * tx * c00, s11 = T(C_SEC1) * ty * c00;
    DOT3(c11, 3); DOT3(s11, 1);
    T c21 = (T(C_SUB1) * tz) * c11, s21 = (T(C_SUB1) * tz) * s11;
    DOT3(c21, 7); DOT3(s21, 5);
    T c31 = d_fma(T(VA(1, 3)) * tz, c21, -(T(VB(1, 3)) * inv_r2) * c11);
    T s31 = d_fma(T(VA(1, 3)) * tz, s21, -(T(VB(1, 3)) * inv_r2) * s11);
    DOT3(c31, 13); DOT3(s31, 11);
    T c41 = d_fma(T(VA(1, 4)) * tz, c31, -(T(VB(1, 4)) * inv_r2) * c21);
    T s41 = d_fma(T(VA(1, 4)) * tz, s31, -(T(VB(1, 4)) * inv_r2) * s21);
    DOT3(c41, 21); DOT3(s41, 19);
    T c51 = d_fma(T(VA(1, 5)) * tz, c41, -(T(VB(1, 5)) * inv_r2) * c31);
    T s51 = d_fma(T(VA(1, 5)) * tz, s41, -(T(VB(1, 5)) * inv_r2) * s31);
    DOT3(c51, 31); DOT3(s51, 29);
    T c61 = d_fma(T(VA(1, 6)) * tz, c51, -(T(VB(1, 6)) * inv_r2) * c41);
    T s61 = d_fma(T(VA(1, 6)) * tz, s51, -(T(VB(1, 6)) * inv_r2) * s41);
    DOT3(c61, 43); DOT3(s61, 41);

    // m = 2 (s: 4,10,18,28,40; c: 8,14,22,32,44)
    T c22 = T(C_SEC2) * (tx * c11 - ty * s11);
    T s22 = T(C_SEC2) * (tx * s11 + ty * c11);
    DOT3(c22, 8); DOT3(s22, 4);
    T c32 = (T(C_SUB2) * tz) * c22, s32 = (T(C_SUB2) * tz) * s22;
    DOT3(c32, 14); DOT3(s32, 10);
    T c42 = d_fma(T(VA(2, 4)) * tz, c32, -(T(VB(2, 4)) * inv_r2) * c22);
    T s42 = d_fma(T(VA(2, 4)) * tz, s32, -(T(VB(2, 4)) * inv_r2) * s22);
    DOT3(c42, 22); DOT3(s42, 18);
    T c52 = d_fma(T(VA(2, 5)) * tz, c42, -(T(VB(2, 5)) * inv_r2) * c32);
    T s52 = d_fma(T(VA(2, 5)) * tz, s42, -(T(VB(2, 5)) * inv_r2) * s32);
    DOT3(c52, 32); DOT3(s52, 28);
    T c62 = d_fma(T(VA(2, 6)) * tz, c52, -(T(VB(2, 6)) * inv_r2) * c42);
    T s62 = d_fma(T(VA(2, 6)) * tz, s52, -(T(VB(2, 6)) * inv_r2) * s42);
    DOT3(c62, 44); DOT3(s62, 40);

    // m = 3 (s: 9,17,27,39; c: 15,23,33,45)
    T c33 = T(C_SEC3) * (tx * c22 - ty * s22);
    T s33 = T(C_SEC3) * (tx * s22 + ty * c22);
    DOT3(c33, 15); DOT3(s33, 9);
    T c43 = (T(C_SUB3) * tz) * c33, s43 = (T(C_SUB3) * tz) * s33;
    DOT3(c43, 23); DOT3(s43, 17);
    T c53 = d_fma(T(VA(3, 5)) * tz, c43, -(T(VB(3, 5)) * inv_r2) * c33);
    T s53 = d_fma(T(VA(3, 5)) * tz, s43, -(T(VB(3, 5)) * inv_r2) * s33);
    DOT3(c53, 33); DOT3(s53, 27);
    T c63 = d_fma(T(VA(3, 6)) * tz, c53, -(T(VB(3, 6)) * inv_r2) * c43);
    T s63 = d_fma(T(VA(3, 6)) * tz, s53, -(T(VB(3, 6)) * inv_r2) * s43);
    DOT3(c63, 45); DOT3(s63, 39);

    // m = 4 (s: 16,26,38; c: 24,34,46)
    T c44 = T(C_SEC4) * (tx * c33 - ty * s33);
    T s44 = T(C_SEC4) * (tx * s33 + ty * c33);
    DOT3(c44, 24); DOT3(s44, 16);
    T c54 = (T(C_SUB4) * tz) * c44, s54 = (T(C_SUB4) * tz) * s44;
    DOT3(c54, 34); DOT3(s54, 26);
    T c64 = d_fma(T(VA(4, 6)) * tz, c54, -(T(VB(4, 6)) * inv_r2) * c44);
    T s64 = d_fma(T(VA(4, 6)) * tz, s54, -(T(VB(4, 6)) * inv_r2) * s44);
    DOT3(c64, 46); DOT3(s64, 38);

    // m = 5 (s: 25,37; c: 35,47)
    T c55 = T(C_SEC5) * (tx * c44 - ty * s44);
    T s55 = T(C_SEC5) * (tx * s44 + ty * c44);
    DOT3(c55, 35); DOT3(s55, 25);
    T c65 = (T(C_SUB5) * tz) * c55, s65 = (T(C_SUB5) * tz) * s55;
    DOT3(c65, 47); DOT3(s65, 37);

    // m = 6 (s: 36; c: 48)
    T c66 = T(C_SEC6) * (tx * c55 - ty * s55);
    T s66 = T(C_SEC6) * (tx * s55 + ty * c55);
    DOT3(c66, 48); DOT3(s66, 36);
#undef DOT3
}

// Evaluate regular P_k (l<=5) and grad_v P_k (l<=4) simultaneously in pure registers.
template <typename T>
__device__ __forceinline__ void eval_reg_l5_val_and_grad(
    T vx, T vy, T vz,
    const T* __restrict__ xs,
    const T* __restrict__ gx,
    const T* __restrict__ gy,
    const T* __restrict__ gz,
    T& pk, T& gxp, T& gyp, T& gzp) {
    T r2 = vx * vx + vy * vy + vz * vz;
    T c00 = T(C_SEC0);
    pk = c00 * xs[0];
    gxp = c00 * gx[0];
    gyp = c00 * gy[0];
    gzp = c00 * gz[0];

#define DOT4(val, idx) do { \
    pk  = d_fma((val), xs[(idx)], pk); \
    gxp = d_fma((val), gx[(idx)], gxp); \
    gyp = d_fma((val), gy[(idx)], gyp); \
    gzp = d_fma((val), gz[(idx)], gzp); \
} while (0)

    // m = 0
    T c10 = (T(C_SUB0) * vz) * c00;
    DOT4(c10, 2);
    T c20 = d_fma(T(VA(0, 2)) * vz, c10, -(T(VB(0, 2)) * r2) * c00);
    DOT4(c20, 6);
    T c30 = d_fma(T(VA(0, 3)) * vz, c20, -(T(VB(0, 3)) * r2) * c10);
    DOT4(c30, 12);
    T c40 = d_fma(T(VA(0, 4)) * vz, c30, -(T(VB(0, 4)) * r2) * c20);
    DOT4(c40, 20);
    T c50 = d_fma(T(VA(0, 5)) * vz, c40, -(T(VB(0, 5)) * r2) * c30);
    pk = d_fma(c50, xs[30], pk);

    // m = 1
    T c11 = (T(C_SEC1) * c00) * vx, s11 = (T(C_SEC1) * c00) * vy;
    DOT4(c11, 3); DOT4(s11, 1);
    T c21 = (T(C_SUB1) * vz) * c11, s21 = (T(C_SUB1) * vz) * s11;
    DOT4(c21, 7); DOT4(s21, 5);
    T c31 = d_fma(T(VA(1, 3)) * vz, c21, -(T(VB(1, 3)) * r2) * c11);
    T s31 = d_fma(T(VA(1, 3)) * vz, s21, -(T(VB(1, 3)) * r2) * s11);
    DOT4(c31, 13); DOT4(s31, 11);
    T c41 = d_fma(T(VA(1, 4)) * vz, c31, -(T(VB(1, 4)) * r2) * c21);
    T s41 = d_fma(T(VA(1, 4)) * vz, s31, -(T(VB(1, 4)) * r2) * s21);
    DOT4(c41, 21); DOT4(s41, 19);
    T c51 = d_fma(T(VA(1, 5)) * vz, c41, -(T(VB(1, 5)) * r2) * c31);
    T s51 = d_fma(T(VA(1, 5)) * vz, s41, -(T(VB(1, 5)) * r2) * s31);
    pk = d_fma(c51, xs[31], d_fma(s51, xs[29], pk));

    // m = 2
    T c22 = T(C_SEC2) * (vx * c11 - vy * s11);
    T s22 = T(C_SEC2) * (vx * s11 + vy * c11);
    DOT4(c22, 8); DOT4(s22, 4);
    T c32 = (T(C_SUB2) * vz) * c22, s32 = (T(C_SUB2) * vz) * s22;
    DOT4(c32, 14); DOT4(s32, 10);
    T c42 = d_fma(T(VA(2, 4)) * vz, c32, -(T(VB(2, 4)) * r2) * c22);
    T s42 = d_fma(T(VA(2, 4)) * vz, s32, -(T(VB(2, 4)) * r2) * s22);
    DOT4(c42, 22); DOT4(s42, 18);
    T c52 = d_fma(T(VA(2, 5)) * vz, c42, -(T(VB(2, 5)) * r2) * c32);
    T s52 = d_fma(T(VA(2, 5)) * vz, s42, -(T(VB(2, 5)) * r2) * s32);
    pk = d_fma(c52, xs[32], d_fma(s52, xs[28], pk));

    // m = 3
    T c33 = T(C_SEC3) * (vx * c22 - vy * s22);
    T s33 = T(C_SEC3) * (vx * s22 + vy * c22);
    DOT4(c33, 15); DOT4(s33, 9);
    T c43 = (T(C_SUB3) * vz) * c33, s43 = (T(C_SUB3) * vz) * s33;
    DOT4(c43, 23); DOT4(s43, 17);
    T c53 = d_fma(T(VA(3, 5)) * vz, c43, -(T(VB(3, 5)) * r2) * c33);
    T s53 = d_fma(T(VA(3, 5)) * vz, s43, -(T(VB(3, 5)) * r2) * s33);
    pk = d_fma(c53, xs[33], d_fma(s53, xs[27], pk));

    // m = 4
    T c44 = T(C_SEC4) * (vx * c33 - vy * s33);
    T s44 = T(C_SEC4) * (vx * s33 + vy * c33);
    DOT4(c44, 24); DOT4(s44, 16);
    T c54 = (T(C_SUB4) * vz) * c44, s54 = (T(C_SUB4) * vz) * s44;
    pk = d_fma(c54, xs[34], d_fma(s54, xs[26], pk));

    // m = 5
    T c55 = T(C_SEC5) * (vx * c44 - vy * s44);
    T s55 = T(C_SEC5) * (vx * s44 + vy * c44);
    pk = d_fma(c55, xs[35], d_fma(s55, xs[25], pk));
#undef DOT4
}

// ============================================================================
// Exact ddPCM quintic switching function (matching fp32_partition.py & _switch_fp64)
// ============================================================================
template <typename T>
__device__ __forceinline__ T smoothstep5(T z) {
    return z * z * z * (z * (T(6) * z - T(15)) + T(10));
}

template <typename T>
__device__ __forceinline__ void eval_switch_chi(
    T ratio, T eta, T inv_eta,
    T& chi_out, T& comp_out, int& is_one, int& is_int, T& q_out) {
    if constexpr (sizeof(T) == 4) {
        T q = (ratio - T(1)) * inv_eta;
        q_out = q;
        if (q <= T(-0.5)) {
            is_one = 1; is_int = 0; chi_out = T(1); comp_out = T(0);
        } else if (q >= T(0.5)) {
            is_one = 0; is_int = 0; chi_out = T(0); comp_out = T(1);
        } else {
            is_one = 0; is_int = 1;
            T z = T(0.5) - q;
            T c = T(0.5) + q;
            if (z <= T(0.5)) {
                T d = smoothstep5(z);
                chi_out = d;
                comp_out = T(1) - d;
            } else {
                T d = smoothstep5(c);
                chi_out = T(1) - d;
                comp_out = d;
            }
        }
    } else {
        T q = (ratio - T(1)) * inv_eta;
        q_out = q;
        T a = T(1) - (ratio - T(0.5) * eta);
        if (a <= T(0)) {
            is_one = 0; is_int = 0; chi_out = T(0); comp_out = T(1);
        } else if (a >= eta) {
            is_one = 1; is_int = 0; chi_out = T(1); comp_out = T(0);
        } else {
            is_one = 0; is_int = 1;
            T z = a * inv_eta;
            T d = smoothstep5(z);
            chi_out = d;
            comp_out = T(1) - d;
        }
    }
}

// ============================================================================
// Kernel 0: Fast Native CUDA Overlap & Reverse-Overlap Table Builder
// ============================================================================
// Replaces PyTorch cdist + argsort + boolean transpose (~1.8 ms -> ~0.03 ms!).
// Grid: (N,), Block: 256 threads. Writes nbr_idx/nbr_val (N, N) and rev_idx/rev_val (N, N)
// with per-row counts, plus max_k and coincident_flag in meta[3] = {k_fwd, k_rev, coinc}.
template <typename T>
__global__ void build_overlap_tables_kernel(
    const T* __restrict__ centres,     // (B, N, 3)
    const T* __restrict__ radii,       // (N,)
    int64_t* __restrict__ nbr_idx_out, // (N, N) row-compacted up to count[i]
    uint8_t* __restrict__ nbr_val_out, // (N, N)
    int64_t* __restrict__ rev_idx_out, // (N, N) row-compacted up to rev_count[i]
    uint8_t* __restrict__ rev_val_out, // (N, N)
    int32_t* __restrict__ meta_out,    // (3,) -> [max_k_fwd, max_k_rev, coincident]
    int B, int N, T eta, T safety_bohr) {
    int i = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ int32_t sm_kf;
    __shared__ int32_t sm_kr;
    __shared__ int32_t sm_coinc;
    if (tid == 0) { sm_kf = 0; sm_kr = 0; sm_coinc = 0; }
    __syncthreads();

    T Ri = radii[i];
    T scale = T(1) + T(0.5) * eta;

    // Each thread checks a subset of j = 0..N-1 across all B batch members
    for (int j = tid; j < N; j += blockDim.x) {
        if (j == i) continue;
        T Rj = radii[j];
        T cut_fwd = Ri + scale * Rj + safety_bohr;
        T cut_rev = Rj + scale * Ri + safety_bohr;
        T cut_fwd2 = cut_fwd * cut_fwd;
        T cut_rev2 = cut_rev * cut_rev;
        bool hit_fwd = false;
        bool hit_rev = false;
        bool hit_coinc = false;
        for (int b = 0; b < B; ++b) {
            int bi = b * N + i;
            int bj = b * N + j;
            T dx = centres[bi * 3 + 0] - centres[bj * 3 + 0];
            T dy = centres[bi * 3 + 1] - centres[bj * 3 + 1];
            T dz = centres[bi * 3 + 2] - centres[bj * 3 + 2];
            T d2 = dx * dx + dy * dy + dz * dz;
            if (d2 <= T(1.0e-26)) hit_coinc = true;
            if (d2 < cut_fwd2) hit_fwd = true;
            if (d2 < cut_rev2) hit_rev = true;
        }
        if (hit_coinc) atomicOr(&sm_coinc, 1);
        // Store flags at the canonical j slot.  The previous atomic compaction
        // made otherwise identical solves consume neighbours in scheduler order.
        if (hit_fwd) {
            atomicAdd(&sm_kf, 1);
            nbr_idx_out[(size_t)i * N + j] = (int64_t)j;
            nbr_val_out[(size_t)i * N + j] = 1;
        }
        if (hit_rev) {
            atomicAdd(&sm_kr, 1);
            rev_idx_out[(size_t)i * N + j] = (int64_t)j;
            rev_val_out[(size_t)i * N + j] = 1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        atomicMax(&meta_out[0], sm_kf);
        atomicMax(&meta_out[1], sm_kr);
        if (sm_coinc) atomicOr(&meta_out[2], 1);
    }
}

// Compact (N, N) flags to (N, K) in ascending atom-index order.
__global__ void compact_table_kernel(
    const int64_t* __restrict__ src_idx,
    const uint8_t* __restrict__ src_val,
    int64_t* __restrict__ dst_idx,
    uint8_t* __restrict__ dst_val,
    int N, int K) {
    int i = blockIdx.x;
    if (threadIdx.x != 0 || i >= N) return;
    int k = 0;
    for (int j = 0; j < N && k < K; ++j) {
        if (!src_val[(size_t)i * N + j]) continue;
        dst_val[(size_t)i * K + k] = 1;
        dst_idx[(size_t)i * K + k] = src_idx[(size_t)i * N + j];
        ++k;
    }
    for (; k < K; ++k) {
        dst_val[(size_t)i * K + k] = 0;
        dst_idx[(size_t)i * K + k] = 0;
    }
}

// Pack exposed grid points into flat contiguous per-batch arrays for 100% warp occupancy
// in R_eps^T, point_source_bwd_j, and d_offdiag_grad_j!
template <typename T>
__global__ void build_flat_exposed_kernel(
    const T* __restrict__ centres,       // (B, N, 3)
    const T* __restrict__ radii,         // (N,)
    const T* __restrict__ dirs,          // (P, 3)
    const int32_t* __restrict__ exp_idx, // (B, N, P)
    const int32_t* __restrict__ n_exp,   // (B, N)
    T* __restrict__ flat_xyz,            // (B, N*P, 3)
    int32_t* __restrict__ flat_atom,     // (B, N*P)
    int32_t* __restrict__ flat_p,        // (B, N*P)
    int32_t* __restrict__ flat_off,      // (B, N)
    int32_t* __restrict__ flat_cnt,      // (B,)
    int B, int N, int P) {
    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;
    int ne = n_exp[bi];
    // Prefix offsets are a pure function of atom order; no global atomic
    // allocation is needed and the flat arrays are reproducible.
    int off = 0;
    for (int ii = 0; ii < i; ++ii) off += n_exp[b * N + ii];
    if (tid == 0) {
        flat_off[bi] = off;
        if (i == N - 1) flat_cnt[b] = off + ne;
    }
    __syncthreads();
    if (ne == 0) return;
    size_t b_base = (size_t)b * N * P + off;
    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];
    for (int e = tid; e < ne; e += blockDim.x) {
        int p = exp_idx[bi * P + e];
        size_t m = b_base + e;
        flat_xyz[m * 3 + 0] = cix + Ri * dirs[p * 3 + 0];
        flat_xyz[m * 3 + 1] = ciy + Ri * dirs[p * 3 + 1];
        flat_xyz[m * 3 + 2] = ciz + Ri * dirs[p * 3 + 2];
        flat_atom[m] = i;
        flat_p[m] = p;
    }
}

// ============================================================================
// Kernel 1: Fused overlap partition + exposed compaction + D_diag + 36x36 LU
// ============================================================================
// Grid: (B * N), Block: 256 threads.
// topo_flags[6]:
//   [0]: coincident_grid_node (ratio_dist <= 1e-13)
//   [1]: switch_warn / fp64_sw_bad
//   [2]: single_warn (fp32)
//   [3]: buried_warn (fp32)
//   [4]: ambiguous_fail / fp64_f_bad
//   [5]: singular_lu36
template <typename T>
__global__ void overlap_setup_l5_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ dirs,         // (P, 3)
    const T* __restrict__ weights,      // (P,)
    const T* __restrict__ design,       // (P, 36)
    const T* __restrict__ single_scale, // (36,)
    const int64_t* __restrict__ nbr_idx,// (N, K)
    const uint8_t* __restrict__ nbr_val,// (N, K)
    T* __restrict__ ui_out,             // (B, N, P)
    T* __restrict__ inv_norm_out,       // (B, N, P)
    int32_t* __restrict__ exp_idx_out,  // (B, N, P) compacted exposed p indices
    int32_t* __restrict__ n_exp_out,    // (B, N)
    T* __restrict__ d_diag_out,         // (B, N, 36, 36)
    T* __restrict__ lu_f_out,           // (B, N, 36, 36)
    int32_t* __restrict__ lu_p_out,     // (B, N, 36)
    int32_t* __restrict__ topo_flags,   // (6,)
    int B, int N, int P, int K,
    T eta, T gamma_eps, T topo_margin, int check_topo) {
    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    // Shared memory:
    //   smem_wu[P] (up to 590) -> use fixed 600? Wait: P is usually 194 (or <= 590).
    //   Better: dynamic shared memory or fixed 1024? Fixed A[36][37] = 5.3KB (f32) / 10.6KB (f64)
    //   plus smem_wu[MAX_P_SMEM] -> use union/reuse so total SMEM <= 16 KB!
    __shared__ T smem_A[Q5][Q5 + 1];  // 36 * 37
    __shared__ int32_t smem_n_exp;
    __shared__ int32_t smem_piv;
    __shared__ int32_t smem_flags[6];
    __shared__ T smem_c_nbr[64][3];
    __shared__ T smem_invR_nbr[64];

    if (tid == 0) smem_n_exp = 0;
    if (tid < 6) smem_flags[tid] = 0;
    __syncthreads();

    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];
    T inv_eta = T(1) / eta;
    T lower = T(1) - T(0.5) * eta;
    T upper = T(1) + T(0.5) * eta;

    // Preload neighbor centers/invR into shared memory if K <= 64
    int k_cached = (K <= 64) ? K : 0;
    for (int k = tid; k < k_cached; k += blockDim.x) {
        if (nbr_val[i * K + k]) {
            int j = (int)nbr_idx[i * K + k];
            int bj = b * N + j;
            smem_c_nbr[k][0] = centres[bj * 3 + 0];
            smem_c_nbr[k][1] = centres[bj * 3 + 1];
            smem_c_nbr[k][2] = centres[bj * 3 + 2];
            smem_invR_nbr[k] = T(1) / radii[j];
        } else {
            smem_invR_nbr[k] = T(0);
        }
    }
    __syncthreads();

    int f0 = 0, f1 = 0, f2 = 0, f3 = 0, f4 = 0;

    // Step 1: Partition ui, inv_norm, topology checks, and exposed compaction
    for (int p = tid; p < P; p += blockDim.x) {
        T px = cix + Ri * dirs[p * 3 + 0];
        T py = ciy + Ri * dirs[p * 3 + 1];
        T pz = ciz + Ri * dirs[p * 3 + 2];

        T fi = T(0);
        T stable_comp = T(0);
        int one_cnt = 0;
        int int_cnt = 0;

        for (int k = 0; k < K; ++k) {
            T cjx, cjy, cjz, invRj;
            if (k < k_cached) {
                invRj = smem_invR_nbr[k];
                if (invRj == T(0)) continue;
                cjx = smem_c_nbr[k][0];
                cjy = smem_c_nbr[k][1];
                cjz = smem_c_nbr[k][2];
            } else {
                if (!nbr_val[i * K + k]) continue;
                int j = (int)nbr_idx[i * K + k];
                int bj = b * N + j;
                cjx = centres[bj * 3 + 0];
                cjy = centres[bj * 3 + 1];
                cjz = centres[bj * 3 + 2];
                invRj = T(1) / radii[j];
            }
            T dx = px - cjx;
            T dy = py - cjy;
            T dz = pz - cjz;
            T dist = d_sqrt(dx * dx + dy * dy + dz * dz);
            if (dist <= T(1.0e-13)) f0 = 1;
            T ratio = dist * invRj;
            T chi_k, comp_k, q_k;
            int is_one, is_int;
            eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
            fi += chi_k;
            if (is_int) stable_comp += comp_k;
            one_cnt += is_one;
            int_cnt += is_int;

            if (check_topo) {
                if constexpr (sizeof(T) == 4) {
                    T ep = eta * min(d_abs(q_k + T(0.5)), d_abs(q_k - T(0.5)));
                    if (ep <= topo_margin) f1 = 1;
                } else {
                    T sm = min(d_abs(ratio - lower), d_abs(ratio - upper));
                    if (sm <= topo_margin) f1 = 1;
                }
            }
        }

        T ui_val;
        T norm_val;
        if constexpr (sizeof(T) == 4) {
            if (one_cnt > 0) {
                ui_val = T(0);
            } else if (int_cnt == 0) {
                ui_val = T(1);
            } else if (int_cnt == 1) {
                ui_val = stable_comp;
            } else {
                ui_val = max(T(1) - fi, T(0));
            }
            bool upper_br = (one_cnt >= 2) || (one_cnt == 1 && int_cnt > 0) ||
                            (int_cnt > 1 && fi >= T(1));
            norm_val = upper_br ? fi : T(1);
            if (check_topo && int_cnt > 0) {
                bool near_one = d_abs(fi - T(1)) <= topo_margin;
                if (near_one) {
                    if (one_cnt == 0 && int_cnt == 1) f2 = 1;
                    if (one_cnt > 0) f3 = 1;
                    if (one_cnt == 0 && int_cnt > 1) f4 = 1;
                }
            }
        } else {
            ui_val = max(T(1) - fi, T(0));
            norm_val = max(fi, T(1));
            if (check_topo && int_cnt > 0 && d_abs(fi - T(1)) <= topo_margin) {
                f4 = 1;
            }
        }

        ui_out[bi * P + p] = ui_val;
        inv_norm_out[bi * P + p] = T(1) / norm_val;
        exp_idx_out[bi * P + p] = (ui_val > T(0)) ? p : -1;
    }

    if (f0) atomicOr(&smem_flags[0], 1);
    if (f1) atomicOr(&smem_flags[1], 1);
    if (f2) atomicOr(&smem_flags[2], 1);
    if (f3) atomicOr(&smem_flags[3], 1);
    if (f4) atomicOr(&smem_flags[4], 1);
    __syncthreads();

    // Compact p in ascending quadrature order after all flags are visible.
    if (tid == 0) {
        int count = 0;
        for (int p = 0; p < P; ++p) {
            int value = exp_idx_out[bi * P + p];
            if (value >= 0) exp_idx_out[bi * P + count++] = value;
        }
        smem_n_exp = count;
        n_exp_out[bi] = count;
    }
    __syncthreads();
    int n_exp = smem_n_exp;
    if (tid < 5 && smem_flags[tid]) atomicOr(&topo_flags[tid], 1);

    // Step 2: Compute D_diag[b, i, r, c] = sum_{e=0..n_exp-1} Y[p, r] * (w[p] * u[p]) * (-0.5 * Y[p, c] * s[c])
    // Note: M_reps[r, c] = gamma_eps * delta_{r,c} - D_diag[r, c].
    // Compute upper triangle of S[r, c] = sum_e (w[p]*u[p]) * Y[p, r] * Y[p, c] (666 entries) across 256 threads!
    T* d_blk = d_diag_out + (size_t)bi * Q5 * Q5;
    for (int idx = tid; idx < Q5 * Q5; idx += blockDim.x) {
        int r = idx / Q5;
        int c = idx - r * Q5;
        if (r <= c) {
            T acc = T(0);
            for (int e = 0; e < n_exp; ++e) {
                int p = exp_idx_out[bi * P + e];
                T wu = weights[p] * ui_out[bi * P + p];
                acc = d_fma(wu * design[p * Q5 + r], design[p * Q5 + c], acc);
            }
            T d_rc = T(-0.5) * acc * single_scale[c];
            T d_cr = T(-0.5) * acc * single_scale[r];
            d_blk[r * Q5 + c] = d_rc;
            d_blk[c * Q5 + r] = d_cr;
            smem_A[r][c] = (r == c ? gamma_eps : T(0)) - d_rc;
            smem_A[c][r] = (r == c ? gamma_eps : T(0)) - d_cr;
        }
    }
    __syncthreads();

    // Step 3: In-SMEM 36x36 partial-pivoting LU factorization of M_reps
    int32_t* piv_out = lu_p_out + bi * Q5;
    for (int k = 0; k < Q5; ++k) {
        if (tid == 0) {
            int best = k;
            T best_val = d_abs(smem_A[k][k]);
            for (int r = k + 1; r < Q5; ++r) {
                T v = d_abs(smem_A[r][k]);
                if (v > best_val) {
                    best_val = v;
                    best = r;
                }
            }
            smem_piv = best;
            piv_out[k] = best;
            if (best_val == T(0)) atomicOr(&topo_flags[5], 1);
        }
        __syncthreads();
        int piv = smem_piv;
        if (piv != k && tid < Q5) {
            T tmp = smem_A[k][tid];
            smem_A[k][tid] = smem_A[piv][tid];
            smem_A[piv][tid] = tmp;
        }
        __syncthreads();
        T diag = smem_A[k][k];
        T inv_diag = (diag != T(0)) ? (T(1) / diag) : T(0);
        if (tid > k && tid < Q5) {
            smem_A[tid][k] *= inv_diag;
        }
        __syncthreads();
        int rem = Q5 - 1 - k;
        int total_upd = rem * rem;
        for (int u = tid; u < total_upd; u += blockDim.x) {
            int dr = u / rem;
            int dc = u - dr * rem;
            int r = k + 1 + dr;
            int c = k + 1 + dc;
            smem_A[r][c] = d_fma(-smem_A[r][k], smem_A[k][c], smem_A[r][c]);
        }
        __syncthreads();
    }

    // Store LU factors
    T* lu_blk = lu_f_out + (size_t)bi * Q5 * Q5;
    for (int idx = tid; idx < Q5 * Q5; idx += blockDim.x) {
        int r = idx / Q5;
        int c = idx - r * Q5;
        lu_blk[idx] = smem_A[r][c];
    }
}

// ============================================================================
// Kernel 2: SMEM-tiled Point-Source Phi + Fused RHS b = -Y^T (w * u * Phi)
// ============================================================================
template <typename T>
__global__ void point_source_phi_rhs_kernel(
    const T* __restrict__ centres,  // (B, N, 3)
    const T* __restrict__ radii,    // (N,)
    const T* __restrict__ dirs,     // (P, 3)
    const T* __restrict__ weights,  // (P,)
    const T* __restrict__ design,   // (P, 36)
    const T* __restrict__ ui,       // (B, N, P)
    const T* __restrict__ charges,  // (B, N)
    const T* __restrict__ dipoles,  // (B, N, 3)
    T* __restrict__ phi_out,        // (B, N, P)
    T* __restrict__ rhs_out,        // (B, N, 36)
    int B, int N, int P) {
    constexpr int TILE_J = 32;
    __shared__ T sm_c[TILE_J][3];
    __shared__ T sm_q[TILE_J];
    __shared__ T sm_d[TILE_J][3];
    __shared__ T sm_wuphi[592]; // supports up to P=590

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];

    int n_passes = (P + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int pass = 0; pass < n_passes; ++pass) {
        int p = pass * blockDim.x + tid;
        T px = T(0), py = T(0), pz = T(0);
        if (p < P) {
            px = cix + Ri * dirs[p * 3 + 0];
            py = ciy + Ri * dirs[p * 3 + 1];
            pz = ciz + Ri * dirs[p * 3 + 2];
        }
        T acc = T(0);

        for (int j0 = 0; j0 < N; j0 += TILE_J) {
            int tlen = min(TILE_J, N - j0);
            if (tid < tlen) {
                int bj = b * N + j0 + tid;
                sm_c[tid][0] = centres[bj * 3 + 0];
                sm_c[tid][1] = centres[bj * 3 + 1];
                sm_c[tid][2] = centres[bj * 3 + 2];
                sm_q[tid] = charges[bj];
                sm_d[tid][0] = dipoles[bj * 3 + 0];
                sm_d[tid][1] = dipoles[bj * 3 + 1];
                sm_d[tid][2] = dipoles[bj * 3 + 2];
            }
            __syncthreads();
            if (p < P) {
                for (int jj = 0; jj < tlen; ++jj) {
                    T dx = px - sm_c[jj][0];
                    T dy = py - sm_c[jj][1];
                    T dz = pz - sm_c[jj][2];
                    T r2 = dx * dx + dy * dy + dz * dz;
                    T inv_r = d_rsqrt(r2);
                    T inv_r3 = inv_r * inv_r * inv_r;
                    T dot = dx * sm_d[jj][0] + dy * sm_d[jj][1] + dz * sm_d[jj][2];
                    acc = d_fma(sm_q[jj], inv_r, d_fma(dot, inv_r3, acc));
                }
            }
            __syncthreads();
        }
        if (p < P) {
            phi_out[bi * P + p] = acc;
            if (p < 592) sm_wuphi[p] = -(weights[p] * ui[bi * P + p] * acc);
        }
    }
    __syncthreads();

    // Project rhs[b, i, q] = sum_p Y[p, q] * (-w[p] * u[p] * phi[p])
    // 8 warps cooperate across 36 outputs!
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    for (int q = wid; q < Q5; q += nwarps) {
        T acc = T(0);
        for (int p = lane; p < P; p += 32) {
            T wup = (p < 592) ? sm_wuphi[p] : -(weights[p] * ui[bi * P + p] * phi_out[bi * P + p]);
            acc = d_fma(design[p * Q5 + q], wup, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) rhs_out[bi * Q5 + q] = acc;
    }
}

// ============================================================================
// Kernel 3: Fused Register-Streaming SMEM-Tiled R_eps @ x (lmax=5)
// ============================================================================
// Computes y = gamma_eps * x - D_diag @ x - D_off @ x in ONE kernel launch.
// Uses compacted exposed grid points exp_idx so buried grid points execute 0 FLOPs!
// If f_tot_out != nullptr, also writes F_tot(x)[b, i, p] = F_self(x) + F_off(x).
template <typename T>
__global__ void apply_R_eps_l5_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ dirs,         // (P, 3)
    const T* __restrict__ weights,      // (P,)
    const T* __restrict__ design,       // (P, 36)
    const T* __restrict__ single_scale, // (36,)
    const T* __restrict__ double_scale, // (36,)
    const T* __restrict__ ui,           // (B, N, P)
    const int32_t* __restrict__ exp_idx,// (B, N, P)
    const int32_t* __restrict__ n_exp,  // (B, N)
    const T* __restrict__ d_diag,       // (B, N, 36, 36)
    const T* __restrict__ x_in,         // (B, N, 36)
    T* __restrict__ y_out,              // (B, N, 36)
    T* __restrict__ f_tot_out,          // optional (B, N, P) or nullptr
    int B, int N, int P, T gamma_eps) {
    constexpr int TILE_J = 16;
    __shared__ T sm_c[TILE_J][3];
    __shared__ T sm_invR[TILE_J];
    __shared__ T sm_x[TILE_J][Q5];
    __shared__ T sm_wuv[592]; // indexed by compacted exposed slot e

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;
    int ne = n_exp[bi];

    // Fast path: completely buried sphere (D_diag == 0, D_off == 0)
    if (ne == 0) {
        if (tid < Q5) {
            y_out[bi * Q5 + tid] = gamma_eps * x_in[bi * Q5 + tid];
        }
        if (f_tot_out != nullptr) {
            for (int p = tid; p < P; p += blockDim.x) f_tot_out[bi * P + p] = T(0);
        }
        return;
    }

    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];

    // Zero f_tot_out on buried nodes if requested
    if (f_tot_out != nullptr) {
        for (int p = tid; p < P; p += blockDim.x) f_tot_out[bi * P + p] = T(0);
    }

    // Process compacted exposed grid points in passes of blockDim.x (1 pass when ne <= 256!)
    int n_passes = (ne + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int pass = 0; pass < n_passes; ++pass) {
        int e = pass * blockDim.x + tid;
        int p = (e < ne) ? exp_idx[bi * P + e] : 0;
        T px = T(0), py = T(0), pz = T(0);
        if (e < ne) {
            px = cix + Ri * dirs[p * 3 + 0];
            py = ciy + Ri * dirs[p * 3 + 1];
            pz = ciz + Ri * dirs[p * 3 + 2];
        }
        T vp = T(0);

        for (int j0 = 0; j0 < N; j0 += TILE_J) {
            int tlen = min(TILE_J, N - j0);
            if (tid < tlen) {
                int j = j0 + tid;
                int bj = b * N + j;
                sm_c[tid][0] = centres[bj * 3 + 0];
                sm_c[tid][1] = centres[bj * 3 + 1];
                sm_c[tid][2] = centres[bj * 3 + 2];
                sm_invR[tid] = T(1) / radii[j];
            }
            // Cooperatively load & scale x[b, j0..j0+tlen-1, 0..35]
            int total_x = tlen * Q5;
            for (int idx = tid; idx < total_x; idx += blockDim.x) {
                int jj = idx / Q5;
                int q = idx - jj * Q5;
                int bj = b * N + j0 + jj;
                sm_x[jj][q] = x_in[bj * Q5 + q] * double_scale[q];
            }
            __syncthreads();

            if (e < ne) {
                for (int jj = 0; jj < tlen; ++jj) {
                    int j = j0 + jj;
                    if (j == i) continue;
                    T invRj = sm_invR[jj];
                    T vx = (px - sm_c[jj][0]) * invRj;
                    T vy = (py - sm_c[jj][1]) * invRj;
                    T vz = (pz - sm_c[jj][2]) * invRj;
                    vp += eval_irr_l5_dot(vx, vy, vz, sm_x[jj]);
                }
            }
            __syncthreads();
        }

        if (e < ne) {
            T wu = weights[p] * ui[bi * P + p];
            if (e < 592) sm_wuv[e] = wu * vp;
            if (f_tot_out != nullptr) {
                // F_self(x)_p = -0.5 * sum_q (single_scale[q] * x[b,i,q]) * Y[p, q]
                T f_self = T(0);
                const T* xi = x_in + bi * Q5;
                const T* yp = design + p * Q5;
                for (int q = 0; q < Q5; ++q) {
                    f_self = d_fma(yp[q], single_scale[q] * xi[q], f_self);
                }
                f_tot_out[bi * P + p] = vp - T(0.5) * f_self;
            }
        }
    }
    __syncthreads();

    // Reuse sm_x[0] to hold x_in[b, i, 0..35]
    if (tid < Q5) sm_x[0][tid] = x_in[bi * Q5 + tid];
    __syncthreads();

    // Fused projection Y^T (w * u * vp) + (gamma_eps * x_i - D_diag @ x_i)
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    const T* d_blk = d_diag + (size_t)bi * Q5 * Q5;
    for (int q = wid; q < Q5; q += nwarps) {
        T off_q = T(0);
        for (int e = lane; e < ne; e += 32) {
            int p = exp_idx[bi * P + e];
            off_q = d_fma(design[p * Q5 + q], sm_wuv[e], off_q);
        }
        off_q = warp_reduce_sum(off_q);
        // Also compute D_diag[q, :] . x_i via warp reduction
        T diag_q = T(0);
        for (int c = lane; c < Q5; c += 32) {
            diag_q = d_fma(d_blk[q * Q5 + c], sm_x[0][c], diag_q);
        }
        diag_q = warp_reduce_sum(diag_q);
        if (lane == 0) {
            y_out[bi * Q5 + q] = gamma_eps * sm_x[0][q] - diag_q - off_q;
        }
    }
}

// Kernel 3b: 100%-Occupancy Flattened R_eps Off-Diagonal + Fast Per-Atom Projection
// Processes 256 exposed nodes per block across TILE_J=32 atoms (zero idle warps,
// zero 2-pass stragglers, 3x fewer x_in SMEM loads!).
// For identical geometries only, a thread can reuse the same Kelvin
// recurrence for two right-hand sides. Keep each dot product in q order
// and each sum over atoms in j order, as in the single-RHS kernel.
template <typename T, int RHS = 1>
__global__ void apply_R_eps_offdiag_flat_l5_kernel(
    const T* __restrict__ centres,        // (B, N, 3)
    const T* __restrict__ radii,          // (N,)
    const T* __restrict__ double_scale,   // (36,)
    const T* __restrict__ flat_xyz,       // (B, N*P, 3)
    const int32_t* __restrict__ flat_atom,// (B, N*P)
    const int32_t* __restrict__ flat_cnt, // (B,)
    const T* __restrict__ x_in,           // (B, N, 36)
    T* __restrict__ flat_vp_out,          // (B, N*P)
    int B, int N, int P) {
    constexpr int TILE_J = 32;
    __shared__ T sm_c[TILE_J][3];
    __shared__ T sm_invR[TILE_J];
    __shared__ T sm_x[RHS][TILE_J][Q5];

    int b = blockIdx.y * RHS;
    int m_tot = flat_cnt[b];
    int m0 = blockIdx.x * 256;
    if (m0 >= m_tot) return;

    int tid = threadIdx.x;
    int m = m0 + tid;
    bool active = (m < m_tot);
    size_t b_base = (size_t)b * N * P;

    T px = T(0), py = T(0), pz = T(0);
    int my_i = -1;
    if (active) {
        size_t idx3 = (b_base + m) * 3;
        px = flat_xyz[idx3 + 0];
        py = flat_xyz[idx3 + 1];
        pz = flat_xyz[idx3 + 2];
        my_i = flat_atom[b_base + m];
    }

    T vp[RHS] = {};
    for (int j0 = 0; j0 < N; j0 += TILE_J) {
        int tlen = min(TILE_J, N - j0);
        if (tid < tlen) {
            int j = j0 + tid;
            int bj = b * N + j;
            sm_c[tid][0] = centres[bj * 3 + 0];
            sm_c[tid][1] = centres[bj * 3 + 1];
            sm_c[tid][2] = centres[bj * 3 + 2];
            sm_invR[tid] = T(1) / radii[j];
        }
        int total_x = tlen * Q5;
        for (int idx = tid; idx < total_x; idx += 256) {
            int jj = idx / Q5;
            int q = idx - jj * Q5;
            int bj = b * N + j0 + jj;
#pragma unroll
            for (int r = 0; r < RHS; ++r) {
                sm_x[r][jj][q] = x_in[(bj + r * N) * Q5 + q] * double_scale[q];
            }
        }
        __syncthreads();

        if (active) {
            for (int jj = 0; jj < tlen; ++jj) {
                if (j0 + jj == my_i) continue;
                T invRj = sm_invR[jj];
                T vx = (px - sm_c[jj][0]) * invRj;
                T vy = (py - sm_c[jj][1]) * invRj;
                T vz = (pz - sm_c[jj][2]) * invRj;
#pragma unroll
                for (int r = 0; r < RHS; ++r) {
                    vp[r] += eval_irr_l5_dot(vx, vy, vz, sm_x[r][jj]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int r = 0; r < RHS; ++r) {
            flat_vp_out[b_base + (size_t)r * N * P + m] = vp[r];
        }
    }
}

template <typename T>
__global__ void finish_R_eps_y_l5_kernel(
    const T* __restrict__ weights,        // (P,)
    const T* __restrict__ design,         // (P, 36)
    const T* __restrict__ single_scale,   // (36,)
    const T* __restrict__ ui,             // (B, N, P)
    const int32_t* __restrict__ exp_idx,  // (B, N, P)
    const int32_t* __restrict__ n_exp,    // (B, N)
    const int32_t* __restrict__ flat_off, // (B, N)
    const T* __restrict__ d_diag,         // (B, N, 36, 36)
    const T* __restrict__ x_in,           // (B, N, 36)
    const T* __restrict__ flat_vp,        // (B, N*P)
    T* __restrict__ y_out,                // (B, N, 36)
    T* __restrict__ f_tot_out,            // optional (B, N, P) or nullptr
    int B, int N, int P, T gamma_eps) {
    __shared__ T sm_x[Q5];
    __shared__ T sm_wuv[592];

    int bi = blockIdx.x;
    int b = bi / N;
    int tid = threadIdx.x;
    int ne = n_exp[bi];

    if (ne == 0) {
        if (tid < Q5) {
            y_out[bi * Q5 + tid] = gamma_eps * x_in[bi * Q5 + tid];
        }
        if (f_tot_out != nullptr) {
            for (int p = tid; p < P; p += blockDim.x) f_tot_out[bi * P + p] = T(0);
        }
        return;
    }

    if (tid < Q5) sm_x[tid] = x_in[bi * Q5 + tid];
    if (f_tot_out != nullptr) {
        for (int p = tid; p < P; p += blockDim.x) f_tot_out[bi * P + p] = T(0);
    }
    __syncthreads();

    size_t base = (size_t)b * N * P + flat_off[bi];
    for (int e = tid; e < ne; e += blockDim.x) {
        int p = exp_idx[bi * P + e];
        T vp = flat_vp[base + e];
        if (e < 592) sm_wuv[e] = weights[p] * ui[bi * P + p] * vp;
        if (f_tot_out != nullptr) {
            T f_self = T(0);
            const T* yp = design + p * Q5;
            for (int q = 0; q < Q5; ++q) {
                f_self = d_fma(yp[q], single_scale[q] * sm_x[q], f_self);
            }
            f_tot_out[bi * P + p] = vp - T(0.5) * f_self;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    const T* d_blk = d_diag + (size_t)bi * Q5 * Q5;
    for (int q = wid; q < Q5; q += nwarps) {
        T off_q = T(0);
        for (int e = lane; e < ne; e += 32) {
            int p = exp_idx[bi * P + e];
            off_q = d_fma(design[p * Q5 + q], sm_wuv[e], off_q);
        }
        off_q = warp_reduce_sum(off_q);
        T diag_q = T(0);
        for (int c = lane; c < Q5; c += 32) {
            diag_q = d_fma(d_blk[q * Q5 + c], sm_x[c], diag_q);
        }
        diag_q = warp_reduce_sum(diag_q);
        if (lane == 0) {
            y_out[bi * Q5 + q] = gamma_eps * sm_x[q] - diag_q - off_q;
        }
    }
}

// ============================================================================
// Kernel 4: Fused R_eps^T @ u (lmax=5)
//   Stage 4a: project u_grid[b, i, e] = w[p] * ui[b, i, p] * (Y @ u[b, i])[p]
//             only for compacted exposed slots e < n_exp[b, i].
//   Stage 4b: 1 block per (b, j), register-accumulated D_off^T + (gamma_eps * u - D_diag^T @ u).
// ============================================================================
template <typename T>
__global__ void project_reps_T_flat_kernel(
    const T* __restrict__ weights,      // (P,)
    const T* __restrict__ design,       // (P, 36)
    const T* __restrict__ ui,           // (B, N, P)
    const int32_t* __restrict__ exp_idx,// (B, N, P)
    const int32_t* __restrict__ n_exp,  // (B, N)
    const int32_t* __restrict__ flat_off,// (B, N)
    const T* __restrict__ u_in,         // (B, N, 36)
    T* __restrict__ flat_ug,            // (B, N*P) flat compacted!
    int B, int N, int P) {
    __shared__ T sm_u[Q5];
    int bi = blockIdx.x;
    int b = bi / N;
    int tid = threadIdx.x;
    int ne = n_exp[bi];
    if (ne == 0) return;
    if (tid < Q5) sm_u[tid] = u_in[bi * Q5 + tid];
    __syncthreads();
    size_t base = (size_t)b * N * P + flat_off[bi];
    for (int e = tid; e < ne; e += blockDim.x) {
        int p = exp_idx[bi * P + e];
        const T* yp = design + p * Q5;
        T acc = T(0);
#pragma unroll
        for (int q = 0; q < Q5; ++q) acc = d_fma(yp[q], sm_u[q], acc);
        flat_ug[base + e] = weights[p] * ui[bi * P + p] * acc;
    }
}

template <typename T, int RHS = 1>
__global__ void apply_R_eps_T_l5_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ double_scale, // (36,)
    const T* __restrict__ flat_xyz,     // (B, N*P, 3)
    const int32_t* __restrict__ flat_atom, // (B, N*P)
    const int32_t* __restrict__ flat_cnt,  // (B,)
    const T* __restrict__ d_diag,       // (B, N, 36, 36)
    const T* __restrict__ u_in,         // (B, N, 36)
    const T* __restrict__ flat_ug,      // (B, N*P)
    T* __restrict__ y_out,              // (B, N, 36)
    int B, int N, int P, T gamma_eps) {
    static_assert(RHS == 1 || RHS == 2);
    __shared__ T sm_red[8][Q5];
    __shared__ T sm_u[Q5];

    int b = (blockIdx.x / N) * RHS;
    int j = blockIdx.x % N;
    int bj = b * N + j;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;

    T cjx = centres[bj * 3 + 0];
    T cjy = centres[bj * 3 + 1];
    T cjz = centres[bj * 3 + 2];
    T invRj = T(1) / radii[j];

    T acc[Q5] = {};
    float2 paired[Q5] = {};

    // Adjacent copies share the exposed nodes, but not their grid weights.
    int m_tot = flat_cnt[b];
    size_t b_base = (size_t)b * N * P;
    const T* xyz_b = flat_xyz + b_base * 3;
    const int32_t* atm_b = flat_atom + b_base;
    const T* ug_b = flat_ug + b_base;

    for (int m = tid; m < m_tot; m += blockDim.x) {
        if (atm_b[m] == j) continue;
        T wt = ug_b[m];
        T w2 = RHS == 2 ? ug_b[(size_t)N * P + m] : T(0);
        if (wt == T(0) && w2 == T(0)) continue;
        T vx = (xyz_b[m * 3 + 0] - cjx) * invRj;
        T vy = (xyz_b[m * 3 + 1] - cjy) * invRj;
        T vz = (xyz_b[m * 3 + 2] - cjz) * invRj;
        if constexpr (RHS == 1) {
            accum_irr_l5(vx, vy, vz, wt, acc);
        } else {
            accum_irr_l5(vx, vy, vz, make_float2(wt, w2), paired);
        }
    }

#pragma unroll
    for (int rhs = 0; rhs < RHS; ++rhs) {
        // All warps must finish reading the previous reduction before reuse.
        if (rhs > 0) __syncthreads();
        int row = bj + rhs * N;
        // Reduce acc[1..35] across block via warp shuffle + SMEM
        if (tid < Q5) sm_u[tid] = u_in[row * Q5 + tid];
        for (int q = 1; q < Q5; ++q) {
            T partial = RHS == 1 ? acc[q] : (rhs == 0 ? paired[q].x : paired[q].y);
            T v = warp_reduce_sum(partial);
            if (lane == 0) sm_red[wid][q] = v;
        }
        if (lane == 0) sm_red[wid][0] = T(0);
        __syncthreads();

        // Final combine: gamma_eps * u_j - D_diag_j^T @ u_j - double_scale * D_off_T
        const T* d_blk = d_diag + (size_t)row * Q5 * Q5;
        for (int q = wid; q < Q5; q += nwarps) {
            T off_q = T(0);
            if (lane < nwarps) off_q = sm_red[lane][q];
            off_q = warp_reduce_sum(off_q) * double_scale[q];
            T diag_q = T(0);
            for (int r = lane; r < Q5; r += 32) {
                diag_q = d_fma(d_blk[r * Q5 + q], sm_u[r], diag_q);
            }
            diag_q = warp_reduce_sum(diag_q);
            if (lane == 0) {
                y_out[row * Q5 + q] = gamma_eps * sm_u[q] - diag_q - off_q;
            }
        }
    }
}

// ============================================================================
// Kernel 5: Zero-l_blocks Matrix-Free chi>0-skipping L @ x and L^T @ u (lmax=5)
// ============================================================================
template <typename T>
__global__ void apply_L_l5_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ dirs,         // (P, 3)
    const T* __restrict__ weights,      // (P,)
    const T* __restrict__ design,       // (P, 36)
    const T* __restrict__ single_scale, // (36,)
    const int64_t* __restrict__ nbr_idx,// (N, K)
    const uint8_t* __restrict__ nbr_val,// (N, K)
    const T* __restrict__ inv_norm,     // (B, N, P)
    const T* __restrict__ x_in,         // (B, N, 36)
    T* __restrict__ y_out,              // (B, N, 36)
    int B, int N, int P, int K, T eta) {
    constexpr int TILE_K = 32;
    __shared__ T sm_c[TILE_K][3];
    __shared__ T sm_invR[TILE_K];
    __shared__ T sm_sx[TILE_K][Q5];
    __shared__ T sm_vp[592];

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    if (K == 0) {
        if (tid < Q5) y_out[bi * Q5 + tid] = single_scale[tid] * x_in[bi * Q5 + tid];
        return;
    }

    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];
    T inv_eta = T(1) / eta;
    T upper_cut = T(1) + T(0.5) * eta;

    int n_passes = (P + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int pass = 0; pass < n_passes; ++pass) {
        int p = pass * blockDim.x + tid;
        T px = T(0), py = T(0), pz = T(0);
        if (p < P) {
            px = cix + Ri * dirs[p * 3 + 0];
            py = ciy + Ri * dirs[p * 3 + 1];
            pz = ciz + Ri * dirs[p * 3 + 2];
        }
        T vp = T(0);

        for (int k0 = 0; k0 < K; k0 += TILE_K) {
            int tlen = min(TILE_K, K - k0);
            if (tid < tlen) {
                int k = k0 + tid;
                if (nbr_val[i * K + k]) {
                    int j = (int)nbr_idx[i * K + k];
                    int bj = b * N + j;
                    sm_c[tid][0] = centres[bj * 3 + 0];
                    sm_c[tid][1] = centres[bj * 3 + 1];
                    sm_c[tid][2] = centres[bj * 3 + 2];
                    sm_invR[tid] = T(1) / radii[j];
                } else {
                    sm_invR[tid] = T(0);
                }
            }
            int total_x = tlen * Q5;
            for (int idx = tid; idx < total_x; idx += blockDim.x) {
                int kk = idx / Q5;
                int q = idx - kk * Q5;
                int k = k0 + kk;
                if (nbr_val[i * K + k]) {
                    int j = (int)nbr_idx[i * K + k];
                    int bj = b * N + j;
                    sm_sx[kk][q] = x_in[bj * Q5 + q] * single_scale[q];
                } else {
                    sm_sx[kk][q] = T(0);
                }
            }
            __syncthreads();

            if (p < P) {
                for (int kk = 0; kk < tlen; ++kk) {
                    T invRj = sm_invR[kk];
                    if (invRj == T(0)) continue;
                    T vx = (px - sm_c[kk][0]) * invRj;
                    T vy = (py - sm_c[kk][1]) * invRj;
                    T vz = (pz - sm_c[kk][2]) * invRj;
                    T r2 = vx * vx + vy * vy + vz * vz;
                    // ~88% of grid points skip right here in 6 FLOPs!
                    if (r2 >= upper_cut * upper_cut) continue;
                    T ratio = d_sqrt(r2);
                    T chi_k, comp_k, q_k;
                    int is_one, is_int;
                    eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                    if (chi_k == T(0)) continue;
                    vp = d_fma(chi_k, eval_reg_l5_dot(vx, vy, vz, sm_sx[kk]), vp);
                }
            }
            __syncthreads();
        }

        if (p < P && p < 592) {
            sm_vp[p] = -(weights[p] * inv_norm[bi * P + p]) * vp;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    for (int q = wid; q < Q5; q += nwarps) {
        T off_q = T(0);
        for (int p = lane; p < P; p += 32) {
            off_q = d_fma(design[p * Q5 + q], sm_vp[p], off_q);
        }
        off_q = warp_reduce_sum(off_q);
        if (lane == 0) {
            y_out[bi * Q5 + q] = single_scale[q] * x_in[bi * Q5 + q] + off_q;
        }
    }
}

template <typename T>
__global__ void project_LT_grid_kernel(
    const T* __restrict__ weights,   // (P,)
    const T* __restrict__ design,    // (P, 36)
    const T* __restrict__ inv_norm,  // (B, N, P)
    const T* __restrict__ u_in,      // (B, N, 36)
    T* __restrict__ u_grid_out,      // (B, N, P)
    int B, int N, int P) {
    __shared__ T sm_u[Q5];
    int bi = blockIdx.x;
    int tid = threadIdx.x;
    if (tid < Q5) sm_u[tid] = u_in[bi * Q5 + tid];
    __syncthreads();
    for (int p = tid; p < P; p += blockDim.x) {
        const T* yp = design + p * Q5;
        T acc = T(0);
#pragma unroll
        for (int q = 0; q < Q5; ++q) acc = d_fma(yp[q], sm_u[q], acc);
        u_grid_out[bi * P + p] = weights[p] * inv_norm[bi * P + p] * acc;
    }
}

template <typename T>
__global__ void apply_LT_l5_kernel(
    const T* __restrict__ centres,       // (B, N, 3)
    const T* __restrict__ radii,         // (N,)
    const T* __restrict__ dirs,          // (P, 3)
    const T* __restrict__ single_scale,  // (36,)
    const int64_t* __restrict__ rev_idx, // (N, Kr) spheres i whose table contains j
    const uint8_t* __restrict__ rev_val, // (N, Kr)
    const T* __restrict__ u_in,          // (B, N, 36)
    const T* __restrict__ u_grid,        // (B, N, P)
    T* __restrict__ y_out,               // (B, N, 36)
    int B, int N, int P, int Kr, T eta) {
    __shared__ T sm_red[8][Q5];
    int bj = blockIdx.x;
    int b = bj / N;
    int j = bj - b * N;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;

    if (Kr == 0) {
        if (tid < Q5) y_out[bj * Q5 + tid] = single_scale[tid] * u_in[bj * Q5 + tid];
        return;
    }

    T cjx = centres[bj * 3 + 0];
    T cjy = centres[bj * 3 + 1];
    T cjz = centres[bj * 3 + 2];
    T invRj = T(1) / radii[j];
    T inv_eta = T(1) / eta;
    T upper_cut2 = (T(1) + T(0.5) * eta) * (T(1) + T(0.5) * eta);

    T acc[Q5];
#pragma unroll
    for (int q = 0; q < Q5; ++q) acc[q] = T(0);

    for (int m = 0; m < Kr; ++m) {
        if (!rev_val[j * Kr + m]) continue;
        int i = (int)rev_idx[j * Kr + m];
        int bi = b * N + i;
        T cix = centres[bi * 3 + 0];
        T ciy = centres[bi * 3 + 1];
        T ciz = centres[bi * 3 + 2];
        T Ri = radii[i];
        const T* ug_row = u_grid + bi * P;

        for (int p = tid; p < P; p += blockDim.x) {
            T vx = (cix + Ri * dirs[p * 3 + 0] - cjx) * invRj;
            T vy = (ciy + Ri * dirs[p * 3 + 1] - cjy) * invRj;
            T vz = (ciz + Ri * dirs[p * 3 + 2] - cjz) * invRj;
            T r2 = vx * vx + vy * vy + vz * vz;
            if (r2 >= upper_cut2) continue;
            T ratio = d_sqrt(r2);
            T chi_k, comp_k, q_k;
            int is_one, is_int;
            eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
            if (chi_k == T(0)) continue;
            T wt = -(ug_row[p] * chi_k);
            accum_reg_l5(vx, vy, vz, wt, acc);
        }
    }

    for (int q = 0; q < Q5; ++q) {
        T v = warp_reduce_sum(acc[q]);
        if (lane == 0) sm_red[wid][q] = v;
    }
    __syncthreads();

    for (int q = wid; q < Q5; q += nwarps) {
        T off_q = (lane < nwarps) ? sm_red[lane][q] : T(0);
        off_q = warp_reduce_sum(off_q);
        if (lane == 0) {
            y_out[bj * Q5 + q] = single_scale[q] * (u_in[bj * Q5 + q] + off_q);
        }
    }
}

// ============================================================================
// Kernel 5b: Compacted Sparse Active-chi CSR Builders & Matvecs for L and L^T
// ============================================================================
template <typename T>
__global__ void build_active_chi_fwd_kernel(
    const T* __restrict__ centres,       // (B, N, 3)
    const T* __restrict__ radii,         // (N,)
    const T* __restrict__ dirs,          // (P, 3)
    const int64_t* __restrict__ nbr_idx, // (N, K)
    const uint8_t* __restrict__ nbr_val, // (N, K)
    uint32_t* __restrict__ act_pk,       // (act_cap,) packed (p << 16) | k
    T* __restrict__ act_chi,             // (act_cap,)
    int32_t* __restrict__ act_off,       // (B * N,)
    int32_t* __restrict__ act_cnt,       // (B * N,)
    int32_t* __restrict__ act_meta,      // (2,) [0]=cursor, [1]=overflow
    int B, int N, int P, int K, int act_cap, T eta) {
    constexpr int MAX_K = 48;
    constexpr int MAX_ACT_SM = 640;
    __shared__ T sm_c[MAX_K][3];
    __shared__ T sm_invR[MAX_K];
    __shared__ uint32_t sm_pk[MAX_ACT_SM];
    __shared__ T sm_chi[MAX_ACT_SM];
    __shared__ int32_t sm_n_act;
    __shared__ int32_t sm_base;

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    if (tid == 0) {
        sm_n_act = 0;
        sm_base = -1;
    }
    if (tid < K) {
        if (nbr_val[i * K + tid]) {
            int j = (int)nbr_idx[i * K + tid];
            int bj = b * N + j;
            sm_c[tid][0] = centres[bj * 3 + 0];
            sm_c[tid][1] = centres[bj * 3 + 1];
            sm_c[tid][2] = centres[bj * 3 + 2];
            sm_invR[tid] = T(1) / radii[j];
        } else {
            sm_invR[tid] = T(0);
        }
    }
    __syncthreads();

    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];
    T inv_eta = T(1) / eta;
    T upper_cut2 = (T(1) + T(0.5) * eta) * (T(1) + T(0.5) * eta);

    // The first warp evaluates consecutive (p,k) entries and compacts each
    // 32-entry tile with a ballot. Tile order and lane rank preserve the exact
    // lexicographic order of the former scalar enumeration.
    if (tid < 32) {
        int lane = tid;
        int count = 0;
        int total = P * K;
        for (int first = 0; first < total; first += 32) {
            int e = first + lane;
            int p = (e < total) ? (e / K) : 0;
            int k = (e < total) ? (e - p * K) : 0;
            T chi_k = T(0);
            bool active = false;
            if (e < total) {
                T invRj = sm_invR[k];
                if (invRj != T(0)) {
                    T px = cix + Ri * dirs[p * 3 + 0];
                    T py = ciy + Ri * dirs[p * 3 + 1];
                    T pz = ciz + Ri * dirs[p * 3 + 2];
                    T vx = (px - sm_c[k][0]) * invRj;
                    T vy = (py - sm_c[k][1]) * invRj;
                    T vz = (pz - sm_c[k][2]) * invRj;
                    T r2 = vx * vx + vy * vy + vz * vz;
                    if (r2 < upper_cut2) {
                        T ratio = d_sqrt(r2);
                        T comp_k, q_k;
                        int is_one, is_int;
                        eval_switch_chi(
                            ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                        active = chi_k != T(0);
                    }
                }
            }
            unsigned mask = __ballot_sync(0xffffffffu, active);
            unsigned lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
            int rank = __popc(mask & lower);
            int position = count + rank;
            if (active && position < MAX_ACT_SM) {
                sm_pk[position] = ((uint32_t)p << 16) | (uint32_t)k;
                sm_chi[position] = chi_k;
            }
            count += __popc(mask);
        }
        if (lane == 0) sm_n_act = count;
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = sm_n_act;
        if (cnt > MAX_ACT_SM) {
            atomicOr(&act_meta[1], 1);
            act_off[bi] = 0;
            act_cnt[bi] = 0;
        } else {
            int base = (cnt > 0) ? atomicAdd(&act_meta[0], cnt) : 0;
            if (base + cnt > act_cap) {
                atomicOr(&act_meta[1], 1);
                act_off[bi] = 0;
                act_cnt[bi] = 0;
            } else {
                sm_base = base;
                act_off[bi] = base;
                act_cnt[bi] = cnt;
            }
        }
    }
    __syncthreads();

    int base = sm_base;
    if (base >= 0) {
        int cnt = sm_n_act;
        for (int e = tid; e < cnt; e += blockDim.x) {
            act_pk[base + e] = sm_pk[e];
            act_chi[base + e] = sm_chi[e];
        }
    }
}

// One list per (sphere, point), shared only by bit-identical copies.
// Each thread visits neighbours in order. The e-th active neighbour of
// point p goes at (row*K + e)*P + p, so a warp reads consecutive slots.
// The host reserves the worst-case N*K*P entries before choosing this path.
template <bool TRANSPOSE>
__global__ void build_point_chi_kernel(
    const float* centres, const float* radii, const float* dirs,
    const int64_t* neighbours, const uint8_t* valid, uint32_t* slots,
    float* chi, int32_t* counts, const int32_t* meta, int P, int K, float eta) {
    if constexpr (TRANSPOSE) {
        // Sparse L^T has a different reduction tree. Use point lists only
        // if the original table would have used its dense fallback.
        if (!meta[1]) return;
    }
    int row = blockIdx.x;
    int p = threadIdx.x;
    int count = 0;
    if (p < P) {
        float inv_eta = 1.0f / eta;
        float upper = 1.0f + 0.5f * eta;
        for (int k = 0; k < K; ++k) {
            if (!valid[row * K + k]) continue;
            int other = (int)neighbours[row * K + k];
            int i = TRANSPOSE ? other : row;
            int j = TRANSPOSE ? row : other;
            float Ri = radii[i], invRj = 1.0f / radii[j];
            float vx = (centres[3 * i] + Ri * dirs[3 * p] - centres[3 * j]) * invRj;
            float vy = (centres[3 * i + 1] + Ri * dirs[3 * p + 1] - centres[3 * j + 1]) * invRj;
            float vz = (centres[3 * i + 2] + Ri * dirs[3 * p + 2] - centres[3 * j + 2]) * invRj;
            float r2 = vx * vx + vy * vy + vz * vz;
            if (r2 >= upper * upper) continue;
            float val, comp, q;
            int one, interior;
            eval_switch_chi(d_sqrt(r2), eta, inv_eta, val, comp, one, interior, q);
            if (val == 0.0f) continue;
            int dst = (row * K + count++) * P + p;
            slots[dst] = TRANSPOSE ? ((uint32_t)i << 16) | (uint32_t)p
                                   : ((uint32_t)p << 16) | (uint32_t)k;
            chi[dst] = val;
        }
        // A valid packed entry always has p < 194; all ones terminates a list.
        if (count < K) slots[(row * K + count) * P + p] = 0xffffffffu;
    }
    if constexpr (!TRANSPOSE) {
        int any = __syncthreads_or(count > 0);
        if (p == 0) counts[row] = any;
    }
}

template <typename T, bool POINT_TABLE = false>
__global__ void apply_L_sparse_l5_kernel(
    const T* __restrict__ centres,        // (B, N, 3)
    const T* __restrict__ radii,          // (N,)
    const T* __restrict__ dirs,           // (P, 3)
    const T* __restrict__ weights,        // (P,)
    const T* __restrict__ design,         // (P, 36)
    const T* __restrict__ single_scale,   // (36,)
    const int64_t* __restrict__ nbr_idx,  // (N, K)
    const uint8_t* __restrict__ nbr_val,  // (N, K)
    const T* __restrict__ inv_norm,       // (B, N, P)
    const uint32_t* __restrict__ act_pk,  // (act_cap,)
    const T* __restrict__ act_chi,        // (act_cap,)
    const int32_t* __restrict__ act_off,  // (B * N,)
    const int32_t* __restrict__ act_cnt,  // (B * N,)
    const int32_t* __restrict__ act_meta, // (2,)
    const T* __restrict__ x_in,           // (B, N, 36)
    T* __restrict__ y_out,                // (B, N, 36)
    int B, int N, int P, int K, T eta) {
    constexpr int MAX_K = 48;
    __shared__ T sm_c[MAX_K][3];
    __shared__ T sm_invR[MAX_K];
    __shared__ T sm_sx[MAX_K][Q5];
    __shared__ T sm_vp[592];

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    int overflow = POINT_TABLE ? 0 : act_meta[1];
    int cnt = overflow ? 1 : act_cnt[POINT_TABLE ? i : bi];
    if (cnt == 0) {
        if (tid < Q5) y_out[bi * Q5 + tid] = single_scale[tid] * x_in[bi * Q5 + tid];
        return;
    }

    if (tid < K) {
        if (nbr_val[i * K + tid]) {
            int j = (int)nbr_idx[i * K + tid];
            int bj = b * N + j;
            sm_c[tid][0] = centres[bj * 3 + 0];
            sm_c[tid][1] = centres[bj * 3 + 1];
            sm_c[tid][2] = centres[bj * 3 + 2];
            sm_invR[tid] = T(1) / radii[j];
        } else {
            sm_invR[tid] = T(0);
        }
    }
    int total_x = K * Q5;
    for (int idx = tid; idx < total_x; idx += blockDim.x) {
        int kk = idx / Q5;
        int q = idx - kk * Q5;
        if (nbr_val[i * K + kk]) {
            int j = (int)nbr_idx[i * K + kk];
            int bj = b * N + j;
            sm_sx[kk][q] = x_in[bj * Q5 + q] * single_scale[q];
        } else {
            sm_sx[kk][q] = T(0);
        }
    }
    for (int p = tid; p < P; p += blockDim.x) sm_vp[p] = T(0);
    __syncthreads();

    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];

    if (!overflow) {
        for (int p = tid; p < P; p += blockDim.x) {
            T value = T(0);
            // Copies use a direct point list. Other geometries find the
            // first matching (p,k) in the original sorted sparse row.
            int off = POINT_TABLE ? i * K * P + p : act_off[bi];
            int stride = POINT_TABLE ? P : 1;
            int lo = 0;
            if constexpr (!POINT_TABLE) {
                uint32_t target = (uint32_t)p << 16;
                int hi = cnt;
                while (lo < hi) {
                    int mid = lo + ((hi - lo) >> 1);
                    if (act_pk[off + mid] < target) lo = mid + 1;
                    else hi = mid;
                }
            }
            int end = POINT_TABLE ? K : cnt;
            for (int e = lo; e < end; ++e) {
                int pos = off + e * stride;
                uint32_t pk = act_pk[pos];
                if ((int)(pk >> 16) != p) break;
                int k = (int)(pk & 0xFFFFu);
                T invRj = sm_invR[k];
                T vx = (cix + Ri * dirs[p * 3 + 0] - sm_c[k][0]) * invRj;
                T vy = (ciy + Ri * dirs[p * 3 + 1] - sm_c[k][1]) * invRj;
                T vz = (ciz + Ri * dirs[p * 3 + 2] - sm_c[k][2]) * invRj;
                value = d_fma(act_chi[pos], eval_reg_l5_dot(vx, vy, vz, sm_sx[k]), value);
            }
            sm_vp[p] = value;
        }
    } else {
        T inv_eta = T(1) / eta;
        T upper_cut2 = (T(1) + T(0.5) * eta) * (T(1) + T(0.5) * eta);
        for (int p = tid; p < P; p += blockDim.x) {
            T px = cix + Ri * dirs[p * 3 + 0];
            T py = ciy + Ri * dirs[p * 3 + 1];
            T pz = ciz + Ri * dirs[p * 3 + 2];
            T vp = T(0);
            for (int k = 0; k < K; ++k) {
                T invRj = sm_invR[k];
                if (invRj == T(0)) continue;
                T vx = (px - sm_c[k][0]) * invRj;
                T vy = (py - sm_c[k][1]) * invRj;
                T vz = (pz - sm_c[k][2]) * invRj;
                T r2 = vx * vx + vy * vy + vz * vz;
                if (r2 >= upper_cut2) continue;
                T ratio = d_sqrt(r2);
                T chi_k, comp_k, q_k;
                int is_one, is_int;
                eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                if (chi_k == T(0)) continue;
                vp = d_fma(chi_k, eval_reg_l5_dot(vx, vy, vz, sm_sx[k]), vp);
            }
            sm_vp[p] = vp;
        }
    }
    __syncthreads();

    for (int p = tid; p < P; p += blockDim.x) {
        sm_vp[p] *= -(weights[p] * inv_norm[bi * P + p]);
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    for (int q = wid; q < Q5; q += nwarps) {
        T off_q = T(0);
        for (int p = lane; p < P; p += 32) {
            off_q = d_fma(design[p * Q5 + q], sm_vp[p], off_q);
        }
        off_q = warp_reduce_sum(off_q);
        if (lane == 0) {
            y_out[bi * Q5 + q] = single_scale[q] * x_in[bi * Q5 + q] + off_q;
        }
    }
}

template <typename T>
__global__ void build_active_chi_rev_kernel(
    const T* __restrict__ centres,       // (B, N, 3)
    const T* __restrict__ radii,         // (N,)
    const T* __restrict__ dirs,          // (P, 3)
    const int64_t* __restrict__ rev_idx, // (N, Kr)
    const uint8_t* __restrict__ rev_val, // (N, Kr)
    uint32_t* __restrict__ act_ip,       // (act_cap,) packed (i << 16) | p
    T* __restrict__ act_chi,             // (act_cap,)
    int32_t* __restrict__ act_off,       // (B * N,)
    int32_t* __restrict__ act_cnt,       // (B * N,)
    int32_t* __restrict__ act_meta,      // (2,) [0]=cursor, [1]=overflow
    int B, int N, int P, int Kr, int act_cap, T eta) {
    constexpr int MAX_ACT_SM = 640;
    __shared__ uint32_t sm_ip[MAX_ACT_SM];
    __shared__ T sm_chi[MAX_ACT_SM];
    __shared__ int32_t sm_n_act;
    __shared__ int32_t sm_base;

    int bj = blockIdx.x;
    int b = bj / N;
    int j = bj - b * N;
    int tid = threadIdx.x;

    if (tid == 0) {
        sm_n_act = 0;
        sm_base = -1;
    }
    __syncthreads();

    T cjx = centres[bj * 3 + 0];
    T cjy = centres[bj * 3 + 1];
    T cjz = centres[bj * 3 + 2];
    T invRj = T(1) / radii[j];
    T inv_eta = T(1) / eta;
    T upper_cut2 = (T(1) + T(0.5) * eta) * (T(1) + T(0.5) * eta);

    // rev_idx is sorted by atom index. The first warp compacts consecutive
    // (reverse-neighbour,p) entries, preserving the same deterministic order.
    if (tid < 32) {
        int lane = tid;
        int count = 0;
        int total = Kr * P;
        for (int first = 0; first < total; first += 32) {
            int e = first + lane;
            int m = (e < total) ? (e / P) : 0;
            int p = (e < total) ? (e - m * P) : 0;
            int i = 0;
            T chi_k = T(0);
            bool active = false;
            if (e < total && rev_val[j * Kr + m]) {
                i = (int)rev_idx[j * Kr + m];
                int bi = b * N + i;
                T Ri = radii[i];
                T vx = (centres[bi * 3 + 0] + Ri * dirs[p * 3 + 0] - cjx) * invRj;
                T vy = (centres[bi * 3 + 1] + Ri * dirs[p * 3 + 1] - cjy) * invRj;
                T vz = (centres[bi * 3 + 2] + Ri * dirs[p * 3 + 2] - cjz) * invRj;
                T r2 = vx * vx + vy * vy + vz * vz;
                if (r2 < upper_cut2) {
                    T ratio = d_sqrt(r2);
                    T comp_k, q_k;
                    int is_one, is_int;
                    eval_switch_chi(
                        ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                    active = chi_k != T(0);
                }
            }
            unsigned mask = __ballot_sync(0xffffffffu, active);
            unsigned lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
            int rank = __popc(mask & lower);
            int position = count + rank;
            if (active && position < MAX_ACT_SM) {
                sm_ip[position] = ((uint32_t)i << 16) | (uint32_t)p;
                sm_chi[position] = chi_k;
            }
            count += __popc(mask);
        }
        if (lane == 0) sm_n_act = count;
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = sm_n_act;
        if (cnt > MAX_ACT_SM) {
            atomicOr(&act_meta[1], 1);
            act_off[bj] = 0;
            act_cnt[bj] = 0;
        } else {
            int base = (cnt > 0) ? atomicAdd(&act_meta[0], cnt) : 0;
            if (base + cnt > act_cap) {
                atomicOr(&act_meta[1], 1);
                act_off[bj] = 0;
                act_cnt[bj] = 0;
            } else {
                sm_base = base;
                act_off[bj] = base;
                act_cnt[bj] = cnt;
            }
        }
    }
    __syncthreads();

    int base = sm_base;
    if (base >= 0) {
        int cnt = sm_n_act;
        for (int e = tid; e < cnt; e += blockDim.x) {
            act_ip[base + e] = sm_ip[e];
            act_chi[base + e] = sm_chi[e];
        }
    }
}

template <typename T, bool POINT_TABLE = false>
__global__ void apply_LT_sparse_l5_kernel(
    const T* __restrict__ centres,        // (B, N, 3)
    const T* __restrict__ radii,          // (N,)
    const T* __restrict__ dirs,           // (P, 3)
    const T* __restrict__ single_scale,   // (36,)
    const int64_t* __restrict__ rev_idx,  // (N, Kr)
    const uint8_t* __restrict__ rev_val,  // (N, Kr)
    const uint32_t* __restrict__ act_ip,  // (act_cap,)
    const T* __restrict__ act_chi,        // (act_cap,)
    const int32_t* __restrict__ act_off,  // (B * N,)
    const int32_t* __restrict__ act_cnt,  // (B * N,)
    const int32_t* __restrict__ act_meta, // (2,)
    const T* __restrict__ u_in,           // (B, N, 36)
    const T* __restrict__ u_grid,         // (B, N, P)
    T* __restrict__ y_out,                // (B, N, 36)
    int B, int N, int P, int Kr, T eta) {
    __shared__ T sm_red[8][Q5];
    int bj = blockIdx.x;
    int b = bj / N;
    int j = bj - b * N;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;

    int overflow = act_meta[1];
    int cnt = overflow ? 1 : act_cnt[POINT_TABLE ? j : bj];
    if (cnt == 0) {
        if (tid < Q5) y_out[bj * Q5 + tid] = single_scale[tid] * u_in[bj * Q5 + tid];
        return;
    }

    T cjx = centres[bj * 3 + 0];
    T cjy = centres[bj * 3 + 1];
    T cjz = centres[bj * 3 + 2];
    T invRj = T(1) / radii[j];

    T acc[Q5];
#pragma unroll
    for (int q = 0; q < Q5; ++q) acc[q] = T(0);

    if (!overflow || POINT_TABLE) {
        // The dense fallback assigns one p to each lane for P=194.
        // Compact only along m, not across p, to keep its reduction tree.
        bool per_point = overflow && POINT_TABLE;
        int off = per_point ? j * Kr * P : act_off[POINT_TABLE ? j : bj];
        int end = per_point ? (tid < P ? Kr * P : 0) : cnt;
        int stride = per_point ? P : (int)blockDim.x;
        for (int e = tid; e < end; e += stride) {
            uint32_t ip = act_ip[off + e];
            if (per_point && ip == 0xffffffffu) break;
            int i = (int)(ip >> 16);
            int p = (int)(ip & 0xFFFFu);
            T chi_k = act_chi[off + e];
            int bi = b * N + i;
            T wt = -(u_grid[bi * P + p] * chi_k);
            T Ri = radii[i];
            T vx = (centres[bi * 3 + 0] + Ri * dirs[p * 3 + 0] - cjx) * invRj;
            T vy = (centres[bi * 3 + 1] + Ri * dirs[p * 3 + 1] - cjy) * invRj;
            T vz = (centres[bi * 3 + 2] + Ri * dirs[p * 3 + 2] - cjz) * invRj;
            accum_reg_l5(vx, vy, vz, wt, acc);
        }
    } else {
        T inv_eta = T(1) / eta;
        T upper_cut2 = (T(1) + T(0.5) * eta) * (T(1) + T(0.5) * eta);
        for (int m = 0; m < Kr; ++m) {
            if (!rev_val[j * Kr + m]) continue;
            int i = (int)rev_idx[j * Kr + m];
            int bi = b * N + i;
            T cix = centres[bi * 3 + 0];
            T ciy = centres[bi * 3 + 1];
            T ciz = centres[bi * 3 + 2];
            T Ri = radii[i];
            const T* ug_row = u_grid + bi * P;
            for (int p = tid; p < P; p += blockDim.x) {
                T vx = (cix + Ri * dirs[p * 3 + 0] - cjx) * invRj;
                T vy = (ciy + Ri * dirs[p * 3 + 1] - cjy) * invRj;
                T vz = (ciz + Ri * dirs[p * 3 + 2] - cjz) * invRj;
                T r2 = vx * vx + vy * vy + vz * vz;
                if (r2 >= upper_cut2) continue;
                T ratio = d_sqrt(r2);
                T chi_k, comp_k, q_k;
                int is_one, is_int;
                eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                if (chi_k == T(0)) continue;
                T wt = -(ug_row[p] * chi_k);
                accum_reg_l5(vx, vy, vz, wt, acc);
            }
        }
    }

    for (int q = 0; q < Q5; ++q) {
        T v = warp_reduce_sum(acc[q]);
        if (lane == 0) sm_red[wid][q] = v;
    }
    __syncthreads();

    for (int q = wid; q < Q5; q += nwarps) {
        T off_q = (lane < nwarps) ? sm_red[lane][q] : T(0);
        off_q = warp_reduce_sum(off_q);
        if (lane == 0) {
            y_out[bj * Q5 + q] = single_scale[q] * (u_in[bj * Q5 + q] + off_q);
        }
    }
}

// ============================================================================
// Kernel 6: Fast In-SMEM 36x36 LU Solve Preconditioner (Forward & Transpose)
// ============================================================================
// Grid: (B * N), Block: 64 threads (2 warps).
template <typename T, bool TRANS>
__global__ void precond_lu36_kernel(
    const T* __restrict__ lu_f,    // (B, N, 36, 36)
    const int32_t* __restrict__ lu_p, // (B, N, 36)
    const T* __restrict__ rhs,     // (B, N, 36)
    T* __restrict__ out,           // (B, N, 36)
    int BN) {
    __shared__ T sm_x[Q5];
    int bi = blockIdx.x;
    if (bi >= BN) return;
    int tid = threadIdx.x;
    const T* A = lu_f + (size_t)bi * Q5 * Q5;
    const int32_t* piv = lu_p + bi * Q5;

    if (tid < Q5) sm_x[tid] = rhs[bi * Q5 + tid];
    __syncthreads();

    if constexpr (!TRANS) {
        // Apply row permutations P b
        if (tid == 0) {
            for (int k = 0; k < Q5; ++k) {
                int p = piv[k];
                if (p != k) {
                    T tmp = sm_x[k];
                    sm_x[k] = sm_x[p];
                    sm_x[p] = tmp;
                }
            }
        }
        __syncthreads();
        // Forward substitution L y = P b (unit diagonal)
        for (int k = 0; k < Q5 - 1; ++k) {
            T xk = sm_x[k];
            if (tid > k && tid < Q5) {
                sm_x[tid] = d_fma(-A[tid * Q5 + k], xk, sm_x[tid]);
            }
            __syncthreads();
        }
        // Back substitution U x = y
        for (int k = Q5 - 1; k >= 0; --k) {
            if (tid == 0) {
                T diag = A[k * Q5 + k];
                sm_x[k] = (diag != T(0)) ? (sm_x[k] / diag) : T(0);
            }
            __syncthreads();
            T xk = sm_x[k];
            if (tid < k) {
                sm_x[tid] = d_fma(-A[tid * Q5 + k], xk, sm_x[tid]);
            }
            __syncthreads();
        }
    } else {
        // Solve (P^T L U)^T x = rhs  =>  U^T L^T P x = rhs
        // 1. Forward solve U^T y = rhs
        for (int k = 0; k < Q5; ++k) {
            if (tid == 0) {
                T diag = A[k * Q5 + k];
                sm_x[k] = (diag != T(0)) ? (sm_x[k] / diag) : T(0);
            }
            __syncthreads();
            T xk = sm_x[k];
            if (tid > k && tid < Q5) {
                // U^T[tid, k] = U[k, tid] = A[k * 36 + tid]
                sm_x[tid] = d_fma(-A[k * Q5 + tid], xk, sm_x[tid]);
            }
            __syncthreads();
        }
        // 2. Back solve L^T z = y (unit diagonal)
        for (int k = Q5 - 1; k > 0; --k) {
            T xk = sm_x[k];
            if (tid < k) {
                // L^T[tid, k] = L[k, tid] = A[k * 36 + tid]
                sm_x[tid] = d_fma(-A[k * Q5 + tid], xk, sm_x[tid]);
            }
            __syncthreads();
        }
        // 3. Apply P^T (reverse swaps)
        if (tid == 0) {
            for (int k = Q5 - 1; k >= 0; --k) {
                int p = piv[k];
                if (p != k) {
                    T tmp = sm_x[k];
                    sm_x[k] = sm_x[p];
                    sm_x[p] = tmp;
                }
            }
        }
        __syncthreads();
    }

    if (tid < Q5) out[bi * Q5 + tid] = sm_x[tid];
}

template <typename T>
__global__ void precond_diag_kernel(
    const T* __restrict__ single_scale, // (36,)
    const T* __restrict__ rhs,          // (B, N, 36)
    T* __restrict__ out,                // (B, N, 36)
    int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int q = idx % Q5;
        out[idx] = rhs[idx] / single_scale[q];
    }
}

// ============================================================================
// Kernel 7: Fused GPU-Resident CGS2 GMRES Vector Primitives
// ============================================================================
// V has shape (max_k, B, D) where V[k] is at V + k * B * D.

// Each coefficient is a complete FP64 dot product by one warp. Splitting
// *columns* across blocks never splits a dot or changes its reduction tree.
template <typename T>
__device__ __forceinline__ double arnoldi_dot(
    const T* vk, const T* wb, int D, int lane) {
    double sum = 0.0;
#pragma unroll 8
    for (int d = lane; d < D; d += 32) {
        sum = fma((double)vk[d], (double)wb[d], sum);
    }
    return warp_reduce_sum(sum);
}

template <typename T>
__global__ void arnoldi_dots_kernel(
    const T* __restrict__ V, const T* __restrict__ w, double* __restrict__ h,
    int B, int D, int restart) {
    int b = blockIdx.x;
    int k = blockIdx.y;
    int lane = threadIdx.x;
    const T* vk = V + ((size_t)k * B + b) * D;
    double dot = arnoldi_dot(vk, w + (size_t)b * D, D, lane);
    if (lane == 0) h[b * restart + k] = dot;
}

template <typename T>
__device__ __forceinline__ T arnoldi_project(
    T value, const T* V, const double* h, int nc, size_t stride) {
#pragma unroll 4
    for (int k = 0; k < nc; ++k) {
        value = d_fma(-(T)h[k], V[k * stride], value);
    }
    return value;
}

template <typename T>
__global__ void arnoldi_project_kernel(
    const T* __restrict__ V, T* __restrict__ w, const double* __restrict__ h,
    int B, int D, int nc, int restart) {
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    size_t idx = (size_t)b * D + d;
    w[idx] = arnoldi_project(w[idx], V + idx, h + b * restart, nc, (size_t)B * D);
}

// The fused path keeps both CGS passes inside one block. For larger systems
// the inputs already contain the projected w and the two coefficient columns.
// Both paths use the same 512-thread norm reduction, Givens and stopping test.
template <typename T, bool PROJECTED = false>
__global__ void arnoldi_cgs2_givens_step_kernel(
    T* __restrict__ V,                     // (max_k, B, D)
    T* __restrict__ w,                     // (B, D)
    const double* __restrict__ d_rhs_norm, // (B,)
    double* __restrict__ d_R,              // (B, restart+1, restart)
    double* __restrict__ d_cs,             // (B, restart)
    double* __restrict__ d_sn,             // (B, restart)
    double* __restrict__ d_g,              // (B, restart+1)
    int32_t* __restrict__ d_conv,          // (2,) abort flag and converged member count
    int B, int D, int j, int restart, double tol,
    const double* column1 = nullptr, const double* column2 = nullptr) {
    __shared__ double sm_buf[16];
    __shared__ double sm_h1[64];
    __shared__ double sm_h2[64];
    __shared__ double sm_norm;
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    int nc = j + 1;
    T* wb = w + (size_t)b * D;

    double n2 = 0.0;
    if constexpr (PROJECTED) {
        if (tid < nc) {
            sm_h1[tid] = column1[b * restart + tid];
            sm_h2[tid] = column2[b * restart + tid];
        }
        for (int d = tid; d < D; d += blockDim.x) {
            n2 = fma((double)wb[d], (double)wb[d], n2);
        }
    } else {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            double* h = pass == 0 ? sm_h1 : sm_h2;
            for (int k = wid; k < nc; k += nwarps) {
                const T* vk = V + ((size_t)k * B + b) * D;
                double dot = arnoldi_dot(vk, wb, D, lane);
                if (lane == 0) h[k] = dot;
            }
            __syncthreads();
            for (int d = tid; d < D; d += blockDim.x) {
                const T* vd = V + (size_t)b * D + d;
                T val = arnoldi_project(wb[d], vd, h, nc, (size_t)B * D);
                wb[d] = val;
                if (pass == 1) n2 = fma((double)val, (double)val, n2);
            }
            if (pass == 0) __syncthreads();
        }
    }
    // block_reduce_sum also synchronizes the coefficient loads before use.
    double sum_n2 = block_reduce_sum<double>(n2, sm_buf);
    if (tid == 0) {
        double wn = sqrt(sum_n2);
        sm_norm = wn;

        // Fused in-block Givens rotation update for batch member b!
        int R_stride = restart + 1;
        double* Rb = d_R + (size_t)b * R_stride * restart;
        double* csb = d_cs + b * restart;
        double* snb = d_sn + b * restart;
        double* gb = d_g + b * R_stride;
        for (int r = 0; r < nc; ++r) {
            Rb[r * restart + j] = sm_h1[r] + sm_h2[r];
        }
        Rb[nc * restart + j] = wn;
        for (int k = 0; k < j; ++k) {
            double c_k = csb[k];
            double s_k = snb[k];
            double a0 = Rb[k * restart + j];
            double a1 = Rb[(k + 1) * restart + j];
            Rb[k * restart + j] = c_k * a0 + s_k * a1;
            Rb[(k + 1) * restart + j] = -s_k * a0 + c_k * a1;
        }
        double h0 = Rb[j * restart + j];
        double h1 = Rb[(j + 1) * restart + j];
        double denom = hypot(h0, h1);
        double c_j = (denom > 0.0) ? (h0 / denom) : 1.0;
        double s_j = (denom > 0.0) ? (h1 / denom) : 0.0;
        csb[j] = c_j;
        snb[j] = s_j;
        Rb[j * restart + j] = c_j * h0 + s_j * h1;
        Rb[(j + 1) * restart + j] = 0.0;
        double g0 = gb[j];
        gb[j] = c_j * g0;
        gb[j + 1] = -s_j * g0;

        double rn = fmax(d_rhs_norm[b], 1.0e-30);
        double rel = fabs(gb[j + 1]) / rn;
        if (!isfinite(rel) || !isfinite(d_rhs_norm[b])) {
            atomicOr(d_conv, 2); // NaN abort bit
        } else if (rel <= tol) {
            atomicAdd(d_conv + 1, 1); // count converged batch members
        }
    }
    __syncthreads();

    double wn = sm_norm;
    T inv_wn = (wn > 1.0e-30) ? (T)(1.0 / wn) : T(0);
    T* v_next = V + ((size_t)nc * B + b) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        v_next[d] = wb[d] * inv_wn;
    }
}

// Compute batched norms ||vec[b]|| (1 block per b)
template <typename T>
__global__ void batched_norm_kernel(
    const T* __restrict__ vec, double* __restrict__ norms, int B, int D) {
    __shared__ double sm_buf[8];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const T* vb = vec + (size_t)b * D;
    double n2 = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        double v = (double)vb[d];
        n2 = fma(v, v, n2);
    }
    double s = block_reduce_sum<double>(n2, sm_buf);
    if (tid == 0) norms[b] = sqrt(s);
}

// Initialize V[0, b] = r0[b] / norm[b] and write norm[b]
template <typename T>
__global__ void init_v0_kernel(
    const T* __restrict__ r0, T* __restrict__ V0, double* __restrict__ norms, int B, int D) {
    __shared__ double sm_buf[8];
    __shared__ double sm_norm;
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const T* rb = r0 + (size_t)b * D;
    double n2 = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        double v = (double)rb[d];
        n2 = fma(v, v, n2);
    }
    double s = block_reduce_sum<double>(n2, sm_buf);
    if (tid == 0) {
        double wn = sqrt(s);
        sm_norm = wn;
        norms[b] = wn;
    }
    __syncthreads();
    double wn = sm_norm;
    T inv_wn = (wn > 1.0e-30) ? (T)(1.0 / wn) : T(0);
    T* v0b = V0 + (size_t)b * D;
    for (int d = tid; d < D; d += blockDim.x) {
        v0b[d] = rb[d] * inv_wn;
    }
}

// Combine: out[b, d] = sum_{k=0}^{m-1} y_sol[b, k] * V[k, b, d]
template <typename T>
__global__ void gmres_combine_kernel(
    const T* __restrict__ V,
    const double* __restrict__ y_sol, // (B, m)
    T* __restrict__ out,              // (B, D)
    int B, int D, int m) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= D) return;
    T acc = T(0);
    for (int k = 0; k < m; ++k) {
        T yk = (T)y_sol[b * m + k];
        acc = d_fma(yk, V[((size_t)k * B + b) * D + d], acc);
    }
    out[(size_t)b * D + d] = acc;
}

template <typename T>
__global__ void vec_axpby_kernel(
    T a, const T* __restrict__ x, T b_coef, const T* __restrict__ y, T* __restrict__ out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) out[idx] = a * x[idx] + b_coef * y[idx];
}

template <typename T>
__global__ void vec_add_inplace_kernel(T* __restrict__ dst, const T* __restrict__ src, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] += src[idx];
}

template <typename T>
__global__ void vec_scale_kernel(T a, const T* __restrict__ x, T* __restrict__ out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) out[idx] = a * x[idx];
}

// ============================================================================
// Kernel 7b: GPU-Resident GMRES Init, Givens, Back-Sub & Residual Certification
// ============================================================================
// Eliminates ~20 WSL2 host syncs per E+F step and all H2D/D2H Hessenberg copies!

// Cold-start init: x_out = 0, d_rhs_norm[b] = ||rhs||, V[0] = rhs / ||rhs||, d_g[b, 0] = ||rhs||
template <typename T>
__global__ void gmres_init_v0_cold_kernel(
    const T* __restrict__ rhs,
    T* __restrict__ x_out,
    T* __restrict__ V0,
    double* __restrict__ d_rhs_norm,
    double* __restrict__ d_g,
    int B, int D, int R_stride) {
    __shared__ double sm_buf[8];
    __shared__ double sm_norm;
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const T* rb = rhs + (size_t)b * D;
    T* xb = x_out + (size_t)b * D;
    double n2 = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        double v = (double)rb[d];
        n2 = fma(v, v, n2);
        xb[d] = T(0);
    }
    double s = block_reduce_sum<double>(n2, sm_buf);
    if (tid == 0) {
        double rn = sqrt(s);
        sm_norm = rn;
        d_rhs_norm[b] = rn;
        d_g[b * R_stride] = rn;
    }
    for (int r = tid + 1; r < R_stride; r += blockDim.x) {
        d_g[b * R_stride + r] = 0.0;
    }
    __syncthreads();
    double rn = sm_norm;
    T inv_rn = (rn > 1.0e-30) ? (T)(1.0 / rn) : T(0);
    T* v0b = V0 + (size_t)b * D;
    for (int d = tid; d < D; d += blockDim.x) {
        v0b[d] = rb[d] * inv_rn;
    }
}

// Warm-start (cycle==0) or restart (cycle>0) init given w_buf = A @ x_out.
// On cycle==0 with warm start: per-member fail-safe! If ||rhs - A x0|| >= ||rhs||,
// resets x_out[b] = 0 and falls back to cold start for that member automatically!
template <typename T>
__global__ void gmres_init_v0_warm_kernel(
    const T* __restrict__ rhs,
    const T* __restrict__ Ax,
    T* __restrict__ x_out,
    T* __restrict__ V0,
    double* __restrict__ d_rhs_norm,
    double* __restrict__ d_g,
    int B, int D, int R_stride, int check_fallback) {
    __shared__ double sm_buf[24];
    __shared__ double sm_beta;
    __shared__ int sm_use_zero;
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const T* rb = rhs + (size_t)b * D;
    const T* axb = Ax + (size_t)b * D;
    T* xb = x_out + (size_t)b * D;

    double r2 = 0.0;
    double b2 = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        double rv = (double)rb[d];
        double diff = rv - (double)axb[d];
        r2 = fma(diff, diff, r2);
        if (check_fallback) b2 = fma(rv, rv, b2);
    }
    double sr = 0.0, sb = 0.0, s2 = 0.0;
    block_reduce_sum3<double>(r2, b2, 0.0, sm_buf, sr, sb, s2);
    if (tid == 0) {
        double rn_res = sqrt(sr);
        int uz = 0;
        if (check_fallback) {
            double rhs_n = sqrt(sb);
            d_rhs_norm[b] = rhs_n;
            if (!(rn_res < rhs_n)) {
                uz = 1;
                rn_res = rhs_n;
            }
        }
        sm_use_zero = uz;
        sm_beta = rn_res;
        d_g[b * R_stride] = rn_res;
    }
    for (int r = tid + 1; r < R_stride; r += blockDim.x) {
        d_g[b * R_stride + r] = 0.0;
    }
    __syncthreads();

    int uz = sm_use_zero;
    double beta = sm_beta;
    T inv_beta = (beta > 1.0e-30) ? (T)(1.0 / beta) : T(0);
    T* v0b = V0 + (size_t)b * D;
    if (uz) {
        for (int d = tid; d < D; d += blockDim.x) {
            xb[d] = T(0);
            v0b[d] = rb[d] * inv_beta;
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            v0b[d] = (rb[d] - axb[d]) * inv_beta;
        }
    }
}

// 1-warp GPU upper-triangular back-substitution R[b, :m, :m] y = g[b, :m] (~1.5 us!)
__global__ void gmres_backsub_kernel(
    const double* __restrict__ d_R,
    const double* __restrict__ d_g,
    double* __restrict__ d_y_sol,
    int B, int m_done, int restart) {
    int tid = threadIdx.x;
    int R_stride = restart + 1;
    for (int b = tid; b < B; b += 32) {
        const double* Rb = d_R + (size_t)b * R_stride * restart;
        const double* gb = d_g + b * R_stride;
        double* yb = d_y_sol + b * m_done;
        for (int r = m_done - 1; r >= 0; --r) {
            double sum = gb[r];
            for (int c = r + 1; c < m_done; ++c) {
                sum -= Rb[r * restart + c] * yb[c];
            }
            double diag = Rb[r * restart + r];
            yb[r] = (fabs(diag) > 1.0e-30) ? (sum / diag) : 0.0;
        }
    }
}

// Certify true relative residual ||rhs - Ax|| / max(||rhs||, 1e-30) * inv_scale on GPU
template <typename T>
__global__ void gmres_certify_res_kernel(
    const T* __restrict__ rhs,
    const T* __restrict__ Ax,
    const double* __restrict__ d_rhs_norm,
    double* __restrict__ d_res_out,
    int B, int D, double inv_scale) {
    __shared__ double sm_buf[8];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const T* rb = rhs + (size_t)b * D;
    const T* axb = Ax + (size_t)b * D;
    double n2 = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        double diff = (double)rb[d] - (double)axb[d];
        n2 = fma(diff, diff, n2);
    }
    double s = block_reduce_sum<double>(n2, sm_buf);
    if (tid == 0) {
        double rn = fmax(d_rhs_norm[b], 1.0e-30);
        d_res_out[b] = (sqrt(s) / rn) * inv_scale;
    }
}

// ============================================================================
// Kernel 8pre: Fused First-Order Gradient Prep (replaces 11 PyTorch ops -> 1 kernel!)
// ============================================================================
template <typename T>
__global__ void grad_prep_l5_kernel(
    const T* __restrict__ design,       // (P, 36)
    const T* __restrict__ weights,      // (P,)
    const T* __restrict__ single_scale, // (36,)
    const T* __restrict__ double_scale, // (36,)
    const T* __restrict__ dreg,         // (3, 36, 36)
    const T* __restrict__ dirr,         // (3, 36, 49)
    const T* __restrict__ ui,           // (B, N, P)
    const T* __restrict__ phi,          // (B, N, P)
    const T* __restrict__ f_tot,        // (B, N, P)
    const T* __restrict__ x_in,         // (B, N, 36)
    const T* __restrict__ v0_in,        // (B, N, 36)
    const T* __restrict__ mu_in,        // (B, N, 36)
    const T* __restrict__ lam_in,       // (B, N, 36)
    const T* __restrict__ alpha_in,     // (B, N, 36)
    T* __restrict__ mu_grid_w_out,      // (B, N, P)
    T* __restrict__ u_weight_out,       // (B, N, P)
    T* __restrict__ a_weight_out,       // (B, N, P)
    T* __restrict__ lam_grid_out,       // (B, N, P)
    T* __restrict__ x_scaled_out,       // (B, N, 36)
    T* __restrict__ gcoeff_reg_out,     // (B, N, 3, 36)
    T* __restrict__ gcoeff_irr_out,     // (B, N, 3, 49)
    int B, int N, int P) {
    __shared__ T sm_mu[Q5];
    __shared__ T sm_lam[Q5];
    __shared__ T sm_alp[Q5];
    __shared__ T sm_xs[Q5];
    __shared__ T sm_v0s[Q5];

    int bi = blockIdx.x;
    int tid = threadIdx.x;

    if (tid < Q5) {
        sm_mu[tid] = mu_in[bi * Q5 + tid];
        sm_lam[tid] = lam_in[bi * Q5 + tid];
        sm_alp[tid] = alpha_in[bi * Q5 + tid];
        T xs = x_in[bi * Q5 + tid] * single_scale[tid];
        sm_xs[tid] = xs;
        x_scaled_out[bi * Q5 + tid] = xs;
        sm_v0s[tid] = v0_in[bi * Q5 + tid] * double_scale[tid];
    }
    __syncthreads();

    // Surface projections: read design[p, 0..35] ONCE for all 3 adjoints!
    for (int p = tid; p < P; p += blockDim.x) {
        const T* yp = design + p * Q5;
        T ym = T(0), yl = T(0), ya = T(0);
#pragma unroll
        for (int q = 0; q < Q5; ++q) {
            T ypq = yp[q];
            ym = d_fma(ypq, sm_mu[q], ym);
            yl = d_fma(ypq, sm_lam[q], yl);
            ya = d_fma(ypq, sm_alp[q], ya);
        }
        int idx = bi * P + p;
        T wp = weights[p];
        T wu = wp * ui[idx];
        mu_grid_w_out[idx] = wp * ym;
        u_weight_out[idx] = wp * (yl * f_tot[idx] - ya * phi[idx]);
        a_weight_out[idx] = -(wu * ya);
        lam_grid_out[idx] = wu * yl;
    }

    // Regular & irregular gradient coefficient contractions
    for (int idx = tid; idx < 3 * Q5; idx += blockDim.x) {
        int a = idx / Q5;
        int k = idx - a * Q5;
        T acc = T(0);
        const T* dr_a = dreg + a * Q5 * Q5;
        for (int q = 0; q < Q5; ++q) {
            acc = d_fma(sm_xs[q], dr_a[q * Q5 + k], acc);
        }
        gcoeff_reg_out[((size_t)bi * 3 + a) * Q5 + k] = acc;
    }
    for (int idx = tid; idx < 3 * Q6; idx += blockDim.x) {
        int a = idx / Q6;
        int k = idx - a * Q6;
        T acc = T(0);
        const T* di_a = dirr + a * Q5 * Q6;
        for (int q = 0; q < Q5; ++q) {
            acc = d_fma(sm_v0s[q], di_a[q * Q6 + k], acc);
        }
        gcoeff_irr_out[((size_t)bi * 3 + a) * Q6 + k] = acc;
    }
}

// ============================================================================
// Kernel 8: 1st-Order Gradient Kernels (SMEM-tiled, exposed-compacted, FP64)
// ============================================================================

// 8a. Zero-atomic 2-pass Point-Source Backward:
//   Pass i (1 block per bi): accumulates gc[bi] across all j in 3 regs -> 1 reduction, 0 atomics!
//   Pass j (1 block per bj): strides flat exposed points at 100% occupancy -> 0 atomics!
template <typename T>
__global__ void point_source_bwd_i_kernel(
    const T* __restrict__ centres,    // (B, N, 3)
    const T* __restrict__ radii,      // (N,)
    const T* __restrict__ dirs,       // (P, 3)
    const T* __restrict__ charges,    // (B, N)
    const T* __restrict__ dipoles,    // (B, N, 3)
    const T* __restrict__ a_weight,   // (B, N, P)
    const int32_t* __restrict__ exp_idx, // (B, N, P)
    const int32_t* __restrict__ n_exp,   // (B, N)
    double* __restrict__ gc_f64,      // (B, N, 3)
    int B, int N, int P) {
    constexpr int TILE_J = 32;
    __shared__ T sm_c[TILE_J][3];
    __shared__ T sm_q[TILE_J];
    __shared__ T sm_d[TILE_J][3];
    __shared__ double sm_red[24];

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;
    int ne = n_exp[bi];
    if (ne == 0) return;

    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    int n_passes = (ne + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int pass = 0; pass < n_passes; ++pass) {
        int e = pass * blockDim.x + tid;
        int p = (e < ne) ? exp_idx[bi * P + e] : 0;
        T aw = (e < ne) ? a_weight[bi * P + p] : T(0);
        T px = T(0), py = T(0), pz = T(0);
        if (e < ne) {
            px = cix + Ri * dirs[p * 3 + 0];
            py = ciy + Ri * dirs[p * 3 + 1];
            pz = ciz + Ri * dirs[p * 3 + 2];
        }
        for (int j0 = 0; j0 < N; j0 += TILE_J) {
            int tlen = min(TILE_J, N - j0);
            if (tid < tlen) {
                int bj = b * N + j0 + tid;
                sm_c[tid][0] = centres[bj * 3 + 0];
                sm_c[tid][1] = centres[bj * 3 + 1];
                sm_c[tid][2] = centres[bj * 3 + 2];
                sm_q[tid] = charges[bj];
                sm_d[tid][0] = dipoles[bj * 3 + 0];
                sm_d[tid][1] = dipoles[bj * 3 + 1];
                sm_d[tid][2] = dipoles[bj * 3 + 2];
            }
            __syncthreads();
            if (e < ne && aw != T(0)) {
                for (int jj = 0; jj < tlen; ++jj) {
                    if (j0 + jj == i) continue;
                    T dx = px - sm_c[jj][0];
                    T dy = py - sm_c[jj][1];
                    T dz = pz - sm_c[jj][2];
                    T r2 = dx * dx + dy * dy + dz * dz;
                    T inv_r = d_rsqrt(r2);
                    T inv_r2 = inv_r * inv_r;
                    T inv_r3 = inv_r * inv_r2;
                    T inv_r5 = inv_r3 * inv_r2;
                    T qj = sm_q[jj];
                    T djx = sm_d[jj][0], djy = sm_d[jj][1], djz = sm_d[jj][2];
                    T dot = dx * djx + dy * djy + dz * djz;
                    T c_rad = -(qj * inv_r3 + T(3) * dot * inv_r5);
                    fx_acc += (double)(aw * (c_rad * dx + inv_r3 * djx));
                    fy_acc += (double)(aw * (c_rad * dy + inv_r3 * djy));
                    fz_acc += (double)(aw * (c_rad * dz + inv_r3 * djz));
                }
            }
            __syncthreads();
        }
    }
    double sx = 0.0, sy = 0.0, sz = 0.0;
    block_reduce_sum3<double>(fx_acc, fy_acc, fz_acc, sm_red, sx, sy, sz);
    if (tid == 0) {
        gc_f64[bi * 3 + 0] += sx;
        gc_f64[bi * 3 + 1] += sy;
        gc_f64[bi * 3 + 2] += sz;
    }
}

// 100%-occupancy flattened Point-Source Backward Pass i (replaces per-atom Pass i!)
template <typename T>
__global__ void point_source_bwd_i_flat_kernel(
    const T* __restrict__ centres,        // (B, N, 3)
    const T* __restrict__ charges,        // (B, N)
    const T* __restrict__ dipoles,        // (B, N, 3)
    const T* __restrict__ a_weight,       // (B, N, P)
    const T* __restrict__ flat_xyz,       // (B, N*P, 3)
    const int32_t* __restrict__ flat_atom,// (B, N*P)
    const int32_t* __restrict__ flat_p,   // (B, N*P)
    const int32_t* __restrict__ flat_cnt, // (B,)
    double* __restrict__ gc_f64,          // (B, N, 3)
    int B, int N, int P) {
    constexpr int TILE_J = 32;
    __shared__ T sm_c[TILE_J][3];
    __shared__ T sm_q[TILE_J];
    __shared__ T sm_d[TILE_J][3];

    int b = blockIdx.y;
    int m_tot = flat_cnt[b];
    int m0 = blockIdx.x * 256;
    if (m0 >= m_tot) return;

    int tid = threadIdx.x;
    int m = m0 + tid;
    bool active = (m < m_tot);
    size_t b_base = (size_t)b * N * P;

    T px = T(0), py = T(0), pz = T(0), aw = T(0);
    int my_i = -1;
    int my_bi = -1;
    if (active) {
        size_t idx3 = (b_base + m) * 3;
        px = flat_xyz[idx3 + 0];
        py = flat_xyz[idx3 + 1];
        pz = flat_xyz[idx3 + 2];
        my_i = flat_atom[b_base + m];
        int p = flat_p[b_base + m];
        my_bi = b * N + my_i;
        aw = a_weight[my_bi * P + p];
    }

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    for (int j0 = 0; j0 < N; j0 += TILE_J) {
        int tlen = min(TILE_J, N - j0);
        if (tid < tlen) {
            int bj = b * N + j0 + tid;
            sm_c[tid][0] = centres[bj * 3 + 0];
            sm_c[tid][1] = centres[bj * 3 + 1];
            sm_c[tid][2] = centres[bj * 3 + 2];
            sm_q[tid] = charges[bj];
            sm_d[tid][0] = dipoles[bj * 3 + 0];
            sm_d[tid][1] = dipoles[bj * 3 + 1];
            sm_d[tid][2] = dipoles[bj * 3 + 2];
        }
        __syncthreads();
        if (active && aw != T(0)) {
            for (int jj = 0; jj < tlen; ++jj) {
                if (j0 + jj == my_i) continue;
                T dx = px - sm_c[jj][0];
                T dy = py - sm_c[jj][1];
                T dz = pz - sm_c[jj][2];
                T r2 = dx * dx + dy * dy + dz * dz;
                T inv_r = d_rsqrt(r2);
                T inv_r2 = inv_r * inv_r;
                T inv_r3 = inv_r * inv_r2;
                T inv_r5 = inv_r3 * inv_r2;
                T qj = sm_q[jj];
                T djx = sm_d[jj][0], djy = sm_d[jj][1], djz = sm_d[jj][2];
                T dot = dx * djx + dy * djy + dz * djz;
                T c_rad = -(qj * inv_r3 + T(3) * dot * inv_r5);
                fx_acc += (double)(aw * (c_rad * dx + inv_r3 * djx));
                fy_acc += (double)(aw * (c_rad * dy + inv_r3 * djy));
                fz_acc += (double)(aw * (c_rad * dz + inv_r3 * djz));
            }
        }
        __syncthreads();
    }
    warp_accum_force_by_atom(my_bi, fx_acc, fy_acc, fz_acc, gc_f64);
}

template <typename T>
__global__ void point_source_bwd_j_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ charges,      // (B, N)
    const T* __restrict__ dipoles,      // (B, N, 3)
    const T* __restrict__ a_weight,     // (B, N, P)
    const T* __restrict__ flat_xyz,     // (B, N*P, 3)
    const int32_t* __restrict__ flat_atom, // (B, N*P)
    const int32_t* __restrict__ flat_p,    // (B, N*P)
    const int32_t* __restrict__ flat_cnt,  // (B,)
    double* __restrict__ gc_f64,        // (B, N, 3)
    double* __restrict__ gq_f64,        // (B, N)
    double* __restrict__ gd_f64,        // (B, N, 3)
    int B, int N, int P) {
    __shared__ double sm_red[24];
    int bj = blockIdx.x;
    int b = bj / N;
    int j = bj - b * N;
    int tid = threadIdx.x;

    T cjx = centres[bj * 3 + 0];
    T cjy = centres[bj * 3 + 1];
    T cjz = centres[bj * 3 + 2];
    T qj = charges[bj];
    T djx = dipoles[bj * 3 + 0];
    T djy = dipoles[bj * 3 + 1];
    T djz = dipoles[bj * 3 + 2];

    int m_tot = flat_cnt[b];
    size_t b_base = (size_t)b * N * P;
    const T* xyz_b = flat_xyz + b_base * 3;
    const int32_t* atm_b = flat_atom + b_base;
    const int32_t* p_b = flat_p + b_base;

    double fx = 0.0, fy = 0.0, fz = 0.0;
    double fq = 0.0, fdx = 0.0, fdy = 0.0, fdz = 0.0;
    for (int m = tid; m < m_tot; m += blockDim.x) {
        int i = atm_b[m];
        int p = p_b[m];
        T aw = a_weight[(b * N + i) * P + p];
        if (aw == T(0)) continue;
        T dx = xyz_b[m * 3 + 0] - cjx;
        T dy = xyz_b[m * 3 + 1] - cjy;
        T dz = xyz_b[m * 3 + 2] - cjz;
        T r2 = dx * dx + dy * dy + dz * dz;
        T inv_r = d_rsqrt(r2);
        T inv_r2 = inv_r * inv_r;
        T inv_r3 = inv_r * inv_r2;
        if (i != j) {
            T inv_r5 = inv_r3 * inv_r2;
            T dot = dx * djx + dy * djy + dz * djz;
            T c_rad = -(qj * inv_r3 + T(3) * dot * inv_r5);
            fx -= (double)(aw * (c_rad * dx + inv_r3 * djx));
            fy -= (double)(aw * (c_rad * dy + inv_r3 * djy));
            fz -= (double)(aw * (c_rad * dz + inv_r3 * djz));
        }
        fq += (double)(aw * inv_r);
        T aw3 = aw * inv_r3;
        fdx += (double)(aw3 * dx);
        fdy += (double)(aw3 * dy);
        fdz += (double)(aw3 * dz);
    }
    double sx = 0.0, sy = 0.0, sz = 0.0;
    double sdx = 0.0, sdy = 0.0, sdz = 0.0;
    block_reduce_sum3<double>(fx, fy, fz, sm_red, sx, sy, sz);
    double sq = block_reduce_sum<double>(fq, sm_red);
    block_reduce_sum3<double>(fdx, fdy, fdz, sm_red, sdx, sdy, sdz);
    if (tid == 0) {
        gc_f64[bj * 3 + 0] += sx;
        gc_f64[bj * 3 + 1] += sy;
        gc_f64[bj * 3 + 2] += sz;
        gq_f64[bj] = sq;
        gd_f64[bj * 3 + 0] = sdx;
        gd_f64[bj * 3 + 1] = sdy;
        gd_f64[bj * 3 + 2] = sdz;
    }
}

// 8b. Zero-atomic 2-pass Off-Diagonal D Coordinate Gradient (lmax=5 -> Q6=49):
//   Pass i (1 block per bi): SMEM-tiled gcoeff[TILE_J][3][49], 1 reduction, 0 atomics!
//   Pass j (1 block per bj): 1 gcoeff[3][49] in SMEM, strides flat exposed points at 100% occupancy, 0 atomics!
template <typename T>
__global__ void d_offdiag_grad_i_l5_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ dirs,         // (P, 3)
    const T* __restrict__ lam_grid,     // (B, N, P) = w * ui * (Y @ lam)
    const int32_t* __restrict__ exp_idx,// (B, N, P)
    const int32_t* __restrict__ n_exp,  // (B, N)
    const T* __restrict__ gcoeff,       // (B, N, 3, 49)
    double* __restrict__ gc_f64,        // (B, N, 3)
    int B, int N, int P) {
    constexpr int TILE_J = 8;
    __shared__ T sm_c[TILE_J][3];
    __shared__ T sm_invR[TILE_J];
    __shared__ T sm_g[TILE_J][3][Q6];
    __shared__ double sm_red[24];

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;
    int ne = n_exp[bi];
    if (ne == 0) return;

    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    int n_passes = (ne + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int pass = 0; pass < n_passes; ++pass) {
        int e = pass * blockDim.x + tid;
        int p = (e < ne) ? exp_idx[bi * P + e] : 0;
        T lg = (e < ne) ? lam_grid[bi * P + p] : T(0);
        T px = T(0), py = T(0), pz = T(0);
        if (e < ne) {
            px = cix + Ri * dirs[p * 3 + 0];
            py = ciy + Ri * dirs[p * 3 + 1];
            pz = ciz + Ri * dirs[p * 3 + 2];
        }

        for (int j0 = 0; j0 < N; j0 += TILE_J) {
            int tlen = min(TILE_J, N - j0);
            if (tid < tlen) {
                int j = j0 + tid;
                int bj = b * N + j;
                sm_c[tid][0] = centres[bj * 3 + 0];
                sm_c[tid][1] = centres[bj * 3 + 1];
                sm_c[tid][2] = centres[bj * 3 + 2];
                sm_invR[tid] = T(1) / radii[j];
            }
            int total_g = tlen * 3 * Q6;
            for (int idx = tid; idx < total_g; idx += blockDim.x) {
                int jj = idx / (3 * Q6);
                int rem = idx - jj * (3 * Q6);
                int a = rem / Q6;
                int q1 = rem - a * Q6;
                int bj = b * N + j0 + jj;
                sm_g[jj][a][q1] = gcoeff[((size_t)bj * 3 + a) * Q6 + q1];
            }
            __syncthreads();

            if (e < ne && lg != T(0)) {
                for (int jj = 0; jj < tlen; ++jj) {
                    int j = j0 + jj;
                    if (j == i) continue;
                    T invRj = sm_invR[jj];
                    T vx = (px - sm_c[jj][0]) * invRj;
                    T vy = (py - sm_c[jj][1]) * invRj;
                    T vz = (pz - sm_c[jj][2]) * invRj;
                    T ox, oy, oz;
                    eval_irr_l6_dot3(vx, vy, vz, sm_g[jj][0], sm_g[jj][1], sm_g[jj][2], ox, oy, oz);
                    T sc = lg * invRj;
                    fx_acc += (double)(sc * ox);
                    fy_acc += (double)(sc * oy);
                    fz_acc += (double)(sc * oz);
                }
            }
            __syncthreads();
        }
    }

    double sx = 0.0, sy = 0.0, sz = 0.0;
    block_reduce_sum3<double>(fx_acc, fy_acc, fz_acc, sm_red, sx, sy, sz);
    if (tid == 0) {
        gc_f64[bi * 3 + 0] += sx;
        gc_f64[bi * 3 + 1] += sy;
        gc_f64[bi * 3 + 2] += sz;
    }
}

// 100%-occupancy flattened Off-Diagonal D Coordinate Gradient Pass i!
template <typename T>
__global__ void d_offdiag_grad_i_flat_l5_kernel(
    const T* __restrict__ centres,        // (B, N, 3)
    const T* __restrict__ radii,          // (N,)
    const T* __restrict__ lam_grid,       // (B, N, P)
    const T* __restrict__ flat_xyz,       // (B, N*P, 3)
    const int32_t* __restrict__ flat_atom,// (B, N*P)
    const int32_t* __restrict__ flat_p,   // (B, N*P)
    const int32_t* __restrict__ flat_cnt, // (B,)
    const T* __restrict__ gcoeff,         // (B, N, 3, 49)
    double* __restrict__ gc_f64,          // (B, N, 3)
    int B, int N, int P) {
    constexpr int TILE_J = (sizeof(T) == 4) ? 16 : 8;
    __shared__ T sm_c[TILE_J][3];
    __shared__ T sm_invR[TILE_J];
    __shared__ T sm_g[TILE_J][3][Q6];

    int b = blockIdx.y;
    int m_tot = flat_cnt[b];
    int m0 = blockIdx.x * 256;
    if (m0 >= m_tot) return;

    int tid = threadIdx.x;
    int m = m0 + tid;
    bool active = (m < m_tot);
    size_t b_base = (size_t)b * N * P;

    T px = T(0), py = T(0), pz = T(0), lg = T(0);
    int my_i = -1;
    int my_bi = -1;
    if (active) {
        size_t idx3 = (b_base + m) * 3;
        px = flat_xyz[idx3 + 0];
        py = flat_xyz[idx3 + 1];
        pz = flat_xyz[idx3 + 2];
        my_i = flat_atom[b_base + m];
        int p = flat_p[b_base + m];
        my_bi = b * N + my_i;
        lg = lam_grid[my_bi * P + p];
    }

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    for (int j0 = 0; j0 < N; j0 += TILE_J) {
        int tlen = min(TILE_J, N - j0);
        if (tid < tlen) {
            int j = j0 + tid;
            int bj = b * N + j;
            sm_c[tid][0] = centres[bj * 3 + 0];
            sm_c[tid][1] = centres[bj * 3 + 1];
            sm_c[tid][2] = centres[bj * 3 + 2];
            sm_invR[tid] = T(1) / radii[j];
        }
        int total_g = tlen * 3 * Q6;
        for (int idx = tid; idx < total_g; idx += 256) {
            int jj = idx / (3 * Q6);
            int rem = idx - jj * (3 * Q6);
            int a = rem / Q6;
            int q1 = rem - a * Q6;
            int bj = b * N + j0 + jj;
            sm_g[jj][a][q1] = gcoeff[((size_t)bj * 3 + a) * Q6 + q1];
        }
        __syncthreads();

        if (active && lg != T(0)) {
            for (int jj = 0; jj < tlen; ++jj) {
                if (j0 + jj == my_i) continue;
                T invRj = sm_invR[jj];
                T vx = (px - sm_c[jj][0]) * invRj;
                T vy = (py - sm_c[jj][1]) * invRj;
                T vz = (pz - sm_c[jj][2]) * invRj;
                T ox, oy, oz;
                eval_irr_l6_dot3(vx, vy, vz, sm_g[jj][0], sm_g[jj][1], sm_g[jj][2], ox, oy, oz);
                T sc = lg * invRj;
                fx_acc += (double)(sc * ox);
                fy_acc += (double)(sc * oy);
                fz_acc += (double)(sc * oz);
            }
        }
        __syncthreads();
    }
    warp_accum_force_by_atom(my_bi, fx_acc, fy_acc, fz_acc, gc_f64);
}

template <typename T>
__global__ void d_offdiag_grad_j_l5_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ lam_grid,     // (B, N, P)
    const T* __restrict__ flat_xyz,     // (B, N*P, 3)
    const int32_t* __restrict__ flat_atom, // (B, N*P)
    const int32_t* __restrict__ flat_p,    // (B, N*P)
    const int32_t* __restrict__ flat_cnt,  // (B,)
    const T* __restrict__ gcoeff,       // (B, N, 3, 49)
    double* __restrict__ gc_f64,        // (B, N, 3)
    int B, int N, int P) {
    __shared__ T sm_g[3][Q6];
    __shared__ double sm_red[24];

    int bj = blockIdx.x;
    int b = bj / N;
    int j = bj - b * N;
    int tid = threadIdx.x;

    // Load gcoeff[b, j, 0..2, 0..48] once into SMEM (588 bytes!)
    for (int idx = tid; idx < 3 * Q6; idx += blockDim.x) {
        int a = idx / Q6;
        int q1 = idx - a * Q6;
        sm_g[a][q1] = gcoeff[((size_t)bj * 3 + a) * Q6 + q1];
    }
    __syncthreads();

    T cjx = centres[bj * 3 + 0];
    T cjy = centres[bj * 3 + 1];
    T cjz = centres[bj * 3 + 2];
    T invRj = T(1) / radii[j];

    int m_tot = flat_cnt[b];
    size_t b_base = (size_t)b * N * P;
    const T* xyz_b = flat_xyz + b_base * 3;
    const int32_t* atm_b = flat_atom + b_base;
    const int32_t* p_b = flat_p + b_base;

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    for (int m = tid; m < m_tot; m += blockDim.x) {
        int i = atm_b[m];
        if (i == j) continue;
        int p = p_b[m];
        T lg = lam_grid[(b * N + i) * P + p];
        if (lg == T(0)) continue;
        T vx = (xyz_b[m * 3 + 0] - cjx) * invRj;
        T vy = (xyz_b[m * 3 + 1] - cjy) * invRj;
        T vz = (xyz_b[m * 3 + 2] - cjz) * invRj;
        T ox, oy, oz;
        eval_irr_l6_dot3(vx, vy, vz, sm_g[0], sm_g[1], sm_g[2], ox, oy, oz);
        T sc = lg * invRj;
        fx_acc -= (double)(sc * ox);
        fy_acc -= (double)(sc * oy);
        fz_acc -= (double)(sc * oz);
    }

    double sx = 0.0, sy = 0.0, sz = 0.0;
    block_reduce_sum3<double>(fx_acc, fy_acc, fz_acc, sm_red, sx, sy, sz);
    if (tid == 0) {
        gc_f64[bj * 3 + 0] += sx;
        gc_f64[bj * 3 + 1] += sy;
        gc_f64[bj * 3 + 2] += sz;
    }
}

// 8c. Short-range overlapping gradient (-mu^T dL x + u_weight * du), exact FP32/FP64.
template <typename T>
__global__ void overlap_grad_l5_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ dirs,         // (P, 3)
    const int64_t* __restrict__ nbr_idx,// (N, K)
    const uint8_t* __restrict__ nbr_val,// (N, K)
    const T* __restrict__ mu_grid_w,    // (B, N, P)
    const T* __restrict__ u_weight,     // (B, N, P)
    const T* __restrict__ x_scaled,     // (B, N, 36)
    const T* __restrict__ gcoeff_reg,   // (B, N, 3, 36)
    double* __restrict__ gc_f64,        // (B, N, 3)
    int B, int N, int P, int K, T eta) {
    __shared__ T sm_xs[Q5];
    __shared__ T sm_gx[Q5];
    __shared__ T sm_gy[Q5];
    __shared__ T sm_gz[Q5];
    __shared__ double sm_red[24];

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;
    if (K == 0) return;

    T cix = centres[bi * 3 + 0];
    T ciy = centres[bi * 3 + 1];
    T ciz = centres[bi * 3 + 2];
    T Ri = radii[i];
    T inv_eta = T(1) / eta;
    T upper_cut2 = (T(1) + T(0.5) * eta) * (T(1) + T(0.5) * eta);

    double gix = 0.0, giy = 0.0, giz = 0.0;

    int n_passes = (P + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int pass = 0; pass < n_passes; ++pass) {
        int p = pass * blockDim.x + tid;
        T px = T(0), py = T(0), pz = T(0);
        T mu_w = T(0), u_w = T(0);
        if (p < P) {
            px = cix + Ri * dirs[p * 3 + 0];
            py = ciy + Ri * dirs[p * 3 + 1];
            pz = ciz + Ri * dirs[p * 3 + 2];
            mu_w = mu_grid_w[bi * P + p];
            u_w = u_weight[bi * P + p];
        }

        // Pass 1: fi, num = sum_k chi_k * P_k, one_cnt, int_cnt
        T fi = T(0);
        T num = T(0);
        int one_cnt = 0;
        int int_cnt = 0;
        for (int k = 0; k < K; ++k) {
            if (!nbr_val[i * K + k]) continue;
            int j = (int)nbr_idx[i * K + k];
            int bj = b * N + j;
            if (tid < Q5) sm_xs[tid] = x_scaled[bj * Q5 + tid];
            __syncthreads();
            if (p < P) {
                T invRj = T(1) / radii[j];
                T vx = (px - centres[bj * 3 + 0]) * invRj;
                T vy = (py - centres[bj * 3 + 1]) * invRj;
                T vz = (pz - centres[bj * 3 + 2]) * invRj;
                T r2 = vx * vx + vy * vy + vz * vz;
                if (r2 < upper_cut2) {
                    T ratio = d_sqrt(r2);
                    T chi_k, comp_k, q_k;
                    int is_one, is_int;
                    eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                    one_cnt += is_one;
                    int_cnt += is_int;
                    if (chi_k > T(0)) {
                        fi += chi_k;
                        num = d_fma(chi_k, eval_reg_l5_dot(vx, vy, vz, sm_xs), num);
                    }
                }
            }
            __syncthreads();
        }

        bool upper_g, active_u;
        T g_val;
        if constexpr (sizeof(T) == 8) {
            upper_g = (fi >= T(1));
            g_val = upper_g ? fi : T(1);
            active_u = (fi <= T(1));
        } else {
            upper_g = (one_cnt >= 2) || (one_cnt == 1 && int_cnt > 0) ||
                      (int_cnt > 1 && fi >= T(1));
            g_val = upper_g ? fi : T(1);
            bool single_int = (one_cnt == 0 && int_cnt == 1);
            active_u = single_int || (one_cnt == 0 && int_cnt > 1 && fi <= T(1));
        }
        T inv_g = T(1) / g_val;
        T mu_over_g = mu_w * inv_g;
        T dfi_coeff = (active_u ? -u_w : T(0)) + (upper_g ? -(mu_over_g * num * inv_g) : T(0));

        // Pass 2: accumulate pair gradients
        for (int k = 0; k < K; ++k) {
            if (!nbr_val[i * K + k]) continue;
            int j = (int)nbr_idx[i * K + k];
            int bj = b * N + j;
            if (tid < Q5) {
                sm_xs[tid] = x_scaled[bj * Q5 + tid];
                sm_gx[tid] = gcoeff_reg[((size_t)bj * 3 + 0) * Q5 + tid];
                sm_gy[tid] = gcoeff_reg[((size_t)bj * 3 + 1) * Q5 + tid];
                sm_gz[tid] = gcoeff_reg[((size_t)bj * 3 + 2) * Q5 + tid];
            }
            __syncthreads();

            double fx = 0.0, fy = 0.0, fz = 0.0;
            if (p < P) {
                T invRj = T(1) / radii[j];
                T vx = (px - centres[bj * 3 + 0]) * invRj;
                T vy = (py - centres[bj * 3 + 1]) * invRj;
                T vz = (pz - centres[bj * 3 + 2]) * invRj;
                T r2 = vx * vx + vy * vy + vz * vz;
                if (r2 < upper_cut2) {
                    T ratio = d_sqrt(r2);
                    T chi_k, comp_k, q_k;
                    int is_one, is_int;
                    eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                    if (chi_k > T(0)) {
                        T pk, gxp, gyp, gzp;
                        eval_reg_l5_val_and_grad(vx, vy, vz, sm_xs, sm_gx, sm_gy, sm_gz, pk, gxp, gyp, gzp);
                        T dchi_coeff = T(0);
                        if (is_int) {
                            T z_arg = T(0.5) - q_k;
                            T om = T(1) - z_arg;
                            T dchi_dr = T(-30) * z_arg * z_arg * om * om * inv_eta;
                            dchi_coeff = (dfi_coeff + mu_over_g * pk) * dchi_dr / ratio;
                        }
                        T w_reg = mu_over_g * chi_k;
                        fx = (double)((dchi_coeff * vx + w_reg * gxp) * invRj);
                        fy = (double)((dchi_coeff * vy + w_reg * gyp) * invRj);
                        fz = (double)((dchi_coeff * vz + w_reg * gzp) * invRj);
                    }
                }
            }
            double sx = 0.0, sy = 0.0, sz = 0.0;
            block_reduce_sum3<double>(fx, fy, fz, sm_red, sx, sy, sz);
            if (tid == 0 && (sx != 0.0 || sy != 0.0 || sz != 0.0)) {
                gix += sx; giy += sy; giz += sz;
                atomicAdd(&gc_f64[bj * 3 + 0], -sx);
                atomicAdd(&gc_f64[bj * 3 + 1], -sy);
                atomicAdd(&gc_f64[bj * 3 + 2], -sz);
            }
            __syncthreads();
        }
    }

    if (tid == 0 && (gix != 0.0 || giy != 0.0 || giz != 0.0)) {
        atomicAdd(&gc_f64[bi * 3 + 0], gix);
        atomicAdd(&gc_f64[bi * 3 + 1], giy);
        atomicAdd(&gc_f64[bi * 3 + 2], giz);
    }
}

// ============================================================================
// Kernel 9: Native CUDA C++ 2nd-Order HVP Kernels (93% of ddPCM HVP runtime!)
//   9a. dt_offdiag_jvp_l5_kernel     (replaces 30.6 ms Triton -> ~0.4 ms!)
//   9b. overlap_tangents_jvp_l5_kernel (replaces 91.6 ms PyTorch AD -> ~0.4 ms!)
//   9c. overlap_hvp_2nd_l5_kernel    (replaces ~100 ms / 110 MiB PyTorch HVP -> ~0.8 ms!)
// ============================================================================

// 9a. Long-range (dot D_off^T) lam using 100%-occupancy flat exposed nodes!
// Grid: dim3(B * N, 3), Block: 256 threads. blockIdx.y = cartesian axis a in {0, 1, 2}.
template <typename T>
__global__ void dt_offdiag_jvp_l5_kernel(
    const T* __restrict__ centres,       // (B, N, 3)
    const T* __restrict__ dot_c,         // (B, N, 3)
    const T* __restrict__ radii,         // (N,)
    const T* __restrict__ double_scale,  // (36,)
    const T* __restrict__ dirr,          // (3, 36, 49)
    const T* __restrict__ lam_grid,      // (B, N, P)
    const T* __restrict__ flat_xyz,      // (B, N*P, 3)
    const int32_t* __restrict__ flat_atom,// (B, N*P)
    const int32_t* __restrict__ flat_p,  // (B, N*P)
    const int32_t* __restrict__ flat_cnt,// (B,)
    double* __restrict__ out_f64,        // (B, N, 36)
    int B, int N, int P) {
    __shared__ T sm_red[8][Q6];
    __shared__ T sm_tot[Q6];

    int bj = blockIdx.x;
    int a = blockIdx.y;
    int b = bj / N;
    int j = bj - b * N;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;

    T cjx = centres[bj * 3 + 0];
    T cjy = centres[bj * 3 + 1];
    T cjz = centres[bj * 3 + 2];
    T dcj_a = dot_c[bj * 3 + a];
    T invRj = T(1) / radii[j];

    T acc[Q6];
#pragma unroll
    for (int k = 0; k < Q6; ++k) acc[k] = T(0);

    int m_tot = flat_cnt[b];
    size_t b_base = (size_t)b * N * P;
    const T* xyz_b = flat_xyz + b_base * 3;
    const int32_t* atm_b = flat_atom + b_base;
    const int32_t* p_b = flat_p + b_base;

    for (int m = tid; m < m_tot; m += blockDim.x) {
        int i = atm_b[m];
        if (i == j) continue;
        int p = p_b[m];
        T lg = lam_grid[(b * N + i) * P + p];
        if (lg == T(0)) continue;
        T dv_a = (dot_c[(b * N + i) * 3 + a] - dcj_a) * invRj;
        if (dv_a == T(0)) continue;
        T vx = (xyz_b[m * 3 + 0] - cjx) * invRj;
        T vy = (xyz_b[m * 3 + 1] - cjy) * invRj;
        T vz = (xyz_b[m * 3 + 2] - cjz) * invRj;
        accum_irr_l6(vx, vy, vz, lg * dv_a, acc);
    }

    for (int k = 1; k < Q6; ++k) {
        T v = warp_reduce_sum(acc[k]);
        if (lane == 0) sm_red[wid][k] = v;
    }
    if (lane == 0) sm_red[wid][0] = T(0);
    __syncthreads();

    for (int k = wid; k < Q6; k += nwarps) {
        T s = (lane < nwarps) ? sm_red[lane][k] : T(0);
        s = warp_reduce_sum(s);
        if (lane == 0) sm_tot[k] = s;
    }
    __syncthreads();

    // Contract sm_tot[1..48] with dirr[a, q, 1..48] and double_scale[q]
    const T* dirr_a = dirr + (size_t)a * Q5 * Q6;
    if (tid < Q5) {
        T q_acc = T(0);
        const T* row = dirr_a + tid * Q6;
        for (int k = 1; k < Q6; ++k) {
            q_acc = d_fma(row[k], sm_tot[k], q_acc);
        }
        double val = (double)(q_acc * double_scale[tid]);
        if (val != 0.0) atomicAdd(&out_f64[bj * Q5 + tid], val);
    }
}

// 9b. Short-range overlap forward tangents: (dot_u, dot_Lx, dot_LTmu) in ONE kernel!
// Grid: (B * N), Block: 256 threads.
template <typename T>
__global__ void overlap_tangents_jvp_l5_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ dot_c,        // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ dirs,         // (P, 3)
    const T* __restrict__ weights,      // (P,)
    const T* __restrict__ design,       // (P, 36)
    const T* __restrict__ single_scale, // (36,)
    const T* __restrict__ dreg,         // (3, 36, 36)
    const int64_t* __restrict__ nbr_idx,// (N, K)
    const uint8_t* __restrict__ nbr_val,// (N, K)
    const T* __restrict__ x_scaled,     // (B, N, 36)
    const T* __restrict__ gcoeff_reg,   // (B, N, 3, 36)
    const T* __restrict__ mu_grid_w,    // (B, N, P)
    T* __restrict__ dot_u_out,          // (B, N, P)
    T* __restrict__ dot_lx_out,         // (B, N, 36)
    double* __restrict__ dot_ltmu_f64,  // (B, N, 36)
    int B, int N, int P, int K, T eta) {
    __shared__ T sm_xs[Q5];
    __shared__ T sm_gx[Q5];
    __shared__ T sm_gy[Q5];
    __shared__ T sm_gz[Q5];
    __shared__ T sm_lx_grid[592];
    __shared__ T sm_invg[592];
    __shared__ T sm_dotg[592];
    __shared__ T sm_redA[8][Q5];
    __shared__ T sm_redB[8][Q5];
    __shared__ T sm_totA[Q5];
    __shared__ T sm_totB[Q5];

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;

    if (K == 0) {
        for (int p = tid; p < P; p += blockDim.x) dot_u_out[bi * P + p] = T(0);
        if (tid < Q5) dot_lx_out[bi * Q5 + tid] = T(0);
        return;
    }

    T cix = centres[bi * 3 + 0], ciy = centres[bi * 3 + 1], ciz = centres[bi * 3 + 2];
    T dcix = dot_c[bi * 3 + 0], dciy = dot_c[bi * 3 + 1], dciz = dot_c[bi * 3 + 2];
    T Ri = radii[i];
    T inv_eta = T(1) / eta;
    T upper_cut2 = (T(1) + T(0.5) * eta) * (T(1) + T(0.5) * eta);

    // Pass 1: per grid point p, accumulate fi, dot_fi, num, dot_num -> dot_u, sm_lx_grid, sm_invg, sm_dotg
    int n_passes = (P + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int pass = 0; pass < n_passes; ++pass) {
        int p = pass * blockDim.x + tid;
        T px = T(0), py = T(0), pz = T(0);
        if (p < P) {
            px = cix + Ri * dirs[p * 3 + 0];
            py = ciy + Ri * dirs[p * 3 + 1];
            pz = ciz + Ri * dirs[p * 3 + 2];
        }
        T fi = T(0), dot_fi = T(0);
        T num = T(0), dot_num = T(0);
        int one_cnt = 0, int_cnt = 0;

        for (int k = 0; k < K; ++k) {
            if (!nbr_val[i * K + k]) continue;
            int j = (int)nbr_idx[i * K + k];
            int bj = b * N + j;
            if (tid < Q5) {
                sm_xs[tid] = x_scaled[bj * Q5 + tid];
                sm_gx[tid] = gcoeff_reg[((size_t)bj * 3 + 0) * Q5 + tid];
                sm_gy[tid] = gcoeff_reg[((size_t)bj * 3 + 1) * Q5 + tid];
                sm_gz[tid] = gcoeff_reg[((size_t)bj * 3 + 2) * Q5 + tid];
            }
            __syncthreads();
            if (p < P) {
                T invRj = T(1) / radii[j];
                T vx = (px - centres[bj * 3 + 0]) * invRj;
                T vy = (py - centres[bj * 3 + 1]) * invRj;
                T vz = (pz - centres[bj * 3 + 2]) * invRj;
                T r2 = vx * vx + vy * vy + vz * vz;
                if (r2 < upper_cut2) {
                    T ratio = d_sqrt(r2);
                    T chi_k, comp_k, q_k;
                    int is_one, is_int;
                    eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                    one_cnt += is_one;
                    int_cnt += is_int;
                    if (chi_k > T(0)) {
                        T dvx = (dcix - dot_c[bj * 3 + 0]) * invRj;
                        T dvy = (dciy - dot_c[bj * 3 + 1]) * invRj;
                        T dvz = (dciz - dot_c[bj * 3 + 2]) * invRj;
                        T dot_chi = T(0);
                        if (is_int) {
                            T z_arg = T(0.5) - q_k;
                            T om = T(1) - z_arg;
                            T dchi_dr = T(-30) * z_arg * z_arg * om * om * inv_eta;
                            T dr = (vx * dvx + vy * dvy + vz * dvz) / ratio;
                            dot_chi = dchi_dr * dr;
                        }
                        T pk, gxp, gyp, gzp;
                        eval_reg_l5_val_and_grad(vx, vy, vz, sm_xs, sm_gx, sm_gy, sm_gz, pk, gxp, gyp, gzp);
                        T dot_pk = gxp * dvx + gyp * dvy + gzp * dvz;
                        fi += chi_k;
                        dot_fi += dot_chi;
                        num = d_fma(chi_k, pk, num);
                        dot_num = d_fma(dot_chi, pk, d_fma(chi_k, dot_pk, dot_num));
                    }
                }
            }
            __syncthreads();
        }

        if (p < P) {
            bool upper_g, active_u;
            if constexpr (sizeof(T) == 8) {
                upper_g = (fi >= T(1));
                active_u = (fi <= T(1));
            } else {
                upper_g = (one_cnt >= 2) || (one_cnt == 1 && int_cnt > 0) ||
                          (int_cnt > 1 && fi >= T(1));
                bool single_int = (one_cnt == 0 && int_cnt == 1);
                active_u = single_int || (one_cnt == 0 && int_cnt > 1 && fi <= T(1));
            }
            T g_val = upper_g ? fi : T(1);
            T inv_g = T(1) / g_val;
            T dot_g = upper_g ? dot_fi : T(0);
            dot_u_out[bi * P + p] = active_u ? (-dot_fi) : T(0);
            if (p < 592) {
                sm_lx_grid[p] = -weights[p] * (dot_num * inv_g - num * dot_g * inv_g * inv_g);
                sm_invg[p] = inv_g;
                sm_dotg[p] = dot_g;
            }
        }
    }
    __syncthreads();

    // Project dot_lx[bi, q] = sum_p design[p, q] * sm_lx_grid[p]
    for (int q = wid; q < Q5; q += nwarps) {
        T acc = T(0);
        for (int p = lane; p < P; p += 32) {
            acc = d_fma(design[p * Q5 + q], sm_lx_grid[p], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) dot_lx_out[bi * Q5 + q] = acc;
    }
    __syncthreads();

    // Pass 2: for each neighbour k, accumulate A_k and B_k -> contract B_k with (dv . dreg) -> dot_ltmu[bj]!
    for (int k = 0; k < K; ++k) {
        if (!nbr_val[i * K + k]) continue;
        int j = (int)nbr_idx[i * K + k];
        int bj = b * N + j;
        T cjx = centres[bj * 3 + 0], cjy = centres[bj * 3 + 1], cjz = centres[bj * 3 + 2];
        T invRj = T(1) / radii[j];
        T dvx = (dcix - dot_c[bj * 3 + 0]) * invRj;
        T dvy = (dciy - dot_c[bj * 3 + 1]) * invRj;
        T dvz = (dciz - dot_c[bj * 3 + 2]) * invRj;

        T accA[Q5];
        T accB[Q5];
#pragma unroll
        for (int q = 0; q < Q5; ++q) { accA[q] = T(0); accB[q] = T(0); }

        for (int p = tid; p < P; p += blockDim.x) {
            T vx = (cix + Ri * dirs[p * 3 + 0] - cjx) * invRj;
            T vy = (ciy + Ri * dirs[p * 3 + 1] - cjy) * invRj;
            T vz = (ciz + Ri * dirs[p * 3 + 2] - cjz) * invRj;
            T r2 = vx * vx + vy * vy + vz * vz;
            if (r2 >= upper_cut2) continue;
            T ratio = d_sqrt(r2);
            T chi_k, comp_k, q_k;
            int is_one, is_int;
            eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
            if (chi_k == T(0)) continue;
            T dot_chi = T(0);
            if (is_int) {
                T z_arg = T(0.5) - q_k;
                T om = T(1) - z_arg;
                T dchi_dr = T(-30) * z_arg * z_arg * om * om * inv_eta;
                T dr = (vx * dvx + vy * dvy + vz * dvz) / ratio;
                dot_chi = dchi_dr * dr;
            }
            T inv_g = sm_invg[p];
            T dot_g = sm_dotg[p];
            T ov = chi_k * inv_g;
            T dot_ov = (dot_chi - ov * dot_g) * inv_g;
            T mw = mu_grid_w[bi * P + p];
            accum_reg_l5_pair(vx, vy, vz, mw * dot_ov, mw * ov, accA, accB);
        }

        for (int q = 0; q < Q5; ++q) {
            T vA = warp_reduce_sum(accA[q]);
            T vB = warp_reduce_sum(accB[q]);
            if (lane == 0) {
                sm_redA[wid][q] = vA;
                sm_redB[wid][q] = vB;
            }
        }
        __syncthreads();
        for (int q = wid; q < Q5; q += nwarps) {
            T sA = (lane < nwarps) ? sm_redA[lane][q] : T(0);
            T sB = (lane < nwarps) ? sm_redB[lane][q] : T(0);
            sA = warp_reduce_sum(sA);
            sB = warp_reduce_sum(sB);
            if (lane == 0) {
                sm_totA[q] = sA;
                sm_totB[q] = sB;
            }
        }
        __syncthreads();

        if (tid < Q5) {
            T shift_q = T(0);
            const T* dr0 = dreg + (0 * Q5 + tid) * Q5;
            const T* dr1 = dreg + (1 * Q5 + tid) * Q5;
            const T* dr2 = dreg + (2 * Q5 + tid) * Q5;
            for (int m = 0; m < Q5; ++m) {
                T coef = d_fma(dvx, dr0[m], d_fma(dvy, dr1[m], dvz * dr2[m]));
                shift_q = d_fma(coef, sm_totB[m], shift_q);
            }
            double val = -(double)(single_scale[tid] * (sm_totA[tid] + shift_q));
            if (val != 0.0) atomicAdd(&dot_ltmu_f64[bj * Q5 + tid], val);
        }
        __syncthreads();
    }
}

// 9c. Pure 2nd-order partial HVP of short-range overlap S_fix along dot_c!
// Grid: (B * N), Block: 256 threads.
template <typename T>
__global__ void overlap_hvp_2nd_l5_kernel(
    const T* __restrict__ centres,      // (B, N, 3)
    const T* __restrict__ dot_c,        // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ dirs,         // (P, 3)
    const int64_t* __restrict__ nbr_idx,// (N, K)
    const uint8_t* __restrict__ nbr_val,// (N, K)
    const T* __restrict__ mu_grid_w,    // (B, N, P)
    const T* __restrict__ u_weight,     // (B, N, P)
    const T* __restrict__ x_scaled,     // (B, N, 36)
    const T* __restrict__ gcoeff_reg,   // (B, N, 3, 36)
    const T* __restrict__ hcoeff_reg,   // (B, N, 6, 16)
    double* __restrict__ hvp_c_f64,     // (B, N, 3)
    int B, int N, int P, int K, T eta) {
    __shared__ T sm_xs[Q5];
    __shared__ T sm_gx[Q5];
    __shared__ T sm_gy[Q5];
    __shared__ T sm_gz[Q5];
    __shared__ T sm_hxc[16];
    __shared__ T sm_hyc[16];
    __shared__ T sm_hzc[16];
    __shared__ double sm_red[24];

    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;
    if (K == 0) return;

    T cix = centres[bi * 3 + 0], ciy = centres[bi * 3 + 1], ciz = centres[bi * 3 + 2];
    T dcix = dot_c[bi * 3 + 0], dciy = dot_c[bi * 3 + 1], dciz = dot_c[bi * 3 + 2];
    T Ri = radii[i];
    T inv_eta = T(1) / eta;
    T inv_eta2 = inv_eta * inv_eta;
    T upper_cut2 = (T(1) + T(0.5) * eta) * (T(1) + T(0.5) * eta);

    double hix = 0.0, hiy = 0.0, hiz = 0.0;

    int n_passes = (P + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int pass = 0; pass < n_passes; ++pass) {
        int p = pass * blockDim.x + tid;
        T px = T(0), py = T(0), pz = T(0);
        T mu_w = T(0), u_w = T(0);
        if (p < P) {
            px = cix + Ri * dirs[p * 3 + 0];
            py = ciy + Ri * dirs[p * 3 + 1];
            pz = ciz + Ri * dirs[p * 3 + 2];
            mu_w = mu_grid_w[bi * P + p];
            u_w = u_weight[bi * P + p];
        }

        // Pass 1: fi, dot_fi, num, dot_num, one_cnt, int_cnt
        T fi = T(0), dot_fi = T(0);
        T num = T(0), dot_num = T(0);
        int one_cnt = 0, int_cnt = 0;
        for (int k = 0; k < K; ++k) {
            if (!nbr_val[i * K + k]) continue;
            int j = (int)nbr_idx[i * K + k];
            int bj = b * N + j;
            if (tid < Q5) {
                sm_xs[tid] = x_scaled[bj * Q5 + tid];
                sm_gx[tid] = gcoeff_reg[((size_t)bj * 3 + 0) * Q5 + tid];
                sm_gy[tid] = gcoeff_reg[((size_t)bj * 3 + 1) * Q5 + tid];
                sm_gz[tid] = gcoeff_reg[((size_t)bj * 3 + 2) * Q5 + tid];
            }
            __syncthreads();
            if (p < P) {
                T invRj = T(1) / radii[j];
                T vx = (px - centres[bj * 3 + 0]) * invRj;
                T vy = (py - centres[bj * 3 + 1]) * invRj;
                T vz = (pz - centres[bj * 3 + 2]) * invRj;
                T r2 = vx * vx + vy * vy + vz * vz;
                if (r2 < upper_cut2) {
                    T ratio = d_sqrt(r2);
                    T chi_k, comp_k, q_k;
                    int is_one, is_int;
                    eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                    one_cnt += is_one;
                    int_cnt += is_int;
                    if (chi_k > T(0)) {
                        T dvx = (dcix - dot_c[bj * 3 + 0]) * invRj;
                        T dvy = (dciy - dot_c[bj * 3 + 1]) * invRj;
                        T dvz = (dciz - dot_c[bj * 3 + 2]) * invRj;
                        T dot_chi = T(0);
                        if (is_int) {
                            T z_arg = T(0.5) - q_k;
                            T om = T(1) - z_arg;
                            T dchi_dr = T(-30) * z_arg * z_arg * om * om * inv_eta;
                            T dr = (vx * dvx + vy * dvy + vz * dvz) / ratio;
                            dot_chi = dchi_dr * dr;
                        }
                        T pk, gxp, gyp, gzp;
                        eval_reg_l5_val_and_grad(vx, vy, vz, sm_xs, sm_gx, sm_gy, sm_gz, pk, gxp, gyp, gzp);
                        T dot_pk = gxp * dvx + gyp * dvy + gzp * dvz;
                        fi += chi_k;
                        dot_fi += dot_chi;
                        num = d_fma(chi_k, pk, num);
                        dot_num = d_fma(dot_chi, pk, d_fma(chi_k, dot_pk, dot_num));
                    }
                }
            }
            __syncthreads();
        }

        bool upper_g, active_u;
        if constexpr (sizeof(T) == 8) {
            upper_g = (fi >= T(1));
            active_u = (fi <= T(1));
        } else {
            upper_g = (one_cnt >= 2) || (one_cnt == 1 && int_cnt > 0) ||
                      (int_cnt > 1 && fi >= T(1));
            bool single_int = (one_cnt == 0 && int_cnt == 1);
            active_u = single_int || (one_cnt == 0 && int_cnt > 1 && fi <= T(1));
        }
        T g_val = upper_g ? fi : T(1);
        T inv_g = T(1) / g_val;
        T dot_g = upper_g ? dot_fi : T(0);
        T mu_g = mu_w * inv_g;
        T dot_mu_g = -(mu_g * dot_g * inv_g);
        T c_f = (active_u ? -u_w : T(0)) + (upper_g ? -(mu_g * num * inv_g) : T(0));
        T dot_c_f = upper_g ? (-(mu_g * inv_g) * (dot_num - T(2) * num * dot_g * inv_g)) : T(0);

        // Pass 2: accumulate exact 2nd-order pair HVP contributions
        for (int k = 0; k < K; ++k) {
            if (!nbr_val[i * K + k]) continue;
            int j = (int)nbr_idx[i * K + k];
            int bj = b * N + j;
            T invRj = T(1) / radii[j];
            T dvx = (dcix - dot_c[bj * 3 + 0]) * invRj;
            T dvy = (dciy - dot_c[bj * 3 + 1]) * invRj;
            T dvz = (dciz - dot_c[bj * 3 + 2]) * invRj;

            if (tid < Q5) {
                sm_xs[tid] = x_scaled[bj * Q5 + tid];
                sm_gx[tid] = gcoeff_reg[((size_t)bj * 3 + 0) * Q5 + tid];
                sm_gy[tid] = gcoeff_reg[((size_t)bj * 3 + 1) * Q5 + tid];
                sm_gz[tid] = gcoeff_reg[((size_t)bj * 3 + 2) * Q5 + tid];
            }
            if (tid < 16) {
                const T* hc = hcoeff_reg + (size_t)bj * 6 * 16;
                sm_hxc[tid] = hc[0 * 16 + tid] * dvx + hc[1 * 16 + tid] * dvy + hc[2 * 16 + tid] * dvz;
                sm_hyc[tid] = hc[1 * 16 + tid] * dvx + hc[3 * 16 + tid] * dvy + hc[4 * 16 + tid] * dvz;
                sm_hzc[tid] = hc[2 * 16 + tid] * dvx + hc[4 * 16 + tid] * dvy + hc[5 * 16 + tid] * dvz;
            }
            __syncthreads();

            double hx = 0.0, hy = 0.0, hz = 0.0;
            if (p < P) {
                T vx = (px - centres[bj * 3 + 0]) * invRj;
                T vy = (py - centres[bj * 3 + 1]) * invRj;
                T vz = (pz - centres[bj * 3 + 2]) * invRj;
                T r2 = vx * vx + vy * vy + vz * vz;
                if (r2 < upper_cut2) {
                    T ratio = d_sqrt(r2);
                    T chi_k, comp_k, q_k;
                    int is_one, is_int;
                    eval_switch_chi(ratio, eta, inv_eta, chi_k, comp_k, is_one, is_int, q_k);
                    if (chi_k > T(0)) {
                        T pk, gxp, gyp, gzp, hxp, hyp, hzp;
                        eval_reg_l5_val_grad_hvp(
                            vx, vy, vz, sm_xs, sm_gx, sm_gy, sm_gz,
                            sm_hxc, sm_hyc, sm_hzc,
                            pk, gxp, gyp, gzp, hxp, hyp, hzp);
                        T dot_pk = gxp * dvx + gyp * dvy + gzp * dvz;
                        T A_k = T(0), dot_A_k = T(0), dot_chi = T(0);
                        if (is_int) {
                            T z_arg = T(0.5) - q_k;
                            T om = T(1) - z_arg;
                            T dchi = T(-30) * z_arg * z_arg * om * om * inv_eta;
                            T d2chi = T(60) * z_arg * om * (T(1) - T(2) * z_arg) * inv_eta2;
                            T inv_r = T(1) / ratio;
                            T dr = (vx * dvx + vy * dvy + vz * dvz) * inv_r;
                            dot_chi = dchi * dr;
                            T M_k = c_f + mu_g * pk;
                            T dot_M_k = dot_c_f + dot_mu_g * pk + mu_g * dot_pk;
                            A_k = M_k * dchi * inv_r;
                            dot_A_k = (dot_M_k * dchi + M_k * d2chi * dr) * inv_r - A_k * (dr * inv_r);
                        }
                        T B_k = mu_g * chi_k;
                        T dot_B_k = dot_mu_g * chi_k + mu_g * dot_chi;
                        hx = (double)((dot_A_k * vx + A_k * dvx + dot_B_k * gxp + B_k * hxp) * invRj);
                        hy = (double)((dot_A_k * vy + A_k * dvy + dot_B_k * gyp + B_k * hyp) * invRj);
                        hz = (double)((dot_A_k * vz + A_k * dvz + dot_B_k * gzp + B_k * hzp) * invRj);
                    }
                }
            }
            double sx = 0.0, sy = 0.0, sz = 0.0;
            block_reduce_sum3<double>(hx, hy, hz, sm_red, sx, sy, sz);
            if (tid == 0 && (sx != 0.0 || sy != 0.0 || sz != 0.0)) {
                hix += sx; hiy += sy; hiz += sz;
                atomicAdd(&hvp_c_f64[bj * 3 + 0], -sx);
                atomicAdd(&hvp_c_f64[bj * 3 + 1], -sy);
                atomicAdd(&hvp_c_f64[bj * 3 + 2], -sz);
            }
            __syncthreads();
        }
    }

    if (tid == 0 && (hix != 0.0 || hiy != 0.0 || hiz != 0.0)) {
        atomicAdd(&hvp_c_f64[bi * 3 + 0], hix);
        atomicAdd(&hvp_c_f64[bi * 3 + 1], hiy);
        atomicAdd(&hvp_c_f64[bi * 3 + 2], hiz);
    }
}

// ============================================================================
// Pinned Host Workspace Cache (eliminates cudaHostAlloc overhead!)
// ============================================================================
struct PinnedScratch {
    double* ptr = nullptr;
    size_t cap = 0;
    void ensure(size_t n) {
        if (n > cap) {
            if (ptr) cudaFreeHost(ptr);
            size_t new_cap = std::max(n, (size_t)4096);
            cudaHostAlloc(&ptr, new_cap * sizeof(double), cudaHostAllocDefault);
            cap = new_cap;
        }
    }
    ~PinnedScratch() {
        if (ptr) cudaFreeHost(ptr);
    }
};

static thread_local PinnedScratch g_pinned;

// ============================================================================
// C++ GPU-Resident Right-Preconditioned Batched CGS2 GMRES
// (GPU-resident Givens + backsub + residual certification -> minimal host syncs!)
// ============================================================================
// d_gmres_aux layout (double):
//   [0 .. B*(restart+1)*restart)               : d_R
//   [+ B*restart)                              : d_cs
//   [+ B*restart)                              : d_sn
//   [+ B*(restart+1))                          : d_g
//   [+ B)                                      : d_rhs_norm
// Total doubles needed: B * (restart*restart + 4*restart + 2)  (for restart=40: 1762 * B doubles!)
template <typename T, typename MatvecFn, typename PrecondFn, typename FinalMatvecFn>
int gmres_cgs2_solve_gpu(
    MatvecFn&& matvec,
    PrecondFn&& precond,
    FinalMatvecFn&& final_matvec,
    const T* rhs,            // (B, D)
    const T* x0_init,        // optional (B, D) warm-start guess or nullptr
    T* x_out,                // (B, D)
    double* d_res_out,       // (B,) GPU output relative residual
    T* V_buf,                // ((restart + 1), B, D)
    T* z_buf,                // (B, D)
    T* w_buf,                // (B, D)
    double* d_h1,            // (B * restart)
    double* d_h2,            // (B * restart)
    double* d_col,           // (B * (restart + 1))
    double* d_y_sol,         // (B * restart)
    double* d_gmres_aux,     // GPU Hessenberg/Givens/g/rhs_norm workspace
    int32_t* d_conv,         // (2,) abort flag and converged member count
    int B, int D, double tol, double res_inv_scale,
    int restart, int max_restarts,
    int check_start, int check_stride,
    cudaStream_t stream) {
    size_t bd = (size_t)B * D;
    int R_stride = restart + 1;
    double* d_R = d_gmres_aux;
    double* d_cs = d_R + (size_t)B * R_stride * restart;
    double* d_sn = d_cs + (size_t)B * restart;
    double* d_g = d_sn + (size_t)B * restart;
    double* d_rhs_norm = d_g + (size_t)B * R_stride;

    g_pinned.ensure(64);
    int32_t* h_conv = (int32_t*)g_pinned.ptr;

    int total_iters = 0;
    int grid_d = (D + 255) / 256;
    dim3 grid_bd(grid_d, B);

    bool has_warm = (x0_init != nullptr);
    if (has_warm) {
        cudaMemcpyAsync(x_out, x0_init, bd * sizeof(T), cudaMemcpyDeviceToDevice, stream);
    }

    for (int cycle = 0; cycle < max_restarts; ++cycle) {
        if (cycle == 0 && !has_warm) {
            gmres_init_v0_cold_kernel<T><<<B, 256, 0, stream>>>(
                rhs, x_out, V_buf, d_rhs_norm, d_g, B, D, R_stride);
        } else {
            matvec(x_out, w_buf);
            gmres_init_v0_warm_kernel<T><<<B, 256, 0, stream>>>(
                rhs, w_buf, x_out, V_buf, d_rhs_norm, d_g, B, D, R_stride,
                (cycle == 0) ? 1 : 0);
        }

        int m_done = 0;
        bool converged = false;
        int eff_check_start = (cycle == 0 && has_warm) ? std::min(check_start, 2) : check_start;
        int eff_stride = (cycle == 0 && has_warm) ? std::min(check_stride, 2) : check_stride;

        for (int j = 0; j < restart; ++j) {
            int nc = j + 1;
            const T* vj = V_buf + (size_t)j * bd;
            precond(vj, z_buf);
            matvec(z_buf, w_buf);

            bool should_check =
                (nc == restart) ||
                (nc >= eff_check_start && ((nc - eff_check_start) % eff_stride == 0));

            if (should_check) {
                cudaMemsetAsync(d_conv, 0, 2 * sizeof(int32_t), stream);
            }
            // Extra launches only pay off for long FP32 vectors. Each
            // stream-ordered projection must finish before the next dot pass.
            if (sizeof(T) == 4 && D >= 4096) {
                for (int pass = 0; pass < 2; ++pass) {
                    double* h = pass == 0 ? d_h1 : d_h2;
                    arnoldi_dots_kernel<T><<<dim3(B, nc), 32, 0, stream>>>(
                        V_buf, w_buf, h, B, D, restart);
                    arnoldi_project_kernel<T><<<grid_bd, 256, 0, stream>>>(
                        V_buf, w_buf, h, B, D, nc, restart);
                }
                arnoldi_cgs2_givens_step_kernel<T, true><<<B, 512, 0, stream>>>(
                    V_buf, w_buf, d_rhs_norm, d_R, d_cs, d_sn, d_g, d_conv,
                    B, D, j, restart, tol, d_h1, d_h2);
            } else {
                arnoldi_cgs2_givens_step_kernel<T><<<B, 512, 0, stream>>>(
                    V_buf, w_buf, d_rhs_norm, d_R, d_cs, d_sn, d_g, d_conv,
                    B, D, j, restart, tol);
            }

            m_done = nc;
            total_iters += 1;

            if (should_check) {
                cudaMemcpyAsync(h_conv, d_conv, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                if (h_conv[0] != 0 || h_conv[1] >= B) {
                    converged = true;
                    break;
                }
            }
        }

        // GPU back-substitution + combine (ZERO H2D copy of y_sol!)
        gmres_backsub_kernel<<<1, 32, 0, stream>>>(d_R, d_g, d_y_sol, B, m_done, restart);
        gmres_combine_kernel<<<grid_bd, 256, 0, stream>>>(V_buf, d_y_sol, w_buf, B, D, m_done);
        precond(w_buf, z_buf);
        vec_add_inplace_kernel<<<(int)((bd + 255) / 256), 256, 0, stream>>>(x_out, z_buf, (int)bd);

        if (converged) break;
    }

    // Certify true relative residual on GPU (no host sync here; caller syncs once at pipeline end!)
    final_matvec(x_out, w_buf);
    gmres_certify_res_kernel<T><<<B, 256, 0, stream>>>(
        rhs, w_buf, d_rhs_norm, d_res_out, B, D, res_inv_scale);
    return total_iters;
}

// ============================================================================
// High-level templated Overlap-Table, Primal & Adjoint+Grad Pipelines
// ============================================================================
template <typename T>
int run_build_overlap_tables(
    const T* centres, const T* radii,
    int64_t* raw_nbr_idx, uint8_t* raw_nbr_val,
    int64_t* raw_rev_idx, uint8_t* raw_rev_val,
    int32_t* d_meta,
    int32_t* h_meta_out, // (3,) -> [k_fwd, k_rev, coincident]
    int B, int N, double eta, double safety_bohr,
    cudaStream_t stream) {
    if (N <= 1) {
        h_meta_out[0] = 0;
        h_meta_out[1] = 0;
        h_meta_out[2] = 0;
        return 0;
    }
    size_t nn = (size_t)N * N;
    cudaMemsetAsync(raw_nbr_val, 0, nn * sizeof(uint8_t), stream);
    cudaMemsetAsync(raw_rev_val, 0, nn * sizeof(uint8_t), stream);
    cudaMemsetAsync(d_meta, 0, 3 * sizeof(int32_t), stream);
    build_overlap_tables_kernel<T><<<N, 256, 0, stream>>>(
        centres, radii, raw_nbr_idx, raw_nbr_val, raw_rev_idx, raw_rev_val,
        d_meta, B, N, (T)eta, (T)safety_bohr);
    cudaMemcpyAsync(h_meta_out, d_meta, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    return (int)cudaGetLastError();
}

template <typename T>
int run_primal_pipeline(
    const T* centres, const T* radii, const T* dirs, const T* weights,
    const T* design, const T* single_scale, const T* double_scale,
    const T* charges, const T* dipoles,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const T* v0_init, const T* x_init, // optional warm-start guesses or nullptr
    T* ui_out, T* inv_norm_out, int32_t* exp_idx_out, int32_t* n_exp_out,
    T* flat_xyz_out, int32_t* flat_atom_out, int32_t* flat_p_out,
    int32_t* flat_off_out, int32_t* flat_cnt_out,
    T* d_diag_out, T* lu_f_out, int32_t* lu_p_out,
    T* phi_out, T* b_out, T* v0_out, T* y_out, T* x_out, T* f_tot_out,
    T* work_V, T* work_z, T* work_w, T* work_rhs, T* work_ugrid,
    uint32_t* work_act_pk, T* work_act_chi,
    int32_t* work_act_off, int32_t* work_act_cnt, int32_t* work_act_meta,
    double* d_h1, double* d_h2, double* d_col, double* d_ysol,
    double* d_gmres_aux, double* d_res_buf,
    int32_t* d_topo_flags,       // (8,) [0..5]=topo/lu, [6..7]=conv
    int32_t* h_topo_flags_out,   // (6,) host
    double* h_reps_res_out,      // (B,) host
    double* h_l_res_out,         // (B,) host
    int B, int N, int P, int K, int act_cap,
    double eta, double dielectric, double solve_tol, double topo_margin, int check_topo,
    cudaStream_t stream) {
    int BN = B * N;
    int D = N * Q5;
    size_t bd = (size_t)B * D;
    T gamma_eps = (T)(2.0 * PI_D * (dielectric + 1.0) / (dielectric - 1.0));
    T c_shift = (T)(4.0 * PI_D / (dielectric - 1.0));
    dim3 grid_flat((N * P + 255) / 256, B);

    // 1. Setup: overlap partition + exposed compaction + D_diag + 36x36 LU
    cudaMemsetAsync(d_topo_flags, 0, 8 * sizeof(int32_t), stream);
    cudaMemsetAsync(flat_cnt_out, 0, (size_t)B * sizeof(int32_t), stream);
    overlap_setup_l5_kernel<T><<<BN, 256, 0, stream>>>(
        centres, radii, dirs, weights, design, single_scale,
        nbr_idx, nbr_val,
        ui_out, inv_norm_out, exp_idx_out, n_exp_out,
        d_diag_out, lu_f_out, lu_p_out, d_topo_flags,
        B, N, P, K, (T)eta, gamma_eps, (T)topo_margin, check_topo);

    // 1b. Build flat exposed node buffers for 100%-occupancy R_eps, R_eps^T and 2-pass grads
    build_flat_exposed_kernel<T><<<BN, 256, 0, stream>>>(
        centres, radii, dirs, exp_idx_out, n_exp_out,
        flat_xyz_out, flat_atom_out, flat_p_out, flat_off_out, flat_cnt_out,
        B, N, P);

    // 2. Point-source Phi + RHS b = -Y^T (w * u * Phi)
    point_source_phi_rhs_kernel<T><<<BN, 256, 0, stream>>>(
        centres, radii, dirs, weights, design, ui_out, charges, dipoles,
        phi_out, b_out, B, N, P);

    // 3. Solve R_eps v0 = -c_shift * b (no mid-pipeline topo sync; checked at end!)
    vec_scale_kernel<T><<<(int)((bd + 255) / 256), 256, 0, stream>>>(
        -c_shift, b_out, work_rhs, (int)bd);

    double solver_target = std::min(0.25 * solve_tol, (sizeof(T) == 4) ? 1.0e-6 : 1.0e-13);
    double scale_eps = 0.5 * (dielectric - 1.0);
    double tol_v0 = solver_target * std::min(std::max(scale_eps * 0.25, 0.1), (sizeof(T) == 4) ? 4.0 : 1.0);
    double inv_scale_eps = (scale_eps > 1.0) ? (1.0 / scale_eps) : 1.0;

    auto apply_reps = [&](const T* in, T* out) {
        apply_R_eps_offdiag_flat_l5_kernel<T><<<grid_flat, 256, 0, stream>>>(
            centres, radii, double_scale, flat_xyz_out, flat_atom_out, flat_cnt_out,
            in, work_ugrid, B, N, P);
        finish_R_eps_y_l5_kernel<T><<<BN, 128, 0, stream>>>(
            weights, design, single_scale, ui_out, exp_idx_out, n_exp_out, flat_off_out,
            d_diag_out, in, work_ugrid, out, nullptr, B, N, P, gamma_eps);
    };
    // Final certification matvec ALSO computes f_tot_out in the same pass (saves 1 full R_eps matvec!)
    auto apply_reps_with_ftot = [&](const T* in, T* out) {
        apply_R_eps_offdiag_flat_l5_kernel<T><<<grid_flat, 256, 0, stream>>>(
            centres, radii, double_scale, flat_xyz_out, flat_atom_out, flat_cnt_out,
            in, work_ugrid, B, N, P);
        finish_R_eps_y_l5_kernel<T><<<BN, 128, 0, stream>>>(
            weights, design, single_scale, ui_out, exp_idx_out, n_exp_out, flat_off_out,
            d_diag_out, in, work_ugrid, out, f_tot_out, B, N, P, gamma_eps);
    };
    auto precond_reps = [&](const T* in, T* out) {
        precond_lu36_kernel<T, false><<<BN, 64, 0, stream>>>(
            lu_f_out, lu_p_out, in, out, BN);
    };

    int restart = 40;
    int chk_reps_start = (sizeof(T) == 4) ? 5 : 12;
    int chk_l_start = (sizeof(T) == 4) ? 9 : 20;
    int32_t* d_conv = d_topo_flags + 6;
    double* d_reps_res = d_res_buf;
    double* d_l_res = d_res_buf + B;

    gmres_cgs2_solve_gpu<T>(
        apply_reps, precond_reps, apply_reps_with_ftot,
        work_rhs, v0_init, v0_out, d_reps_res,
        work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv,
        B, D, tol_v0, inv_scale_eps, restart, 4, chk_reps_start, 3, stream);

    // y = b + v0 (f_tot_out is already populated by apply_reps_with_ftot!)
    vec_axpby_kernel<T><<<(int)((bd + 255) / 256), 256, 0, stream>>>(
        T(1), b_out, T(1), v0_out, y_out, (int)bd);

    // 4. Solve L x = y (sparse active-chi CSR when 0 < K <= 48, exact dense fallback!)
    bool use_sparse_L = (K > 0 && K <= 48 && act_cap > 0);
    if (use_sparse_L) {
        cudaMemsetAsync(work_act_meta, 0, 2 * sizeof(int32_t), stream);
        build_active_chi_fwd_kernel<T><<<BN, 256, 0, stream>>>(
            centres, radii, dirs, nbr_idx, nbr_val,
            work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
            B, N, P, K, act_cap, (T)eta);
    }
    auto apply_L = [&](const T* in, T* out) {
        if (use_sparse_L) {
            apply_L_sparse_l5_kernel<T><<<BN, 256, 0, stream>>>(
                centres, radii, dirs, weights, design, single_scale,
                nbr_idx, nbr_val, inv_norm_out,
                work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                in, out, B, N, P, K, (T)eta);
        } else {
            apply_L_l5_kernel<T><<<BN, 256, 0, stream>>>(
                centres, radii, dirs, weights, design, single_scale,
                nbr_idx, nbr_val, inv_norm_out, in, out, B, N, P, K, (T)eta);
        }
    };
    auto precond_L = [&](const T* in, T* out) {
        precond_diag_kernel<T><<<(int)((bd + 255) / 256), 256, 0, stream>>>(
            single_scale, in, out, (int)bd);
    };

    gmres_cgs2_solve_gpu<T>(
        apply_L, precond_L, apply_L,
        y_out, x_init, x_out, d_l_res,
        work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv,
        B, D, solver_target, 1.0, restart, 4, chk_l_start, 3, stream);

    // Single final D2H sync for topo_flags + both residuals!
    cudaMemcpyAsync(h_topo_flags_out, d_topo_flags, 6 * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_reps_res_out, d_reps_res, (size_t)B * sizeof(double),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_l_res_out, d_l_res, (size_t)B * sizeof(double),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    return (int)cudaGetLastError();
}

template <typename T>
int run_adjoint_pipeline(
    const T* centres, const T* radii, const T* dirs, const T* weights,
    const T* design, const T* single_scale, const T* double_scale,
    const int64_t* rev_idx, const uint8_t* rev_val,
    const T* ui, const T* inv_norm, const int32_t* exp_idx, const int32_t* n_exp,
    const T* flat_xyz, const int32_t* flat_atom, const int32_t* flat_off, const int32_t* flat_cnt,
    const T* d_diag, const T* lu_f, const int32_t* lu_p,
    const T* rhs_mu, // (B, N, 36) = 0.5 * scale_b * psi
    const T* mu_init, const T* lam_init, // optional warm-start guesses or nullptr
    T* mu_out, T* lam_out, T* alpha_out,
    T* work_V, T* work_z, T* work_w, T* work_ugrid,
    uint32_t* work_act_pk, T* work_act_chi,
    int32_t* work_act_off, int32_t* work_act_cnt, int32_t* work_act_meta,
    double* d_h1, double* d_h2, double* d_col, double* d_ysol,
    double* d_gmres_aux, double* d_res_buf, int32_t* d_conv,
    double* h_mu_res_out, double* h_lam_res_out,
    int B, int N, int P, int Kr, int act_cap,
    double eta, double dielectric, double solve_tol,
    cudaStream_t stream) {
    int BN = B * N;
    int D = N * Q5;
    size_t bd = (size_t)B * D;
    T gamma_eps = (T)(2.0 * PI_D * (dielectric + 1.0) / (dielectric - 1.0));
    T c_shift = (T)(4.0 * PI_D / (dielectric - 1.0));
    double solver_target = std::min(0.25 * solve_tol, (sizeof(T) == 4) ? 1.0e-6 : 1.0e-13);

    // 1. Solve L^T mu = rhs_mu (sparse active-chi CSR when Kr > 0, exact fallback!)
    bool use_sparse_LT = (Kr > 0 && act_cap > 0);
    if (use_sparse_LT) {
        cudaMemsetAsync(work_act_meta, 0, 2 * sizeof(int32_t), stream);
        build_active_chi_rev_kernel<T><<<BN, 256, 0, stream>>>(
            centres, radii, dirs, rev_idx, rev_val,
            work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
            B, N, P, Kr, act_cap, (T)eta);
    }
    auto apply_LT = [&](const T* in, T* out) {
        project_LT_grid_kernel<T><<<BN, 256, 0, stream>>>(
            weights, design, inv_norm, in, work_ugrid, B, N, P);
        if (use_sparse_LT) {
            apply_LT_sparse_l5_kernel<T><<<BN, 256, 0, stream>>>(
                centres, radii, dirs, single_scale, rev_idx, rev_val,
                work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                in, work_ugrid, out, B, N, P, Kr, (T)eta);
        } else {
            apply_LT_l5_kernel<T><<<BN, 256, 0, stream>>>(
                centres, radii, dirs, single_scale, rev_idx, rev_val,
                in, work_ugrid, out, B, N, P, Kr, (T)eta);
        }
    };
    auto precond_L = [&](const T* in, T* out) {
        precond_diag_kernel<T><<<(int)((bd + 255) / 256), 256, 0, stream>>>(
            single_scale, in, out, (int)bd);
    };

    int restart = 40;
    int chk_reps_start = (sizeof(T) == 4) ? 5 : 12;
    int chk_l_start = (sizeof(T) == 4) ? 9 : 20;
    double* d_mu_res = d_res_buf;
    double* d_lam_res = d_res_buf + B;

    gmres_cgs2_solve_gpu<T>(
        apply_LT, precond_L, apply_LT,
        rhs_mu, mu_init, mu_out, d_mu_res,
        work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv,
        B, D, solver_target, 1.0, restart, 4, chk_l_start, 3, stream);

    // 2. Solve R_eps^T lam = mu (100%-occupancy flat exposed nodes!)
    auto apply_reps_T = [&](const T* in, T* out) {
        project_reps_T_flat_kernel<T><<<BN, 256, 0, stream>>>(
            weights, design, ui, exp_idx, n_exp, flat_off, in, work_ugrid, B, N, P);
        apply_R_eps_T_l5_kernel<T><<<BN, 256, 0, stream>>>(
            centres, radii, double_scale, flat_xyz, flat_atom, flat_cnt, d_diag,
            in, work_ugrid, out, B, N, P, gamma_eps);
    };
    auto precond_reps_T = [&](const T* in, T* out) {
        precond_lu36_kernel<T, true><<<BN, 64, 0, stream>>>(
            lu_f, lu_p, in, out, BN);
    };

    gmres_cgs2_solve_gpu<T>(
        apply_reps_T, precond_reps_T, apply_reps_T,
        mu_out, lam_init, lam_out, d_lam_res,
        work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv,
        B, D, solver_target, 1.0, restart, 4, chk_reps_start, 3, stream);

    // 3. Exact algebraic identity: alpha = R_inf^T lam = mu - c_shift * lam
    vec_axpby_kernel<T><<<(int)((bd + 255) / 256), 256, 0, stream>>>(
        T(1), mu_out, -c_shift, lam_out, alpha_out, (int)bd);

    // Single final D2H sync for both adjoint residuals!
    cudaMemcpyAsync(h_mu_res_out, d_mu_res, (size_t)B * sizeof(double),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_lam_res_out, d_lam_res, (size_t)B * sizeof(double),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    return (int)cudaGetLastError();
}

template <typename T>
int run_first_order_grads_fused(
    const T* centres, const T* radii, const T* dirs, const T* weights,
    const T* design, const T* single_scale, const T* double_scale,
    const T* dreg, const T* dirr,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const int32_t* exp_idx, const int32_t* n_exp,
    const T* flat_xyz, const int32_t* flat_atom, const int32_t* flat_p, const int32_t* flat_cnt,
    const T* charges, const T* dipoles,
    const T* ui, const T* phi, const T* f_tot,
    const T* x_in, const T* v0_in, const T* mu_in, const T* lam_in, const T* alpha_in,
    T* work_mu_grid_w, T* work_u_weight, T* work_a_weight, T* work_lam_grid,
    T* work_x_scaled, T* work_gcoeff_reg, T* work_gcoeff_irr,
    double* gc_f64, double* gq_f64, double* gd_f64,
    int B, int N, int P, int K, double eta,
    cudaStream_t stream) {
    int BN = B * N;
    cudaMemsetAsync(gc_f64, 0, (size_t)BN * 3 * sizeof(double), stream);

    // 0. Fused prep kernel (replaces 11 PyTorch ops -> 1 single 0.02 ms kernel!)
    grad_prep_l5_kernel<T><<<BN, 256, 0, stream>>>(
        design, weights, single_scale, double_scale, dreg, dirr,
        ui, phi, f_tot, x_in, v0_in, mu_in, lam_in, alpha_in,
        work_mu_grid_w, work_u_weight, work_a_weight, work_lam_grid,
        work_x_scaled, work_gcoeff_reg, work_gcoeff_irr, B, N, P);

    if (K > 0) {
        overlap_grad_l5_kernel<T><<<BN, 256, 0, stream>>>(
            centres, radii, dirs, nbr_idx, nbr_val,
            work_mu_grid_w, work_u_weight, work_x_scaled, work_gcoeff_reg, gc_f64,
            B, N, P, K, (T)eta);
    }
    // 100%-occupancy 2-pass point-source & off-diagonal D gradients!
    dim3 grid_flat((N * P + 255) / 256, B);
    point_source_bwd_i_flat_kernel<T><<<grid_flat, 256, 0, stream>>>(
        centres, charges, dipoles, work_a_weight, flat_xyz, flat_atom, flat_p, flat_cnt,
        gc_f64, B, N, P);
    point_source_bwd_j_kernel<T><<<BN, 256, 0, stream>>>(
        centres, charges, dipoles, work_a_weight, flat_xyz, flat_atom, flat_p, flat_cnt,
        gc_f64, gq_f64, gd_f64, B, N, P);
    d_offdiag_grad_i_flat_l5_kernel<T><<<grid_flat, 256, 0, stream>>>(
        centres, radii, work_lam_grid, flat_xyz, flat_atom, flat_p, flat_cnt, work_gcoeff_irr,
        gc_f64, B, N, P);
    d_offdiag_grad_j_l5_kernel<T><<<BN, 256, 0, stream>>>(
        centres, radii, work_lam_grid, flat_xyz, flat_atom, flat_p, flat_cnt, work_gcoeff_irr,
        gc_f64, B, N, P);

    return (int)cudaGetLastError();
}

} // anonymous namespace

// ============================================================================
// Extern "C" Public ABI
// ============================================================================
extern "C" {

// Linear-tangent part of the point-source HVP. Gather once per centre
// and once per source, with FP64 reductions and no inter-block atomics.
// The caller checks that all nonzero tangents lie on the exposed grid.
int ddpcm_point_source_bwd_f32(
    const float* centres, const float* radii, const float* dirs,
    const float* charges, const float* dipoles, const float* weight,
    const int32_t* exp_idx, const int32_t* n_exp,
    const float* flat_xyz, const int32_t* flat_atom,
    const int32_t* flat_p, const int32_t* flat_cnt, double* gc, double* gq,
    double* gd, int B, int N, int P, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    // The first gather skips fully buried spheres; the second adds to gc
    // and assigns every gq and gd component, including for an empty grid.
    cudaMemsetAsync(gc, 0, (size_t)BN * 3 * sizeof(double), st);
    point_source_bwd_i_kernel<float><<<BN, 256, 0, st>>>(
        centres, radii, dirs, charges, dipoles, weight, exp_idx, n_exp,
        gc, B, N, P);
    point_source_bwd_j_kernel<float><<<BN, 256, 0, st>>>(
        centres, charges, dipoles, weight, flat_xyz, flat_atom, flat_p,
        flat_cnt, gc, gq, gd, B, N, P);
    return (int)cudaGetLastError();
}

int ddpcm_build_overlap_tables_f32(
    const float* centres, const float* radii,
    int64_t* raw_nbr_idx, uint8_t* raw_nbr_val,
    int64_t* raw_rev_idx, uint8_t* raw_rev_val,
    int32_t* d_meta, int32_t* h_meta_out,
    int B, int N, double eta, double safety_bohr, void* stream) {
    return run_build_overlap_tables<float>(
        centres, radii, raw_nbr_idx, raw_nbr_val, raw_rev_idx, raw_rev_val,
        d_meta, h_meta_out, B, N, eta, safety_bohr, (cudaStream_t)stream);
}

int ddpcm_build_overlap_tables_f64(
    const double* centres, const double* radii,
    int64_t* raw_nbr_idx, uint8_t* raw_nbr_val,
    int64_t* raw_rev_idx, uint8_t* raw_rev_val,
    int32_t* d_meta, int32_t* h_meta_out,
    int B, int N, double eta, double safety_bohr, void* stream) {
    return run_build_overlap_tables<double>(
        centres, radii, raw_nbr_idx, raw_nbr_val, raw_rev_idx, raw_rev_val,
        d_meta, h_meta_out, B, N, eta, safety_bohr, (cudaStream_t)stream);
}

int ddpcm_compact_table(
    const int64_t* src_idx, const uint8_t* src_val,
    int64_t* dst_idx, uint8_t* dst_val,
    int N, int K, void* stream) {
    if (N > 0 && K > 0) {
        compact_table_kernel<<<N, 32, 0, (cudaStream_t)stream>>>(
            src_idx, src_val, dst_idx, dst_val, N, K);
    }
    return (int)cudaGetLastError();
}

int ddpcm_primal_solve_f32(
    const float* centres, const float* radii, const float* dirs, const float* weights,
    const float* design, const float* single_scale, const float* double_scale,
    const float* charges, const float* dipoles,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const float* v0_init, const float* x_init,
    float* ui_out, float* inv_norm_out, int32_t* exp_idx_out, int32_t* n_exp_out,
    float* flat_xyz_out, int32_t* flat_atom_out, int32_t* flat_p_out,
    int32_t* flat_off_out, int32_t* flat_cnt_out,
    float* d_diag_out, float* lu_f_out, int32_t* lu_p_out,
    float* phi_out, float* b_out, float* v0_out, float* y_out, float* x_out, float* f_tot_out,
    float* work_V, float* work_z, float* work_w, float* work_rhs, float* work_ugrid,
    uint32_t* work_act_pk, float* work_act_chi,
    int32_t* work_act_off, int32_t* work_act_cnt, int32_t* work_act_meta,
    double* d_h1, double* d_h2, double* d_col, double* d_ysol,
    double* d_gmres_aux, double* d_res_buf,
    int32_t* d_topo_flags, int32_t* h_topo_flags_out,
    double* h_reps_res_out, double* h_l_res_out,
    int B, int N, int P, int K, int act_cap,
    double eta, double dielectric, double solve_tol, double topo_margin, int check_topo,
    void* stream) {
    return run_primal_pipeline<float>(
        centres, radii, dirs, weights, design, single_scale, double_scale,
        charges, dipoles, nbr_idx, nbr_val, v0_init, x_init,
        ui_out, inv_norm_out, exp_idx_out, n_exp_out,
        flat_xyz_out, flat_atom_out, flat_p_out, flat_off_out, flat_cnt_out,
        d_diag_out, lu_f_out, lu_p_out,
        phi_out, b_out, v0_out, y_out, x_out, f_tot_out,
        work_V, work_z, work_w, work_rhs, work_ugrid,
        work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
        d_h1, d_h2, d_col, d_ysol,
        d_gmres_aux, d_res_buf, d_topo_flags, h_topo_flags_out, h_reps_res_out, h_l_res_out,
        B, N, P, K, act_cap, eta, dielectric, solve_tol, topo_margin, check_topo,
        (cudaStream_t)stream);
}

int ddpcm_primal_solve_f64(
    const double* centres, const double* radii, const double* dirs, const double* weights,
    const double* design, const double* single_scale, const double* double_scale,
    const double* charges, const double* dipoles,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const double* v0_init, const double* x_init,
    double* ui_out, double* inv_norm_out, int32_t* exp_idx_out, int32_t* n_exp_out,
    double* flat_xyz_out, int32_t* flat_atom_out, int32_t* flat_p_out,
    int32_t* flat_off_out, int32_t* flat_cnt_out,
    double* d_diag_out, double* lu_f_out, int32_t* lu_p_out,
    double* phi_out, double* b_out, double* v0_out, double* y_out, double* x_out, double* f_tot_out,
    double* work_V, double* work_z, double* work_w, double* work_rhs, double* work_ugrid,
    uint32_t* work_act_pk, double* work_act_chi,
    int32_t* work_act_off, int32_t* work_act_cnt, int32_t* work_act_meta,
    double* d_h1, double* d_h2, double* d_col, double* d_ysol,
    double* d_gmres_aux, double* d_res_buf,
    int32_t* d_topo_flags, int32_t* h_topo_flags_out,
    double* h_reps_res_out, double* h_l_res_out,
    int B, int N, int P, int K, int act_cap,
    double eta, double dielectric, double solve_tol, double topo_margin, int check_topo,
    void* stream) {
    return run_primal_pipeline<double>(
        centres, radii, dirs, weights, design, single_scale, double_scale,
        charges, dipoles, nbr_idx, nbr_val, v0_init, x_init,
        ui_out, inv_norm_out, exp_idx_out, n_exp_out,
        flat_xyz_out, flat_atom_out, flat_p_out, flat_off_out, flat_cnt_out,
        d_diag_out, lu_f_out, lu_p_out,
        phi_out, b_out, v0_out, y_out, x_out, f_tot_out,
        work_V, work_z, work_w, work_rhs, work_ugrid,
        work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
        d_h1, d_h2, d_col, d_ysol,
        d_gmres_aux, d_res_buf, d_topo_flags, h_topo_flags_out, h_reps_res_out, h_l_res_out,
        B, N, P, K, act_cap, eta, dielectric, solve_tol, topo_margin, check_topo,
        (cudaStream_t)stream);
}

int ddpcm_adjoint_solve_f32(
    const float* centres, const float* radii, const float* dirs, const float* weights,
    const float* design, const float* single_scale, const float* double_scale,
    const int64_t* rev_idx, const uint8_t* rev_val,
    const float* ui, const float* inv_norm, const int32_t* exp_idx, const int32_t* n_exp,
    const float* flat_xyz, const int32_t* flat_atom, const int32_t* flat_off, const int32_t* flat_cnt,
    const float* d_diag, const float* lu_f, const int32_t* lu_p,
    const float* rhs_mu, const float* mu_init, const float* lam_init,
    float* mu_out, float* lam_out, float* alpha_out,
    float* work_V, float* work_z, float* work_w, float* work_ugrid,
    uint32_t* work_act_pk, float* work_act_chi,
    int32_t* work_act_off, int32_t* work_act_cnt, int32_t* work_act_meta,
    double* d_h1, double* d_h2, double* d_col, double* d_ysol,
    double* d_gmres_aux, double* d_res_buf, int32_t* d_conv,
    double* h_mu_res_out, double* h_lam_res_out,
    int B, int N, int P, int Kr, int act_cap,
    double eta, double dielectric, double solve_tol, void* stream) {
    return run_adjoint_pipeline<float>(
        centres, radii, dirs, weights, design, single_scale, double_scale,
        rev_idx, rev_val, ui, inv_norm, exp_idx, n_exp,
        flat_xyz, flat_atom, flat_off, flat_cnt,
        d_diag, lu_f, lu_p,
        rhs_mu, mu_init, lam_init, mu_out, lam_out, alpha_out,
        work_V, work_z, work_w, work_ugrid,
        work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
        d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_res_buf, d_conv,
        h_mu_res_out, h_lam_res_out,
        B, N, P, Kr, act_cap, eta, dielectric, solve_tol, (cudaStream_t)stream);
}

int ddpcm_adjoint_solve_f64(
    const double* centres, const double* radii, const double* dirs, const double* weights,
    const double* design, const double* single_scale, const double* double_scale,
    const int64_t* rev_idx, const uint8_t* rev_val,
    const double* ui, const double* inv_norm, const int32_t* exp_idx, const int32_t* n_exp,
    const double* flat_xyz, const int32_t* flat_atom, const int32_t* flat_off, const int32_t* flat_cnt,
    const double* d_diag, const double* lu_f, const int32_t* lu_p,
    const double* rhs_mu, const double* mu_init, const double* lam_init,
    double* mu_out, double* lam_out, double* alpha_out,
    double* work_V, double* work_z, double* work_w, double* work_ugrid,
    uint32_t* work_act_pk, double* work_act_chi,
    int32_t* work_act_off, int32_t* work_act_cnt, int32_t* work_act_meta,
    double* d_h1, double* d_h2, double* d_col, double* d_ysol,
    double* d_gmres_aux, double* d_res_buf, int32_t* d_conv,
    double* h_mu_res_out, double* h_lam_res_out,
    int B, int N, int P, int Kr, int act_cap,
    double eta, double dielectric, double solve_tol, void* stream) {
    return run_adjoint_pipeline<double>(
        centres, radii, dirs, weights, design, single_scale, double_scale,
        rev_idx, rev_val, ui, inv_norm, exp_idx, n_exp,
        flat_xyz, flat_atom, flat_off, flat_cnt,
        d_diag, lu_f, lu_p,
        rhs_mu, mu_init, lam_init, mu_out, lam_out, alpha_out,
        work_V, work_z, work_w, work_ugrid,
        work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
        d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_res_buf, d_conv,
        h_mu_res_out, h_lam_res_out,
        B, N, P, Kr, act_cap, eta, dielectric, solve_tol, (cudaStream_t)stream);
}

int ddpcm_first_order_grads_fused_f32(
    const float* centres, const float* radii, const float* dirs, const float* weights,
    const float* design, const float* single_scale, const float* double_scale,
    const float* dreg, const float* dirr,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const int32_t* exp_idx, const int32_t* n_exp,
    const float* flat_xyz, const int32_t* flat_atom, const int32_t* flat_p, const int32_t* flat_cnt,
    const float* charges, const float* dipoles,
    const float* ui, const float* phi, const float* f_tot,
    const float* x_in, const float* v0_in, const float* mu_in, const float* lam_in, const float* alpha_in,
    float* work_mu_grid_w, float* work_u_weight, float* work_a_weight, float* work_lam_grid,
    float* work_x_scaled, float* work_gcoeff_reg, float* work_gcoeff_irr,
    double* gc_f64, double* gq_f64, double* gd_f64,
    int B, int N, int P, int K, double eta, void* stream) {
    return run_first_order_grads_fused<float>(
        centres, radii, dirs, weights, design, single_scale, double_scale, dreg, dirr,
        nbr_idx, nbr_val, exp_idx, n_exp, flat_xyz, flat_atom, flat_p, flat_cnt,
        charges, dipoles, ui, phi, f_tot, x_in, v0_in, mu_in, lam_in, alpha_in,
        work_mu_grid_w, work_u_weight, work_a_weight, work_lam_grid,
        work_x_scaled, work_gcoeff_reg, work_gcoeff_irr,
        gc_f64, gq_f64, gd_f64, B, N, P, K, eta, (cudaStream_t)stream);
}

int ddpcm_first_order_grads_fused_f64(
    const double* centres, const double* radii, const double* dirs, const double* weights,
    const double* design, const double* single_scale, const double* double_scale,
    const double* dreg, const double* dirr,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const int32_t* exp_idx, const int32_t* n_exp,
    const double* flat_xyz, const int32_t* flat_atom, const int32_t* flat_p, const int32_t* flat_cnt,
    const double* charges, const double* dipoles,
    const double* ui, const double* phi, const double* f_tot,
    const double* x_in, const double* v0_in, const double* mu_in, const double* lam_in, const double* alpha_in,
    double* work_mu_grid_w, double* work_u_weight, double* work_a_weight, double* work_lam_grid,
    double* work_x_scaled, double* work_gcoeff_reg, double* work_gcoeff_irr,
    double* gc_f64, double* gq_f64, double* gd_f64,
    int B, int N, int P, int K, double eta, void* stream) {
    return run_first_order_grads_fused<double>(
        centres, radii, dirs, weights, design, single_scale, double_scale, dreg, dirr,
        nbr_idx, nbr_val, exp_idx, n_exp, flat_xyz, flat_atom, flat_p, flat_cnt,
        charges, dipoles, ui, phi, f_tot, x_in, v0_in, mu_in, lam_in, alpha_in,
        work_mu_grid_w, work_u_weight, work_a_weight, work_lam_grid,
        work_x_scaled, work_gcoeff_reg, work_gcoeff_irr,
        gc_f64, gq_f64, gd_f64, B, N, P, K, eta, (cudaStream_t)stream);
}

// Generic linear solve using native CUDA C++ R_eps / R_eps^T / L / L^T (used by 2nd-order HVP!)
int ddpcm_linear_solve_f32(
    int op_kind, // 0=R_eps, 1=R_eps^T, 2=L, 3=L^T
    const float* centres, const float* radii, const float* dirs, const float* weights,
    const float* design, const float* single_scale, const float* double_scale,
    const int64_t* idx_tbl, const uint8_t* val_tbl,
    const float* ui, const float* inv_norm, const int32_t* exp_idx, const int32_t* n_exp,
    const float* flat_xyz, const int32_t* flat_atom, const int32_t* flat_off, const int32_t* flat_cnt,
    const float* d_diag, const float* lu_f, const int32_t* lu_p,
    const float* rhs, float* x_out,
    float* work_V, float* work_z, float* work_w, float* work_ugrid,
    uint32_t* work_act_pk, float* work_act_chi,
    int32_t* work_act_off, int32_t* work_act_cnt, int32_t* work_act_meta,
    double* d_h1, double* d_h2, double* d_col, double* d_ysol,
    double* d_gmres_aux, double* d_res_buf, int32_t* d_conv,
    double* h_res_out,
    int B, int N, int P, int K, int act_cap, double eta, double dielectric, double tol,
    int shared_geometry, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N, D = N * Q5;
    size_t bd = (size_t)B * D;
    float gamma_eps = (float)(2.0 * PI_D * (dielectric + 1.0) / (dielectric - 1.0));
    const bool paired = shared_geometry && B % 2 == 0;
    dim3 grid_flat((N * P + 255) / 256, paired ? B / 2 : B);
    // L/L^T require all copies to match, not just adjacent pairs. Reuse
    // only this solve's scratch and keep the packed indices within 16 bits.
    const bool point_table = op_kind >= 2 && shared_geometry && P == 194 &&
                             N <= 65536 && K > 0 && act_cap > 0 &&
                             (size_t)N * K * P <= (size_t)act_cap;
    if (op_kind == 0) {
        auto mv = [&](const float* in, float* out) {
            if (paired) {
                apply_R_eps_offdiag_flat_l5_kernel<float, 2><<<grid_flat, 256, 0, st>>>(
                    centres, radii, double_scale, flat_xyz, flat_atom, flat_cnt,
                    in, work_ugrid, B, N, P);
            } else {
                apply_R_eps_offdiag_flat_l5_kernel<float><<<grid_flat, 256, 0, st>>>(
                    centres, radii, double_scale, flat_xyz, flat_atom, flat_cnt,
                    in, work_ugrid, B, N, P);
            }
            finish_R_eps_y_l5_kernel<float><<<BN, 128, 0, st>>>(
                weights, design, single_scale, ui, exp_idx, n_exp, flat_off,
                d_diag, in, work_ugrid, out, nullptr, B, N, P, gamma_eps);
        };
        auto pc = [&](const float* in, float* out) {
            precond_lu36_kernel<float, false><<<BN, 64, 0, st>>>(lu_f, lu_p, in, out, BN);
        };
        gmres_cgs2_solve_gpu<float>(mv, pc, mv, rhs, nullptr, x_out, d_res_buf, work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv, B, D, tol, 1.0, 40, 4, 7, 3, st);
    } else if (op_kind == 1) {
        auto mv = [&](const float* in, float* out) {
            project_reps_T_flat_kernel<float><<<BN, 256, 0, st>>>(weights, design, ui, exp_idx, n_exp, flat_off, in, work_ugrid, B, N, P);
            if (paired) {
                apply_R_eps_T_l5_kernel<float, 2><<<BN / 2, 256, 0, st>>>(
                    centres, radii, double_scale, flat_xyz, flat_atom, flat_cnt,
                    d_diag, in, work_ugrid, out, B, N, P, gamma_eps);
            } else {
                apply_R_eps_T_l5_kernel<float><<<BN, 256, 0, st>>>(
                    centres, radii, double_scale, flat_xyz, flat_atom, flat_cnt,
                    d_diag, in, work_ugrid, out, B, N, P, gamma_eps);
            }
        };
        auto pc = [&](const float* in, float* out) {
            precond_lu36_kernel<float, true><<<BN, 64, 0, st>>>(lu_f, lu_p, in, out, BN);
        };
        gmres_cgs2_solve_gpu<float>(mv, pc, mv, rhs, nullptr, x_out, d_res_buf, work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv, B, D, tol, 1.0, 40, 4, 7, 3, st);
    } else if (op_kind == 2) {
        bool use_sp = (K > 0 && K <= 48 && act_cap > 0);
        if (use_sp && point_table) {
            build_point_chi_kernel<false><<<N, 256, 0, st>>>(
                centres, radii, dirs, idx_tbl, val_tbl, work_act_pk, work_act_chi,
                work_act_cnt, work_act_meta, P, K, (float)eta);
        } else if (use_sp) {
            cudaMemsetAsync(work_act_meta, 0, 2 * sizeof(int32_t), st);
            build_active_chi_fwd_kernel<float><<<BN, 256, 0, st>>>(
                centres, radii, dirs, idx_tbl, val_tbl,
                work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                B, N, P, K, act_cap, (float)eta);
        }
        auto mv = [&](const float* in, float* out) {
            if (use_sp) {
                auto apply = point_table ? apply_L_sparse_l5_kernel<float, true>
                                         : apply_L_sparse_l5_kernel<float>;
                apply<<<BN, 256, 0, st>>>(
                    centres, radii, dirs, weights, design, single_scale, idx_tbl, val_tbl, inv_norm,
                    work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                    in, out, B, N, P, K, (float)eta);
            } else {
                apply_L_l5_kernel<float><<<BN, 256, 0, st>>>(centres, radii, dirs, weights, design, single_scale, idx_tbl, val_tbl, inv_norm, in, out, B, N, P, K, (float)eta);
            }
        };
        auto pc = [&](const float* in, float* out) {
            precond_diag_kernel<float><<<(int)((bd + 255) / 256), 256, 0, st>>>(single_scale, in, out, (int)bd);
        };
        gmres_cgs2_solve_gpu<float>(mv, pc, mv, rhs, nullptr, x_out, d_res_buf, work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv, B, D, tol, 1.0, 40, 4, 11, 3, st);
    } else {
        bool use_sp = (K > 0 && act_cap > 0);
        if (use_sp) {
            cudaMemsetAsync(work_act_meta, 0, 2 * sizeof(int32_t), st);
            // Divide the budget as well as the row count to retain exactly
            // the original sparse-vs-overflow decision for identical copies.
            build_active_chi_rev_kernel<float><<<point_table ? N : BN, 256, 0, st>>>(
                centres, radii, dirs, idx_tbl, val_tbl,
                work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                B, N, P, K, point_table ? act_cap / B : act_cap, (float)eta);
            if (point_table) {
                build_point_chi_kernel<true><<<N, 256, 0, st>>>(
                    centres, radii, dirs, idx_tbl, val_tbl, work_act_pk, work_act_chi,
                    work_act_cnt, work_act_meta, P, K, (float)eta);
            }
        }
        auto mv = [&](const float* in, float* out) {
            project_LT_grid_kernel<float><<<BN, 256, 0, st>>>(weights, design, inv_norm, in, work_ugrid, B, N, P);
            if (use_sp) {
                auto apply = point_table ? apply_LT_sparse_l5_kernel<float, true>
                                         : apply_LT_sparse_l5_kernel<float>;
                apply<<<BN, 256, 0, st>>>(
                    centres, radii, dirs, single_scale, idx_tbl, val_tbl,
                    work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                    in, work_ugrid, out, B, N, P, K, (float)eta);
            } else {
                apply_LT_l5_kernel<float><<<BN, 256, 0, st>>>(centres, radii, dirs, single_scale, idx_tbl, val_tbl, in, work_ugrid, out, B, N, P, K, (float)eta);
            }
        };
        auto pc = [&](const float* in, float* out) {
            precond_diag_kernel<float><<<(int)((bd + 255) / 256), 256, 0, st>>>(single_scale, in, out, (int)bd);
        };
        gmres_cgs2_solve_gpu<float>(mv, pc, mv, rhs, nullptr, x_out, d_res_buf, work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv, B, D, tol, 1.0, 40, 4, 11, 3, st);
    }
    cudaMemcpyAsync(h_res_out, d_res_buf, (size_t)B * sizeof(double), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return (int)cudaGetLastError();
}

int ddpcm_linear_solve_f64(
    int op_kind,
    const double* centres, const double* radii, const double* dirs, const double* weights,
    const double* design, const double* single_scale, const double* double_scale,
    const int64_t* idx_tbl, const uint8_t* val_tbl,
    const double* ui, const double* inv_norm, const int32_t* exp_idx, const int32_t* n_exp,
    const double* flat_xyz, const int32_t* flat_atom, const int32_t* flat_off, const int32_t* flat_cnt,
    const double* d_diag, const double* lu_f, const int32_t* lu_p,
    const double* rhs, double* x_out,
    double* work_V, double* work_z, double* work_w, double* work_ugrid,
    uint32_t* work_act_pk, double* work_act_chi,
    int32_t* work_act_off, int32_t* work_act_cnt, int32_t* work_act_meta,
    double* d_h1, double* d_h2, double* d_col, double* d_ysol,
    double* d_gmres_aux, double* d_res_buf, int32_t* d_conv,
    double* h_res_out,
    int B, int N, int P, int K, int act_cap, double eta, double dielectric, double tol,
    int /*paired_geometry*/, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N, D = N * Q5;
    size_t bd = (size_t)B * D;
    double gamma_eps = 2.0 * PI_D * (dielectric + 1.0) / (dielectric - 1.0);
    dim3 grid_flat((N * P + 255) / 256, B);
    if (op_kind == 0) {
        auto mv = [&](const double* in, double* out) {
            apply_R_eps_offdiag_flat_l5_kernel<double><<<grid_flat, 256, 0, st>>>(
                centres, radii, double_scale, flat_xyz, flat_atom, flat_cnt,
                in, work_ugrid, B, N, P);
            finish_R_eps_y_l5_kernel<double><<<BN, 128, 0, st>>>(
                weights, design, single_scale, ui, exp_idx, n_exp, flat_off,
                d_diag, in, work_ugrid, out, nullptr, B, N, P, gamma_eps);
        };
        auto pc = [&](const double* in, double* out) {
            precond_lu36_kernel<double, false><<<BN, 64, 0, st>>>(lu_f, lu_p, in, out, BN);
        };
        gmres_cgs2_solve_gpu<double>(mv, pc, mv, rhs, nullptr, x_out, d_res_buf, work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv, B, D, tol, 1.0, 40, 4, 12, 3, st);
    } else if (op_kind == 1) {
        auto mv = [&](const double* in, double* out) {
            project_reps_T_flat_kernel<double><<<BN, 256, 0, st>>>(weights, design, ui, exp_idx, n_exp, flat_off, in, work_ugrid, B, N, P);
            apply_R_eps_T_l5_kernel<double><<<BN, 256, 0, st>>>(centres, radii, double_scale, flat_xyz, flat_atom, flat_cnt, d_diag, in, work_ugrid, out, B, N, P, gamma_eps);
        };
        auto pc = [&](const double* in, double* out) {
            precond_lu36_kernel<double, true><<<BN, 64, 0, st>>>(lu_f, lu_p, in, out, BN);
        };
        gmres_cgs2_solve_gpu<double>(mv, pc, mv, rhs, nullptr, x_out, d_res_buf, work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv, B, D, tol, 1.0, 40, 4, 12, 3, st);
    } else if (op_kind == 2) {
        bool use_sp = (K > 0 && K <= 48 && act_cap > 0);
        if (use_sp) {
            cudaMemsetAsync(work_act_meta, 0, 2 * sizeof(int32_t), st);
            build_active_chi_fwd_kernel<double><<<BN, 256, 0, st>>>(
                centres, radii, dirs, idx_tbl, val_tbl,
                work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                B, N, P, K, act_cap, eta);
        }
        auto mv = [&](const double* in, double* out) {
            if (use_sp) {
                apply_L_sparse_l5_kernel<double><<<BN, 256, 0, st>>>(
                    centres, radii, dirs, weights, design, single_scale, idx_tbl, val_tbl, inv_norm,
                    work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                    in, out, B, N, P, K, eta);
            } else {
                apply_L_l5_kernel<double><<<BN, 256, 0, st>>>(centres, radii, dirs, weights, design, single_scale, idx_tbl, val_tbl, inv_norm, in, out, B, N, P, K, eta);
            }
        };
        auto pc = [&](const double* in, double* out) {
            precond_diag_kernel<double><<<(int)((bd + 255) / 256), 256, 0, st>>>(single_scale, in, out, (int)bd);
        };
        gmres_cgs2_solve_gpu<double>(mv, pc, mv, rhs, nullptr, x_out, d_res_buf, work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv, B, D, tol, 1.0, 40, 4, 20, 3, st);
    } else {
        bool use_sp = (K > 0 && act_cap > 0);
        if (use_sp) {
            cudaMemsetAsync(work_act_meta, 0, 2 * sizeof(int32_t), st);
            build_active_chi_rev_kernel<double><<<BN, 256, 0, st>>>(
                centres, radii, dirs, idx_tbl, val_tbl,
                work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                B, N, P, K, act_cap, eta);
        }
        auto mv = [&](const double* in, double* out) {
            project_LT_grid_kernel<double><<<BN, 256, 0, st>>>(weights, design, inv_norm, in, work_ugrid, B, N, P);
            if (use_sp) {
                apply_LT_sparse_l5_kernel<double><<<BN, 256, 0, st>>>(
                    centres, radii, dirs, single_scale, idx_tbl, val_tbl,
                    work_act_pk, work_act_chi, work_act_off, work_act_cnt, work_act_meta,
                    in, work_ugrid, out, B, N, P, K, eta);
            } else {
                apply_LT_l5_kernel<double><<<BN, 256, 0, st>>>(centres, radii, dirs, single_scale, idx_tbl, val_tbl, in, work_ugrid, out, B, N, P, K, eta);
            }
        };
        auto pc = [&](const double* in, double* out) {
            precond_diag_kernel<double><<<(int)((bd + 255) / 256), 256, 0, st>>>(single_scale, in, out, (int)bd);
        };
        gmres_cgs2_solve_gpu<double>(mv, pc, mv, rhs, nullptr, x_out, d_res_buf, work_V, work_z, work_w, d_h1, d_h2, d_col, d_ysol, d_gmres_aux, d_conv, B, D, tol, 1.0, 40, 4, 20, 3, st);
    }
    cudaMemcpyAsync(h_res_out, d_res_buf, (size_t)B * sizeof(double), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return (int)cudaGetLastError();
}

// --- Native CUDA C++ 2nd-order HVP C-ABI entry points ---

int ddpcm_dt_offdiag_jvp_f32(
    const float* centres, const float* dot_c, const float* radii,
    const float* double_scale, const float* dirr, const float* lam_grid,
    const float* flat_xyz, const int32_t* flat_atom, const int32_t* flat_p, const int32_t* flat_cnt,
    double* out_f64, int B, int N, int P, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(out_f64, 0, (size_t)BN * Q5 * sizeof(double), st);
    dim3 grid(BN, 3);
    dt_offdiag_jvp_l5_kernel<float><<<grid, 256, 0, st>>>(
        centres, dot_c, radii, double_scale, dirr, lam_grid,
        flat_xyz, flat_atom, flat_p, flat_cnt, out_f64, B, N, P);
    return (int)cudaGetLastError();
}

int ddpcm_dt_offdiag_jvp_f64(
    const double* centres, const double* dot_c, const double* radii,
    const double* double_scale, const double* dirr, const double* lam_grid,
    const double* flat_xyz, const int32_t* flat_atom, const int32_t* flat_p, const int32_t* flat_cnt,
    double* out_f64, int B, int N, int P, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(out_f64, 0, (size_t)BN * Q5 * sizeof(double), st);
    dim3 grid(BN, 3);
    dt_offdiag_jvp_l5_kernel<double><<<grid, 256, 0, st>>>(
        centres, dot_c, radii, double_scale, dirr, lam_grid,
        flat_xyz, flat_atom, flat_p, flat_cnt, out_f64, B, N, P);
    return (int)cudaGetLastError();
}

int ddpcm_overlap_tangents_jvp_f32(
    const float* centres, const float* dot_c, const float* radii,
    const float* dirs, const float* weights, const float* design,
    const float* single_scale, const float* dreg,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const float* x_scaled, const float* gcoeff_reg, const float* mu_grid_w,
    float* dot_u_out, float* dot_lx_out, double* dot_ltmu_f64,
    int B, int N, int P, int K, double eta, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(dot_ltmu_f64, 0, (size_t)BN * Q5 * sizeof(double), st);
    overlap_tangents_jvp_l5_kernel<float><<<BN, 256, 0, st>>>(
        centres, dot_c, radii, dirs, weights, design, single_scale, dreg,
        nbr_idx, nbr_val, x_scaled, gcoeff_reg, mu_grid_w,
        dot_u_out, dot_lx_out, dot_ltmu_f64, B, N, P, K, (float)eta);
    return (int)cudaGetLastError();
}

int ddpcm_overlap_tangents_jvp_f64(
    const double* centres, const double* dot_c, const double* radii,
    const double* dirs, const double* weights, const double* design,
    const double* single_scale, const double* dreg,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const double* x_scaled, const double* gcoeff_reg, const double* mu_grid_w,
    double* dot_u_out, double* dot_lx_out, double* dot_ltmu_f64,
    int B, int N, int P, int K, double eta, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(dot_ltmu_f64, 0, (size_t)BN * Q5 * sizeof(double), st);
    overlap_tangents_jvp_l5_kernel<double><<<BN, 256, 0, st>>>(
        centres, dot_c, radii, dirs, weights, design, single_scale, dreg,
        nbr_idx, nbr_val, x_scaled, gcoeff_reg, mu_grid_w,
        dot_u_out, dot_lx_out, dot_ltmu_f64, B, N, P, K, eta);
    return (int)cudaGetLastError();
}

int ddpcm_overlap_hvp_f32(
    const float* centres, const float* dot_c, const float* radii, const float* dirs,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const float* mu_grid_w, const float* dmu_grid_w,
    const float* u_weight_fix, const float* u_weight_tan,
    const float* x_scaled, const float* dx_scaled,
    const float* gcoeff_reg, const float* dgcoeff_reg, const float* hcoeff_reg,
    const float* zero_grid,
    double* hvp_c_f64, int B, int N, int P, int K, double eta, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(hvp_c_f64, 0, (size_t)BN * 3 * sizeof(double), st);
    if (K == 0) return 0;
    // 1. Pure 2nd-order partial HVP of S_fix
    overlap_hvp_2nd_l5_kernel<float><<<BN, 256, 0, st>>>(
        centres, dot_c, radii, dirs, nbr_idx, nbr_val,
        mu_grid_w, u_weight_fix, x_scaled, gcoeff_reg, hcoeff_reg,
        hvp_c_f64, B, N, P, K, (float)eta);
    // 2. Linear tangent gradient (dmu_w, u_tan, x_s) + (mu_w, 0, dx_s) reusing overlap_grad_l5_kernel!
    overlap_grad_l5_kernel<float><<<BN, 256, 0, st>>>(
        centres, radii, dirs, nbr_idx, nbr_val,
        dmu_grid_w, u_weight_tan, x_scaled, gcoeff_reg,
        hvp_c_f64, B, N, P, K, (float)eta);
    overlap_grad_l5_kernel<float><<<BN, 256, 0, st>>>(
        centres, radii, dirs, nbr_idx, nbr_val,
        mu_grid_w, zero_grid, dx_scaled, dgcoeff_reg,
        hvp_c_f64, B, N, P, K, (float)eta);
    return (int)cudaGetLastError();
}

int ddpcm_overlap_hvp_f64(
    const double* centres, const double* dot_c, const double* radii, const double* dirs,
    const int64_t* nbr_idx, const uint8_t* nbr_val,
    const double* mu_grid_w, const double* dmu_grid_w,
    const double* u_weight_fix, const double* u_weight_tan,
    const double* x_scaled, const double* dx_scaled,
    const double* gcoeff_reg, const double* dgcoeff_reg, const double* hcoeff_reg,
    const double* zero_grid,
    double* hvp_c_f64, int B, int N, int P, int K, double eta, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(hvp_c_f64, 0, (size_t)BN * 3 * sizeof(double), st);
    if (K == 0) return 0;
    overlap_hvp_2nd_l5_kernel<double><<<BN, 256, 0, st>>>(
        centres, dot_c, radii, dirs, nbr_idx, nbr_val,
        mu_grid_w, u_weight_fix, x_scaled, gcoeff_reg, hcoeff_reg,
        hvp_c_f64, B, N, P, K, eta);
    overlap_grad_l5_kernel<double><<<BN, 256, 0, st>>>(
        centres, radii, dirs, nbr_idx, nbr_val,
        dmu_grid_w, u_weight_tan, x_scaled, gcoeff_reg,
        hvp_c_f64, B, N, P, K, eta);
    overlap_grad_l5_kernel<double><<<BN, 256, 0, st>>>(
        centres, radii, dirs, nbr_idx, nbr_val,
        mu_grid_w, zero_grid, dx_scaled, dgcoeff_reg,
        hvp_c_f64, B, N, P, K, eta);
    return (int)cudaGetLastError();
}

} // extern "C"
