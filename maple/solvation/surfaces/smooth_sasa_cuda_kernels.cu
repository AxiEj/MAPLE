// Native CUDA C++ kernels for Smooth Lebedev SASA and Smooth SMD/SM8 Atomic Tensions.
//
// Pure C-ABI shared library (zero PyTorch C++ ABI dependency; invoked via ctypes
// on PyTorch's active CUDA stream). Exact IEEE-754 float32 & float64 arithmetic
// without --use_fast_math:
//
//   1. Fast O(N^2) int64-safe SASA neighbour table builder (replaces cdist + argsort)
//   2. SMEM-cached Smooth Lebedev SASA forward (early r2-skip + buried early-break)
//   3. SMEM-cached Analytical Leave-One-Out Smooth SASA backward (register active-set,
//      zero Pass-2 for <= 8 active neighbours, FP64 SMEM-buffered gradients)
//   4. Fused Smooth SMD/SM8 Atomic Tensions forward & exact analytical backward
//      (replaces ~25 PyTorch tensor ops / ~3.7 ms with ~0.06 ms native CUDA!)

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

namespace {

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
__device__ __forceinline__ T d_exp(T x);
template <>
__device__ __forceinline__ float d_exp<float>(float x) {
    return expf(x);
}
template <>
__device__ __forceinline__ double d_exp<double>(double x) {
    return exp(x);
}

template <typename T>
__device__ __forceinline__ T d_pow(T x, T y);
template <>
__device__ __forceinline__ float d_pow<float>(float x, float y) {
    return powf(x, y);
}
template <>
__device__ __forceinline__ double d_pow<double>(double x, double y) {
    return pow(x, y);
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

template <typename T>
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

// ============================================================================
// Part 1: Native CUDA Smooth-SASA Neighbour Table + Forward + Backward
// ============================================================================

template <typename T>
__global__ void sasa_build_nbr_kernel(
    const T* __restrict__ pos,       // (B, N, 3)
    const T* __restrict__ radii,     // (N,)
    int64_t* __restrict__ raw_idx,   // (N, N)
    uint8_t* __restrict__ raw_val,   // (N, N)
    int32_t* __restrict__ meta_out,  // (2,) -> [max_k, has_nonfinite]
    int B, int N, T half_w) {
    int i = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ int32_t sm_k;
    __shared__ int32_t sm_bad;
    if (tid == 0) {
        sm_k = 0;
        sm_bad = 0;
    }
    __syncthreads();

    // Check finite coordinates for atom i across all batch members (0 extra syncs!)
    for (int b = tid; b < B; b += blockDim.x) {
        int bi = b * N + i;
        if (!isfinite(pos[bi * 3 + 0]) || !isfinite(pos[bi * 3 + 1]) || !isfinite(pos[bi * 3 + 2])) {
            atomicOr(&sm_bad, 1);
        }
    }

    T Ri = radii[i];
    for (int j = tid; j < N; j += blockDim.x) {
        if (j == i) continue;
        T cut = Ri + radii[j] + half_w;
        T cut2 = cut * cut;
        bool hit = false;
        for (int b = 0; b < B; ++b) {
            int bi = b * N + i;
            int bj = b * N + j;
            T dx = pos[bi * 3 + 0] - pos[bj * 3 + 0];
            T dy = pos[bi * 3 + 1] - pos[bj * 3 + 1];
            T dz = pos[bi * 3 + 2] - pos[bj * 3 + 2];
            if (dx * dx + dy * dy + dz * dz < cut2) {
                hit = true;
                break;
            }
        }
        if (hit) {
            int slot = atomicAdd(&sm_k, 1);
            raw_idx[(size_t)i * N + slot] = (int64_t)j;
            raw_val[(size_t)i * N + slot] = 1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        atomicMax(&meta_out[0], sm_k);
        if (sm_bad) atomicOr(&meta_out[1], 1);
    }
}

__global__ void sasa_compact_nbr_kernel(
    const int64_t* __restrict__ src_idx,
    const uint8_t* __restrict__ src_val,
    int64_t* __restrict__ dst_idx,
    uint8_t* __restrict__ dst_val,
    int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * K;
    if (idx < total) {
        int i = idx / K;
        int k = idx - i * K;
        uint8_t v = src_val[(size_t)i * N + k];
        dst_val[idx] = v;
        dst_idx[idx] = v ? src_idx[(size_t)i * N + k] : 0;
    }
}

constexpr int SASA_K_CACHE = 128;

// Grid: (B * N, splits), Block: 256 threads.
template <typename T>
__global__ void smooth_sasa_fwd_kernel(
    const T* __restrict__ pos,        // (B, N, 3)
    const T* __restrict__ radii,      // (N,)
    const T* __restrict__ dirs,       // (P, 3)
    const T* __restrict__ weights,    // (P,)
    const int64_t* __restrict__ idx,  // (N, K)
    const uint8_t* __restrict__ val,  // (N, K)
    double* __restrict__ areas_f64,   // (B, N)
    int B, int N, int P, int K,
    T inv_w, T half_w, T tiny_val, int splits) {
    __shared__ T sm_x[SASA_K_CACHE];
    __shared__ T sm_y[SASA_K_CACHE];
    __shared__ T sm_z[SASA_K_CACHE];
    __shared__ T sm_r[SASA_K_CACHE];
    __shared__ T sm_cut2[SASA_K_CACHE];
    __shared__ int32_t sm_k_eff;
    __shared__ double sm_red[8];

    int bi = blockIdx.x;
    int sp = blockIdx.y;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    T rix = pos[bi * 3 + 0];
    T riy = pos[bi * 3 + 1];
    T riz = pos[bi * 3 + 2];
    T Ri = radii[i];

    // Load valid neighbours into shared memory (compacted so 0 padding checks in inner loop!)
    if (tid == 0) sm_k_eff = 0;
    __syncthreads();
    int k_limit = min(K, SASA_K_CACHE);
    for (int k = tid; k < k_limit; k += blockDim.x) {
        if (val[(size_t)i * K + k]) {
            int j = (int)idx[(size_t)i * K + k];
            int bj = b * N + j;
            int slot = atomicAdd(&sm_k_eff, 1);
            T Rj = radii[j];
            T cut = Rj + half_w;
            sm_x[slot] = pos[bj * 3 + 0];
            sm_y[slot] = pos[bj * 3 + 1];
            sm_z[slot] = pos[bj * 3 + 2];
            sm_r[slot] = Rj;
            sm_cut2[slot] = cut * cut;
        }
    }
    __syncthreads();
    int k_eff = sm_k_eff;

    int p_start = (P * sp) / splits;
    int p_end = (P * (sp + 1)) / splits;

    double area_acc = 0.0;
    for (int p = p_start + tid; p < p_end; p += blockDim.x) {
        T px = d_fma(Ri, dirs[p * 3 + 0], rix);
        T py = d_fma(Ri, dirs[p * 3 + 1], riy);
        T pz = d_fma(Ri, dirs[p * 3 + 2], riz);

        T exposure = T(1);
        for (int k = 0; k < k_eff; ++k) {
            T dx = px - sm_x[k];
            T dy = py - sm_y[k];
            T dz = pz - sm_z[k];
            T dist2 = dx * dx + dy * dy + dz * dz;
            // Exact early skip: dist >= Rj + 0.5*w  <=>  t >= 1  <=>  h == 1!
            if (dist2 >= sm_cut2[k]) continue;
            T dist = d_sqrt(max(dist2, tiny_val));
            T t = (dist - sm_r[k]) * inv_w + T(0.5);
            if (t <= T(0)) {
                exposure = T(0);
                break;
            }
            if (t < T(1)) {
                T t2 = t * t;
                T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                exposure *= h;
            }
        }
        // Fallback tail if K > SASA_K_CACHE (extremely rare)
        if (K > SASA_K_CACHE && exposure > T(0)) {
            for (int k = SASA_K_CACHE; k < K; ++k) {
                if (!val[(size_t)i * K + k]) continue;
                int j = (int)idx[(size_t)i * K + k];
                int bj = b * N + j;
                T Rj = radii[j];
                T dx = px - pos[bj * 3 + 0];
                T dy = py - pos[bj * 3 + 1];
                T dz = pz - pos[bj * 3 + 2];
                T dist2 = dx * dx + dy * dy + dz * dz;
                T cut = Rj + half_w;
                if (dist2 >= cut * cut) continue;
                T dist = d_sqrt(max(dist2, tiny_val));
                T t = (dist - Rj) * inv_w + T(0.5);
                if (t <= T(0)) {
                    exposure = T(0);
                    break;
                }
                if (t < T(1)) {
                    T t2 = t * t;
                    T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                    exposure *= h;
                }
            }
        }
        if (exposure > T(0)) {
            area_acc += (double)(exposure * weights[p]);
        }
    }

    double sum_a = block_reduce_sum<double>(area_acc, sm_red);
    if (tid == 0) {
        double scaled = sum_a * (double)Ri * (double)Ri;
        if (splits == 1) {
            areas_f64[bi] = scaled;
        } else {
            atomicAdd(&areas_f64[bi], scaled);
        }
    }
}

// Grid: (B * N, splits), Block: 256 threads.
// Uses exact mathematical theorem: h(t)=0 <=> t<=0 => h'(t)=0 too!
// Therefore ONLY grid points with zero_cnt==0 AND active_cnt>=1 (0 < t < 1)
// can EVER contribute a nonzero derivative!
template <typename T>
__global__ void smooth_sasa_bwd_kernel(
    const T* __restrict__ pos,        // (B, N, 3)
    const T* __restrict__ radii,      // (N,)
    const T* __restrict__ dirs,       // (P, 3)
    const T* __restrict__ weights,    // (P,)
    const int64_t* __restrict__ idx,  // (N, K)
    const uint8_t* __restrict__ val,  // (N, K)
    const T* __restrict__ grad_areas, // (B, N)
    double* __restrict__ grad_pos_f64,// (B, N, 3)
    int B, int N, int P, int K,
    T inv_w, T half_w, T tiny_val, int splits) {
    __shared__ int32_t sm_j[SASA_K_CACHE];
    __shared__ T sm_x[SASA_K_CACHE];
    __shared__ T sm_y[SASA_K_CACHE];
    __shared__ T sm_z[SASA_K_CACHE];
    __shared__ T sm_r[SASA_K_CACHE];
    __shared__ T sm_cut2[SASA_K_CACHE];
    __shared__ double sm_gj[SASA_K_CACHE][3];
    __shared__ int32_t sm_k_eff;
    __shared__ double sm_red[24];

    int bi = blockIdx.x;
    int sp = blockIdx.y;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    T ga = grad_areas[bi];
    if (ga == T(0) || K == 0) return;

    T rix = pos[bi * 3 + 0];
    T riy = pos[bi * 3 + 1];
    T riz = pos[bi * 3 + 2];
    T Ri = radii[i];
    T pref_base = ga * Ri * Ri * inv_w;

    if (tid == 0) sm_k_eff = 0;
    __syncthreads();
    int k_limit = min(K, SASA_K_CACHE);
    for (int k = tid; k < k_limit; k += blockDim.x) {
        if (val[(size_t)i * K + k]) {
            int j = (int)idx[(size_t)i * K + k];
            int bj = b * N + j;
            int slot = atomicAdd(&sm_k_eff, 1);
            T Rj = radii[j];
            T cut = Rj + half_w;
            sm_j[slot] = j;
            sm_x[slot] = pos[bj * 3 + 0];
            sm_y[slot] = pos[bj * 3 + 1];
            sm_z[slot] = pos[bj * 3 + 2];
            sm_r[slot] = Rj;
            sm_cut2[slot] = cut * cut;
            sm_gj[slot][0] = 0.0;
            sm_gj[slot][1] = 0.0;
            sm_gj[slot][2] = 0.0;
        }
    }
    __syncthreads();
    int k_eff = sm_k_eff;

    int p_start = (P * sp) / splits;
    int p_end = (P * (sp + 1)) / splits;

    double gix = 0.0, giy = 0.0, giz = 0.0;

    constexpr int MAX_ACT = 8;
    int act_k[MAX_ACT];
    T act_h[MAX_ACT];
    T act_dh_over_r[MAX_ACT];
    T act_dx[MAX_ACT];
    T act_dy[MAX_ACT];
    T act_dz[MAX_ACT];

    for (int p = p_start + tid; p < p_end; p += blockDim.x) {
        T px = d_fma(Ri, dirs[p * 3 + 0], rix);
        T py = d_fma(Ri, dirs[p * 3 + 1], riy);
        T pz = d_fma(Ri, dirs[p * 3 + 2], riz);

        bool buried = false;
        int n_act = 0;
        T prod_all = T(1);

        for (int k = 0; k < k_eff; ++k) {
            T dx = px - sm_x[k];
            T dy = py - sm_y[k];
            T dz = pz - sm_z[k];
            T dist2 = dx * dx + dy * dy + dz * dz;
            if (dist2 >= sm_cut2[k]) continue;
            T dist = d_sqrt(max(dist2, tiny_val));
            T t = (dist - sm_r[k]) * inv_w + T(0.5);
            if (t <= T(0)) {
                buried = true;
                break;
            }
            if (t < T(1)) {
                T t2 = t * t;
                T om = T(1) - t;
                T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                T dh = T(30) * t2 * om * om;
                prod_all *= h;
                if (n_act < MAX_ACT) {
                    act_k[n_act] = k;
                    act_h[n_act] = h;
                    act_dh_over_r[n_act] = (dist2 > T(0)) ? (dh / dist) : T(0);
                    act_dx[n_act] = dx;
                    act_dy[n_act] = dy;
                    act_dz[n_act] = dz;
                }
                n_act += 1;
            }
        }
        // Check tail if K > SASA_K_CACHE
        if (!buried && K > SASA_K_CACHE) {
            for (int k = SASA_K_CACHE; k < K; ++k) {
                if (!val[(size_t)i * K + k]) continue;
                int j = (int)idx[(size_t)i * K + k];
                int bj = b * N + j;
                T Rj = radii[j];
                T dx = px - pos[bj * 3 + 0];
                T dy = py - pos[bj * 3 + 1];
                T dz = pz - pos[bj * 3 + 2];
                T dist2 = dx * dx + dy * dy + dz * dz;
                T cut = Rj + half_w;
                if (dist2 >= cut * cut) continue;
                T dist = d_sqrt(max(dist2, tiny_val));
                T t = (dist - Rj) * inv_w + T(0.5);
                if (t <= T(0)) {
                    buried = true;
                    break;
                }
                if (t < T(1)) {
                    T t2 = t * t;
                    T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                    prod_all *= h;
                    n_act += 1;
                }
            }
        }

        if (buried || n_act == 0) continue;

        T pref_p = pref_base * weights[p];
        if (n_act <= MAX_ACT && K <= SASA_K_CACHE) {
            // Fast register-only leave-one-out: ZERO divisions, ZERO Pass-2!
            for (int m = 0; m < n_act; ++m) {
                T loo = T(1);
                for (int n = 0; n < n_act; ++n) {
                    if (n != m) loo *= act_h[n];
                }
                T coeff = pref_p * loo * act_dh_over_r[m];
                double gx = (double)(coeff * act_dx[m]);
                double gy = (double)(coeff * act_dy[m]);
                double gz = (double)(coeff * act_dz[m]);
                gix += gx;
                giy += gy;
                giz += gz;
                int k = act_k[m];
                atomicAdd(&sm_gj[k][0], -gx);
                atomicAdd(&sm_gj[k][1], -gy);
                atomicAdd(&sm_gj[k][2], -gz);
            }
        } else {
            // General fallback for >8 simultaneously-active neighbours or K > 128
            for (int k = 0; k < k_eff; ++k) {
                T dx = px - sm_x[k];
                T dy = py - sm_y[k];
                T dz = pz - sm_z[k];
                T dist2 = dx * dx + dy * dy + dz * dz;
                if (dist2 >= sm_cut2[k]) continue;
                T dist = d_sqrt(max(dist2, tiny_val));
                T t = (dist - sm_r[k]) * inv_w + T(0.5);
                if (t > T(0) && t < T(1)) {
                    T t2 = t * t;
                    T om = T(1) - t;
                    T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                    T dh = T(30) * t2 * om * om;
                    T loo = (h > T(0)) ? (prod_all / h) : T(0);
                    T coeff = (dist2 > T(0)) ? (pref_p * loo * (dh / dist)) : T(0);
                    double gx = (double)(coeff * dx);
                    double gy = (double)(coeff * dy);
                    double gz = (double)(coeff * dz);
                    gix += gx; giy += gy; giz += gz;
                    atomicAdd(&sm_gj[k][0], -gx);
                    atomicAdd(&sm_gj[k][1], -gy);
                    atomicAdd(&sm_gj[k][2], -gz);
                }
            }
            for (int k = SASA_K_CACHE; k < K; ++k) {
                if (!val[(size_t)i * K + k]) continue;
                int j = (int)idx[(size_t)i * K + k];
                int bj = b * N + j;
                T Rj = radii[j];
                T dx = px - pos[bj * 3 + 0];
                T dy = py - pos[bj * 3 + 1];
                T dz = pz - pos[bj * 3 + 2];
                T dist2 = dx * dx + dy * dy + dz * dz;
                T cut = Rj + half_w;
                if (dist2 >= cut * cut) continue;
                T dist = d_sqrt(max(dist2, tiny_val));
                T t = (dist - Rj) * inv_w + T(0.5);
                if (t > T(0) && t < T(1)) {
                    T t2 = t * t;
                    T om = T(1) - t;
                    T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                    T dh = T(30) * t2 * om * om;
                    T loo = (h > T(0)) ? (prod_all / h) : T(0);
                    T coeff = (dist2 > T(0)) ? (pref_p * loo * (dh / dist)) : T(0);
                    double gx = (double)(coeff * dx);
                    double gy = (double)(coeff * dy);
                    double gz = (double)(coeff * dz);
                    gix += gx; giy += gy; giz += gz;
                    atomicAdd(&grad_pos_f64[bj * 3 + 0], -gx);
                    atomicAdd(&grad_pos_f64[bj * 3 + 1], -gy);
                    atomicAdd(&grad_pos_f64[bj * 3 + 2], -gz);
                }
            }
        }
    }

    double sx = 0.0, sy = 0.0, sz = 0.0;
    block_reduce_sum3<double>(gix, giy, giz, sm_red, sx, sy, sz);
    __syncthreads();
    if (tid == 0 && (sx != 0.0 || sy != 0.0 || sz != 0.0)) {
        atomicAdd(&grad_pos_f64[bi * 3 + 0], sx);
        atomicAdd(&grad_pos_f64[bi * 3 + 1], sy);
        atomicAdd(&grad_pos_f64[bi * 3 + 2], sz);
    }
    // Flush SMEM-buffered neighbor gradients ONCE per block (22x fewer global atomics!)
    for (int k = tid; k < k_eff; k += blockDim.x) {
        double gx = sm_gj[k][0];
        double gy = sm_gj[k][1];
        double gz = sm_gj[k][2];
        if (gx != 0.0 || gy != 0.0 || gz != 0.0) {
            int bj = b * N + sm_j[k];
            atomicAdd(&grad_pos_f64[bj * 3 + 0], gx);
            atomicAdd(&grad_pos_f64[bj * 3 + 1], gy);
            atomicAdd(&grad_pos_f64[bj * 3 + 2], gz);
        }
    }
}

// Analytical 2nd-order Smooth-SASA HVP + JVP in ONE kernel launch!
// Given fixed cotangent grad_areas[b, i] and tangent v_pos[b, i, 3], computes:
//   1. dot_areas_f64[b, i] = dA_{b,i}/dr . v_pos  (exact JVP for coupled A(r)*T(r) cross-term!)
//   2. hvp_pos_f64[b, *, 3] = d/dr [ (sum g_i dA_i/dr) . v_pos ] (exact 2nd partial HVP!)
// Zero autograd graph, O(B*N) VRAM, ~300x faster than chunked PyTorch autograd HVP!
template <typename T>
__global__ void smooth_sasa_hvp_jvp_kernel(
    const T* __restrict__ pos,          // (B, N, 3)
    const T* __restrict__ v_pos,        // (B, N, 3)
    const T* __restrict__ radii,        // (N,)
    const T* __restrict__ dirs,         // (P, 3)
    const T* __restrict__ weights,      // (P,)
    const int64_t* __restrict__ idx,    // (N, K)
    const uint8_t* __restrict__ val,    // (N, K)
    const T* __restrict__ grad_areas,   // (B, N)
    double* __restrict__ hvp_pos_f64,   // (B, N, 3)
    double* __restrict__ dot_areas_f64, // (B, N)
    int B, int N, int P, int K,
    T inv_w, T half_w, T tiny_val, int splits) {
    __shared__ int32_t sm_j[SASA_K_CACHE];
    __shared__ T sm_x[SASA_K_CACHE];
    __shared__ T sm_y[SASA_K_CACHE];
    __shared__ T sm_z[SASA_K_CACHE];
    __shared__ T sm_vx[SASA_K_CACHE];
    __shared__ T sm_vy[SASA_K_CACHE];
    __shared__ T sm_vz[SASA_K_CACHE];
    __shared__ T sm_r[SASA_K_CACHE];
    __shared__ T sm_cut2[SASA_K_CACHE];
    __shared__ double sm_hj[SASA_K_CACHE][3];
    __shared__ int32_t sm_k_eff;
    __shared__ double sm_red[24];

    int bi = blockIdx.x;
    int sp = blockIdx.y;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    if (K == 0) return;

    T rix = pos[bi * 3 + 0];
    T riy = pos[bi * 3 + 1];
    T riz = pos[bi * 3 + 2];
    T vix = v_pos[bi * 3 + 0];
    T viy = v_pos[bi * 3 + 1];
    T viz = v_pos[bi * 3 + 2];
    T Ri = radii[i];
    T Ri2 = Ri * Ri;
    T ga = grad_areas[bi];
    T pref_hvp_base = ga * Ri2 * inv_w;
    T pref_jvp_base = Ri2 * inv_w;

    if (tid == 0) sm_k_eff = 0;
    __syncthreads();
    int k_limit = min(K, SASA_K_CACHE);
    for (int k = tid; k < k_limit; k += blockDim.x) {
        if (val[(size_t)i * K + k]) {
            int j = (int)idx[(size_t)i * K + k];
            int bj = b * N + j;
            int slot = atomicAdd(&sm_k_eff, 1);
            T Rj = radii[j];
            T cut = Rj + half_w;
            sm_j[slot] = j;
            sm_x[slot] = pos[bj * 3 + 0];
            sm_y[slot] = pos[bj * 3 + 1];
            sm_z[slot] = pos[bj * 3 + 2];
            sm_vx[slot] = v_pos[bj * 3 + 0];
            sm_vy[slot] = v_pos[bj * 3 + 1];
            sm_vz[slot] = v_pos[bj * 3 + 2];
            sm_r[slot] = Rj;
            sm_cut2[slot] = cut * cut;
            sm_hj[slot][0] = 0.0;
            sm_hj[slot][1] = 0.0;
            sm_hj[slot][2] = 0.0;
        }
    }
    __syncthreads();
    int k_eff = sm_k_eff;

    int p_start = (P * sp) / splits;
    int p_end = (P * (sp + 1)) / splits;

    double hix = 0.0, hiy = 0.0, hiz = 0.0;
    double jvp_acc = 0.0;

    constexpr int MAX_ACT = 8;
    int act_k[MAX_ACT];
    T act_h[MAX_ACT];
    T act_dh[MAX_ACT];
    T act_d2h[MAX_ACT];
    T act_invr[MAX_ACT];
    T act_dx[MAX_ACT];
    T act_dy[MAX_ACT];
    T act_dz[MAX_ACT];
    T act_dvx[MAX_ACT];
    T act_dvy[MAX_ACT];
    T act_dvz[MAX_ACT];
    T act_dr[MAX_ACT];

    for (int p = p_start + tid; p < p_end; p += blockDim.x) {
        T px = d_fma(Ri, dirs[p * 3 + 0], rix);
        T py = d_fma(Ri, dirs[p * 3 + 1], riy);
        T pz = d_fma(Ri, dirs[p * 3 + 2], riz);

        bool buried = false;
        int n_act = 0;
        T prod_all = T(1);

        for (int k = 0; k < k_eff; ++k) {
            T dx = px - sm_x[k];
            T dy = py - sm_y[k];
            T dz = pz - sm_z[k];
            T dist2 = dx * dx + dy * dy + dz * dz;
            if (dist2 >= sm_cut2[k]) continue;
            T dist = d_sqrt(max(dist2, tiny_val));
            T t = (dist - sm_r[k]) * inv_w + T(0.5);
            if (t <= T(0)) {
                buried = true;
                break;
            }
            if (t < T(1)) {
                T t2 = t * t;
                T om = T(1) - t;
                T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                prod_all *= h;
                if (n_act < MAX_ACT) {
                    T dh = T(30) * t2 * om * om;
                    T d2h = T(60) * t * om * (T(1) - T(2) * t);
                    T invr = (dist2 > T(0)) ? (T(1) / dist) : T(0);
                    T dvx = vix - sm_vx[k];
                    T dvy = viy - sm_vy[k];
                    T dvz = viz - sm_vz[k];
                    T dr = (dx * dvx + dy * dvy + dz * dvz) * invr;
                    act_k[n_act] = k;
                    act_h[n_act] = h;
                    act_dh[n_act] = dh;
                    act_d2h[n_act] = d2h;
                    act_invr[n_act] = invr;
                    act_dx[n_act] = dx;
                    act_dy[n_act] = dy;
                    act_dz[n_act] = dz;
                    act_dvx[n_act] = dvx;
                    act_dvy[n_act] = dvy;
                    act_dvz[n_act] = dvz;
                    act_dr[n_act] = dr;
                }
                n_act += 1;
            }
        }
        if (!buried && K > SASA_K_CACHE) {
            for (int k = SASA_K_CACHE; k < K; ++k) {
                if (!val[(size_t)i * K + k]) continue;
                int j = (int)idx[(size_t)i * K + k];
                int bj = b * N + j;
                T Rj = radii[j];
                T dx = px - pos[bj * 3 + 0];
                T dy = py - pos[bj * 3 + 1];
                T dz = pz - pos[bj * 3 + 2];
                T dist2 = dx * dx + dy * dy + dz * dz;
                T cut = Rj + half_w;
                if (dist2 >= cut * cut) continue;
                T dist = d_sqrt(max(dist2, tiny_val));
                T t = (dist - Rj) * inv_w + T(0.5);
                if (t <= T(0)) {
                    buried = true;
                    break;
                }
                if (t < T(1)) {
                    T t2 = t * t;
                    T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                    prod_all *= h;
                    n_act += 1;
                }
            }
        }

        if (buried || n_act == 0) continue;

        T wp = weights[p];
        T cp_jvp = pref_jvp_base * wp;
        T cp_hvp = pref_hvp_base * wp;

        if (n_act <= MAX_ACT && K <= SASA_K_CACHE) {
            // Register-only exact JVP + HVP (zero divisions by h_m, zero Pass-2!)
            for (int m = 0; m < n_act; ++m) {
                T loo = T(1);
                for (int n = 0; n < n_act; ++n) {
                    if (n != m) loo *= act_h[n];
                }
                // JVP contribution: Ri^2 * wp * (1/w) * loo * dh_m * dr_m
                jvp_acc += (double)(cp_jvp * loo * act_dh[m] * act_dr[m]);

                if (ga != T(0)) {
                    T cross = T(0);
                    for (int n = 0; n < n_act; ++n) {
                        if (n == m) continue;
                        T loo2 = T(1);
                        for (int q = 0; q < n_act; ++q) {
                            if (q != m && q != n) loo2 *= act_h[q];
                        }
                        cross += loo2 * (act_dh[n] * act_dr[n] * inv_w);
                    }
                    T invr = act_invr[m];
                    T dh_over_r = act_dh[m] * invr;
                    T c_d = cp_hvp * (
                        loo * (act_d2h[m] * inv_w - dh_over_r) * (act_dr[m] * invr)
                        + cross * dh_over_r
                    );
                    T c_dv = cp_hvp * loo * dh_over_r;
                    double hx = (double)(c_d * act_dx[m] + c_dv * act_dvx[m]);
                    double hy = (double)(c_d * act_dy[m] + c_dv * act_dvy[m]);
                    double hz = (double)(c_d * act_dz[m] + c_dv * act_dvz[m]);
                    hix += hx; hiy += hy; hiz += hz;
                    int k = act_k[m];
                    atomicAdd(&sm_hj[k][0], -hx);
                    atomicAdd(&sm_hj[k][1], -hy);
                    atomicAdd(&sm_hj[k][2], -hz);
                }
            }
        } else {
            // General fallback for >8 active neighbours or K > 128:
            // First compute S_tot = sum_n (dh_n / h_n) * dr_n * inv_w
            T s_tot = T(0);
            for (int k = 0; k < k_eff; ++k) {
                T dx = px - sm_x[k], dy = py - sm_y[k], dz = pz - sm_z[k];
                T dist2 = dx * dx + dy * dy + dz * dz;
                if (dist2 >= sm_cut2[k]) continue;
                T dist = d_sqrt(max(dist2, tiny_val));
                T t = (dist - sm_r[k]) * inv_w + T(0.5);
                if (t > T(0) && t < T(1)) {
                    T t2 = t * t, om = T(1) - t;
                    T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                    T dh = T(30) * t2 * om * om;
                    T invr = (dist2 > T(0)) ? (T(1) / dist) : T(0);
                    T dr = (dx * (vix - sm_vx[k]) + dy * (viy - sm_vy[k]) + dz * (viz - sm_vz[k])) * invr;
                    if (h > T(0)) s_tot += (dh / h) * dr * inv_w;
                }
            }
            for (int k = SASA_K_CACHE; k < K; ++k) {
                if (!val[(size_t)i * K + k]) continue;
                int j = (int)idx[(size_t)i * K + k];
                int bj = b * N + j;
                T Rj = radii[j];
                T dx = px - pos[bj * 3 + 0], dy = py - pos[bj * 3 + 1], dz = pz - pos[bj * 3 + 2];
                T dist2 = dx * dx + dy * dy + dz * dz;
                T cut = Rj + half_w;
                if (dist2 >= cut * cut) continue;
                T dist = d_sqrt(max(dist2, tiny_val));
                T t = (dist - Rj) * inv_w + T(0.5);
                if (t > T(0) && t < T(1)) {
                    T t2 = t * t, om = T(1) - t;
                    T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                    T dh = T(30) * t2 * om * om;
                    T invr = (dist2 > T(0)) ? (T(1) / dist) : T(0);
                    T dr = (dx * (vix - v_pos[bj * 3 + 0]) + dy * (viy - v_pos[bj * 3 + 1]) + dz * (viz - v_pos[bj * 3 + 2])) * invr;
                    if (h > T(0)) s_tot += (dh / h) * dr * inv_w;
                }
            }
            jvp_acc += (double)(Ri2 * wp * prod_all * s_tot);
            if (ga != T(0)) {
                for (int k = 0; k < k_eff; ++k) {
                    T dx = px - sm_x[k], dy = py - sm_y[k], dz = pz - sm_z[k];
                    T dist2 = dx * dx + dy * dy + dz * dz;
                    if (dist2 >= sm_cut2[k]) continue;
                    T dist = d_sqrt(max(dist2, tiny_val));
                    T t = (dist - sm_r[k]) * inv_w + T(0.5);
                    if (t > T(0) && t < T(1)) {
                        T t2 = t * t, om = T(1) - t;
                        T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                        T dh = T(30) * t2 * om * om;
                        T d2h = T(60) * t * om * (T(1) - T(2) * t);
                        T invr = (dist2 > T(0)) ? (T(1) / dist) : T(0);
                        T dvx = vix - sm_vx[k], dvy = viy - sm_vy[k], dvz = viz - sm_vz[k];
                        T dr = (dx * dvx + dy * dvy + dz * dvz) * invr;
                        T loo = (h > T(0)) ? (prod_all / h) : T(0);
                        T term_k = (h > T(0)) ? ((dh / h) * dr * inv_w) : T(0);
                        T cross = loo * (s_tot - term_k);
                        T dh_over_r = dh * invr;
                        T c_d = cp_hvp * (loo * (d2h * inv_w - dh_over_r) * (dr * invr) + cross * dh_over_r);
                        T c_dv = cp_hvp * loo * dh_over_r;
                        double hx = (double)(c_d * dx + c_dv * dvx);
                        double hy = (double)(c_d * dy + c_dv * dvy);
                        double hz = (double)(c_d * dz + c_dv * dvz);
                        hix += hx; hiy += hy; hiz += hz;
                        atomicAdd(&sm_hj[k][0], -hx);
                        atomicAdd(&sm_hj[k][1], -hy);
                        atomicAdd(&sm_hj[k][2], -hz);
                    }
                }
                for (int k = SASA_K_CACHE; k < K; ++k) {
                    if (!val[(size_t)i * K + k]) continue;
                    int j = (int)idx[(size_t)i * K + k];
                    int bj = b * N + j;
                    T Rj = radii[j];
                    T dx = px - pos[bj * 3 + 0], dy = py - pos[bj * 3 + 1], dz = pz - pos[bj * 3 + 2];
                    T dist2 = dx * dx + dy * dy + dz * dz;
                    T cut = Rj + half_w;
                    if (dist2 >= cut * cut) continue;
                    T dist = d_sqrt(max(dist2, tiny_val));
                    T t = (dist - Rj) * inv_w + T(0.5);
                    if (t > T(0) && t < T(1)) {
                        T t2 = t * t, om = T(1) - t;
                        T h = t2 * t * d_fma(t, d_fma(T(6), t, T(-15)), T(10));
                        T dh = T(30) * t2 * om * om;
                        T d2h = T(60) * t * om * (T(1) - T(2) * t);
                        T invr = (dist2 > T(0)) ? (T(1) / dist) : T(0);
                        T dvx = vix - v_pos[bj * 3 + 0], dvy = viy - v_pos[bj * 3 + 1], dvz = viz - v_pos[bj * 3 + 2];
                        T dr = (dx * dvx + dy * dvy + dz * dvz) * invr;
                        T loo = (h > T(0)) ? (prod_all / h) : T(0);
                        T term_k = (h > T(0)) ? ((dh / h) * dr * inv_w) : T(0);
                        T cross = loo * (s_tot - term_k);
                        T dh_over_r = dh * invr;
                        T c_d = cp_hvp * (loo * (d2h * inv_w - dh_over_r) * (dr * invr) + cross * dh_over_r);
                        T c_dv = cp_hvp * loo * dh_over_r;
                        double hx = (double)(c_d * dx + c_dv * dvx);
                        double hy = (double)(c_d * dy + c_dv * dvy);
                        double hz = (double)(c_d * dz + c_dv * dvz);
                        hix += hx; hiy += hy; hiz += hz;
                        atomicAdd(&hvp_pos_f64[bj * 3 + 0], -hx);
                        atomicAdd(&hvp_pos_f64[bj * 3 + 1], -hy);
                        atomicAdd(&hvp_pos_f64[bj * 3 + 2], -hz);
                    }
                }
            }
        }
    }

    double sx = 0.0, sy = 0.0, sz = 0.0;
    block_reduce_sum3<double>(hix, hiy, hiz, sm_red, sx, sy, sz);
    double sj = block_reduce_sum<double>(jvp_acc, sm_red);
    if (tid == 0) {
        if (sx != 0.0 || sy != 0.0 || sz != 0.0) {
            atomicAdd(&hvp_pos_f64[bi * 3 + 0], sx);
            atomicAdd(&hvp_pos_f64[bi * 3 + 1], sy);
            atomicAdd(&hvp_pos_f64[bi * 3 + 2], sz);
        }
        if (sj != 0.0) {
            atomicAdd(&dot_areas_f64[bi], sj);
        }
    }
    for (int k = tid; k < k_eff; k += blockDim.x) {
        double hx = sm_hj[k][0];
        double hy = sm_hj[k][1];
        double hz = sm_hj[k][2];
        if (hx != 0.0 || hy != 0.0 || hz != 0.0) {
            int bj = b * N + sm_j[k];
            atomicAdd(&hvp_pos_f64[bj * 3 + 0], hx);
            atomicAdd(&hvp_pos_f64[bj * 3 + 1], hy);
            atomicAdd(&hvp_pos_f64[bj * 3 + 2], hz);
        }
    }
}

// ============================================================================
// Part 2: Fused Native CUDA Smooth-Atomic-Tensions (SMD-CDS & SM8-OLS-A)
// ============================================================================
// elem_type[N]: 0=other, 1=H, 2=C, 3=N, 4=O, 5=S

template <typename T>
__device__ __forceinline__ T smd_switch_val(T r, T r0, T w) {
    if (r0 <= T(0)) return T(0);
    T denom = (r - r0) - w;
    if (denom >= w / T(-80.0)) return T(0);
    return d_exp(w / denom);
}

template <typename T>
__device__ __forceinline__ void smd_switch_val_deriv(
    T r, T r0, T w, T& val, T& dval_dr) {
    if (r0 <= T(0)) {
        val = T(0);
        dval_dr = T(0);
        return;
    }
    T denom = (r - r0) - w;
    if (denom >= w / T(-80.0)) {
        val = T(0);
        dval_dr = T(0);
        return;
    }
    T v = d_exp(w / denom);
    val = v;
    dval_dr = v * (-w / (denom * denom));
}

// Pass 1: Carbon environment totals (total[b, j], oxy_total[b, j])
// Grid: (B * N), Block: 256
template <typename T>
__global__ void tensions_env_kernel(
    const T* __restrict__ pos,           // (B, N, 3)
    const T* __restrict__ env_ref,       // (N, N)
    const uint8_t* __restrict__ elem,    // (N,)
    T* __restrict__ env_total_out,       // (B, N)
    T* __restrict__ oxy_total_out,       // (B, N)
    int B, int N, T env_w) {
    __shared__ T sm_red[24];
    int bj = blockIdx.x;
    int b = bj / N;
    int j = bj - b * N;
    int tid = threadIdx.x;

    // Only carbons are queried for total/oxy_total by N atoms
    if (elem[j] != 2) {
        if (tid == 0) {
            env_total_out[bj] = T(0);
            oxy_total_out[bj] = T(0);
        }
        return;
    }

    T xj = pos[bj * 3 + 0];
    T yj = pos[bj * 3 + 1];
    T zj = pos[bj * 3 + 2];
    const T* ref_row = env_ref + (size_t)j * N;
    const T* pos_b = pos + (size_t)b * N * 3;

    T tot = T(0);
    T oxy = T(0);
    for (int q = tid; q < N; q += blockDim.x) {
        if (q == j) continue;
        T r0 = ref_row[q];
        if (r0 <= T(0)) continue;
        T dx = xj - pos_b[q * 3 + 0];
        T dy = yj - pos_b[q * 3 + 1];
        T dz = zj - pos_b[q * 3 + 2];
        T r = d_sqrt(dx * dx + dy * dy + dz * dz);
        T sw = smd_switch_val(r, r0, env_w);
        tot += sw;
        if (elem[q] == 4) oxy += sw;
    }

    T s0 = T(0), s1 = T(0), s2 = T(0);
    block_reduce_sum3<T>(tot, oxy, T(0), sm_red, s0, s1, s2);
    if (tid == 0) {
        env_total_out[bj] = s0;
        oxy_total_out[bj] = s1;
    }
}

// Pass 2: Atomic tensions[b, i] + saved (cn[b, i], rtkk[b, i]) for backward
// Grid: (B * N), Block: 256
template <typename T>
__global__ void tensions_fwd_kernel(
    const T* __restrict__ pos,           // (B, N, 3)
    const T* __restrict__ base,          // (N,)
    const T* __restrict__ h_coeff,       // (N,)
    const T* __restrict__ cot_ref,       // (N, N)
    const T* __restrict__ cot_w,         // (N, N)
    const T* __restrict__ env_ref,       // (N, N)
    const T* __restrict__ o_coeff,       // (N, N)
    const T* __restrict__ s_coeff,       // (N, N)
    const uint8_t* __restrict__ elem,    // (N,)
    const T* __restrict__ env_total,     // (B, N)
    const T* __restrict__ oxy_total,     // (B, N)
    T* __restrict__ tension_out,         // (B, N)
    T* __restrict__ cn_out,              // (B, N)
    T* __restrict__ rtkk_out,            // (B, N)
    int B, int N,
    T s101, T s102, T s105, T s110, T s111, T s116,
    T cc1_r0, T cc1_w, T cc2_r0, T cc2_w, T tri_r0, T tri_w, T env_w) {
    __shared__ T sm_red[24];
    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    uint8_t ei = elem[i];
    if (ei == 0) {
        if (tid == 0) {
            tension_out[bi] = base[i];
            cn_out[bi] = T(0);
            rtkk_out[bi] = T(0);
        }
        return;
    }

    T xi = pos[bi * 3 + 0];
    T yi = pos[bi * 3 + 1];
    T zi = pos[bi * 3 + 2];
    const T* pos_b = pos + (size_t)b * N * 3;
    const T* ref_row = cot_ref + (size_t)i * N;
    const T* w_row = cot_w + (size_t)i * N;

    T a0 = T(0), a1 = T(0), a2 = T(0);
    if (ei == 1) { // H
        for (int j = tid; j < N; j += blockDim.x) {
            if (j == i) continue;
            T r0 = ref_row[j];
            if (r0 <= T(0)) continue;
            T dx = xi - pos_b[j * 3 + 0];
            T dy = yi - pos_b[j * 3 + 1];
            T dz = zi - pos_b[j * 3 + 2];
            T r = d_sqrt(dx * dx + dy * dy + dz * dz);
            a0 += smd_switch_val(r, r0, w_row[j]) * h_coeff[j];
        }
    } else if (ei == 4) { // O
        const T* oc_row = o_coeff + (size_t)i * N;
        for (int j = tid; j < N; j += blockDim.x) {
            if (j == i) continue;
            T r0 = ref_row[j];
            if (r0 <= T(0)) continue;
            T dx = xi - pos_b[j * 3 + 0];
            T dy = yi - pos_b[j * 3 + 1];
            T dz = zi - pos_b[j * 3 + 2];
            T r = d_sqrt(dx * dx + dy * dy + dz * dz);
            a0 += smd_switch_val(r, r0, w_row[j]) * oc_row[j];
        }
    } else if (ei == 5) { // S
        const T* sc_row = s_coeff + (size_t)i * N;
        for (int j = tid; j < N; j += blockDim.x) {
            if (j == i) continue;
            T r0 = ref_row[j];
            if (r0 <= T(0)) continue;
            T dx = xi - pos_b[j * 3 + 0];
            T dy = yi - pos_b[j * 3 + 1];
            T dz = zi - pos_b[j * 3 + 2];
            T r = d_sqrt(dx * dx + dy * dy + dz * dz);
            a0 += smd_switch_val(r, r0, w_row[j]) * sc_row[j];
        }
    } else if (ei == 2) { // C: a0=cc1, a1=cc2, a2=cn
        for (int j = tid; j < N; j += blockDim.x) {
            if (j == i) continue;
            uint8_t ej = elem[j];
            if (ej != 2 && ej != 3) continue;
            T dx = xi - pos_b[j * 3 + 0];
            T dy = yi - pos_b[j * 3 + 1];
            T dz = zi - pos_b[j * 3 + 2];
            T r = d_sqrt(dx * dx + dy * dy + dz * dz);
            if (ej == 2) {
                a0 += smd_switch_val(r, cc1_r0, cc1_w);
                a1 += smd_switch_val(r, cc2_r0, cc2_w);
            } else { // ej == 3 (N)
                a2 += smd_switch_val(r, ref_row[j], w_row[j]);
            }
        }
    } else if (ei == 3) { // N: a0=rtkk, a1=carbonyl, a2=triple
        for (int j = tid; j < N; j += blockDim.x) {
            if (j == i || elem[j] != 2) continue;
            T dx = xi - pos_b[j * 3 + 0];
            T dy = yi - pos_b[j * 3 + 1];
            T dz = zi - pos_b[j * 3 + 2];
            T r = d_sqrt(dx * dx + dy * dy + dz * dz);
            T cot_ij = smd_switch_val(r, ref_row[j], w_row[j]);
            if (cot_ij != T(0)) {
                T env_ji = smd_switch_val(r, env_ref[(size_t)j * N + i], env_w);
                T c_env = env_total[b * N + j] - env_ji;
                a0 += cot_ij * c_env * c_env;
                a1 += cot_ij * oxy_total[b * N + j];
            }
            a2 += smd_switch_val(r, tri_r0, tri_w);
        }
    }

    T s0 = T(0), s1 = T(0), s2 = T(0);
    block_reduce_sum3<T>(a0, a1, a2, sm_red, s0, s1, s2);
    if (tid == 0) {
        T val = base[i];
        T cn_v = T(0);
        T rtkk_v = T(0);
        if (ei == 1 || ei == 4 || ei == 5) {
            val += s0;
        } else if (ei == 2) {
            cn_v = s2;
            val += s0 * s101 + s1 * s102 + s2 * s2 * s110;
        } else if (ei == 3) {
            rtkk_v = s0;
            T rtkk_term = (s0 > T(0)) ? d_pow(s0, T(1.3)) : T(0);
            val += rtkk_term * s105 + s1 * s111 + s2 * s116;
        }
        tension_out[bi] = val;
        cn_out[bi] = cn_v;
        rtkk_out[bi] = rtkk_v;
    }
}

// Backward Pass 1: direct pairwise gradients + accumulate adj_total/adj_oxy onto carbons
template <typename T>
__global__ void tensions_bwd1_kernel(
    const T* __restrict__ pos,           // (B, N, 3)
    const T* __restrict__ h_coeff,       // (N,)
    const T* __restrict__ cot_ref,       // (N, N)
    const T* __restrict__ cot_w,         // (N, N)
    const T* __restrict__ env_ref,       // (N, N)
    const T* __restrict__ o_coeff,       // (N, N)
    const T* __restrict__ s_coeff,       // (N, N)
    const uint8_t* __restrict__ elem,    // (N,)
    const T* __restrict__ env_total,     // (B, N)
    const T* __restrict__ oxy_total,     // (B, N)
    const T* __restrict__ cn_saved,      // (B, N)
    const T* __restrict__ rtkk_saved,    // (B, N)
    const T* __restrict__ grad_tension,  // (B, N)
    double* __restrict__ grad_pos_f64,   // (B, N, 3)
    double* __restrict__ adj_total_f64,  // (B, N)
    double* __restrict__ adj_oxy_f64,    // (B, N)
    int B, int N,
    T s101, T s102, T s105, T s110, T s111, T s116,
    T cc1_r0, T cc1_w, T cc2_r0, T cc2_w, T tri_r0, T tri_w, T env_w) {
    __shared__ double sm_red[24];
    int bi = blockIdx.x;
    int b = bi / N;
    int i = bi - b * N;
    int tid = threadIdx.x;

    uint8_t ei = elem[i];
    T gt_i = grad_tension[bi];
    if (ei == 0 || gt_i == T(0)) return;

    T xi = pos[bi * 3 + 0];
    T yi = pos[bi * 3 + 1];
    T zi = pos[bi * 3 + 2];
    const T* pos_b = pos + (size_t)b * N * 3;
    const T* ref_row = cot_ref + (size_t)i * N;
    const T* w_row = cot_w + (size_t)i * N;

    double gix = 0.0, giy = 0.0, giz = 0.0;

    T cn_i = cn_saved[bi];
    T rtkk_i = rtkk_saved[bi];
    T drtkk_i = (ei == 3 && rtkk_i > T(0))
        ? (gt_i * s105 * T(1.3) * d_pow(rtkk_i, T(0.3)))
        : T(0);

    for (int j = tid; j < N; j += blockDim.x) {
        if (j == i) continue;
        T dx = xi - pos_b[j * 3 + 0];
        T dy = yi - pos_b[j * 3 + 1];
        T dz = zi - pos_b[j * 3 + 2];
        T r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= T(0)) continue;
        T r = d_sqrt(r2);
        T dE_dr = T(0);

        if (ei == 1) { // H
            T v, dv;
            smd_switch_val_deriv(r, ref_row[j], w_row[j], v, dv);
            dE_dr = gt_i * h_coeff[j] * dv;
        } else if (ei == 4) { // O
            T v, dv;
            smd_switch_val_deriv(r, ref_row[j], w_row[j], v, dv);
            dE_dr = gt_i * o_coeff[(size_t)i * N + j] * dv;
        } else if (ei == 5) { // S
            T v, dv;
            smd_switch_val_deriv(r, ref_row[j], w_row[j], v, dv);
            dE_dr = gt_i * s_coeff[(size_t)i * N + j] * dv;
        } else if (ei == 2) { // C
            uint8_t ej = elem[j];
            if (ej == 2) {
                T v1, dv1, v2, dv2;
                smd_switch_val_deriv(r, cc1_r0, cc1_w, v1, dv1);
                smd_switch_val_deriv(r, cc2_r0, cc2_w, v2, dv2);
                dE_dr = gt_i * (s101 * dv1 + s102 * dv2);
            } else if (ej == 3) {
                T v, dv;
                smd_switch_val_deriv(r, ref_row[j], w_row[j], v, dv);
                dE_dr = gt_i * (T(2) * cn_i * s110) * dv;
            }
        } else if (ei == 3) { // N
            if (elem[j] == 2) {
                int bj = b * N + j;
                T cot_ij, dcot_ij;
                smd_switch_val_deriv(r, ref_row[j], w_row[j], cot_ij, dcot_ij);
                T env_ji, denv_ji;
                smd_switch_val_deriv(r, env_ref[(size_t)j * N + i], env_w, env_ji, denv_ji);
                T c_env = env_total[bj] - env_ji;
                T vtri, dvtri;
                smd_switch_val_deriv(r, tri_r0, tri_w, vtri, dvtri);

                dE_dr = drtkk_i * (dcot_ij * c_env * c_env - T(2) * cot_ij * c_env * denv_ji)
                      + gt_i * s111 * oxy_total[bj] * dcot_ij
                      + gt_i * s116 * dvtri;

                if (cot_ij != T(0)) {
                    double at = (double)(drtkk_i * cot_ij * T(2) * c_env);
                    double ao = (double)(gt_i * s111 * cot_ij);
                    if (at != 0.0) atomicAdd(&adj_total_f64[bj], at);
                    if (ao != 0.0) atomicAdd(&adj_oxy_f64[bj], ao);
                }
            }
        }

        if (dE_dr != T(0)) {
            T coeff = dE_dr / r;
            double gx = (double)(coeff * dx);
            double gy = (double)(coeff * dy);
            double gz = (double)(coeff * dz);
            gix += gx; giy += gy; giz += gz;
            int bj = b * N + j;
            atomicAdd(&grad_pos_f64[bj * 3 + 0], -gx);
            atomicAdd(&grad_pos_f64[bj * 3 + 1], -gy);
            atomicAdd(&grad_pos_f64[bj * 3 + 2], -gz);
        }
    }

    double sx = 0.0, sy = 0.0, sz = 0.0;
    block_reduce_sum3<double>(gix, giy, giz, sm_red, sx, sy, sz);
    if (tid == 0 && (sx != 0.0 || sy != 0.0 || sz != 0.0)) {
        atomicAdd(&grad_pos_f64[bi * 3 + 0], sx);
        atomicAdd(&grad_pos_f64[bi * 3 + 1], sy);
        atomicAdd(&grad_pos_f64[bi * 3 + 2], sz);
    }
}

// Backward Pass 2: propagate adj_total[b, j] and adj_oxy[b, j] through carbon environments
template <typename T>
__global__ void tensions_bwd2_kernel(
    const T* __restrict__ pos,             // (B, N, 3)
    const T* __restrict__ env_ref,         // (N, N)
    const uint8_t* __restrict__ elem,      // (N,)
    const double* __restrict__ adj_total,  // (B, N)
    const double* __restrict__ adj_oxy,    // (B, N)
    double* __restrict__ grad_pos_f64,     // (B, N, 3)
    int B, int N, T env_w) {
    __shared__ double sm_red[24];
    int bj = blockIdx.x;
    int b = bj / N;
    int j = bj - b * N;
    int tid = threadIdx.x;

    double at = adj_total[bj];
    double ao = adj_oxy[bj];
    if (elem[j] != 2 || (at == 0.0 && ao == 0.0)) return;

    T xj = pos[bj * 3 + 0];
    T yj = pos[bj * 3 + 1];
    T zj = pos[bj * 3 + 2];
    const T* pos_b = pos + (size_t)b * N * 3;
    const T* ref_row = env_ref + (size_t)j * N;

    double gjx = 0.0, gjy = 0.0, gjz = 0.0;
    for (int q = tid; q < N; q += blockDim.x) {
        if (q == j) continue;
        T r0 = ref_row[q];
        if (r0 <= T(0)) continue;
        double w_env = at + (elem[q] == 4 ? ao : 0.0);
        if (w_env == 0.0) continue;
        T dx = xj - pos_b[q * 3 + 0];
        T dy = yj - pos_b[q * 3 + 1];
        T dz = zj - pos_b[q * 3 + 2];
        T r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= T(0)) continue;
        T r = d_sqrt(r2);
        T v, dv;
        smd_switch_val_deriv(r, r0, env_w, v, dv);
        if (dv != T(0)) {
            double coeff = w_env * (double)dv / (double)r;
            double gx = coeff * (double)dx;
            double gy = coeff * (double)dy;
            double gz = coeff * (double)dz;
            gjx += gx; gjy += gy; gjz += gz;
            int bq = b * N + q;
            atomicAdd(&grad_pos_f64[bq * 3 + 0], -gx);
            atomicAdd(&grad_pos_f64[bq * 3 + 1], -gy);
            atomicAdd(&grad_pos_f64[bq * 3 + 2], -gz);
        }
    }

    double sx = 0.0, sy = 0.0, sz = 0.0;
    block_reduce_sum3<double>(gjx, gjy, gjz, sm_red, sx, sy, sz);
    if (tid == 0 && (sx != 0.0 || sy != 0.0 || sz != 0.0)) {
        atomicAdd(&grad_pos_f64[bj * 3 + 0], sx);
        atomicAdd(&grad_pos_f64[bj * 3 + 1], sy);
        atomicAdd(&grad_pos_f64[bj * 3 + 2], sz);
    }
}

} // anonymous namespace

extern "C" {

int sasa_build_nbr_f32(
    const float* pos, const float* radii,
    int64_t* raw_idx, uint8_t* raw_val,
    int32_t* d_meta, int32_t* h_meta_out,
    int B, int N, double width, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    if (N > 1) {
        cudaMemsetAsync(raw_val, 0, (size_t)N * N * sizeof(uint8_t), st);
    }
    cudaMemsetAsync(d_meta, 0, 2 * sizeof(int32_t), st);
    sasa_build_nbr_kernel<float><<<N, 256, 0, st>>>(
        pos, radii, raw_idx, raw_val, d_meta, B, N, (float)(0.5 * width));
    cudaMemcpyAsync(h_meta_out, d_meta, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return (int)cudaGetLastError();
}

int sasa_build_nbr_f64(
    const double* pos, const double* radii,
    int64_t* raw_idx, uint8_t* raw_val,
    int32_t* d_meta, int32_t* h_meta_out,
    int B, int N, double width, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    if (N > 1) {
        cudaMemsetAsync(raw_val, 0, (size_t)N * N * sizeof(uint8_t), st);
    }
    cudaMemsetAsync(d_meta, 0, 2 * sizeof(int32_t), st);
    sasa_build_nbr_kernel<double><<<N, 256, 0, st>>>(
        pos, radii, raw_idx, raw_val, d_meta, B, N, 0.5 * width);
    cudaMemcpyAsync(h_meta_out, d_meta, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return (int)cudaGetLastError();
}

int sasa_compact_nbr(
    const int64_t* src_idx, const uint8_t* src_val,
    int64_t* dst_idx, uint8_t* dst_val,
    int N, int K, void* stream) {
    int total = N * K;
    if (total > 0) {
        sasa_compact_nbr_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
            src_idx, src_val, dst_idx, dst_val, N, K);
    }
    return (int)cudaGetLastError();
}

int smooth_sasa_fwd_f32(
    const float* pos, const float* radii, const float* dirs, const float* weights,
    const int64_t* idx, const uint8_t* val,
    double* areas_f64, int B, int N, int P, int K,
    double width, double tiny_val, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    int splits = (BN < 32) ? 4 : ((BN < 96) ? 2 : 1);
    if (P < 512) splits = 1;
    if (splits > 1) cudaMemsetAsync(areas_f64, 0, (size_t)BN * sizeof(double), st);
    dim3 grid(BN, splits);
    smooth_sasa_fwd_kernel<float><<<grid, 256, 0, st>>>(
        pos, radii, dirs, weights, idx, val, areas_f64,
        B, N, P, K, (float)(1.0 / width), (float)(0.5 * width), (float)tiny_val, splits);
    return (int)cudaGetLastError();
}

int smooth_sasa_fwd_f64(
    const double* pos, const double* radii, const double* dirs, const double* weights,
    const int64_t* idx, const uint8_t* val,
    double* areas_f64, int B, int N, int P, int K,
    double width, double tiny_val, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    int splits = (BN < 32) ? 4 : ((BN < 96) ? 2 : 1);
    if (P < 512) splits = 1;
    if (splits > 1) cudaMemsetAsync(areas_f64, 0, (size_t)BN * sizeof(double), st);
    dim3 grid(BN, splits);
    smooth_sasa_fwd_kernel<double><<<grid, 256, 0, st>>>(
        pos, radii, dirs, weights, idx, val, areas_f64,
        B, N, P, K, 1.0 / width, 0.5 * width, tiny_val, splits);
    return (int)cudaGetLastError();
}

int smooth_sasa_bwd_f32(
    const float* pos, const float* radii, const float* dirs, const float* weights,
    const int64_t* idx, const uint8_t* val, const float* grad_areas,
    double* grad_pos_f64, int B, int N, int P, int K,
    double width, double tiny_val, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(grad_pos_f64, 0, (size_t)BN * 3 * sizeof(double), st);
    if (K == 0) return 0;
    int splits = (BN < 32) ? 4 : ((BN < 96) ? 2 : 1);
    if (P < 512) splits = 1;
    dim3 grid(BN, splits);
    smooth_sasa_bwd_kernel<float><<<grid, 256, 0, st>>>(
        pos, radii, dirs, weights, idx, val, grad_areas, grad_pos_f64,
        B, N, P, K, (float)(1.0 / width), (float)(0.5 * width), (float)tiny_val, splits);
    return (int)cudaGetLastError();
}

int smooth_sasa_bwd_f64(
    const double* pos, const double* radii, const double* dirs, const double* weights,
    const int64_t* idx, const uint8_t* val, const double* grad_areas,
    double* grad_pos_f64, int B, int N, int P, int K,
    double width, double tiny_val, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(grad_pos_f64, 0, (size_t)BN * 3 * sizeof(double), st);
    if (K == 0) return 0;
    int splits = (BN < 32) ? 4 : ((BN < 96) ? 2 : 1);
    if (P < 512) splits = 1;
    dim3 grid(BN, splits);
    smooth_sasa_bwd_kernel<double><<<grid, 256, 0, st>>>(
        pos, radii, dirs, weights, idx, val, grad_areas, grad_pos_f64,
        B, N, P, K, 1.0 / width, 0.5 * width, tiny_val, splits);
    return (int)cudaGetLastError();
}

int smooth_sasa_hvp_jvp_f32(
    const float* pos, const float* v_pos, const float* radii,
    const float* dirs, const float* weights,
    const int64_t* idx, const uint8_t* val, const float* grad_areas,
    double* hvp_pos_f64, double* dot_areas_f64, int B, int N, int P, int K,
    double width, double tiny_val, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(hvp_pos_f64, 0, (size_t)BN * 3 * sizeof(double), st);
    cudaMemsetAsync(dot_areas_f64, 0, (size_t)BN * sizeof(double), st);
    if (K == 0) return 0;
    int splits = (BN < 32) ? 4 : ((BN < 96) ? 2 : 1);
    if (P < 512) splits = 1;
    dim3 grid(BN, splits);
    smooth_sasa_hvp_jvp_kernel<float><<<grid, 256, 0, st>>>(
        pos, v_pos, radii, dirs, weights, idx, val, grad_areas,
        hvp_pos_f64, dot_areas_f64, B, N, P, K,
        (float)(1.0 / width), (float)(0.5 * width), (float)tiny_val, splits);
    return (int)cudaGetLastError();
}

int smooth_sasa_hvp_jvp_f64(
    const double* pos, const double* v_pos, const double* radii,
    const double* dirs, const double* weights,
    const int64_t* idx, const uint8_t* val, const double* grad_areas,
    double* hvp_pos_f64, double* dot_areas_f64, int B, int N, int P, int K,
    double width, double tiny_val, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(hvp_pos_f64, 0, (size_t)BN * 3 * sizeof(double), st);
    cudaMemsetAsync(dot_areas_f64, 0, (size_t)BN * sizeof(double), st);
    if (K == 0) return 0;
    int splits = (BN < 32) ? 4 : ((BN < 96) ? 2 : 1);
    if (P < 512) splits = 1;
    dim3 grid(BN, splits);
    smooth_sasa_hvp_jvp_kernel<double><<<grid, 256, 0, st>>>(
        pos, v_pos, radii, dirs, weights, idx, val, grad_areas,
        hvp_pos_f64, dot_areas_f64, B, N, P, K,
        1.0 / width, 0.5 * width, tiny_val, splits);
    return (int)cudaGetLastError();
}

int smooth_tensions_fwd_f32(
    const float* pos, const float* base, const float* h_coeff,
    const float* cot_ref, const float* cot_w, const float* env_ref,
    const float* o_coeff, const float* s_coeff, const uint8_t* elem,
    float* env_total, float* oxy_total, float* tension_out,
    float* cn_out, float* rtkk_out,
    int B, int N,
    double s101, double s102, double s105, double s110, double s111, double s116,
    double cc1_r0, double cc1_w, double cc2_r0, double cc2_w,
    double tri_r0, double tri_w, double env_w, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    tensions_env_kernel<float><<<BN, 256, 0, st>>>(
        pos, env_ref, elem, env_total, oxy_total, B, N, (float)env_w);
    tensions_fwd_kernel<float><<<BN, 256, 0, st>>>(
        pos, base, h_coeff, cot_ref, cot_w, env_ref, o_coeff, s_coeff, elem,
        env_total, oxy_total, tension_out, cn_out, rtkk_out, B, N,
        (float)s101, (float)s102, (float)s105, (float)s110, (float)s111, (float)s116,
        (float)cc1_r0, (float)cc1_w, (float)cc2_r0, (float)cc2_w,
        (float)tri_r0, (float)tri_w, (float)env_w);
    return (int)cudaGetLastError();
}

int smooth_tensions_fwd_f64(
    const double* pos, const double* base, const double* h_coeff,
    const double* cot_ref, const double* cot_w, const double* env_ref,
    const double* o_coeff, const double* s_coeff, const uint8_t* elem,
    double* env_total, double* oxy_total, double* tension_out,
    double* cn_out, double* rtkk_out,
    int B, int N,
    double s101, double s102, double s105, double s110, double s111, double s116,
    double cc1_r0, double cc1_w, double cc2_r0, double cc2_w,
    double tri_r0, double tri_w, double env_w, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    tensions_env_kernel<double><<<BN, 256, 0, st>>>(
        pos, env_ref, elem, env_total, oxy_total, B, N, env_w);
    tensions_fwd_kernel<double><<<BN, 256, 0, st>>>(
        pos, base, h_coeff, cot_ref, cot_w, env_ref, o_coeff, s_coeff, elem,
        env_total, oxy_total, tension_out, cn_out, rtkk_out, B, N,
        s101, s102, s105, s110, s111, s116,
        cc1_r0, cc1_w, cc2_r0, cc2_w, tri_r0, tri_w, env_w);
    return (int)cudaGetLastError();
}

int smooth_tensions_bwd_f32(
    const float* pos, const float* h_coeff,
    const float* cot_ref, const float* cot_w, const float* env_ref,
    const float* o_coeff, const float* s_coeff, const uint8_t* elem,
    const float* env_total, const float* oxy_total,
    const float* cn_saved, const float* rtkk_saved, const float* grad_tension,
    double* grad_pos_f64, double* adj_total_f64, double* adj_oxy_f64,
    int B, int N,
    double s101, double s102, double s105, double s110, double s111, double s116,
    double cc1_r0, double cc1_w, double cc2_r0, double cc2_w,
    double tri_r0, double tri_w, double env_w, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(grad_pos_f64, 0, (size_t)BN * 3 * sizeof(double), st);
    cudaMemsetAsync(adj_total_f64, 0, (size_t)BN * sizeof(double), st);
    cudaMemsetAsync(adj_oxy_f64, 0, (size_t)BN * sizeof(double), st);
    tensions_bwd1_kernel<float><<<BN, 256, 0, st>>>(
        pos, h_coeff, cot_ref, cot_w, env_ref, o_coeff, s_coeff, elem,
        env_total, oxy_total, cn_saved, rtkk_saved, grad_tension,
        grad_pos_f64, adj_total_f64, adj_oxy_f64, B, N,
        (float)s101, (float)s102, (float)s105, (float)s110, (float)s111, (float)s116,
        (float)cc1_r0, (float)cc1_w, (float)cc2_r0, (float)cc2_w,
        (float)tri_r0, (float)tri_w, (float)env_w);
    tensions_bwd2_kernel<float><<<BN, 256, 0, st>>>(
        pos, env_ref, elem, adj_total_f64, adj_oxy_f64, grad_pos_f64,
        B, N, (float)env_w);
    return (int)cudaGetLastError();
}

int smooth_tensions_bwd_f64(
    const double* pos, const double* h_coeff,
    const double* cot_ref, const double* cot_w, const double* env_ref,
    const double* o_coeff, const double* s_coeff, const uint8_t* elem,
    const double* env_total, const double* oxy_total,
    const double* cn_saved, const double* rtkk_saved, const double* grad_tension,
    double* grad_pos_f64, double* adj_total_f64, double* adj_oxy_f64,
    int B, int N,
    double s101, double s102, double s105, double s110, double s111, double s116,
    double cc1_r0, double cc1_w, double cc2_r0, double cc2_w,
    double tri_r0, double tri_w, double env_w, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    int BN = B * N;
    cudaMemsetAsync(grad_pos_f64, 0, (size_t)BN * 3 * sizeof(double), st);
    cudaMemsetAsync(adj_total_f64, 0, (size_t)BN * sizeof(double), st);
    cudaMemsetAsync(adj_oxy_f64, 0, (size_t)BN * sizeof(double), st);
    tensions_bwd1_kernel<double><<<BN, 256, 0, st>>>(
        pos, h_coeff, cot_ref, cot_w, env_ref, o_coeff, s_coeff, elem,
        env_total, oxy_total, cn_saved, rtkk_saved, grad_tension,
        grad_pos_f64, adj_total_f64, adj_oxy_f64, B, N,
        s101, s102, s105, s110, s111, s116,
        cc1_r0, cc1_w, cc2_r0, cc2_w, tri_r0, tri_w, env_w);
    tensions_bwd2_kernel<double><<<BN, 256, 0, st>>>(
        pos, env_ref, elem, adj_total_f64, adj_oxy_f64, grad_pos_f64,
        B, N, env_w);
    return (int)cudaGetLastError();
}

} // extern "C"
