// FP64 CUDA kernels for independent OBC-II/ACE E/F/H/HVP.
//
// Memory belongs to the caller.  This file never creates a stream, allocates CUDA
// memory, or transfers between host and device.  One warp owns each central atom,
// which keeps reductions deterministic for a fixed launch and avoids pair atomics.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include "_obc2_pair.h"

using maple_obc2::eval_descreening;
using maple_obc2::Margins;
using maple_obc2::update_margins;

constexpr int kEnergyMode = 0;
constexpr int kEnergyForcesMode = 1;
constexpr int kDirectionalMode = 2;
constexpr int kHessianMode = 3;
constexpr int kHeaderValues = 11;
struct AtomState {
    double born_radius;
    double born_first_derivative;
    double born_second_derivative;
    double born_weight;
    double self_energy;
    double nonpolar_energy;
    double pair_energy;
    double directional_integral;
    double mixed_directional;
    double matrix_action;
    Margins<double> margins;
    int invalid_born_radius;
    int invalid_pair_function;
};
struct DeviceBuffers {
    int atom_count;
    double self_factor, pair_factor, kj_per_hartree;
    double kink_margin, inner_kink_margin;
    int use_ace;
    const double *charges, *offset_radii, *scaled_radii, *positions, *direction;
    double* output;
    double *descreen_first, *descreen_second;
    double *radial_first, *radial_second, *radial_mixed;
    double* born_coupling;
    double *jacobian, *mixed_coupling, *contracted;
    AtomState* states;
    size_t position_stride, output_stride, workspace_stride;
};

template <class T>
__device__ inline T* frame_pointer(T* pointer, size_t bytes, int frame) {
    return pointer == nullptr ? nullptr
                              : reinterpret_cast<T*>(reinterpret_cast<char*>(pointer) + bytes * frame);
}
template <class T>
__device__ inline const T* frame_pointer(const T* pointer, size_t bytes, int frame) {
    return pointer == nullptr ? nullptr
                              : reinterpret_cast<const T*>(reinterpret_cast<const char*>(pointer) + bytes * frame);
}
__device__ inline DeviceBuffers frame_buffers(DeviceBuffers buffers, int frame) {
    buffers.positions += buffers.position_stride * frame;
    buffers.output += buffers.output_stride * frame;
    const size_t bytes = buffers.workspace_stride;
    buffers.descreen_first = frame_pointer(buffers.descreen_first, bytes, frame);
    buffers.descreen_second = frame_pointer(buffers.descreen_second, bytes, frame);
    buffers.radial_first = frame_pointer(buffers.radial_first, bytes, frame);
    buffers.radial_second = frame_pointer(buffers.radial_second, bytes, frame);
    buffers.radial_mixed = frame_pointer(buffers.radial_mixed, bytes, frame);
    buffers.born_coupling = frame_pointer(buffers.born_coupling, bytes, frame);
    buffers.jacobian = frame_pointer(buffers.jacobian, bytes, frame);
    buffers.mixed_coupling = frame_pointer(buffers.mixed_coupling, bytes, frame);
    buffers.contracted = frame_pointer(buffers.contracted, bytes, frame);
    buffers.states = frame_pointer(buffers.states, bytes, frame);
    return buffers;
}
__device__ inline double warp_sum(double x) {
#pragma unroll
    for (int k = 16; k; k /= 2) x += __shfl_down_sync(0xffffffffu, x, k);
    return x;
}
__device__ inline double warp_min(double x) {
#pragma unroll
    for (int k = 16; k; k /= 2) x = fmin(x, __shfl_down_sync(0xffffffffu, x, k));
    return x;
}
struct PairGeometry {
    double r, inv, u[3];
    __device__ inline PairGeometry(const double* x, int i, int j) {
#pragma unroll
        for (int t = 0; t < 3; t++) u[t] = 0.1 * x[3 * i + t] - 0.1 * x[3 * j + t];
        r = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        inv = r > 0.0 ? 1.0 / r : 0.0;
#pragma unroll
        for (int t = 0; t < 3; t++) u[t] *= inv;
    }
    __device__ inline double dot(const double* v, int i, int j) const {
        double r = 0;
#pragma unroll
        for (int k = 0; k < 3; k++) r += u[k] * (v[3 * i + k] - v[3 * j + k]);
        return r;
    }
};
// One warp per central atom, both directions evaluated, no unordered floating-point atomics.
template <int mode>
__device__ __forceinline__ void compute_born_body(DeviceBuffers b) {
    int i = blockIdx.x, lane = threadIdx.x, n = b.atom_count;
    double I = 0, o = b.offset_radii[i];
    Margins<double> m{INFINITY, INFINITY, INFINITY, INFINITY};
    for (int j = lane; j < n; j += 32) {
        if (i == j) continue;
        int k = i * n + j;
        PairGeometry d(b.positions, i, j);
        double sj = b.scaled_radii[j];
        m.min_coll = fmin(m.min_coll, d.r);
        update_margins(m, d.r, o, sj);
        auto z = eval_descreening(d.r, d.inv, o, sj, sj * sj,
                                  mode == kEnergyMode ? 0 : (mode == kEnergyForcesMode ? 1 : 2));
        I += z.I;
        if (mode != kEnergyMode) b.descreen_first[k] = z.dI;
        if (mode == kDirectionalMode || mode == kHessianMode) b.descreen_second[k] = z.d2I;
    }
    I = warp_sum(I);
    m.min_coll = warp_min(m.min_coll);
    m.min_step = warp_min(m.min_step);
    m.min_max_switch = warp_min(m.min_max_switch);
    m.min_inner_kink = warp_min(m.min_inner_kink);
    if (lane) return;
    AtomState& R = b.states[i];
    R.margins = m;
    double p = I * o, p2 = p * p, rad = o + 0.009;
    double t = tanh(p - 0.8 * p2 + 4.85 * p2 * p);
    double den = 1.0 / o - t / rad;
    R.invalid_born_radius = !isfinite(den) || den <= 0;
    double B = 1.0 / den, B2 = B * B;
    R.born_radius = B;
    if (mode != kEnergyMode) {
        double S = 1.0 - t * t;
        double tp = 1.0 - 1.6 * p + 14.55 * p2;
        R.born_first_derivative = B2 * S * tp * o / rad;
    }
    if (mode == kDirectionalMode || mode == kHessianMode) {
        double S = 1.0 - t * t;
        double tp = 1.0 - 1.6 * p + 14.55 * p2;
        double tpp = -1.6 + 29.1 * p;
        R.born_second_derivative = 2.0 * R.born_first_derivative * R.born_first_derivative / B +
                                   B2 * (o * o / rad) * S * (tpp - 2.0 * t * tp * tp);
    }
    R.self_energy = b.self_factor * (b.charges[i] * b.charges[i]) / B;
    double rb = rad / B, rb2 = rb * rb, ar = rad + 0.14;
    R.nonpolar_energy = b.use_ace ? 28.3919551 * (ar * ar) * (rb2 * rb2 * rb2) : 0.0;
}
template <int mode>
__global__ void compute_born(DeviceBuffers b) { compute_born_body<mode>(b); }
template <int mode>
__global__ void compute_born_batch(DeviceBuffers b) {
    compute_born_body<mode>(frame_buffers(b, int(blockIdx.y)));
}
template <int mode>
__device__ __forceinline__ void compute_radial_body(DeviceBuffers b) {
    int i = blockIdx.x, lane = threadIdx.x, n = b.atom_count;
    AtomState& ri = b.states[i];
    double Bi = ri.born_radius, Bpi = 0.0, qi = b.charges[i];
    if (mode != kEnergyMode) Bpi = ri.born_first_derivative;
    double pair = 0, eb = 0, ebb = 0, jv = 0, cv = 0;
    int invalid = 0;
    for (int j = lane; j < n; j += 32) {
        if (i == j) continue;
        int k = i * n + j;
        PairGeometry d(b.positions, i, j);
        double r = d.r, r2 = r * r, Bj = b.states[j].born_radius, P = Bi * Bj, ip = 1.0 / P;
        double w = r2 * 0.25 * ip, E = exp(-w), f2 = r2 + P * E;
        invalid |= (!isfinite(f2) || f2 <= 0.0);
        double fi = 1.0 / sqrt(f2), fi2 = 0.0, cq = b.pair_factor * (qi * b.charges[j]);
        if (i < j) pair += cq * fi;
        double fr = 0.0, fp = 0.0, vp = 0.0;
        if (mode != kEnergyMode) {
            fi2 = fi * fi;
            fr = r * (1.0 - 0.25 * E) * fi;
            fp = 0.5 * E * (1.0 + w) * fi;
            vp = -cq * fp * fi2;
            b.radial_first[k] = -cq * fr * fi2;
            eb += vp * Bj;
        }
        if (mode == kDirectionalMode || mode == kHessianMode) {
            double frr = (1.0 - 0.25 * E + 0.5 * w * E - fr * fr) * fi;
            double frp = (-0.25 * r * w * E * ip - fr * fp) * fi;
            double fpp = (0.5 * E * w * w * ip - fp * fp) * fi;
            double vpp = cq * (2.0 * fp * fp * fi - fpp) * fi2;
            double vrp = cq * (2.0 * fr * fp * fi - frp) * fi2;
            b.radial_second[k] = cq * (2.0 * fr * fr * fi - frr) * fi2;
            b.radial_mixed[k] = vrp;
            ebb += vpp * Bj * Bj;
            b.born_coupling[k] = (vp + vpp * P) * Bpi * b.states[j].born_first_derivative;
            if (mode == kDirectionalMode) {
                double du = d.dot(b.direction, i, j);
                jv += b.descreen_first[k] * du;
                cv += Bpi * vrp * Bj * du;
            }
        }
    }
    if (mode != kEnergyMode) eb = warp_sum(eb);
    pair = warp_sum(pair);
    if (mode == kDirectionalMode || mode == kHessianMode) ebb = warp_sum(ebb);
    if (mode == kDirectionalMode) {
        jv = warp_sum(jv);
        cv = warp_sum(cv);
    }
    invalid = __any_sync(0xffffffffu, invalid);
    if (lane) return;
    ri.pair_energy = pair;
    ri.invalid_pair_function = invalid;
    if (mode != kEnergyMode) {
        eb += -b.self_factor * (qi * qi) / (Bi * Bi) - 6.0 * ri.nonpolar_energy / Bi;
        ri.born_weight = eb * Bpi;
    }
    if (mode == kDirectionalMode || mode == kHessianMode) {
        ebb += 2.0 * b.self_factor * (qi * qi) / (Bi * Bi * Bi) +
               42.0 * ri.nonpolar_energy / (Bi * Bi);
        b.born_coupling[i * n + i] = ebb * Bpi * Bpi + eb * ri.born_second_derivative;
    }
    if (mode == kDirectionalMode) {
        ri.directional_integral = jv;
        ri.mixed_directional = cv;
    }
}
template <int mode>
__global__ void compute_radial(DeviceBuffers b) { compute_radial_body<mode>(b); }
template <int mode>
__global__ void compute_radial_batch(DeviceBuffers b) {
    compute_radial_body<mode>(frame_buffers(b, int(blockIdx.y)));
}
template <int mode>
__device__ __forceinline__ void write_header_and_matvec_body(DeviceBuffers b) {
    int i = blockIdx.x - 1, lane = threadIdx.x, n = b.atom_count;
    if (i >= 0) {
        double acc = 0;
        for (int j = lane; j < n; j += 32)
            acc += b.born_coupling[i * n + j] * b.states[j].directional_integral;
        acc = warp_sum(acc);
        if (!lane) b.states[i].matrix_action = acc + b.states[i].mixed_directional;
        return;
    }
    double pol = 0, np = 0, coll = INFINITY, step = INFINITY, sw = INFINITY, inner = INFINITY;
    int badb = 0, badp = 0;
    for (int j = lane; j < n; j += 32) {
        const AtomState& r = b.states[j];
        pol += r.self_energy + r.pair_energy;
        np += r.nonpolar_energy;
        coll = fmin(coll, r.margins.min_coll);
        step = fmin(step, r.margins.min_step);
        sw = fmin(sw, r.margins.min_max_switch);
        inner = fmin(inner, r.margins.min_inner_kink);
        badb |= r.invalid_born_radius;
        badp |= r.invalid_pair_function;
    }
    pol = warp_sum(pol);
    np = warp_sum(np);
    coll = warp_min(coll);
    step = warp_min(step);
    sw = warp_min(sw);
    inner = warp_min(inner);
    badb = __any_sync(0xffffffffu, badb);
    badp = __any_sync(0xffffffffu, badp);
    if (lane) return;
    auto p = b.output;
    p[0] = (pol + np) / b.kj_per_hartree;
    p[1] = pol / b.kj_per_hartree;
    p[2] = np / b.kj_per_hartree;
    p[3] = coll;
    p[4] = step;
    p[5] = sw;
    p[6] = coll <= b.kink_margin;
    p[7] = (mode == kEnergyMode)
               ? 0.0
               : ((mode == kEnergyForcesMode) ? (inner <= b.inner_kink_margin)
                                              : (step <= b.kink_margin || sw <= b.kink_margin));
    p[8] = badb;
    p[9] = badp;
    p[10] = !isfinite(pol + np);
}
template <int mode>
__global__ void write_header_and_matvec(DeviceBuffers b) { write_header_and_matvec_body<mode>(b); }
template <int mode>
__global__ void write_header_and_matvec_batch(DeviceBuffers b) {
    write_header_and_matvec_body<mode>(frame_buffers(b, int(blockIdx.y)));
}
template <int mode>
__device__ __forceinline__ void assemble_derivatives_body(DeviceBuffers b) {
    int i = blockIdx.x, lane = threadIdx.x, n = b.atom_count, D = 3 * n;
    double* out = b.output + kHeaderValues;
    const AtomState& ri = b.states[i];
    double g[3] = {}, hv[3] = {}, jd[3] = {}, cd[3] = {}, hd[9] = {};
    for (int j = lane; j < n; j += 32) {
        if (j == i) continue;
        int k = i * n + j, l = j * n + i;
        const AtomState& rj = b.states[j];
        PairGeometry d(b.positions, i, j);
        double ij = b.descreen_first[k], ji = b.descreen_first[l],
               G = b.radial_first[k] + ri.born_weight * ij + rj.born_weight * ji;
        if (mode != kHessianMode) {
#pragma unroll
            for (int a = 0; a < 3; a++) g[a] += G * d.u[a];
        }
        if (mode == kDirectionalMode || mode == kHessianMode) {
            double K = b.radial_second[k] + ri.born_weight * b.descreen_second[k] +
                       rj.born_weight * b.descreen_second[l],
                   go = G * d.inv;
            double cij = ri.born_first_derivative * b.radial_mixed[k] * rj.born_radius;
            if (mode == kDirectionalMode) {
                double cji = rj.born_first_derivative * b.radial_mixed[k] * ri.born_radius;
                double fac = (K - go) * d.dot(b.direction, i, j) + ri.matrix_action * ij +
                             rj.matrix_action * ji + ri.directional_integral * cij +
                             rj.directional_integral * cji;
#pragma unroll
                for (int a = 0; a < 3; a++)
                    hv[a] += fac * d.u[a] + go * (b.direction[3 * i + a] - b.direction[3 * j + a]);
            } else {
#pragma unroll
                for (int a = 0; a < 3; a++) {
                    double x = ij * d.u[a], y = cij * d.u[a];
                    jd[a] += x;
                    cd[a] += y;
                    b.jacobian[i * D + 3 * j + a] = -x;
                    b.mixed_coupling[i * D + 3 * j + a] = -y;
#pragma unroll
                    for (int c = 0; c < 3; c++) {
                        double z = (K - go) * d.u[a] * d.u[c] + (a == c ? go : 0.);
                        hd[3 * a + c] += z;
                        out[(3 * i + a) * D + 3 * j + c] = -z;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 3; a++) {
        if (mode == kHessianMode) {
            double jdiag = warp_sum(jd[a]), cdiag = warp_sum(cd[a]);
            if (!lane) {
                b.jacobian[i * D + 3 * i + a] = jdiag;
                b.mixed_coupling[i * D + 3 * i + a] = cdiag;
            }
#pragma unroll
            for (int c = 0; c < 3; c++) {
                double z = warp_sum(hd[3 * a + c]);
                if (!lane) out[(3 * i + a) * D + 3 * i + c] = z;
            }
        } else {
            double f = warp_sum(g[a]);
            if (!lane) out[3 * i + a] = -0.1 / b.kj_per_hartree * f;
            if (mode == kDirectionalMode) {
                double z = warp_sum(hv[a]);
                if (!lane) out[D + 3 * i + a] = 0.01 / b.kj_per_hartree * z;
            }
        }
    }
}
template <int mode>
__global__ void assemble_derivatives(DeviceBuffers b) { assemble_derivatives_body<mode>(b); }
template <int mode>
__global__ void assemble_derivatives_batch(DeviceBuffers b) {
    assemble_derivatives_body<mode>(frame_buffers(b, int(blockIdx.y)));
}
// The coupling matrix is N x N.  The Jacobian, mixed coupling, and contracted
// arrays are N x 3N.  The matrix-free HVP path never allocates or launches these.
__global__ void form_contracted_rows(DeviceBuffers b) {
    int D = 3 * b.atom_count, i = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= D) return;
    double val = b.mixed_coupling[i * D + col];
    for (int k = 0; k < b.atom_count; k++)
        val += b.born_coupling[i * b.atom_count + k] * b.jacobian[k * D + col];
    b.contracted[i * D + col] = val;
}
__global__ void contract_hessian(DeviceBuffers b) {
    int D = 3 * b.atom_count, r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D || c < r) return;
    double* H = b.output + kHeaderValues;
    double val = H[r * D + c];
    for (int k = 0; k < b.atom_count; k++)
        val += b.jacobian[k * D + r] * b.contracted[k * D + c] +
               b.mixed_coupling[k * D + r] * b.jacobian[k * D + c];
    val *= 0.01 / b.kj_per_hartree;
    H[r * D + c] = val;
    H[c * D + r] = val;
}

__device__ __forceinline__ void mark_nonfinite_body(double* output, size_t values) {
    size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < values && !isfinite(output[kHeaderValues + index])) {
        atomicExch(reinterpret_cast<unsigned long long*>(output + 10), __double_as_longlong(1.0));
    }
}
__global__ void mark_nonfinite(double* output, size_t values) {
    mark_nonfinite_body(output, values);
}
__global__ void mark_nonfinite_batch(DeviceBuffers buffers, size_t values) {
    buffers = frame_buffers(buffers, int(blockIdx.y));
    mark_nonfinite_body(buffers.output, values);
}

constexpr int kMaximumAtoms = 1024;
constexpr int kThreadsPerWarp = 32;
constexpr int kDenseThreads = 64;
constexpr int kErrorInvalidMode = 10001;
constexpr int kErrorInvalidArgument = 10002;
constexpr int kErrorWorkspaceTooSmall = 10003;
constexpr int kErrorOutputTooSmall = 10004;
constexpr int kErrorSizeOverflow = 10005;

inline bool checked_multiply(size_t left, size_t right, size_t* result) {
    if (left != 0 && right > std::numeric_limits<size_t>::max() / left) return false;
    *result = left * right;
    return true;
}

inline bool valid_mode(int mode) {
    return mode == kEnergyMode || mode == kEnergyForcesMode || mode == kDirectionalMode ||
           mode == kHessianMode;
}

inline bool aligned_double_pointer(const void* pointer) {
    return reinterpret_cast<uintptr_t>(pointer) % alignof(double) == 0;
}

inline size_t output_values(int n, int mode) {
    size_t atoms = size_t(n);
    if (mode == kEnergyMode) return kHeaderValues;
    if (mode == kEnergyForcesMode) return kHeaderValues + 3 * atoms;
    if (mode == kDirectionalMode) return kHeaderValues + 6 * atoms;
    return kHeaderValues + 9 * atoms * atoms;
}

// Energy uses one AtomState per atom.  Energy plus forces adds two N^2 pair
// arrays.  HVP uses six N^2 pair arrays.  Hessian adds three N x 3N arrays.
// AtomState is naturally aligned because every preceding array is double.
extern "C" size_t obc2_workspace_bytes(int n, int mode) {
    if (n < 1 || n > kMaximumAtoms || !valid_mode(mode)) return 0;
    size_t pairs;
    if (!checked_multiply(size_t(n), size_t(n), &pairs)) return 0;
    size_t pair_arrays =
        mode == kEnergyMode ? 0
                            : (mode == kEnergyForcesMode ? 2 : (mode == kDirectionalMode ? 6 : 15));
    size_t doubles;
    if (!checked_multiply(pair_arrays, pairs, &doubles)) return 0;
    size_t double_bytes;
    if (!checked_multiply(doubles, sizeof(double), &double_bytes)) return 0;
    size_t row_bytes;
    if (!checked_multiply(size_t(n), sizeof(AtomState), &row_bytes)) return 0;
    if (double_bytes > std::numeric_limits<size_t>::max() - row_bytes) return 0;
    return double_bytes + row_bytes;
}

inline void bind_workspace(DeviceBuffers* buffers, int mode, void* workspace) {
    size_t pairs = size_t(buffers->atom_count) * size_t(buffers->atom_count);
    auto* values = static_cast<double*>(workspace);
    if (mode == kEnergyMode) {
        buffers->descreen_first = buffers->descreen_second = buffers->radial_first = nullptr;
        buffers->radial_second = buffers->radial_mixed = buffers->born_coupling = nullptr;
        buffers->jacobian = buffers->mixed_coupling = buffers->contracted = nullptr;
        buffers->states = reinterpret_cast<AtomState*>(values);
        return;
    }
    buffers->descreen_first = values;
    buffers->radial_first = buffers->descreen_first + pairs;
    if (mode == kEnergyForcesMode) {
        buffers->descreen_second = buffers->radial_second = buffers->radial_mixed =
            buffers->born_coupling = nullptr;
        buffers->jacobian = buffers->mixed_coupling = buffers->contracted = nullptr;
        buffers->states = reinterpret_cast<AtomState*>(buffers->radial_first + pairs);
        return;
    }
    buffers->descreen_second = buffers->radial_first + pairs;
    buffers->radial_second = buffers->descreen_second + pairs;
    buffers->radial_mixed = buffers->radial_second + pairs;
    buffers->born_coupling = buffers->radial_mixed + pairs;
    values = buffers->born_coupling + pairs;
    if (mode == kDirectionalMode) {
        buffers->jacobian = buffers->mixed_coupling = buffers->contracted = nullptr;
        buffers->states = reinterpret_cast<AtomState*>(values);
        return;
    }
    int dimensions = 3 * buffers->atom_count;
    buffers->jacobian = values;
    buffers->mixed_coupling = buffers->jacobian + size_t(buffers->atom_count) * dimensions;
    buffers->contracted = buffers->mixed_coupling + size_t(buffers->atom_count) * dimensions;
    values = buffers->contracted + size_t(buffers->atom_count) * dimensions;
    buffers->states = reinterpret_cast<AtomState*>(values);
}

template <int mode>
void submit(DeviceBuffers buffers, cudaStream_t stream) {
    int atoms = buffers.atom_count;
    compute_born<mode><<<atoms, kThreadsPerWarp, 0, stream>>>(buffers);
    compute_radial<mode><<<atoms, kThreadsPerWarp, 0, stream>>>(buffers);
    write_header_and_matvec<mode>
        <<<mode == kDirectionalMode ? atoms + 1 : 1, kThreadsPerWarp, 0, stream>>>(buffers);
    assemble_derivatives<mode><<<atoms, kThreadsPerWarp, 0, stream>>>(buffers);
    if (mode == kHessianMode) {
        int dimensions = 3 * atoms;
        form_contracted_rows<<<dim3((dimensions + kDenseThreads - 1) / kDenseThreads, atoms),
                               kDenseThreads, 0, stream>>>(buffers);
        contract_hessian<<<dim3((dimensions + kDenseThreads - 1) / kDenseThreads, dimensions),
                           kDenseThreads, 0, stream>>>(buffers);
    }
}

template <int mode>
void submit_batch(DeviceBuffers buffers, int members, cudaStream_t stream) {
    const unsigned frames = unsigned(members);
    int atoms = buffers.atom_count;
    compute_born_batch<mode><<<dim3(unsigned(atoms), frames), kThreadsPerWarp, 0, stream>>>(buffers);
    compute_radial_batch<mode><<<dim3(unsigned(atoms), frames), kThreadsPerWarp, 0, stream>>>(buffers);
    write_header_and_matvec_batch<mode>
        <<<dim3(1, frames), kThreadsPerWarp, 0, stream>>>(buffers);
    assemble_derivatives_batch<mode>
        <<<dim3(unsigned(atoms), frames), kThreadsPerWarp, 0, stream>>>(buffers);
}

extern "C" int obc2_run(int n, int mode, const double* xyz, const double* direction,
                        const double* charges, const double* offset_radii,
                        const double* scaled_offset_radii, double c_self, double c_pair,
                        int use_ace, double kj_per_hartree, double kink_margin,
                        double inner_kink_margin, void* workspace, size_t workspace_size,
                        double* output, size_t output_count, cudaStream_t stream) {
    if (!valid_mode(mode)) return kErrorInvalidMode;
    if (n < 1 || n > kMaximumAtoms || xyz == nullptr || charges == nullptr ||
        offset_radii == nullptr || scaled_offset_radii == nullptr || workspace == nullptr ||
        output == nullptr || (mode == kDirectionalMode && direction == nullptr)) {
        return kErrorInvalidArgument;
    }
    if (!aligned_double_pointer(xyz) || !aligned_double_pointer(charges) ||
        !aligned_double_pointer(offset_radii) || !aligned_double_pointer(scaled_offset_radii) ||
        !aligned_double_pointer(workspace) || !aligned_double_pointer(output) ||
        (direction != nullptr && !aligned_double_pointer(direction)) || !isfinite(c_self) ||
        !isfinite(c_pair) || !isfinite(kj_per_hartree) || !isfinite(kink_margin) ||
        !isfinite(inner_kink_margin) || kj_per_hartree <= 0.0 || kink_margin < 0.0 ||
        inner_kink_margin < 0.0 || (use_ace != 0 && use_ace != 1)) {
        return kErrorInvalidArgument;
    }
    size_t required_workspace = obc2_workspace_bytes(n, mode);
    if (required_workspace == 0) return kErrorSizeOverflow;
    if (workspace_size < required_workspace) return kErrorWorkspaceTooSmall;
    size_t required_output = output_values(n, mode);
    if (output_count != required_output) return kErrorOutputTooSmall;

    DeviceBuffers buffers{};
    buffers.atom_count = n;
    buffers.self_factor = c_self;
    buffers.pair_factor = c_pair;
    buffers.kj_per_hartree = kj_per_hartree;
    buffers.kink_margin = kink_margin;
    buffers.inner_kink_margin = inner_kink_margin;
    buffers.use_ace = use_ace != 0;
    buffers.charges = charges;
    buffers.offset_radii = offset_radii;
    buffers.scaled_radii = scaled_offset_radii;
    buffers.positions = xyz;
    buffers.direction = direction;
    buffers.output = output;
    bind_workspace(&buffers, mode, workspace);

    if (mode == kEnergyMode) {
        compute_born<kEnergyMode><<<n, kThreadsPerWarp, 0, stream>>>(buffers);
        compute_radial<kEnergyMode><<<n, kThreadsPerWarp, 0, stream>>>(buffers);
        write_header_and_matvec<kEnergyMode><<<1, kThreadsPerWarp, 0, stream>>>(buffers);
    } else if (mode == kEnergyForcesMode)
        submit<kEnergyForcesMode>(buffers, stream);
    else if (mode == kDirectionalMode)
        submit<kDirectionalMode>(buffers, stream);
    else
        submit<kHessianMode>(buffers, stream);
    cudaError_t launch_error = cudaPeekAtLastError();
    if (launch_error != cudaSuccess) return int(launch_error);

    size_t derivative_values = required_output - kHeaderValues;
    if (derivative_values != 0) {
        int blocks = int((derivative_values + 255) / 256);
        mark_nonfinite<<<blocks, 256, 0, stream>>>(output, derivative_values);
    }
    launch_error = cudaPeekAtLastError();
    return launch_error == cudaSuccess ? 0 : int(launch_error);
}

extern "C" int obc2_run_batch(int n, int mode, int members, const double* xyz,
                              const double* direction, const double* charges,
                              const double* offset_radii, const double* scaled_offset_radii,
                              double c_self, double c_pair, int use_ace, double kj_per_hartree,
                              double kink_margin, double inner_kink_margin, void* workspace,
                              size_t workspace_size, double* output, size_t output_count,
                              cudaStream_t stream) {
    if (mode != kEnergyMode && mode != kEnergyForcesMode) return kErrorInvalidMode;
    if (members < 1 || members > 65535 || n < 1 || n > kMaximumAtoms || xyz == nullptr ||
        direction != nullptr || charges == nullptr || offset_radii == nullptr ||
        scaled_offset_radii == nullptr || workspace == nullptr || output == nullptr) {
        return kErrorInvalidArgument;
    }
    if (!aligned_double_pointer(xyz) || !aligned_double_pointer(charges) ||
        !aligned_double_pointer(offset_radii) || !aligned_double_pointer(scaled_offset_radii) ||
        !aligned_double_pointer(workspace) || !aligned_double_pointer(output) ||
        !isfinite(c_self) || !isfinite(c_pair) || !isfinite(kj_per_hartree) ||
        !isfinite(kink_margin) || !isfinite(inner_kink_margin) || kj_per_hartree <= 0.0 ||
        kink_margin < 0.0 || inner_kink_margin < 0.0 || (use_ace != 0 && use_ace != 1)) {
        return kErrorInvalidArgument;
    }
    size_t frame_workspace = obc2_workspace_bytes(n, mode);
    if (frame_workspace == 0) return kErrorSizeOverflow;
    size_t required_workspace;
    if (!checked_multiply(frame_workspace, size_t(members), &required_workspace))
        return kErrorSizeOverflow;
    if (workspace_size < required_workspace) return kErrorWorkspaceTooSmall;
    size_t frame_output = output_values(n, mode), required_output;
    if (!checked_multiply(frame_output, size_t(members), &required_output))
        return kErrorSizeOverflow;
    if (output_count != required_output) return kErrorOutputTooSmall;
    size_t position_stride;
    if (!checked_multiply(size_t(n), size_t(3), &position_stride)) return kErrorSizeOverflow;

    DeviceBuffers buffers{};
    buffers.atom_count = n;
    buffers.self_factor = c_self;
    buffers.pair_factor = c_pair;
    buffers.kj_per_hartree = kj_per_hartree;
    buffers.kink_margin = kink_margin;
    buffers.inner_kink_margin = inner_kink_margin;
    buffers.use_ace = use_ace != 0;
    buffers.charges = charges;
    buffers.offset_radii = offset_radii;
    buffers.scaled_radii = scaled_offset_radii;
    buffers.positions = xyz;
    buffers.direction = nullptr;
    buffers.output = output;
    buffers.position_stride = position_stride;
    buffers.output_stride = frame_output;
    buffers.workspace_stride = frame_workspace;
    bind_workspace(&buffers, mode, workspace);

    if (mode == kEnergyMode) {
        const dim3 grid{unsigned(n), unsigned(members)};
        compute_born_batch<kEnergyMode><<<grid, kThreadsPerWarp, 0, stream>>>(buffers);
        compute_radial_batch<kEnergyMode><<<grid, kThreadsPerWarp, 0, stream>>>(buffers);
        write_header_and_matvec_batch<kEnergyMode>
            <<<dim3(1, unsigned(members)), kThreadsPerWarp, 0, stream>>>(buffers);
    } else {
        submit_batch<kEnergyForcesMode>(buffers, members, stream);
    }
    cudaError_t launch_error = cudaPeekAtLastError();
    if (launch_error != cudaSuccess) return int(launch_error);

    size_t derivative_values = frame_output - kHeaderValues;
    if (derivative_values != 0) {
        int blocks = int((derivative_values + 255) / 256);
        mark_nonfinite_batch
            <<<dim3(unsigned(blocks), unsigned(members)), 256, 0, stream>>>(
                buffers, derivative_values);
    }
    launch_error = cudaPeekAtLastError();
    return launch_error == cudaSuccess ? 0 : int(launch_error);
}

extern "C" const char* obc2_error(int code) {
    switch (code) {
        case 0:
            return "success";
        case kErrorInvalidMode:
            return "invalid OBC-II CUDA mode";
        case kErrorInvalidArgument:
            return "invalid OBC-II CUDA argument";
        case kErrorWorkspaceTooSmall:
            return "OBC-II CUDA workspace is too small";
        case kErrorOutputTooSmall:
            return "OBC-II CUDA output size is invalid";
        case kErrorSizeOverflow:
            return "OBC-II CUDA size calculation overflowed";
        default:
            return cudaGetErrorString(cudaError_t(code));
    }
}
