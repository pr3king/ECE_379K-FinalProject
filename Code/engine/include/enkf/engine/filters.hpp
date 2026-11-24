// filters.hpp: the per-track filter math.
//
// Two filters, both operating on ONE track at a time:
//
//   EnKF  (stochastic ensemble Kalman filter with perturbed observations)
//         enkf_init, enkf_forecast, enkf_position_stats, enkf_analysis
//   KF    (exact Kalman filter, constant-velocity model only)
//         kf_init, kf_predict, kf_position_stats, kf_update
//
// The KF is the correctness reference: on linear (CV) data the EnKF's mean
// must approach the KF's as the ensemble grows (error ~ 1/sqrt(M)).
//
// All functions are ENKF_HD so the GPU engine can call them from kernels.
// The ensemble layout is passed in, so the CPU and GPU can store members
// differently:
//
//   element (state d, member m) lives at  ens[d * L.stride_d + m * L.stride_m]
//
// The CPU engine uses stride_d = M, stride_m = 1: each state variable's M
// members are contiguous, which suits SIMD loops over members. A GPU engine
// might interleave tracks instead; the math doesn't change.
//
// Observation model: we measure position only, z = (x, y) + noise, with the
// filter's assumed noise R = r^2 I.

#pragma once

#include <enkf/engine/motion.hpp>

#include <math.h>

#include <cstdint>

namespace enkf {

struct EnsLayout {
    int M;         // ensemble size (>= 2)
    int stride_d;  // distance between state variables
    int stride_m;  // distance between members
};

// Mean and covariance of the predicted position (before adding R).
struct PosStats {
    float mx, my;          // mean
    float cxx, cxy, cyy;   // covariance
};

// ------------------------------------------------------------------------
// EnKF
// ------------------------------------------------------------------------

// New track at measurement (zx, zy): members spread around it, unknown velocity.
template <class Model>
ENKF_HD inline void enkf_init(float* ens, EnsLayout L, float zx, float zy, const InitParams& ip,
                              uint64_t seed, uint32_t frame, uint32_t uid) {
    constexpr int N = Model::N;
    for (int m = 0; m < L.M; ++m) {
        const Normal4 a =
            normals4(philox_track(seed, frame, static_cast<uint32_t>(m), kStreamEnkfInit, uid));
        float s[N];
        s[0] = zx + ip.pos_std * a.v[0];
        s[1] = zy + ip.pos_std * a.v[1];
        s[2] = ip.vel_std * a.v[2];
        s[3] = ip.vel_std * a.v[3];
        if constexpr (N == 5) {
            const Normal4 b = normals4(philox_track(
                seed, frame, static_cast<uint32_t>(m) | 0x80000000u, kStreamEnkfInit, uid));
            s[N - 1] = ip.turn_std * b.v[0];
        }
        for (int d = 0; d < N; ++d) ens[d * L.stride_d + m * L.stride_m] = s[d];
    }
}

// Forecast: push every member through the motion model with its own noise.
template <class Model>
ENKF_HD inline void enkf_forecast(float* ens, EnsLayout L, const MotionParams& p, uint64_t seed,
                                  uint32_t frame, uint32_t uid) {
    constexpr int N = Model::N;
    for (int m = 0; m < L.M; ++m) {
        float s[N];
        for (int d = 0; d < N; ++d) s[d] = ens[d * L.stride_d + m * L.stride_m];
        const Normal4 w =
            normals4(philox_track(seed, frame, static_cast<uint32_t>(m), kStreamEnkfProcess, uid));
        propagate<Model>(s, w, p);
        for (int d = 0; d < N; ++d) ens[d * L.stride_d + m * L.stride_m] = s[d];
    }
}

// Ensemble mean and covariance of position (state rows 0 and 1).
ENKF_HD inline PosStats enkf_position_stats(const float* ens, EnsLayout L) {
    float sx = 0.f, sy = 0.f;
    for (int m = 0; m < L.M; ++m) {
        sx += ens[m * L.stride_m];
        sy += ens[L.stride_d + m * L.stride_m];
    }
    PosStats ps;
    ps.mx = sx / L.M;
    ps.my = sy / L.M;
    float cxx = 0.f, cxy = 0.f, cyy = 0.f;
    for (int m = 0; m < L.M; ++m) {
        const float ax = ens[m * L.stride_m] - ps.mx;
        const float ay = ens[L.stride_d + m * L.stride_m] - ps.my;
        cxx += ax * ax;
        cxy += ax * ay;
        cyy += ay * ay;
    }
    const float inv = 1.0f / static_cast<float>(L.M - 1);
    ps.cxx = cxx * inv;
    ps.cxy = cxy * inv;
    ps.cyy = cyy * inv;
    return ps;
}

// Analysis: pull every member toward the measurement (zx, zy).
//
//   K   = Pxz (Pzz + R)^-1        from ensemble anomalies
//   x_m = x_m + K (z + v_m - H x_m),   v_m ~ N(0, R), centered and rescaled
//
// Centering the perturbations makes the mean update exactly K (z - H x_mean),
// as in the Kalman filter, which removes most of the sampling noise.
//
// `scratch` (optional, 2*M floats) caches the perturbations between the two
// passes so they're drawn once instead of twice. The CPU passes a per-thread
// buffer. GPU threads can interleave their buffers with `scratch_stride`.
template <int N>
ENKF_HD inline void enkf_analysis(float* ens, EnsLayout L, float zx, float zy, float r_std,
                                  uint64_t seed, uint32_t frame, uint32_t uid,
                                  float* scratch = nullptr, int scratch_stride = 1) {
    const int M = L.M;
    // Means
    float mean[N];
    for (int d = 0; d < N; ++d) {
        float s = 0.f;
        for (int m = 0; m < M; ++m) s += ens[d * L.stride_d + m * L.stride_m];
        mean[d] = s / M;
    }
    // Cross-covariance of state with predicted observation, and Pzz
    float pxz[N][2];
    for (int d = 0; d < N; ++d) pxz[d][0] = pxz[d][1] = 0.f;
    for (int m = 0; m < M; ++m) {
        const float ax = ens[m * L.stride_m] - mean[0];
        const float ay = ens[L.stride_d + m * L.stride_m] - mean[1];
        for (int d = 0; d < N; ++d) {
            const float ad = ens[d * L.stride_d + m * L.stride_m] - mean[d];
            pxz[d][0] += ad * ax;
            pxz[d][1] += ad * ay;
        }
    }
    const float inv = 1.0f / static_cast<float>(M - 1);
    for (int d = 0; d < N; ++d) {
        pxz[d][0] *= inv;
        pxz[d][1] *= inv;
    }
    // Pzz = H P H^T = position block of pxz (rows 0, 1); add R
    const float r2 = r_std * r_std;
    const float s00 = pxz[0][0] + r2, s01 = pxz[0][1], s11 = pxz[1][1] + r2;
    const float det = s00 * s11 - s01 * s01;
    const float i00 = s11 / det, i01 = -s01 / det, i11 = s00 / det;
    float K[N][2];
    for (int d = 0; d < N; ++d) {
        K[d][0] = pxz[d][0] * i00 + pxz[d][1] * i01;
        K[d][1] = pxz[d][0] * i01 + pxz[d][1] * i11;
    }
    // Perturbation mean (pass 1), for centering
    float vbx = 0.f, vby = 0.f;
    for (int m = 0; m < M; ++m) {
        const Normal4 v = normals4(
            philox_track(seed, frame, static_cast<uint32_t>(m), kStreamEnkfObservation, uid));
        vbx += v.v[0];
        vby += v.v[1];
        if (scratch) {
            scratch[(2 * m) * scratch_stride] = v.v[0];
            scratch[(2 * m + 1) * scratch_stride] = v.v[1];
        }
    }
    vbx /= M;
    vby /= M;
    const float scale = r_std * sqrtf(static_cast<float>(M) / static_cast<float>(M - 1));
    // Update every member (pass 2)
    for (int m = 0; m < M; ++m) {
        float px, py;
        if (scratch) {
            px = scratch[(2 * m) * scratch_stride];
            py = scratch[(2 * m + 1) * scratch_stride];
        } else {
            const Normal4 v = normals4(
                philox_track(seed, frame, static_cast<uint32_t>(m), kStreamEnkfObservation, uid));
            px = v.v[0];
            py = v.v[1];
        }
        const float ix = zx + scale * (px - vbx) - ens[m * L.stride_m];
        const float iy = zy + scale * (py - vby) - ens[L.stride_d + m * L.stride_m];
        for (int d = 0; d < N; ++d) ens[d * L.stride_d + m * L.stride_m] += K[d][0] * ix + K[d][1] * iy;
    }
}

// Mean of position rows.
ENKF_HD inline void enkf_mean_xy(const float* ens, EnsLayout L, float& x, float& y) {
    float sx = 0.f, sy = 0.f;
    for (int m = 0; m < L.M; ++m) {
        sx += ens[m * L.stride_m];
        sy += ens[L.stride_d + m * L.stride_m];
    }
    x = sx / L.M;
    y = sy / L.M;
}

// ------------------------------------------------------------------------
// Exact Kalman filter, constant-velocity model (state x, y, vx, vy)
// ------------------------------------------------------------------------

struct KFState {
    float x[4];
    float P[16];  // row-major 4x4 covariance
};

ENKF_HD inline void kf_init(KFState& k, float zx, float zy, const InitParams& ip) {
    k.x[0] = zx;
    k.x[1] = zy;
    k.x[2] = 0.f;
    k.x[3] = 0.f;
    for (int i = 0; i < 16; ++i) k.P[i] = 0.f;
    k.P[0] = k.P[5] = ip.pos_std * ip.pos_std;
    k.P[10] = k.P[15] = ip.vel_std * ip.vel_std;
}

// x' = F x,  P' = F P F^T + Q,  F = [[I, I], [0, I]],  Q = diag(0, 0, a^2, a^2)
ENKF_HD inline void kf_predict(KFState& k, const MotionParams& p) {
    k.x[0] += k.x[2];
    k.x[1] += k.x[3];
    float FP[16];
    for (int c = 0; c < 4; ++c) {
        FP[0 * 4 + c] = k.P[0 * 4 + c] + k.P[2 * 4 + c];
        FP[1 * 4 + c] = k.P[1 * 4 + c] + k.P[3 * 4 + c];
        FP[2 * 4 + c] = k.P[2 * 4 + c];
        FP[3 * 4 + c] = k.P[3 * 4 + c];
    }
    for (int r = 0; r < 4; ++r) {
        k.P[r * 4 + 0] = FP[r * 4 + 0] + FP[r * 4 + 2];
        k.P[r * 4 + 1] = FP[r * 4 + 1] + FP[r * 4 + 3];
        k.P[r * 4 + 2] = FP[r * 4 + 2];
        k.P[r * 4 + 3] = FP[r * 4 + 3];
    }
    const float q = p.accel_std * p.accel_std;
    k.P[10] += q;
    k.P[15] += q;
}

ENKF_HD inline PosStats kf_position_stats(const KFState& k) {
    PosStats ps;
    ps.mx = k.x[0];
    ps.my = k.x[1];
    ps.cxx = k.P[0];
    ps.cxy = k.P[1];
    ps.cyy = k.P[5];
    return ps;
}

// K = P H^T S^-1,  x += K (z - H x),  P -= K H P
ENKF_HD inline void kf_update(KFState& k, float zx, float zy, float r_std) {
    const float r2 = r_std * r_std;
    const float s00 = k.P[0] + r2, s01 = k.P[1], s11 = k.P[5] + r2;
    const float det = s00 * s11 - s01 * s01;
    const float i00 = s11 / det, i01 = -s01 / det, i11 = s00 / det;
    float K[4][2];
    for (int r = 0; r < 4; ++r) {
        const float p0 = k.P[r * 4 + 0], p1 = k.P[r * 4 + 1];  // (P H^T) row r
        K[r][0] = p0 * i00 + p1 * i01;
        K[r][1] = p0 * i01 + p1 * i11;
    }
    const float nx = zx - k.x[0], ny = zy - k.x[1];
    for (int r = 0; r < 4; ++r) k.x[r] += K[r][0] * nx + K[r][1] * ny;
    float HP[2][4];
    for (int c = 0; c < 4; ++c) {
        HP[0][c] = k.P[0 * 4 + c];
        HP[1][c] = k.P[1 * 4 + c];
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) k.P[r * 4 + c] -= K[r][0] * HP[0][c] + K[r][1] * HP[1][c];
    for (int r = 0; r < 4; ++r)  // keep P exactly symmetric
        for (int c = r + 1; c < 4; ++c) {
            const float v = 0.5f * (k.P[r * 4 + c] + k.P[c * 4 + r]);
            k.P[r * 4 + c] = k.P[c * 4 + r] = v;
        }
}

}  // namespace enkf
