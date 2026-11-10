// motion.hpp: motion models and random-number helpers for the filters.
//
// Everything here is ENKF_HD (host + device), so the GPU engine can call the
// exact same functions from its kernels and stay consistent with the CPU
// engine.
//
// The models mirror generate_synthetic.py line for line (dt = 1 frame):
//
//   CT (state x, y, vx, vy, omega):
//       v_rot  = R(omega) v
//       p'     = p + v_rot
//       v'     = v_rot + accel_std * w_v
//       omega' = turn_persistence * omega + turn_noise * w_om
//
//   CV (state x, y, vx, vy): the same with omega fixed at 0.
//
// Random numbers: Philox (from detector.hpp), counter =
// (member, frame, stream tag, track uid). Draws depend only on those, never
// on thread scheduling, so results are identical for any thread count.

#pragma once

#include <enkf/detector.hpp>  // ENKF_HD, philox4x32_10, StreamTag

#include <math.h>

#include <cstdint>

namespace enkf {

struct ModelCV {
    static constexpr int N = 4;  // x, y, vx, vy
};
struct ModelCT {
    static constexpr int N = 5;  // x, y, vx, vy, omega
};

struct MotionParams {
    float accel_std;
    float turn_noise;
    float turn_persistence;
};

struct InitParams {
    float pos_std;
    float vel_std;
    float turn_std;
};

// Philox with the track uid in counter word 3.
ENKF_HD inline Philox4 philox_track(uint64_t seed, uint32_t frame, uint32_t index, uint32_t tag,
                                    uint32_t uid) {
    const Philox4 ctr = {{index, frame, tag, uid}};
    return philox4x32_10(ctr, static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
}

// Four independent N(0, 1) floats from one Philox output (two Box-Muller pairs).
// Uses 24 bits per uniform so the float conversion is exact; |z| <= 5.77.
struct Normal4 {
    float v[4];
};

ENKF_HD inline Normal4 normals4(const Philox4& r) {
    const float inv24 = 5.9604644775390625e-8f;  // 2^-24
    const float two_pi = 6.2831853071795865f;
    Normal4 out;
    for (int k = 0; k < 2; ++k) {
        const float u1 = static_cast<float>((r.v[2 * k] >> 8) + 1u) * inv24;  // (0, 1]
        const float u2 = static_cast<float>(r.v[2 * k + 1] >> 8) * inv24;     // [0, 1)
        const float rad = sqrtf(-2.0f * logf(u1));
        const float th = two_pi * u2;
        out.v[2 * k] = rad * cosf(th);
        out.v[2 * k + 1] = rad * sinf(th);
    }
    return out;
}

// One step of the motion model for one ensemble member, in place.
// `s` holds the member's state (N floats), `w` its noise draws.
template <class Model>
ENKF_HD inline void propagate(float* s, const Normal4& w, const MotionParams& p);

template <>
ENKF_HD inline void propagate<ModelCV>(float* s, const Normal4& w, const MotionParams& p) {
    s[0] += s[2];
    s[1] += s[3];
    s[2] += p.accel_std * w.v[0];
    s[3] += p.accel_std * w.v[1];
}

template <>
ENKF_HD inline void propagate<ModelCT>(float* s, const Normal4& w, const MotionParams& p) {
    const float c = cosf(s[4]);
    const float sn = sinf(s[4]);
    const float vx = c * s[2] - sn * s[3];
    const float vy = sn * s[2] + c * s[3];
    s[0] += vx;
    s[1] += vy;
    s[2] = vx + p.accel_std * w.v[0];
    s[3] = vy + p.accel_std * w.v[1];
    s[4] = p.turn_persistence * s[4] + p.turn_noise * w.v[2];
}

}  // namespace enkf
