// detector.hpp: the "fake detector" that turns ground truth into what the
// tracker is allowed to see.
//
// Where this fits
// ---------------
//   sequence dir ─> seq_loader.hpp ─> [detector] ─> measurements ─> tracker (EnKF + matching)
//                                         │
//                                         └─> MeasurementTruth ─> grading only
//
// A real detection program reports cell positions that are a little wrong,
// misses some cells, and gives no labels. This header simulates that from the
// ground truth. Each frame it:
//
//   1. adds Gaussian noise with std `sigma` px to x and to y   (the σ slider)
//   2. drops each detection with probability `dropout`          (dropout slider)
//   3. shuffles the order, so a point's position in the list
//      says nothing about which cell it is
//
// The result is split into two structs on purpose:
//
//   Measurements      x, y only. This is the ONLY thing the tracker gets.
//   MeasurementTruth  for each measurement, which true detection it came
//                     from. Only grading code may read it.
//
// Keep that split in your function signatures (the tracker takes a
// Measurements, the grader takes both), and the tracker can't accidentally
// see identities.
//
// CPU and GPU produce the same measurements
// -----------------------------------------
// All randomness comes from detector_sample() below, a pure function of
// (seed, frame, detection index). It uses a counter-based generator
// (Philox4x32-10, the same algorithm as cuRAND's Philox and Random123),
// implemented here so the identical code runs on the host and in CUDA
// kernels. There is no RNG state to carry between frames or threads, so the
// CPU engine, the hybrid engine and the GPU-resident engine see:
//
//   * exactly the same set of dropped detections   (integer comparison)
//   * exactly the same order                       (integer sort keys)
//   * the same noisy positions; Box-Muller runs in double precision and is
//     rounded to float, so CPU and GPU agree bit for bit in nearly every
//     case and differ by at most 1 float ULP otherwise (CUDA's log/sin/cos
//     are not always correctly rounded). Don't compile this with
//     -ffast-math or --use_fast_math.
//
// Useful properties for experiments (common random numbers):
//   * Changing sigma rescales the same noise; drops and order don't change.
//   * Raising dropout only removes more points; it never brings back a point
//     that was dropped at a lower setting.
//   * Changing seed gives an independent realization.
//
// Usage (CPU and hybrid engines)
// ------------------------------
//   enkf::Sequence seq = enkf::load_sequence(dir);
//   enkf::DetectorConfig cfg;  cfg.sigma = 2.0f;  cfg.dropout = 0.05f;  cfg.seed = 42;
//   enkf::CpuDetector det;
//   enkf::Measurements meas;   enkf::MeasurementTruth truth;
//   for (uint32_t t = 0; t < seq.num_frames; ++t) {
//       det.run(seq, t, cfg, meas, truth);   // reuses buffers, no allocation after warm-up
//       tracker.step(meas);                  // tracker sees x, y only
//       grader.score(seq, meas, truth, tracker);
//   }
//
// For the GPU-resident engine see detector_gpu.cuh, which runs the same
// detector_sample() in a kernel.
//
// Random-stream tags
// ------------------
// Philox's counter is (index, frame, stream tag, 0). The detector uses
// tag kStreamDetector. If the EnKF needs its own random numbers (it does:
// perturbed observations and process noise for each ensemble member), give
// each use its own tag from the enum below so it never reuses the
// detector's numbers.

#pragma once

#include <enkf/seq_loader.hpp>

#include <math.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__)
#define ENKF_HD __host__ __device__
#else
#define ENKF_HD
#endif

namespace enkf {

// Philox counter word 2. Add new tags here so streams never collide.
enum StreamTag : uint32_t {
    kStreamDetector = 1,       // detector.hpp: measurement noise, dropout, shuffle
    kStreamEnkfProcess = 2,    // reserved: EnKF process noise per ensemble member
    kStreamEnkfObservation = 3,// reserved: EnKF perturbed observations
    kStreamEnkfInit = 4,       // reserved: initial ensemble spread for new tracks
    kStreamBenchInitial = 5,   // filter benchmark: initial true position and velocity
    kStreamBenchMotion = 6,    // filter benchmark: true process noise
    kStreamBenchMeasurement = 7, // filter benchmark: injected measurement noise
};

// --------------------------------------------------------------------------
// Philox4x32-10 (Salmon et al., SC'11). Pure function: counter + key -> 128 bits.
// --------------------------------------------------------------------------

struct Philox4 {
    uint32_t v[4];
};

ENKF_HD inline void philox_mulhilo(uint32_t a, uint32_t b, uint32_t& hi, uint32_t& lo) {
    const uint64_t p = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    hi = static_cast<uint32_t>(p >> 32);
    lo = static_cast<uint32_t>(p);
}

ENKF_HD inline Philox4 philox4x32_10(Philox4 ctr, uint32_t k0, uint32_t k1) {
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        uint32_t hi0, lo0, hi1, lo1;
        philox_mulhilo(0xD2511F53u, ctr.v[0], hi0, lo0);
        philox_mulhilo(0xCD9E8D57u, ctr.v[2], hi1, lo1);
        const Philox4 next = {{hi1 ^ ctr.v[1] ^ k0, lo1, hi0 ^ ctr.v[3] ^ k1, lo0}};
        ctr = next;
    }
    return ctr;
}

// Convenience: Philox output for (seed, frame, index, tag).
ENKF_HD inline Philox4 philox_draw(uint64_t seed, uint32_t frame, uint32_t index, uint32_t tag) {
    const Philox4 ctr = {{index, frame, tag, 0u}};
    return philox4x32_10(ctr, static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
}

// --------------------------------------------------------------------------
// The per-detection function shared by CPU and GPU
// --------------------------------------------------------------------------

namespace detail {
// Explicit rounding on the device stops nvcc from fusing a*b+c into an FMA,
// which would round differently from the host.
ENKF_HD inline double mul_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
ENKF_HD inline double add_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
}  // namespace detail

// Sort key layout (64 bits):  [63] dropped flag | [62:32] random | [31:0] index
// Sorting ascending puts kept detections first in random order (ties broken
// by index, so the order is fully deterministic) and dropped ones last.
inline constexpr uint64_t kDroppedBit = 1ull << 63;

struct DetectorSample {
    uint64_t sort_key;
    float x;  // noisy x
    float y;  // noisy y
};

// One true detection -> one noisy, possibly dropped, randomly ordered sample.
//   index           position of the detection within frame `frame` (0-based)
//   tx, ty          its true position
//   drop_threshold  from dropout_threshold(p); dropped if draw < threshold
//   shuffle         false keeps the original order (debugging only)
ENKF_HD inline DetectorSample detector_sample(uint64_t seed, uint32_t frame, uint32_t index,
                                              float tx, float ty, float sigma,
                                              uint64_t drop_threshold, bool shuffle) {
    const Philox4 r = philox_draw(seed, frame, index, kStreamDetector);

    // Box-Muller: two independent N(0, 1) from two uniforms.
    const double inv32 = 2.3283064365386963e-10;  // 2^-32
    const double u1 = detail::mul_rn(static_cast<double>(r.v[0]) + 1.0, inv32);  // (0, 1]
    const double u2 = detail::mul_rn(static_cast<double>(r.v[1]), inv32);        // [0, 1)
    const double radius = sqrt(detail::mul_rn(-2.0, log(u1)));
    const double theta = detail::mul_rn(6.283185307179586, u2);
    const double scale = detail::mul_rn(static_cast<double>(sigma), radius);

    DetectorSample s;
    s.x = static_cast<float>(detail::add_rn(static_cast<double>(tx), detail::mul_rn(scale, cos(theta))));
    s.y = static_cast<float>(detail::add_rn(static_cast<double>(ty), detail::mul_rn(scale, sin(theta))));

    const bool dropped = static_cast<uint64_t>(r.v[2]) < drop_threshold;
    const uint64_t random_bits = shuffle ? static_cast<uint64_t>(r.v[3] >> 1) : 0ull;
    s.sort_key = (dropped ? kDroppedBit : 0ull) | (random_bits << 32) | static_cast<uint64_t>(index);
    return s;
}

// --------------------------------------------------------------------------
// Configuration and outputs (host)
// --------------------------------------------------------------------------

struct DetectorConfig {
    float sigma = 1.0f;    // injected measurement noise, px std per axis
    float dropout = 0.0f;  // probability that each detection is missed
    uint64_t seed = 0;     // change for an independent noise realization
    bool shuffle = true;   // leave on; false is for debugging only
};

// p in [0, 1] -> integer threshold compared against a 32-bit draw.
inline uint64_t dropout_threshold(float p) {
    if (!(p > 0.0f)) return 0;               // also catches NaN
    if (p >= 1.0f) return 1ull << 32;        // larger than any 32-bit draw
    return static_cast<uint64_t>(static_cast<double>(p) * 4294967296.0 + 0.5);
}

// What the tracker sees.
struct Measurements {
    uint32_t frame = 0;
    std::vector<float> x;
    std::vector<float> y;
    size_t size() const { return x.size(); }
};

// Grading only: measurement j came from detection local[j] of frame `frame`,
// i.e. seq.frame(frame).x[local[j]], .y[...], .true_id[...].
struct MeasurementTruth {
    uint32_t frame = 0;
    std::vector<uint32_t> local;
};

struct TruthPoint {
    int32_t true_id;
    float x;
    float y;
};

// Grading helper: the true cell behind measurement j.
inline TruthPoint truth_of(const Sequence& seq, const MeasurementTruth& truth, size_t j) {
    const FrameView f = seq.frame(truth.frame);
    const uint32_t i = truth.local.at(j);
    return TruthPoint{f.true_id[i], f.x[i], f.y[i]};
}

// --------------------------------------------------------------------------
// CPU implementation
// --------------------------------------------------------------------------

class CpuDetector {
public:
    // Fill `meas` and `truth` for frame t. Buffers are reused between calls.
    void run(const Sequence& seq, uint32_t t, const DetectorConfig& cfg, Measurements& meas,
             MeasurementTruth& truth) {
        const FrameView f = seq.frame(t);
        if (f.count > 0xFFFFFFFFull) throw std::overflow_error("enkf::CpuDetector: frame too large");
        const auto n = static_cast<uint32_t>(f.count);
        const uint64_t thr = dropout_threshold(cfg.dropout);

        keys_.resize(n);
        nx_.resize(n);
        ny_.resize(n);
        // Each detection is independent, so this loop parallelizes trivially
        // (compile with -fopenmp). The sort below stays single-threaded.
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(n); ++ii) {
            const auto i = static_cast<uint32_t>(ii);
            const DetectorSample s =
                detector_sample(cfg.seed, t, i, f.x[i], f.y[i], cfg.sigma, thr, cfg.shuffle);
            keys_[i] = s.sort_key;
            nx_[i] = s.x;
            ny_[i] = s.y;
        }
        std::sort(keys_.begin(), keys_.end());  // keys are unique, so this is deterministic

        const size_t kept = static_cast<size_t>(
            std::lower_bound(keys_.begin(), keys_.end(), kDroppedBit) - keys_.begin());
        meas.frame = t;
        truth.frame = t;
        meas.x.resize(kept);
        meas.y.resize(kept);
        truth.local.resize(kept);
        for (size_t j = 0; j < kept; ++j) {
            const auto i = static_cast<uint32_t>(keys_[j] & 0xFFFFFFFFull);
            meas.x[j] = nx_[i];
            meas.y[j] = ny_[i];
            truth.local[j] = i;
        }
    }

private:
    std::vector<uint64_t> keys_;
    std::vector<float> nx_, ny_;
};

// One-off convenience wrapper (allocates; use CpuDetector in loops).
inline void make_measurements(const Sequence& seq, uint32_t t, const DetectorConfig& cfg,
                              Measurements& meas, MeasurementTruth& truth) {
    CpuDetector det;
    det.run(seq, t, cfg, meas, truth);
}

}  // namespace enkf
