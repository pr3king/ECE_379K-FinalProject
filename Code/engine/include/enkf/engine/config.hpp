// config.hpp: every setting the tracker uses, in one struct.
//
// These map directly onto the GUI sliders and run_tracker's command-line
// flags. Keep the defaults matched to generate_synthetic.py's defaults, so
// that out of the box the filter's model equals the data's true motion
// ("matched filter"). Changing them deliberately is the model-mismatch
// experiment.

#pragma once

#include <cstdint>
#include <string>

namespace enkf {

enum class MotionModel { CV, CT };  // constant velocity, coordinated turn
enum class FilterKind { EnKF, KF }; // ensemble KF, or exact KF (CV only, the reference)
enum class CudaKernel { Thread, Warp };  // one thread or one warp per track
enum class MatcherMode { Global, Components };

struct MatcherTuning {
    bool recovery_sort = false;
    bool early_radius = false;
};

inline const char* to_string(MotionModel m) { return m == MotionModel::CV ? "cv" : "ct"; }
inline const char* to_string(FilterKind f) { return f == FilterKind::EnKF ? "enkf" : "kf"; }
inline const char* to_string(MatcherMode m) { return m == MatcherMode::Components ? "components" : "global"; }

struct TrackerConfig {
    // ---- filter ----
    FilterKind filter = FilterKind::EnKF;
    MotionModel model = MotionModel::CT;
    int ensemble_size = 64;  // EnKF members per track (M)

    // Measurement noise the filter ASSUMES (R = filter_sigma^2 I), px per axis.
    // Separate from the detector's injected sigma so R can be set wrong on purpose.
    float filter_sigma = 2.0f;

    // Process noise the filter assumes (Q). Same meaning as generate_synthetic.py:
    float accel_std = 0.05f;         // velocity noise per axis, px/frame
    float turn_noise = 0.005f;       // turn-rate noise, rad/frame (CT only)
    float turn_persistence = 1.0f;   // omega' = rho * omega + noise (CT only)

    // Spread of a newly started track. Position is the measurement +/- init_pos_std;
    // velocity is unknown, so init_vel_std should cover typical speeds.
    float init_pos_std = 2.0f;   // px (defaults to filter_sigma in run_tracker)
    float init_vel_std = 3.0f;   // px/frame
    float init_turn_std = 0.1f;  // rad/frame (CT only)

    // ---- matching ----
    MatcherMode matcher = MatcherMode::Global;
    MatcherTuning matcher_tuning;
    // Mahalanobis gate: a measurement can match a track only if
    // (z - z_pred)^T S^-1 (z - z_pred) < gate. 9.21 = chi-square 2 dof, 99%.
    float gate = 9.21f;
    // Hard cap on the search radius in px, so a very uncertain track can't
    // scan the whole image.
    float max_gate_px = 40.0f;

    // Recovery pass: a confirmed track that found no measurement inside the
    // normal gate gets a second chance with this wider gate, against the
    // measurements nobody claimed, BEFORE those measurements start new
    // tracks. Without it, a cell that turns or speeds up more than the motion
    // model expects loses its track and gets a new one a frame later.
    // 0 disables. 30 is far outside the 99% gate (9.21) but still local.
    float recover_gate = 30.0f;
    float recover_max_px = 60.0f;  // hard cap on the recovery search radius

    // ---- track management ----
    int confirm_hits = 3;          // matches needed before a track counts as confirmed
    int max_misses = 5;            // consecutive misses before a confirmed track is deleted
    int tentative_max_misses = 1;  // consecutive misses before a tentative track is deleted

    // ---- execution ----
    int threads = 0;      // OpenMP threads; 0 = OpenMP default (usually all cores)
    int matcher_threads = 0;  // 0 = inherit the tracker thread count
    uint64_t seed = 0;    // EnKF random numbers (independent of the detector's seed)
    CudaKernel cuda_kernel = CudaKernel::Thread;
};

}  // namespace enkf
