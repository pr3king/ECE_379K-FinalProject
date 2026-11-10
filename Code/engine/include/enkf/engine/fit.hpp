// fit.hpp: estimate the filter's motion noise (Q) from annotated tracks.
//
// The default Q matches the synthetic generator. Real cells move
// differently: slower, with frequent changes of speed and direction. A Q
// that's too small makes the filter trust its velocity too much, the
// prediction drifts away from the cell, the measurement falls outside the
// gate, and the track is lost. Fitting Q to the data fixes the cause.
//
// For the constant-velocity model (p' = p + v, v' = v + w), the second
// difference of position equals the velocity noise:
//     p[t+1] - 2 p[t] + p[t-1] = w[t-1]
// so its spread, per axis, estimates accel_std. The spread of the first
// difference (frame-to-frame displacement) sets init_vel_std, the velocity
// uncertainty of a newly started track.
//
// Robust statistics (median absolute deviation) are used so a few jumps,
// such as a division where a daughter is labeled with the parent's id,
// don't inflate the estimate. Annotation jitter in CTC centroids adds a
// little extra spread, which errs on the side of a more responsive filter.
//
// Fitting on the ground truth is the standard way to tune a tracker: it's the
// training-set annotation, used once to set a prior, never during tracking.

#pragma once

#include <enkf/seq_loader.hpp>

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

namespace enkf {

struct MotionFit {
    float accel_std = 0.f;     // suggested TrackerConfig::accel_std (CV model)
    float init_vel_std = 0.f;  // suggested TrackerConfig::init_vel_std
    float median_speed = 0.f;  // px/frame, for display
    size_t samples = 0;        // second differences used
    bool ok() const { return samples >= 20; }
};

namespace detail {
inline float robust_std(std::vector<float>& v) {
    if (v.empty()) return 0.f;
    auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
    std::nth_element(v.begin(), mid, v.end());
    const float med = *mid;
    for (float& x : v) x = std::fabs(x - med);
    std::nth_element(v.begin(), mid, v.end());
    return 1.4826f * *mid;  // MAD -> std for a Gaussian
}
}  // namespace detail

inline MotionFit fit_motion(const Sequence& seq) {
    struct Pt {
        uint32_t t;
        float x, y;
    };
    std::unordered_map<int32_t, std::vector<Pt>> by_id;
    for (uint32_t t = 0; t < seq.num_frames; ++t) {
        const FrameView f = seq.frame(t);
        for (size_t i = 0; i < f.count; ++i) by_id[f.true_id[i]].push_back(Pt{t, f.x[i], f.y[i]});
    }
    std::vector<float> d1, d2, speed;
    for (auto& kv : by_id) {
        const auto& p = kv.second;  // frames are visited in order, so already sorted
        for (size_t k = 1; k < p.size(); ++k) {
            if (p[k].t != p[k - 1].t + 1) continue;
            const float vx = p[k].x - p[k - 1].x, vy = p[k].y - p[k - 1].y;
            d1.push_back(vx);
            d1.push_back(vy);
            speed.push_back(std::hypot(vx, vy));
            if (k >= 2 && p[k - 1].t == p[k - 2].t + 1) {
                d2.push_back(p[k].x - 2 * p[k - 1].x + p[k - 2].x);
                d2.push_back(p[k].y - 2 * p[k - 1].y + p[k - 2].y);
            }
        }
    }
    MotionFit fit;
    fit.samples = d2.size() / 2;
    if (!speed.empty()) {
        auto mid = speed.begin() + static_cast<std::ptrdiff_t>(speed.size() / 2);
        std::nth_element(speed.begin(), mid, speed.end());
        fit.median_speed = *mid;
    }
    fit.accel_std = std::max(0.02f, detail::robust_std(d2));
    fit.init_vel_std = std::max(0.5f, 2.0f * detail::robust_std(d1));
    return fit;
}

}  // namespace enkf
