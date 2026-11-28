// tracker.hpp: the tracker interface and the multithreaded CPU tracker.
//
// Where this fits
// ---------------
//   detector ──Measurements (x, y only)──> Tracker::step() ──> tracks() ──> GUI / grader
//
// The interface (class Tracker) is what the GUI, run_tracker and the grader
// use. The CPU, hybrid and GPU-resident engines each implement it, so they
// are interchangeable at runtime (the GUI's backend toggle).
//
// What step() does each frame
// ---------------------------
//   1. predict   every track's filter moves forward one frame       parallel over tracks
//   2. match     gated, greedy, one-to-one (matcher.hpp)             parallel search + serial assign
//   3. update    matched tracks are corrected toward their point     parallel over tracks
//   4. manage    hit/miss counts, confirm, delete, start new tracks  serial bookkeeping,
//                from unmatched points                                parallel init of new tracks
//
// Track life cycle: an unmatched measurement starts a TENTATIVE track. After
// confirm_hits matches it becomes CONFIRMED. A tentative track is deleted
// after tentative_max_misses consecutive misses, a confirmed one after
// max_misses. A miss (no measurement in the gate, e.g. a dropped detection)
// means predict-only for that frame: the track coasts on its motion model.
//
// Storage is slot-based: each track occupies a slot in fixed arrays plus an
// active flag, and freed slots are reused. That mirrors what the GPU engine
// will do with its fixed-capacity arrays and active mask.
//
// Determinism: every random number is keyed on (seed, frame, track uid,
// member), and the matcher sorts on a full key, so results are bit-for-bit
// identical for any thread count. test_tracker checks this. If a change
// breaks it, something depends on thread scheduling.
//
// Oracle mode: step_oracle() takes the true labels and matches by identity
// instead of by distance. It isolates filter accuracy from matching errors.
// It's a test mode: normal operation never passes labels to the tracker.

#pragma once

#include <enkf/detector.hpp>  // Measurements
#include <enkf/engine/cache_aligned.hpp>
#include <enkf/engine/config.hpp>
#include <enkf/engine/filters.hpp>
#include <enkf/engine/matcher.hpp>

#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace enkf {

enum class TrackStatus : uint8_t { Free = 0, Tentative = 1, Confirmed = 2 };

// One track as seen from outside, after the latest step().
struct TrackView {
    uint32_t uid;        // unique for the whole run; use it for colors and trails
    uint32_t slot;       // storage slot (reused after deletion)
    TrackStatus status;
    float x, y;          // estimated position (filter mean)
    int32_t meas;        // measurement matched this frame, or -1 (coasting)
    uint32_t hits;       // total matches
    uint32_t misses;     // consecutive misses
    uint32_t age;        // frames since the track started
};

// Wall-clock time of each stage in the latest step(), milliseconds.
struct StageTimes {
    double predict_ms = 0, match_ms = 0, update_ms = 0, manage_ms = 0;
    double transfer_ms = 0;  // host/device copies, already included in the stages above
    MatchMetrics matching;
    double total() const { return predict_ms + match_ms + update_ms + manage_ms; }
};

class Tracker {
public:
    virtual ~Tracker() = default;

    // Process one frame of measurements (x, y only).
    virtual void step(const Measurements& meas) = 0;

    // Test mode: labels[j] is the true id of measurement j; match by identity.
    virtual void step_oracle(const Measurements& meas, const std::vector<int32_t>& labels) = 0;

    // Active tracks after the latest step, ordered by slot.
    virtual const std::vector<TrackView>& tracks() const = 0;

    virtual const StageTimes& last_times() const = 0;
    virtual std::string name() const = 0;
    virtual int threads() const = 0;

    // For the GUI's ensemble-cloud view: member positions of the track in `slot`.
    // Returns false for filters without an ensemble (the exact KF).
    virtual bool members(uint32_t slot, std::vector<float>& xs, std::vector<float>& ys) const = 0;

    // Apply the settings that can change mid-run without losing tracks: assumed
    // noise (R, Q), gate, track-management thresholds and thread count. The
    // structural settings (filter, model, ensemble size, seed) need a new
    // tracker; see needs_rebuild(). Used by the GUI's live sliders.
    virtual void update_live_settings(const TrackerConfig& cfg) = 0;
};

// True if going from `a` to `b` needs a new tracker rather than a live update.
inline bool needs_rebuild(const TrackerConfig& a, const TrackerConfig& b) {
    return a.filter != b.filter || a.model != b.model || a.ensemble_size != b.ensemble_size ||
           a.seed != b.seed || a.cuda_kernel != b.cuda_kernel;
}

// ------------------------------------------------------------------------
// Filter policies: one per filter type, each managing per-slot state
// ------------------------------------------------------------------------

template <class Model>
class EnkfPolicy {
public:
    static constexpr bool uses_cuda = false;
    static constexpr int N = Model::N;
    explicit EnkfPolicy(const TrackerConfig& c)
        : M_(c.ensemble_size), mp_{c.accel_std, c.turn_noise, c.turn_persistence},
          ip_{c.init_pos_std, c.init_vel_std, c.init_turn_std}, r_(c.filter_sigma), seed_(c.seed) {
        if (M_ < 2) throw std::invalid_argument("ensemble_size must be >= 2");
        constexpr size_t floats_per_line = cache_line_bytes / sizeof(float);
        const size_t values = N * static_cast<size_t>(M_);
        slot_stride_ = (values + floats_per_line - 1) / floats_per_line * floats_per_line;
    }
    void set_params(const TrackerConfig& c) {
        mp_ = MotionParams{c.accel_std, c.turn_noise, c.turn_persistence};
        ip_ = InitParams{c.init_pos_std, c.init_vel_std, c.init_turn_std};
        r_ = c.filter_sigma;
    }
    void resize(size_t slots) {
        if (slots > ens_.max_size() / slot_stride_) throw std::length_error("CPU ensemble is too large");
        ens_.resize(slots * slot_stride_);
        means_.resize(slots);
    }
    void init(size_t s, float zx, float zy, uint32_t frame, uint32_t uid) {
        means_[s] = enkf_init<Model>(block(s), layout(), zx, zy, ip_, seed_, frame, uid);
    }
    PosStats predict(size_t s, uint32_t frame, uint32_t uid) {
        const PosStats ps = enkf_forecast<Model>(block(s), layout(), mp_, seed_, frame, uid);
        means_[s] = {ps.mx, ps.my};
        return ps;
    }
    FilterPoint update(size_t s, float zx, float zy, uint32_t frame, uint32_t uid) {
        thread_local std::vector<float> scratch;  // one per OpenMP thread
        if (scratch.size() < 2 * static_cast<size_t>(M_)) scratch.resize(2 * static_cast<size_t>(M_));
        const FilterPoint xy = enkf_analysis<N>(block(s), layout(), zx, zy, r_, seed_, frame, uid,
                                               scratch.data());
        means_[s] = xy;
        return xy;
    }
    void mean_xy(size_t s, float& x, float& y) const {
        x = means_[s].x;
        y = means_[s].y;
    }
    bool members(size_t s, std::vector<float>& xs, std::vector<float>& ys) const {
        const float* b = block(s);
        xs.assign(b, b + M_);
        ys.assign(b + M_, b + 2 * M_);
        return true;
    }
    std::string name() const {
        return std::string("enkf-") + (N == 4 ? "cv" : "ct") + "-M" + std::to_string(M_);
    }

private:
    EnsLayout layout() const { return EnsLayout{M_, M_, 1}; }
    float* block(size_t s) { return ens_.data() + s * slot_stride_; }
    const float* block(size_t s) const { return ens_.data() + s * slot_stride_; }
    int M_;
    size_t slot_stride_;
    MotionParams mp_;
    InitParams ip_;
    float r_;
    uint64_t seed_;
    std::vector<float, CacheAlignedAllocator<float>> ens_;
    std::vector<FilterPoint> means_;
};

class KalmanCvPolicy {
public:
    static constexpr bool uses_cuda = false;
    explicit KalmanCvPolicy(const TrackerConfig& c)
        : mp_{c.accel_std, c.turn_noise, c.turn_persistence},
          ip_{c.init_pos_std, c.init_vel_std, c.init_turn_std}, r_(c.filter_sigma) {}
    void set_params(const TrackerConfig& c) {
        mp_ = MotionParams{c.accel_std, c.turn_noise, c.turn_persistence};
        ip_ = InitParams{c.init_pos_std, c.init_vel_std, c.init_turn_std};
        r_ = c.filter_sigma;
    }
    void resize(size_t slots) { st_.resize(slots); }
    void init(size_t s, float zx, float zy, uint32_t, uint32_t) { kf_init(st_[s], zx, zy, ip_); }
    PosStats predict(size_t s, uint32_t, uint32_t) {
        kf_predict(st_[s], mp_);
        return kf_position_stats(st_[s]);
    }
    void update(size_t s, float zx, float zy, uint32_t, uint32_t) { kf_update(st_[s], zx, zy, r_); }
    void mean_xy(size_t s, float& x, float& y) const {
        x = st_[s].x[0];
        y = st_[s].x[1];
    }
    bool members(size_t, std::vector<float>&, std::vector<float>&) const { return false; }
    std::string name() const { return "kf-cv"; }

private:
    MotionParams mp_;
    InitParams ip_;
    float r_;
    std::vector<KFState> st_;
};

// ------------------------------------------------------------------------
// Shared host-side tracking pipeline
// ------------------------------------------------------------------------

template <class Policy>
class TrackPipeline final : public Tracker {
public:
    explicit TrackPipeline(const TrackerConfig& cfg) : cfg_(cfg), filter_(cfg) {
        nth_ = 1;
#if defined(_OPENMP)
        nth_ = cfg.threads > 0 ? cfg.threads : omp_get_max_threads();
#endif
        grow(256);
    }

    void step(const Measurements& meas) override { step_impl(meas, nullptr); }

    void step_oracle(const Measurements& meas, const std::vector<int32_t>& labels) override {
        if (labels.size() != meas.size())
            throw std::invalid_argument("step_oracle: labels must have one entry per measurement");
        step_impl(meas, &labels);
    }

    const std::vector<TrackView>& tracks() const override { return views_; }
    const StageTimes& last_times() const override { return times_; }
    std::string name() const override { return (Policy::uses_cuda ? "hybrid-" : "cpu-") + filter_.name(); }
    int threads() const override { return nth_; }
    bool members(uint32_t slot, std::vector<float>& xs, std::vector<float>& ys) const override {
        if (slot >= status_.size() || status_[slot] == TrackStatus::Free) return false;
        return filter_.members(slot, xs, ys);
    }

    void update_live_settings(const TrackerConfig& c) override {
        const TrackerConfig keep = cfg_;
        cfg_ = c;
        // Structural settings stay as constructed.
        cfg_.filter = keep.filter;
        cfg_.model = keep.model;
        cfg_.ensemble_size = keep.ensemble_size;
        cfg_.seed = keep.seed;
        cfg_.cuda_kernel = keep.cuda_kernel;
        filter_.set_params(cfg_);
        nth_ = 1;
#if defined(_OPENMP)
        nth_ = cfg_.threads > 0 ? cfg_.threads : omp_get_max_threads();
#endif
    }

private:
    using clock = std::chrono::steady_clock;
    static double ms(clock::time_point a, clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    void step_impl(const Measurements& meas, const std::vector<int32_t>* labels) {
        const uint32_t frame = meas.frame;
        const size_t n = meas.size();
        const auto t0 = clock::now();

        // Active slots in ascending order (deterministic iteration order).
        active_.clear();
        for (uint32_t s = 0; s < status_.size(); ++s)
            if (status_[s] != TrackStatus::Free) active_.push_back(s);
        const auto na = static_cast<int64_t>(active_.size());
        pred_.resize(active_.size());

        // ---- 1. predict (parallel) ----
        const float r2 = cfg_.filter_sigma * cfg_.filter_sigma;
        if constexpr (Policy::uses_cuda) filter_.predict_batch(active_, uid_, frame);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nth_)
#endif
        for (int64_t i = 0; i < na; ++i) {
            const uint32_t s = active_[i];
            PosStats ps;
            if constexpr (Policy::uses_cuda) {
                ps = filter_.prediction(i);
            } else {
                ps = filter_.predict(s, frame, uid_[s]);
            }
            const float a = ps.cxx + r2, b = ps.cxy, c = ps.cyy + r2;  // S = P_pos + R
            const float det = a * c - b * b;
            const float lmax = 0.5f * (a + c) + std::sqrt(0.25f * (a - c) * (a - c) + b * b);
            MatchTrack& m = pred_[i];
            m.slot = s;
            m.px = ps.mx;
            m.py = ps.my;
            m.ia = c / det;
            m.ib = -b / det;
            m.ic = a / det;
            m.radius = std::min(std::sqrt(cfg_.gate * lmax), cfg_.max_gate_px);
            m.tentative = status_[s] == TrackStatus::Tentative;
            m.recover_radius = cfg_.recover_gate > cfg_.gate
                                   ? std::min(std::sqrt(cfg_.recover_gate * lmax), cfg_.recover_max_px)
                                   : 0.f;
        }
        const auto t1 = clock::now();

        // ---- 2. match ----
        if (labels) match_oracle(meas, *labels);
        else matcher_.run(pred_, meas.x.data(), meas.y.data(), n, cfg_.gate,
                          cfg_.matcher_threads > 0 ? cfg_.matcher_threads : nth_, track_meas_, meas_track_,
                          cfg_.recover_gate, cfg_.matcher, cfg_.matcher_tuning);
        const auto t2 = clock::now();

        // ---- 3. update (parallel) ----
        if constexpr (Policy::uses_cuda) {
            filter_.update_batch(active_, uid_, track_meas_, meas);
        } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nth_)
#endif
            for (int64_t i = 0; i < na; ++i) {
                const int32_t j = track_meas_[i];
                if (j >= 0) {
                    const uint32_t s = active_[i];
                    filter_.update(s, meas.x[j], meas.y[j], frame, uid_[s]);
                }
            }
        }
        const auto t3 = clock::now();

        // ---- 4. manage ----
        manage(meas, labels, frame);
        const auto t4 = clock::now();

        times_.predict_ms = ms(t0, t1);
        times_.match_ms = ms(t1, t2);
        times_.matching = labels ? MatchMetrics{} : matcher_.last_metrics();
        times_.update_ms = ms(t2, t3);
        times_.manage_ms = ms(t3, t4);
        if constexpr (Policy::uses_cuda) times_.transfer_ms = filter_.transfer_ms();
    }

    void match_oracle(const Measurements& meas, const std::vector<int32_t>& labels) {
        track_meas_.assign(active_.size(), -1);
        meas_track_.assign(meas.size(), -1);
        slot_index_.assign(status_.size(), -1);
        for (size_t i = 0; i < active_.size(); ++i) slot_index_[active_[i]] = static_cast<int32_t>(i);
        for (size_t j = 0; j < meas.size(); ++j) {
            const auto it = label_slot_.find(labels[j]);
            if (it == label_slot_.end()) continue;
            const int32_t i = slot_index_[it->second];
            if (i >= 0 && track_meas_[i] < 0) {
                track_meas_[i] = static_cast<int32_t>(j);
                meas_track_[j] = i;
            }
        }
    }

    void manage(const Measurements& meas, const std::vector<int32_t>* labels, uint32_t frame) {
        // Hits, misses, confirmation, deletion.
        for (size_t i = 0; i < active_.size(); ++i) {
            const uint32_t s = active_[i];
            ++age_[s];
            meas_of_[s] = track_meas_[i];
            if (track_meas_[i] >= 0) {
                ++hits_[s];
                misses_[s] = 0;
                if (status_[s] == TrackStatus::Tentative && hits_[s] >= static_cast<uint32_t>(cfg_.confirm_hits))
                    status_[s] = TrackStatus::Confirmed;
            } else {
                ++misses_[s];
                const bool dead = status_[s] == TrackStatus::Tentative
                                      ? misses_[s] >= static_cast<uint32_t>(cfg_.tentative_max_misses)
                                      : misses_[s] > static_cast<uint32_t>(cfg_.max_misses);
                if (dead) release(s);
            }
        }

        // Births from unmatched measurements, in measurement order.
        births_.clear();
        for (size_t j = 0; j < meas.size(); ++j) {
            if (meas_track_[j] >= 0) continue;
            const uint32_t s = acquire();
            uid_[s] = next_uid_++;
            status_[s] = cfg_.confirm_hits <= 1 ? TrackStatus::Confirmed : TrackStatus::Tentative;
            hits_[s] = 1;
            misses_[s] = 0;
            age_[s] = 0;
            meas_of_[s] = static_cast<int32_t>(j);
            if (labels) {
                label_[s] = (*labels)[j];
                label_slot_[label_[s]] = s;
            }
            births_.push_back(Birth{s, static_cast<uint32_t>(j)});
        }
        if constexpr (Policy::uses_cuda) {
            filter_.init_batch(births_, uid_, meas);
        } else {
            const auto nb = static_cast<int64_t>(births_.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nth_)
#endif
            for (int64_t k = 0; k < nb; ++k) {
                const Birth& b = births_[k];
                filter_.init(b.slot, meas.x[b.meas], meas.y[b.meas], frame, uid_[b.slot]);
            }
        }

        // Views of all active tracks, by slot.
        active_.clear();
        for (uint32_t s = 0; s < status_.size(); ++s)
            if (status_[s] != TrackStatus::Free) active_.push_back(s);
        views_.resize(active_.size());
        const auto na = static_cast<int64_t>(active_.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nth_)
#endif
        for (int64_t i = 0; i < na; ++i) {
            const uint32_t s = active_[i];
            TrackView& v = views_[i];
            v.uid = uid_[s];
            v.slot = s;
            v.status = status_[s];
            filter_.mean_xy(s, v.x, v.y);
            v.meas = meas_of_[s];
            v.hits = hits_[s];
            v.misses = misses_[s];
            v.age = age_[s];
        }
    }

    uint32_t acquire() {
        if (free_.empty()) grow(status_.size() * 2);
        const uint32_t s = free_.back();
        free_.pop_back();
        return s;
    }

    void release(uint32_t s) {
        if (label_[s] != 0) {
            const auto it = label_slot_.find(label_[s]);
            if (it != label_slot_.end() && it->second == s) label_slot_.erase(it);
            label_[s] = 0;
        }
        status_[s] = TrackStatus::Free;
        free_.push_back(s);
    }

    void grow(size_t cap) {
        const size_t old = status_.size();
        if (cap <= old) return;
        status_.resize(cap, TrackStatus::Free);
        uid_.resize(cap, 0);
        hits_.resize(cap, 0);
        misses_.resize(cap, 0);
        age_.resize(cap, 0);
        meas_of_.resize(cap, -1);
        label_.resize(cap, 0);
        filter_.resize(cap);
        // Push new slots so the lowest index is handed out first.
        for (size_t s = cap; s-- > old;) free_.push_back(static_cast<uint32_t>(s));
    }

    struct Birth {
        uint32_t slot;
        uint32_t meas;
    };

    TrackerConfig cfg_;
    Policy filter_;
    int nth_;
    GatedMatcher matcher_;

    // per-slot state
    std::vector<TrackStatus> status_;
    std::vector<uint32_t> uid_, hits_, misses_, age_;
    std::vector<int32_t> meas_of_, label_;
    std::vector<uint32_t> free_;
    uint32_t next_uid_ = 1;
    std::unordered_map<int32_t, uint32_t> label_slot_;  // oracle mode only

    // per-step scratch
    std::vector<uint32_t> active_;
    std::vector<MatchTrack> pred_;
    std::vector<int32_t> track_meas_, meas_track_, slot_index_;
    std::vector<Birth> births_;
    std::vector<TrackView> views_;
    StageTimes times_;
};

template <class Policy>
using CpuTracker = TrackPipeline<Policy>;

// Build a CPU tracker for the configured filter and motion model.
inline std::unique_ptr<Tracker> make_cpu_tracker(const TrackerConfig& cfg) {
    if (cfg.filter == FilterKind::KF) {
        if (cfg.model != MotionModel::CV)
            throw std::invalid_argument("the exact KF supports only the cv motion model");
        return std::make_unique<CpuTracker<KalmanCvPolicy>>(cfg);
    }
    if (cfg.model == MotionModel::CV) return std::make_unique<CpuTracker<EnkfPolicy<ModelCV>>>(cfg);
    return std::make_unique<CpuTracker<EnkfPolicy<ModelCT>>>(cfg);
}

// Available when linked with the optional enkf_cuda target.
std::unique_ptr<Tracker> make_hybrid_tracker(const TrackerConfig& cfg);

}  // namespace enkf
