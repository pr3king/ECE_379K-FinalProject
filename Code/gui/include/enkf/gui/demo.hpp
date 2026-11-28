// demo.hpp: everything the live demo does except drawing.
//
// Where this fits
// ---------------
//   gui/src/main.cpp (window, widgets, drawing)
//        │  reads state, sends settings
//        ▼
//   enkf::gui::Demo ── per frame: detector -> tracker -> grader -> trails/stats
//
// Keeping this separate from the ImGui code means it compiles and is tested
// without a window (tests/test_demo.cpp), and the drawing code stays a thin
// layer that only reads state.
//
// Settings changes come in two kinds (see apply()):
//   live     detector sigma/dropout, the filter's assumed R and Q, gate,
//            thread count: take effect on the next frame, tracks are kept
//   rebuild  backend, filter type, motion model, ensemble size, load multiplier:
//            need a new tracker; the demo restarts and fast-forwards back to
//            the current frame, so the picture stays where it was

#pragma once

#include <enkf/engine.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace enkf {
namespace gui {

// ---------------------------------------------------------------------------
// Video frames: 8-bit grayscale exported by gui/export_frames.py
// ---------------------------------------------------------------------------
//
// <seq_dir>/frames.bin layout (little-endian):
//   char magic[4] = "ENKI"; uint32 version = 1; uint32 num_frames;
//   uint32 width; uint32 height; uint32 reserved;  then num_frames*height*width bytes
class FrameStack {
public:
    bool load(const std::string& path, std::string* err = nullptr) {
        clear();
        std::ifstream f(path, std::ios::binary);
        if (!f) return fail(err, path + ": cannot open");
        char magic[4];
        uint32_t version = 0, n = 0, w = 0, h = 0, reserved = 0;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&n), 4);
        f.read(reinterpret_cast<char*>(&w), 4);
        f.read(reinterpret_cast<char*>(&h), 4);
        f.read(reinterpret_cast<char*>(&reserved), 4);
        if (!f || std::memcmp(magic, "ENKI", 4) != 0) return fail(err, path + ": not a frames.bin file");
        if (version != 1) return fail(err, path + ": unsupported frames.bin version");
        px_.resize(static_cast<size_t>(n) * w * h);
        f.read(reinterpret_cast<char*>(px_.data()), static_cast<std::streamsize>(px_.size()));
        if (!f) {
            clear();
            return fail(err, path + ": truncated");
        }
        n_ = n;
        w_ = w;
        h_ = h;
        return true;
    }
    void clear() {
        px_.clear();
        n_ = w_ = h_ = 0;
    }
    bool empty() const { return n_ == 0; }
    uint32_t count() const { return n_; }
    uint32_t width() const { return w_; }
    uint32_t height() const { return h_; }
    const uint8_t* frame(uint32_t t) const {
        return t < n_ ? px_.data() + static_cast<size_t>(t) * w_ * h_ : nullptr;
    }

private:
    static bool fail(std::string* err, const std::string& msg) {
        if (err) *err = msg;
        return false;
    }
    uint32_t n_ = 0, w_ = 0, h_ = 0;
    std::vector<uint8_t> px_;
};

// ---------------------------------------------------------------------------
// Colors: golden-ratio hue per track uid, same as preview_tracks.py
// ---------------------------------------------------------------------------
struct RGB8 {
    uint8_t r, g, b;
};

inline RGB8 uid_color(uint32_t uid) {
    const double h = std::fmod(static_cast<double>(uid) * 0.6180339887498949, 1.0) * 6.0;
    const double s = 0.85, v = 1.0;
    const int i = static_cast<int>(h) % 6;
    const double f = h - std::floor(h);
    const double p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f));
    double r = v, g = t, b = p;
    switch (i) {
        case 0: r = v; g = t; b = p; break;
        case 1: r = q; g = v; b = p; break;
        case 2: r = p; g = v; b = t; break;
        case 3: r = p; g = q; b = v; break;
        case 4: r = t; g = p; b = v; break;
        default: r = v; g = p; b = q; break;
    }
    return RGB8{static_cast<uint8_t>(r * 255 + 0.5), static_cast<uint8_t>(g * 255 + 0.5),
                static_cast<uint8_t>(b * 255 + 0.5)};
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------
enum class Backend { CPU, HybridWarp };

inline const char* to_string(Backend b) {
    switch (b) {
        case Backend::CPU: return "CPU (OpenMP)";
        case Backend::HybridWarp: return "CUDA warp filter (hybrid)";
    }
    return "?";
}

struct DemoSettings {
    DetectorConfig det;      // live
    TrackerConfig trk;       // see needs_rebuild()
    int tile = 1;            // load multiplier: tile x tile copies (rebuild)
    Backend backend = Backend::CPU;
};

// Live (no rebuild) unless something structural changed.
inline bool settings_need_rebuild(const DemoSettings& a, const DemoSettings& b) {
    return a.tile != b.tile || a.backend != b.backend || needs_rebuild(a.trk, b.trk);
}

inline bool settings_equal(const DemoSettings& a, const DemoSettings& b) {
    const TrackerConfig &x = a.trk, &y = b.trk;
    return a.tile == b.tile && a.backend == b.backend && a.det.sigma == b.det.sigma &&
           a.det.dropout == b.det.dropout && a.det.seed == b.det.seed && a.det.shuffle == b.det.shuffle &&
           x.filter == y.filter && x.model == y.model && x.ensemble_size == y.ensemble_size &&
           x.filter_sigma == y.filter_sigma && x.accel_std == y.accel_std && x.turn_noise == y.turn_noise &&
           x.turn_persistence == y.turn_persistence && x.init_pos_std == y.init_pos_std &&
           x.init_vel_std == y.init_vel_std && x.init_turn_std == y.init_turn_std && x.gate == y.gate &&
           x.max_gate_px == y.max_gate_px && x.recover_gate == y.recover_gate &&
           x.recover_max_px == y.recover_max_px && x.confirm_hits == y.confirm_hits &&
           x.max_misses == y.max_misses && x.tentative_max_misses == y.tentative_max_misses &&
           x.threads == y.threads && x.seed == y.seed;
}

// ---------------------------------------------------------------------------
// The demo
// ---------------------------------------------------------------------------
struct TrailPoint {
    float x, y;
    uint32_t frame;
};

struct Trail {
    std::vector<TrailPoint> pts;  // oldest first
    bool confirmed = false;       // status at the latest point
    // The track still exists if its newest point is from the current frame;
    // otherwise it ended (cell lost, left the view, or deleted after misses).
    bool active_at(int64_t frame) const { return !pts.empty() && pts.back().frame == frame; }
};

struct DemoStats {
    StageTimes avg;                   // mean over the last kAvgWindow frames
    std::vector<float> total_history; // ms per frame, newest last (for a plot)
    GradeSummary grade;               // since the last restart
    size_t measurements = 0;          // this frame, in view
    size_t confirmed = 0;             // this frame, in view
    size_t true_cells = 0;            // this frame, in view
    size_t tracks_total = 0;          // all tracks the tracker holds (all tiles)
    size_t dets_total = 0;            // all true detections this frame (all tiles)
};

enum class ApplyResult { None, Live, Rebuilt };

class Demo {
public:
    static constexpr size_t kAvgWindow = 30;
    static constexpr size_t kHistory = 240;

    // Open a sequence directory (frames.bin inside it is optional).
    bool open(const std::string& seq_dir, const DemoSettings& s, std::string* err = nullptr) {
        try {
            Sequence base = load_sequence(seq_dir);
            FrameStack frames;
            const std::string fpath = (std::filesystem::path(seq_dir) / "frames.bin").string();
            frames_note_.clear();
            if (std::filesystem::exists(fpath)) {
                std::string ferr;
                if (!frames.load(fpath, &ferr)) frames_note_ = ferr;
                else if (frames.width() != base.width || frames.height() != base.height) {
                    frames_note_ = "frames.bin size doesn't match the sequence; ignoring it";
                    frames.clear();
                }
            } else {
                frames_note_ = "no frames.bin (synthetic data, or run gui/export_frames.py)";
            }
            real_data_ = read_source(seq_dir) == "ctc";
            open_sequence(std::move(base), std::move(frames), s);
            seq_dir_ = seq_dir;
            return true;
        } catch (const std::exception& e) {
            if (err) *err = e.what();
            return false;
        }
    }

    // Same, from memory (used by tests).
    void open_sequence(Sequence base, FrameStack frames, const DemoSettings& s) {
        base_ = std::move(base);
        frames_ = std::move(frames);
        fit_ = fit_motion(base_);
        s_ = normalized(s);
        retile();
        restart();
    }

    // Apply new settings. Live changes keep the tracks; structural changes
    // rebuild the tracker and fast-forward back to the current frame.
    ApplyResult apply(const DemoSettings& requested) {
        const DemoSettings s = normalized(requested);
        if (settings_equal(s, s_)) return ApplyResult::None;
        const bool rebuild = !tracker_ || settings_need_rebuild(s_, s);
        if (tracker_ && rebuild && (s.backend != s_.backend || s.backend == Backend::HybridWarp)) {
            rebuild_with_replay(s);
            return ApplyResult::Rebuilt;
        }
        const bool retile_needed = s.tile != s_.tile;
        s_ = s;
        if (!rebuild) {
            tracker_->update_live_settings(s_.trk);
            return ApplyResult::Live;
        }
        if (retile_needed) retile();
        const int64_t target = frame_;
        if (target < 0) restart();
        else seek(static_cast<uint32_t>(target));
        return ApplyResult::Rebuilt;
    }

    // Advance one frame. Wraps to frame 0 (with a fresh tracker) after the end.
    void step() { step_impl(true); }

    // Back to "nothing processed yet" with a fresh tracker.
    void restart() {
        tracker_ = make_tracker();
        grader_ = Grader();
        trails_.clear();
        frame_ = -1;
        meas_.x.clear();
        meas_.y.clear();
        truth_.local.clear();
        times_.clear();
        stats_ = DemoStats();
    }

    // Restart and run frames 0..t, so frame t is the latest processed. The
    // tracker is recursive, so this is the only way to land on frame t with
    // the same tracks a normal playthrough would have.
    void seek(uint32_t t) {
        if (seq_.num_frames == 0) return;
        t = std::min(t, seq_.num_frames - 1);
        restart();
        for (uint32_t i = 0; i <= t; ++i)
            step_impl(/*record_trails=*/persist_trails_ || i + static_cast<uint32_t>(trail_len_) > t);
    }

    // ---- state for drawing ----
    bool is_open() const { return tracker_ != nullptr; }
    const std::string& seq_dir() const { return seq_dir_; }
    const Sequence& sequence() const { return seq_; }    // tiled
    const Sequence& base_sequence() const { return base_; }
    uint32_t view_width() const { return base_.width; }  // the first tile
    uint32_t view_height() const { return base_.height; }
    uint32_t num_frames() const { return seq_.num_frames; }
    int64_t frame() const { return frame_; }              // latest processed, -1 if none
    bool at_end() const { return frame_ >= 0 && frame_ + 1 >= static_cast<int64_t>(seq_.num_frames); }
    const DemoSettings& settings() const { return s_; }
    const Tracker& tracker() const { return *tracker_; }
    const Measurements& measurements() const { return meas_; }
    const MeasurementTruth& truth() const { return truth_; }
    const std::unordered_map<uint32_t, Trail>& trails() const { return trails_; }
    const DemoStats& stats() const { return stats_; }
    const FrameStack& frames() const { return frames_; }
    const std::string& frames_note() const { return frames_note_; }

    // True for real (Cell Tracking Challenge) data, per meta.json "source".
    bool real_data() const { return real_data_; }
    // Motion noise estimated from this sequence's annotated tracks (fit.hpp).
    const MotionFit& motion_fit() const { return fit_; }

    // Settings suited to real cells: constant-velocity model with Q fitted to
    // the data. Real cells don't follow the synthetic generator's motion, and
    // the defaults (tuned for synthetic data) lose them.
    DemoSettings real_cell_settings(DemoSettings s) const {
        s.trk.model = MotionModel::CV;
        if (fit_.ok()) {
            s.trk.accel_std = fit_.accel_std;
            s.trk.init_vel_std = fit_.init_vel_std;
        }
        return s;
    }

    // Current video frame (nullptr if there's no video for this sequence).
    const uint8_t* image() const {
        if (frame_ < 0 || frames_.empty()) return nullptr;
        return frames_.frame(static_cast<uint32_t>(frame_));
    }

    // True if (x, y) lies in the displayed area (the first tile, plus a margin).
    bool in_view(float x, float y, float margin = 0.f) const {
        return x >= -0.5f - margin && y >= -0.5f - margin && x < base_.width + margin &&
               y < base_.height + margin;
    }

    int trail_len() const { return trail_len_; }
    void set_trail_len(int n) { trail_len_ = std::max(2, n); }

    // Persistent trails: when on, trails never disappear. Every track keeps
    // its whole path for the run, including tracks that have ended, and
    // trail_len is ignored. When off (the default), trails keep only the last
    // trail_len frames. Turning it on mid-run replays to the current frame so
    // the earlier part of each path is filled in.
    bool persist_trails() const { return persist_trails_; }
    void set_persist_trails(bool on) {
        if (on == persist_trails_) return;
        persist_trails_ = on;
        if (on && frame_ >= 0) seek(static_cast<uint32_t>(frame_));
    }

    // Ensemble members of the track with this uid (false if gone or no ensemble).
    bool members(uint32_t uid, std::vector<float>& xs, std::vector<float>& ys) const {
        for (const TrackView& v : tracker_->tracks())
            if (v.uid == uid) return tracker_->members(v.slot, xs, ys);
        return false;
    }

    // Nearest confirmed track to (x, y) within max_dist px, or 0.
    uint32_t pick(float x, float y, float max_dist) const {
        uint32_t best = 0;
        float bd = max_dist * max_dist;
        for (const TrackView& v : tracker_->tracks()) {
            if (v.status != TrackStatus::Confirmed) continue;
            const float d = (v.x - x) * (v.x - x) + (v.y - y) * (v.y - y);
            if (d < bd) {
                bd = d;
                best = v.uid;
            }
        }
        return best;
    }

    static int max_threads() {
#if defined(_OPENMP)
        return std::max(1, omp_get_num_procs());
#else
        return 1;
#endif
    }

    static bool cuda_available() {
#if defined(ENKF_ENABLE_CUDA)
        static const bool available = [] {
            try {
                TrackerConfig cfg;
                cfg.cuda_kernel = CudaKernel::Warp;
                // Construction allocates the first device slots through the tracker.
                make_hybrid_tracker(cfg);
                return true;
            } catch (const std::exception&) {
                return false;
            }
        }();
        return available;
#else
        return false;
#endif
    }

    // Sequence directories (containing detections.bin) under data_dir, sorted.
    static std::vector<std::string> list_sequences(const std::string& data_dir) {
        std::vector<std::string> out;
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator(data_dir, ec)) {
            if (e.is_directory() && std::filesystem::exists(e.path() / "detections.bin"))
                out.push_back(e.path().string());
        }
        std::sort(out.begin(), out.end());
        return out;
    }

private:
    // The "source" value from meta.json ("ctc", "synthetic", ...), or "".
    static std::string read_source(const std::string& seq_dir) {
        std::ifstream f((std::filesystem::path(seq_dir) / "meta.json").string());
        if (!f) return "";
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const size_t key = text.find("\"source\"");
        if (key == std::string::npos) return "";
        const size_t open = text.find('"', text.find(':', key) + 1);
        const size_t close = open == std::string::npos ? open : text.find('"', open + 1);
        if (close == std::string::npos) return "";
        return text.substr(open + 1, close - open - 1);
    }

    static DemoSettings normalized(DemoSettings s) {
        s.tile = std::max(1, s.tile);
        if (s.trk.filter == FilterKind::KF) s.trk.model = MotionModel::CV;  // KF is CV-only
        s.trk.init_pos_std = s.trk.filter_sigma;  // same convention as run_tracker
        if (s.trk.threads <= 0) s.trk.threads = max_threads();
        return s;
    }

    std::unique_ptr<Tracker> make_tracker() const {
        if (s_.backend == Backend::CPU) return make_cpu_tracker(s_.trk);
#if defined(ENKF_ENABLE_CUDA)
        TrackerConfig cfg = s_.trk;
        cfg.cuda_kernel = CudaKernel::Warp;
        return make_hybrid_tracker(cfg);
#else
        throw std::runtime_error("The demo was built without CUDA");
#endif
    }

    void rebuild_with_replay(const DemoSettings& settings) {
        // Keep the displayed tracker intact until the new backend has replayed
        // successfully. Video and dataset metadata stay with this demo.
        Demo replay;
        replay.base_ = base_;
        replay.s_ = settings;
        replay.retile();
        replay.trail_len_ = trail_len_;
        replay.persist_trails_ = persist_trails_;
        if (frame_ < 0 || replay.seq_.num_frames == 0) replay.restart();
        else replay.seek(static_cast<uint32_t>(frame_));

        if (s_.tile != settings.tile) seq_ = std::move(replay.seq_);
        s_ = settings;
        tracker_ = std::move(replay.tracker_);
        meas_ = std::move(replay.meas_);
        truth_ = std::move(replay.truth_);
        grader_ = std::move(replay.grader_);
        trails_ = std::move(replay.trails_);
        times_ = std::move(replay.times_);
        stats_ = std::move(replay.stats_);
        frame_ = replay.frame_;
    }

    void retile() {
        seq_ = s_.tile > 1 ? tile_sequence(base_, static_cast<uint32_t>(s_.tile),
                                           static_cast<uint32_t>(s_.tile))
                           : base_;
    }

    void step_impl(bool record_trails) {
        if (!tracker_ || seq_.num_frames == 0) return;
        if (at_end()) restart();
        const auto t = static_cast<uint32_t>(frame_ + 1);
        det_.run(seq_, t, s_.det, meas_, truth_);
        tracker_->step(meas_);
        grader_.score(seq_, meas_, truth_, *tracker_);
        frame_ = t;
        if (record_trails) update_trails();
        update_stats();
    }

    void update_trails() {
        const auto t = static_cast<uint32_t>(frame_);
        for (const TrackView& v : tracker_->tracks()) {
            if (!in_view(v.x, v.y, 50.f)) continue;
            Trail& tr = trails_[v.uid];
            tr.pts.push_back(TrailPoint{v.x, v.y, t});
            tr.confirmed = v.status == TrackStatus::Confirmed;
        }
        if (persist_trails_) return;  // keep everything
        const auto keep = static_cast<uint32_t>(trail_len_);
        for (auto it = trails_.begin(); it != trails_.end();) {
            auto& p = it->second.pts;
            size_t drop = 0;
            while (drop < p.size() && p[drop].frame + keep <= t) ++drop;
            if (drop) p.erase(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(drop));
            if (p.empty()) it = trails_.erase(it);
            else ++it;
        }
    }

    void update_stats() {
        times_.push_back(tracker_->last_times());
        if (times_.size() > kAvgWindow) times_.erase(times_.begin());
        StageTimes a;
        for (const StageTimes& st : times_) {
            a.predict_ms += st.predict_ms;
            a.match_ms += st.match_ms;
            a.update_ms += st.update_ms;
            a.manage_ms += st.manage_ms;
        }
        const double n = static_cast<double>(times_.size());
        a.predict_ms /= n;
        a.match_ms /= n;
        a.update_ms /= n;
        a.manage_ms /= n;
        stats_.avg = a;
        stats_.total_history.push_back(static_cast<float>(tracker_->last_times().total()));
        if (stats_.total_history.size() > kHistory) stats_.total_history.erase(stats_.total_history.begin());
        stats_.grade = grader_.summary();

        stats_.measurements = 0;
        for (size_t j = 0; j < meas_.size(); ++j) stats_.measurements += in_view(meas_.x[j], meas_.y[j]);
        stats_.confirmed = 0;
        for (const TrackView& v : tracker_->tracks())
            stats_.confirmed += v.status == TrackStatus::Confirmed && in_view(v.x, v.y);
        const FrameView f = seq_.frame(static_cast<uint32_t>(frame_));
        stats_.true_cells = 0;
        for (size_t i = 0; i < f.count; ++i) stats_.true_cells += in_view(f.x[i], f.y[i]);
        stats_.tracks_total = tracker_->tracks().size();
        stats_.dets_total = f.count;
    }

    Sequence base_, seq_;
    FrameStack frames_;
    std::string seq_dir_, frames_note_;
    DemoSettings s_;
    std::unique_ptr<Tracker> tracker_;
    CpuDetector det_;
    Measurements meas_;
    MeasurementTruth truth_;
    Grader grader_;
    std::unordered_map<uint32_t, Trail> trails_;
    std::vector<StageTimes> times_;
    DemoStats stats_;
    MotionFit fit_;
    bool real_data_ = false;
    int64_t frame_ = -1;
    int trail_len_ = 20;
    bool persist_trails_ = false;
};

}  // namespace gui
}  // namespace enkf
