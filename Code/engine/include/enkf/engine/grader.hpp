// grader.hpp: score the tracker against the hidden truth.
//
// This is the ONLY engine code that reads MeasurementTruth. It runs after
// Tracker::step() each frame and is never timed as part of the tracker.
//
// How a track is linked to a true cell: when a confirmed track is matched to
// measurement j, the truth link says which true cell j came from. The track
// is then "following" that cell until it's matched to a different one.
//
// Metrics (all over confirmed tracks):
//   rmse            position error of every confirmed track vs. the true cell
//                   it follows, in every frame that cell exists (including
//                   frames where the track coasts without a measurement)
//   matched_rmse    the same, only in frames where the track was matched
//   raw_rmse        error of the raw measurements those tracks were matched
//                   to; matched_rmse / raw_rmse < 1 means the filter is
//                   removing noise
//   id_switches     times a track's matched cell changed (a swap between two
//                   cells counts once per track involved; a division counts
//                   once for the parent following a daughter)
//   coverage        fraction of true cells that some confirmed track follows
//   new_tracks      confirmed tracks that started after the first frame
//   new_cells       true cells that first appeared after the first frame
//                   (entering the view, or daughters of a division). When
//                   new_tracks is much larger than new_cells, the tracker is
//                   losing cells and restarting them ("fragmentation").
//
// RMSE here is Euclidean position error: raw measurements with per-axis
// noise sigma have raw_rmse ~ sigma * sqrt(2).

#pragma once

#include <enkf/detector.hpp>
#include <enkf/engine/tracker.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace enkf {

struct GradeSummary {
    size_t frames = 0;
    double rmse = 0, matched_rmse = 0, raw_rmse = 0;
    size_t id_switches = 0;
    double coverage = 0;              // mean over frames
    double confirmed_per_frame = 0;   // mean confirmed tracks per frame
    double true_cells_per_frame = 0;  // mean true cells per frame
    size_t new_tracks = 0;            // confirmed tracks started after the first frame
    size_t new_cells = 0;             // true cells that appeared after the first frame
};

class Grader {
public:
    void score(const Sequence& seq, const Measurements& meas, const MeasurementTruth& truth,
               const Tracker& tracker) {
        const FrameView f = seq.frame(truth.frame);
        followed_.assign(f.count, 0);
        if (frames_ == 0) first_frame_ = truth.frame;
        for (size_t i = 0; i < f.count; ++i)
            if (seen_cells_.insert(f.true_id[i]).second && truth.frame != first_frame_) ++new_cells_;
        size_t confirmed = 0;
        for (const TrackView& tv : tracker.tracks()) {
            if (tv.status != TrackStatus::Confirmed) continue;
            ++confirmed;
            if (seen_tracks_.insert(tv.uid).second && truth.frame - tv.age != first_frame_) ++new_tracks_;
            if (tv.meas >= 0) {
                const uint32_t i = truth.local[static_cast<size_t>(tv.meas)];
                const int32_t tid = f.true_id[i];
                auto it = last_.find(tv.uid);
                if (it != last_.end() && it->second != tid) ++switches_;
                last_[tv.uid] = tid;
                const double ex = tv.x - f.x[i], ey = tv.y - f.y[i];
                const double rx = meas.x[static_cast<size_t>(tv.meas)] - f.x[i];
                const double ry = meas.y[static_cast<size_t>(tv.meas)] - f.y[i];
                sq_matched_ += ex * ex + ey * ey;
                sq_raw_ += rx * rx + ry * ry;
                ++n_matched_;
            }
            const auto it = last_.find(tv.uid);
            if (it == last_.end()) continue;
            // True ids are sorted within a frame (FORMAT.md), so binary search.
            const int32_t* b = f.true_id;
            const int32_t* e = f.true_id + f.count;
            const int32_t* p = std::lower_bound(b, e, it->second);
            if (p == e || *p != it->second) continue;  // that cell left or ended
            const size_t i = static_cast<size_t>(p - b);
            const double ex = tv.x - f.x[i], ey = tv.y - f.y[i];
            sq_all_ += ex * ex + ey * ey;
            ++n_all_;
            followed_[i] = 1;
        }
        size_t covered = 0;
        for (char c : followed_) covered += c ? 1 : 0;
        if (f.count) coverage_sum_ += static_cast<double>(covered) / f.count;
        confirmed_sum_ += confirmed;
        true_sum_ += f.count;
        ++frames_;
    }

    GradeSummary summary() const {
        GradeSummary s;
        s.frames = frames_;
        s.rmse = n_all_ ? std::sqrt(sq_all_ / n_all_) : 0;
        s.matched_rmse = n_matched_ ? std::sqrt(sq_matched_ / n_matched_) : 0;
        s.raw_rmse = n_matched_ ? std::sqrt(sq_raw_ / n_matched_) : 0;
        s.id_switches = switches_;
        s.coverage = frames_ ? coverage_sum_ / frames_ : 0;
        s.confirmed_per_frame = frames_ ? static_cast<double>(confirmed_sum_) / frames_ : 0;
        s.true_cells_per_frame = frames_ ? static_cast<double>(true_sum_) / frames_ : 0;
        s.new_tracks = new_tracks_;
        s.new_cells = new_cells_;
        return s;
    }

private:
    std::unordered_map<uint32_t, int32_t> last_;  // track uid -> true id it follows
    std::unordered_set<uint32_t> seen_tracks_;
    std::unordered_set<int32_t> seen_cells_;
    uint32_t first_frame_ = 0;
    size_t new_tracks_ = 0, new_cells_ = 0;
    std::vector<char> followed_;
    double sq_all_ = 0, sq_matched_ = 0, sq_raw_ = 0, coverage_sum_ = 0;
    size_t n_all_ = 0, n_matched_ = 0, switches_ = 0, frames_ = 0, confirmed_sum_ = 0, true_sum_ = 0;
};

}  // namespace enkf
