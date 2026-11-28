// matcher.hpp: pair predicted tracks with this frame's measurements.
//
// Each track brings its predicted position and innovation covariance
// S = (predicted position covariance) + R. A measurement z is a candidate
// for a track if its Mahalanobis distance passes the gate:
//
//     d^2 = (z - z_pred)^T S^-1 (z - z_pred) < gate
//
// Then candidates are assigned greedily, cheapest first, one-to-one:
// confirmed tracks pick before tentative ones, so a new, very uncertain
// track can't steal a measurement from an established one.
//
// Recovery pass: confirmed tracks still unmatched after that get a second,
// wider gate (recover_gate, recover_radius) against the measurements still
// unmatched. That catches a cell that moved more than the motion model
// expected, which would otherwise start a new track.
//
// Parallel structure (this is the interesting part for the class):
//   1. build a uniform grid over the measurements      serial, O(n)
//   2. each track scans nearby grid cells for gated     PARALLEL over tracks
//      candidates into a thread-local list
//   3. merge and sort all candidates                    serial, O(c log c)
//   4. greedy assignment                                serial, O(c)
// The components mode partitions each pass by shared endpoints and sorts
// and assigns independent components in parallel.
//
// Determinism: candidates are sorted on a full key (tentative, cost, track,
// measurement), so the result doesn't depend on which thread found what.

#pragma once

#include <enkf/engine/cache_aligned.hpp>
#include <enkf/engine/config.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace enkf {

struct MatchTrack {
    uint32_t slot;
    float px, py;      // predicted position
    float ia, ib, ic;  // S^-1 = [[ia, ib], [ib, ic]]
    float radius;      // px; no measurement farther than this can pass the gate
    bool tentative;
    float recover_radius = 0.f;  // px; search radius for the recovery pass (0 = none)
};

struct MatchMetrics {
    double grid_ms = 0, search_ms = 0, merge_ms = 0, partition_ms = 0, sort_ms = 0, assign_ms = 0;
    double normal_partition_ms = 0, recovery_partition_ms = 0;
    size_t candidates = 0, normal_components = 0, recovery_components = 0, eligible_recovery_pairs = 0;
    size_t largest_normal_pairs = 0, largest_recovery_pairs = 0;
};

class GatedMatcher {
public:
    // track_meas[i] = measurement for tracks[i] or -1;
    // meas_track[j] = index into `tracks` for measurement j or -1.
    // recover_gate = 0 disables the recovery pass.
    void run(const std::vector<MatchTrack>& tracks, const float* mx, const float* my, size_t n,
             float gate, int threads, std::vector<int32_t>& track_meas,
             std::vector<int32_t>& meas_track, float recover_gate = 0.f,
             MatcherMode mode = MatcherMode::Global, MatcherTuning tuning = {}) {
        track_meas.assign(tracks.size(), -1);
        meas_track.assign(n, -1);
        recovered_ = 0;
        metrics_ = {};
        pairs_.clear();
        if (tracks.empty() || n == 0) return;
        auto start = Clock::now();
        build_grid(tracks, mx, my, n);
        metrics_.grid_ms = lap(start);
        if (tuning.early_radius) collect_candidates<true>(tracks, mx, my, gate, recover_gate, threads);
        else collect_candidates<false>(tracks, mx, my, gate, recover_gate, threads);
        metrics_.search_ms = lap(start);
        merge_candidates(threads);
        metrics_.merge_ms = lap(start);
        metrics_.candidates = pairs_.size();
        if (mode == MatcherMode::Components) {
            components_pass(false, threads, track_meas, meas_track);
            if (recover_gate > gate) {
                if (tuning.recovery_sort) sort_recovery(track_meas, meas_track);
                else components_pass(true, threads, track_meas, meas_track);
            }
            metrics_.partition_ms = metrics_.normal_partition_ms + metrics_.recovery_partition_ms;
        } else {
            std::sort(pairs_.begin(), pairs_.end(), precedes);
            metrics_.sort_ms = lap(start);
            recovered_ = assign(pairs_.begin(), pairs_.end(), track_meas, meas_track);
            metrics_.assign_ms = lap(start);
        }
    }

    size_t last_candidate_count() const { return pairs_.size(); }
    size_t last_recovered() const { return recovered_; }  // matches made by the recovery pass
    const MatchMetrics& last_metrics() const { return metrics_; }

private:
    using Clock = std::chrono::steady_clock;
    static double lap(Clock::time_point& start) {
        const auto now = Clock::now();
        const double elapsed = std::chrono::duration<double, std::milli>(now - start).count();
        start = now;
        return elapsed;
    }

    struct Pair {
        float cost;
        uint32_t track;
        uint32_t meas;
        uint8_t tentative;
        uint8_t recovery;  // 1 = only passes the wider recovery gate
    };

    static bool precedes(const Pair& a, const Pair& b) {
        if (a.recovery != b.recovery) return a.recovery < b.recovery;
        if (a.tentative != b.tentative) return a.tentative < b.tentative;
        if (a.cost != b.cost) return a.cost < b.cost;
        if (a.track != b.track) return a.track < b.track;
        return a.meas < b.meas;
    }

    using PairIterator = std::vector<Pair>::const_iterator;
    static size_t assign(PairIterator begin, PairIterator end, std::vector<int32_t>& track_meas,
                         std::vector<int32_t>& meas_track) {
        size_t recovered = 0;
        for (auto it = begin; it != end; ++it) {
            const Pair& p = *it;
            if (track_meas[p.track] < 0 && meas_track[p.meas] < 0) {
                track_meas[p.track] = static_cast<int32_t>(p.meas);
                meas_track[p.meas] = static_cast<int32_t>(p.track);
                recovered += p.recovery;
            }
        }
        return recovered;
    }

    size_t root(size_t vertex) {
        while (parents_[vertex] != vertex) {
            parents_[vertex] = parents_[parents_[vertex]];
            vertex = parents_[vertex];
        }
        return vertex;
    }

    void join(size_t a, size_t b) {
        a = root(a);
        b = root(b);
        if (a == b) return;
        if (ranks_[a] < ranks_[b]) std::swap(a, b);
        parents_[b] = a;
        if (ranks_[a] == ranks_[b]) ++ranks_[a];
    }

    void components_pass(bool recovery, int threads, std::vector<int32_t>& track_meas,
                         std::vector<int32_t>& meas_track) {
        auto start = Clock::now();
        double& partition_ms = recovery ? metrics_.recovery_partition_ms : metrics_.normal_partition_ms;
        eligible_.clear();
        for (size_t i = 0; i < pairs_.size(); ++i) {
            const Pair& p = pairs_[i];
            if (p.recovery == recovery && (!recovery || (track_meas[p.track] < 0 && meas_track[p.meas] < 0)))
                eligible_.push_back(i);
        }
        if (eligible_.empty()) {
            partition_ms = lap(start);
            return;
        }

        const size_t tracks = track_meas.size();
        const size_t vertices = tracks + meas_track.size();
        parents_.resize(vertices);
        std::iota(parents_.begin(), parents_.end(), size_t{0});
        ranks_.assign(vertices, 0);
        for (const size_t i : eligible_) {
            const Pair& p = pairs_[i];
            join(p.track, tracks + p.meas);
        }

        const size_t unseen = vertices;  // component IDs are smaller than the vertex count
        component_.assign(vertices, unseen);
        ends_.clear();
        for (const size_t index : eligible_) {
            const size_t representative = root(pairs_[index].track);
            size_t& group = component_[representative];
            if (group == unseen) {
                group = ends_.size();
                ends_.push_back(0);
            }
            ++ends_[group];
        }
        const size_t largest = *std::max_element(ends_.begin(), ends_.end());
        if (recovery) {
            metrics_.recovery_components = ends_.size();
            metrics_.largest_recovery_pairs = largest;
            metrics_.eligible_recovery_pairs = eligible_.size();
        } else {
            metrics_.normal_components = ends_.size();
            metrics_.largest_normal_pairs = largest;
        }
        std::partial_sum(ends_.begin(), ends_.end(), ends_.begin());
        grouped_.resize(eligible_.size());
        // Reuse ends_ as per-component write cursors. After scattering they
        // are the starts, so append a final sentinel to delimit the last group.
        for (const size_t index : eligible_) {
            const Pair& p = pairs_[index];
            grouped_[--ends_[component_[root(p.track)]]] = p;
        }
        ends_.push_back(grouped_.size());
        partition_ms = lap(start);

        const auto groups = static_cast<int64_t>(ends_.size() - 1);
#if defined(_OPENMP)
        const int workers = threads > 0 ? threads : omp_get_max_threads();
        const bool parallel = workers > 1 && groups > 16 && grouped_.size() >= 1024;
#pragma omp parallel for schedule(dynamic, 16) num_threads(workers) if(parallel)
#else
        (void)threads;
#endif
        for (int64_t group = 0; group < groups; ++group)
            std::sort(grouped_.begin() + ends_[group], grouped_.begin() + ends_[group + 1], precedes);
        metrics_.sort_ms += lap(start);

        size_t recovered = 0;
        // Different components have disjoint track and measurement indices.
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 16) num_threads(workers) if(parallel) reduction(+:recovered)
#endif
        for (int64_t group = 0; group < groups; ++group)
            recovered += assign(grouped_.begin() + ends_[group], grouped_.begin() + ends_[group + 1],
                                track_meas, meas_track);
        recovered_ += recovered;
        metrics_.assign_ms += lap(start);
    }

    void sort_recovery(std::vector<int32_t>& track_meas, std::vector<int32_t>& meas_track) {
        auto start = Clock::now();
        grouped_.clear();
        for (const Pair& p : pairs_) {
            if (p.recovery && track_meas[p.track] < 0 && meas_track[p.meas] < 0)
                grouped_.push_back(p);
        }
        metrics_.eligible_recovery_pairs = grouped_.size();
        metrics_.recovery_partition_ms = lap(start);
        if (grouped_.empty()) return;
        std::sort(grouped_.begin(), grouped_.end(), precedes);
        metrics_.sort_ms += lap(start);
        recovered_ += assign(grouped_.begin(), grouped_.end(), track_meas, meas_track);
        metrics_.assign_ms += lap(start);
    }

    // Each push_back updates the vector header. Give each worker its own line.
    struct alignas(cache_line_bytes) CandidateBuffer {
        std::vector<Pair> pairs;
    };

    void build_grid(const std::vector<MatchTrack>& tracks, const float* mx, const float* my, size_t n) {
        minx_ = maxx_ = mx[0];
        miny_ = maxy_ = my[0];
        for (size_t j = 1; j < n; ++j) {
            minx_ = std::min(minx_, mx[j]);
            maxx_ = std::max(maxx_, mx[j]);
            miny_ = std::min(miny_, my[j]);
            maxy_ = std::max(maxy_, my[j]);
        }
        // Cell size ~ a typical gate radius, so most tracks scan about 3x3 cells.
        radii_.resize(tracks.size());
        for (size_t i = 0; i < tracks.size(); ++i) radii_[i] = tracks[i].radius;
        std::nth_element(radii_.begin(), radii_.begin() + radii_.size() / 2, radii_.end());
        cell_ = std::max(1.0f, radii_[radii_.size() / 2]);
        // Keep the grid at most ~4 cells per measurement.
        for (;;) {
            nx_ = static_cast<int64_t>((maxx_ - minx_) / cell_) + 1;
            ny_ = static_cast<int64_t>((maxy_ - miny_) / cell_) + 1;
            if (nx_ * ny_ <= static_cast<int64_t>(4 * n + 16)) break;
            cell_ *= 2.0f;
        }
        start_.assign(static_cast<size_t>(nx_ * ny_ + 1), 0);
        cell_of_.resize(n);
        for (size_t j = 0; j < n; ++j) {
            const int64_t cx = static_cast<int64_t>((mx[j] - minx_) / cell_);
            const int64_t cy = static_cast<int64_t>((my[j] - miny_) / cell_);
            cell_of_[j] = static_cast<uint32_t>(cy * nx_ + cx);
            ++start_[cell_of_[j] + 1];
        }
        for (size_t c = 1; c < start_.size(); ++c) start_[c] += start_[c - 1];
        items_.resize(n);
        fill_ = start_;
        for (size_t j = 0; j < n; ++j) items_[fill_[cell_of_[j]]++] = static_cast<uint32_t>(j);
    }

    template <bool EarlyRadius>
    void collect_candidates(const std::vector<MatchTrack>& tracks, const float* mx, const float* my,
                            float gate, float recover_gate, int threads) {
        int nth = 1;
#if defined(_OPENMP)
        nth = threads > 0 ? threads : omp_get_max_threads();
#endif
        (void)threads;
        if (static_cast<int>(local_.size()) < nth) local_.resize(nth);
        for (int t = 0; t < nth; ++t) local_[t].pairs.clear();
        const auto nt = static_cast<int64_t>(tracks.size());

#if defined(_OPENMP)
#pragma omp parallel num_threads(nth)
#endif
        {
            int tid = 0;
#if defined(_OPENMP)
            tid = omp_get_thread_num();
#endif
            std::vector<Pair>& out = local_[tid].pairs;
#if defined(_OPENMP)
#pragma omp for schedule(dynamic, 256)
#endif
            for (int64_t i = 0; i < nt; ++i) {
                const MatchTrack& tr = tracks[i];
                const float r2 = tr.radius * tr.radius;
                // Confirmed tracks also look for recovery candidates, farther out.
                const bool recover = recover_gate > gate && !tr.tentative && tr.recover_radius > tr.radius;
                const float search = recover ? tr.recover_radius : tr.radius;
                const float rr2 = tr.recover_radius * tr.recover_radius;
                const int64_t cx0 = std::max<int64_t>(0, static_cast<int64_t>(std::floor((tr.px - search - minx_) / cell_)));
                const int64_t cx1 = std::min<int64_t>(nx_ - 1, static_cast<int64_t>(std::floor((tr.px + search - minx_) / cell_)));
                const int64_t cy0 = std::max<int64_t>(0, static_cast<int64_t>(std::floor((tr.py - search - miny_) / cell_)));
                const int64_t cy1 = std::min<int64_t>(ny_ - 1, static_cast<int64_t>(std::floor((tr.py + search - miny_) / cell_)));
                for (int64_t cy = cy0; cy <= cy1; ++cy) {
                    for (int64_t cx = cx0; cx <= cx1; ++cx) {
                        const size_t c = static_cast<size_t>(cy * nx_ + cx);
                        for (uint32_t k = start_[c]; k < start_[c + 1]; ++k) {
                            const uint32_t j = items_[k];
                            const float dx = mx[j] - tr.px, dy = my[j] - tr.py;
                            const float e2 = dx * dx + dy * dy;
                            if constexpr (EarlyRadius) {
                                if (!(e2 <= r2 || (recover && e2 <= rr2))) continue;
                            }
                            const float d2 = dx * (tr.ia * dx + tr.ib * dy) + dy * (tr.ib * dx + tr.ic * dy);
                            if (e2 <= r2 && d2 < gate)
                                out.push_back(Pair{d2, static_cast<uint32_t>(i), j,
                                                   static_cast<uint8_t>(tr.tentative ? 1 : 0), 0});
                            else if (recover && e2 <= rr2 && d2 < recover_gate)
                                out.push_back(Pair{d2, static_cast<uint32_t>(i), j, 0, 1});
                        }
                    }
                }
            }
        }
    }

    void merge_candidates(int threads) {
        int nth = 1;
#if defined(_OPENMP)
        nth = threads > 0 ? threads : omp_get_max_threads();
#else
        (void)threads;
#endif
        size_t total = 0;
        for (int t = 0; t < nth; ++t) total += local_[t].pairs.size();
        pairs_.reserve(total);
        for (int t = 0; t < nth; ++t) {
            const auto& candidates = local_[t].pairs;
            pairs_.insert(pairs_.end(), candidates.begin(), candidates.end());
        }
    }

    float minx_ = 0, maxx_ = 0, miny_ = 0, maxy_ = 0, cell_ = 1;
    int64_t nx_ = 1, ny_ = 1;
    std::vector<float> radii_;
    std::vector<uint32_t> start_, fill_, cell_of_, items_;
    std::vector<CandidateBuffer> local_;
    std::vector<Pair> pairs_;
    std::vector<Pair> grouped_;
    std::vector<size_t> eligible_, parents_, component_, ends_;
    std::vector<uint8_t> ranks_;
    size_t recovered_ = 0;
    MatchMetrics metrics_;
};

}  // namespace enkf
