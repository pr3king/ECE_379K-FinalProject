// test_tracker.cpp: tests for the CPU tracker. No data files needed.
//
// Build and run (from the repository root):
//   g++ -std=c++17 -O2 -fopenmp -I enkf_data/cpp/include -I engine/include
//       engine/tests/test_tracker.cpp -o test_tracker      (one line)
//   ./test_tracker
//
// What it checks:
//   1. EnKF -> exact KF: on linear data with oracle matching, the EnKF mean
//      approaches the KF's as the ensemble grows (the core correctness test)
//   2. the filter beats the raw measurements (CV and CT models)
//   3. the grid matcher gives exactly the same result as brute force
//   4. results are bit-identical for 1 and 3 threads
//   5. tracks coast through dropped detections
//   6. track life cycle: confirmation after 3 hits, deletion after misses
//   7. well-separated cells are tracked with no ID switches

#include <enkf/engine.hpp>

#include <cmath>
#include <cstdio>
#include <map>
#include <random>

static int g_failed = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}
static std::string fmt(const char* f, double a, double b = 0, double c = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}

// ---------------------------------------------------------------------------
// In-memory synthetic sequences (no exits: the image is large enough)
// ---------------------------------------------------------------------------
struct Cell {
    double x, y, vx, vy, om;
};

static enkf::Sequence simulate(int n_cells, int frames, bool ct, double spacing, double accel,
                               double turn_noise, unsigned seed, int end_frame_for_cell1 = -1) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const int side = static_cast<int>(std::ceil(std::sqrt(n_cells)));
    const double W = side * spacing + 2000;  // margin so cells never leave
    std::vector<Cell> cells(n_cells);
    for (int i = 0; i < n_cells; ++i) {
        const double sp = 2.0, h = 6.283185307179586 * U(rng);
        cells[i] = {1000 + (i % side + 0.5) * spacing, 1000 + (i / side + 0.5) * spacing,
                    sp * std::cos(h), sp * std::sin(h), ct ? 0.05 * N01(rng) : 0.0};
    }
    enkf::Sequence s;
    s.width = s.height = static_cast<uint32_t>(W);
    s.num_frames = frames;
    s.offsets.push_back(0);
    for (int t = 0; t < frames; ++t) {
        for (int i = 0; i < n_cells; ++i) {
            if (i == 0 && end_frame_for_cell1 >= 0 && t > end_frame_for_cell1) continue;
            s.x.push_back(static_cast<float>(cells[i].x));
            s.y.push_back(static_cast<float>(cells[i].y));
            s.true_id.push_back(i + 1);
        }
        s.offsets.push_back(s.x.size());
        for (Cell& c : cells) {  // same equations as generate_synthetic.py
            const double co = std::cos(c.om), si = std::sin(c.om);
            const double vx = co * c.vx - si * c.vy, vy = si * c.vx + co * c.vy;
            c.x += vx;
            c.y += vy;
            c.vx = vx + accel * N01(rng);
            c.vy = vy + accel * N01(rng);
            if (ct) c.om += turn_noise * N01(rng);
        }
    }
    for (int i = 0; i < n_cells; ++i)
        s.tracks.push_back({i + 1, 0, (i == 0 && end_frame_for_cell1 >= 0) ? end_frame_for_cell1 : frames - 1, 0});
    return s;
}

struct RunResult {
    enkf::GradeSummary grade;
    std::vector<std::vector<enkf::TrackView>> history;
};

static RunResult run(const enkf::Sequence& seq, const enkf::TrackerConfig& tc,
                     const enkf::DetectorConfig& dc, bool oracle) {
    auto tracker = enkf::make_cpu_tracker(tc);
    enkf::CpuDetector det;
    enkf::Measurements meas;
    enkf::MeasurementTruth truth;
    enkf::Grader grader;
    RunResult r;
    std::vector<int32_t> labels;
    for (uint32_t t = 0; t < seq.num_frames; ++t) {
        det.run(seq, t, dc, meas, truth);
        if (oracle) {
            labels.resize(meas.size());
            for (size_t j = 0; j < meas.size(); ++j) labels[j] = enkf::truth_of(seq, truth, j).true_id;
            tracker->step_oracle(meas, labels);
        } else {
            tracker->step(meas);
        }
        grader.score(seq, meas, truth, *tracker);
        r.history.push_back(tracker->tracks());
    }
    r.grade = grader.summary();
    return r;
}

static bool same_history(const RunResult& a, const RunResult& b) {
    if (a.history.size() != b.history.size()) return false;
    for (size_t t = 0; t < a.history.size(); ++t) {
        const auto& x = a.history[t];
        const auto& y = b.history[t];
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); ++i)
            if (x[i].uid != y[i].uid || x[i].x != y[i].x || x[i].y != y[i].y || x[i].meas != y[i].meas ||
                x[i].status != y[i].status)
                return false;
    }
    return true;
}

int main() {
    enkf::DetectorConfig dc;
    dc.sigma = 2.0f;
    dc.seed = 3;

    // -----------------------------------------------------------------------
    std::printf("1. EnKF converges to the exact Kalman filter (linear model, oracle matching)\n");
    {
        const enkf::Sequence seq = simulate(200, 40, false, 40, 0.05, 0, 11);
        enkf::TrackerConfig tc;
        tc.model = enkf::MotionModel::CV;
        tc.filter_sigma = tc.init_pos_std = 2.0f;
        tc.filter = enkf::FilterKind::KF;
        const RunResult kf = run(seq, tc, dc, true);
        tc.filter = enkf::FilterKind::EnKF;
        double prev = 1e9, first = 0, last = 0;
        bool decreasing = true;
        for (int M : {8, 32, 128, 512}) {
            tc.ensemble_size = M;
            const RunResult en = run(seq, tc, dc, true);
            double sum = 0;
            size_t cnt = 0;
            for (size_t t = 5; t < kf.history.size(); ++t) {  // after the start-up transient
                std::map<uint32_t, const enkf::TrackView*> byuid;
                for (const auto& v : kf.history[t]) byuid[v.uid] = &v;
                for (const auto& v : en.history[t]) {
                    auto it = byuid.find(v.uid);
                    if (it == byuid.end()) continue;
                    sum += std::hypot(v.x - it->second->x, v.y - it->second->y);
                    ++cnt;
                }
            }
            const double d = cnt ? sum / cnt : 1e9;
            std::printf("     M = %3d: mean |EnKF - KF| = %.4f px\n", M, d);
            decreasing = decreasing && d < prev;
            prev = d;
            if (M == 8) first = d;
            last = d;
        }
        check(decreasing, "difference shrinks as the ensemble grows");
        check(last < first / 4.0, fmt("M=512 is %.1fx closer than M=8 (theory ~8x for 1/sqrt(M))", first / last));
        check(last < 0.1, fmt("M=512 mean is within %.3f px of the exact KF", last));
    }

    // -----------------------------------------------------------------------
    std::printf("2. The filter reduces measurement noise\n");
    {
        const enkf::Sequence cv = simulate(200, 60, false, 40, 0.05, 0, 21);
        enkf::TrackerConfig tc;
        tc.model = enkf::MotionModel::CV;
        tc.filter_sigma = tc.init_pos_std = 2.0f;
        const auto g = run(cv, tc, dc, true).grade;
        check(g.matched_rmse < 0.7 * g.raw_rmse,
              fmt("CV EnKF, oracle: %.3f px vs raw %.3f px", g.matched_rmse, g.raw_rmse));

        const enkf::Sequence ct = simulate(200, 60, true, 40, 0.05, 0.005, 22);
        tc.model = enkf::MotionModel::CT;
        const auto g2 = run(ct, tc, dc, true).grade;
        check(g2.matched_rmse < 0.75 * g2.raw_rmse,
              fmt("CT EnKF, oracle: %.3f px vs raw %.3f px", g2.matched_rmse, g2.raw_rmse));
        const auto g3 = run(ct, tc, dc, false).grade;
        check(g3.matched_rmse < 0.75 * g3.raw_rmse,
              fmt("CT EnKF, real matching: %.3f px vs raw %.3f px", g3.matched_rmse, g3.raw_rmse));
    }

    // -----------------------------------------------------------------------
    std::printf("3. Grid matcher equals brute force\n");
    {
        std::mt19937 rng(5);
        std::uniform_real_distribution<float> U(0.f, 300.f), Ur(2.f, 25.f), Uc(0.5f, 6.f);
        bool all_same = true, components_same = true, tuned_same = true;
        size_t total_matches = 0;
        enkf::GatedMatcher gm;
        const float rgate = 30.f;
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<enkf::MatchTrack> tr(400);
            for (uint32_t i = 0; i < tr.size(); ++i) {
                const float var = Uc(rng) * Uc(rng);
                const float gate = 9.21f;
                tr[i] = {i, U(rng), U(rng), 1.f / var, 0.f, 1.f / var,
                         std::min(std::sqrt(gate * var), Ur(rng) + 30.f), (i % 5) == 0,
                         std::min(std::sqrt(rgate * var), 60.f)};
            }
            std::vector<float> mx(450), my(450);
            for (size_t j = 0; j < mx.size(); ++j) { mx[j] = U(rng); my[j] = U(rng); }
            std::vector<int32_t> tm, mt;
            gm.run(tr, mx.data(), my.data(), mx.size(), 9.21f, 3, tm, mt, rgate);
            // brute force, with the same two passes
            struct P { float c; uint32_t t, m; uint8_t tent, rec; };
            std::vector<P> ps;
            for (uint32_t i = 0; i < tr.size(); ++i)
                for (uint32_t j = 0; j < mx.size(); ++j) {
                    const float dx = mx[j] - tr[i].px, dy = my[j] - tr[i].py;
                    const float e2 = dx * dx + dy * dy;
                    const float d2 = dx * (tr[i].ia * dx + tr[i].ib * dy) + dy * (tr[i].ib * dx + tr[i].ic * dy);
                    if (e2 <= tr[i].radius * tr[i].radius && d2 < 9.21f)
                        ps.push_back({d2, i, j, static_cast<uint8_t>(tr[i].tentative), 0});
                    else if (!tr[i].tentative && tr[i].recover_radius > tr[i].radius &&
                             e2 <= tr[i].recover_radius * tr[i].recover_radius && d2 < rgate)
                        ps.push_back({d2, i, j, 0, 1});
                }
            std::sort(ps.begin(), ps.end(), [](const P& a, const P& b) {
                if (a.rec != b.rec) return a.rec < b.rec;
                if (a.tent != b.tent) return a.tent < b.tent;
                if (a.c != b.c) return a.c < b.c;
                if (a.t != b.t) return a.t < b.t;
                return a.m < b.m;
            });
            std::vector<int32_t> btm(tr.size(), -1), bmt(mx.size(), -1);
            for (const P& p : ps)
                if (btm[p.t] < 0 && bmt[p.m] < 0) { btm[p.t] = p.m; bmt[p.m] = p.t; ++total_matches; }
            all_same = all_same && tm == btm && mt == bmt;
            const size_t recovered = gm.last_recovered();
            gm.run(tr, mx.data(), my.data(), mx.size(), 9.21f, 3, tm, mt, rgate, enkf::MatcherMode::Components);
            components_same = components_same && tm == btm && mt == bmt && gm.last_recovered() == recovered;
            const auto work = gm.last_metrics();
            for (const enkf::MatcherTuning tuning : {enkf::MatcherTuning{true, false},
                                                    enkf::MatcherTuning{false, true},
                                                    enkf::MatcherTuning{true, true}}) {
                gm.run(tr, mx.data(), my.data(), mx.size(), 9.21f, 2, tm, mt, rgate,
                       enkf::MatcherMode::Components, tuning);
                tuned_same = tuned_same && tm == btm && mt == bmt && gm.last_recovered() == recovered &&
                             gm.last_metrics().candidates == work.candidates &&
                             gm.last_metrics().eligible_recovery_pairs == work.eligible_recovery_pairs;
            }
        }
        check(all_same, fmt("identical assignments, including the recovery pass, on 20 random scenes (%.0f matches)", total_matches));
        check(components_same, "component matching agrees with brute force on 20 random scenes");
        check(tuned_same, "matcher tuning preserves assignments and candidate counts on 20 random scenes");
    }
    {
        constexpr size_t groups = 1100;  // enough independent groups for parallel assignment
        std::vector<enkf::MatchTrack> tracks;
        std::vector<float> x, y(groups * 3, 0.f);
        for (size_t i = 0; i < groups; ++i) {
            const float base = 100.f * i;
            const auto slot = static_cast<uint32_t>(tracks.size());
            tracks.push_back({slot, base, 0, 1, 0, 1, 3, false, 3});
            tracks.push_back({slot + 1, base, 0, 1, 0, 1, 3, true, 0});
            tracks.push_back({slot + 2, base + 12, 0, 0.04f, 0, 0.04f, 0.25f, false, 20});
            x.insert(x.end(), {base + 1, base - 1, base + 15});
        }
        enkf::GatedMatcher gm;
        std::vector<int32_t> baseline_tracks, baseline_meas, matched_tracks, matched_meas;
        gm.run(tracks, x.data(), y.data(), x.size(), 9.21f, 4, baseline_tracks, baseline_meas, 30.f);
        gm.run(tracks, x.data(), y.data(), x.size(), 9.21f, 4, matched_tracks, matched_meas,
               30.f, enkf::MatcherMode::Components);
        const auto metrics = gm.last_metrics();
        bool exact = matched_tracks == baseline_tracks && matched_meas == baseline_meas;
        for (size_t i = 0; i < matched_tracks.size(); ++i)
            exact = exact && matched_tracks[i] == static_cast<int32_t>(i);
        check(exact && gm.last_recovered() == groups && metrics.normal_components == groups &&
              metrics.recovery_components == groups && metrics.largest_normal_pairs == 4 &&
              metrics.largest_recovery_pairs == 1 && metrics.eligible_recovery_pairs == groups,
              "parallel components preserve ties, priorities and recovery across independent groups");
        gm.run(tracks, x.data(), y.data(), x.size(), 9.21f, 4, matched_tracks, matched_meas,
               30.f, enkf::MatcherMode::Components, {true, true});
        check(matched_tracks == baseline_tracks && matched_meas == baseline_meas &&
              gm.last_recovered() == groups && gm.last_metrics().eligible_recovery_pairs == groups,
              "direct recovery and early radius preserve the parallel tie and recovery fixture");
        gm.run(tracks, nullptr, nullptr, 0, 9.21f, 4, matched_tracks, matched_meas,
               30.f, enkf::MatcherMode::Components);
        check(gm.last_candidate_count() == 0 && gm.last_metrics().normal_components == 0 &&
              gm.last_recovered() == 0 && matched_meas.empty(), "empty frames clear matcher metrics");
    }

    // -----------------------------------------------------------------------
    std::printf("4. Same results for any thread count\n");
    {
        const enkf::Sequence seq = simulate(500, 30, true, 20, 0.05, 0.005, 31);
        enkf::TrackerConfig tc;
        tc.threads = 1;
        const RunResult a = run(seq, tc, dc, false);
        tc.threads = 3;
        const RunResult b = run(seq, tc, dc, false);
        check(same_history(a, b), "1 thread and 3 threads give bit-identical tracks every frame");
        tc.filter = enkf::FilterKind::KF;
        tc.model = enkf::MotionModel::CV;
        tc.threads = 1;
        const RunResult c = run(seq, tc, dc, false);
        tc.threads = 3;
        const RunResult d = run(seq, tc, dc, false);
        check(same_history(c, d), "same for the exact KF");
    }

    // -----------------------------------------------------------------------
    std::printf("5. Coasting through dropped detections\n");
    {
        const enkf::Sequence seq = simulate(100, 60, true, 60, 0.05, 0.005, 41);
        enkf::TrackerConfig tc;
        enkf::DetectorConfig d2 = dc;
        d2.dropout = 0.3f;
        tc.max_misses = 4;
        const auto g = run(seq, tc, d2, false).grade;
        check(g.coverage > 0.85, fmt("30%% dropout: %.1f%% of cells still followed", 100 * g.coverage));
        check(g.rmse < g.raw_rmse, fmt("error including coasting frames %.3f px < raw %.3f px", g.rmse, g.raw_rmse));
    }

    // -----------------------------------------------------------------------
    std::printf("6. Track life cycle\n");
    {
        const enkf::Sequence seq = simulate(25, 20, false, 80, 0.02, 0, 51, /*cell 1 ends at*/ 8);
        enkf::TrackerConfig tc;
        tc.model = enkf::MotionModel::CV;
        const RunResult r = run(seq, tc, dc, false);
        auto confirmed = [&](size_t t) {
            size_t c = 0;
            for (const auto& v : r.history[t]) c += v.status == enkf::TrackStatus::Confirmed;
            return c;
        };
        check(confirmed(0) == 0 && confirmed(1) == 0 && confirmed(2) == 25,
              "tracks are tentative for 2 frames and confirmed on the 3rd hit");
        // Cell 1 is last seen at frame 8; its track should coast max_misses frames, then go.
        auto has_track_near = [&](size_t t, float x, float y) {
            for (const auto& v : r.history[t])
                if (std::hypot(v.x - x, v.y - y) < 15) return true;
            return false;
        };
        const enkf::FrameView f8 = seq.frame(8);
        const float x8 = f8.x[0], y8 = f8.y[0];
        check(has_track_near(9, x8, y8) && r.history[9].size() == 25,
              "after the cell vanishes, its track coasts (frame 9: 25 tracks)");
        check(r.history[8 + tc.max_misses + 1].size() == 24,
              "and is deleted after max_misses + 1 missed frames (24 tracks)");
    }

    // -----------------------------------------------------------------------
    std::printf("7. Well-separated cells: no identity mistakes\n");
    {
        // 200 px apart, 40 frames at ~2 px/frame: no two cells can come closer
        // than ~40 px, so every switch would be a tracker bug. (With closer
        // cells, switches do happen, at genuine close encounters of a few px.)
        const enkf::Sequence seq = simulate(144, 40, true, 200, 0.05, 0.005, 61);
        enkf::TrackerConfig tc;
        const auto g = run(seq, tc, dc, false).grade;
        check(g.id_switches == 0, fmt("ID switches: %.0f", g.id_switches));
        // Frames 0-1 have no confirmed tracks by design (confirm_hits = 3): 2/40 = 5%.
        check(g.coverage > 0.94, fmt("coverage %.1f%% (max 95%%: 2 of 40 frames are pre-confirmation)", 100 * g.coverage));
    }

    // -----------------------------------------------------------------------
    std::printf("8. Recovery pass: a cell that moves unexpectedly keeps its track\n");
    {
        // Erratic motion (random velocity changes), no cells leaving, no
        // divisions: every new track after frame 0 means a track was lost.
        enkf::Sequence seq = simulate(150, 60, false, 60, 0.2, 0, 71);
        enkf::TrackerConfig tc;
        tc.model = enkf::MotionModel::CV;
        tc.accel_std = 0.05f;  // deliberately too small: predictions drift
        auto new_tracks = [&](float rgate) {
            tc.recover_gate = rgate;
            const RunResult r = run(seq, tc, dc, false);
            uint32_t maxuid = 0;
            size_t born = 0;
            for (size_t t = 0; t < r.history.size(); ++t)
                for (const auto& v : r.history[t])
                    if (v.uid > maxuid) { maxuid = v.uid; if (t > 0) ++born; }
            return born;
        };
        const size_t without = new_tracks(0.f), with = new_tracks(30.f);
        check(with * 10 < without, fmt("Q 4x too small: %.0f lost tracks without recovery, %.0f with", without, with));

        // Much wilder motion: recovery alone isn't enough, but fitting Q fixes the cause.
        seq = simulate(150, 60, false, 60, 0.5, 0, 72);
        const size_t wild = new_tracks(30.f);
        const enkf::MotionFit f = enkf::fit_motion(seq);
        tc.accel_std = f.accel_std;
        tc.init_vel_std = f.init_vel_std;
        const size_t fitted = new_tracks(30.f);
        check(fitted * 5 < wild, fmt("Q 10x too small: %.0f lost tracks; with Q fitted to the data: %.0f", wild, fitted));
    }

    // -----------------------------------------------------------------------
    std::printf("9. Fitting the motion noise to a dataset\n");
    {
        for (double accel : {0.2, 0.8}) {
            const enkf::Sequence seq = simulate(300, 60, false, 60, accel, 0, 81);
            const enkf::MotionFit f = enkf::fit_motion(seq);
            check(f.ok() && std::fabs(f.accel_std - accel) < 0.1 * accel,
                  fmt("true accel_std %.2f -> estimated %.3f", accel, f.accel_std));
        }
    }

    std::printf("\n%s\n", g_failed ? "SOME CHECKS FAILED" : "all tracker checks passed");
    return g_failed ? 1 : 0;
}
