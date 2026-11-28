// test_demo.cpp: tests for the GUI's logic (demo.hpp), without a window.
//
// Build and run (from the repository root, one line):
//   g++ -std=c++17 -O2 -fopenmp -I enkf_data/cpp/include -I engine/include -I gui/include
//       gui/tests/test_demo.cpp -o test_demo
//   ./test_demo

#include <enkf/gui/demo.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <set>

static int g_failed = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

// Cells drifting on a grid inside a 300x200 image (ids 1..n, sorted per frame).
static enkf::Sequence make_sequence(int n, int frames) {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    enkf::Sequence s;
    s.width = 300;
    s.height = 200;
    s.num_frames = frames;
    std::vector<float> x(n), y(n), vx(n), vy(n);
    for (int i = 0; i < n; ++i) {
        x[i] = 30.f + 40.f * (i % 7);
        y[i] = 30.f + 40.f * (i / 7);
        vx[i] = 0.8f * U(rng);
        vy[i] = 0.8f * U(rng);
    }
    s.offsets.push_back(0);
    for (int t = 0; t < frames; ++t) {
        for (int i = 0; i < n; ++i) {
            s.x.push_back(x[i] + vx[i] * t);
            s.y.push_back(y[i] + vy[i] * t);
            s.true_id.push_back(i + 1);
        }
        s.offsets.push_back(s.x.size());
    }
    for (int i = 0; i < n; ++i) s.tracks.push_back({i + 1, 0, frames - 1, 0});
    return s;
}

static std::vector<std::pair<uint32_t, float>> snapshot(const enkf::gui::Demo& d) {
    std::vector<std::pair<uint32_t, float>> out;
    for (const auto& v : d.tracker().tracks()) out.push_back({v.uid, v.x + 1000.f * v.y});
    return out;
}

int main() {
    enkf::gui::DemoSettings s;
    s.det.sigma = 1.0f;
    s.trk.filter_sigma = 1.0f;
    s.trk.model = enkf::MotionModel::CV;
    s.trk.threads = 1;

    std::printf("Playback\n");
    {
        enkf::gui::Demo d;
        d.open_sequence(make_sequence(28, 30), {}, s);
        check(d.frame() == -1 && d.is_open(), "opens with nothing processed yet");
        for (int i = 0; i < 10; ++i) d.step();
        check(d.frame() == 9, "10 steps -> frame 9");
        check(d.stats().confirmed > 20 && d.stats().true_cells == 28,
              "most of the 28 cells have confirmed tracks after 10 frames");
        bool short_trails = true;
        for (const auto& kv : d.trails()) short_trails = short_trails && kv.second.pts.size() <= 20;
        check(!d.trails().empty() && short_trails, "trails exist and never exceed the trail length");
        for (int i = 0; i < 20; ++i) d.step();
        check(d.at_end(), "reaches the last frame");
        d.step();
        check(d.frame() == 0 && d.stats().grade.frames == 1, "stepping past the end loops to frame 0 with a fresh start");
    }

    std::printf("Trail options\n");
    {
        enkf::gui::Demo d;  // default: trails disappear after trail_len frames
        d.open_sequence(make_sequence(28, 40), {}, s);
        for (int i = 0; i < 35; ++i) d.step();
        size_t longest = 0;
        for (const auto& kv : d.trails()) longest = std::max(longest, kv.second.pts.size());
        check(!d.persist_trails() && longest == 20, "by default trails keep only the last 20 frames");
        d.set_trail_len(8);
        d.step();
        longest = 0;
        for (const auto& kv : d.trails()) longest = std::max(longest, kv.second.pts.size());
        check(longest == 8, "the trail length setting still works (8 frames)");

        d.set_persist_trails(true);  // switching on mid-run fills in the history
        longest = 0;
        for (const auto& kv : d.trails()) longest = std::max(longest, kv.second.pts.size());
        check(d.frame() == 35 && longest == 36, "turning on 'keep trails' mid-run backfills each whole path");
        for (int i = 0; i < 3; ++i) d.step();
        longest = 0;
        for (const auto& kv : d.trails()) longest = std::max(longest, kv.second.pts.size());
        check(longest == 39, "and paths keep growing instead of disappearing");

        d.set_persist_trails(false);
        d.step();
        longest = 0;
        for (const auto& kv : d.trails()) longest = std::max(longest, kv.second.pts.size());
        check(longest == 8, "turning it off goes back to the trail length");

        // A cell that disappears: with 'keep trails' its path stays, marked ended.
        enkf::Sequence seq = make_sequence(28, 40), cut;
        cut.width = seq.width; cut.height = seq.height; cut.num_frames = seq.num_frames;
        cut.offsets.push_back(0);
        for (uint32_t t = 0; t < seq.num_frames; ++t) {
            const enkf::FrameView f = seq.frame(t);
            for (size_t i = 0; i < f.count; ++i) {
                if (f.true_id[i] == 1 && t > 15) continue;  // cell 1 vanishes after frame 15
                cut.x.push_back(f.x[i]); cut.y.push_back(f.y[i]); cut.true_id.push_back(f.true_id[i]);
            }
            cut.offsets.push_back(cut.x.size());
        }
        cut.tracks = seq.tracks;
        cut.tracks[0].end = 15;
        enkf::gui::Demo e;
        e.set_persist_trails(true);
        e.open_sequence(cut, {}, s);
        for (int i = 0; i < 35; ++i) e.step();
        size_t ended_long = 0;
        for (const auto& kv : e.trails())
            if (!kv.second.active_at(e.frame()) && kv.second.pts.size() >= 15) ++ended_long;
        check(ended_long >= 1, "a cell that vanished at frame 15 keeps its trail, marked as ended");
    }

    std::printf("Seeking\n");
    {
        enkf::gui::Demo a, b;
        a.open_sequence(make_sequence(28, 30), {}, s);
        b.open_sequence(make_sequence(28, 30), {}, s);
        for (int i = 0; i <= 17; ++i) a.step();
        b.step();
        b.seek(17);
        check(a.frame() == 17 && b.frame() == 17 && snapshot(a) == snapshot(b),
              "seek(17) lands on exactly the tracks a normal playthrough has");
        size_t pa = 0, pb = 0;
        for (const auto& kv : a.trails()) pa += kv.second.pts.size();
        for (const auto& kv : b.trails()) pb += kv.second.pts.size();
        check(pa == pb, "and the same trails");
    }

    std::printf("Backend selection\n");
    {
        using enkf::gui::ApplyResult;
        using enkf::gui::Backend;
        enkf::gui::Demo d;
        d.open_sequence(make_sequence(28, 30), {}, s);
        d.seek(11);
        const auto before = snapshot(d);
        check(d.settings().backend == Backend::CPU && d.tracker().name().find("cpu-") == 0,
              "the demo starts with the CPU tracker");

        auto gpu = d.settings();
        gpu.backend = Backend::HybridWarp;
        auto invalid = gpu;
        invalid.trk.ensemble_size = 129;
        bool rejected = false;
        try {
            d.apply(invalid);
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected && d.settings().backend == Backend::CPU && d.frame() == 11 && snapshot(d) == before,
              "a rejected backend switch preserves the CPU tracker and displayed frame");

        if (enkf::gui::Demo::cuda_available()) {
            check(d.apply(gpu) == ApplyResult::Rebuilt && d.frame() == 11 &&
                  d.tracker().name().find("hybrid-") == 0 && d.stats().grade.frames == 12,
                  "the hybrid tracker replays to the displayed frame");
            d.step();
            check(d.frame() == 12 && d.stats().confirmed > 20, "hybrid playback continues after the switch");
            d.seek(11);
            check(d.apply(s) == ApplyResult::Rebuilt && d.frame() == 11 && snapshot(d) == before,
                  "switching back restores the deterministic CPU replay");
        } else {
            std::printf("  [SKIP] CUDA backend replay requires a usable CUDA device\n");
        }
    }

    std::printf("Settings\n");
    {
        enkf::gui::Demo d;
        d.open_sequence(make_sequence(28, 30), {}, s);
        for (int i = 0; i < 12; ++i) d.step();
        const auto before = snapshot(d);

        enkf::gui::DemoSettings t = d.settings();
        check(d.apply(t) == enkf::gui::ApplyResult::None, "unchanged settings do nothing");
        t.det.sigma = 2.0f;
        t.trk.filter_sigma = 2.0f;
        t.trk.accel_std = 0.2f;
        check(d.apply(t) == enkf::gui::ApplyResult::Live && snapshot(d) == before && d.frame() == 11,
              "noise and R/Q changes apply live: same frame, tracks kept");

        t.trk.threads = 2;
        check(d.apply(t) == enkf::gui::ApplyResult::Live, "thread count applies live");

        t.trk.ensemble_size = 32;
        check(d.apply(t) == enkf::gui::ApplyResult::Rebuilt && d.frame() == 11 && d.stats().confirmed > 20,
              "ensemble size rebuilds the tracker and returns to the same frame");

        t.trk.filter = enkf::FilterKind::KF;
        t.trk.model = enkf::MotionModel::CT;
        d.apply(t);
        check(d.settings().trk.model == enkf::MotionModel::CV,
              "choosing the exact KF forces the CV model");
        std::vector<float> mx, my;
        check(!d.members(d.tracker().tracks().front().uid, mx, my), "the KF has no ensemble to show");
    }

    std::printf("Real-cell settings\n");
    {
        enkf::gui::Demo d;
        d.open_sequence(make_sequence(28, 30), {}, s);
        const enkf::MotionFit& f = d.motion_fit();
        check(f.ok(), "motion noise is fitted when a sequence opens");
        enkf::gui::DemoSettings t = d.settings();
        t.trk.model = enkf::MotionModel::CT;
        const enkf::gui::DemoSettings r = d.real_cell_settings(t);
        check(r.trk.model == enkf::MotionModel::CV && r.trk.accel_std == f.accel_std &&
                  r.trk.init_vel_std == f.init_vel_std,
              "real-cell settings = CV model + fitted accel std and velocity spread");
        check(!d.real_data(), "an in-memory sequence isn't flagged as real data");
        t = d.settings();
        t.trk.recover_gate = 0.f;
        t.trk.max_misses = 2;
        check(d.apply(t) == enkf::gui::ApplyResult::Live, "recovery gate and max misses apply live");
    }

    std::printf("Live thread changes don't change results\n");
    {
        enkf::gui::Demo a, b;
        a.open_sequence(make_sequence(28, 30), {}, s);
        b.open_sequence(make_sequence(28, 30), {}, s);
        for (int i = 0; i < 25; ++i) {
            if (i == 10) {
                enkf::gui::DemoSettings t = b.settings();
                t.trk.threads = 3;
                b.apply(t);
            }
            a.step();
            b.step();
        }
        check(snapshot(a) == snapshot(b), "switching 1 -> 3 threads mid-run gives identical tracks");
    }

    std::printf("Load multiplier\n");
    {
        enkf::gui::Demo d;
        d.open_sequence(make_sequence(28, 30), {}, s);
        for (int i = 0; i < 5; ++i) d.step();
        enkf::gui::DemoSettings t = d.settings();
        t.tile = 3;
        check(d.apply(t) == enkf::gui::ApplyResult::Rebuilt, "changing the multiplier rebuilds");
        check(d.stats().dets_total == 28u * 9u && d.view_width() == 300 && d.view_height() == 200,
              "3x3 tiles: 9x the cells processed, view still shows the original area");
        check(d.stats().true_cells == 28, "in-view counts cover the first tile only");
        bool trails_in_view = true;
        for (const auto& kv : d.trails())
            for (const auto& p : kv.second.pts) trails_in_view = trails_in_view && d.in_view(p.x, p.y, 51.f);
        check(trails_in_view, "trails are only kept for the displayed tile");
    }

    std::printf("Picking and ensembles\n");
    {
        enkf::gui::Demo d;
        d.open_sequence(make_sequence(28, 30), {}, s);
        for (int i = 0; i < 8; ++i) d.step();
        const auto& v = d.tracker().tracks();
        uint32_t uid = 0;
        float x = 0, y = 0;
        for (const auto& tv : v)
            if (tv.status == enkf::TrackStatus::Confirmed) { uid = tv.uid; x = tv.x; y = tv.y; break; }
        check(uid != 0 && d.pick(x + 1.f, y - 1.f, 10.f) == uid, "clicking next to a track selects it");
        check(d.pick(-500.f, -500.f, 10.f) == 0, "clicking empty space selects nothing");
        std::vector<float> xs, ys;
        check(d.members(uid, xs, ys) && xs.size() == static_cast<size_t>(d.settings().trk.ensemble_size),
              "the selected track's ensemble members are available");
    }

    std::printf("Video frames and colors\n");
    {
        const std::string path = "test_frames.bin";
        {
            std::ofstream f(path, std::ios::binary);
            const uint32_t hdr[5] = {1, 3, 4, 2, 0};
            f.write("ENKI", 4);
            f.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
            for (int i = 0; i < 3 * 4 * 2; ++i) f.put(static_cast<char>(i));
        }
        enkf::gui::FrameStack fs;
        std::string err;
        const bool ok = fs.load(path, &err);
        check(ok && fs.count() == 3 && fs.width() == 4 && fs.height() == 2 && fs.frame(2)[0] == 16 &&
                  fs.frame(3) == nullptr,
              "frames.bin round trip");
        std::remove(path.c_str());
        check(!fs.load("does_not_exist.bin", &err) && !err.empty(), "missing frames.bin is reported, not fatal");

        std::set<uint32_t> colors;
        for (uint32_t u = 1; u <= 12; ++u) {
            const enkf::gui::RGB8 c = enkf::gui::uid_color(u);
            colors.insert((c.r << 16) | (c.g << 8) | c.b);
        }
        check(colors.size() == 12, "consecutive track ids get distinct colors");
    }

    std::printf("\n%s\n", g_failed ? "SOME CHECKS FAILED" : "all demo checks passed");
    return g_failed ? 1 : 0;
}
