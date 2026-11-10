// test_detector.cpp: CPU tests for detector.hpp. No data files needed.
//
// Build and run:
//   g++ -std=c++17 -O2 -ffp-contract=off -I cpp/include cpp/tests/test_detector.cpp -o test_detector
//   ./test_detector
//
// Checks that:
//   * Philox4x32-10 matches the published Random123 known-answer vectors
//   * the same config gives identical output, a different seed doesn't
//   * sigma = 0 reproduces the truth exactly and the truth link is right
//   * noise has mean 0, std sigma, and independent x and y
//   * dropout removes the right fraction, and raising it only removes more
//   * the order is shuffled, and doesn't change with sigma
//   * tiled copies get independent noise

#include <enkf/detector.hpp>

#include <cmath>
#include <cstdio>
#include <numeric>
#include <set>

static int g_failed = 0;

static void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failed;
}

// A small in-memory sequence: cells on a grid drifting right, ids 1..n.
static enkf::Sequence make_sequence(uint32_t n_cells, uint32_t frames) {
    enkf::Sequence s;
    s.width = 2000;
    s.height = 2000;
    s.num_frames = frames;
    s.offsets.push_back(0);
    for (uint32_t t = 0; t < frames; ++t) {
        for (uint32_t i = 0; i < n_cells; ++i) {
            s.x.push_back(50.0f + 20.0f * static_cast<float>(i % 80) + 0.5f * static_cast<float>(t));
            s.y.push_back(50.0f + 20.0f * static_cast<float>(i / 80));
            s.true_id.push_back(static_cast<int32_t>(i + 1));
        }
        s.offsets.push_back(s.x.size());
    }
    for (uint32_t i = 0; i < n_cells; ++i)
        s.tracks.push_back({static_cast<int32_t>(i + 1), 0, static_cast<int32_t>(frames - 1), 0});
    return s;
}

static bool same(const enkf::Measurements& a, const enkf::MeasurementTruth& at,
                 const enkf::Measurements& b, const enkf::MeasurementTruth& bt) {
    return a.x == b.x && a.y == b.y && at.local == bt.local;
}

int main() {
    std::printf("Philox4x32-10\n");
    {
        // Known-answer vectors from Random123's kat_vectors (philox4x32, 10 rounds).
        const enkf::Philox4 z = enkf::philox4x32_10({{0u, 0u, 0u, 0u}}, 0u, 0u);
        check(z.v[0] == 0x6627e8d5u && z.v[1] == 0xe169c58du && z.v[2] == 0xbc57ac4cu &&
                  z.v[3] == 0x9b00dbd8u,
              "zero counter/key matches 6627e8d5 e169c58d bc57ac4c 9b00dbd8");
        const enkf::Philox4 f = enkf::philox4x32_10(
            {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}}, 0xffffffffu, 0xffffffffu);
        check(f.v[0] == 0x408f276du && f.v[1] == 0x41c83b0eu && f.v[2] == 0xa20bc7c6u &&
                  f.v[3] == 0x6d5451fdu,
              "all-ones counter/key matches 408f276d 41c83b0e a20bc7c6 6d5451fd");
        const enkf::Philox4 p = enkf::philox4x32_10(
            {{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}}, 0xa4093822u, 0x299f31d0u);
        check(p.v[0] == 0xd16cfe09u && p.v[1] == 0x94fdccebu && p.v[2] == 0x5001e420u &&
                  p.v[3] == 0x24126ea1u,
              "pi-digits counter/key matches d16cfe09 94fdcceb 5001e420 24126ea1");
    }

    const uint32_t N = 4000, T = 50;
    const enkf::Sequence seq = make_sequence(N, T);
    enkf::CpuDetector det;
    enkf::Measurements m1, m2;
    enkf::MeasurementTruth t1, t2;

    std::printf("Determinism\n");
    {
        enkf::DetectorConfig cfg;
        cfg.sigma = 2.0f;
        cfg.dropout = 0.1f;
        cfg.seed = 123;
        det.run(seq, 7, cfg, m1, t1);
        enkf::CpuDetector other;  // fresh object, no shared state
        other.run(seq, 7, cfg, m2, t2);
        check(same(m1, t1, m2, t2), "same seed and frame give identical measurements");
        cfg.seed = 124;
        det.run(seq, 7, cfg, m2, t2);
        check(!same(m1, t1, m2, t2), "a different seed gives different measurements");
        cfg.seed = 123;
        det.run(seq, 8, cfg, m2, t2);
        check(m1.x != m2.x, "a different frame gives different noise");
    }

    std::printf("Truth link\n");
    {
        enkf::DetectorConfig cfg;
        cfg.sigma = 0.0f;
        det.run(seq, 3, cfg, m1, t1);
        const enkf::FrameView f = seq.frame(3);
        bool exact = m1.size() == N;
        std::vector<char> seen(N, 0);
        for (size_t j = 0; j < m1.size() && exact; ++j) {
            const uint32_t i = t1.local[j];
            exact = i < N && !seen[i] && m1.x[j] == f.x[i] && m1.y[j] == f.y[i];
            seen[i] = 1;
        }
        check(exact, "sigma = 0: every detection kept once, positions equal the truth exactly");
        const enkf::TruthPoint tp = enkf::truth_of(seq, t1, 0);
        check(tp.true_id == f.true_id[t1.local[0]] && tp.x == m1.x[0],
              "truth_of() returns the true cell behind a measurement");
    }

    std::printf("Noise statistics\n");
    {
        enkf::DetectorConfig cfg;
        cfg.sigma = 1.5f;
        cfg.seed = 9;
        double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        size_t n = 0, beyond3 = 0;
        for (uint32_t t = 0; t < T; ++t) {
            det.run(seq, t, cfg, m1, t1);
            const enkf::FrameView f = seq.frame(t);
            for (size_t j = 0; j < m1.size(); ++j) {
                const double dx = static_cast<double>(m1.x[j]) - f.x[t1.local[j]];
                const double dy = static_cast<double>(m1.y[j]) - f.y[t1.local[j]];
                sx += dx; sy += dy; sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
                if (std::hypot(dx, dy) > 3.0 * cfg.sigma) ++beyond3;
                ++n;
            }
        }
        const double mx = sx / n, my = sy / n;
        const double vx = sxx / n - mx * mx, vy = syy / n - my * my;
        const double corr = (sxy / n - mx * my) / std::sqrt(vx * vy);
        const double se = cfg.sigma / std::sqrt(static_cast<double>(n));
        char buf[200];
        std::snprintf(buf, sizeof buf, "mean noise (%+.4f, %+.4f) px is ~0 (n = %zu)", mx, my, n);
        check(std::fabs(mx) < 5 * se && std::fabs(my) < 5 * se, buf);
        std::snprintf(buf, sizeof buf, "noise std (%.4f, %.4f) px is within 1%% of sigma = %.2f",
                      std::sqrt(vx), std::sqrt(vy), cfg.sigma);
        check(std::fabs(std::sqrt(vx) / cfg.sigma - 1) < 0.01 &&
                  std::fabs(std::sqrt(vy) / cfg.sigma - 1) < 0.01, buf);
        std::snprintf(buf, sizeof buf, "x and y noise uncorrelated (r = %+.4f)", corr);
        check(std::fabs(corr) < 0.01, buf);
        // For a 2D Gaussian, P(r > 3 sigma) = exp(-4.5) = 1.11%.
        const double frac = static_cast<double>(beyond3) / n;
        std::snprintf(buf, sizeof buf, "%.3f%% of points beyond 3 sigma radius (expect 1.11%%)", 100 * frac);
        check(std::fabs(frac - 0.0111) < 0.0015, buf);
    }

    std::printf("Dropout\n");
    {
        enkf::DetectorConfig cfg;
        cfg.seed = 5;
        size_t kept = 0;
        cfg.dropout = 0.2f;
        for (uint32_t t = 0; t < T; ++t) {
            det.run(seq, t, cfg, m1, t1);
            kept += m1.size();
        }
        const double rate = 1.0 - static_cast<double>(kept) / (static_cast<double>(N) * T);
        char buf[160];
        std::snprintf(buf, sizeof buf, "dropout 0.2 drops %.4f of detections", rate);
        check(std::fabs(rate - 0.2) < 0.005, buf);

        cfg.dropout = 0.1f;
        det.run(seq, 11, cfg, m1, t1);
        cfg.dropout = 0.3f;
        det.run(seq, 11, cfg, m2, t2);
        const std::set<uint32_t> low(t1.local.begin(), t1.local.end());
        bool subset = true;
        for (uint32_t i : t2.local) subset = subset && low.count(i);
        check(subset && m2.size() < m1.size(),
              "raising dropout 0.1 -> 0.3 only removes points (kept set is a subset)");

        cfg.dropout = 0.0f;
        det.run(seq, 11, cfg, m1, t1);
        check(m1.size() == N, "dropout 0 keeps everything");
        cfg.dropout = 1.0f;
        det.run(seq, 11, cfg, m1, t1);
        check(m1.size() == 0, "dropout 1 drops everything");
    }

    std::printf("Shuffling\n");
    {
        enkf::DetectorConfig cfg;
        cfg.seed = 77;
        cfg.sigma = 0.5f;
        det.run(seq, 20, cfg, m1, t1);
        size_t fixed = 0, ascending = 0;
        for (size_t j = 0; j < t1.local.size(); ++j) {
            if (t1.local[j] == j) ++fixed;
            if (j > 0 && t1.local[j] > t1.local[j - 1]) ++ascending;
        }
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "order is random: %zu of %u points in their original slot, %.3f of "
                      "neighbours ascending (expect ~0.5)",
                      fixed, N, static_cast<double>(ascending) / (N - 1));
        check(fixed < 10 && std::fabs(static_cast<double>(ascending) / (N - 1) - 0.5) < 0.05, buf);

        det.run(seq, 21, cfg, m2, t2);
        size_t same_slot = 0;
        for (size_t j = 0; j < N; ++j)
            if (t1.local[j] == t2.local[j]) ++same_slot;
        std::snprintf(buf, sizeof buf,
                      "consecutive frames use different orders (%zu shared slots)", same_slot);
        check(same_slot < 10, buf);

        cfg.sigma = 3.0f;
        det.run(seq, 20, cfg, m2, t2);
        check(t1.local == t2.local, "changing sigma doesn't change the order");

        cfg.shuffle = false;
        det.run(seq, 20, cfg, m2, t2);
        bool sorted = true;
        for (size_t j = 0; j < t2.local.size(); ++j) sorted = sorted && t2.local[j] == j;
        check(sorted, "shuffle = false keeps the original order (debug mode)");
    }

    std::printf("Tiling\n");
    {
        const enkf::Sequence tiled = enkf::tile_sequence(make_sequence(100, 3), 2, 1);
        enkf::DetectorConfig cfg;
        cfg.sigma = 1.0f;
        cfg.shuffle = false;
        det.run(tiled, 1, cfg, m1, t1);
        const enkf::FrameView f = tiled.frame(1);
        bool independent = false;
        for (size_t j = 0; j < 100; ++j) {
            const float d0 = m1.x[j] - f.x[j];
            const float d1 = m1.x[j + 100] - f.x[j + 100];
            if (std::fabs(d0 - d1) > 1e-3f) independent = true;
        }
        check(independent, "tiled copies of the same cell get different noise");
    }

    std::printf("\n%s\n", g_failed ? "SOME CHECKS FAILED" : "all detector checks passed");
    return g_failed ? 1 : 0;
}
