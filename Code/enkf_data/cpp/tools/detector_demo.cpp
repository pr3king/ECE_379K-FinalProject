// detector_demo: run the fake detector on a sequence and show what the
// tracker would receive, next to the hidden truth it came from.
//
// Usage:
//   detector_demo <seq_dir> [--sigma S] [--dropout P] [--seed N] [--frame T] [--csv out.csv]
//
//   --sigma S     measurement noise std, px (default 2)
//   --dropout P   probability each detection is missed (default 0)
//   --seed N      noise realization (default 0)
//   --frame T     frame to print (default 0)
//   --csv FILE    write every frame's measurements: frame,x,y,true_id
//                 (true_id is for plotting/grading only; plot_seq.py --meas
//                 draws the points unlabeled, the way the tracker sees them)
//
// Build without CMake:
//   g++ -std=c++17 -O2 -I cpp/include cpp/tools/detector_demo.cpp -o detector_demo

#include <enkf/detector.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <seq_dir> [--sigma S] [--dropout P] [--seed N] [--frame T] "
                     "[--csv out.csv]\n",
                     argv[0]);
        return 2;
    }
    enkf::DetectorConfig cfg;
    cfg.sigma = 2.0f;
    uint32_t show = 0;
    std::string csv;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--sigma" && has) cfg.sigma = std::strtof(argv[++i], nullptr);
        else if (a == "--dropout" && has) cfg.dropout = std::strtof(argv[++i], nullptr);
        else if (a == "--seed" && has) cfg.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--frame" && has) show = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--csv" && has) csv = argv[++i];
        else {
            std::fprintf(stderr, "unknown or incomplete argument: %s\n", a.c_str());
            return 2;
        }
    }

    try {
        const enkf::Sequence seq = enkf::load_sequence(argv[1]);
        if (show >= seq.num_frames) throw std::out_of_range("--frame is past the last frame");

        FILE* out = nullptr;
        if (!csv.empty()) {
            out = std::fopen(csv.c_str(), "w");
            if (!out) throw std::runtime_error("cannot write " + csv);
            std::fprintf(out, "frame,x,y,true_id\n");
        }

        enkf::CpuDetector det;
        enkf::Measurements meas;
        enkf::MeasurementTruth truth;
        double sq = 0;
        size_t n_meas = 0, n_true = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t t = 0; t < seq.num_frames; ++t) {
            det.run(seq, t, cfg, meas, truth);
            n_true += seq.frame(t).count;
            n_meas += meas.size();
            for (size_t j = 0; j < meas.size(); ++j) {
                const enkf::TruthPoint tp = enkf::truth_of(seq, truth, j);
                const double dx = meas.x[j] - tp.x, dy = meas.y[j] - tp.y;
                sq += dx * dx + dy * dy;
                if (out) std::fprintf(out, "%u,%.4f,%.4f,%d\n", t, meas.x[j], meas.y[j], tp.true_id);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (out) std::fclose(out);

        std::printf("%s: sigma %.3g px, dropout %.3g, seed %llu\n", argv[1], cfg.sigma, cfg.dropout,
                    static_cast<unsigned long long>(cfg.seed));
        std::printf("  %zu of %zu true detections kept (%.2f%% dropped)\n", n_meas, n_true,
                    n_true ? 100.0 * (1.0 - static_cast<double>(n_meas) / n_true) : 0.0);
        std::printf("  measured noise per axis: %.4f px (should be ~sigma)\n",
                    n_meas ? std::sqrt(sq / (2.0 * n_meas)) : 0.0);
        std::printf("  detector time: %.3f ms/frame (1 thread; not part of tracker timing)\n",
                    std::chrono::duration<double, std::milli>(t1 - t0).count() / seq.num_frames);
        if (out) std::printf("  wrote %s\n", csv.c_str());

        det.run(seq, show, cfg, meas, truth);
        std::printf("\n  frame %u, first measurements in the order the tracker receives them:\n", show);
        std::printf("    %-4s %-22s | %s\n", "j", "tracker sees (x, y)", "hidden truth: id (x, y)");
        for (size_t j = 0; j < meas.size() && j < 8; ++j) {
            const enkf::TruthPoint tp = enkf::truth_of(seq, truth, j);
            std::printf("    %-4zu (%8.2f, %8.2f)   | %6d (%8.2f, %8.2f)\n", j, meas.x[j], meas.y[j],
                        tp.true_id, tp.x, tp.y);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
