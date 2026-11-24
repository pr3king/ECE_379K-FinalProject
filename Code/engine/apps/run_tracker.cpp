// run_tracker: run the tracker on a sequence, headless, and report accuracy
// and timing. This is what benchmarks call; the GUI runs the same loop with
// drawing added.
//
// Usage:
//   run_tracker <seq_dir> [options]
//
// Detector (what the tracker is given):
//   --sigma S            injected noise, px per axis            (default 2)
//   --dropout P          probability a detection is missed      (default 0)
//   --det-seed N         detector noise seed                    (default 0)
// Filter:
//   --filter enkf|kf     ensemble KF, or exact KF (cv only)     (default enkf)
//   --model ct|cv        motion model                           (default ct)
//   --ensemble M         ensemble size                          (default 64)
//   --filter-sigma S     noise the filter assumes (R)           (default = --sigma)
//   --accel-std A        velocity process noise (Q)             (default 0.05)
//   --turn-noise W       turn-rate process noise (Q, ct)        (default 0.005)
//   --init-vel-std V     velocity spread of new tracks          (default 3)
//   --gate G             Mahalanobis gate                       (default 9.21)
//   --recover-gate G     wider gate for lost confirmed tracks, 0 = off (default 30)
//   --max-misses N       misses before a confirmed track is deleted (default 5)
//   --fit-motion         estimate accel-std and init-vel-std from the sequence's
//                        annotated tracks (recommended for real cells, with --model cv)
//   --seed N             EnKF random seed                       (default 0)
// Execution:
//   --backend cpu|hybrid use CUDA for the hybrid tracker's filter (default cpu)
//   --threads T          OpenMP threads, 0 = all                (default 0)
//   --oracle             match by true identity (test mode)
//   --tile K             K x K copies of the sequence (load multiplier)
//   --frames F           only the first F frames
// Output:
//   --csv FILE           append one result row (bench/ format)
//   --tracks-out FILE    every track every frame: frame,uid,status,x,y,meas
//   --meas-out FILE      the detector output: frame,x,y (for gui/preview_tracks.py)
//   --quiet              only print the summary line
//
// Example:
//   run_tracker data/syn_small --sigma 2 --threads 8
//   run_tracker data/syn_cv --model cv --filter kf --oracle

#include <enkf/engine.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace {

struct Args {
    std::string seq_dir;
    enkf::DetectorConfig det;
    enkf::TrackerConfig trk;
    bool filter_sigma_set = false, init_pos_set = false;
    bool oracle = false, quiet = false, fit_motion = false;
    std::string backend = "cpu";
    uint32_t tile = 1;
    long frames = -1;
    std::string csv, tracks_out, meas_out;
};

[[noreturn]] void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s <seq_dir> [--sigma S] [--dropout P] [--det-seed N] [--filter enkf|kf]\n"
                 "       [--model ct|cv] [--ensemble M] [--filter-sigma S] [--accel-std A]\n"
                 "       [--turn-noise W] [--init-vel-std V] [--gate G] [--recover-gate G]\n"
                 "       [--max-misses N] [--fit-motion] [--seed N] [--backend cpu|hybrid] [--threads T]\n"
                 "       [--oracle] [--tile K] [--frames F] [--csv FILE] [--tracks-out FILE]\n"
                 "       [--meas-out FILE] [--quiet]\n",
                 argv0);
    std::exit(2);
}

Args parse(int argc, char** argv) {
    if (argc < 2 || argv[1][0] == '-') usage(argv[0]);
    Args a;
    a.seq_dir = argv[1];
    a.det.sigma = 2.0f;
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) usage(argv[0]);
            return argv[++i];
        };
        if (k == "--sigma") a.det.sigma = std::strtof(val(), nullptr);
        else if (k == "--dropout") a.det.dropout = std::strtof(val(), nullptr);
        else if (k == "--det-seed") a.det.seed = std::strtoull(val(), nullptr, 10);
        else if (k == "--filter") {
            const std::string v = val();
            if (v == "enkf") a.trk.filter = enkf::FilterKind::EnKF;
            else if (v == "kf") a.trk.filter = enkf::FilterKind::KF;
            else usage(argv[0]);
        } else if (k == "--model") {
            const std::string v = val();
            if (v == "ct") a.trk.model = enkf::MotionModel::CT;
            else if (v == "cv") a.trk.model = enkf::MotionModel::CV;
            else usage(argv[0]);
        } else if (k == "--ensemble") a.trk.ensemble_size = std::atoi(val());
        else if (k == "--filter-sigma") { a.trk.filter_sigma = std::strtof(val(), nullptr); a.filter_sigma_set = true; }
        else if (k == "--accel-std") a.trk.accel_std = std::strtof(val(), nullptr);
        else if (k == "--turn-noise") a.trk.turn_noise = std::strtof(val(), nullptr);
        else if (k == "--init-vel-std") a.trk.init_vel_std = std::strtof(val(), nullptr);
        else if (k == "--gate") a.trk.gate = std::strtof(val(), nullptr);
        else if (k == "--recover-gate") a.trk.recover_gate = std::strtof(val(), nullptr);
        else if (k == "--max-misses") a.trk.max_misses = std::atoi(val());
        else if (k == "--fit-motion") a.fit_motion = true;
        else if (k == "--seed") a.trk.seed = std::strtoull(val(), nullptr, 10);
        else if (k == "--backend") {
            a.backend = val();
            if (a.backend != "cpu" && a.backend != "hybrid") usage(argv[0]);
        }
        else if (k == "--threads") a.trk.threads = std::atoi(val());
        else if (k == "--oracle") a.oracle = true;
        else if (k == "--tile") a.tile = static_cast<uint32_t>(std::atoi(val()));
        else if (k == "--frames") a.frames = std::atol(val());
        else if (k == "--csv") a.csv = val();
        else if (k == "--tracks-out") a.tracks_out = val();
        else if (k == "--meas-out") a.meas_out = val();
        else if (k == "--quiet") a.quiet = true;
        else {
            std::fprintf(stderr, "unknown argument: %s\n", k.c_str());
            usage(argv[0]);
        }
    }
    // By default the filter assumes the true noise level (matched R).
    if (!a.filter_sigma_set) a.trk.filter_sigma = a.det.sigma > 0 ? a.det.sigma : 0.5f;
    a.trk.init_pos_std = a.trk.filter_sigma;
    return a;
}

std::string env_or(const char* name, const char* fallback) {
    const char* v = std::getenv(name);
    return v ? v : fallback;
}

}  // namespace

int main(int argc, char** argv) {
    Args a = parse(argc, argv);
    try {
#if !defined(ENKF_ENABLE_CUDA)
        if (a.backend == "hybrid")
            throw std::invalid_argument("hybrid requires a build with -DENKF_ENABLE_CUDA=ON");
#endif
        enkf::Sequence seq = enkf::load_sequence(a.seq_dir);
        if (a.fit_motion) {
            const enkf::MotionFit fit = enkf::fit_motion(seq);
            if (fit.ok()) {
                a.trk.accel_std = fit.accel_std;
                a.trk.init_vel_std = fit.init_vel_std;
            }
            if (!a.quiet)
                std::printf("fitted motion: accel-std %.3f, init-vel-std %.2f (median speed %.2f px/frame, %zu samples)\n",
                            fit.accel_std, fit.init_vel_std, fit.median_speed, fit.samples);
        }
        if (a.tile > 1) seq = enkf::tile_sequence(seq, a.tile, a.tile);
        const uint32_t T = (a.frames > 0 && static_cast<uint32_t>(a.frames) < seq.num_frames)
                               ? static_cast<uint32_t>(a.frames)
                               : seq.num_frames;

#if defined(ENKF_ENABLE_CUDA)
        auto tracker = a.backend == "hybrid" ? enkf::make_hybrid_tracker(a.trk) : enkf::make_cpu_tracker(a.trk);
#else
        auto tracker = enkf::make_cpu_tracker(a.trk);
#endif
        enkf::CpuDetector det;
        enkf::Measurements meas;
        enkf::MeasurementTruth truth;
        enkf::Grader grader;
        std::vector<int32_t> labels;

        std::ofstream tracks_out, meas_out;
        if (!a.tracks_out.empty()) {
            tracks_out.open(a.tracks_out);
            tracks_out << "frame,uid,status,x,y,meas\n";
        }
        if (!a.meas_out.empty()) {
            meas_out.open(a.meas_out);
            meas_out << "frame,x,y\n";
        }

        enkf::StageTimes sum;
        for (uint32_t t = 0; t < T; ++t) {
            det.run(seq, t, a.det, meas, truth);
            if (a.oracle) {
                labels.resize(meas.size());
                for (size_t j = 0; j < meas.size(); ++j) labels[j] = enkf::truth_of(seq, truth, j).true_id;
                tracker->step_oracle(meas, labels);
            } else {
                tracker->step(meas);
            }
            grader.score(seq, meas, truth, *tracker);

            const enkf::StageTimes& st = tracker->last_times();
            sum.predict_ms += st.predict_ms;
            sum.match_ms += st.match_ms;
            sum.update_ms += st.update_ms;
            sum.manage_ms += st.manage_ms;
            sum.transfer_ms += st.transfer_ms;

            if (tracks_out.is_open())
                for (const enkf::TrackView& v : tracker->tracks())
                    tracks_out << t << ',' << v.uid << ',' << static_cast<int>(v.status) << ','
                               << v.x << ',' << v.y << ',' << v.meas << '\n';
            if (meas_out.is_open())
                for (size_t j = 0; j < meas.size(); ++j)
                    meas_out << t << ',' << meas.x[j] << ',' << meas.y[j] << '\n';
        }

        const enkf::GradeSummary g = grader.summary();
        const double f = T ? static_cast<double>(T) : 1.0;
        const double total = sum.total() / f;

        if (!a.quiet) {
            std::printf("%s%s\n", a.seq_dir.c_str(),
                        a.tile > 1 ? (" (tiled " + std::to_string(a.tile) + "x" + std::to_string(a.tile) + ")").c_str() : "");
            std::printf("  tracker   %s, %d thread(s)%s\n", tracker->name().c_str(), tracker->threads(),
                        a.oracle ? ", ORACLE matching" : "");
            std::printf("  detector  sigma %.3g px, dropout %.3g; filter assumes sigma %.3g px\n",
                        a.det.sigma, a.det.dropout, a.trk.filter_sigma);
            std::printf("  frames    %u, true cells/frame %.1f, confirmed tracks/frame %.1f\n", T,
                        g.true_cells_per_frame, g.confirmed_per_frame);
            std::printf("\n  accuracy (Euclidean position error, px)\n");
            std::printf("    raw measurements     %.3f\n", g.raw_rmse);
            std::printf("    filter, matched      %.3f   (%.0f%% of raw)\n", g.matched_rmse,
                        g.raw_rmse > 0 ? 100.0 * g.matched_rmse / g.raw_rmse : 0.0);
            std::printf("    filter, all frames   %.3f   (includes coasting through misses)\n", g.rmse);
            std::printf("    ID switches          %zu\n", g.id_switches);
            std::printf("    coverage             %.1f%% of true cells followed\n", 100.0 * g.coverage);
            std::printf("    tracks started       %zu after frame 0, for %zu cells that appeared\n", g.new_tracks,
                        g.new_cells);
            std::printf("\n  time per frame (ms; tracker only, excludes detector and grading)\n");
            std::printf("    predict %.3f   match %.3f   update %.3f   manage %.3f   total %.3f\n",
                        sum.predict_ms / f, sum.match_ms / f, sum.update_ms / f, sum.manage_ms / f, total);
            if (a.backend == "hybrid")
                std::printf("    host/device copies %.3f (included in the stages above)\n", sum.transfer_ms / f);
        } else {
            std::printf("%s %s threads=%d rmse=%.3f raw=%.3f switches=%zu coverage=%.3f new_tracks=%zu new_cells=%zu ms/frame=%.3f\n",
                        a.seq_dir.c_str(), tracker->name().c_str(), tracker->threads(), g.matched_rmse,
                        g.raw_rmse, g.id_switches, g.coverage, g.new_tracks, g.new_cells, total);
        }

        if (!a.csv.empty()) {
            std::ifstream probe(a.csv);
            const bool fresh = !probe.good() || probe.peek() == std::ifstream::traits_type::eof();
            probe.close();
            std::ofstream out(a.csv, std::ios::app);
            if (!out) throw std::runtime_error("could not open CSV " + a.csv);
            if (fresh)
                out << "engine,filter,model,dataset,tracks,frames,ensemble_size,sigma,filter_sigma,"
                       "dropout,threads,oracle,tile,predict_ms,match_ms,update_ms,manage_ms,"
                       "transfer_ms,overhead_ms,total_ms_per_frame,rmse_px,matched_rmse_px,"
                       "raw_rmse_px,id_switches,coverage,new_tracks,new_cells,git_commit,host\n";
            out << a.backend << ',' << enkf::to_string(a.trk.filter) << ',' << enkf::to_string(a.trk.model) << ','
                << a.seq_dir << ',' << g.true_cells_per_frame << ',' << T << ','
                << (a.trk.filter == enkf::FilterKind::EnKF ? a.trk.ensemble_size : 0) << ','
                << a.det.sigma << ',' << a.trk.filter_sigma << ',' << a.det.dropout << ','
                << tracker->threads() << ',' << (a.oracle ? 1 : 0) << ',' << a.tile << ','
                << sum.predict_ms / f << ',' << sum.match_ms / f << ',' << sum.update_ms / f << ','
                << sum.manage_ms / f << ',' << sum.transfer_ms / f << ",0," << total << ',' << g.rmse << ',' << g.matched_rmse << ','
                << g.raw_rmse << ',' << g.id_switches << ',' << g.coverage << ',' << g.new_tracks << ','
                << g.new_cells << ','
                << env_or("ENKF_GIT_COMMIT", "") << ',' << env_or("HOSTNAME", env_or("COMPUTERNAME", "").c_str())
                << '\n';
            out.flush();
            if (!out) throw std::runtime_error("could not write CSV " + a.csv);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
