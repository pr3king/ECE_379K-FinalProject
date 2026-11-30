// run_tracker: run the tracker on a sequence, headless, and report accuracy
// and timing. This is what benchmarks call; the GUI runs the same loop with
// drawing added.
//
// Usage:
//   run_tracker <seq_dir> [options]
//   run_tracker --synthetic TRACKS [--data-seed N] [options]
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
//   --backend cpu|hybrid|hybrid-warp choose the filter backend (default cpu)
//   --threads T          OpenMP threads, 0 = all                (default 0)
//   --match-threads T    OpenMP threads for matching, 0 = inherit
//   --recovery-sort      sort eligible recovery pairs directly (components mode)
//   --early-radius       reject candidates outside both applicable radii first
//   --oracle             match by true identity (test mode)
//   --tile K             K x K copies of the sequence (load multiplier)
//   --frames F           only the first F frames (default 36 for synthetic)
//   --warmup N           initial frames excluded from timing (default 0)
//   --matcher global|components  CPU association strategy (default global)
// Output:
//   --csv FILE           append one result row (bench/ format)
//   --match-csv FILE     append one matcher comparison row with phase timings
//   --tracks-out FILE    every track every frame: frame,uid,status,x,y,meas
//   --meas-out FILE      the detector output: frame,x,y (for gui/preview_tracks.py)
//   --quiet              only print the summary line
//
// Example:
//   run_tracker data/syn_small --sigma 2 --threads 8
//   run_tracker data/syn_cv --model cv --filter kf --oracle

#include <enkf/engine.hpp>

#include "synthetic_sequence.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>

#if defined(ENKF_REPORT_TRACE)
#include <nvtx3/nvToolsExt.h>
#endif

namespace {

#if defined(ENKF_REPORT_TRACE)
class TraceFrame {
public:
    explicit TraceFrame(bool enabled) : enabled_(enabled) {
        if (enabled_) nvtxRangePushA("ENKF timed tracker frame");
    }
    ~TraceFrame() { if (enabled_) nvtxRangePop(); }
    TraceFrame(const TraceFrame&) = delete;
    TraceFrame& operator=(const TraceFrame&) = delete;

private:
    const bool enabled_;
};
#endif

struct Args {
    std::string seq_dir;
    enkf::DetectorConfig det;
    enkf::TrackerConfig trk;
    bool filter_sigma_set = false;
    bool oracle = false, quiet = false, fit_motion = false;
    std::string backend = "cpu";
    uint32_t tile = 1;
    uint32_t frames = 0, warmup = 0, synthetic_tracks = 0;
    uint64_t data_seed = 1;
    std::string csv, match_csv, tracks_out, meas_out;
};

[[noreturn]] void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s <seq_dir|--synthetic TRACKS> [--data-seed N]\n"
                 "       [--sigma S] [--dropout P] [--det-seed N] [--filter enkf|kf]\n"
                 "       [--model ct|cv] [--ensemble M] [--filter-sigma S] [--accel-std A]\n"
                 "       [--turn-noise W] [--init-vel-std V] [--gate G] [--recover-gate G]\n"
                 "       [--max-misses N] [--fit-motion] [--seed N] [--backend cpu|hybrid|hybrid-warp] [--threads T]\n"
                 "       [--oracle] [--tile K] [--frames F] [--warmup N] [--csv FILE] [--tracks-out FILE]\n"
                 "       [--matcher global|components] [--match-csv FILE]\n"
                 "       [--match-threads T] [--recovery-sort] [--early-radius]\n"
                 "       [--meas-out FILE] [--quiet]\n",
                 argv0);
    std::exit(2);
}

template <class Integer>
Integer unsigned_arg(const char* value, const char* name) {
    Integer result{};
    const char* end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument(std::string(name) + " requires a nonnegative integer");
    return result;
}

Args parse(int argc, char** argv) {
    if (argc < 2) usage(argv[0]);
    Args a;
    int first_option = 2;
    if (std::strcmp(argv[1], "--synthetic") == 0) {
        if (argc < 3) usage(argv[0]);
        a.synthetic_tracks = unsigned_arg<uint32_t>(argv[2], "--synthetic");
        if (!a.synthetic_tracks) throw std::invalid_argument("--synthetic requires at least one track");
        first_option = 3;
    } else {
        if (argv[1][0] == '-') usage(argv[0]);
        a.seq_dir = argv[1];
    }
    a.det.sigma = 2.0f;
    for (int i = first_option; i < argc; ++i) {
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
            if (a.backend != "cpu" && a.backend != "hybrid" && a.backend != "hybrid-warp") usage(argv[0]);
        }
        else if (k == "--threads") a.trk.threads = std::atoi(val());
        else if (k == "--match-threads") {
            const std::string count = val();
            size_t parsed = 0;
            a.trk.matcher_threads = std::stoi(count, &parsed);
            if (parsed != count.size() || a.trk.matcher_threads < 0)
                throw std::invalid_argument("--match-threads requires a nonnegative integer");
        }
        else if (k == "--recovery-sort") a.trk.matcher_tuning.recovery_sort = true;
        else if (k == "--early-radius") a.trk.matcher_tuning.early_radius = true;
        else if (k == "--matcher") {
            const std::string mode = val();
            if (mode == "global") a.trk.matcher = enkf::MatcherMode::Global;
            else if (mode == "components") a.trk.matcher = enkf::MatcherMode::Components;
            else usage(argv[0]);
        }
        else if (k == "--oracle") a.oracle = true;
        else if (k == "--tile") a.tile = static_cast<uint32_t>(std::atoi(val()));
        else if (k == "--frames") {
            const char* value = val();
            a.frames = std::strcmp(value, "-1") == 0 ? 0 : unsigned_arg<uint32_t>(value, "--frames");
        }
        else if (k == "--warmup") a.warmup = unsigned_arg<uint32_t>(val(), "--warmup");
        else if (k == "--data-seed") {
            if (!a.synthetic_tracks) throw std::invalid_argument("--data-seed requires --synthetic");
            a.data_seed = unsigned_arg<uint64_t>(val(), "--data-seed");
        }
        else if (k == "--csv") a.csv = val();
        else if (k == "--match-csv") a.match_csv = val();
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
    if (a.oracle && !a.match_csv.empty()) throw std::invalid_argument("--match-csv requires gated matching");
    if (a.trk.matcher_tuning.recovery_sort && a.trk.matcher != enkf::MatcherMode::Components)
        throw std::invalid_argument("--recovery-sort requires --matcher components");
    if (!a.match_csv.empty() && a.csv == a.match_csv)
        throw std::invalid_argument("--csv and --match-csv require separate files");
    if (a.backend == "hybrid-warp") a.trk.cuda_kernel = enkf::CudaKernel::Warp;
    if (a.synthetic_tracks)
        a.seq_dir = "synthetic-" + std::to_string(a.synthetic_tracks) + "-seed" + std::to_string(a.data_seed);
    return a;
}

std::string env_or(const char* name, const char* fallback) {
    const char* v = std::getenv(name);
    return v ? v : fallback;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a = parse(argc, argv);
#if !defined(ENKF_ENABLE_CUDA)
        if (a.backend != "cpu")
            throw std::invalid_argument("hybrid requires a build with -DENKF_ENABLE_CUDA=ON");
#endif
        enkf::Sequence seq = a.synthetic_tracks
            ? enkf::synthetic_sequence(a.trk.model, a.synthetic_tracks, a.frames ? a.frames : 36, a.data_seed)
            : enkf::load_sequence(a.seq_dir);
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
        const uint32_t T = a.frames ? std::min(a.frames, seq.num_frames) : seq.num_frames;
        if (a.warmup && a.warmup >= T)
            throw std::invalid_argument("--warmup must leave at least one timed frame");
        const uint32_t timed_frames = T - a.warmup;

#if defined(ENKF_ENABLE_CUDA)
        auto tracker = a.backend == "cpu" ? enkf::make_cpu_tracker(a.trk) : enkf::make_hybrid_tracker(a.trk);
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
        using Clock = std::chrono::steady_clock;
        double detector_ms = 0.0, first_frame_ms = 0.0;
        uint64_t measurements = 0, active_tracks = 0;
        enkf::MatchMetrics matching;
        for (uint32_t t = 0; t < T; ++t) {
            const auto det_start = Clock::now();
            det.run(seq, t, a.det, meas, truth);
            if (t >= a.warmup) {
                detector_ms += std::chrono::duration<double, std::milli>(Clock::now() - det_start).count();
                measurements += meas.size();
            }
            if (a.oracle) {
                labels.resize(meas.size());
                for (size_t j = 0; j < meas.size(); ++j) labels[j] = enkf::truth_of(seq, truth, j).true_id;
            }
            {
#if defined(ENKF_REPORT_TRACE)
                const TraceFrame trace(t >= a.warmup);
#endif
                if (a.oracle)
                    tracker->step_oracle(meas, labels);
                else
                    tracker->step(meas);
            }
            grader.score(seq, meas, truth, *tracker);

            const enkf::StageTimes& st = tracker->last_times();
            if (t == 0) first_frame_ms = st.total();
            if (t >= a.warmup) {
                sum.predict_ms += st.predict_ms;
                sum.match_ms += st.match_ms;
                sum.update_ms += st.update_ms;
                sum.manage_ms += st.manage_ms;
                sum.transfer_ms += st.transfer_ms;
                active_tracks += tracker->tracks().size();
                const auto& m = st.matching;
                matching.grid_ms += m.grid_ms;
                matching.search_ms += m.search_ms;
                matching.merge_ms += m.merge_ms;
                matching.partition_ms += m.partition_ms;
                matching.normal_partition_ms += m.normal_partition_ms;
                matching.recovery_partition_ms += m.recovery_partition_ms;
                matching.sort_ms += m.sort_ms;
                matching.assign_ms += m.assign_ms;
                matching.candidates += m.candidates;
                matching.normal_components += m.normal_components;
                matching.recovery_components += m.recovery_components;
                matching.eligible_recovery_pairs += m.eligible_recovery_pairs;
                matching.largest_normal_pairs = std::max(matching.largest_normal_pairs, m.largest_normal_pairs);
                matching.largest_recovery_pairs = std::max(matching.largest_recovery_pairs, m.largest_recovery_pairs);
            }

            if (tracks_out.is_open())
                for (const enkf::TrackView& v : tracker->tracks())
                    tracks_out << t << ',' << v.uid << ',' << static_cast<int>(v.status) << ','
                               << v.x << ',' << v.y << ',' << v.meas << '\n';
            if (meas_out.is_open())
                for (size_t j = 0; j < meas.size(); ++j)
                    meas_out << t << ',' << meas.x[j] << ',' << meas.y[j] << '\n';
        }

        const enkf::GradeSummary g = grader.summary();
        const double f = timed_frames ? static_cast<double>(timed_frames) : 1.0;
        const double total = sum.total() / f;
        const double frames_per_sec = total > 0 ? 1000.0 / total : 0.0;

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
            std::printf("    %u timed frames, %u warmup frames, first frame %.3f ms\n",
                        timed_frames, a.warmup, first_frame_ms);
            std::printf("    predict %.3f   match %.3f   update %.3f   manage %.3f   total %.3f\n",
                        sum.predict_ms / f, sum.match_ms / f, sum.update_ms / f, sum.manage_ms / f, total);
            if (a.backend != "cpu")
                std::printf("    host/device copies %.3f (included in the stages above)\n", sum.transfer_ms / f);
        } else {
            std::printf("%s %s threads=%d rmse=%.3f raw=%.3f switches=%zu coverage=%.3f new_tracks=%zu new_cells=%zu ms/frame=%.3f\n",
                        a.seq_dir.c_str(), tracker->name().c_str(), tracker->threads(), g.matched_rmse,
                        g.raw_rmse, g.id_switches, g.coverage, g.new_tracks, g.new_cells, total);
        }

        if (!a.csv.empty()) {
            const std::string legacy_header =
                "engine,filter,model,dataset,tracks,frames,ensemble_size,sigma,filter_sigma,"
                "dropout,threads,oracle,tile,predict_ms,match_ms,update_ms,manage_ms,"
                "transfer_ms,overhead_ms,total_ms_per_frame,rmse_px,matched_rmse_px,"
                "raw_rmse_px,id_switches,coverage,new_tracks,new_cells,git_commit,host";
            const std::string header = legacy_header +
                ",timed_frames,warmup_frames,first_frame_ms,detector_ms_per_frame,frames_per_sec,"
                "measurements_per_sec,active_tracks_per_frame,filter_seed,detector_seed";
            std::ifstream probe(a.csv);
            std::string existing_header;
            const bool fresh = !std::getline(probe, existing_header);
            if (!existing_header.empty() && existing_header.back() == '\r') existing_header.pop_back();
            probe.close();
            const bool legacy = !fresh && existing_header == legacy_header && a.warmup == 0;
            if (!fresh && !legacy && existing_header != header)
                throw std::runtime_error("CSV header differs from this run; use a new CSV file");
            std::ofstream out(a.csv, std::ios::app);
            if (!out) throw std::runtime_error("could not open CSV " + a.csv);
            if (fresh) out << header << '\n';
            out << std::setprecision(10) << a.backend << ',' << enkf::to_string(a.trk.filter) << ','
                << enkf::to_string(a.trk.model) << ',';
            if (legacy) out << a.seq_dir;
            else out << std::quoted(a.seq_dir, '"', '"');
            out << ',' << g.true_cells_per_frame << ',' << T << ','
                << (a.trk.filter == enkf::FilterKind::EnKF ? a.trk.ensemble_size : 0) << ','
                << a.det.sigma << ',' << a.trk.filter_sigma << ',' << a.det.dropout << ','
                << tracker->threads() << ',' << (a.oracle ? 1 : 0) << ',' << a.tile << ','
                << sum.predict_ms / f << ',' << sum.match_ms / f << ',' << sum.update_ms / f << ','
                << sum.manage_ms / f << ',' << sum.transfer_ms / f << ",0," << total << ',' << g.rmse << ',' << g.matched_rmse << ','
                << g.raw_rmse << ',' << g.id_switches << ',' << g.coverage << ',' << g.new_tracks << ','
                << g.new_cells << ','
                << env_or("ENKF_GIT_COMMIT", "") << ',' << env_or("HOSTNAME", env_or("COMPUTERNAME", "").c_str());
            if (!legacy)
                out << ',' << timed_frames << ',' << a.warmup << ',' << first_frame_ms << ',' << detector_ms / f
                    << ',' << frames_per_sec << ',' << measurements / f * frames_per_sec << ',' << active_tracks / f
                    << ',' << a.trk.seed << ',' << a.det.seed;
            out << '\n';
            out.flush();
            if (!out) throw std::runtime_error("could not write CSV " + a.csv);
        }
        if (!a.match_csv.empty()) {
            const std::string header =
                "backend,matcher,threads,filter,model,dataset,tracks,ensemble,timed_frames,warmup_frames,"
                "filter_seed,detector_seed,sigma,filter_sigma,dropout,gate,recover_gate,tile,"
                "total_ms,forecast_ms,match_ms,update_ms,manage_ms,transfer_ms,filter_ms,filter_finish_ms,"
                "first_frame_ms,detector_ms_per_frame,frames_per_sec,active_tracks_per_frame,active_track_frames_per_sec,"
                "grid_ms,search_ms,merge_ms,partition_ms,sort_ms,assign_ms,"
                "candidates_per_frame,normal_components_per_frame,recovery_components_per_frame,"
                "eligible_recovery_pairs_per_frame,largest_normal_pairs,largest_recovery_pairs,"
                "rmse_px,matched_rmse_px,raw_rmse_px,coverage,id_switches,new_tracks,new_cells,git_commit,host,"
                "matcher_threads,recovery_sort,early_radius,normal_partition_ms,recovery_partition_ms";
            std::ifstream probe(a.match_csv);
            std::string existing_header;
            const bool fresh = !std::getline(probe, existing_header);
            if (!existing_header.empty() && existing_header.back() == '\r') existing_header.pop_back();
            probe.close();
            if (!fresh && existing_header != header)
                throw std::runtime_error("matcher CSV header differs from this run; use a new CSV file");
            std::ofstream out(a.match_csv, std::ios::app);
            if (!out) throw std::runtime_error("could not open matcher CSV " + a.match_csv);
            if (fresh) out << header << '\n';
            const double filter_ms = (sum.predict_ms + sum.update_ms) / f;
            const double filter_finish_ms = (sum.predict_ms + sum.match_ms + sum.update_ms) / f;
            out << std::setprecision(10) << a.backend << ',' << enkf::to_string(a.trk.matcher) << ','
                << tracker->threads() << ',' << enkf::to_string(a.trk.filter) << ',' << enkf::to_string(a.trk.model) << ','
                << std::quoted(a.seq_dir, '"', '"') << ',' << g.true_cells_per_frame << ',' << a.trk.ensemble_size << ','
                << timed_frames << ',' << a.warmup << ',' << a.trk.seed << ',' << a.det.seed << ',' << a.det.sigma << ','
                << a.trk.filter_sigma << ',' << a.det.dropout << ',' << a.trk.gate << ',' << a.trk.recover_gate << ','
                << a.tile << ',' << total << ',' << sum.predict_ms / f << ',' << sum.match_ms / f << ','
                << sum.update_ms / f << ',' << sum.manage_ms / f << ',' << sum.transfer_ms / f << ','
                << filter_ms << ',' << filter_finish_ms << ',' << first_frame_ms << ',' << detector_ms / f << ','
                << frames_per_sec << ',' << active_tracks / f << ',' << active_tracks / f * frames_per_sec << ','
                << matching.grid_ms / f << ',' << matching.search_ms / f << ',' << matching.merge_ms / f << ','
                << matching.partition_ms / f << ',' << matching.sort_ms / f << ',' << matching.assign_ms / f << ','
                << matching.candidates / f << ',';
            if (a.trk.matcher == enkf::MatcherMode::Components) {
                out << matching.normal_components / f << ',';
                if (!a.trk.matcher_tuning.recovery_sort) out << matching.recovery_components / f;
                out << ',' << matching.eligible_recovery_pairs / f << ',' << matching.largest_normal_pairs << ',';
                if (!a.trk.matcher_tuning.recovery_sort) out << matching.largest_recovery_pairs;
                out << ',';
            } else {
                out << ",,,,,";
            }
            out << g.rmse << ',' << g.matched_rmse << ',' << g.raw_rmse << ',' << g.coverage << ','
                << g.id_switches << ',' << g.new_tracks << ',' << g.new_cells << ','
                << env_or("ENKF_GIT_COMMIT", "") << ',' << env_or("HOSTNAME", "") << ','
                << (a.trk.matcher_threads > 0 ? a.trk.matcher_threads : tracker->threads()) << ','
                << a.trk.matcher_tuning.recovery_sort << ',' << a.trk.matcher_tuning.early_radius << ','
                << matching.normal_partition_ms / f << ',' << matching.recovery_partition_ms / f << '\n';
            out.flush();
            if (!out) throw std::runtime_error("could not write matcher CSV " + a.match_csv);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
