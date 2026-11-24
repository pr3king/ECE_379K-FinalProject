#include <enkf/engine/cuda_filter.hpp>
#include <enkf/engine/tracker.hpp>

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>

namespace {

using Clock = std::chrono::steady_clock;
using enkf::FilterPoint;
using enkf::PosStats;

struct Args {
    std::string backend = "cpu", csv;
    int tracks = 10000, frames = 50, warmup = 5, repeats = 1;
    bool verify = false;
    enkf::TrackerConfig config;
};

void usage(std::ostream& out) {
    out << "usage: bench_filter [--backend cpu|cuda|cuda-warp] [--threads N] [--model ct|cv]\n"
           "       [--tracks N] [--ensemble N] [--frames N] [--warmup N]\n"
           "       [--seed N] [--repeats N] [--verify] [--csv FILE]\n"
           "Frame 0 initializes the filter; --frames counts timed frames after --warmup.\n"
           "Defaults: cpu, 1 thread, ct, 10000 tracks, 64 members, 50 timed frames,\n"
           "          5 warmup frames, seed 0, 1 repeat.\n";
}

template <class Integer>
Integer parse_number(std::string_view value, std::string_view flag) {
    Integer result{};
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value.empty() || value.front() == '-')
        throw std::invalid_argument(std::string(flag) + " requires a nonnegative integer");
    return result;
}

Args parse(int argc, char** argv) {
    Args a;
    a.config.threads = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--verify") {
            a.verify = true;
            continue;
        }
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + std::string(flag));
        const std::string_view value = argv[++i];
        if (flag == "--backend") {
            if (value != "cpu" && value != "cuda" && value != "cuda-warp")
                throw std::invalid_argument("--backend must be cpu, cuda or cuda-warp");
            a.backend = value;
        } else if (flag == "--model") {
            if (value != "cv" && value != "ct")
                throw std::invalid_argument("--model must be ct or cv");
            a.config.model = value == "ct" ? enkf::MotionModel::CT : enkf::MotionModel::CV;
        } else if (flag == "--tracks") a.tracks = parse_number<int>(value, flag);
        else if (flag == "--frames") a.frames = parse_number<int>(value, flag);
        else if (flag == "--warmup") a.warmup = parse_number<int>(value, flag);
        else if (flag == "--repeats") a.repeats = parse_number<int>(value, flag);
        else if (flag == "--threads") a.config.threads = parse_number<int>(value, flag);
        else if (flag == "--ensemble") a.config.ensemble_size = parse_number<int>(value, flag);
        else if (flag == "--seed") a.config.seed = parse_number<uint64_t>(value, flag);
        else if (flag == "--csv") {
            if (value.empty()) throw std::invalid_argument("--csv requires a filename");
            a.csv = value;
        } else throw std::invalid_argument("unknown flag " + std::string(flag));
    }
    if (a.tracks < 1 || a.frames < 1 || a.repeats < 1 || a.config.threads < 1 ||
        a.config.ensemble_size < 2)
        throw std::invalid_argument("tracks, frames, repeats and threads must be positive; ensemble must be >= 2");
    if (a.frames >= std::numeric_limits<int>::max() - a.warmup)
        throw std::invalid_argument("too many frames");
    if (a.backend != "cpu" && a.config.threads != 1)
        throw std::invalid_argument("--threads controls the CPU backend");
    if (a.backend == "cuda-warp") {
        a.config.cuda_kernel = enkf::CudaKernel::Warp;
        if (a.config.ensemble_size > 128)
            throw std::invalid_argument("cuda-warp supports ensembles up to 128 members");
    }
#if !defined(ENKF_ENABLE_CUDA)
    if (a.backend != "cpu")
        throw std::invalid_argument("CUDA requires a build with -DENKF_ENABLE_CUDA=ON");
#endif
#if !defined(_OPENMP)
    if (a.config.threads > 1) throw std::invalid_argument("multiple threads require OpenMP");
#endif
    return a;
}

struct Workload {
    std::vector<FilterPoint> observations;
    std::vector<FilterPoint> final_truth;
};

// Each index is one moving cell with an independent measurement per frame.
// Use the same motion as the filter, with separate RNG streams for the data.
template <class Model>
Workload generate(const Args& a) {
    const size_t tracks = a.tracks;
    const uint32_t frames = 1 + a.warmup + a.frames;
    Workload work;
    if (tracks > work.observations.max_size() / frames)
        throw std::length_error("synthetic workload is too large");
    work.observations.resize(tracks * frames);
    work.final_truth.resize(tracks);
    const auto row = static_cast<uint32_t>(std::ceil(std::sqrt(tracks)));
    const enkf::MotionParams motion{a.config.accel_std, a.config.turn_noise, a.config.turn_persistence};
    for (uint32_t i = 0; i < tracks; ++i) {
        const uint32_t uid = i + 1;
        const auto initial = enkf::normals4(
            enkf::philox_track(a.config.seed, 0, 0, enkf::kStreamBenchInitial, uid));
        float state[Model::N] = {24.f * (i % row) + initial.v[0], 24.f * (i / row) + initial.v[1],
                                 1.5f * initial.v[2], 1.5f * initial.v[3]};
        if constexpr (Model::N == 5) {
            const auto turn = enkf::normals4(
                enkf::philox_track(a.config.seed, 0, 1, enkf::kStreamBenchInitial, uid));
            state[4] = 0.05f * turn.v[0];
        }
        for (uint32_t frame = 0; frame < frames; ++frame) {
            if (frame) {
                const auto process = enkf::normals4(
                    enkf::philox_track(a.config.seed, frame, 0, enkf::kStreamBenchMotion, uid));
                enkf::propagate<Model>(state, process, motion);
            }
            const auto noise = enkf::normals4(
                enkf::philox_track(a.config.seed, frame, 0, enkf::kStreamBenchMeasurement, uid));
            work.observations[frame * tracks + i] = {
                state[0] + a.config.filter_sigma * noise.v[0],
                state[1] + a.config.filter_sigma * noise.v[1]};
        }
        work.final_truth[i] = {state[0], state[1]};
    }
    return work;
}

struct Result {
    enkf::FilterRunTimes times;
    std::vector<FilterPoint> means;
    std::vector<PosStats> predictions;
    int threads = 0;
};

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

template <class Model>
Result run_cpu(const Args& a, const Workload& work, int threads) {
    enkf::EnkfPolicy<Model> filter(a.config);
    filter.resize(a.tracks);
    Result result;
    result.means.resize(a.tracks);
    result.predictions.resize(a.tracks);
    result.threads = 1;

#if defined(_OPENMP)
#pragma omp parallel num_threads(threads)
    {
#pragma omp single
        result.threads = omp_get_num_threads();
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < a.tracks; ++i) {
            const FilterPoint& z = work.observations[i];
            filter.init(i, z.x, z.y, 0, i + 1);
        }
#if defined(_OPENMP)
    }
#else
    (void)threads;
#endif

    const auto process = [&](uint32_t frame) {
        const FilterPoint* input = work.observations.data() + static_cast<size_t>(frame) * a.tracks;
        const auto start = Clock::now();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int i = 0; i < a.tracks; ++i) {
            result.predictions[i] = filter.predict(i, frame, i + 1);
        }
        const auto forecast_end = Clock::now();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int i = 0; i < a.tracks; ++i) {
            result.means[i] = filter.update(i, input[i].x, input[i].y, frame, i + 1);
        }
        const auto end = Clock::now();
        return enkf::FilterRunTimes{ms(start, forecast_end), ms(forecast_end, end), 0};
    };
    for (int frame = 1; frame <= a.warmup; ++frame) process(frame);

    const auto start = Clock::now();
    for (int frame = a.warmup + 1; frame <= a.warmup + a.frames; ++frame) {
        const auto phase = process(frame);
        result.times.predict_ms += phase.predict_ms;
        result.times.update_ms += phase.update_ms;
    }
    result.times.wall_ms = ms(start, Clock::now());
    return result;
}

double distance_squared(const FilterPoint& a, const FilterPoint& b) {
    const double dx = static_cast<double>(a.x) - b.x, dy = static_cast<double>(a.y) - b.y;
    return dx * dx + dy * dy;
}

struct Summary {
    double raw_rmse = 0, filtered_rmse = 0, forecast_rmse = 0, covariance_trace_mean = 0;
    double max_cpu_diff = 0;
};

Summary summarize(const Workload& work, const Result& result, const Result* reference) {
    Summary summary;
    const size_t n = work.final_truth.size();
    for (size_t i = 0; i < n; ++i) {
        const FilterPoint truth = work.final_truth[i], estimated = result.means[i];
        const PosStats ps = result.predictions[i];
        if (!std::isfinite(estimated.x) || !std::isfinite(estimated.y) ||
            !std::isfinite(ps.mx) || !std::isfinite(ps.my) || !std::isfinite(ps.cxx) ||
            !std::isfinite(ps.cxy) || !std::isfinite(ps.cyy))
            throw std::runtime_error("non-finite filter result at track " + std::to_string(i + 1));
        summary.raw_rmse += distance_squared(truth, work.observations[work.observations.size() - n + i]);
        summary.filtered_rmse += distance_squared(truth, estimated);
        summary.forecast_rmse += distance_squared(truth, {ps.mx, ps.my});
        summary.covariance_trace_mean += static_cast<double>(ps.cxx) + ps.cyy;
        if (reference) {
            const double diff = distance_squared(estimated, reference->means[i]);
            if (!std::isfinite(diff)) throw std::runtime_error("non-finite CPU reference coordinate");
            summary.max_cpu_diff = std::max(summary.max_cpu_diff, diff);
        }
    }
    summary.raw_rmse = std::sqrt(summary.raw_rmse / n);
    summary.filtered_rmse = std::sqrt(summary.filtered_rmse / n);
    summary.forecast_rmse = std::sqrt(summary.forecast_rmse / n);
    summary.covariance_trace_mean /= n;
    summary.max_cpu_diff = std::sqrt(summary.max_cpu_diff);
    constexpr double tolerance_px = 0.05;
    if (reference && summary.max_cpu_diff > tolerance_px)
        throw std::runtime_error("final position differs from CPU by up to " +
                                 std::to_string(summary.max_cpu_diff) + " px (tolerance 0.05 px)");
    return summary;
}

const char* env(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "";
}

template <class Model>
int run(const Args& a) {
#if defined(_OPENMP)
    omp_set_dynamic(0);
#endif
    const Workload work = generate<Model>(a);
    Result reference;
    if (a.verify) reference = run_cpu<Model>(a, work, 1);

    std::ofstream csv;
    if (!a.csv.empty()) {
        std::ifstream probe(a.csv);
        const bool fresh = probe.peek() == std::ifstream::traits_type::eof();
        probe.close();
        csv.open(a.csv, std::ios::app);
        if (!csv) throw std::runtime_error("could not open CSV " + a.csv);
        if (fresh)
            csv << "backend,threads,model,tracks,ensemble,frames,warmup,seed,repeat,"
                   "predict_ms,update_ms,wall_ms_per_frame,track_updates_per_sec,"
                   "raw_rmse_px,filtered_rmse_px,forecast_rmse_px,covariance_trace_mean,"
                   "max_cpu_diff_px,git_commit,host\n";
    }

    for (int repeat = 0; repeat < a.repeats; ++repeat) {
        Result result;
#if defined(ENKF_ENABLE_CUDA)
        if (a.backend != "cpu")
            result.times = enkf::run_resident_cuda_filter(a.config, a.tracks, work.observations,
                                                          a.warmup, result.means, result.predictions);
        else
#endif
            result = run_cpu<Model>(a, work, a.config.threads);
        const Summary summary = summarize(work, result, a.verify ? &reference : nullptr);
        const double predict_ms = result.times.predict_ms / a.frames;
        const double update_ms = result.times.update_ms / a.frames;
        const double wall_ms = result.times.wall_ms / a.frames;
        const double throughput = 1000.0 * a.tracks / wall_ms;

        std::cout << std::fixed << std::setprecision(4) << a.backend;
        if (result.threads) std::cout << " threads=" << result.threads;
        std::cout << " model=" << enkf::to_string(a.config.model)
                  << " tracks=" << a.tracks << " ensemble=" << a.config.ensemble_size
                  << " repeat=" << repeat + 1
                  << " predict=" << predict_ms << " ms update=" << update_ms << " ms"
                  << " wall=" << wall_ms << " ms/frame filtered_rmse=" << summary.filtered_rmse << " px";
        if (a.verify) std::cout << " max_cpu_diff=" << summary.max_cpu_diff << " px";
        std::cout << '\n';

        if (csv.is_open()) {
            csv << std::setprecision(10) << a.backend << ',' << result.threads << ','
                << enkf::to_string(a.config.model) << ',' << a.tracks << ',' << a.config.ensemble_size
                << ',' << a.frames << ',' << a.warmup << ',' << a.config.seed << ',' << repeat + 1
                << ',' << predict_ms << ',' << update_ms << ',' << wall_ms << ',' << throughput
                << ',' << summary.raw_rmse << ',' << summary.filtered_rmse << ',' << summary.forecast_rmse
                << ',' << summary.covariance_trace_mean << ',';
            if (a.verify) csv << summary.max_cpu_diff;
            csv << ',' << env("ENKF_GIT_COMMIT") << ',' << env("HOSTNAME") << '\n';
            csv.flush();
            if (!csv) throw std::runtime_error("could not write CSV " + a.csv);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    try {
        const Args args = parse(argc, argv);
        if (args.config.model == enkf::MotionModel::CV) return run<enkf::ModelCV>(args);
        return run<enkf::ModelCT>(args);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
