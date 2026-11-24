#include <cuda_runtime.h>

#include <enkf/engine/cuda_filter.hpp>

#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace enkf {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (ptr_) cudaFree(ptr_); }

    void reserve(size_t count, bool preserve = false) {
        if (count <= size_) return;
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::length_error("CUDA buffer is too large");
        DeviceBuffer replacement;
        check(cudaMalloc(reinterpret_cast<void**>(&replacement.ptr_), count * sizeof(T)), "cudaMalloc");
        if (preserve && size_)
            check(cudaMemcpy(replacement.ptr_, ptr_, size_ * sizeof(T), cudaMemcpyDeviceToDevice),
                  "grow CUDA ensemble storage");
        std::swap(ptr_, replacement.ptr_);
        size_ = count;
    }

    T* data() const { return ptr_; }

private:
    T* ptr_ = nullptr;
    size_t size_ = 0;
};

template <class T>
double copy(T* dst, const T* src, size_t count, cudaMemcpyKind direction) {
    const auto start = Clock::now();
    check(cudaMemcpy(dst, src, count * sizeof(T), direction), "copy CUDA filter data");
    return elapsed_ms(start);
}

constexpr int warp_size = 32;
constexpr int block_size = 128;

ENKF_HD float* track_data(float* buffer, uint32_t slot, size_t values_per_track) {
    // Lanes in a warp read/write consecutive floats for the same member and state.
    const size_t first_slot = slot - (slot % warp_size);
    return buffer + first_slot * values_per_track + slot % warp_size;
}

ENKF_HD EnsLayout interleaved_layout(int members) {
    return {members, members * warp_size, warp_size};
}

__device__ FilterTrack track_at(const FilterTrack* tracks, uint32_t i) {
    return tracks ? tracks[i] : FilterTrack{i, i + 1};
}

template <class Model>
__global__ void forecast_kernel(float* ensemble, int members, MotionParams motion, uint64_t seed,
                                uint32_t frame, const FilterTrack* tracks, size_t count,
                                PosStats* predictions) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const FilterTrack track = track_at(tracks, i);
    float* state = track_data(ensemble, track.slot, static_cast<size_t>(Model::N) * members);
    const EnsLayout layout = interleaved_layout(members);
    enkf_forecast<Model>(state, layout, motion, seed, frame, track.uid);
    predictions[i] = enkf_position_stats(state, layout);
}

template <class Model, bool Initialize>
__global__ void observation_kernel(float* ensemble, float* scratch, int members, InitParams init,
                                   float sigma, uint64_t seed, uint32_t frame,
                                   const FilterTrack* tracks, const FilterPoint* observations,
                                   size_t count, FilterPoint* means) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const FilterTrack track = track_at(tracks, i);
    float* state = track_data(ensemble, track.slot, static_cast<size_t>(Model::N) * members);
    const EnsLayout layout = interleaved_layout(members);
    const FilterPoint z = observations[i];
    if constexpr (Initialize) {
        enkf_init<Model>(state, layout, z.x, z.y, init, seed, frame, track.uid);
    } else {
        float* noise = track_data(scratch, i, 2 * static_cast<size_t>(members));
        enkf_analysis<Model::N>(state, layout, z.x, z.y, sigma, seed, frame, track.uid,
                                noise, warp_size);
    }
    FilterPoint xy;
    enkf_mean_xy(state, layout, xy.x, xy.y);
    means[i] = xy;
}

class DeviceFilter {
public:
    explicit DeviceFilter(const TrackerConfig& cfg)
        : model_(cfg.model), members_(cfg.ensemble_size), seed_(cfg.seed) {
        if (cfg.filter != FilterKind::EnKF)
            throw std::invalid_argument("CUDA supports the ensemble Kalman filter (--filter enkf)");
        if (members_ < 2 || members_ > std::numeric_limits<int>::max() / (ModelCT::N * warp_size))
            throw std::invalid_argument("invalid CUDA ensemble size");
        set_params(cfg);
    }

    void set_params(const TrackerConfig& cfg) {
        init_ = {cfg.init_pos_std, cfg.init_vel_std, cfg.init_turn_std};
        motion_ = {cfg.accel_std, cfg.turn_noise, cfg.turn_persistence};
        sigma_ = cfg.filter_sigma;
    }

    void resize(size_t slots) {
        if (slots > std::numeric_limits<uint32_t>::max())
            throw std::length_error("too many CUDA track slots");
        const size_t padded = (slots + warp_size - 1) / warp_size * warp_size;
        ensemble_.reserve(padded * values_per_track(), true);
        scratch_.reserve(padded * (2 * static_cast<size_t>(members_)));
    }

    void launch_forecast(uint32_t frame, const FilterTrack* tracks, size_t n, PosStats* predictions) {
        const auto blocks = static_cast<unsigned>((n + block_size - 1) / block_size);
        if (model_ == MotionModel::CT)
            forecast_kernel<ModelCT><<<blocks, block_size>>>(
                ensemble_.data(), members_, motion_, seed_, frame, tracks, n, predictions);
        else
            forecast_kernel<ModelCV><<<blocks, block_size>>>(
                ensemble_.data(), members_, motion_, seed_, frame, tracks, n, predictions);
        check(cudaGetLastError(), "launch EnKF forecast");
    }

    template <bool Initialize>
    void launch_observation(uint32_t frame, const FilterTrack* tracks, const FilterPoint* obs,
                            size_t n, FilterPoint* means) {
        const auto blocks = static_cast<unsigned>((n + block_size - 1) / block_size);
        if (model_ == MotionModel::CT)
            observation_kernel<ModelCT, Initialize><<<blocks, block_size>>>(
                ensemble_.data(), scratch_.data(), members_, init_, sigma_, seed_, frame,
                tracks, obs, n, means);
        else
            observation_kernel<ModelCV, Initialize><<<blocks, block_size>>>(
                ensemble_.data(), scratch_.data(), members_, init_, sigma_, seed_, frame,
                tracks, obs, n, means);
        check(cudaGetLastError(), Initialize ? "launch EnKF initialization" : "launch EnKF analysis");
    }

    void members(size_t slot, std::vector<float>& xs, std::vector<float>& ys) const {
        std::vector<float> positions(2 * static_cast<size_t>(members_));
        const float* state = track_data(ensemble_.data(), static_cast<uint32_t>(slot), values_per_track());
        check(cudaMemcpy2D(positions.data(), sizeof(float), state, warp_size * sizeof(float),
                           sizeof(float), positions.size(), cudaMemcpyDeviceToHost),
              "download ensemble member positions");
        xs.assign(positions.begin(), positions.begin() + members_);
        ys.assign(positions.begin() + members_, positions.end());
    }

private:
    size_t values_per_track() const {
        return static_cast<size_t>(members_) * (model_ == MotionModel::CT ? ModelCT::N : ModelCV::N);
    }

    MotionModel model_;
    int members_;
    uint64_t seed_;
    InitParams init_{};
    MotionParams motion_{};
    float sigma_ = 0.f;
    DeviceBuffer<float> ensemble_, scratch_;
};

class Event {
public:
    Event() { check(cudaEventCreate(&event_), "create CUDA timing event"); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { cudaEventDestroy(event_); }

    void record() { check(cudaEventRecord(event_), "record CUDA timing event"); }
    double since(const Event& start) const {
        float ms;
        check(cudaEventElapsedTime(&ms, start.event_, event_), "read CUDA timing events");
        return ms;
    }

private:
    cudaEvent_t event_;
};

void synchronize() { check(cudaStreamSynchronize(nullptr), "wait for CUDA filter"); }

}  // namespace

struct CudaFilter::Impl {
    explicit Impl(const TrackerConfig& cfg) : filter(cfg) {}

    template <bool Initialize>
    double observe(uint32_t frame, const std::vector<FilterTrack>& keys,
                   const std::vector<FilterPoint>& obs, std::vector<FilterPoint>& out) {
        const size_t n = keys.size();
        if (obs.size() != n) throw std::invalid_argument("expected one observation per CUDA track");
        out.resize(n);
        if (!n) return 0;
        tracks.reserve(n);
        observations.reserve(n);
        means.reserve(n);
        double transfer_ms = copy(tracks.data(), keys.data(), n, cudaMemcpyHostToDevice);
        transfer_ms += copy(observations.data(), obs.data(), n, cudaMemcpyHostToDevice);
        filter.launch_observation<Initialize>(frame, tracks.data(), observations.data(), n, means.data());
        synchronize();
        return transfer_ms + copy(out.data(), means.data(), n, cudaMemcpyDeviceToHost);
    }

    DeviceFilter filter;
    DeviceBuffer<FilterTrack> tracks;
    DeviceBuffer<FilterPoint> observations, means;
    DeviceBuffer<PosStats> predictions;
};

CudaFilter::CudaFilter(const TrackerConfig& cfg) : impl_(std::make_unique<Impl>(cfg)) {}
CudaFilter::~CudaFilter() = default;

void CudaFilter::set_params(const TrackerConfig& cfg) { impl_->filter.set_params(cfg); }
void CudaFilter::resize(size_t slots) { impl_->filter.resize(slots); }

double CudaFilter::forecast(uint32_t frame, const std::vector<FilterTrack>& tracks,
                            std::vector<PosStats>& predictions) {
    const size_t n = tracks.size();
    predictions.resize(n);
    if (!n) return 0;
    impl_->tracks.reserve(n);
    impl_->predictions.reserve(n);
    const double upload_ms = copy(impl_->tracks.data(), tracks.data(), n, cudaMemcpyHostToDevice);
    impl_->filter.launch_forecast(frame, impl_->tracks.data(), n, impl_->predictions.data());
    synchronize();
    return upload_ms + copy(predictions.data(), impl_->predictions.data(), n, cudaMemcpyDeviceToHost);
}

double CudaFilter::analyze(uint32_t frame, const std::vector<FilterTrack>& tracks,
                           const std::vector<FilterPoint>& observations, std::vector<FilterPoint>& means) {
    return impl_->observe<false>(frame, tracks, observations, means);
}

double CudaFilter::initialize(uint32_t frame, const std::vector<FilterTrack>& tracks,
                              const std::vector<FilterPoint>& observations, std::vector<FilterPoint>& means) {
    return impl_->observe<true>(frame, tracks, observations, means);
}

void CudaFilter::members(size_t slot, std::vector<float>& xs, std::vector<float>& ys) const {
    impl_->filter.members(slot, xs, ys);
}

FilterRunTimes run_resident_cuda_filter(const TrackerConfig& cfg, size_t tracks,
                                        const std::vector<FilterPoint>& observations,
                                        uint32_t warmup, std::vector<FilterPoint>& means,
                                        std::vector<PosStats>& final_predictions) {
    if (!tracks || observations.size() % tracks)
        throw std::invalid_argument("expected a rectangular CUDA filter workload");
    const size_t frames = observations.size() / tracks;
    if (frames <= static_cast<size_t>(warmup) + 1 || frames > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("expected at least one timed CUDA filter frame");

    DeviceFilter filter(cfg);
    filter.resize(tracks);
    DeviceBuffer<FilterPoint> input, output;
    DeviceBuffer<PosStats> predictions;
    input.reserve(observations.size());
    output.reserve(tracks);
    predictions.reserve(tracks);
    copy(input.data(), observations.data(), observations.size(), cudaMemcpyHostToDevice);
    filter.launch_observation<true>(0, nullptr, input.data(), tracks, output.data());

    const auto launch_frame = [&](uint32_t frame, Event* after_forecast) {
        filter.launch_forecast(frame, nullptr, tracks, predictions.data());
        if (after_forecast) after_forecast->record();
        filter.launch_observation<false>(frame, nullptr, input.data() + frame * tracks, tracks,
                                         output.data());
    };
    for (uint32_t frame = 1; frame <= warmup; ++frame) launch_frame(frame, nullptr);

    const size_t timed_frames = frames - warmup - 1;
    std::vector<Event> boundaries(timed_frames + 1), forecasts(timed_frames);
    synchronize();
    const auto start = Clock::now();
    boundaries[0].record();
    for (size_t i = 0; i < timed_frames; ++i) {
        launch_frame(static_cast<uint32_t>(warmup + 1 + i), &forecasts[i]);
        boundaries[i + 1].record();
    }
    synchronize();
    FilterRunTimes times;
    times.wall_ms = elapsed_ms(start);
    for (size_t i = 0; i < timed_frames; ++i) {
        times.predict_ms += forecasts[i].since(boundaries[i]);
        times.update_ms += boundaries[i + 1].since(forecasts[i]);
    }
    means.resize(tracks);
    copy(means.data(), output.data(), tracks, cudaMemcpyDeviceToHost);
    final_predictions.resize(tracks);
    copy(final_predictions.data(), predictions.data(), tracks, cudaMemcpyDeviceToHost);
    return times;
}

}  // namespace enkf
