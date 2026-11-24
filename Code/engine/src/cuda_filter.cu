#include <cuda_runtime.h>

#include <enkf/engine/cuda_filter.hpp>

#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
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
constexpr int warps_per_block = block_size / warp_size;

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
    predictions[i] = enkf_forecast<Model>(state, layout, motion, seed, frame, track.uid);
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
        means[i] = enkf_init<Model>(state, layout, z.x, z.y, init, seed, frame, track.uid);
    } else {
        float* noise = track_data(scratch, i, 2 * static_cast<size_t>(members));
        means[i] = enkf_analysis<Model::N>(state, layout, z.x, z.y, sigma, seed, frame,
                                          track.uid, noise, warp_size);
    }
}

__device__ inline float warp_sum(float value) {
    constexpr unsigned mask = 0xffffffffu;
#pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset /= 2)
        value += __shfl_down_sync(mask, value, offset);
    return __shfl_sync(mask, value, 0);
}

template <class Model, int Tiles>
__global__ void warp_forecast_kernel(float* ensemble, int members, MotionParams motion,
                                     uint64_t seed, uint32_t frame, const FilterTrack* tracks,
                                     size_t count, PosStats* predictions) {
    const uint32_t i = blockIdx.x * warps_per_block + threadIdx.x / warp_size;
    if (i >= count) return;  // uniform within the warp
    const int lane = threadIdx.x % warp_size;
    constexpr int N = Model::N;
    constexpr int stride = Tiles * warp_size;
    const FilterTrack track = track_at(tracks, i);
    float* state = ensemble + static_cast<size_t>(track.slot) * N * stride;
    FilterPoint position[Tiles];
    FilterPoint sum{};

#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const int m = tile * warp_size + lane;
        if (m >= members) continue;
        float member[N];
#pragma unroll
        for (int d = 0; d < N; ++d) member[d] = state[d * stride + m];
        const auto noise = process_noise<Model>(philox_track(seed, frame, m, kStreamEnkfProcess, track.uid));
        propagate<Model>(member, noise, motion);
#pragma unroll
        for (int d = 0; d < N; ++d) state[d * stride + m] = member[d];
        position[tile] = {member[0], member[1]};
        sum.x += member[0];
        sum.y += member[1];
    }

    const float mx = warp_sum(sum.x) / members, my = warp_sum(sum.y) / members;
    float cxx = 0.f, cxy = 0.f, cyy = 0.f;
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        if (tile * warp_size + lane >= members) continue;
        const float x = position[tile].x - mx, y = position[tile].y - my;
        cxx += x * x;
        cxy += x * y;
        cyy += y * y;
    }
    const float inv = 1.f / (members - 1);
    const PosStats ps{mx, my, warp_sum(cxx) * inv, warp_sum(cxy) * inv, warp_sum(cyy) * inv};
    if (lane == 0) predictions[i] = ps;
}

template <class Model, int Tiles, bool Initialize>
__global__ void warp_observation_kernel(float* ensemble, int members, InitParams init,
                                        float sigma, uint64_t seed, uint32_t frame,
                                        const FilterTrack* tracks, const FilterPoint* observations,
                                        size_t count, FilterPoint* means) {
    const uint32_t i = blockIdx.x * warps_per_block + threadIdx.x / warp_size;
    if (i >= count) return;
    const int lane = threadIdx.x % warp_size;
    constexpr int N = Model::N;
    constexpr int stride = Tiles * warp_size;
    const FilterTrack track = track_at(tracks, i);
    float* state = ensemble + static_cast<size_t>(track.slot) * N * stride;
    const FilterPoint z = observations[i];
    float member[Tiles][N];
    float gain[N][2];
    FilterPoint noise[Tiles];
    FilterPoint noise_mean{};
    float noise_scale = 0.f;

    if constexpr (!Initialize) {
        float mean[N]{};
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int m = tile * warp_size + lane;
            if (m >= members) continue;
#pragma unroll
            for (int d = 0; d < N; ++d) {
                member[tile][d] = state[d * stride + m];
                mean[d] += member[tile][d];
            }
            const auto draw = normals2(philox_track(seed, frame, m, kStreamEnkfObservation, track.uid));
            noise[tile] = {draw.x, draw.y};
            noise_mean.x += draw.x;
            noise_mean.y += draw.y;
        }
#pragma unroll
        for (int d = 0; d < N; ++d) mean[d] = warp_sum(mean[d]) / members;
        noise_mean = {warp_sum(noise_mean.x) / members, warp_sum(noise_mean.y) / members};
        noise_scale = sigma * sqrtf(static_cast<float>(members) / (members - 1));

        float pxz[N][2]{};
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            if (tile * warp_size + lane >= members) continue;
            const float x = member[tile][0] - mean[0], y = member[tile][1] - mean[1];
#pragma unroll
            for (int d = 0; d < N; ++d) {
                const float a = member[tile][d] - mean[d];
                pxz[d][0] += a * x;
                pxz[d][1] += a * y;
            }
        }
#pragma unroll
        for (int d = 0; d < N; ++d) {
            pxz[d][0] = warp_sum(pxz[d][0]);
            pxz[d][1] = warp_sum(pxz[d][1]);
        }
        enkf_gain(pxz, members, sigma, gain);
    }

    FilterPoint sum{};
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const int m = tile * warp_size + lane;
        if (m >= members) continue;
        auto& s = member[tile];
        if constexpr (Initialize) {
            enkf_init_member<Model>(s, z.x, z.y, init, seed, frame, track.uid, m);
        } else {
            const float ix = z.x + noise_scale * (noise[tile].x - noise_mean.x) - s[0];
            const float iy = z.y + noise_scale * (noise[tile].y - noise_mean.y) - s[1];
#pragma unroll
            for (int d = 0; d < N; ++d) s[d] += gain[d][0] * ix + gain[d][1] * iy;
        }
#pragma unroll
        for (int d = 0; d < N; ++d) state[d * stride + m] = s[d];
        sum.x += s[0];
        sum.y += s[1];
    }
    const FilterPoint xy{warp_sum(sum.x) / members, warp_sum(sum.y) / members};
    if (lane == 0) means[i] = xy;
}

int warp_tiles(int members) { return (members + warp_size - 1) / warp_size; }

template <class Launch>
void launch_warp_tiles(int members, Launch launch) {
    switch (warp_tiles(members)) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default: throw std::invalid_argument("warp kernels support ensembles up to 128 members");
    }
}

class DeviceFilter {
public:
    explicit DeviceFilter(const TrackerConfig& cfg)
        : model_(cfg.model), kernel_(cfg.cuda_kernel), members_(cfg.ensemble_size), seed_(cfg.seed) {
        if (cfg.filter != FilterKind::EnKF)
            throw std::invalid_argument("CUDA supports the ensemble Kalman filter (--filter enkf)");
        if (members_ < 2 || members_ > std::numeric_limits<int>::max() / (ModelCT::N * warp_size))
            throw std::invalid_argument("invalid CUDA ensemble size");
        if (kernel_ == CudaKernel::Warp && members_ > 4 * warp_size)
            throw std::invalid_argument("warp kernels support ensembles up to 128 members");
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
        if (kernel_ == CudaKernel::Warp) {
            ensemble_.reserve(slots * values_per_track(), true);
        } else {
            const size_t padded = (slots + warp_size - 1) / warp_size * warp_size;
            ensemble_.reserve(padded * values_per_track(), true);
            scratch_.reserve(padded * (2 * static_cast<size_t>(members_)));
        }
    }

    void launch_forecast(uint32_t frame, const FilterTrack* tracks, size_t n, PosStats* predictions) {
        if (model_ == MotionModel::CT)
            launch_forecast_for<ModelCT>(frame, tracks, n, predictions);
        else
            launch_forecast_for<ModelCV>(frame, tracks, n, predictions);
        check(cudaGetLastError(), "launch EnKF forecast");
    }

    template <bool Initialize>
    void launch_observation(uint32_t frame, const FilterTrack* tracks, const FilterPoint* obs,
                            size_t n, FilterPoint* means) {
        if (model_ == MotionModel::CT)
            launch_observation_for<ModelCT, Initialize>(frame, tracks, obs, n, means);
        else
            launch_observation_for<ModelCV, Initialize>(frame, tracks, obs, n, means);
        check(cudaGetLastError(), Initialize ? "launch EnKF initialization" : "launch EnKF analysis");
    }

    void members(size_t slot, std::vector<float>& xs, std::vector<float>& ys) const {
        std::vector<float> positions(2 * static_cast<size_t>(members_));
        if (kernel_ == CudaKernel::Warp) {
            const float* state = ensemble_.data() + slot * values_per_track();
            const size_t width = members_ * sizeof(float);
            check(cudaMemcpy2D(positions.data(), width, state, member_stride() * sizeof(float),
                               width, 2, cudaMemcpyDeviceToHost), "download ensemble member positions");
        } else {
            const float* state = track_data(ensemble_.data(), static_cast<uint32_t>(slot), values_per_track());
            check(cudaMemcpy2D(positions.data(), sizeof(float), state, warp_size * sizeof(float),
                               sizeof(float), positions.size(), cudaMemcpyDeviceToHost),
                  "download ensemble member positions");
        }
        xs.assign(positions.begin(), positions.begin() + members_);
        ys.assign(positions.begin() + members_, positions.end());
    }

private:
    template <class Model>
    void launch_forecast_for(uint32_t frame, const FilterTrack* tracks, size_t n, PosStats* predictions) {
        if (kernel_ == CudaKernel::Warp) {
            const auto blocks = static_cast<unsigned>((n + warps_per_block - 1) / warps_per_block);
            launch_warp_tiles(members_, [&](auto tiles) {
                warp_forecast_kernel<Model, decltype(tiles)::value><<<blocks, block_size>>>(
                    ensemble_.data(), members_, motion_, seed_, frame, tracks, n, predictions);
            });
        } else {
            const auto blocks = static_cast<unsigned>((n + block_size - 1) / block_size);
            forecast_kernel<Model><<<blocks, block_size>>>(
                ensemble_.data(), members_, motion_, seed_, frame, tracks, n, predictions);
        }
    }

    template <class Model, bool Initialize>
    void launch_observation_for(uint32_t frame, const FilterTrack* tracks, const FilterPoint* obs,
                                size_t n, FilterPoint* means) {
        if (kernel_ == CudaKernel::Warp) {
            const auto blocks = static_cast<unsigned>((n + warps_per_block - 1) / warps_per_block);
            launch_warp_tiles(members_, [&](auto tiles) {
                warp_observation_kernel<Model, decltype(tiles)::value, Initialize><<<blocks, block_size>>>(
                    ensemble_.data(), members_, init_, sigma_, seed_, frame, tracks, obs, n, means);
            });
        } else {
            const auto blocks = static_cast<unsigned>((n + block_size - 1) / block_size);
            observation_kernel<Model, Initialize><<<blocks, block_size>>>(
                ensemble_.data(), scratch_.data(), members_, init_, sigma_, seed_, frame,
                tracks, obs, n, means);
        }
    }

    int member_stride() const {
        return kernel_ == CudaKernel::Warp ? warp_tiles(members_) * warp_size : members_;
    }

    size_t values_per_track() const {
        return static_cast<size_t>(member_stride()) * (model_ == MotionModel::CT ? ModelCT::N : ModelCV::N);
    }

    MotionModel model_;
    CudaKernel kernel_;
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
