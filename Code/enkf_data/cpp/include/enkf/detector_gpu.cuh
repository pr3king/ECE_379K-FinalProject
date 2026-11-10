// detector_gpu.cuh: the fake detector on the GPU, for the GPU-resident engine.
//
// Where this fits
// ---------------
//   whole sequence uploaded once ─> [GpuDetector] ─> device measurements ─> matching/EnKF kernels
//
// Which engine uses which detector:
//   CPU engine           CpuDetector (detector.hpp)
//   hybrid engine        CpuDetector, because matching runs on the CPU and needs
//                        the measurements there; only per-track results go to the GPU
//   GPU-resident engine  GpuDetector (this file); measurements never leave the GPU
//
// GpuDetector runs the same enkf::detector_sample() as CpuDetector, so all
// three engines see the same measurements in the same order (see the notes
// at the top of detector.hpp about float rounding).
//
// Each run() is three stream-ordered steps with no host synchronization and
// no allocation, so it can go inside a CUDA Graph:
//   1. sample kernel: one thread per true detection -> sort key + noisy x, y
//   2. CUB radix sort of the 64-bit keys (kept first, in random order)
//   3. gather kernel: write measurements in sorted order and the count
//
// The measurement count stays on the device (num_meas_device()) so that the
// next kernels can read it without a round trip. num_meas() copies it to the
// host, which synchronizes; use it in tests and for display, not in the
// timed loop.
//
// Usage
// -----
//   // once, at startup
//   enkf::Sequence seq = enkf::load_sequence(dir);
//   float *d_x, *d_y;   // whole sequence on the device (see seq_loader.hpp)
//   enkf::GpuDetector det(seq.max_frame_count());
//
//   // per frame
//   const size_t off = seq.offsets[t];
//   const uint32_t n = seq.offsets[t + 1] - off;
//   det.run(d_x + off, d_y + off, n, t, cfg, stream);
//   my_matching_kernel<<<..., stream>>>(det.meas_x(), det.meas_y(), det.num_meas_device(), ...);
//
// Grading on the GPU: det.truth_local()[j] is the index within frame t of the
// true detection behind measurement j, so the true id is
// d_true_id[off + det.truth_local()[j]]. Keep it out of the tracker kernels.
//
// Requires CUDA 11+ (CUB ships with the toolkit) and C++17.
// Not compiled or tested in the environment these files were written in:
// run tests/test_detector_gpu.cu on a GPU node before relying on it.

#pragma once

#include <enkf/detector.hpp>

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>

#include <stdexcept>
#include <string>

#define ENKF_CUDA_CHECK(expr)                                                              \
    do {                                                                                   \
        cudaError_t enkf_err_ = (expr);                                                    \
        if (enkf_err_ != cudaSuccess)                                                      \
            throw std::runtime_error(std::string(#expr) + " failed: " +                    \
                                     cudaGetErrorString(enkf_err_) + " (" + __FILE__ +     \
                                     ":" + std::to_string(__LINE__) + ")");                \
    } while (0)

namespace enkf {
namespace detail {

// static: internal linkage, so several .cu files can include this header.
static __global__ void detector_sample_kernel(const float* __restrict__ tx, const float* __restrict__ ty,
                                       uint32_t n, uint32_t frame, uint64_t seed, float sigma,
                                       uint64_t drop_threshold, bool shuffle,
                                       uint64_t* __restrict__ keys, float* __restrict__ nx,
                                       float* __restrict__ ny) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const DetectorSample s =
        detector_sample(seed, frame, i, tx[i], ty[i], sigma, drop_threshold, shuffle);
    keys[i] = s.sort_key;
    nx[i] = s.x;
    ny[i] = s.y;
}

// Thread j handles sorted position j. The kept/dropped boundary thread writes
// the count; *num_meas must be zeroed beforehand (covers n == 0).
static __global__ void detector_gather_kernel(const uint64_t* __restrict__ sorted_keys, uint32_t n,
                                       const float* __restrict__ nx, const float* __restrict__ ny,
                                       float* __restrict__ mx, float* __restrict__ my,
                                       uint32_t* __restrict__ local, uint32_t* __restrict__ num_meas) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const uint64_t k = sorted_keys[j];
    const bool dropped = (k & kDroppedBit) != 0;
    const bool prev_kept = (j == 0) || ((sorted_keys[j - 1] & kDroppedBit) == 0);
    if (dropped) {
        if (prev_kept) *num_meas = j;  // first dropped key: j measurements before it
        return;
    }
    if (j == n - 1) *num_meas = n;  // nothing dropped
    const auto i = static_cast<uint32_t>(k & 0xFFFFFFFFull);
    mx[j] = nx[i];
    my[j] = ny[i];
    local[j] = i;
}

}  // namespace detail

class GpuDetector {
public:
    // capacity: the most true detections any frame will have
    // (seq.max_frame_count(), after tile_sequence if you use it).
    explicit GpuDetector(size_t capacity) : capacity_(capacity) {
        if (capacity_ > 0x7FFFFFFFull)
            throw std::overflow_error("enkf::GpuDetector: capacity exceeds CUB's int item count");
        const size_t cap = capacity_ > 0 ? capacity_ : 1;
        ENKF_CUDA_CHECK(cudaMalloc(&keys_in_, cap * sizeof(uint64_t)));
        ENKF_CUDA_CHECK(cudaMalloc(&keys_out_, cap * sizeof(uint64_t)));
        ENKF_CUDA_CHECK(cudaMalloc(&nx_, cap * sizeof(float)));
        ENKF_CUDA_CHECK(cudaMalloc(&ny_, cap * sizeof(float)));
        ENKF_CUDA_CHECK(cudaMalloc(&mx_, cap * sizeof(float)));
        ENKF_CUDA_CHECK(cudaMalloc(&my_, cap * sizeof(float)));
        ENKF_CUDA_CHECK(cudaMalloc(&local_, cap * sizeof(uint32_t)));
        ENKF_CUDA_CHECK(cudaMalloc(&num_meas_, sizeof(uint32_t)));
        ENKF_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes_, keys_in_, keys_out_,
                                                       static_cast<int>(cap), 0, 64));
        ENKF_CUDA_CHECK(cudaMalloc(&temp_, temp_bytes_ > 0 ? temp_bytes_ : 1));
    }

    ~GpuDetector() {
        cudaFree(keys_in_);
        cudaFree(keys_out_);
        cudaFree(nx_);
        cudaFree(ny_);
        cudaFree(mx_);
        cudaFree(my_);
        cudaFree(local_);
        cudaFree(num_meas_);
        cudaFree(temp_);
    }

    GpuDetector(const GpuDetector&) = delete;
    GpuDetector& operator=(const GpuDetector&) = delete;

    // d_true_x, d_true_y: device pointers to frame t's n true positions.
    void run(const float* d_true_x, const float* d_true_y, uint32_t n, uint32_t t,
             const DetectorConfig& cfg, cudaStream_t stream = 0) {
        if (n > capacity_) throw std::out_of_range("enkf::GpuDetector::run: n exceeds capacity");
        ENKF_CUDA_CHECK(cudaMemsetAsync(num_meas_, 0, sizeof(uint32_t), stream));
        if (n == 0) return;
        const int block = 256;
        const int grid = static_cast<int>((n + block - 1) / block);
        detail::detector_sample_kernel<<<grid, block, 0, stream>>>(
            d_true_x, d_true_y, n, t, cfg.seed, cfg.sigma, dropout_threshold(cfg.dropout),
            cfg.shuffle, keys_in_, nx_, ny_);
        ENKF_CUDA_CHECK(cudaGetLastError());
        size_t temp_bytes = temp_bytes_;
        ENKF_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(temp_, temp_bytes, keys_in_, keys_out_,
                                                       static_cast<int>(n), 0, 64, stream));
        detail::detector_gather_kernel<<<grid, block, 0, stream>>>(keys_out_, n, nx_, ny_, mx_,
                                                                   my_, local_, num_meas_);
        ENKF_CUDA_CHECK(cudaGetLastError());
    }

    // Device outputs, valid after run() completes on its stream.
    const float* meas_x() const { return mx_; }
    const float* meas_y() const { return my_; }
    const uint32_t* truth_local() const { return local_; }  // grading only
    const uint32_t* num_meas_device() const { return num_meas_; }

    // Copies the count to the host (synchronizes the stream).
    uint32_t num_meas(cudaStream_t stream = 0) const {
        uint32_t n = 0;
        ENKF_CUDA_CHECK(cudaMemcpyAsync(&n, num_meas_, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        ENKF_CUDA_CHECK(cudaStreamSynchronize(stream));
        return n;
    }

    // Copies the last run's outputs to host structs (tests, debugging, display).
    void download(uint32_t t, Measurements& meas, MeasurementTruth& truth,
                  cudaStream_t stream = 0) const {
        const uint32_t n = num_meas(stream);
        meas.frame = t;
        truth.frame = t;
        meas.x.resize(n);
        meas.y.resize(n);
        truth.local.resize(n);
        if (n == 0) return;
        ENKF_CUDA_CHECK(cudaMemcpyAsync(meas.x.data(), mx_, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        ENKF_CUDA_CHECK(cudaMemcpyAsync(meas.y.data(), my_, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        ENKF_CUDA_CHECK(cudaMemcpyAsync(truth.local.data(), local_, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        ENKF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

private:
    size_t capacity_;
    size_t temp_bytes_ = 0;
    uint64_t* keys_in_ = nullptr;
    uint64_t* keys_out_ = nullptr;
    float* nx_ = nullptr;
    float* ny_ = nullptr;
    float* mx_ = nullptr;
    float* my_ = nullptr;
    uint32_t* local_ = nullptr;
    uint32_t* num_meas_ = nullptr;
    void* temp_ = nullptr;
};

}  // namespace enkf
