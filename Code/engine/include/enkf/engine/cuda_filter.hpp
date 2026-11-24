#pragma once

#include <enkf/engine/config.hpp>
#include <enkf/engine/filters.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace enkf {

struct FilterPoint {
    float x, y;
};

struct FilterTrack {
    uint32_t slot, uid;
};

// Persistent ensemble storage. Batch results are returned in input order.
class CudaFilter {
public:
    explicit CudaFilter(const TrackerConfig& cfg);
    ~CudaFilter();

    void set_params(const TrackerConfig& cfg);
    void resize(size_t slots);
    double forecast(uint32_t frame, const std::vector<FilterTrack>& tracks,
                    std::vector<PosStats>& predictions);
    double analyze(uint32_t frame, const std::vector<FilterTrack>& tracks,
                   const std::vector<FilterPoint>& observations, std::vector<FilterPoint>& means);
    double initialize(uint32_t frame, const std::vector<FilterTrack>& tracks,
                      const std::vector<FilterPoint>& observations, std::vector<FilterPoint>& means);
    void members(size_t slot, std::vector<float>& xs, std::vector<float>& ys) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct FilterRunTimes {
    double predict_ms = 0, update_ms = 0, wall_ms = 0;
};

// Frame-major observations with index-aligned tracks. Frame 0 initializes the
// filter. Upload and final download are outside the measured frame loop.
FilterRunTimes run_resident_cuda_filter(const TrackerConfig& cfg, size_t tracks,
                                        const std::vector<FilterPoint>& observations,
                                        uint32_t warmup, std::vector<FilterPoint>& means,
                                        std::vector<PosStats>& final_predictions);

}  // namespace enkf
