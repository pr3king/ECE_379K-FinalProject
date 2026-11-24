#include <enkf/engine/cuda_filter.hpp>
#include <enkf/engine/tracker.hpp>

namespace enkf {
namespace {

class CudaEnkfPolicy {
public:
    static constexpr bool uses_cuda = true;

    explicit CudaEnkfPolicy(const TrackerConfig& cfg)
        : filter_(cfg), name_(std::string("enkf-") + to_string(cfg.model) + "-M" +
                              std::to_string(cfg.ensemble_size) +
                              (cfg.cuda_kernel == CudaKernel::Warp ? "-warp" : "")) {}

    void set_params(const TrackerConfig& cfg) { filter_.set_params(cfg); }

    void resize(size_t slots) {
        filter_.resize(slots);
        positions_.resize(slots);
    }

    void predict_batch(const std::vector<uint32_t>& active, const std::vector<uint32_t>& uids,
                       uint32_t frame) {
        keys_.clear();
        for (const uint32_t slot : active) keys_.push_back({slot, uids[slot]});
        transfer_ms_ = filter_.forecast(frame, keys_, predictions_);
        for (size_t i = 0; i < active.size(); ++i) {
            const PosStats& ps = predictions_[i];
            positions_[active[i]] = {ps.mx, ps.my};
        }
    }

    PosStats prediction(size_t i) const { return predictions_[i]; }

    void update_batch(const std::vector<uint32_t>& active, const std::vector<uint32_t>& uids,
                      const std::vector<int32_t>& matches, const Measurements& meas) {
        keys_.clear();
        observations_.clear();
        for (size_t i = 0; i < active.size(); ++i)
            if (matches[i] >= 0) add_observation(active[i], uids[active[i]], meas, matches[i]);
        transfer_ms_ += filter_.analyze(meas.frame, keys_, observations_, means_);
        store_means();
    }

    template <class Birth>
    void init_batch(const std::vector<Birth>& births, const std::vector<uint32_t>& uids,
                    const Measurements& meas) {
        keys_.clear();
        observations_.clear();
        for (const auto& birth : births) add_observation(birth.slot, uids[birth.slot], meas, birth.meas);
        transfer_ms_ += filter_.initialize(meas.frame, keys_, observations_, means_);
        store_means();
    }

    void mean_xy(size_t s, float& x, float& y) const {
        x = positions_[s].x;
        y = positions_[s].y;
    }

    bool members(size_t s, std::vector<float>& xs, std::vector<float>& ys) const {
        filter_.members(s, xs, ys);
        return true;
    }

    const std::string& name() const { return name_; }
    double transfer_ms() const { return transfer_ms_; }

private:
    void add_observation(uint32_t slot, uint32_t uid, const Measurements& meas, size_t j) {
        keys_.push_back({slot, uid});
        observations_.push_back({meas.x[j], meas.y[j]});
    }

    void store_means() {
        for (size_t i = 0; i < keys_.size(); ++i) positions_[keys_[i].slot] = means_[i];
    }

    CudaFilter filter_;
    std::string name_;
    double transfer_ms_ = 0;
    std::vector<FilterTrack> keys_;
    std::vector<PosStats> predictions_;
    std::vector<FilterPoint> observations_, means_, positions_;
};

}  // namespace

std::unique_ptr<Tracker> make_hybrid_tracker(const TrackerConfig& cfg) {
    return std::make_unique<TrackPipeline<CudaEnkfPolicy>>(cfg);
}

}  // namespace enkf
