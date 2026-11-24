#include <enkf/engine/tracker.hpp>

#include <cmath>
#include <iostream>

namespace {

bool near(float x, float y) { return std::abs(x - y) <= 0.05f; }

void compare(const enkf::Tracker& cpu, const enkf::Tracker& hybrid, uint32_t frame) {
    const auto& expected = cpu.tracks();
    const auto& actual = hybrid.tracks();
    if (expected.size() != actual.size()) throw std::runtime_error("different active track counts");
    if (expected.empty()) throw std::runtime_error("expected active tracks in the fixture");
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto& a = actual[i];
        const auto& e = expected[i];
        if (a.uid != e.uid || a.slot != e.slot || a.status != e.status || a.meas != e.meas ||
            a.hits != e.hits || a.misses != e.misses || a.age != e.age ||
            !near(a.x, e.x) || !near(a.y, e.y))
            throw std::runtime_error("track differs at frame " + std::to_string(frame) +
                                     ", uid " + std::to_string(e.uid));
    }

    std::vector<float> ax, ay, ex, ey;
    const uint32_t slot = expected.front().slot;
    if (!cpu.members(slot, ex, ey) || !hybrid.members(slot, ax, ay) ||
        ax.size() != ex.size() || ay.size() != ey.size())
        throw std::runtime_error("different ensemble dimensions");
    for (size_t i = 0; i < ax.size(); ++i)
        if (!near(ax[i], ex[i]) || !near(ay[i], ey[i]))
            throw std::runtime_error("ensemble member differs after CUDA download");
}

void test(enkf::MotionModel model, enkf::CudaKernel kernel, int members, bool oracle) {
    enkf::TrackerConfig cfg;
    cfg.model = model;
    cfg.ensemble_size = members;
    cfg.cuda_kernel = kernel;
    cfg.threads = 2;
    cfg.max_misses = 2;
    auto cpu = enkf::make_cpu_tracker(cfg);
    auto hybrid = enkf::make_hybrid_tracker(cfg);

    for (uint32_t frame = 0; frame < 15; ++frame) {
        enkf::Measurements meas;
        meas.frame = frame;
        std::vector<int32_t> labels;
        // Grow past the initial 256 slots with existing ensembles in flight.
        const int count = frame < 3 ? 170 : 300;
        for (int i = count - 1; i >= 0; --i) {
            // Track 0 disappears long enough to be deleted and then returns.
            if (i == 0 && frame >= 5 && frame < 9) continue;
            meas.x.push_back(50.f * (i % 20) + 0.3f * frame);
            meas.y.push_back(50.f * (i / 20) + 0.2f * frame);
            labels.push_back(i + 1);
        }
        // Exercise an empty observation batch while all tracks are coasting.
        if (frame == 12) {
            meas.x.clear();
            meas.y.clear();
            labels.clear();
        }
        if (frame == 6) {
            cfg.filter_sigma = 1.5f;
            cfg.accel_std = 0.1f;
            cpu->update_live_settings(cfg);
            hybrid->update_live_settings(cfg);
        }
        if (oracle) {
            cpu->step_oracle(meas, labels);
            hybrid->step_oracle(meas, labels);
        } else {
            cpu->step(meas);
            hybrid->step(meas);
        }
        compare(*cpu, *hybrid, frame);
    }
}

}  // namespace

int main() {
    try {
        test(enkf::MotionModel::CT, enkf::CudaKernel::Thread, 17, false);
        test(enkf::MotionModel::CV, enkf::CudaKernel::Thread, 17, true);
        test(enkf::MotionModel::CT, enkf::CudaKernel::Warp, 65, false);
        test(enkf::MotionModel::CV, enkf::CudaKernel::Warp, 128, true);
        std::cout << "CPU and CUDA hybrid tracker checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
