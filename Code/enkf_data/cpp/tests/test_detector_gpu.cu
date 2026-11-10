// test_detector_gpu.cu: checks that GpuDetector and CpuDetector produce the
// same measurements, and times both. Run this on a GPU node (e.g. a Lonestar6
// A100 node) before building the GPU-resident engine on top of GpuDetector.
//
// Build and run:
//   nvcc -std=c++17 -O2 -arch=sm_80 -I cpp/include cpp/tests/test_detector_gpu.cu -o test_detector_gpu
//   ./test_detector_gpu                      # built-in synthetic sequence
//   ./test_detector_gpu data/sweep_100000    # or any sequence directory
//
// (sm_80 is the A100. Use sm_86/sm_89 etc. for other cards.)
//
// What "same" means:
//   * number of measurements per frame: must match exactly
//   * order (which true detection is in each slot): must match exactly
//   * noisy positions: expected bit-identical; at most 1 float ULP apart where
//     CUDA's double log/sin/cos round differently from the host's. The test
//     reports how many differ and fails only if any differ by more than 1 ULP.

#include <enkf/detector_gpu.cuh>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

static enkf::Sequence make_sequence(uint32_t n_cells, uint32_t frames) {
    enkf::Sequence s;
    s.width = 4000;
    s.height = 4000;
    s.num_frames = frames;
    s.offsets.push_back(0);
    for (uint32_t t = 0; t < frames; ++t) {
        for (uint32_t i = 0; i < n_cells; ++i) {
            s.x.push_back(10.0f + 12.0f * static_cast<float>(i % 300) + 0.7f * static_cast<float>(t));
            s.y.push_back(10.0f + 12.0f * static_cast<float>(i / 300) + 0.3f * static_cast<float>(t));
            s.true_id.push_back(static_cast<int32_t>(i + 1));
        }
        s.offsets.push_back(s.x.size());
    }
    for (uint32_t i = 0; i < n_cells; ++i)
        s.tracks.push_back({static_cast<int32_t>(i + 1), 0, static_cast<int32_t>(frames - 1), 0});
    return s;
}

static int32_t ulp_distance(float a, float b) {
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if ((ia < 0) != (ib < 0)) return (a == b) ? 0 : 1 << 30;
    return std::abs(ia - ib);
}

int main(int argc, char** argv) {
    try {
        const enkf::Sequence seq = argc > 1 ? enkf::load_sequence(argv[1]) : make_sequence(60000, 40);
        std::printf("%s: %u frames, %zu detections, max %zu per frame\n",
                    argc > 1 ? argv[1] : "built-in sequence", seq.num_frames, seq.num_dets(),
                    seq.max_frame_count());

        // Upload the whole sequence once, as the GPU-resident engine will.
        float *d_x = nullptr, *d_y = nullptr;
        ENKF_CUDA_CHECK(cudaMalloc(&d_x, seq.num_dets() * sizeof(float) + 4));
        ENKF_CUDA_CHECK(cudaMalloc(&d_y, seq.num_dets() * sizeof(float) + 4));
        ENKF_CUDA_CHECK(cudaMemcpy(d_x, seq.x.data(), seq.num_dets() * sizeof(float), cudaMemcpyHostToDevice));
        ENKF_CUDA_CHECK(cudaMemcpy(d_y, seq.y.data(), seq.num_dets() * sizeof(float), cudaMemcpyHostToDevice));

        cudaStream_t stream;
        ENKF_CUDA_CHECK(cudaStreamCreate(&stream));
        enkf::GpuDetector gpu(seq.max_frame_count());
        enkf::CpuDetector cpu;

        const float sigmas[] = {0.0f, 2.0f};
        const float dropouts[] = {0.0f, 0.15f, 1.0f};  // 1.0: every frame empty
        size_t count_mismatch = 0, order_mismatch = 0, values = 0, not_bitwise = 0;
        int32_t worst_ulp = 0;
        for (float sigma : sigmas) {
            for (float dropout : dropouts) {
                enkf::DetectorConfig cfg;
                cfg.sigma = sigma;
                cfg.dropout = dropout;
                cfg.seed = 2026;
                for (uint32_t t = 0; t < seq.num_frames; ++t) {
                    enkf::Measurements mc, mg;
                    enkf::MeasurementTruth tc, tg;
                    cpu.run(seq, t, cfg, mc, tc);
                    const size_t off = seq.offsets[t];
                    const auto n = static_cast<uint32_t>(seq.offsets[t + 1] - off);
                    gpu.run(d_x + off, d_y + off, n, t, cfg, stream);
                    gpu.download(t, mg, tg, stream);
                    if (mc.size() != mg.size()) { ++count_mismatch; continue; }
                    if (tc.local != tg.local) { ++order_mismatch; continue; }
                    for (size_t j = 0; j < mc.size(); ++j) {
                        const int32_t ux = ulp_distance(mc.x[j], mg.x[j]);
                        const int32_t uy = ulp_distance(mc.y[j], mg.y[j]);
                        if (ux || uy) ++not_bitwise;
                        worst_ulp = std::max(worst_ulp, std::max(ux, uy));
                        values += 1;
                    }
                }
            }
        }

        int failed = 0;
        auto check = [&](bool ok, const char* what) {
            std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
            if (!ok) ++failed;
        };
        char buf[200];
        check(count_mismatch == 0, "measurement counts match in every frame");
        check(order_mismatch == 0, "measurement order matches in every frame");
        std::snprintf(buf, sizeof buf, "positions: %zu of %zu not bit-identical, worst %d ULP",
                      not_bitwise, values, worst_ulp);
        check(worst_ulp <= 1, buf);

        // Timing at the largest frame, steady state.
        enkf::DetectorConfig cfg;
        cfg.sigma = 2.0f;
        cfg.dropout = 0.05f;
        uint32_t big = 0;
        for (uint32_t t = 0; t < seq.num_frames; ++t)
            if (seq.offsets[t + 1] - seq.offsets[t] > seq.offsets[big + 1] - seq.offsets[big]) big = t;
        const size_t off = seq.offsets[big];
        const auto n = static_cast<uint32_t>(seq.offsets[big + 1] - off);
        const int reps = 50;
        cudaEvent_t e0, e1;
        ENKF_CUDA_CHECK(cudaEventCreate(&e0));
        ENKF_CUDA_CHECK(cudaEventCreate(&e1));
        gpu.run(d_x + off, d_y + off, n, big, cfg, stream);  // warm-up
        ENKF_CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int r = 0; r < reps; ++r) gpu.run(d_x + off, d_y + off, n, big, cfg, stream);
        ENKF_CUDA_CHECK(cudaEventRecord(e1, stream));
        ENKF_CUDA_CHECK(cudaEventSynchronize(e1));
        float gpu_ms = 0;
        ENKF_CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, e0, e1));

        enkf::Measurements m;
        enkf::MeasurementTruth tr;
        cpu.run(seq, big, cfg, m, tr);  // warm-up
        const auto c0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) cpu.run(seq, big, cfg, m, tr);
        const auto c1 = std::chrono::steady_clock::now();
        const double cpu_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
        std::printf("  timing, %u detections: GPU %.3f ms/frame, CPU (1 thread) %.3f ms/frame\n", n,
                    gpu_ms / reps, cpu_ms / reps);

        ENKF_CUDA_CHECK(cudaStreamDestroy(stream));
        cudaFree(d_x);
        cudaFree(d_y);
        std::printf("\n%s\n", failed ? "SOME CHECKS FAILED" : "GPU and CPU detectors agree");
        return failed ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
