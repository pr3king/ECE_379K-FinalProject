// seq_info: load a sequence with seq_loader.hpp and print what the engine sees.
//
// Use it to confirm the C++ side reads exactly what Python wrote: the
// "checksum" line must match the one validate_seq.py prints for the same
// directory. It also doubles as a minimal example of using the loader.
//
// Usage:
//   seq_info <seq_dir> [--tile KX KY] [--frame T]
//
//   --tile KX KY   apply enkf::tile_sequence first (the load multiplier)
//   --frame T      also print the first few detections of frame T
//
// Build without CMake:
//   g++ -std=c++17 -O2 -I cpp/include cpp/tools/seq_info.cpp -o seq_info

#include <enkf/seq_loader.hpp>

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <seq_dir> [--tile KX KY] [--frame T]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    uint32_t kx = 1, ky = 1;
    long frame = -1;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tile" && i + 2 < argc) {
            kx = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            ky = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--frame" && i + 1 < argc) {
            frame = std::strtol(argv[++i], nullptr, 10);
        } else {
            std::fprintf(stderr, "unknown or incomplete argument: %s\n", a.c_str());
            return 2;
        }
    }

    try {
        const auto t0 = std::chrono::steady_clock::now();
        enkf::Sequence seq = enkf::load_sequence(dir);
        const auto t1 = std::chrono::steady_clock::now();
        if (kx != 1 || ky != 1) seq = enkf::tile_sequence(seq, kx, ky);
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Cheap ordering check: ids strictly increasing within each frame.
        size_t unsorted = 0;
        for (uint32_t t = 0; t < seq.num_frames; ++t) {
            const enkf::FrameView f = seq.frame(t);
            for (size_t i = 1; i < f.count; ++i)
                if (f.true_id[i] <= f.true_id[i - 1]) ++unsorted;
        }

        std::printf("%s%s\n", dir.c_str(),
                    (kx != 1 || ky != 1) ? (" (tiled " + std::to_string(kx) + "x" +
                                            std::to_string(ky) + ")").c_str()
                                         : "");
        std::printf("  %ux%u px, %u frames, %zu tracks, %zu detections\n", seq.width,
                    seq.height, seq.num_frames, seq.tracks.size(), seq.num_dets());
        std::printf("  max detections in one frame: %zu\n", seq.max_frame_count());
        std::printf("  loaded in %.1f ms\n", ms);
        std::printf("  checksum 0x%016" PRIx64 "\n", enkf::checksum(seq));
        if (unsorted) std::printf("  WARNING: %zu id ordering violations\n", unsorted);

        if (frame >= 0) {
            const enkf::FrameView f = seq.frame(static_cast<uint32_t>(frame));
            std::printf("  frame %ld: %zu detections\n", frame, f.count);
            for (size_t i = 0; i < f.count && i < 5; ++i)
                std::printf("    id %6d  x %9.3f  y %9.3f\n", f.true_id[i], f.x[i], f.y[i]);
        }
        return unsorted ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
