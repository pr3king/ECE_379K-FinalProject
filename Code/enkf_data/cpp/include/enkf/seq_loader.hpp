// seq_loader.hpp: header-only loader for the ENKF sequence format (FORMAT.md).
//
// Where this fits
// ---------------
//   generate_synthetic.py ─┐
//   ctc_to_seq.py ─────────┼─> sequence dir ─> validate_seq.py ─> [this header]
//   isbi_to_seq.py ────────┘                                       ├─> CPU engine
//                                                                  └─> CUDA engine
//
// This is the ONLY way the engine should read coordinates. Synthetic, CTC and
// ISBI data all arrive through load_sequence(), so the code being benchmarked
// is identical whichever dataset is loaded.
//
// What you get
// ------------
// Ground-truth positions only. Add measurement noise in the engine (it's the
// σ slider). Arrays are structure-of-arrays, sorted by (frame, true_id):
//
//   frame t is indices [offsets[t], offsets[t+1]) of x, y and true_id
//
// Tracks can have gaps (a missing detection inside [begin, end]); the engine
// should treat that like a dropped frame (predict without update).
//
// Usage
// -----
//   #include <enkf/seq_loader.hpp>
//
//   enkf::Sequence seq = enkf::load_sequence("data/hela01");   // throws on error
//   for (uint32_t t = 0; t < seq.num_frames; ++t) {
//       enkf::FrameView f = seq.frame(t);
//       for (size_t i = 0; i < f.count; ++i) {
//           // f.x[i], f.y[i], f.true_id[i]
//       }
//   }
//
//   // Synthetic load multiplier: kx * ky shifted copies side by side.
//   enkf::Sequence big = enkf::tile_sequence(seq, 4, 4);   // 16x the tracks
//
// GPU-resident upload (once at startup, nothing per frame):
//
//   uint64_t* d_off; float *d_x, *d_y; int32_t* d_id;
//   cudaMalloc(&d_off, seq.offsets.size() * sizeof(uint64_t));
//   cudaMalloc(&d_x,   seq.num_dets() * sizeof(float));   // same for d_y, d_id
//   cudaMemcpy(d_off, seq.offsets.data(), seq.offsets.size() * sizeof(uint64_t),
//              cudaMemcpyHostToDevice);
//   cudaMemcpy(d_x, seq.x.data(), seq.num_dets() * sizeof(float),
//              cudaMemcpyHostToDevice);                    // same for y, true_id
//   // A kernel for frame t reads d_off[t] and d_off[t+1] itself.
//   // Size per-frame buffers with seq.max_frame_count().
//
// Checking both sides agree
// -------------------------
// enkf::checksum() matches seqio.checksum() in Python bit for bit. The
// seq_info tool prints it; compare with the line validate_seq.py prints.
//
// Requires C++17. Assumes a little-endian host (x86 and every NVIDIA host
// platform are); load_sequence() checks and throws otherwise.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace enkf {

inline constexpr uint32_t kFormatVersion = 1;
inline constexpr char kMagic[4] = {'E', 'N', 'K', 'F'};
inline constexpr size_t kHeaderBytes = 32;

// One line of tracks.txt (CTC man_track.txt format).
struct Track {
    int32_t label;   // L: equals true_id in the detection arrays
    int32_t begin;   // B: first frame
    int32_t end;     // E: last frame (inclusive)
    int32_t parent;  // P: parent label, 0 if none
};

// Non-owning view of one frame's detections.
struct FrameView {
    const float* x;
    const float* y;
    const int32_t* true_id;
    size_t count;  // number of detections in this frame
    size_t first;  // index of the first detection in the global arrays
};

struct Sequence {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t num_frames = 0;
    std::vector<uint64_t> offsets;  // size num_frames + 1
    std::vector<float> x;           // size num_dets
    std::vector<float> y;
    std::vector<int32_t> true_id;
    std::vector<Track> tracks;      // sorted by label

    size_t num_dets() const { return x.size(); }

    FrameView frame(uint32_t t) const {
        if (t >= num_frames) throw std::out_of_range("enkf::Sequence::frame: t out of range");
        const size_t a = static_cast<size_t>(offsets[t]);
        const size_t b = static_cast<size_t>(offsets[t + 1]);
        return FrameView{x.data() + a, y.data() + a, true_id.data() + a, b - a, a};
    }

    size_t max_frame_count() const {
        size_t m = 0;
        for (uint32_t t = 0; t < num_frames; ++t)
            m = std::max(m, static_cast<size_t>(offsets[t + 1] - offsets[t]));
        return m;
    }

    int32_t max_label() const {
        int32_t m = 0;
        for (const Track& tr : tracks) m = std::max(m, tr.label);
        return m;
    }
};

namespace detail {

inline bool host_is_little_endian() {
    const uint16_t one = 1;
    unsigned char b;
    std::memcpy(&b, &one, 1);
    return b == 1;
}

template <typename T>
void read_exact(std::ifstream& f, T* dst, size_t count, const std::string& path, const char* what) {
    const auto bytes = static_cast<std::streamsize>(count * sizeof(T));
    if (bytes > 0 && !f.read(reinterpret_cast<char*>(dst), bytes))
        throw std::runtime_error(path + ": truncated while reading " + what);
}

inline uint64_t weighted_sum_u32(const void* data, size_t n) {
    uint64_t s = 0;
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) {
        uint32_t v;
        std::memcpy(&v, p + 4 * i, 4);
        s += static_cast<uint64_t>(i + 1) * v;  // wraps mod 2^64 by design
    }
    return s;
}

inline std::vector<Track> read_tracks(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(path + ": cannot open");
    std::vector<Track> out;
    std::string line;
    size_t lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::istringstream ss(line);
        long long l, b, e, p;
        if (!(ss >> l >> b >> e >> p))
            throw std::runtime_error(path + ":" + std::to_string(lineno) + ": expected 'L B E P'");
        out.push_back(Track{static_cast<int32_t>(l), static_cast<int32_t>(b),
                            static_cast<int32_t>(e), static_cast<int32_t>(p)});
    }
    std::sort(out.begin(), out.end(),
              [](const Track& a, const Track& b) { return a.label < b.label; });
    return out;
}

}  // namespace detail

// Load a sequence directory. Throws std::runtime_error with a message naming
// the file and the problem. Checks structure (magic, version, size, offsets);
// run validate_seq.py for the full semantic checks.
inline Sequence load_sequence(const std::string& dir) {
    if (!detail::host_is_little_endian())
        throw std::runtime_error("enkf::load_sequence: big-endian hosts are not supported");

    const std::string path = dir + "/detections.bin";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error(path + ": cannot open");
    const auto file_size = static_cast<uint64_t>(f.tellg());
    f.seekg(0);

    char magic[4];
    uint32_t version, num_frames, width, height, reserved;
    uint64_t num_dets;
    detail::read_exact(f, magic, 4, path, "header");
    detail::read_exact(f, &version, 1, path, "header");
    detail::read_exact(f, &num_frames, 1, path, "header");
    detail::read_exact(f, &width, 1, path, "header");
    detail::read_exact(f, &height, 1, path, "header");
    detail::read_exact(f, &reserved, 1, path, "header");
    detail::read_exact(f, &num_dets, 1, path, "header");

    if (std::memcmp(magic, kMagic, 4) != 0)
        throw std::runtime_error(path + ": bad magic, not an ENKF sequence file");
    if (version != kFormatVersion)
        throw std::runtime_error(path + ": format version " + std::to_string(version) +
                                 ", this loader reads " + std::to_string(kFormatVersion));
    const uint64_t expected = kHeaderBytes + 8ull * (num_frames + 1ull) + 12ull * num_dets;
    if (file_size != expected)
        throw std::runtime_error(path + ": size " + std::to_string(file_size) +
                                 " bytes, header implies " + std::to_string(expected));

    Sequence s;
    s.width = width;
    s.height = height;
    s.num_frames = num_frames;
    const size_t D = static_cast<size_t>(num_dets);
    s.offsets.resize(num_frames + 1);
    s.x.resize(D);
    s.y.resize(D);
    s.true_id.resize(D);
    detail::read_exact(f, s.offsets.data(), s.offsets.size(), path, "offsets");
    detail::read_exact(f, s.x.data(), D, path, "x");
    detail::read_exact(f, s.y.data(), D, path, "y");
    detail::read_exact(f, s.true_id.data(), D, path, "true_id");

    if (s.offsets.front() != 0 || s.offsets.back() != num_dets)
        throw std::runtime_error(path + ": offsets must start at 0 and end at num_dets");
    for (uint32_t t = 0; t < num_frames; ++t)
        if (s.offsets[t + 1] < s.offsets[t])
            throw std::runtime_error(path + ": offsets decrease at frame " + std::to_string(t));

    s.tracks = detail::read_tracks(dir + "/tracks.txt");
    return s;
}

// Synthetic load multiplier: place kx * ky copies of the sequence side by side
// in a grid. Copy c = cy * kx + cx is shifted by (cx * width, cy * height) and
// its labels by c * max_label(), so ids stay unique and sorted within frames
// and divisions keep pointing at the right parent. The result is a valid
// sequence in its own right (same motion statistics and density, kx*ky times
// the tracks), so the engine needs no special handling for it.
inline Sequence tile_sequence(const Sequence& s, uint32_t kx, uint32_t ky) {
    if (kx == 0 || ky == 0) throw std::invalid_argument("enkf::tile_sequence: kx, ky must be >= 1");
    const uint64_t copies = static_cast<uint64_t>(kx) * ky;
    const int64_t id_step = s.max_label();
    if (id_step * static_cast<int64_t>(copies) > std::numeric_limits<int32_t>::max())
        throw std::overflow_error("enkf::tile_sequence: labels would overflow int32");
    if (static_cast<uint64_t>(s.width) * kx > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(s.height) * ky > std::numeric_limits<uint32_t>::max())
        throw std::overflow_error("enkf::tile_sequence: image size would overflow");

    Sequence out;
    out.width = s.width * kx;
    out.height = s.height * ky;
    out.num_frames = s.num_frames;
    out.offsets.resize(s.num_frames + 1);
    const size_t D = s.num_dets() * copies;
    out.x.reserve(D);
    out.y.reserve(D);
    out.true_id.reserve(D);

    out.offsets[0] = 0;
    for (uint32_t t = 0; t < s.num_frames; ++t) {
        const FrameView f = s.frame(t);
        for (uint64_t c = 0; c < copies; ++c) {
            const float dx = static_cast<float>((c % kx) * s.width);
            const float dy = static_cast<float>((c / kx) * s.height);
            const auto did = static_cast<int32_t>(c * id_step);
            for (size_t i = 0; i < f.count; ++i) {
                out.x.push_back(f.x[i] + dx);
                out.y.push_back(f.y[i] + dy);
                out.true_id.push_back(f.true_id[i] + did);
            }
        }
        out.offsets[t + 1] = out.x.size();
    }

    out.tracks.reserve(s.tracks.size() * copies);
    for (uint64_t c = 0; c < copies; ++c) {
        const auto did = static_cast<int32_t>(c * id_step);
        for (const Track& tr : s.tracks)
            out.tracks.push_back(
                Track{tr.label + did, tr.begin, tr.end, tr.parent ? tr.parent + did : 0});
    }
    return out;
}

// 64-bit checksum, identical to seqio.checksum() in Python (see FORMAT.md).
inline uint64_t checksum(const Sequence& s) {
    uint64_t h = 0;
    uint64_t sum = 0;
    for (size_t i = 0; i < s.offsets.size(); ++i) sum += static_cast<uint64_t>(i + 1) * s.offsets[i];
    h = h * 1000003ull + sum;
    h = h * 1000003ull + detail::weighted_sum_u32(s.x.data(), s.x.size());
    h = h * 1000003ull + detail::weighted_sum_u32(s.y.data(), s.y.size());
    h = h * 1000003ull + detail::weighted_sum_u32(s.true_id.data(), s.true_id.size());
    return h;
}

}  // namespace enkf
