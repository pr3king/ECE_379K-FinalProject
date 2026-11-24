#pragma once

#include <enkf/engine/config.hpp>
#include <enkf/engine/motion.hpp>

#include <cmath>
#include <limits>

namespace enkf {
namespace detail {

inline bool reflect(float& position, float& velocity, float side) {
    if (position >= 0.f && position < side) return false;
    float wrapped = std::fmod(position, 2.f * side);
    if (wrapped < 0.f) wrapped += 2.f * side;
    const bool flipped = wrapped >= side;
    position = flipped ? 2.f * side - wrapped : wrapped;
    if (position >= side) position = std::nextafter(side, 0.f);
    if (flipped) velocity = -velocity;
    return flipped;
}

template <class Model>
Sequence make_synthetic_sequence(uint32_t tracks, uint32_t frames, uint64_t seed) {
    if (!tracks || !frames || tracks > std::numeric_limits<int32_t>::max() ||
        frames > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("invalid synthetic track or frame count");

    constexpr uint32_t spacing = 30;
    const auto row = static_cast<uint32_t>(std::ceil(std::sqrt(tracks)));
    const TrackerConfig defaults;
    const MotionParams motion{defaults.accel_std, defaults.turn_noise, defaults.turn_persistence};
    Sequence seq;
    seq.width = seq.height = spacing * row;
    seq.num_frames = frames;
    if (tracks > seq.x.max_size() / frames || tracks > seq.true_id.max_size() / frames)
        throw std::length_error("synthetic sequence is too large");
    const size_t count = static_cast<size_t>(tracks) * frames;
    seq.x.resize(count);
    seq.y.resize(count);
    seq.true_id.resize(count);
    seq.tracks.resize(tracks);
    seq.offsets.resize(static_cast<size_t>(frames) + 1);
    for (size_t frame = 0; frame < seq.offsets.size(); ++frame) seq.offsets[frame] = frame * tracks;

    for (uint32_t i = 0; i < tracks; ++i) {
        const uint32_t uid = i + 1;
        const auto initial = normals4(philox_track(seed, 0, 0, kStreamBenchInitial, uid));
        float state[Model::N] = {spacing * (i % row + 0.5f) + initial.v[0],
                                 spacing * (i / row + 0.5f) + initial.v[1],
                                 1.5f * initial.v[2], 1.5f * initial.v[3]};
        if constexpr (Model::N == ModelCT::N) {
            const auto turn = normals2(philox_track(seed, 0, 1, kStreamBenchInitial, uid));
            state[4] = 0.05f * turn.x;
        }
        const auto label = static_cast<int32_t>(uid);
        seq.tracks[i] = {label, 0, static_cast<int32_t>(frames - 1), 0};
        for (uint32_t frame = 0; frame < frames; ++frame) {
            if (frame) {
                const auto noise = process_noise<Model>(philox_track(seed, frame, 0, kStreamBenchMotion, uid));
                propagate<Model>(state, noise, motion);
                const bool x_flipped = reflect(state[0], state[2], static_cast<float>(seq.width));
                const bool y_flipped = reflect(state[1], state[3], static_cast<float>(seq.height));
                if constexpr (Model::N == ModelCT::N) {
                    if (x_flipped != y_flipped) state[4] = -state[4];
                }
            }
            const size_t j = seq.offsets[frame] + i;
            seq.x[j] = state[0];
            seq.y[j] = state[1];
            seq.true_id[j] = label;
        }
    }
    return seq;
}

}  // namespace detail

inline Sequence synthetic_sequence(MotionModel model, uint32_t tracks, uint32_t frames, uint64_t seed) {
    if (model == MotionModel::CV) return detail::make_synthetic_sequence<ModelCV>(tracks, frames, seed);
    return detail::make_synthetic_sequence<ModelCT>(tracks, frames, seed);
}

}  // namespace enkf
