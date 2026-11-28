// enkf_gui: the live demo.
//
// Plays a sequence and runs the tracker frame by frame, drawing each cell's
// trail as the filter produces it, over the real microscope video when there
// is one. All the logic lives in demo.hpp (tested without a window); this
// file is the window, the controls and the drawing.
//
// Usage (from the repository root):
//   build/bin/enkf_gui                  opens data/hela01 if present, else the first sequence in data/
//   build/bin/enkf_gui data/syn_small   opens that sequence
//   build/bin/enkf_gui path/to/data     lists the sequences in that folder
//
// Mouse: left-click a cell to show its ensemble; scroll to zoom; right-drag to pan.
// Keys:  Space play/pause, Right arrow step, R restart, F fit view.

#include <enkf/gui/demo.hpp>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <GLFW/glfw3.h>  // also brings in the system OpenGL header

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using enkf::gui::Backend;
using enkf::gui::Demo;
using enkf::gui::DemoSettings;

namespace {

// ---------------------------------------------------------------------------
// Display options (pure drawing; the Demo doesn't need to know about them)
// ---------------------------------------------------------------------------
struct ViewOptions {
    bool show_video = true;
    bool show_trails = true;
    bool fade_trails = true;
    bool show_tentative = false;
    bool show_measurements = true;
    bool show_truth = false;
    bool show_ensemble = true;
    bool show_ended = true;  // with persistent trails: keep drawing tracks that ended (dimmed)
    float point_radius = 3.5f;
    float trail_width = 1.6f;
};

struct Playback {
    bool playing = false;
    bool loop = true;
    bool unlimited = false;  // step every rendered frame, no vsync
    float fps = 10.0f;
    double last_step = 0.0;
};

struct ViewTransform {
    float zoom = 1.0f;     // on top of fit-to-window
    ImVec2 pan{0, 0};      // screen px
};

// Grayscale frame -> RGBA OpenGL texture (RGBA works on every GL profile).
class FrameTexture {
public:
    // Call before the OpenGL context is destroyed (not from a destructor,
    // which would run after glfwTerminate()).
    void release() {
        if (tex_) glDeleteTextures(1, &tex_);
        tex_ = 0;
    }
    void upload(const uint8_t* gray, uint32_t w, uint32_t h) {
        rgba_.resize(static_cast<size_t>(w) * h * 4);
        for (size_t i = 0, n = static_cast<size_t>(w) * h; i < n; ++i) {
            rgba_[4 * i + 0] = rgba_[4 * i + 1] = rgba_[4 * i + 2] = gray[i];
            rgba_[4 * i + 3] = 255;
        }
        if (!tex_) glGenTextures(1, &tex_);
        glBindTexture(GL_TEXTURE_2D, tex_);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, static_cast<GLsizei>(w), static_cast<GLsizei>(h), 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, rgba_.data());
        w_ = w;
        h_ = h;
    }
    bool valid() const { return tex_ != 0; }
    ImTextureID id() const { return (ImTextureID)(intptr_t)tex_; }

private:
    GLuint tex_ = 0;
    uint32_t w_ = 0, h_ = 0;
    std::vector<uint8_t> rgba_;
};

ImU32 color_u32(uint32_t uid, int alpha) {
    const enkf::gui::RGB8 c = enkf::gui::uid_color(uid);
    return IM_COL32(c.r, c.g, c.b, alpha);
}

std::string short_name(const std::string& path) { return fs::path(path).filename().string(); }

// Pick the folder and sequence to open from the command line.
void resolve_paths(int argc, char** argv, std::string& data_dir, std::string& seq_dir) {
    data_dir = "data";
    seq_dir.clear();
    if (argc > 1) {
        const fs::path p(argv[1]);
        if (fs::exists(p / "detections.bin")) {
            seq_dir = p.string();
            data_dir = p.has_parent_path() ? p.parent_path().string() : ".";
        } else {
            data_dir = p.string();
        }
    }
    // Launched from somewhere else (e.g. double-clicking the .exe in
    // build/bin/Release)? Look for a data folder above the executable.
    std::error_code ec;
    if (seq_dir.empty() && Demo::list_sequences(data_dir).empty() && argc > 0) {
        fs::path dir = fs::absolute(fs::path(argv[0]), ec).parent_path();
        for (int up = 0; up < 5 && !dir.empty(); ++up, dir = dir.parent_path()) {
            if (!Demo::list_sequences((dir / "data").string()).empty()) {
                data_dir = (dir / "data").string();
                break;
            }
            if (dir == dir.parent_path()) break;
        }
    }
    if (seq_dir.empty()) {
        const auto seqs = Demo::list_sequences(data_dir);
        for (const auto& s : seqs)
            if (short_name(s) == "hela01") seq_dir = s;
        if (seq_dir.empty() && !seqs.empty()) seq_dir = seqs.front();
    }
}

// ---------------------------------------------------------------------------
// The control panel. Edits `ui` (the requested settings) and the view state.
// ---------------------------------------------------------------------------
struct PanelState {
    std::vector<std::string> sequences;
    int seq_index = -1;
    int ensemble_edit = 64;   // committed when the slider is released (rebuild)
    int tile_edit = 1;        // committed when the slider is released (rebuild)
    int frame_edit = 0;       // seek happens when the slider is released
    bool r_follows_sigma = true;
    std::string message;
};

void draw_panel(Demo& demo, DemoSettings& ui, ViewOptions& vo, Playback& pb, ViewTransform& vt,
                PanelState& ps, uint32_t& selected, const std::string& data_dir, bool& open_request) {
    // ---- Dataset ----
    if (ImGui::CollapsingHeader("Dataset", ImGuiTreeNodeFlags_DefaultOpen)) {
        const std::string current = ps.seq_index >= 0 ? short_name(ps.sequences[ps.seq_index]) : "(none)";
        if (ImGui::BeginCombo("sequence", current.c_str())) {
            for (int i = 0; i < static_cast<int>(ps.sequences.size()); ++i) {
                const bool sel = i == ps.seq_index;
                if (ImGui::Selectable(short_name(ps.sequences[i]).c_str(), sel) && !sel) {
                    ps.seq_index = i;
                    open_request = true;
                }
                if (sel) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        if (ImGui::Button("Rescan data folder")) ps.sequences = Demo::list_sequences(data_dir);
        if (demo.is_open()) {
            const auto& s = demo.base_sequence();
            ImGui::Text("%u x %u px, %u frames, %zu tracks in file", s.width, s.height, s.num_frames,
                        s.tracks.size());
            if (demo.frames().empty()) ImGui::TextDisabled("%s", demo.frames_note().c_str());
            else ImGui::Text("video: %u frames", demo.frames().count());
        }
    }

    // ---- Playback ----
    if (ImGui::CollapsingHeader("Playback", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button(pb.playing ? "Pause" : "Play", ImVec2(70, 0))) pb.playing = !pb.playing;
        ImGui::SameLine();
        if (ImGui::Button("Step")) {
            pb.playing = false;
            demo.step();
        }
        ImGui::SameLine();
        if (ImGui::Button("Restart")) {
            demo.restart();
            selected = 0;
        }
        // Seeking replays the tracker from frame 0, so it happens when the
        // slider is released, not on every tick of the drag.
        const int last = std::max(0, static_cast<int>(demo.num_frames()) - 1);
        ImGui::SliderInt("frame", &ps.frame_edit, 0, last);
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            pb.playing = false;
            demo.seek(static_cast<uint32_t>(ps.frame_edit));
        } else if (!ImGui::IsItemActive()) {
            ps.frame_edit = static_cast<int>(std::max<int64_t>(demo.frame(), 0));
        }
        ImGui::SliderFloat("playback fps", &pb.fps, 1.0f, 60.0f, "%.0f");
        if (ImGui::Checkbox("as fast as possible", &pb.unlimited)) glfwSwapInterval(pb.unlimited ? 0 : 1);
        ImGui::SameLine();
        ImGui::Checkbox("loop", &pb.loop);
    }

    // ---- Detector ----
    if (ImGui::CollapsingHeader("Detector (input noise)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("noise sigma", &ui.det.sigma, 0.0f, 8.0f, "%.2f px");
        ImGui::SliderFloat("dropout", &ui.det.dropout, 0.0f, 0.5f, "%.2f");
        int seed = static_cast<int>(ui.det.seed);
        if (ImGui::InputInt("noise seed", &seed)) ui.det.seed = static_cast<uint64_t>(std::max(0, seed));
    }

    // ---- Filter ----
    if (ImGui::CollapsingHeader("Filter", ImGuiTreeNodeFlags_DefaultOpen)) {
        int filter = ui.trk.filter == enkf::FilterKind::EnKF ? 0 : 1;
        const char* filters[] = {"EnKF", "exact KF (CV only)"};
        if (ImGui::Combo("filter", &filter, filters, 2)) {
            ui.trk.filter = filter == 0 ? enkf::FilterKind::EnKF : enkf::FilterKind::KF;
            if (ui.trk.filter == enkf::FilterKind::KF) ui.backend = Backend::CPU;
        }
        const bool kf = ui.trk.filter == enkf::FilterKind::KF;
        ImGui::BeginDisabled(kf);
        int model = ui.trk.model == enkf::MotionModel::CT ? 0 : 1;
        const char* models[] = {"coordinated turn (CT)", "constant velocity (CV)"};
        if (ImGui::Combo("motion model", &model, models, 2))
            ui.trk.model = model == 0 ? enkf::MotionModel::CT : enkf::MotionModel::CV;
        ImGui::SliderInt("ensemble size", &ps.ensemble_edit, 4, ui.backend == Backend::HybridWarp ? 128 : 512);
        if (ImGui::IsItemDeactivatedAfterEdit()) ui.trk.ensemble_size = ps.ensemble_edit;
        ImGui::EndDisabled();

        ImGui::Checkbox("filter R follows noise sigma", &ps.r_follows_sigma);
        if (ps.r_follows_sigma) ui.trk.filter_sigma = std::max(0.05f, ui.det.sigma);
        ImGui::BeginDisabled(ps.r_follows_sigma);
        ImGui::SliderFloat("assumed sigma (R)", &ui.trk.filter_sigma, 0.05f, 8.0f, "%.2f px");
        ImGui::EndDisabled();
        ImGui::SliderFloat("accel std (Q)", &ui.trk.accel_std, 0.005f, 2.0f, "%.3f",
                           ImGuiSliderFlags_Logarithmic);
        ImGui::BeginDisabled(kf || ui.trk.model == enkf::MotionModel::CV);
        ImGui::SliderFloat("turn noise (Q)", &ui.trk.turn_noise, 0.0f, 0.05f, "%.4f");
        ImGui::EndDisabled();
        ImGui::SliderFloat("gate", &ui.trk.gate, 1.0f, 30.0f, "%.1f");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Mahalanobis gate. 9.21 = 99%% of correct matches pass.");
        ImGui::SliderFloat("recovery gate", &ui.trk.recover_gate, 0.0f, 80.0f, ui.trk.recover_gate > 0 ? "%.0f" : "off");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("A confirmed track that found nothing in the normal gate gets a second,\n"
                              "wider look before unclaimed points start new tracks. Stops cells\n"
                              "that move unexpectedly from losing their track. 0 = off.");
        ImGui::SliderInt("max misses", &ui.trk.max_misses, 1, 15);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Frames a confirmed track may coast without a measurement before it's deleted.");
        if (demo.is_open()) {
            const enkf::MotionFit& f = demo.motion_fit();
            if (ImGui::Button("Use real-cell settings (fit Q to this data)")) ui = demo.real_cell_settings(ui);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Constant-velocity model, with accel std and new-track velocity spread\n"
                                  "estimated from this sequence's annotated tracks.");
            ImGui::TextDisabled("fitted: accel std %.3f, velocity spread %.2f px/frame", f.accel_std, f.init_vel_std);
        }
    }

    // ---- Performance ----
    if (ImGui::CollapsingHeader("Performance", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::BeginCombo("backend", enkf::gui::to_string(ui.backend))) {
            if (ImGui::Selectable(enkf::gui::to_string(Backend::CPU), ui.backend == Backend::CPU) &&
                ui.backend != Backend::CPU) {
                ui.backend = Backend::CPU;
                pb.playing = false;
            }
            const bool cuda_available = Demo::cuda_available();
            const bool warp_settings = ui.trk.filter == enkf::FilterKind::EnKF && ui.trk.ensemble_size <= 128;
            ImGui::BeginDisabled(!cuda_available || !warp_settings);
            if (ImGui::Selectable(enkf::gui::to_string(Backend::HybridWarp), ui.backend == Backend::HybridWarp) &&
                ui.backend != Backend::HybridWarp) {
                ui.backend = Backend::HybridWarp;
                pb.playing = false;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                if (!cuda_available) ImGui::SetTooltip("Requires a CUDA build and a usable NVIDIA GPU.");
                else if (!warp_settings) ImGui::SetTooltip("Select EnKF with at most 128 members.");
            }
            ImGui::EndDisabled();
            ImGui::EndCombo();
        }
        ImGui::SliderInt("CPU threads", &ui.trk.threads, 1, Demo::max_threads());
        ImGui::SliderInt("load multiplier (N x N)", &ps.tile_edit, 1, 10);
        if (ImGui::IsItemDeactivatedAfterEdit()) ui.tile = ps.tile_edit;
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Runs N x N copies of the sequence. The view shows one copy;\n"
                              "the tracker processes all of them.");
    }

    // ---- Display ----
    if (ImGui::CollapsingHeader("Display", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("video", &vo.show_video);
        ImGui::SameLine();
        ImGui::Checkbox("trails", &vo.show_trails);
        bool persist = demo.persist_trails();
        if (ImGui::Checkbox("keep trails (don't disappear)", &persist)) demo.set_persist_trails(persist);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Keeps every track's whole path for the run.\n"
                              "A path that changes color partway is where the tracker lost\n"
                              "a cell and started a new track, or swapped two cells.");
        // Trail length and fade only matter when trails disappear.
        ImGui::BeginDisabled(persist);
        int trail = demo.trail_len();
        if (ImGui::SliderInt("trail length", &trail, 2, 80)) demo.set_trail_len(trail);
        ImGui::Checkbox("fade", &vo.fade_trails);
        ImGui::EndDisabled();
        if (persist) {
            ImGui::SameLine();
            ImGui::Checkbox("show ended tracks", &vo.show_ended);
        }
        ImGui::Checkbox("measurements", &vo.show_measurements);
        ImGui::SameLine();
        ImGui::Checkbox("truth", &vo.show_truth);
        ImGui::SameLine();
        ImGui::Checkbox("tentative", &vo.show_tentative);
        ImGui::Checkbox("ensemble of selected cell", &vo.show_ensemble);
        ImGui::SliderFloat("point size", &vo.point_radius, 1.0f, 8.0f, "%.1f");
        if (ImGui::Button("Fit view (F)")) vt = ViewTransform();
    }

    // ---- Stats ----
    if (ImGui::CollapsingHeader("Stats", ImGuiTreeNodeFlags_DefaultOpen) && demo.is_open()) {
        const enkf::gui::DemoStats& st = demo.stats();
        ImGui::Text("%s, %d thread(s)", demo.tracker().name().c_str(), demo.tracker().threads());
        ImGui::Text("tracker time per frame (avg of last %zu):", Demo::kAvgWindow);
        ImGui::Text("  predict %.3f  match %.3f ms", st.avg.predict_ms, st.avg.match_ms);
        ImGui::Text("  update  %.3f  manage %.3f ms", st.avg.update_ms, st.avg.manage_ms);
        ImGui::Text("  total   %.3f ms", st.avg.total());
        if (!st.total_history.empty()) {
            float hi = 0;
            for (float v : st.total_history) hi = std::max(hi, v);
            ImGui::PlotLines("##ms", st.total_history.data(), static_cast<int>(st.total_history.size()), 0,
                             "ms per frame", 0.0f, hi * 1.1f + 1e-3f, ImVec2(-1, 60));
        }
        ImGui::Separator();
        ImGui::Text("processing %zu cells, %zu tracks (all copies)", st.dets_total, st.tracks_total);
        if (demo.tracker().threads() > 1 && st.dets_total < 3000)
            ImGui::TextWrapped("Few cells: thread start-up costs outweigh the work, so more threads "
                               "can be slower. Raise the load multiplier to see the speedup.");
        ImGui::Text("in view: %zu cells, %zu points, %zu confirmed", st.true_cells, st.measurements, st.confirmed);
        ImGui::Separator();
        const enkf::GradeSummary& g = st.grade;
        ImGui::Text("accuracy since restart (%zu frames):", g.frames);
        ImGui::Text("  raw measurements  %.3f px", g.raw_rmse);
        ImGui::Text("  filter estimates  %.3f px (%.0f%%)", g.matched_rmse,
                    g.raw_rmse > 0 ? 100.0 * g.matched_rmse / g.raw_rmse : 0.0);
        ImGui::Text("  ID switches %zu, coverage %.1f%%", g.id_switches, 100.0 * g.coverage);
        ImGui::Text("  tracks started %zu, cells appeared %zu", g.new_tracks, g.new_cells);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("After the first frame. Ideally about equal: extra started tracks\n"
                              "mean cells were lost and picked up again as new tracks.");
    }

    if (!ps.message.empty()) {
        ImGui::Separator();
        ImGui::TextWrapped("%s", ps.message.c_str());
    }
    ImGui::Separator();
    ImGui::TextDisabled("Click a cell: ensemble. Scroll: zoom. Right-drag: pan.");
    ImGui::TextDisabled("Space: play/pause. Right: step. R: restart. F: fit.");
}

// ---------------------------------------------------------------------------
// The cell view
// ---------------------------------------------------------------------------
void draw_view(const Demo& demo, const ViewOptions& vo, ViewTransform& vt, FrameTexture& tex,
               uint32_t& selected) {
    const ImVec2 cpos = ImGui::GetCursorScreenPos();
    ImVec2 csize = ImGui::GetContentRegionAvail();
    csize.x = std::max(csize.x, 50.0f);
    csize.y = std::max(csize.y, 50.0f);
    ImGui::InvisibleButton("canvas", csize, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    ImGuiIO& io = ImGui::GetIO();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 cmax(cpos.x + csize.x, cpos.y + csize.y);
    dl->AddRectFilled(cpos, cmax, IM_COL32(14, 14, 18, 255));
    if (!demo.is_open()) {
        dl->AddText(ImVec2(cpos.x + 20, cpos.y + 20), IM_COL32(220, 220, 220, 255),
                    "No sequence open. Build datasets with: python scripts/make_datasets.py");
        return;
    }

    // Image space: pixel centers at integers, so the image covers [-0.5, W-0.5].
    const float W = static_cast<float>(demo.view_width());
    const float H = static_cast<float>(demo.view_height());
    const float fit = std::min(csize.x / W, csize.y / H);
    float scale = fit * vt.zoom;
    ImVec2 origin(cpos.x + 0.5f * (csize.x - W * scale) + vt.pan.x,
                  cpos.y + 0.5f * (csize.y - H * scale) + vt.pan.y);
    auto to_screen = [&](float x, float y) { return ImVec2(origin.x + (x + 0.5f) * scale, origin.y + (y + 0.5f) * scale); };
    auto to_image = [&](ImVec2 p) { return ImVec2((p.x - origin.x) / scale - 0.5f, (p.y - origin.y) / scale - 0.5f); };

    // Zoom about the mouse, pan with right-drag.
    if (hovered && io.MouseWheel != 0.0f) {
        const ImVec2 before = to_image(io.MousePos);
        vt.zoom = std::clamp(vt.zoom * std::pow(1.15f, io.MouseWheel), 0.2f, 60.0f);
        scale = fit * vt.zoom;
        origin = ImVec2(cpos.x + 0.5f * (csize.x - W * scale) + vt.pan.x,
                        cpos.y + 0.5f * (csize.y - H * scale) + vt.pan.y);
        const ImVec2 after = to_screen(before.x, before.y);
        vt.pan.x += io.MousePos.x - after.x;
        vt.pan.y += io.MousePos.y - after.y;
        origin.x += io.MousePos.x - after.x;
        origin.y += io.MousePos.y - after.y;
    }
    if (active && ImGui::IsMouseDragging(ImGuiMouseButton_Right)) {
        vt.pan.x += io.MouseDelta.x;
        vt.pan.y += io.MouseDelta.y;
        origin.x += io.MouseDelta.x;
        origin.y += io.MouseDelta.y;
    }
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
        const ImVec2 p = to_image(io.MousePos);
        selected = demo.pick(p.x, p.y, 12.0f / scale + 2.0f);
    }

    dl->PushClipRect(cpos, cmax, true);

    // Video
    if (vo.show_video && demo.image() && tex.valid())
        dl->AddImage(tex.id(), to_screen(-0.5f, -0.5f), to_screen(W - 0.5f, H - 0.5f));
    else
        dl->AddRect(to_screen(-0.5f, -0.5f), to_screen(W - 0.5f, H - 0.5f), IM_COL32(70, 70, 80, 255));

    const auto t = static_cast<uint32_t>(std::max<int64_t>(demo.frame(), 0));
    const float r = vo.point_radius;

    // Truth (grey dots), first tile only
    if (vo.show_truth && demo.frame() >= 0) {
        const enkf::FrameView f = demo.sequence().frame(t);
        for (size_t i = 0; i < f.count; ++i)
            if (demo.in_view(f.x[i], f.y[i]))
                dl->AddCircleFilled(to_screen(f.x[i], f.y[i]), r * 0.6f, IM_COL32(150, 150, 150, 200), 8);
    }

    // Trails
    if (vo.show_trails) {
        const float len = static_cast<float>(demo.trail_len());
        const bool persist = demo.persist_trails();
        for (const auto& kv : demo.trails()) {
            const enkf::gui::Trail& tr = kv.second;
            if (!tr.confirmed && !vo.show_tentative) continue;
            const bool ended = !tr.active_at(demo.frame());
            if (persist && ended && !vo.show_ended) continue;
            for (size_t k = 1; k < tr.pts.size(); ++k) {
                const auto& a = tr.pts[k - 1];
                const auto& b = tr.pts[k];
                if (b.frame != a.frame + 1) continue;
                int alpha;
                if (persist) {
                    alpha = ended ? 90 : 220;  // ended paths stay, dimmed
                } else {
                    const float age = static_cast<float>(t - b.frame);
                    alpha = vo.fade_trails ? static_cast<int>(235.0f * (1.0f - age / len)) : 220;
                }
                if (alpha <= 0) continue;
                dl->AddLine(to_screen(a.x, a.y), to_screen(b.x, b.y), color_u32(kv.first, alpha),
                            persist && ended ? vo.trail_width * 0.8f : vo.trail_width);
            }
        }
    }

    // Measurements (white x): unlabeled, as the tracker sees them
    if (vo.show_measurements) {
        const enkf::Measurements& m = demo.measurements();
        const float s = std::max(2.0f, r * 0.8f);
        for (size_t j = 0; j < m.size(); ++j) {
            if (!demo.in_view(m.x[j], m.y[j])) continue;
            const ImVec2 c = to_screen(m.x[j], m.y[j]);
            dl->AddLine(ImVec2(c.x - s, c.y - s), ImVec2(c.x + s, c.y + s), IM_COL32(255, 255, 255, 200), 1.0f);
            dl->AddLine(ImVec2(c.x - s, c.y + s), ImVec2(c.x + s, c.y - s), IM_COL32(255, 255, 255, 200), 1.0f);
        }
    }

    // Current track estimates
    for (const enkf::TrackView& v : demo.tracker().tracks()) {
        if (!demo.in_view(v.x, v.y)) continue;
        const ImVec2 c = to_screen(v.x, v.y);
        if (v.status == enkf::TrackStatus::Confirmed) {
            dl->AddCircleFilled(c, r, color_u32(v.uid, 255), 12);
            dl->AddCircle(c, r, IM_COL32(255, 255, 255, 160), 12, 1.0f);
        } else if (vo.show_tentative) {
            dl->AddCircle(c, r, color_u32(v.uid, 200), 12, 1.0f);
        }
    }

    // Selected track: ensemble members and a 2-sigma ellipse
    if (selected) {
        std::vector<float> xs, ys;
        const enkf::TrackView* sel = nullptr;
        for (const enkf::TrackView& v : demo.tracker().tracks())
            if (v.uid == selected) sel = &v;
        if (!sel) {
            selected = 0;  // the track ended
        } else {
            const ImVec2 c = to_screen(sel->x, sel->y);
            dl->AddCircle(c, r + 5.0f, IM_COL32(255, 255, 255, 255), 24, 2.0f);
            char label[64];
            std::snprintf(label, sizeof label, "track %u", sel->uid);
            dl->AddText(ImVec2(c.x + r + 8, c.y - 8), IM_COL32(255, 255, 255, 255), label);
            if (vo.show_ensemble && demo.members(selected, xs, ys) && xs.size() >= 2) {
                double mx = 0, my = 0;
                for (size_t i = 0; i < xs.size(); ++i) { mx += xs[i]; my += ys[i]; }
                mx /= xs.size();
                my /= ys.size();
                double cxx = 0, cxy = 0, cyy = 0;
                for (size_t i = 0; i < xs.size(); ++i) {
                    const double dx = xs[i] - mx, dy = ys[i] - my;
                    cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
                    dl->AddCircleFilled(to_screen(xs[i], ys[i]), 1.8f, color_u32(sel->uid, 170), 6);
                }
                const double n1 = static_cast<double>(xs.size() - 1);
                cxx /= n1; cxy /= n1; cyy /= n1;
                // Eigen-decomposition of the 2x2 covariance for the ellipse axes.
                const double tr = cxx + cyy, det = cxx * cyy - cxy * cxy;
                const double disc = std::sqrt(std::max(0.0, 0.25 * tr * tr - det));
                const double l1 = 0.5 * tr + disc, l2 = std::max(0.0, 0.5 * tr - disc);
                const double ang = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
                ImVec2 pts[48];
                for (int k = 0; k < 48; ++k) {
                    const double a = 6.283185307179586 * k / 48.0;
                    const double ex = 2.0 * std::sqrt(l1) * std::cos(a), ey = 2.0 * std::sqrt(l2) * std::sin(a);
                    pts[k] = to_screen(static_cast<float>(mx + ex * std::cos(ang) - ey * std::sin(ang)),
                                       static_cast<float>(my + ex * std::sin(ang) + ey * std::cos(ang)));
                }
                dl->AddPolyline(pts, 48, IM_COL32(255, 255, 255, 220), ImDrawFlags_Closed, 1.5f);
            }
        }
    }

    // Overlay text
    char info[256];
    std::snprintf(info, sizeof info, "%s   frame %lld / %u   sigma %.2f px   tracker %.2f ms/frame",
                  short_name(demo.seq_dir()).c_str(), static_cast<long long>(demo.frame()),
                  demo.num_frames() ? demo.num_frames() - 1 : 0, demo.settings().det.sigma,
                  demo.stats().avg.total());
    dl->AddRectFilled(ImVec2(cpos.x, cpos.y), ImVec2(cpos.x + 560, cpos.y + 22), IM_COL32(0, 0, 0, 150));
    dl->AddText(ImVec2(cpos.x + 8, cpos.y + 4), IM_COL32(235, 235, 235, 255), info);

    dl->PopClipRect();
}

void glfw_error(int code, const char* desc) { std::fprintf(stderr, "GLFW error %d: %s\n", code, desc); }

}  // namespace

int main(int argc, char** argv) {
    std::string data_dir, seq_dir;
    resolve_paths(argc, argv, data_dir, seq_dir);

    glfwSetErrorCallback(glfw_error);
    if (!glfwInit()) return 1;
#if defined(__APPLE__)
    const char* glsl_version = "#version 150";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#else
    const char* glsl_version = "#version 130";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);
#endif
    GLFWwindow* window = glfwCreateWindow(1600, 950, "EnKF cell tracking - live demo", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;  // don't write imgui.ini next to the exe
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init(glsl_version);

    // ---- state ----
    Demo demo;
    DemoSettings ui;           // what the controls request
    ui.det.sigma = 2.0f;
    ui.trk.filter_sigma = 2.0f;
    ui.trk.threads = Demo::max_threads();
    ViewOptions vo;
    Playback pb;
    ViewTransform vt;
    FrameTexture tex;
    PanelState ps;
    uint32_t selected = 0;
    int64_t uploaded_frame = -2;
    ps.sequences = Demo::list_sequences(data_dir);
    ps.ensemble_edit = ui.trk.ensemble_size;
    ps.tile_edit = ui.tile;

    auto open_sequence = [&](const std::string& dir) {
        std::string err;
        if (!demo.open(dir, ui, &err)) {
            ps.message = "Couldn't open " + dir + ": " + err;
            return;
        }
        ps.message.clear();
        if (demo.real_data()) {
            // Real cells: switch to settings fitted to this dataset.
            ui = demo.real_cell_settings(ui);
            demo.apply(ui);
            ps.message = "Real-cell data: using the CV model with motion noise fitted to this "
                         "dataset (Filter panel shows the values).";
        }
        for (int i = 0; i < static_cast<int>(ps.sequences.size()); ++i)
        {
            std::error_code ec;
            if (fs::equivalent(ps.sequences[i], dir, ec)) ps.seq_index = i;
        }
        vt = ViewTransform();
        selected = 0;
        uploaded_frame = -2;
        demo.step();  // show frame 0 right away
    };
    if (!seq_dir.empty()) open_sequence(seq_dir);
    else ps.message = "No sequences found in '" + data_dir + "'. Run: python scripts/make_datasets.py";

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        if (glfwGetWindowAttrib(window, GLFW_ICONIFIED)) {
            glfwWaitEventsTimeout(0.1);
            continue;
        }
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // Keyboard shortcuts (when no text field has focus)
        if (!ImGui::GetIO().WantTextInput && demo.is_open()) {
            if (ImGui::IsKeyPressed(ImGuiKey_Space)) pb.playing = !pb.playing;
            if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) { pb.playing = false; demo.step(); }
            if (ImGui::IsKeyPressed(ImGuiKey_R)) { demo.restart(); selected = 0; }
            if (ImGui::IsKeyPressed(ImGuiKey_F)) vt = ViewTransform();
        }

        // Playback timing: the tracker runs once per playback tick.
        const double now = glfwGetTime();
        if (pb.playing && demo.is_open() && (pb.unlimited || now - pb.last_step >= 1.0 / pb.fps)) {
            if (demo.at_end() && !pb.loop) pb.playing = false;
            else {
                demo.step();
                pb.last_step = now;
            }
        }

        // Upload the video frame when it changes.
        if (demo.is_open() && demo.frame() != uploaded_frame) {
            if (const uint8_t* img = demo.image()) tex.upload(img, demo.view_width(), demo.view_height());
            uploaded_frame = demo.frame();
        }

        // Layout: view on the left, controls on the right.
        const ImVec2 display = ImGui::GetIO().DisplaySize;
        const float panel_w = 400.0f;
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(display.x - panel_w, display.y));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::Begin("View", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                         ImGuiWindowFlags_NoBringToFrontOnFocus);
        draw_view(demo, vo, vt, tex, selected);
        ImGui::End();
        ImGui::PopStyleVar();

        ImGui::SetNextWindowPos(ImVec2(display.x - panel_w, 0));
        ImGui::SetNextWindowSize(ImVec2(panel_w, display.y));
        ImGui::Begin("Controls", nullptr, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse);
        bool open_request = false;
        draw_panel(demo, ui, vo, pb, vt, ps, selected, data_dir, open_request);
        ImGui::End();

        if (open_request && ps.seq_index >= 0) open_sequence(ps.sequences[ps.seq_index]);

        // Send changed settings to the demo (live update or rebuild).
        if (demo.is_open()) {
            const bool switched = ui.backend != demo.settings().backend;
            try {
                const enkf::gui::ApplyResult res = demo.apply(ui);
                if (res == enkf::gui::ApplyResult::Rebuilt) {
                    if (switched) {
                        selected = 0;
                        pb.playing = false;
                        ps.message = std::string(enkf::gui::to_string(demo.settings().backend)) +
                                     " replayed to the current frame. Press Play to resume.";
                    } else {
                        ps.message = "Rebuilt the tracker and replayed to the current frame.";
                    }
                    uploaded_frame = -2;
                }
            } catch (const std::exception& e) {
                ui = demo.settings();
                ps.ensemble_edit = ui.trk.ensemble_size;
                ps.tile_edit = ui.tile;
                pb.playing = false;
                ps.message = std::string("Couldn't apply settings: ") + e.what();
            }
        }

        ImGui::Render();
        int fw = 0, fh = 0;
        glfwGetFramebufferSize(window, &fw, &fh);
        glViewport(0, 0, fw, fh);
        glClearColor(0.05f, 0.05f, 0.07f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    tex.release();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
