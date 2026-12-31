#pragma once
// Interactive 2D UMAP Amp Galaxy Navigator & K-Nearest-Neighbor (IDW) Latent Interpolator
// Pure uint32_t fb[800*480] rendering (works seamlessly with 100 to 5,000+ amps!).
//
// Features:
//   - Plots every amp in ModelBundle::presets at its (umap_x, umap_y) coordinate, colored by
//     Gain/Distortion (Cyan Clean -> Amber Edge -> Magenta Crunch -> Red High-Gain).
//   - [MORPH] mode: tap or drag ANYWHERE (even empty space!) to mix the K=6 nearest amps via
//     smooth Inverse-Distance-Weighted (IDW) interpolation, with glowing spider-web lines & live % bars!
//   - [SNAP] mode: taps lock onto the nearest real amp so you can A/B compare [UNIVERSAL | ORIG NAM]
//     live or assign that amp to any Kaoss Pad corner (TL/TR/BL/BR)!
//   - [+] / [-] / [FIT] zoom + [PAN] mode for zooming into dense clusters of 3,400+ amps!

#include "../dsp/model_format.hpp"
#include "../dsp/pedalboard.hpp"
#include "fb_gfx.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace nam3::ui {

class UmapAmpView {
public:
    static constexpr int MX = 14;
    static constexpr int MY = 100;
    static constexpr int MW = 532;
    static constexpr int MH = 328;

    static constexpr int SX = 554;
    static constexpr int SY = 100;
    static constexpr int SW = 232;
    static constexpr int SH = 328;

    static constexpr int K_NEIGHBORS = 6;

    struct NeighborBlend {
        int   preset_idx = -1;
        float weight = 0.0f;
    };

    enum ToolMode : int { TOOL_MORPH = 0, TOOL_SNAP = 1, TOOL_PAN = 2 };

    ToolMode tool_mode = TOOL_MORPH;
    float cursor_u = 0.5f;
    float cursor_v = 0.5f;
    int   snapped_idx = 0;
    int   num_blend = 0;
    float blended_out_trim = 1.0f;
    NeighborBlend blend[K_NEIGHBORS];

    void reset_view() noexcept {
        zoom_ = 1.0f;
        pan_u_ = 0.5f;
        pan_v_ = 0.5f;
    }

    void focus_preset(const ModelBundle& bundle, int idx) noexcept {
        if (idx < 0 || idx >= static_cast<int>(bundle.presets.size())) return;
        snapped_idx = idx;
        cursor_u = bundle.presets[static_cast<size_t>(idx)].umap_x;
        cursor_v = bundle.presets[static_cast<size_t>(idx)].umap_y;
        blended_out_trim = bundle.presets[static_cast<size_t>(idx)].out_trim;
        num_blend = 1;
        blend[0] = {idx, 1.0f};
    }

    // Compute K-NN IDW blend at (u, v) into `z_out` and return nearest preset index
    int evaluate_idw(const ModelBundle& bundle, float u, float v, std::vector<float>& z_out) noexcept {
        const size_t n = bundle.presets.size();
        if (n == 0) { num_blend = 0; return -1; }

        cursor_u = std::clamp(u, 0.0f, 1.0f);
        cursor_v = std::clamp(v, 0.0f, 1.0f);

        // Keep top K nearest presets via tiny fixed insertion array (zero heap alloc!)
        int best_idx[K_NEIGHBORS];
        float best_d2[K_NEIGHBORS];
        for (int k = 0; k < K_NEIGHBORS; ++k) { best_idx[k] = -1; best_d2[k] = 1e30f; }

        for (size_t i = 0; i < n; ++i) {
            const float dx = bundle.presets[i].umap_x - cursor_u;
            const float dy = bundle.presets[i].umap_y - cursor_v;
            const float d2 = dx * dx + dy * dy;
            if (d2 < best_d2[K_NEIGHBORS - 1]) {
                int pos = K_NEIGHBORS - 1;
                while (pos > 0 && d2 < best_d2[pos - 1]) {
                    best_d2[pos] = best_d2[pos - 1];
                    best_idx[pos] = best_idx[pos - 1];
                    --pos;
                }
                best_d2[pos] = d2;
                best_idx[pos] = static_cast<int>(i);
            }
        }

        const int nearest = best_idx[0];
        snapped_idx = nearest;

        if (tool_mode == TOOL_SNAP || best_d2[0] < 1e-6f) {
            num_blend = 1;
            blend[0] = {nearest, 1.0f};
            if (nearest >= 0) {
                z_out = bundle.presets[static_cast<size_t>(nearest)].z;
                blended_out_trim = bundle.presets[static_cast<size_t>(nearest)].out_trim;
            }
            return nearest;
        }

        // Smooth Gaussian-like IDW: w_i = 1 / (d2 + eps)^1.5 where eps scales gently with zoom
        const float eps = 0.00035f / std::max(1.0f, zoom_ * zoom_);
        float w_sum = 0.0f;
        num_blend = 0;
        for (int k = 0; k < K_NEIGHBORS; ++k) {
            if (best_idx[k] < 0) break;
            const float d = best_d2[k] + eps;
            const float w = 1.0f / (d * std::sqrt(d));
            blend[num_blend++] = {best_idx[k], w};
            w_sum += w;
        }

        const size_t E = bundle.header.emb_dim;
        z_out.assign(E, 0.0f);
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        float log_trim = 0.0f;
        for (int k = 0; k < num_blend; ++k) {
            blend[k].weight *= inv_w;
            const auto& pr = bundle.presets[static_cast<size_t>(blend[k].preset_idx)];
            const float wk = blend[k].weight;
            log_trim += wk * std::log(std::max(0.05f, pr.out_trim));
            for (size_t d = 0; d < E; ++d) z_out[d] += wk * pr.z[d];
        }
        blended_out_trim = std::exp(log_trim);
        return nearest;
    }

    // Returns: 0=not handled, 1=morphed z_out (apply universal), 2=snapped to `snapped_idx`, 3=toggled A/B
    int handle_touch(int ev_type, int x, int y, const ModelBundle& bundle,
                     PedalboardEngine& engine, std::vector<float>& z_out) {
        const bool is_down = (ev_type == 0);
        const bool is_move = (ev_type == 1);
        const bool is_up   = (ev_type == 2);

        if (is_up) { dragging_ = false; return 0; }

        // Map bottom overlay toolbar: [-] [+] [FIT] | [MORPH] [SNAP] [PAN]
        if (is_down && x >= MX && x < MX + MW && y >= MY + MH - 28 && y < MY + MH) {
            if (x < MX + 42)        { zoom_ = std::clamp(zoom_ * 0.72f, 1.0f, 16.0f); clamp_pan(); return 0; }
            if (x < MX + 84)        { zoom_ = std::clamp(zoom_ * 1.40f, 1.0f, 16.0f); clamp_pan(); return 0; }
            if (x < MX + 132)       { reset_view(); return 0; }
            if (x >= MX + MW - 246 && x < MX + MW - 166) { tool_mode = TOOL_MORPH; return 0; }
            if (x >= MX + MW - 162 && x < MX + MW - 82)  { tool_mode = TOOL_SNAP;  return 0; }
            if (x >= MX + MW - 78)                       { tool_mode = TOOL_PAN;   return 0; }
            return 0;
        }

        // Right Sidebar: Live A/B Switch ([UNIVERSAL NAM3] vs [ORIGINAL A2 NAM]) + Nearest Click-to-Snap
        if (is_down && x >= SX && x < SX + SW && y >= SY && y < SY + SH) {
            const int rx = x - SX;
            const int ry = y - SY;
            // A/B Engine Compare buttons (ry: 4..48)
            if (ry >= 4 && ry <= 48) {
                if (rx < SW / 2) {
                    engine.amp_ab_mode.store(0, std::memory_order_relaxed);
                    return 3;
                } else if (engine.has_ref_preset(snapped_idx)) {
                    engine.select_ref_preset(snapped_idx);
                    engine.amp_ab_mode.store(1, std::memory_order_relaxed);
                    return 3;
                }
                return 0;
            }
            // Click any of the top 4 blended neighbor rows (ry: 132..288) -> snap directly to that amp!
            for (int k = 0; k < std::min(num_blend, 4); ++k) {
                const int row_y = 132 + k * 38;
                if (ry >= row_y && ry <= row_y + 34 && blend[k].preset_idx >= 0) {
                    tool_mode = TOOL_SNAP;
                    focus_preset(bundle, blend[k].preset_idx);
                    z_out = bundle.presets[static_cast<size_t>(snapped_idx)].z;
                    engine.select_ref_preset(snapped_idx);
                    return 2;
                }
            }
            return 0;
        }

        // Main Galaxy Canvas interaction
        if (x >= MX && x < MX + MW && y >= MY && y < MY + MH - 28) {
            if (is_down) {
                dragging_ = true;
                pan_start_x_ = x;
                pan_start_y_ = y;
                pan_orig_u_ = pan_u_;
                pan_orig_v_ = pan_v_;
            }
            if (dragging_ && (is_down || is_move)) {
                if (tool_mode == TOOL_PAN) {
                    const float du = static_cast<float>(x - pan_start_x_) / (static_cast<float>(MW) * zoom_);
                    const float dv = static_cast<float>(y - pan_start_y_) / (static_cast<float>(MH - 28) * zoom_);
                    pan_u_ = pan_orig_u_ - du;
                    pan_v_ = pan_orig_v_ - dv;
                    clamp_pan();
                    return 0;
                }
                const float u = from_sx(x);
                const float v = from_sy(y);
                evaluate_idw(bundle, u, v, z_out);
                if (snapped_idx >= 0) engine.select_ref_preset(snapped_idx);
                if (tool_mode == TOOL_MORPH) {
                    // Automatically use Universal NAM when morphing empty space
                    engine.amp_ab_mode.store(0, std::memory_order_relaxed);
                    return 1;
                }
                return 2;
            }
        }
        return 0;
    }

    void render(gfx::Framebuffer& fb, const ModelBundle& bundle, const PedalboardEngine& engine,
                int assign_corner) const {
        // ---- 1. UMAP Galaxy Canvas ----
        fb.fill_rect(MX, MY, MW, MH, gfx::rgb(8, 11, 18));
        fb.stroke_rect(MX, MY, MW, MH, gfx::rgb(38, 102, 132), 2);

        // Subtle coordinate grid
        for (int g = 1; g < 8; ++g) {
            const int gx = MX + (MW * g) / 8;
            const int gy = MY + ((MH - 28) * g) / 8;
            fb.draw_vline(gx, MY + 2, MY + MH - 30, gfx::rgb(18, 25, 38));
            fb.draw_hline(MX + 2, MX + MW - 2, gy, gfx::rgb(18, 25, 38));
        }

        const size_t n = bundle.presets.size();
        const int dot_r = (n > 800 && zoom_ < 2.2f) ? 1 : ((n > 400 && zoom_ < 1.5f) ? 2 : 3);

        // Plot every amp dot colored cleanly by Gain (Cyan Clean -> Amber Edge -> Magenta Crunch -> Red Metal)
        for (size_t i = 0; i < n; ++i) {
            const auto& pr = bundle.presets[i];
            if (pr.unseen == 2u) continue; // Draw user clones on top as bright glowing stars!
            const int sx = to_sx(pr.umap_x);
            const int sy = to_sy(pr.umap_y);
            if (sx <= MX + 2 || sx >= MX + MW - 3 || sy <= MY + 2 || sy >= MY + MH - 30) continue;
            const uint32_t col = gain_color(pr.gain_score);
            if (dot_r <= 1) {
                fb.fill_rect(sx - 1, sy - 1, 2, 2, col);
            } else {
                fb.fill_rect(sx - dot_r + 1, sy - dot_r + 1, dot_r * 2 - 1, dot_r * 2 - 1, col);
            }
        }
        // Highlight user-cloned amps (`unseen == 2`) with glowing magenta halos & bright centers!
        for (size_t i = 0; i < n; ++i) {
            const auto& pr = bundle.presets[i];
            if (pr.unseen != 2u) continue;
            const int sx = to_sx(pr.umap_x);
            const int sy = to_sy(pr.umap_y);
            if (sx <= MX + 4 || sx >= MX + MW - 5 || sy <= MY + 4 || sy >= MY + MH - 32) continue;
            fb.draw_glow(sx, sy, 12, gfx::rgb(245, 72, 168), 160);
            fb.fill_circle(sx, sy, 4, gfx::rgb(245, 72, 168));
            fb.fill_circle(sx, sy, 2, gfx::rgb(255, 255, 255));
        }

        // Draw spider-web IDW interpolation links to the K nearest amps!
        const int cx = to_sx(cursor_u);
        const int cy = to_sy(cursor_v);
        for (int k = 0; k < num_blend; ++k) {
            const int idx = blend[k].preset_idx;
            if (idx < 0 || idx >= static_cast<int>(n)) continue;
            const auto& pr = bundle.presets[static_cast<size_t>(idx)];
            const int px = to_sx(pr.umap_x);
            const int py = to_sy(pr.umap_y);
            const uint32_t lc = gfx::lerp_rgb(gfx::rgb(42, 74, 96), gfx::rgb(52, 236, 255),
                                              std::clamp(blend[k].weight * 2.2f, 0.0f, 1.0f));
            if (in_map(cx, cy) && in_map(px, py)) {
                fb.draw_line(cx, cy, px, py, lc);
            }
            if (in_map(px, py)) {
                fb.fill_circle(px, py, k == 0 ? 5 : 3, k == 0 ? gfx::rgb(255, 220, 72) : gfx::rgb(52, 236, 255));
                if (k == 0 && px + 8 < MX + MW - 80) {
                    fb.draw_text(px + 7, std::clamp(py - 4, MY + 4, MY + MH - 42), pr.name, gfx::rgb(255, 232, 128), 1, 20);
                }
            }
        }

        // Glowing touch cursor reticle
        if (in_map(cx, cy)) {
            const uint32_t cur_col = (tool_mode == TOOL_MORPH) ? gfx::rgb(38, 212, 255) : gfx::rgb(255, 176, 46);
            fb.draw_glow(cx, cy, 24, cur_col, 150);
            fb.stroke_circle(cx, cy, 10, cur_col, 2);
            fb.fill_circle(cx, cy, 3, gfx::rgb(245, 248, 255));
        }

        // Legend & count badge at top-left of map
        char cnt[48];
        std::snprintf(cnt, sizeof(cnt), "%zu AMPS  ZOOM %.1fx%s", n, zoom_,
                      assign_corner >= 0 ? "  [TAP AMP FOR CORNER]" : "");
        fb.draw_text(MX + 8, MY + 6, cnt, gfx::rgb(176, 194, 218), 1, 56);

        // Bottom overlay toolbar inside map
        const int by = MY + MH - 26;
        fb.fill_rect(MX + 2, by, MW - 4, 24, gfx::rgb(14, 19, 28));
        fb.draw_hline(MX + 2, MX + MW - 3, by, gfx::rgb(42, 62, 84));
        auto mini_btn = [&](int bx, int bw, const char* lbl, uint32_t c, bool active = false) {
            fb.fill_rect(bx, by + 2, bw, 20, active ? c : gfx::rgb(22, 28, 40));
            fb.stroke_rect(bx, by + 2, bw, 20, c);
            fb.draw_text_centered(bx, by + 2, bw, 20, lbl, active ? gfx::rgb(11, 13, 19) : c, 1);
        };
        mini_btn(MX + 4,   36, " - ", gfx::rgb(38, 212, 255));
        mini_btn(MX + 44,  36, " + ", gfx::rgb(38, 212, 255));
        mini_btn(MX + 84,  44, "FIT", gfx::rgb(238, 242, 250));

        mini_btn(MX + MW - 246, 78, "MORPH", gfx::rgb(38, 212, 255), tool_mode == TOOL_MORPH);
        mini_btn(MX + MW - 162, 78, "SNAP",  gfx::rgb(255, 176, 46), tool_mode == TOOL_SNAP);
        mini_btn(MX + MW - 78,  74, "PAN",   gfx::rgb(180, 192, 212), tool_mode == TOOL_PAN);

        // ---- 2. Right Sidebar: Live A/B Engine Compare + Nearest K-NN Blend Breakdown ----
        fb.fill_rect(SX, SY, SW, SH, gfx::rgb(17, 21, 31));
        fb.stroke_rect(SX, SY, SW, SH, gfx::rgb(52, 62, 84), 2);

        const bool is_ref = (engine.amp_ab_mode.load(std::memory_order_relaxed) == 1);
        const bool has_ref = engine.has_ref_preset(snapped_idx);
        // Live A/B Toggle Buttons: [UNIVERSAL] vs [ORIG NAM]
        fb.fill_rect(SX + 6, SY + 6, 108, 40, !is_ref ? gfx::rgb(38, 212, 255) : gfx::rgb(12, 16, 24));
        fb.stroke_rect(SX + 6, SY + 6, 108, 40, gfx::rgb(38, 212, 255), !is_ref ? 2 : 1);
        fb.draw_text_centered(SX + 6, SY + 8, 108, 18, "UNIVERSAL", !is_ref ? gfx::rgb(11, 13, 19) : gfx::rgb(38, 212, 255), 1);
        fb.draw_text_centered(SX + 6, SY + 24, 108, 16, "NAM3 (z)", !is_ref ? gfx::rgb(11, 13, 19) : gfx::rgb(138, 150, 175), 1);

        const uint32_t rc = has_ref ? gfx::rgb(255, 176, 46) : gfx::rgb(72, 80, 98);
        fb.fill_rect(SX + 118, SY + 6, 108, 40, (is_ref && has_ref) ? gfx::rgb(255, 176, 46) : gfx::rgb(12, 16, 24));
        fb.stroke_rect(SX + 118, SY + 6, 108, 40, rc, (is_ref && has_ref) ? 2 : 1);
        fb.draw_text_centered(SX + 118, SY + 8, 108, 18, "ORIG NAM", (is_ref && has_ref) ? gfx::rgb(11, 13, 19) : rc, 1);
        fb.draw_text_centered(SX + 118, SY + 24, 108, 16, has_ref ? "A2 REF A/B" : "NO REF BANK",
                              (is_ref && has_ref) ? gfx::rgb(11, 13, 19) : gfx::rgb(96, 106, 126), 1);

        // Active / Primary Amp Card
        fb.fill_rect(SX + 6, SY + 54, SW - 12, 56, gfx::rgb(11, 14, 22));
        fb.stroke_rect(SX + 6, SY + 54, SW - 12, 56, is_ref ? gfx::rgb(255, 176, 46) : gfx::rgb(52, 62, 84));
        if (snapped_idx >= 0 && snapped_idx < static_cast<int>(n)) {
            const auto& pr = bundle.presets[static_cast<size_t>(snapped_idx)];
            fb.draw_text(SX + 12, SY + 60, (tool_mode == TOOL_MORPH && !is_ref) ? "NEAREST AMP (MORPHING):" : "SELECTED AMP:",
                         gfx::rgb(138, 150, 175), 1);
            fb.draw_text(SX + 12, SY + 74, pr.name, gfx::rgb(240, 244, 252), 1, 34);
            char meta[64];
            const bool is_clone = (pr.unseen == 2u);
            std::snprintf(meta, sizeof(meta), "#%d | %s | GAIN %2.0f%%",
                          snapped_idx, is_clone ? "USER CLONE" : (pr.unseen ? "UNSEEN" : "TRAIN"), pr.gain_score * 100.0f);
            const uint32_t mcol = is_clone ? gfx::rgb(245, 72, 168) : (pr.unseen ? gfx::rgb(255, 176, 46) : gfx::rgb(52, 224, 132));
            fb.draw_text(SX + 12, SY + 92, meta, mcol, 1);
        }

        // Top 4 IDW Blended Neighbors (tap any row to snap directly!)
        fb.draw_text(SX + 10, SY + 118, "K-NN INTERPOLATION (TAP=SNAP):", gfx::rgb(38, 212, 255), 1);
        for (int k = 0; k < std::min(num_blend, 4); ++k) {
            const int idx = blend[k].preset_idx;
            if (idx < 0 || idx >= static_cast<int>(n)) continue;
            const auto& pr = bundle.presets[static_cast<size_t>(idx)];
            const int ry = SY + 132 + k * 38;
            const uint32_t gc = gain_color(pr.gain_score);
            fb.fill_rect(SX + 6, ry, SW - 12, 34, gfx::rgb(22, 27, 39));
            fb.stroke_rect(SX + 6, ry, SW - 12, 34, k == 0 ? gc : gfx::rgb(46, 56, 76));

            char row_lbl[64];
            std::snprintf(row_lbl, sizeof(row_lbl), "%2.0f%% %.30s", blend[k].weight * 100.0f, pr.name);
            fb.draw_text(SX + 12, ry + 6, row_lbl, gfx::rgb(235, 240, 248), 1, 33);

            // Live weight bar
            fb.fill_rect(SX + 12, ry + 22, SW - 24, 6, gfx::rgb(11, 13, 19));
            fb.fill_rect(SX + 12, ry + 22, static_cast<int>((SW - 24) * std::clamp(blend[k].weight, 0.0f, 1.0f)), 6, gc);
        }

        // Color Legend at bottom of sidebar
        fb.draw_text(SX + 10, SY + 292, "GAIN MAP: CLEAN -> METAL", gfx::rgb(138, 150, 175), 1);
        for (int gx = 0; gx < SW - 20; ++gx) {
            const float t = static_cast<float>(gx) / static_cast<float>(SW - 20);
            fb.draw_vline(SX + 10 + gx, SY + 306, SY + 316, gain_color(t));
        }
    }

private:
    float zoom_ = 1.0f;
    float pan_u_ = 0.5f;
    float pan_v_ = 0.5f;
    bool  dragging_ = false;
    int   pan_start_x_ = 0, pan_start_y_ = 0;
    float pan_orig_u_ = 0.5f, pan_orig_v_ = 0.5f;

    void clamp_pan() noexcept {
        const float half = 0.5f / std::max(1.0f, zoom_);
        pan_u_ = std::clamp(pan_u_, half * 0.5f, 1.0f - half * 0.5f);
        pan_v_ = std::clamp(pan_v_, half * 0.5f, 1.0f - half * 0.5f);
    }

    int to_sx(float u) const noexcept {
        return MX + MW / 2 + static_cast<int>(std::lround((u - pan_u_) * static_cast<float>(MW) * zoom_));
    }
    int to_sy(float v) const noexcept {
        return MY + (MH - 28) / 2 + static_cast<int>(std::lround((v - pan_v_) * static_cast<float>(MH - 28) * zoom_));
    }
    float from_sx(int sx) const noexcept {
        return pan_u_ + static_cast<float>(sx - (MX + MW / 2)) / (static_cast<float>(MW) * zoom_);
    }
    float from_sy(int sy) const noexcept {
        return pan_v_ + static_cast<float>(sy - (MY + (MH - 28) / 2)) / (static_cast<float>(MH - 28) * zoom_);
    }
    static bool in_map(int x, int y) noexcept {
        return x >= MX + 2 && x < MX + MW - 2 && y >= MY + 2 && y < MY + MH - 29;
    }

    static uint32_t gain_color(float g) noexcept {
        const float t = std::clamp(g, 0.0f, 1.0f);
        if (t < 0.33f) return gfx::lerp_rgb(gfx::rgb(38, 212, 255), gfx::rgb(255, 196, 52), t * 3.0f);
        if (t < 0.66f) return gfx::lerp_rgb(gfx::rgb(255, 196, 52), gfx::rgb(245, 72, 168), (t - 0.33f) * 3.0f);
        return gfx::lerp_rgb(gfx::rgb(245, 72, 168), gfx::rgb(255, 62, 68), (t - 0.66f) * 3.0f);
    }
};

} // namespace nam3::ui
