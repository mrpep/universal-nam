#pragma once
// Interactive 2D LiveWDF Schematic Renderer & Live Component Editor
// Pure uint32_t fb[800*480] rendering (works identically on X11 laptop sim & bare-metal RPi4!).
//
// Features:
//   - Renders exact .livewdf routed wires & component symbols (res, cap, ind, pot, diode,
//     triode, pentode, bjt, jfet, mosfet, opamp, switch, rail, gnd, in/out) from grid coordinates.
//   - Touch-tap any component to select it; drag empty space to pan; [+]/[-]/[FIT] zoom controls.
//   - Right-hand Component Inspector: live E12 stepping, -20%/+20%, /10, x10 for R/C/L/Pot/Rail;
//     device registry cycling (1N4148/1N34A/LED, 12AX7/12AT7/12AU7, AC128/BC108, RC4558...) for
//     nonlinear parts; [RESET PART], [RESET ALL], and [SAVE MOD] to data_local/schematics/.

#include "../dsp/livewdf_bridge.hpp"
#include "fb_gfx.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace nam3::ui {

class SchematicEditorView {
public:
    // Canvas rectangle inside the 800x480 RIG enclosure (below top chain strip & header bar)
    static constexpr int CX = 16;
    static constexpr int CY = 172;
    static constexpr int CW = 538;
    static constexpr int CH = 250;

    // Inspector rectangle on the right side
    static constexpr int IX = 560;
    static constexpr int IY = 172;
    static constexpr int IW = 224;
    static constexpr int IH = 250;

    int selected_comp = -1;
    std::string save_toast;

    void fit_to_host(const LiveWdfSlotHost& host) {
        if (!host.has_doc || host.doc.components.empty()) {
            zoom_ = 10.0f;
            pan_x_ = 0.0f;
            pan_y_ = 0.0f;
            selected_comp = -1;
            return;
        }
        float min_x = 1e9f, max_x = -1e9f, min_y = 1e9f, max_y = -1e9f;
        for (const auto& c : host.doc.components) {
            min_x = std::min(min_x, c.visual.x - 2.0f);
            max_x = std::max(max_x, c.visual.x + 2.0f);
            min_y = std::min(min_y, c.visual.y - 2.0f);
            max_y = std::max(max_y, c.visual.y + 2.0f);
        }
        for (const auto& w : host.doc.wires) {
            for (const auto& pt : w.points) {
                min_x = std::min(min_x, pt.x);
                max_x = std::max(max_x, pt.x);
                min_y = std::min(min_y, pt.y);
                max_y = std::max(max_y, pt.y);
            }
        }
        const float span_x = std::max(8.0f, max_x - min_x);
        const float span_y = std::max(6.0f, max_y - min_y);
        const float zx = (CW - 32.0f) / span_x;
        const float zy = (CH - 46.0f) / span_y;
        zoom_ = std::clamp(std::min(zx, zy), 3.0f, 22.0f);
        pan_x_ = 0.5f * (min_x + max_x);
        pan_y_ = 0.5f * (min_y + max_y);

        // Pick first interesting editable component by default
        if (selected_comp < 0 || selected_comp >= static_cast<int>(host.doc.components.size())) {
            selected_comp = find_next_editable(host, -1, 1);
        }
        fitted_doc_name_ = host.circuit_name;
    }

    // Returns true if touch event was consumed
    bool handle_touch(int ev_type, int x, int y, LiveWdfSlotHost& host, float* slot_p4) {
        if (!host.has_doc) return false;
        if (fitted_doc_name_ != host.circuit_name) fit_to_host(host);

        const bool is_down = (ev_type == 0); // TouchEvent::DOWN
        const bool is_move = (ev_type == 1); // TouchEvent::MOVE
        const bool is_up   = (ev_type == 2); // TouchEvent::UP

        if (is_up) {
            if (panning_ && !moved_enough_) {
                // Tap on schematic canvas -> pick nearest component!
                pick_component_at(host, x, y);
            }
            panning_ = false;
            return true;
        }

        // ---- 1. Canvas Bottom Overlay Toolbar (Zoom -, Zoom +, FIT, < PART, PART >) ----
        if (is_down && y >= CY + CH - 28 && y < CY + CH && x >= CX && x < CX + CW) {
            if (x < CX + 42)       { zoom_ = std::clamp(zoom_ * 0.78f, 2.5f, 36.0f); return true; }
            if (x < CX + 84)       { zoom_ = std::clamp(zoom_ * 1.28f, 2.5f, 36.0f); return true; }
            if (x < CX + 136)      { fit_to_host(host); return true; }
            if (x >= CX + CW - 144 && x < CX + CW - 74) {
                selected_comp = find_next_editable(host, selected_comp, -1);
                center_on_selected(host);
                return true;
            }
            if (x >= CX + CW - 72) {
                selected_comp = find_next_editable(host, selected_comp, +1);
                center_on_selected(host);
                return true;
            }
        }

        // ---- 2. Canvas Pan / Tap ----
        if (x >= CX && x < CX + CW && y >= CY && y < CY + CH) {
            if (is_down) {
                panning_ = true;
                moved_enough_ = false;
                pan_start_sx_ = x;
                pan_start_sy_ = y;
                pan_orig_x_ = pan_x_;
                pan_orig_y_ = pan_y_;
                return true;
            }
            if (is_move && panning_) {
                const int dx = x - pan_start_sx_;
                const int dy = y - pan_start_sy_;
                if (std::abs(dx) > 5 || std::abs(dy) > 5) moved_enough_ = true;
                if (moved_enough_) {
                    pan_x_ = pan_orig_x_ - static_cast<float>(dx) / zoom_;
                    pan_y_ = pan_orig_y_ - static_cast<float>(dy) / zoom_;
                }
                return true;
            }
        }

        // ---- 3. Right-Hand Component Inspector ----
        if (is_down && x >= IX && x < IX + IW && y >= IY && y < IY + IH) {
            save_toast.clear();
            const int rx = x - IX;
            const int ry = y - IY;

            const bool valid_sel = (selected_comp >= 0 && selected_comp < static_cast<int>(host.doc.components.size()));
            if (valid_sel) {
                const auto& comp = host.doc.components[static_cast<size_t>(selected_comp)];
                const bool is_num = LiveWdfSlotHost::is_numeric_part(comp);
                const bool has_models = !LiveWdfSlotHost::model_choices_for(comp).empty() || comp.type == "switch_res";

                if (is_num) {
                    // Row 1 (ry: 92..122): [/10] [-20%] [+20%] [x10]
                    if (ry >= 92 && ry <= 122) {
                        const int col = std::clamp((rx - 6) / 53, 0, 3);
                        static constexpr double FACTORS[4] = {0.1, 0.8, 1.25, 10.0};
                        host.scale_component_value(selected_comp, FACTORS[col]);
                        return true;
                    }
                    // Row 2 (ry: 128..158): [E12 -] [E12 +]
                    if (ry >= 128 && ry <= 158) {
                        host.step_component_e12(selected_comp, rx < IW / 2 ? -1 : +1);
                        return true;
                    }
                } else if (has_models) {
                    // Row 1+2 (ry: 96..144): [< PREV MODEL] [NEXT MODEL >]
                    if (ry >= 96 && ry <= 148) {
                        host.cycle_component_model(selected_comp, rx < IW / 2 ? -1 : +1);
                        return true;
                    }
                }
            }

            // Bottom Row 1 (ry: 168..194): [RESET PART] [RESET ALL]
            if (ry >= 168 && ry <= 194) {
                if (rx < IW / 2) {
                    if (valid_sel) host.reset_component(selected_comp);
                } else {
                    float init_p4[4] = {0.5f, 0.5f, 0.5f, 0.5f};
                    if (host.reset_schematic(48000.0, init_p4) && slot_p4) {
                        for (int i = 0; i < 4; ++i) slot_p4[i] = init_p4[i];
                    }
                }
                return true;
            }

            // Bottom Row 2 (ry: 200..226): [SAVE MOD]
            if (ry >= 200 && ry <= 226) {
                std::string saved;
                if (host.save_mod_to_disk(saved)) {
                    save_toast = "SAVED MOD .LIVEWDF!";
                } else {
                    save_toast = "SAVE FAILED";
                }
                return true;
            }
            return true;
        }
        return false;
    }

    void render(gfx::Framebuffer& fb, const LiveWdfSlotHost& host) {
        if (!host.has_doc) return;
        if (fitted_doc_name_ != host.circuit_name) fit_to_host(host);

        // ---- 1. Blueprint Canvas Background & Subtle Grid ----
        fb.fill_rect(CX, CY, CW, CH, gfx::rgb(8, 12, 20));
        fb.stroke_rect(CX, CY, CW, CH, gfx::rgb(38, 92, 118), 2);

        const float grid_step = (zoom_ >= 8.0f) ? 2.0f : 4.0f;
        const float gx0 = std::floor((pan_x_ - 0.5f * CW / zoom_) / grid_step) * grid_step;
        const float gx1 = pan_x_ + 0.5f * CW / zoom_;
        const float gy0 = std::floor((pan_y_ - 0.5f * CH / zoom_) / grid_step) * grid_step;
        const float gy1 = pan_y_ + 0.5f * CH / zoom_;

        for (float gx = gx0; gx <= gx1; gx += grid_step) {
            const int sx = to_sx(gx);
            if (sx > CX + 1 && sx < CX + CW - 1) {
                fb.draw_vline(sx, CY + 2, CY + CH - 29, gfx::rgb(18, 28, 42));
            }
        }
        for (float gy = gy0; gy <= gy1; gy += grid_step) {
            const int sy = to_sy(gy);
            if (sy > CY + 1 && sy < CY + CH - 29) {
                fb.draw_hline(CX + 2, CX + CW - 2, sy, gfx::rgb(18, 28, 42));
            }
        }

        // ---- 2. Draw Routed Wires ----
        const uint32_t wire_col = gfx::rgb(36, 178, 204);
        for (const auto& wire : host.doc.wires) {
            for (size_t i = 1; i < wire.points.size(); ++i) {
                draw_clipped_line(fb,
                    to_sx(wire.points[i - 1].x), to_sy(wire.points[i - 1].y),
                    to_sx(wire.points[i].x),     to_sy(wire.points[i].y),
                    wire_col);
            }
            for (const auto& pt : wire.points) {
                const int px = to_sx(pt.x), py = to_sy(pt.y);
                if (in_canvas(px, py)) fb.fill_rect(px - 1, py - 1, 3, 3, gfx::rgb(70, 212, 236));
            }
        }

        // ---- 3. Draw Every Schematic Component & Exact Pin Stubs ----
        for (size_t idx = 0; idx < host.doc.components.size(); ++idx) {
            const auto& comp = host.doc.components[idx];
            const bool sel = (static_cast<int>(idx) == selected_comp);
            draw_component(fb, comp, sel);
        }

        // ---- 4. Canvas Overlay Bottom Bar ----
        const int by = CY + CH - 26;
        fb.fill_rect(CX + 2, by, CW - 4, 24, gfx::rgb(14, 20, 30));
        fb.draw_hline(CX + 2, CX + CW - 3, by, gfx::rgb(42, 62, 84));

        auto draw_mini_btn = [&](int bx, int bw, const char* lbl, uint32_t col) {
            fb.fill_rect(bx, by + 2, bw, 20, gfx::rgb(22, 30, 44));
            fb.stroke_rect(bx, by + 2, bw, 20, col);
            fb.draw_text_centered(bx, by + 2, bw, 20, lbl, col, 1);
        };
        draw_mini_btn(CX + 4,       36, " - ", gfx::rgb(38, 212, 255));
        draw_mini_btn(CX + 44,      36, " + ", gfx::rgb(38, 212, 255));
        draw_mini_btn(CX + 84,      46, "FIT", gfx::rgb(238, 242, 250));

        char info[48];
        std::snprintf(info, sizeof(info), "%zu PARTS | DRAG TO PAN", host.doc.components.size());
        fb.draw_text(CX + 140, by + 8, info, gfx::rgb(138, 150, 175), 1, 40);

        draw_mini_btn(CX + CW - 142, 66, "< PART", gfx::rgb(255, 176, 46));
        draw_mini_btn(CX + CW - 72,  66, "PART >", gfx::rgb(255, 176, 46));

        // ---- 5. Right-Hand Live Component Inspector ----
        fb.fill_rect(IX, IY, IW, IH, gfx::rgb(16, 20, 30));
        fb.stroke_rect(IX, IY, IW, IH, gfx::rgb(52, 62, 84), 2);

        const bool valid_sel = (selected_comp >= 0 && selected_comp < static_cast<int>(host.doc.components.size()));
        if (valid_sel) {
            const auto& c = host.doc.components[static_cast<size_t>(selected_comp)];
            const uint32_t cc = part_color(c.type);

            fb.fill_rect(IX + 4, IY + 4, IW - 8, 28, gfx::blend_rgb(gfx::rgb(16, 20, 30), cc, 46));
            fb.stroke_rect(IX + 4, IY + 4, IW - 8, 28, cc);
            char hdr[40];
            std::snprintf(hdr, sizeof(hdr), "%s  (%s)", c.id.c_str(), livewdf::editor::partLabel(c.type).c_str());
            fb.draw_text(IX + 10, IY + 14, hdr, gfx::rgb(238, 242, 250), 1, 33);

            // Big Value Readout Box
            const std::string val_str = LiveWdfSlotHost::format_part_short_value(c);
            const std::string unit_str = LiveWdfSlotHost::primary_unit(c);
            std::string display = val_str;
            if (c.type == "res" && !unit_str.empty()) display += " OHM";
            fb.fill_rect(IX + 6, IY + 38, IW - 12, 46, gfx::rgb(10, 13, 20));
            fb.stroke_rect(IX + 6, IY + 38, IW - 12, 46, gfx::rgb(52, 62, 84));
            fb.draw_text_centered(IX + 6, IY + 40, IW - 12, 28, display.c_str(), cc, 2);

            if (auto lbl = c.properties.find("label"); lbl != c.properties.end() && !lbl->second.empty()) {
                fb.draw_text_centered(IX + 6, IY + 68, IW - 12, 14, lbl->second.c_str(), gfx::rgb(138, 150, 175), 1);
            } else {
                fb.draw_text_centered(IX + 6, IY + 68, IW - 12, 14, host.modified ? "MODIFIED LIVE" : "FACTORY SPEC",
                                      host.modified ? gfx::rgb(255, 176, 46) : gfx::rgb(110, 122, 145), 1);
            }

            const bool is_num = LiveWdfSlotHost::is_numeric_part(c);
            const auto choices = LiveWdfSlotHost::model_choices_for(c);
            if (is_num) {
                static constexpr const char* BL1[4] = {"/10", "-20%", "+20%", "x10"};
                for (int k = 0; k < 4; ++k) {
                    const int bx = IX + 6 + k * 53;
                    fb.fill_rect(bx, IY + 92, 50, 30, gfx::rgb(24, 30, 44));
                    fb.stroke_rect(bx, IY + 92, 50, 30, cc);
                    fb.draw_text_centered(bx, IY + 92, 50, 30, BL1[k], gfx::rgb(238, 242, 250), 1);
                }
                fb.fill_rect(IX + 6, IY + 128, 102, 30, gfx::rgb(24, 30, 44));
                fb.stroke_rect(IX + 6, IY + 128, 102, 30, gfx::rgb(38, 212, 255));
                fb.draw_text_centered(IX + 6, IY + 128, 102, 30, "< E12 STEP", gfx::rgb(38, 212, 255), 1);

                fb.fill_rect(IX + 114, IY + 128, 104, 30, gfx::rgb(24, 30, 44));
                fb.stroke_rect(IX + 114, IY + 128, 104, 30, gfx::rgb(38, 212, 255));
                fb.draw_text_centered(IX + 114, IY + 128, 104, 30, "E12 STEP >", gfx::rgb(38, 212, 255), 1);
            } else if (!choices.empty() || c.type == "switch_res") {
                fb.fill_rect(IX + 6, IY + 98, 102, 46, gfx::rgb(26, 22, 44));
                fb.stroke_rect(IX + 6, IY + 98, 102, 46, cc, 2);
                fb.draw_text_centered(IX + 6, IY + 98, 102, 46, "< PREV MODEL", cc, 1);

                fb.fill_rect(IX + 114, IY + 98, 104, 46, gfx::rgb(26, 22, 44));
                fb.stroke_rect(IX + 114, IY + 98, 104, 46, cc, 2);
                fb.draw_text_centered(IX + 114, IY + 98, 104, 46, "NEXT MODEL >", cc, 1);

                if (!choices.empty()) {
                    char cnt[32];
                    std::snprintf(cnt, sizeof(cnt), "%zu REAL DEVICE MODELS", choices.size());
                    fb.draw_text_centered(IX + 6, IY + 148, IW - 12, 14, cnt, gfx::rgb(138, 150, 175), 1);
                }
            } else {
                fb.draw_text_centered(IX + 6, IY + 108, IW - 12, 24, "NON-EDITABLE TERMINAL", gfx::rgb(138, 150, 175), 1);
                fb.draw_text_centered(IX + 6, IY + 128, IW - 12, 20, "TAP R, C, D, Q, V, POT", gfx::rgb(38, 212, 255), 1);
            }
        } else {
            fb.draw_text_centered(IX + 6, IY + 60, IW - 12, 24, "TAP ANY COMPONENT", gfx::rgb(38, 212, 255), 1);
            fb.draw_text_centered(IX + 6, IY + 86, IW - 12, 20, "TO EDIT LIVE!", gfx::rgb(138, 150, 175), 1);
        }

        // Bottom Reset & Save Buttons
        fb.fill_rect(IX + 6, IY + 168, 102, 26, gfx::rgb(24, 28, 38));
        fb.stroke_rect(IX + 6, IY + 168, 102, 26, gfx::rgb(255, 176, 46));
        fb.draw_text_centered(IX + 6, IY + 168, 102, 26, "RESET PART", gfx::rgb(255, 176, 46), 1);

        fb.fill_rect(IX + 114, IY + 168, 104, 26, gfx::rgb(24, 28, 38));
        fb.stroke_rect(IX + 114, IY + 168, 104, 26, gfx::rgb(255, 76, 88));
        fb.draw_text_centered(IX + 114, IY + 168, 104, 26, "RESET ALL", gfx::rgb(255, 76, 88), 1);

        fb.fill_rect(IX + 6, IY + 200, IW - 12, 24, gfx::rgb(16, 42, 30));
        fb.stroke_rect(IX + 6, IY + 200, IW - 12, 24, gfx::rgb(52, 224, 132));
        fb.draw_text_centered(IX + 6, IY + 200, IW - 12, 24,
                              save_toast.empty() ? "SAVE MOD .LIVEWDF" : save_toast.c_str(),
                              gfx::rgb(52, 224, 132), 1);

        // Compile status strip at very bottom of Inspector
        const bool is_err = (host.status_msg.rfind("ERR", 0) == 0);
        fb.draw_text(IX + 8, IY + 232, host.status_msg.c_str(),
                     is_err ? gfx::rgb(255, 76, 88) : gfx::rgb(138, 150, 175), 1, 34);
    }

private:
    float zoom_ = 10.0f;
    float pan_x_ = 0.0f;
    float pan_y_ = 0.0f;
    std::string fitted_doc_name_;

    bool panning_ = false;
    bool moved_enough_ = false;
    int pan_start_sx_ = 0, pan_start_sy_ = 0;
    float pan_orig_x_ = 0.0f, pan_orig_y_ = 0.0f;

    int to_sx(float gx) const noexcept { return CX + CW / 2 + static_cast<int>(std::lround((gx - pan_x_) * zoom_)); }
    int to_sy(float gy) const noexcept { return CY + (CH - 26) / 2 + static_cast<int>(std::lround((gy - pan_y_) * zoom_)); }
    static bool in_canvas(int x, int y) noexcept {
        return x >= CX + 2 && x < CX + CW - 2 && y >= CY + 2 && y < CY + CH - 27;
    }

    static bool is_editable_part(const wdf::SchematicComponent& c) {
        return LiveWdfSlotHost::is_numeric_part(c) ||
               !LiveWdfSlotHost::model_choices_for(c).empty() ||
               c.type == "switch_res";
    }

    static int find_next_editable(const LiveWdfSlotHost& host, int cur, int dir) {
        const int n = static_cast<int>(host.doc.components.size());
        if (n == 0) return -1;
        for (int step = 1; step <= n; ++step) {
            const int idx = (cur + dir * step + n * 4) % n;
            if (is_editable_part(host.doc.components[static_cast<size_t>(idx)])) return idx;
        }
        return 0;
    }

    void center_on_selected(const LiveWdfSlotHost& host) {
        if (selected_comp < 0 || selected_comp >= static_cast<int>(host.doc.components.size())) return;
        const auto& c = host.doc.components[static_cast<size_t>(selected_comp)];
        const int sx = to_sx(c.visual.x), sy = to_sy(c.visual.y);
        if (sx < CX + 30 || sx > CX + CW - 30 || sy < CY + 30 || sy > CY + CH - 50) {
            pan_x_ = c.visual.x;
            pan_y_ = c.visual.y;
        }
    }

    void pick_component_at(const LiveWdfSlotHost& host, int sx, int sy) {
        int best = -1;
        float best_score = 32.0f * 32.0f;
        for (size_t i = 0; i < host.doc.components.size(); ++i) {
            const auto& c = host.doc.components[i];
            const float dx = static_cast<float>(to_sx(c.visual.x) - sx);
            const float dy = static_cast<float>(to_sy(c.visual.y) - sy);
            float d2 = dx * dx + dy * dy;
            // Gently prefer editable parts over ground / net labels when close
            if (!is_editable_part(c)) d2 += 120.0f;
            if (d2 < best_score) {
                best_score = d2;
                best = static_cast<int>(i);
            }
        }
        if (best >= 0) selected_comp = best;
    }

    static uint32_t part_color(const std::string& type) noexcept {
        if (type == "res") return gfx::rgb(255, 186, 62);
        if (type == "cap") return gfx::rgb(52, 214, 255);
        if (type == "ind") return gfx::rgb(86, 152, 255);
        if (type == "pot" || type == "varres") return gfx::rgb(56, 232, 138);
        if (type == "diode" || type == "led" || type == "zener") return gfx::rgb(245, 78, 174);
        if (type == "triode" || type == "pentode") return gfx::rgb(255, 92, 74);
        if (type == "bjt" || type == "jfet" || type == "mosfet") return gfx::rgb(174, 118, 255);
        if (type == "opamp") return gfx::rgb(42, 224, 200);
        if (type == "rail" || type == "src") return gfx::rgb(255, 118, 92);
        if (type == "in" || type == "out") return gfx::rgb(52, 236, 180);
        return gfx::rgb(130, 144, 168);
    }

    static void draw_clipped_line(gfx::Framebuffer& fb, int x0, int y0, int x1, int y1, uint32_t c) noexcept {
        // Fast bounding-box reject
        if (std::max(x0, x1) < CX + 2 || std::min(x0, x1) >= CX + CW - 2 ||
            std::max(y0, y1) < CY + 2 || std::min(y0, y1) >= CY + CH - 27) return;
        int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
        int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
        int err = dx + dy;
        while (true) {
            if (in_canvas(x0, y0)) fb.put_pixel(x0, y0, c);
            if (x0 == x1 && y0 == y1) break;
            int e2 = 2 * err;
            if (e2 >= dy) { err += dy; x0 += sx; }
            if (e2 <= dx) { err += dx; y0 += sy; }
        }
    }

    void draw_clipped_rect_outline(gfx::Framebuffer& fb, int x, int y, int w, int h, uint32_t c) noexcept {
        draw_clipped_line(fb, x, y, x + w, y, c);
        draw_clipped_line(fb, x, y + h, x + w, y + h, c);
        draw_clipped_line(fb, x, y, x, y + h, c);
        draw_clipped_line(fb, x + w, y, x + w, y + h, c);
    }

    void draw_component(gfx::Framebuffer& fb, const wdf::SchematicComponent& comp, bool sel) noexcept {
        const int cx = to_sx(comp.visual.x);
        const int cy = to_sy(comp.visual.y);
        const uint32_t col = sel ? gfx::rgb(255, 255, 255) : part_color(comp.type);
        const uint32_t lead_col = sel ? gfx::rgb(255, 220, 96) : gfx::rgb(120, 148, 174);

        // 1. Pin stubs to exact LiveWDF pin coordinates!
        const auto& pins = livewdf::editor::partPins(comp);
        for (size_t p = 0; p < pins.size(); ++p) {
            const auto pt = livewdf::editor::pinAt(comp, static_cast<int>(p));
            const int px = to_sx(static_cast<float>(pt.x));
            const int py = to_sy(static_cast<float>(pt.y));
            draw_clipped_line(fb, cx, cy, px, py, lead_col);
            if (in_canvas(px, py)) fb.fill_rect(px - 1, py - 1, 3, 3, col);
        }

        if (!in_canvas(cx, cy)) return;

        // 2. Selection glow box
        const int rad = std::clamp(static_cast<int>(zoom_ * 0.9f), 5, 16);
        if (sel) {
            draw_clipped_rect_outline(fb, cx - rad - 4, cy - rad - 4, (rad + 4) * 2, (rad + 4) * 2, gfx::rgb(255, 210, 64));
            draw_clipped_rect_outline(fb, cx - rad - 3, cy - rad - 3, (rad + 3) * 2, (rad + 3) * 2, gfx::rgb(38, 212, 255));
        }

        // 3. Vector Symbol Body
        const bool horiz = (comp.visual.rotation % 180 == 0);
        if (comp.type == "res") {
            const int rw = horiz ? rad + 2 : std::max(3, rad / 2);
            const int rh = horiz ? std::max(3, rad / 2) : rad + 2;
            if (cx - rw > CX + 2 && cx + rw < CX + CW - 2 && cy - rh > CY + 2 && cy + rh < CY + CH - 27) {
                fb.fill_rect(cx - rw, cy - rh, rw * 2, rh * 2, gfx::rgb(28, 22, 12));
                draw_clipped_rect_outline(fb, cx - rw, cy - rh, rw * 2, rh * 2, col);
            }
        } else if (comp.type == "cap") {
            const int gap = std::max(2, rad / 4);
            const int pl  = std::max(4, rad);
            if (horiz) {
                draw_clipped_line(fb, cx - gap, cy - pl, cx - gap, cy + pl, col);
                draw_clipped_line(fb, cx + gap, cy - pl, cx + gap, cy + pl, col);
            } else {
                draw_clipped_line(fb, cx - pl, cy - gap, cx + pl, cy - gap, col);
                draw_clipped_line(fb, cx - pl, cy + gap, cx + pl, cy + gap, col);
            }
        } else if (comp.type == "pot" || comp.type == "varres") {
            const int rw = std::max(5, rad);
            draw_clipped_rect_outline(fb, cx - rw, cy - rw, rw * 2, rw * 2, col);
            draw_clipped_line(fb, cx - rw, cy + rw, cx + rw, cy - rw, col);
        } else if (comp.type == "diode" || comp.type == "led" || comp.type == "zener") {
            const int d = std::max(4, rad - 1);
            draw_clipped_line(fb, cx - d, cy - d, cx + d, cy, col);
            draw_clipped_line(fb, cx - d, cy + d, cx + d, cy, col);
            draw_clipped_line(fb, cx - d, cy - d, cx - d, cy + d, col);
            draw_clipped_line(fb, cx + d, cy - d, cx + d, cy + d, col);
        } else if (comp.type == "triode" || comp.type == "pentode" ||
                   comp.type == "bjt" || comp.type == "jfet" || comp.type == "mosfet") {
            const int tr = std::clamp(rad + 2, 6, 15);
            if (cx - tr > CX + 2 && cx + tr < CX + CW - 2 && cy - tr > CY + 2 && cy + tr < CY + CH - 27) {
                fb.fill_circle(cx, cy, tr, gfx::rgb(26, 16, 22));
                fb.stroke_circle(cx, cy, tr, col, sel ? 2 : 1);
            }
        } else if (comp.type == "opamp") {
            const int tr = std::clamp(rad + 3, 6, 16);
            draw_clipped_line(fb, cx - tr, cy - tr, cx + tr, cy, col);
            draw_clipped_line(fb, cx - tr, cy + tr, cx + tr, cy, col);
            draw_clipped_line(fb, cx - tr, cy - tr, cx - tr, cy + tr, col);
        } else if (comp.type == "gnd") {
            draw_clipped_line(fb, cx - 6, cy + 2, cx + 6, cy + 2, col);
            draw_clipped_line(fb, cx - 4, cy + 5, cx + 4, cy + 5, col);
            draw_clipped_line(fb, cx - 2, cy + 8, cx + 2, cy + 8, col);
        } else {
            draw_clipped_rect_outline(fb, cx - 4, cy - 4, 8, 8, col);
        }

        // 4. Component ID & Value Labels (when readable or selected)
        if (sel || (zoom_ >= 7.5f && comp.type != "gnd" && comp.type != "net_label")) {
            const int lx = cx - 12;
            const int ly = cy - rad - 10;
            if (lx > CX + 4 && lx < CX + CW - 36 && ly > CY + 4 && ly < CY + CH - 38) {
                fb.draw_text(lx, ly, comp.id.c_str(), sel ? gfx::rgb(255, 226, 92) : col, 1, 8);
            }
            if (sel || zoom_ >= 10.5f) {
                const std::string vs = LiveWdfSlotHost::format_part_short_value(comp);
                const int vy = cy + rad + 3;
                if (lx > CX + 4 && lx < CX + CW - 44 && vy > CY + 4 && vy < CY + CH - 38) {
                    fb.draw_text(lx, vy, vs.c_str(), gfx::rgb(206, 218, 236), 1, 8);
                }
            }
        }
    }
};

} // namespace nam3::ui
