#pragma once
// Bare-metal-identical 800x480 5" Touchscreen Modular Pedalboard & Generic Kaoss Pad UI.
// Zero OS / X11 / SDL dependencies! Renders directly into uint32_t fb[800*480].
//
// Features:
//   - 8 Free Modular Slots with Parallel Chains (`SPLIT` ... `SUM` + per-slot `LANE A / LANE B`!).
//   - Unified Musical Categories (`GATE`, `WAH`, `DRIVE`, `FUZZ`, `AMP`, `CAB`, `EQ`, `TREM`,
//     `OCTAVE`, `DELAY`, `REVERB`, `CHORUS`, `SPLIT`, `SUM`) tagged with compact engine badges
//     (`[WDF]`, `[NAM]`, `[IR]`, `[DSP]`, `[PAR]`) instead of separate WDF vs NAM silos!
//   - Component-accurate TS-9 / TS-808 / SD-1 / Ge / LED faceplate inside `DRIVE [WDF]`.
//   - Generic Mappable Kaoss Pad (`XY AXIS` for any `(slot, param)` + 4-scene `ZONES`).
//   - Persistent 12-Slot Rig Presets (`RIGS` tab -> `data_local/rigs.bin`) + 100-Amp `AMPS` tab.

#include "../dsp/clone_capture.hpp"
#include "../dsp/model_format.hpp"
#include "../dsp/pedalboard.hpp"
#include "fb_gfx.hpp"
#include "schematic_view.hpp"
#include "umap_view.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace nam3::ui {

struct TouchEvent {
    enum Type { DOWN, MOVE, UP };
    Type type;
    int x;
    int y;
};

struct Rect {
    int x, y, w, h;
    bool contains(int px, int py) const noexcept {
        return px >= x && px < x + w && py >= y && py < y + h;
    }
};

namespace pal {
    constexpr uint32_t BG        = gfx::rgb(11, 13, 19);
    constexpr uint32_t PANEL     = gfx::rgb(21, 25, 35);
    constexpr uint32_t PANEL_HI  = gfx::rgb(32, 38, 52);
    constexpr uint32_t BORDER    = gfx::rgb(52, 62, 84);
    constexpr uint32_t TEXT      = gfx::rgb(238, 242, 250);
    constexpr uint32_t MUTED     = gfx::rgb(138, 150, 175);
    constexpr uint32_t CYAN      = gfx::rgb(38, 212, 255);
    constexpr uint32_t AMBER     = gfx::rgb(255, 176, 46);
    constexpr uint32_t MAGENTA   = gfx::rgb(245, 72, 168);
    constexpr uint32_t GREEN     = gfx::rgb(52, 224, 132);
    constexpr uint32_t RED       = gfx::rgb(255, 76, 88);
    constexpr uint32_t VIOLET    = gfx::rgb(154, 102, 255);
    constexpr uint32_t TEAL      = gfx::rgb(36, 220, 200);
    constexpr uint32_t BLUE      = gfx::rgb(78, 146, 255);
}

struct AxisTarget {
    int32_t slot = -1; // -1 = global amp morph X/Y, 0..7 = modular slot
    int32_t param = 0;
    bool operator==(const AxisTarget& o) const noexcept { return slot == o.slot && param == o.param; }
};

struct RigSnapshot {
    char name[28] = "EMPTY RIG";
    uint8_t occupied = 0;
    uint8_t use_single_preset = 0;
    uint8_t pad_mode = 0;
    uint8_t pad0 = 0;
    uint32_t color = pal::CYAN;
    int32_t preset_idx = 0;
    uint32_t corners[4] = {0, 1, 2, 3};
    float morph_x = 0.15f;
    float morph_y = 0.15f;
    AxisTarget map_x{-1, 0};
    AxisTarget map_y{-1, 1};
    SlotConfig slots[NUM_SLOTS];
};

static constexpr uint32_t RIG_BANK_MAGIC = 0x52494736u; // "RIG6" (v4 with LiveWDF Circuit & Schematic Editor!)
static constexpr int NUM_RIG_PRESETS = 12;

class KaossUI {
public:
    enum Tab : int { TAB_PAD = 0, TAB_RIG = 1, TAB_RIGS = 2, TAB_AMPS = 3 };
    enum PadMode : int { MODE_XY = 0, MODE_ZONES = 1 };

    bool audio_paused = false;
    bool use_live_input = false;
    std::vector<std::string> di_names;
    int active_di_idx = 0;
    CloneCaptureManager clone_capture;

    void set_di_names(std::vector<std::string> names) {
        di_names = std::move(names);
        if (di_names.empty()) active_di_idx = 0;
        else active_di_idx = std::clamp(active_di_idx, 0, static_cast<int>(di_names.size()) - 1);
    }

    void cycle_di_loop(int delta = 1) noexcept {
        if (di_names.empty()) return;
        const int n = static_cast<int>(di_names.size());
        active_di_idx = (active_di_idx + delta + n) % n;
        use_live_input = false;
    }

    void init(ModelBundle& bundle, PedalboardEngine& engine, const char* rigs_file = "data_local/rigs.bin") {
        mut_bundle_ = &bundle;
        init(static_cast<const ModelBundle&>(bundle), engine, rigs_file);
    }

    void init(const ModelBundle& bundle, PedalboardEngine& engine, const char* rigs_file = "data_local/rigs.bin") {
        bundle_ = &bundle;
        engine_ = &engine;
        rigs_path_ = rigs_file ? rigs_file : "data_local/rigs.bin";
        z_cur_.assign(bundle.header.emb_dim, 0.0f);
        for (int i = 0; i < 4; ++i) {
            corners_[i] = std::min(bundle.header.corner_indices[i],
                                   static_cast<uint32_t>(std::max<size_t>(1, bundle.presets.size()) - 1));
        }
        selected_preset_ = static_cast<int>(corners_[0]);

        init_factory_rigs();
        load_rigs_from_disk();
        init_default_zones();

        recall_snapshot(rig_presets_[0]);
        active_rig_idx_ = 0;
    }

    void handle_touch(const TouchEvent& ev) {
        if (!bundle_ || !engine_) return;
        const bool is_down = (ev.type == TouchEvent::DOWN);
        const bool is_drag = (ev.type == TouchEvent::DOWN || ev.type == TouchEvent::MOVE);

        if (ev.type == TouchEvent::UP) {
            if (tab_ == TAB_RIG && circuit_submode_ == CIRCUIT_SCHEMATIC &&
                engine_->slots[selected_slot_].type.load(std::memory_order_relaxed) == SLOT_CIRCUIT) {
                float p4[4];
                for (int i = 0; i < 4; ++i) p4[i] = engine_->slots[selected_slot_].p[i].load(std::memory_order_relaxed);
                schematic_view_.handle_touch(2, ev.x, ev.y, engine_->livewdf_hosts[selected_slot_], p4);
            } else if (tab_ == TAB_AMPS && amps_submode_ == AMPS_UMAP) {
                umap_view_.handle_touch(2, ev.x, ev.y, *bundle_, *engine_, z_cur_);
            }
            active_drag_ = DRAG_NONE;
            return;
        }

        if (is_down && ev.y < 52) {
            if (tab_rect(0).contains(ev.x, ev.y)) {
                close_overlays();
                tab_ = TAB_PAD;
                return;
            }
            if (tab_rect(1).contains(ev.x, ev.y)) {
                close_overlays();
                tab_ = TAB_RIG;
                return;
            }
            if (rig_prev_rect().contains(ev.x, ev.y)) {
                step_active_rig(-1);
                return;
            }
            if (rig_next_rect().contains(ev.x, ev.y)) {
                step_active_rig(+1);
                return;
            }
            if (rig_box_rect().contains(ev.x, ev.y)) {
                set_tuner_open(false);
                cab_picker_open_ = false;
                reverb_picker_open_ = false;
                save_rig_armed_ = false;
                capture_zone_armed_ = false;
                if (tab_ == TAB_RIGS) {
                    tab_ = return_tab_;
                } else {
                    if (tab_ == TAB_PAD || tab_ == TAB_RIG) return_tab_ = tab_;
                    tab_ = TAB_RIGS;
                }
                return;
            }
            if (tap_btn_rect().contains(ev.x, ev.y)) {
                handle_tap_tempo();
                return;
            }
            if (tuner_btn_rect().contains(ev.x, ev.y)) {
                set_tuner_open(!tuner_open_);
                return;
            }
            if (!use_live_input && di_btn_rect().contains(ev.x, ev.y)) {
                cycle_di_loop(1);
                return;
            }
            if (ev.x >= 662) {
                set_tuner_open(false);
                cab_picker_open_ = false;
                reverb_picker_open_ = false;
                io_midi_open_ = !io_midi_open_;
                if (!io_midi_open_ && engine_) engine_->midi_router.learn_armed = false;
                return;
            }
            return;
        }

        if (io_midi_open_) {
            if (is_down && ev.y < 436) handle_io_midi_touch(ev);
            return;
        }

        if (tuner_open_) {
            if (is_down && ev.y < 436) handle_tuner_touch(ev);
            return;
        }

        if (is_down && ev.y >= 436) {
            if (play_btn_rect().contains(ev.x, ev.y)) { audio_paused = !audio_paused; return; }
            if (input_btn_rect().contains(ev.x, ev.y)) { use_live_input = !use_live_input; return; }
            for (int s = 0; s < NUM_SLOTS; ++s) {
                const Rect sr = bottom_slot_rect(s);
                if (sr.contains(ev.x, ev.y)) {
                    const int st = engine_->slots[s].type.load(std::memory_order_relaxed);
                    // Quick-bypass LED zone (left 22px) toggles pedal right from PAD without switching tabs!
                    if (st != SLOT_EMPTY && ((tab_ == TAB_RIG && selected_slot_ == s) || (ev.x < sr.x + 22))) {
                        toggle_slot(s);
                    } else {
                        selected_slot_ = s;
                        circuit_submode_ = CIRCUIT_KNOBS;
                        circuit_pot_page_ = 0;
                        cab_picker_open_ = false;
                        reverb_picker_open_ = false;
                        picking_effect_ = (st == SLOT_EMPTY);
                        tab_ = TAB_RIG;
                    }
                    return;
                }
            }
            return;
        }

        if (tab_ == TAB_PAD)       handle_pad_touch(ev, is_down, is_drag);
        else if (tab_ == TAB_RIG)  handle_rig_touch(ev, is_down, is_drag);
        else if (tab_ == TAB_RIGS) handle_rigs_touch(ev, is_down);
        else if (tab_ == TAB_AMPS) handle_amps_touch(ev, is_down, is_drag);
    }

    void render(gfx::Framebuffer& fb) {
        if (engine_) {
            for (int s = 0; s < NUM_SLOTS; ++s) engine_->livewdf_hosts[s].reclaim_retired();
            process_midi_queue();
        }
        if (mut_bundle_) {
            const int new_idx = clone_capture.poll_hot_reload(*mut_bundle_);
            if (new_idx >= 0) {
                select_single_preset(new_idx);
                umap_view_.focus_preset(*mut_bundle_, new_idx);
            }
        }
        fb.clear(pal::BG);
        draw_top_bar(fb);
        if (io_midi_open_)         draw_io_midi_overlay(fb);
        else if (tuner_open_)      draw_tuner_overlay(fb);
        else if (tab_ == TAB_PAD)  draw_pad_tab(fb);
        else if (tab_ == TAB_RIG)  draw_rig_tab(fb);
        else if (tab_ == TAB_RIGS) draw_rigs_tab(fb);
        else if (tab_ == TAB_AMPS) draw_amps_tab(fb);
        draw_bottom_bar(fb);
    }

private:
    enum DragMode { DRAG_NONE = 0, DRAG_PAD, DRAG_KNOB, DRAG_MIC_CONE, DRAG_LWDF_POT, DRAG_EXP_VIZ };
    enum CircuitSubMode { CIRCUIT_KNOBS = 0, CIRCUIT_BROWSE = 1, CIRCUIT_SCHEMATIC = 2, CIRCUIT_SCOPE = 3 };
    enum AmpsSubMode { AMPS_UMAP = 0, AMPS_LIST = 1, AMPS_CLONE = 2 };

    static constexpr int PAD_X = 14, PAD_Y = 58, PAD_W = 554, PAD_H = 368;
    static constexpr int SIDE_X = 580, SIDE_W = 206;

    static Rect tab_rect(int i) noexcept { return {8 + i * 72, 6, 68, 38}; }
    static Rect rig_prev_rect() noexcept { return {154, 6, 32, 38}; }
    static Rect rig_box_rect()  noexcept { return {188, 6, 184, 38}; }
    static Rect rig_next_rect() noexcept { return {374, 6, 32, 38}; }
    static Rect tap_btn_rect()  noexcept { return {412, 6, 86, 38}; }
    static Rect tuner_btn_rect() noexcept { return {504, 6, 58, 38}; }
    static Rect di_btn_rect()   noexcept { return {568, 6, 90, 38}; }
    static Rect play_btn_rect() noexcept { return {8, 442, 62, 32}; }
    static Rect input_btn_rect() noexcept { return {74, 442, 74, 32}; }
    static Rect bottom_slot_rect(int s) noexcept { return {156 + s * 80, 442, 74, 32}; }
    static Rect top_slot_rect(int s) noexcept { return {12 + s * 98, 56, 88, 58}; }
    static Rect pad_rect() noexcept { return {PAD_X, PAD_Y, PAD_W, PAD_H}; }

    // ---- Unified Musical Categories + Engine Tech Badges ([WDF]/[NAM]/[IR]/[DSP]/[PAR]) ----
    static const char* type_short(int t) noexcept {
        static constexpr const char* N[SLOT_TYPE_COUNT] = {
            "EMPTY", "GATE", "WAH", "DRIVE", "FUZZ", "AMP", "CAB",
            "EQ", "TREM", "OCTAVE", "DELAY", "REVERB", "CHORUS",
            "WHAMMY", "HARMONY", "SYNTH", "SPLIT", "SUM", "CIRCUIT",
            "COMP", "SHIMMER", "CLOUD", "CHAOS", "MODAL", "SPECTRAL",
            "LIFE", "BOW", "LOOPER",
            "GRAVITY", "BOIDS", "RTA-EQ", "DESTROY", "SWELL", "ACOUSTIC"
        };
        return N[std::clamp(t, 0, SLOT_TYPE_COUNT - 1)];
    }

    static const char* type_engine_badge(int t) noexcept {
        static constexpr const char* B[SLOT_TYPE_COUNT] = {
            "", "DSP", "WDF", "WDF", "WDF", "NAM", "IR",
            "DSP", "DSP", "DSP", "DSP", "IR+", "DSP",
            "DSP", "YIN", "SYN", "PAR", "PAR", "WDF",
            "DSP", "FDN", "GRN", "ODE", "PDE", "FFT",
            "CA", "WG", "LOP",
            "ODE", "SIM", "FFT", "LOF", "ENV", "DSP"
        };
        return B[std::clamp(t, 0, SLOT_TYPE_COUNT - 1)];
    }

    static uint32_t badge_color(int t) noexcept {
        switch (t) {
            case SLOT_WAH: case SLOT_DRIVE: case SLOT_FUZZ: case SLOT_CIRCUIT: case SLOT_LIFE: return pal::GREEN;
            case SLOT_AMP: case SLOT_SHIMMER: case SLOT_CLOUD: case SLOT_BOIDS: case SLOT_RTA_EQ: return pal::CYAN;
            case SLOT_CAB: case SLOT_MODAL: case SLOT_BOW: case SLOT_ACOUSTIC: return pal::AMBER;
            case SLOT_HARMONY: case SLOT_SPECTRAL: case SLOT_SWELL: return pal::TEAL;
            case SLOT_SYNTH: case SLOT_CHAOS: case SLOT_GRAVITY: return pal::VIOLET;
            case SLOT_SPLIT: case SLOT_SUM: case SLOT_DESTROY: return pal::MAGENTA;
            case SLOT_COMP: return pal::BLUE;
            case SLOT_LOOPER: return pal::RED;
            default: return pal::MUTED;
        }
    }

    static const char* type_full(int t) noexcept {
        static constexpr const char* N[SLOT_TYPE_COUNT] = {
            "EMPTY SLOT",
            "NOISE GATE",
            "CRYBABY GCB-95 WAH",
            "TS-9 / KLON / RAT OVERDRIVE",
            "FUZZ FACE / BIG MUFF PI",
            "UNIVERSAL AMP MODEL",
            "CABINET SPEAKER IR",
            "3-BAND ACTIVE EQ",
            "OPTICAL TREMOLO",
            "PITCH / OCTAVER",
            "ANALOG TAPE DELAY",
            "REVERB / IR LOADER",
            "ANALOG BBD CHORUS",
            "DIGITECH-STYLE WHAMMY",
            "INTELLIGENT HARMONIZER",
            "GUITAR-TO-ANALOG SYNTH",
            "PARALLEL SPLITTER",
            "PARALLEL MIX SUMMER",
            "LIVEWDF CIRCUIT",
            "STUDIO COMPRESSOR",
            "SHIMMER FDN REVERB",
            "GRANULAR CLOUD & FREEZE",
            "CHAOS & ODE PHYSICS LAB",
            "MODAL RESONATOR",
            "SPECTRAL & VOWEL MORPH",
            "2D LIFE / REACTION-DIFF",
            "HELMHOLTZ BOWED STRING",
            "QUANTIZED TAP LOOPER",
            "N-BODY GRAVITY DELAY",
            "BOIDS FLOCKING CHORUS",
            "10-BAND RTA GRAPHIC EQ",
            "LO-FI / RINGMOD / FOLD",
            "AUTO-SWELL & MU-TRON",
            "ACOUSTIC BODY & 12-STR",
        };
        return N[std::clamp(t, 0, SLOT_TYPE_COUNT - 1)];
    }

    static uint32_t type_color(int t) noexcept {
        static constexpr uint32_t C[SLOT_TYPE_COUNT] = {
            pal::MUTED, pal::BLUE, pal::AMBER, pal::GREEN, pal::MAGENTA, pal::CYAN, pal::AMBER,
            pal::BLUE, pal::AMBER, pal::MAGENTA, pal::VIOLET, pal::BLUE, pal::TEAL,
            pal::RED, pal::TEAL, pal::VIOLET, pal::MAGENTA, pal::MAGENTA, pal::GREEN,
            pal::BLUE, pal::CYAN, pal::TEAL, pal::MAGENTA, pal::AMBER, pal::VIOLET,
            pal::GREEN, pal::AMBER, pal::RED,
            pal::CYAN, pal::TEAL, pal::CYAN, pal::RED, pal::TEAL, pal::AMBER
        };
        return C[std::clamp(t, 0, SLOT_TYPE_COUNT - 1)];
    }

    static int type_num_params(int t) noexcept {
        switch (t) {
            case SLOT_GATE:     return 4;
            case SLOT_WAH:      return 2;
            case SLOT_DRIVE:    return 3;
            case SLOT_FUZZ:     return 3;
            case SLOT_AMP:      return 4;
            case SLOT_CAB:      return 4;
            case SLOT_EQ:       return 4;
            case SLOT_TREM:     return 3;
            case SLOT_OCTAVE:   return 4;
            case SLOT_DELAY:    return 4;
            case SLOT_REVERB:   return 4;
            case SLOT_CHORUS:   return 3;
            case SLOT_WHAMMY:   return 4;
            case SLOT_HARMONY:  return 4;
            case SLOT_SYNTH:    return 4;
            case SLOT_SPLIT:    return 1;
            case SLOT_SUM:      return 3;
            case SLOT_CIRCUIT:  return 4;
            case SLOT_COMP:     return 4;
            case SLOT_SHIMMER:  return 4;
            case SLOT_CLOUD:    return 4;
            case SLOT_CHAOS:    return 4;
            case SLOT_MODAL:    return 4;
            case SLOT_SPECTRAL: return 4;
            case SLOT_LIFE:     return 4;
            case SLOT_BOW:      return 4;
            case SLOT_LOOPER:   return 3;
            case SLOT_GRAVITY:  return 4;
            case SLOT_BOIDS:    return 4;
            case SLOT_RTA_EQ:   return 1;
            case SLOT_DESTROY:  return 4;
            case SLOT_SWELL:    return 4;
            case SLOT_ACOUSTIC: return 4;
            default:            return 0;
        }
    }

    static const char* param_label(int t, int p) noexcept {
        switch (t) {
            case SLOT_GATE:     { static constexpr const char* L[] = {"THRESH", "RELEASE", "HOLD", "RANGE"}; return L[p & 3]; }
            case SLOT_WAH:      { static constexpr const char* L[] = {"PEDAL", "Q RES"}; return L[p & 1]; }
            case SLOT_DRIVE:    { static constexpr const char* L[] = {"DRIVE", "TONE", "LEVEL"}; return L[std::clamp(p,0,2)]; }
            case SLOT_FUZZ:     { static constexpr const char* L[] = {"SUSTAIN", "VCC/LVL", "TONE"}; return L[std::clamp(p,0,2)]; }
            case SLOT_AMP:      { static constexpr const char* L[] = {"INPUT", "OUT", "MORPH X", "MORPH Y"}; return L[p & 3]; }
            case SLOT_CAB:      { static constexpr const char* L[] = {"CAP/EDGE", "DIST", "ANGLE", "LO CUT"}; return L[p & 3]; }
            case SLOT_EQ:       { static constexpr const char* L[] = {"BASS", "MID", "TREBLE", "LEVEL"}; return L[p & 3]; }
            case SLOT_TREM:     { static constexpr const char* L[] = {"RATE", "DEPTH", "SHAPE"}; return L[std::clamp(p,0,2)]; }
            case SLOT_OCTAVE:   { static constexpr const char* L[] = {"SUB -1", "OCT +1", "DRY", "TONE"}; return L[p & 3]; }
            case SLOT_DELAY:    { static constexpr const char* L[] = {"TIME", "FDBK", "MIX", "LPF"}; return L[p & 3]; }
            case SLOT_REVERB:   { static constexpr const char* L[] = {"DECAY", "MIX", "DAMP", "SIZE"}; return L[p & 3]; }
            case SLOT_CHORUS:   { static constexpr const char* L[] = {"RATE", "DEPTH", "MIX"}; return L[std::clamp(p,0,2)]; }
            case SLOT_WHAMMY:   { static constexpr const char* L[] = {"PEDAL", "MIX", "GLIDE", "TONE"}; return L[p & 3]; }
            case SLOT_HARMONY:  { static constexpr const char* L[] = {"KEY", "INTERVAL", "MIX", "TONE"}; return L[p & 3]; }
            case SLOT_SYNTH:    { static constexpr const char* L[] = {"CUTOFF", "RESO", "ENV MOD", "MIX"}; return L[p & 3]; }
            case SLOT_SPLIT:    return "XOVER";
            case SLOT_SUM:      { static constexpr const char* L[] = {"A/B MIX", "GAIN A", "GAIN B"}; return L[std::clamp(p,0,2)]; }
            case SLOT_CIRCUIT:  { static constexpr const char* L[] = {"POT 1", "POT 2", "POT 3", "POT 4"}; return L[p & 3]; }
            case SLOT_COMP:     { static constexpr const char* L[] = {"THRESH", "RATIO", "RELEASE", "MAKEUP"}; return L[p & 3]; }
            case SLOT_SHIMMER:  { static constexpr const char* L[] = {"DECAY", "SHIMMER", "MIX", "TONE"}; return L[p & 3]; }
            case SLOT_CLOUD:    { static constexpr const char* L[] = {"SIZE", "DENSITY", "MIX", "TONE"}; return L[p & 3]; }
            case SLOT_CHAOS:    { static constexpr const char* L[] = {"CHAOS/K", "RATE/F0", "MIX", "TONE"}; return L[p & 3]; }
            case SLOT_MODAL:    { static constexpr const char* L[] = {"DECAY", "STRIKE", "MIX", "TUNE"}; return L[p & 3]; }
            case SLOT_SPECTRAL: { static constexpr const char* L[] = {"MORPH", "RESO", "MIX", "TONE"}; return L[p & 3]; }
            case SLOT_LIFE:     { static constexpr const char* L[] = {"EVOLVE", "SENS", "MIX", "RESO"}; return L[p & 3]; }
            case SLOT_BOW:      { static constexpr const char* L[] = {"PRESS", "VELOC", "MIX", "TONE"}; return L[p & 3]; }
            case SLOT_LOOPER:   { static constexpr const char* L[] = {"LEVEL", "DUB FB", "TONE"}; return L[std::clamp(p,0,2)]; }
            case SLOT_GRAVITY:  { static constexpr const char* L[] = {"GRAV G", "FDBK", "MIX", "TONE"}; return L[p & 3]; }
            case SLOT_BOIDS:    { static constexpr const char* L[] = {"COHES", "SPEED", "MIX", "SPREAD"}; return L[p & 3]; }
            case SLOT_RTA_EQ:   return "OUTPUT";
            case SLOT_DESTROY:  { static constexpr const char* L[] = {"AMOUNT", "GRIT", "MIX", "TONE"}; return L[p & 3]; }
            case SLOT_SWELL:    { static constexpr const char* L[] = {"ATTACK", "SENS/Q", "MIX", "TONE"}; return L[p & 3]; }
            case SLOT_ACOUSTIC: { static constexpr const char* L[] = {"BODY", "TOP/12", "MIX", "LEVEL"}; return L[p & 3]; }
            default:            return "-";
        }
    }

    // Categorized 6-Tab Module Picker (5-6 spacious cards per tab = 33 engines!)
    static constexpr int PICK_CATS = 6;
    struct PickerCatDef {
        const char* name;
        uint32_t color;
        int count;
        int types[6];
        const char* desc[6];
    };
    static const PickerCatDef& picker_cat_def(int cat) noexcept {
        static constexpr PickerCatDef DEFS[PICK_CATS] = {
            {"DRIVE / DYN", pal::GREEN, 6,
             {SLOT_GATE, SLOT_COMP, SLOT_WAH, SLOT_DRIVE, SLOT_FUZZ, SLOT_CIRCUIT},
             {"HYSTERESIS NOISE GATE", "LA-2A OPTO / 1176 FET", "CRYBABY GCB-95 WAH",
              "TS-9 / KLON / RAT WDF", "FUZZ FACE / BIG MUFF", "164 LIVEWDF SCHEMATICS"}},
            {"AMP / EQ", pal::CYAN, 5,
             {SLOT_AMP, SLOT_CAB, SLOT_EQ, SLOT_RTA_EQ, SLOT_ACOUSTIC},
             {"UNIVERSAL NEURAL AMP", "35 CAB IRs + 6 MICS", "3-BAND ACTIVE EQ",
              "DRAWABLE 10-BAND RTA EQ", "DREADNOUGHT / 12-STR"}},
            {"MOD / FX", pal::TEAL, 6,
             {SLOT_TREM, SLOT_CHORUS, SLOT_SWELL, SLOT_DESTROY, SLOT_OCTAVE, SLOT_WHAMMY},
             {"OPTICAL TREMOLO (SYNC)", "STEREO BBD CHORUS", "AUTO-SWELL / MU-TRON III",
              "VINYL/8-BIT/RING/FOLD", "SUB -1 / UP +1 OCTAVE", "DIGITECH WHAMMY SHIFT"}},
            {"TIME / LOOP", pal::VIOLET, 5,
             {SLOT_DELAY, SLOT_REVERB, SLOT_SHIMMER, SLOT_CLOUD, SLOT_LOOPER},
             {"STEREO PING-PONG TAPE", "PLATE + 22 LONG IRs", "OCT/5TH/BLACKHOLE FDN",
              "8-GRAIN CHORD FREEZE", "20s QUANTIZED LOOPER"}},
            {"PHYSICS LAB", pal::MAGENTA, 6,
             {SLOT_CHAOS, SLOT_MODAL, SLOT_SPECTRAL, SLOT_LIFE, SLOT_GRAVITY, SLOT_BOIDS},
             {"DUFFING/LORENZ/KURAMOTO", "16-MODE PLATE/SITAR PDE", "VOWEL MORPH + STFT FFT",
              "2D GRAY-SCOTT / LIFE", "N-BODY ORBITAL DELAY", "12-BOID FLOCK CHORUS"}},
            {"SYNTH / PAR", pal::AMBER, 5,
             {SLOT_HARMONY, SLOT_SYNTH, SLOT_BOW, SLOT_SPLIT, SLOT_SUM},
             {"YIN SCALE HARMONIZER", "VIRTUAL ANALOG SYNTH", "HELMHOLTZ BOW / EBOW",
              "PARALLEL CHAIN SPLIT", "PARALLEL A/B SUMMER"}},
        };
        return DEFS[std::clamp(cat, 0, PICK_CATS - 1)];
    }

    void format_slot_param(int t, int p, float norm, char* buf, size_t n) const noexcept {
        const float u = std::clamp(norm, 0.0f, 1.0f);
        switch (t) {
            case SLOT_GATE:
                if (p == 0)      std::snprintf(buf, n, "%.0f dB", -80.0f + u * 65.0f);
                else if (p == 1) std::snprintf(buf, n, "%.0f ms", 10.0f + u * 390.0f);
                else if (p == 2) std::snprintf(buf, n, "%.0f ms", 5.0f + u * 145.0f);
                else             std::snprintf(buf, n, "-%.0f dB", u * 80.0f);
                break;
            case SLOT_WAH:
                if (p == 0) std::snprintf(buf, n, "%.0f Hz", 380.0f * std::pow(2150.0f / 380.0f, u));
                else        std::snprintf(buf, n, "Q %.1f", 1.5f + u * 7.5f);
                break;
            case SLOT_DRIVE:
                if (p == 2) std::snprintf(buf, n, "%.0f%%", u * 140.0f);
                else        std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_FUZZ: {
                const int fm = engine_ ? engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed) : 0;
                if (p == 1 && fm == 0) std::snprintf(buf, n, "%.1f V", 2.5f + u * 6.5f);
                else if (p == 1)       std::snprintf(buf, n, "%.0f%%", (0.15f + u * 1.45f) * 100.0f);
                else                   std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            }
            case SLOT_AMP:
                if (p == 0)      std::snprintf(buf, n, "%.2fx", 0.25f + u * 2.25f);
                else if (p == 1) std::snprintf(buf, n, "%.0f%%", u * 135.0f);
                else             std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_CAB:
                if (p == 0)      std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                else if (p == 1) std::snprintf(buf, n, "%.1f\"", 0.5f + u * 17.5f);
                else if (p == 2) std::snprintf(buf, n, "%.0f deg", u * 45.0f);
                else             std::snprintf(buf, n, "%.0f Hz", 30.0f + u * 170.0f);
                break;
            case SLOT_EQ:
                std::snprintf(buf, n, "%+.1fdB", (u - 0.5f) * 24.0f);
                break;
            case SLOT_TREM:
                if (p == 0) std::snprintf(buf, n, "%.1f Hz", 0.8f + u * 13.2f);
                else        std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_OCTAVE:
                if (p == 3) std::snprintf(buf, n, "%.1fkHz", (800.0f + u * 7200.0f) * 0.001f);
                else        std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_DELAY:
                if (p == 0)      std::snprintf(buf, n, "%.0f ms", (0.04f + u * 0.84f) * 1000.0f);
                else if (p == 1) std::snprintf(buf, n, "%.0f%%", u * 94.0f);
                else if (p == 2) std::snprintf(buf, n, "%.0f%%", u * 85.0f);
                else             std::snprintf(buf, n, "%.1fkHz", (600.0f + u * 5400.0f) * 0.001f);
                break;
            case SLOT_REVERB: {
                const int rm = engine_ ? engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed) : 0;
                if (rm >= 1) {
                    if (p == 0)      std::snprintf(buf, n, "%.0f%%", (0.15f + u * 0.85f) * 100.0f);
                    else if (p == 1) std::snprintf(buf, n, "%.0f%%", u * 90.0f);
                    else if (p == 2) std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                    else             std::snprintf(buf, n, "%.0f ms", u * 120.0f);
                } else {
                    if (p == 2)      std::snprintf(buf, n, "%.1fkHz", (900.0f + u * 7100.0f) * 0.001f);
                    else if (p == 1) std::snprintf(buf, n, "%.0f%%", u * 90.0f);
                    else             std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                }
                break;
            }
            case SLOT_CHORUS:
                if (p == 0)      std::snprintf(buf, n, "%.2fHz", 0.2f + u * 3.5f);
                else if (p == 2) std::snprintf(buf, n, "%.0f%%", u * 85.0f);
                else             std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_WHAMMY:
                if (p == 3) std::snprintf(buf, n, "%.1fkHz", (1200.0f + u * 7800.0f) * 0.001f);
                else        std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_HARMONY: {
                static constexpr const char* KEYS[12] = {"C","C#","D","Eb","E","F","F#","G","Ab","A","Bb","B"};
                static constexpr const char* DEGS[9]  = {"-6TH","-5TH","-4TH","-3RD","+3RD","+4TH","+5TH","+6TH","+OCT"};
                if (p == 0)      std::snprintf(buf, n, "%s", KEYS[std::clamp(static_cast<int>(std::round(u * 11.0f)), 0, 11)]);
                else if (p == 1) std::snprintf(buf, n, "%s", DEGS[std::clamp(static_cast<int>(std::round(u * 8.0f)), 0, 8)]);
                else if (p == 3) std::snprintf(buf, n, "%.1fkHz", (1200.0f + u * 6800.0f) * 0.001f);
                else             std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            }
            case SLOT_SYNTH:
                if (p == 0) std::snprintf(buf, n, "%.0f Hz", 120.0f * std::pow(9000.0f / 120.0f, u));
                else        std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_SPLIT:
                std::snprintf(buf, n, "%.0f Hz", 80.0f * std::pow(2000.0f / 80.0f, u));
                break;
            case SLOT_SUM:
                if (p == 0) std::snprintf(buf, n, "A%2.0f/B%2.0f", (1.0f - u) * 100.0f, u * 100.0f);
                else        std::snprintf(buf, n, "%.0f%%", u * 140.0f);
                break;
            case SLOT_CIRCUIT:
                std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_COMP:
                if (p == 0)      std::snprintf(buf, n, "%.0fdB", -48.0f + u * 44.0f);
                else if (p == 1) std::snprintf(buf, n, "%.1f:1", 1.5f + u * 14.5f);
                else if (p == 2) std::snprintf(buf, n, "%.0fms", 20.0f + u * 580.0f);
                else             std::snprintf(buf, n, "+%.1fdB", u * 20.0f);
                break;
            case SLOT_SHIMMER:
                if (p == 2) std::snprintf(buf, n, "%.0f%%", u * 90.0f);
                else        std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_CLOUD:
                if (p == 0) std::snprintf(buf, n, "%.0fms", 45.0f + u * 360.0f);
                else        std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_CHAOS: {
                const int cm = engine_ ? engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed) : 0;
                if (cm == 2 && p == 1) {
                    const char* hl = (u < 0.25f) ? "1x F0" : (u < 0.55f ? "+5TH" : (u < 0.85f ? "+OCT" : "+12TH"));
                    std::snprintf(buf, n, "%s", hl);
                } else {
                    std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                }
                break;
            }
            case SLOT_MODAL:
                if (p == 3) std::snprintf(buf, n, "%+.0fst", (u - 0.5f) * 24.0f);
                else        std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_SPECTRAL: {
                const int sm = engine_ ? engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed) : 0;
                if (sm == 0 && p == 0) {
                    static constexpr const char* VW[5] = {"OO", "OH", "AH", "EH", "EE"};
                    std::snprintf(buf, n, "%s", VW[std::clamp(static_cast<int>(std::round(u * 4.0f)), 0, 4)]);
                } else {
                    std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                }
                break;
            }
            case SLOT_LIFE:
            case SLOT_BOW:
                std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_LOOPER:
                if (p == 0)      std::snprintf(buf, n, "%.0f%%", u * 140.0f);
                else if (p == 1) std::snprintf(buf, n, "%.0f%%", (0.55f + u * 0.45f) * 100.0f);
                else             std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            case SLOT_RTA_EQ:
                std::snprintf(buf, n, "%+.1fdB", (u - 0.5f) * 24.0f);
                break;
            case SLOT_GRAVITY:
            case SLOT_BOIDS:
            case SLOT_DESTROY:
            case SLOT_SWELL:
            case SLOT_ACOUSTIC:
                std::snprintf(buf, n, "%.0f%%", u * 100.0f);
                break;
            default:
                std::snprintf(buf, n, "-");
                break;
        }
    }

    // Check if slot `s` currently sits inside an active `SPLIT ... SUM` parallel region
    bool slot_in_parallel_zone(int s) const noexcept {
        bool split_seen = false;
        for (int i = 0; i < NUM_SLOTS; ++i) {
            const int t = engine_->slots[i].type.load(std::memory_order_relaxed);
            if (t == SLOT_SPLIT) { split_seen = true; continue; }
            if (t == SLOT_SUM)   { split_seen = false; continue; }
            if (i == s) return split_seen;
        }
        return false;
    }

    // ---- Generic AxisTarget Helpers ----
    std::vector<AxisTarget> list_all_targets() const {
        std::vector<AxisTarget> out;
        out.push_back({-1, 0});
        out.push_back({-1, 1});
        for (int s = 0; s < NUM_SLOTS; ++s) {
            const int t = engine_->slots[s].type.load(std::memory_order_relaxed);
            const int np = type_num_params(t);
            for (int p = 0; p < np; ++p) {
                if (t == SLOT_AMP && (p == 2 || p == 3)) continue;
                out.push_back({s, p});
            }
        }
        return out;
    }

    void cycle_axis(AxisTarget& tgt, int dir) const {
        auto all = list_all_targets();
        if (all.empty()) return;
        int cur = 0;
        for (size_t i = 0; i < all.size(); ++i) {
            if (all[i] == tgt) { cur = static_cast<int>(i); break; }
        }
        const int n = static_cast<int>(all.size());
        tgt = all[(cur + dir + n) % n];
    }

    float get_target_norm(const AxisTarget& tgt) const noexcept {
        if (tgt.slot < 0) return (tgt.param == 0) ? morph_x_ : morph_y_;
        if (tgt.slot >= NUM_SLOTS) return 0.0f;
        const int t = engine_->slots[tgt.slot].type.load(std::memory_order_relaxed);
        if (t == SLOT_AMP && tgt.param == 2) return morph_x_;
        if (t == SLOT_AMP && tgt.param == 3) return morph_y_;
        return engine_->slots[tgt.slot].p[std::clamp(tgt.param, 0, MAX_SLOT_PARAMS - 1)].load(std::memory_order_relaxed);
    }

    void set_target_norm(const AxisTarget& tgt, float norm, bool auto_enable) {
        const float u = std::clamp(norm, 0.0f, 1.0f);
        if (tgt.slot < 0) {
            if (tgt.param == 0) apply_morph(u, morph_y_);
            else                apply_morph(morph_x_, u);
            return;
        }
        if (tgt.slot >= NUM_SLOTS) return;
        const int t = engine_->slots[tgt.slot].type.load(std::memory_order_relaxed);
        if (t == SLOT_EMPTY) return;
        if (auto_enable) engine_->slots[tgt.slot].enabled.store(true, std::memory_order_relaxed);
        if (t == SLOT_AMP && tgt.param == 2) { apply_morph(u, morph_y_); rig_dirty_ = true; return; }
        if (t == SLOT_AMP && tgt.param == 3) { apply_morph(morph_x_, u); rig_dirty_ = true; return; }
        engine_->slots[tgt.slot].p[std::clamp(tgt.param, 0, MAX_SLOT_PARAMS - 1)].store(u, std::memory_order_relaxed);
        // Dragging Delay/Trem/Chorus rate knob manually releases tempo subdivision lock back to FREE
        if (tgt.param == 0 && (t == SLOT_DELAY || t == SLOT_TREM || t == SLOT_CHORUS)) {
            engine_->slots[tgt.slot].mode.store(0, std::memory_order_relaxed);
        }
        rig_dirty_ = true;
    }

    static float default_param_value(int t, int p) noexcept {
        switch (t) {
            case SLOT_EQ:     return 0.5f; // 0 dB flat
            case SLOT_AMP:    return (p == 0) ? 0.35f : (p == 1 ? 0.74f : 0.5f);
            case SLOT_CAB:    return (p == 0) ? 0.25f : (p == 1 ? 0.15f : (p == 2 ? 0.0f : 0.25f));
            case SLOT_DELAY:  return (p == 0) ? 0.42f : (p == 1 ? 0.35f : (p == 2 ? 0.32f : 0.55f));
            case SLOT_REVERB: return (p == 0) ? 0.70f : (p == 1 ? 0.32f : (p == 2 ? 0.55f : 0.15f));
            case SLOT_SUM:    return (p == 0) ? 0.5f : 0.72f;
            case SLOT_GATE:   return (p == 0) ? 0.35f : (p == 1 ? 0.30f : (p == 2 ? 0.20f : 0.85f));
            default:          return 0.5f;
        }
    }

    bool check_knob_double_tap(const AxisTarget& tgt) noexcept {
        const auto now = std::chrono::steady_clock::now();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_knob_tap_time_).count();
        const bool is_dbl = (last_knob_tap_valid_ && last_knob_tap_target_ == tgt && ms >= 25 && ms <= 340);
        last_knob_tap_time_ = now;
        last_knob_tap_target_ = tgt;
        last_knob_tap_valid_ = !is_dbl;
        if (is_dbl) {
            const int st = (tgt.slot >= 0 && tgt.slot < NUM_SLOTS)
                ? engine_->slots[tgt.slot].type.load(std::memory_order_relaxed) : SLOT_AMP;
            set_target_norm(tgt, default_param_value(st, tgt.param), false);
        }
        return is_dbl;
    }

    void close_overlays() noexcept {
        set_tuner_open(false);
        io_midi_open_ = false;
        if (engine_) engine_->midi_router.learn_armed = false;
        cab_picker_open_ = false;
        reverb_picker_open_ = false;
        save_rig_armed_ = false;
        capture_zone_armed_ = false;
    }

    void set_tuner_open(bool open) noexcept {
        tuner_open_ = open;
        if (engine_) {
            engine_->telemetry.tuner_enabled.store(open, std::memory_order_relaxed);
            if (!open) engine_->telemetry.tuner_mute.store(false, std::memory_order_relaxed);
        }
    }

    void step_active_rig(int delta) {
        int cur = std::clamp(active_rig_idx_, 0, NUM_RIG_PRESETS - 1);
        for (int k = 1; k <= NUM_RIG_PRESETS; ++k) {
            int cand = (cur + delta * k + NUM_RIG_PRESETS * 4) % NUM_RIG_PRESETS;
            if (rig_presets_[cand].occupied) {
                recall_snapshot(rig_presets_[cand]);
                active_rig_idx_ = cand;
                rig_dirty_ = false;
                return;
            }
        }
    }

    void apply_tempo_to_slot(int s, bool force_delay_sync) noexcept {
        if (!engine_ || s < 0 || s >= NUM_SLOTS) return;
        const int st = engine_->slots[s].type.load(std::memory_order_relaxed);
        const int m  = engine_->slots[s].mode.load(std::memory_order_relaxed);
        const float beat_sec = 60.0f / std::clamp(tap_bpm_, 40.0f, 240.0f);
        if (st == SLOT_DELAY) {
            if (m == 0 && !force_delay_sync) return;
            static constexpr float DMULT[6] = {1.0f, 1.0f, 0.75f, 0.5f, 0.333333f, 0.25f};
            const int idx = std::clamp(m, 0, 5);
            const float sec = beat_sec * DMULT[idx];
            const float u = std::clamp((sec - 0.04f) / 0.84f, 0.0f, 1.0f);
            engine_->slots[s].p[0].store(u, std::memory_order_relaxed);
        } else if (st == SLOT_TREM && m >= 1) {
            static constexpr float TMULT[5] = {1.0f, 1.0f, 2.0f, 3.0f, 4.0f};
            const float hz = (1.0f / beat_sec) * TMULT[std::clamp(m, 1, 4)];
            const float u = std::clamp((hz - 0.8f) / 13.2f, 0.0f, 1.0f);
            engine_->slots[s].p[0].store(u, std::memory_order_relaxed);
        } else if (st == SLOT_CHORUS && m >= 1) {
            static constexpr float CMULT[4] = {1.0f, 0.5f, 1.0f, 2.0f};
            const float hz = (1.0f / beat_sec) * CMULT[std::clamp(m, 1, 3)];
            const float u = std::clamp((hz - 0.2f) / 3.5f, 0.0f, 1.0f);
            engine_->slots[s].p[0].store(u, std::memory_order_relaxed);
        }
    }

    void handle_tap_tempo() noexcept {
        const auto now = std::chrono::steady_clock::now();
        if (tap_has_prev_) {
            const float dt_ms = std::chrono::duration<float, std::milli>(now - last_tap_time_).count();
            if (dt_ms > 2000.0f) {
                tap_interval_cnt_ = 0;
            } else if (dt_ms >= 240.0f && dt_ms <= 1550.0f) {
                tap_intervals_ms_[tap_interval_cnt_ % 4] = dt_ms;
                tap_interval_cnt_++;
                const int n = std::min(tap_interval_cnt_, 4);
                float sum = 0.0f;
                for (int i = 0; i < n; ++i) sum += tap_intervals_ms_[i];
                tap_bpm_ = std::clamp(60000.0f / (sum / static_cast<float>(n)), 40.0f, 240.0f);
            }
        }
        last_tap_time_ = now;
        beat_anchor_ = now;
        tap_has_prev_ = true;
        if (engine_ && engine_->looper) engine_->looper->bpm.store(tap_bpm_, std::memory_order_relaxed);
        for (int s = 0; s < NUM_SLOTS; ++s) apply_tempo_to_slot(s, true);
    }

    void process_midi_queue() {
        if (!engine_) return;
        MidiEvent ev;
        while (engine_->midi_queue.pop(ev)) {
            if (engine_->midi_router.consume_learn(ev, "data_local/midi_map.bin")) {
                continue;
            }
            const auto& mr = engine_->midi_router;
            for (int i = 0; i < mr.num_bindings; ++i) {
                const auto& b = mr.bindings[i];
                if (b.kind != ev.kind) continue;
                if (b.action == MIDI_ACT_RIG_PC && ev.kind == MIDI_KIND_PC) {
                    const int ri = static_cast<int>(ev.data1) % NUM_RIG_PRESETS;
                    if (rig_presets_[ri].occupied) {
                        recall_snapshot(rig_presets_[ri]);
                        active_rig_idx_ = ri;
                        rig_dirty_ = false;
                    }
                    continue;
                }
                if (b.number != ev.data1) continue;
                const float norm = static_cast<float>(ev.data2) / 127.0f;
                const bool trig = (ev.kind != MIDI_KIND_CC) || (ev.data2 >= 64);
                switch (b.action) {
                    case MIDI_ACT_RIG_PREV:        if (trig) step_active_rig(-1); break;
                    case MIDI_ACT_RIG_NEXT:        if (trig) step_active_rig(+1); break;
                    case MIDI_ACT_TAP_TEMPO:       if (trig) handle_tap_tempo(); break;
                    case MIDI_ACT_TUNER_TOGGLE:    if (trig) set_tuner_open(!tuner_open_); break;
                    case MIDI_ACT_SLOT_TOGGLE:
                        if (trig && b.slot >= 0 && b.slot < NUM_SLOTS) toggle_slot(b.slot);
                        break;
                    case MIDI_ACT_CLOUD_FREEZE:
                        if (trig) {
                            for (int s = 0; s < NUM_SLOTS; ++s) {
                                if (engine_->slots[s].type.load(std::memory_order_relaxed) == SLOT_CLOUD) {
                                    int m = engine_->slots[s].mode.load(std::memory_order_relaxed);
                                    engine_->slots[s].mode.store(m ^ (1 << 8), std::memory_order_relaxed);
                                }
                            }
                        }
                        break;
                    case MIDI_ACT_LOOPER_REC_PLAY:
                        if (trig && engine_->looper) engine_->looper->trigger_cmd(TapLooperPedal::CMD_REC_PLAY);
                        break;
                    case MIDI_ACT_LOOPER_STOP:
                        if (trig && engine_->looper) engine_->looper->trigger_cmd(TapLooperPedal::CMD_STOP_PLAY);
                        break;
                    case MIDI_ACT_LOOPER_UNDO:
                        if (trig && engine_->looper) engine_->looper->trigger_cmd(TapLooperPedal::CMD_UNDO);
                        break;
                    case MIDI_ACT_PARAM_CC:
                        set_target_norm({b.slot, b.param}, norm, false);
                        break;
                    case MIDI_ACT_PAD_X:
                        set_target_norm(map_x_, norm, false);
                        break;
                    case MIDI_ACT_PAD_Y:
                        set_target_norm(map_y_, norm, false);
                        break;
                    default: break;
                }
            }
        }
    }

    void format_target_name(const AxisTarget& tgt, char* buf, size_t n) const noexcept {
        if (tgt.slot < 0) {
            std::snprintf(buf, n, "%s", tgt.param == 0 ? "AMP MORPH X" : "AMP MORPH Y");
            return;
        }
        const int t = engine_->slots[tgt.slot].type.load(std::memory_order_relaxed);
        if (t == SLOT_EMPTY) { std::snprintf(buf, n, "S%d: EMPTY", tgt.slot + 1); return; }
        if (t == SLOT_CIRCUIT && engine_->livewdf_hosts[tgt.slot].has_doc &&
            tgt.param >= 0 && tgt.param < engine_->livewdf_hosts[tgt.slot].pot_count) {
            std::snprintf(buf, n, "S%d WDF %s", tgt.slot + 1,
                          engine_->livewdf_hosts[tgt.slot].pot_names[tgt.param].c_str());
            return;
        }
        std::snprintf(buf, n, "S%d %s %s", tgt.slot + 1, type_short(t), param_label(t, tgt.param));
    }

    void format_target_val(const AxisTarget& tgt, char* buf, size_t n) const noexcept {
        if (tgt.slot < 0) { std::snprintf(buf, n, "%.0f%%", get_target_norm(tgt) * 100.0f); return; }
        const int t = engine_->slots[tgt.slot].type.load(std::memory_order_relaxed);
        format_slot_param(t, tgt.param, get_target_norm(tgt), buf, n);
    }

    uint32_t target_color(const AxisTarget& tgt) const noexcept {
        if (tgt.slot < 0) return pal::CYAN;
        return type_color(engine_->slots[tgt.slot].type.load(std::memory_order_relaxed));
    }

    void toggle_slot(int s) {
        auto& sl = engine_->slots[s];
        sl.enabled.store(!sl.enabled.load(std::memory_order_relaxed), std::memory_order_relaxed);
        rig_dirty_ = true;
    }

    void apply_morph(float u, float v) {
        morph_x_ = std::clamp(u, 0.0f, 1.0f);
        morph_y_ = std::clamp(v, 0.0f, 1.0f);
        for (int s = 0; s < NUM_SLOTS; ++s) {
            if (engine_->slots[s].type.load(std::memory_order_relaxed) == SLOT_AMP) {
                engine_->slots[s].p[2].store(morph_x_, std::memory_order_relaxed);
                engine_->slots[s].p[3].store(morph_y_, std::memory_order_relaxed);
            }
        }
        if (!bundle_ || bundle_->presets.empty()) return;

        const float w0 = (1.0f - morph_x_) * (1.0f - morph_y_);
        const float w1 = morph_x_ * (1.0f - morph_y_);
        const float w2 = (1.0f - morph_x_) * morph_y_;
        const float w3 = morph_x_ * morph_y_;
        const auto& z0 = bundle_->presets[corners_[0]].z;
        const auto& z1 = bundle_->presets[corners_[1]].z;
        const auto& z2 = bundle_->presets[corners_[2]].z;
        const auto& z3 = bundle_->presets[corners_[3]].z;
        for (size_t i = 0; i < z_cur_.size(); ++i) {
            z_cur_[i] = w0 * z0[i] + w1 * z1[i] + w2 * z2[i] + w3 * z3[i];
        }
        const float trim = std::exp(
            w0 * std::log(std::max(0.05f, bundle_->presets[corners_[0]].out_trim)) +
            w1 * std::log(std::max(0.05f, bundle_->presets[corners_[1]].out_trim)) +
            w2 * std::log(std::max(0.05f, bundle_->presets[corners_[2]].out_trim)) +
            w3 * std::log(std::max(0.05f, bundle_->presets[corners_[3]].out_trim))
        );
        morph_mode_active_ = true;
        engine_->amp_ab_mode.store(0, std::memory_order_relaxed);
        engine_->update_amp_embedding(z_cur_.data(), trim);
    }

    void select_single_preset(int idx) {
        if (!bundle_ || idx < 0 || idx >= static_cast<int>(bundle_->presets.size())) return;
        selected_preset_ = idx;
        morph_mode_active_ = false;
        z_cur_ = bundle_->presets[idx].z;
        engine_->update_amp_embedding(z_cur_.data(), bundle_->presets[idx].out_trim);
        engine_->select_ref_preset(idx);
        umap_view_.focus_preset(*bundle_, idx);
    }

    // ---- Rig Snapshots & Factory Starter Rigs (showcasing TS-9, Parallel Chains, Gate, Octave, Reverb!) ----
    RigSnapshot capture_current_snapshot(const char* name, uint32_t col) const {
        RigSnapshot r{};
        std::snprintf(r.name, sizeof(r.name), "%s", name);
        r.occupied = 1;
        r.use_single_preset = morph_mode_active_ ? 0 : 1;
        r.pad_mode = static_cast<uint8_t>(pad_mode_);
        r.color = col;
        r.preset_idx = selected_preset_;
        for (int i = 0; i < 4; ++i) r.corners[i] = corners_[i];
        r.morph_x = morph_x_;
        r.morph_y = morph_y_;
        r.map_x = map_x_;
        r.map_y = map_y_;
        for (int s = 0; s < NUM_SLOTS; ++s) r.slots[s] = engine_->slots[s].snapshot();
        return r;
    }

    void recall_snapshot(const RigSnapshot& r) {
        if (!r.occupied) return;
        for (int s = 0; s < NUM_SLOTS; ++s) {
            engine_->slots[s].load_from(r.slots[s]);
            if (r.slots[s].type == SLOT_CIRCUIT && !engine_->livewdf_catalog.entries.empty()) {
                const int idx = std::min<int>(r.slots[s].mode,
                                              static_cast<int>(engine_->livewdf_catalog.entries.size()) - 1);
                engine_->load_livewdf_circuit(s, idx);
                // Re-apply saved knob positions after loading the circuit
                for (int k = 0; k < 4; ++k) {
                    engine_->slots[s].p[k].store(r.slots[s].p[k], std::memory_order_relaxed);
                }
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (bundle_ && !bundle_->presets.empty()) {
                corners_[i] = std::min(r.corners[i], static_cast<uint32_t>(bundle_->presets.size() - 1));
            }
        }
        map_x_ = r.map_x;
        map_y_ = r.map_y;
        if (r.use_single_preset) select_single_preset(r.preset_idx);
        else apply_morph(r.morph_x, r.morph_y);
        rig_dirty_ = false;
    }

    void init_factory_rigs() {
        for (int i = 0; i < NUM_RIG_PRESETS; ++i) {
            rig_presets_[i] = RigSnapshot{};
            std::snprintf(rig_presets_[i].name, sizeof(rig_presets_[i].name), "USER SLOT %02d", i + 1);
            rig_presets_[i].occupied = 0;
        }

        auto mk_base = [&](const char* name, uint32_t col, float mx, float my) {
            RigSnapshot r{};
            std::snprintf(r.name, sizeof(r.name), "%s", name);
            r.occupied = 1;
            r.color = col;
            for (int i = 0; i < 4; ++i) r.corners[i] = corners_[i];
            r.morph_x = mx; r.morph_y = my;
            for (int s = 0; s < NUM_SLOTS; ++s) r.slots[s] = make_default_slot(SLOT_EMPTY);
            return r;
        };

        // 0: Classic TS-9 + NAM Amp + Cab + Plate Reverb
        {
            auto r = mk_base("TS-9 CLASSIC MORPH", pal::CYAN, 0.15f, 0.15f);
            r.slots[1] = make_default_slot(SLOT_DRIVE);  r.slots[1].enabled = 0;
            r.slots[2] = make_default_slot(SLOT_AMP);
            r.slots[3] = make_default_slot(SLOT_CAB);
            r.slots[4] = make_default_slot(SLOT_REVERB); r.slots[4].enabled = 1; r.slots[4].p[1] = 0.28f;
            r.map_x = {-1, 0}; r.map_y = {-1, 1};
            rig_presets_[0] = r;
        }
        // 1: PARALLEL DELAY + PLATE REVERB (studio wet/wet split!)
        {
            auto r = mk_base("PARALLEL DLY + REV", pal::VIOLET, 0.10f, 0.10f);
            r.slots[0] = make_default_slot(SLOT_AMP);
            r.slots[1] = make_default_slot(SLOT_CAB);
            r.slots[2] = make_default_slot(SLOT_SPLIT); // Full parallel split!
            r.slots[3] = make_default_slot(SLOT_DELAY);  r.slots[3].lane = 0; r.slots[3].p[2] = 0.65f; // Path A
            r.slots[4] = make_default_slot(SLOT_REVERB); r.slots[4].lane = 1; r.slots[4].p[0] = 0.78f; r.slots[4].p[1] = 0.70f; // Path B
            r.slots[5] = make_default_slot(SLOT_SUM);    r.slots[5].p[0] = 0.50f;
            r.map_x = {3, 0}; r.map_y = {5, 0}; // Delay Time x Parallel A/B Blend!
            rig_presets_[1] = r;
        }
        // 2: TIGHT METAL RIG (Gate -> TS-9 Boost -> High-Gain Amp -> Cab -> 3-Band EQ)
        {
            auto r = mk_base("TIGHT METAL GATE", pal::RED, 0.96f, 0.96f);
            r.slots[0] = make_default_slot(SLOT_GATE);   r.slots[0].p[0] = 0.48f;
            r.slots[1] = make_default_slot(SLOT_DRIVE);  r.slots[1].p[0] = 0.15f; r.slots[1].p[1] = 0.72f; r.slots[1].p[2] = 0.80f;
            r.slots[2] = make_default_slot(SLOT_AMP);
            r.slots[3] = make_default_slot(SLOT_CAB);
            if (bundle_ && bundle_->cabs.size() > 5) r.slots[3].mode = 5;
            r.slots[4] = make_default_slot(SLOT_EQ);     r.slots[4].p[0] = 0.58f; r.slots[4].p[1] = 0.42f; r.slots[4].p[2] = 0.60f;
            r.map_x = {1, 0}; r.map_y = {4, 1}; // TS-9 Drive x EQ Mid Scoop!
            rig_presets_[2] = r;
        }
        // 3: BI-AMP CROSSOVER OCTAVE + FUZZ (Lows -> Sub-Octave Clean, Highs -> Starved Fuzz!)
        {
            auto r = mk_base("BI-AMP XOVER FUZZ", pal::MAGENTA, 0.45f, 0.55f);
            r.slots[0] = make_default_slot(SLOT_SPLIT);  r.slots[0].mode = 1; r.slots[0].p[0] = 0.35f; // Xover ~280Hz!
            r.slots[1] = make_default_slot(SLOT_FUZZ);   r.slots[1].lane = 0; r.slots[1].p[1] = 0.30f; // Highs -> Fuzz
            r.slots[2] = make_default_slot(SLOT_OCTAVE); r.slots[2].lane = 1; r.slots[2].p[0] = 0.85f; r.slots[2].p[1] = 0.0f; // Lows -> Sub
            r.slots[3] = make_default_slot(SLOT_SUM);    r.slots[3].p[0] = 0.48f;
            r.slots[4] = make_default_slot(SLOT_AMP);
            r.slots[5] = make_default_slot(SLOT_CAB);
            r.map_x = {0, 0}; r.map_y = {1, 1}; // Xover Hz x Fuzz V_cc!
            rig_presets_[3] = r;
        }
        // 4: BLUES TS-808 + OPTICAL TREMOLO + SPRING/PLATE
        {
            auto r = mk_base("TS-808 BLUES TREM", pal::GREEN, 0.25f, 0.12f);
            r.slots[1] = make_default_slot(SLOT_DRIVE);  r.slots[1].mode = 1; r.slots[1].p[0] = 0.48f; // TS-808 mod!
            r.slots[2] = make_default_slot(SLOT_AMP);
            r.slots[3] = make_default_slot(SLOT_CAB);
            r.slots[4] = make_default_slot(SLOT_TREM);   r.slots[4].p[0] = 0.30f; r.slots[4].p[1] = 0.62f;
            r.slots[5] = make_default_slot(SLOT_REVERB); r.slots[5].p[0] = 0.68f; r.slots[5].p[1] = 0.42f;
            r.map_x = {4, 0}; r.map_y = {4, 1}; // Trem Rate x Depth!
            rig_presets_[4] = r;
        }
        // 5: SHIMMER OCTAVE DUAL DELAY
        {
            auto r = mk_base("OCTAVE DUAL DELAY", pal::TEAL, 0.06f, 0.06f);
            r.slots[0] = make_default_slot(SLOT_OCTAVE); r.slots[0].p[0] = 0.35f; r.slots[0].p[1] = 0.60f;
            r.slots[1] = make_default_slot(SLOT_AMP);
            r.slots[2] = make_default_slot(SLOT_CAB);
            r.slots[3] = make_default_slot(SLOT_DELAY);  r.slots[3].p[0] = 0.24f; r.slots[3].p[1] = 0.44f;
            r.slots[4] = make_default_slot(SLOT_DELAY);  r.slots[4].p[0] = 0.60f; r.slots[4].p[1] = 0.62f;
            r.slots[5] = make_default_slot(SLOT_REVERB); r.slots[5].p[0] = 0.75f; r.slots[5].p[1] = 0.45f;
            r.map_x = {3, 0}; r.map_y = {4, 1};
            rig_presets_[5] = r;
        }
        // 6: DIGITECH WHAMMY + INTELLIGENT SCALE HARMONIZER
        {
            auto r = mk_base("WHAMMY + HARMONY", pal::RED, 0.85f, 0.78f);
            r.slots[0] = make_default_slot(SLOT_WHAMMY);  r.slots[0].mode = 0; r.slots[0].p[0] = 0.0f; // +2 OCT
            r.slots[1] = make_default_slot(SLOT_AMP);
            r.slots[2] = make_default_slot(SLOT_CAB);
            r.slots[3] = make_default_slot(SLOT_HARMONY); r.slots[3].mode = 1; // E Minor +3rd
            r.slots[4] = make_default_slot(SLOT_DELAY);   r.slots[4].p[2] = 0.32f;
            r.map_x = {0, 0}; r.map_y = {4, 1}; // Whammy Pedal x Delay Feedback!
            rig_presets_[6] = r;
        }
        // 7: PARALLEL MOOG GUITAR SYNTH + CLEAN AMP
        {
            auto r = mk_base("MOOG GUITAR SYNTH", pal::VIOLET, 0.12f, 0.12f);
            r.slots[0] = make_default_slot(SLOT_SPLIT);
            r.slots[1] = make_default_slot(SLOT_SYNTH);  r.slots[1].lane = 0; r.slots[1].mode = 0; r.slots[1].p[3] = 1.0f;
            r.slots[2] = make_default_slot(SLOT_AMP);    r.slots[2].lane = 1;
            r.slots[3] = make_default_slot(SLOT_CAB);    r.slots[3].lane = 1;
            r.slots[4] = make_default_slot(SLOT_SUM);    r.slots[4].p[0] = 0.35f; // 65% Synth + 35% Guitar!
            r.slots[5] = make_default_slot(SLOT_REVERB); r.slots[5].p[0] = 0.72f; r.slots[5].p[1] = 0.42f;
            r.map_x = {1, 0}; r.map_y = {1, 1}; // Synth Cutoff x Resonance!
            rig_presets_[7] = r;
        }
        // 8: FAST WDF KLON CENTAUR (~2% CPU!) -> NAM AMP -> CAB -> REVERB
        {
            auto r = mk_base("WDF KLON + NAM", pal::AMBER, 0.22f, 0.18f);
            r.slots[1] = make_default_slot(SLOT_DRIVE);
            r.slots[1].mode = 5; // 1994 Klon Centaur (dual-gang clean blend + 1N34A Ge!)
            r.slots[1].p[0] = 0.62f; r.slots[1].p[1] = 0.56f; r.slots[1].p[2] = 0.68f;
            r.slots[2] = make_default_slot(SLOT_AMP);
            r.slots[3] = make_default_slot(SLOT_CAB);
            r.slots[4] = make_default_slot(SLOT_REVERB); r.slots[4].p[1] = 0.30f;
            r.map_x = {1, 0}; r.map_y = {1, 1}; // Klon Gain x Treble on Kaoss Pad!
            rig_presets_[8] = r;
        }
        // 9: LIVEWDF PURE CIRCUIT RIG (Ibanez TS_808 -> Fender Tweed Champ 5F1 -> Cab -> Reverb!)
        if (engine_ && !engine_->livewdf_catalog.entries.empty()) {
            auto r = mk_base("LIVEWDF CHAMP 5F1", pal::GREEN, 0.15f, 0.15f);
            const int ts_idx = engine_->livewdf_catalog.find_by_substring("Ibanez TS_808", LWDF_CAT_PEDAL);
            const int ch_idx = engine_->livewdf_catalog.find_by_substring("Tweed Champ 5F1", LWDF_CAT_AMP);
            r.slots[1] = make_default_slot(SLOT_CIRCUIT); r.slots[1].mode = static_cast<uint8_t>(std::max(0, ts_idx));
            r.slots[2] = make_default_slot(SLOT_CIRCUIT); r.slots[2].mode = static_cast<uint8_t>(std::max(0, ch_idx));
            r.slots[3] = make_default_slot(SLOT_CAB);
            r.slots[4] = make_default_slot(SLOT_REVERB); r.slots[4].p[1] = 0.34f;
            r.map_x = {1, 0}; r.map_y = {2, 0}; // TS-808 Drive x Champ Volume!
            rig_presets_[9] = r;
        }
        // 10: SIAMESE DREAM (Gate -> 1978 Op-Amp Big Muff Pi [Tone Bypass] -> Clean/Edge Amp -> Marshall 1960 Greenback -> EQ -> Studio Double-Track Detune -> Room)
        {
            auto r = mk_base("SIAMESE DREAM '78", pal::MAGENTA, 0.14f, 0.22f);
            r.slots[0] = make_default_slot(SLOT_GATE);
            r.slots[0].p[0] = 0.44f; r.slots[0].p[1] = 0.22f; r.slots[0].p[2] = 0.15f; r.slots[0].p[3] = 0.85f;
            r.slots[1] = make_default_slot(SLOT_FUZZ);
            r.slots[1].mode = 2; // 1978 Op-Amp Big Muff Pi w/ Tone Bypass ON!
            r.slots[1].p[0] = 0.88f; r.slots[1].p[1] = 0.68f; r.slots[1].p[2] = 0.62f;
            r.slots[2] = make_default_slot(SLOT_AMP);
            r.slots[2].p[0] = 0.30f; r.slots[2].p[1] = 0.66f; // Clean/edge high-headroom pedal platform
            r.slots[3] = make_default_slot(SLOT_CAB);
            int gb_cab = 0;
            if (bundle_) {
                for (size_t ci = 0; ci < bundle_->cabs.size(); ++ci) {
                    if (std::strstr(bundle_->cabs[ci].name, "Greenback") || std::strstr(bundle_->cabs[ci].name, "Marshall")) {
                        gb_cab = static_cast<int>(ci);
                        break;
                    }
                }
            }
            r.slots[3].mode = static_cast<uint16_t>((1u << 8) | (gb_cab & 0xFF)); // SM57 + Marshall 1960 Greenback!
            r.slots[3].p[0] = 0.28f; r.slots[3].p[1] = 0.12f; r.slots[3].p[2] = 0.15f; r.slots[3].p[3] = 0.28f;
            r.slots[4] = make_default_slot(SLOT_EQ);
            r.slots[4].p[0] = 0.58f; r.slots[4].p[1] = 0.54f; r.slots[4].p[2] = 0.58f; r.slots[4].p[3] = 0.52f;
            r.slots[5] = make_default_slot(SLOT_WHAMMY);
            r.slots[5].mode = 3; // Studio Double-Track Detune (Butch Vig wall-of-guitars!)
            r.slots[5].p[0] = 0.26f; r.slots[5].p[1] = 0.34f; r.slots[5].p[2] = 0.15f; r.slots[5].p[3] = 0.72f;
            r.slots[6] = make_default_slot(SLOT_REVERB);
            r.slots[6].p[0] = 0.36f; r.slots[6].p[1] = 0.20f; r.slots[6].p[2] = 0.45f; r.slots[6].p[3] = 0.40f;
            r.map_x = {1, 0}; r.map_y = {1, 2}; // Op-Amp Muff Sustain x Tone on Kaoss Pad!
            rig_presets_[10] = r;
        }
        // 11: PROCO RAT (LM308) -> EDGE NAM AMP -> V30 4x12 -> PLATE REVERB (~9% total CPU!)
        {
            auto r = mk_base("PROCO RAT '79", pal::RED, 0.30f, 0.35f);
            r.slots[0] = make_default_slot(SLOT_GATE);
            r.slots[1] = make_default_slot(SLOT_DRIVE);
            r.slots[1].mode = 6; // 1979 ProCo RAT (LM308 slow-slew + 1N914 hard clip!)
            r.slots[1].p[0] = 0.72f; r.slots[1].p[1] = 0.58f; r.slots[1].p[2] = 0.68f;
            r.slots[2] = make_default_slot(SLOT_AMP);
            r.slots[3] = make_default_slot(SLOT_CAB);
            int v30_cab = 0;
            if (bundle_) {
                for (size_t ci = 0; ci < bundle_->cabs.size(); ++ci) {
                    if (std::strstr(bundle_->cabs[ci].name, "V30") || std::strstr(bundle_->cabs[ci].name, "Mesa")) {
                        v30_cab = static_cast<int>(ci);
                        break;
                    }
                }
            }
            r.slots[3].mode = static_cast<uint16_t>((1u << 8) | (v30_cab & 0xFF));
            r.slots[4] = make_default_slot(SLOT_REVERB); r.slots[4].p[1] = 0.24f;
            r.map_x = {1, 0}; r.map_y = {1, 1}; // RAT Distortion x Filter!
            rig_presets_[11] = r;
        }
    }

    void init_default_zones() {
        zones_[0] = rig_presets_[0]; std::snprintf(zones_[0].name, sizeof(zones_[0].name), "TS-9 CLEAN");
        zones_[1] = rig_presets_[4]; std::snprintf(zones_[1].name, sizeof(zones_[1].name), "BLUES TREM");
        zones_[2] = rig_presets_[1]; std::snprintf(zones_[2].name, sizeof(zones_[2].name), "PAR AMBIENT");
        zones_[3] = rig_presets_[2]; std::snprintf(zones_[3].name, sizeof(zones_[3].name), "METAL GATE");
    }

    void save_rigs_to_disk() const {
        std::FILE* f = std::fopen(rigs_path_.c_str(), "wb");
        if (!f) return;
        const uint32_t magic = RIG_BANK_MAGIC;
        const uint32_t count = NUM_RIG_PRESETS;
        std::fwrite(&magic, sizeof(uint32_t), 1, f);
        std::fwrite(&count, sizeof(uint32_t), 1, f);
        std::fwrite(rig_presets_, sizeof(RigSnapshot), NUM_RIG_PRESETS, f);
        std::fclose(f);
    }

    void load_rigs_from_disk() {
        std::FILE* f = std::fopen(rigs_path_.c_str(), "rb");
        if (!f) return;
        uint32_t magic = 0, count = 0;
        if (std::fread(&magic, sizeof(uint32_t), 1, f) == 1 &&
            std::fread(&count, sizeof(uint32_t), 1, f) == 1 &&
            magic == RIG_BANK_MAGIC && count == NUM_RIG_PRESETS) {
            RigSnapshot loaded[NUM_RIG_PRESETS];
            if (std::fread(loaded, sizeof(RigSnapshot), NUM_RIG_PRESETS, f) == NUM_RIG_PRESETS) {
                for (int i = 0; i < NUM_RIG_PRESETS; ++i) {
                    if (loaded[i].occupied) rig_presets_[i] = loaded[i];
                }
            }
        }
        std::fclose(f);
    }

    // ---- Touch Handlers ----
    void handle_pad_touch(const TouchEvent& ev, bool is_down, bool is_drag) {
        if (is_down) {
            if (Rect{SIDE_X, 58, 100, 36}.contains(ev.x, ev.y)) { pad_mode_ = MODE_XY; return; }
            if (Rect{SIDE_X + 106, 58, 100, 36}.contains(ev.x, ev.y)) { pad_mode_ = MODE_ZONES; return; }
        }

        if (pad_mode_ == MODE_XY) {
            if (is_down && pad_rect().contains(ev.x, ev.y)) active_drag_ = DRAG_PAD;
            if (is_drag && active_drag_ == DRAG_PAD) {
                const float u = std::clamp(static_cast<float>(ev.x - PAD_X) / static_cast<float>(PAD_W), 0.0f, 1.0f);
                const float v_raw = std::clamp(static_cast<float>(ev.y - PAD_Y) / static_cast<float>(PAD_H), 0.0f, 1.0f);
                const bool y_is_morph = (map_y_.slot < 0 && map_y_.param == 1);
                set_target_norm(map_x_, u, true);
                set_target_norm(map_y_, y_is_morph ? v_raw : (1.0f - v_raw), true);
                trail_[trail_head_] = {PAD_X + static_cast<int>(u * PAD_W),
                                       PAD_Y + static_cast<int>(v_raw * PAD_H)};
                trail_head_ = (trail_head_ + 1) % TRAIL_LEN;
                return;
            }
            if (is_down) {
                if (Rect{SIDE_X, 126, 34, 36}.contains(ev.x, ev.y)) { cycle_axis(map_x_, -1); return; }
                if (Rect{SIDE_X + SIDE_W - 34, 126, 34, 36}.contains(ev.x, ev.y)) { cycle_axis(map_x_, +1); return; }
                if (Rect{SIDE_X, 198, 34, 36}.contains(ev.x, ev.y)) { cycle_axis(map_y_, -1); return; }
                if (Rect{SIDE_X + SIDE_W - 34, 198, 34, 36}.contains(ev.x, ev.y)) { cycle_axis(map_y_, +1); return; }
                if (Rect{SIDE_X, 260, 100, 40}.contains(ev.x, ev.y)) { map_x_ = {-1, 0}; map_y_ = {-1, 1}; return; }
                if (Rect{SIDE_X + 106, 260, 100, 40}.contains(ev.x, ev.y)) {
                    return_tab_ = TAB_PAD;
                    tab_ = TAB_AMPS;
                    return;
                }
                if (Rect{SIDE_X, 310, SIDE_W, 40}.contains(ev.x, ev.y)) { std::swap(map_x_, map_y_); return; }
                if (Rect{SIDE_X, 360, SIDE_W, 46}.contains(ev.x, ev.y)) { tab_ = TAB_RIG; return; }
            }
        } else {
            if (is_down && pad_rect().contains(ev.x, ev.y)) {
                const int col = (ev.x >= PAD_X + PAD_W / 2) ? 1 : 0;
                const int row = (ev.y >= PAD_Y + PAD_H / 2) ? 1 : 0;
                const int z = row * 2 + col;
                if (capture_zone_armed_) {
                    char nm[24];
                    std::snprintf(nm, sizeof(nm), "USER ZONE %d", (z & 3) + 1);
                    zones_[z] = capture_current_snapshot(nm, zones_[z].color);
                    capture_zone_armed_ = false;
                } else {
                    recall_snapshot(zones_[z]);
                }
                active_zone_ = z;
                return;
            }
            if (is_down) {
                if (Rect{SIDE_X, 110, SIDE_W, 50}.contains(ev.x, ev.y)) {
                    capture_zone_armed_ = !capture_zone_armed_;
                    return;
                }
                for (int z = 0; z < 4; ++z) {
                    if (Rect{SIDE_X, 178 + z * 58, SIDE_W, 48}.contains(ev.x, ev.y)) {
                        if (capture_zone_armed_) {
                            char nm[24];
                            std::snprintf(nm, sizeof(nm), "USER ZONE %d", (z & 3) + 1);
                            zones_[z] = capture_current_snapshot(nm, zones_[z].color);
                            capture_zone_armed_ = false;
                        } else {
                            recall_snapshot(zones_[z]);
                        }
                        active_zone_ = z;
                        return;
                    }
                }
            }
        }
    }

    void handle_rig_touch(const TouchEvent& ev, bool is_down, bool is_drag) {
        if (is_down && ev.y >= 52 && ev.y <= 118) {
            for (int s = 0; s < NUM_SLOTS; ++s) {
                if (top_slot_rect(s).contains(ev.x, ev.y)) {
                    selected_slot_ = s;
                    circuit_submode_ = CIRCUIT_KNOBS;
                    circuit_pot_page_ = 0;
                    cab_picker_open_ = false;
                    reverb_picker_open_ = false;
                    picking_effect_ = (engine_->slots[s].type.load(std::memory_order_relaxed) == SLOT_EMPTY);
                    return;
                }
            }
            return;
        }

        const int stype = engine_->slots[selected_slot_].type.load(std::memory_order_relaxed);

        // Categorized 6-Tab Module Picker (33 engines grouped cleanly into 5-6 spacious 3x2 cards per tab!)
        if (picking_effect_ || stype == SLOT_EMPTY) {
            if (!is_down) return;
            if (Rect{662, 132, 114, 28}.contains(ev.x, ev.y)) {
                engine_->set_slot_type(selected_slot_, SLOT_EMPTY);
                picking_effect_ = false;
                rig_dirty_ = true;
                return;
            }
            // Category Tabs (y: 164..194)
            for (int c = 0; c < PICK_CATS; ++c) {
                if (Rect{20 + c * 126, 164, 122, 30}.contains(ev.x, ev.y)) {
                    picker_cat_ = c;
                    return;
                }
            }
            // 3x2 Spacious Module Cards (y: 202..412)
            const auto& def = picker_cat_def(picker_cat_);
            const int cw = 246, ch = 100, gapx = 8, gapy = 8;
            for (int k = 0; k < def.count; ++k) {
                const int col = k % 3, row = k / 3;
                Rect r{20 + col * (cw + gapx), 202 + row * (ch + gapy), cw, ch};
                if (r.contains(ev.x, ev.y)) {
                    const int pt = def.types[k];
                    engine_->set_slot_type(selected_slot_, pt);
                    circuit_submode_ = CIRCUIT_KNOBS;
                    circuit_pot_page_ = 0;
                    cab_picker_open_ = false;
                    reverb_picker_open_ = false;
                    picking_effect_ = false;
                    rig_dirty_ = true;
                    return;
                }
            }
            return;
        }

        // Slot Header Action Bar (y: 130..168): [BROWSE] [SCHEM] [SCOPE] (for CIRCUIT) / [LANE A/B] [< MOVE] [MOVE >] [CHANGE] [CLEAR]
        const bool in_par = slot_in_parallel_zone(selected_slot_);
        if (is_down && ev.y >= 130 && ev.y <= 168) {
            if (stype == SLOT_CIRCUIT) {
                if (Rect{180, 134, 56, 30}.contains(ev.x, ev.y)) {
                    circuit_submode_ = (circuit_submode_ == CIRCUIT_BROWSE) ? CIRCUIT_KNOBS : CIRCUIT_BROWSE;
                    return;
                }
                if (Rect{240, 134, 58, 30}.contains(ev.x, ev.y)) {
                    circuit_submode_ = (circuit_submode_ == CIRCUIT_SCHEMATIC) ? CIRCUIT_KNOBS : CIRCUIT_SCHEMATIC;
                    if (circuit_submode_ == CIRCUIT_SCHEMATIC) {
                        schematic_view_.fit_to_host(engine_->livewdf_hosts[selected_slot_]);
                    }
                    return;
                }
                if (Rect{302, 134, 60, 30}.contains(ev.x, ev.y)) {
                    circuit_submode_ = (circuit_submode_ == CIRCUIT_SCOPE) ? CIRCUIT_KNOBS : CIRCUIT_SCOPE;
                    return;
                }
            }
            if (in_par && Rect{368, 134, 72, 30}.contains(ev.x, ev.y)) {
                int l = engine_->slots[selected_slot_].lane.load(std::memory_order_relaxed);
                engine_->slots[selected_slot_].lane.store(l ^ 1, std::memory_order_relaxed);
                return;
            }
            if (Rect{446, 134, 82, 30}.contains(ev.x, ev.y) && selected_slot_ > 0) {
                engine_->swap_slots(selected_slot_, selected_slot_ - 1);
                remap_axes_on_swap(selected_slot_, selected_slot_ - 1);
                selected_slot_ -= 1;
                return;
            }
            if (Rect{534, 134, 82, 30}.contains(ev.x, ev.y) && selected_slot_ + 1 < NUM_SLOTS) {
                engine_->swap_slots(selected_slot_, selected_slot_ + 1);
                remap_axes_on_swap(selected_slot_, selected_slot_ + 1);
                selected_slot_ += 1;
                return;
            }
            if (Rect{622, 134, 78, 30}.contains(ev.x, ev.y)) { picking_effect_ = true; return; }
            if (Rect{706, 134, 72, 30}.contains(ev.x, ev.y)) {
                engine_->set_slot_type(selected_slot_, SLOT_EMPTY);
                picking_effect_ = true;
                return;
            }
        }

        // ---- LiveWDF CIRCUIT Interactive Views (Schematic Editor, Circuit Browser, or Knobs/Switches) ----
        if (stype == SLOT_CIRCUIT) {
            handle_circuit_slot_touch(ev, is_down, is_drag);
            return;
        }

        // Left Stomp Footswitch
        if (is_down && Rect{24, 174, 154, 240}.contains(ev.x, ev.y)) {
            toggle_slot(selected_slot_);
            return;
        }

        // CAB Studio Interactive View: 3x4 Cab Grid Picker OR Cab Cycler (< / >), Draggable 2D Speaker Cone, 4 Mic Knobs, 6 Mic Buttons!
        if (stype == SLOT_CAB && engine_) {
            const int cur_mode = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            const int cur_cab  = cur_mode & 0xFF;
            const int cur_mic  = (cur_mode >> 8) & 0x07;
            const int n_cabs   = engine_->num_cabs();

            if (cab_picker_open_) {
                if (!is_down) return;
                const int per_page = 12;
                const int max_page = std::max(0, (n_cabs - 1) / per_page);
                if (Rect{520, 174, 72, 30}.contains(ev.x, ev.y)) { cab_picker_page_ = std::max(0, cab_picker_page_ - 1); return; }
                if (Rect{600, 174, 72, 30}.contains(ev.x, ev.y)) { cab_picker_page_ = std::min(max_page, cab_picker_page_ + 1); return; }
                if (Rect{684, 174, 92, 30}.contains(ev.x, ev.y)) { cab_picker_open_ = false; return; }
                const int cw = 248, ch = 46, gx = 6, gy = 5;
                for (int k = 0; k < per_page; ++k) {
                    const int idx = cab_picker_page_ * per_page + k;
                    if (idx >= n_cabs) break;
                    const int col = k % 3, row = k / 3;
                    if (Rect{22 + col * (cw + gx), 212 + row * (ch + gy), cw, ch}.contains(ev.x, ev.y)) {
                        engine_->slots[selected_slot_].mode.store((cur_mic << 8) | (idx & 0xFF), std::memory_order_relaxed);
                        engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                        rig_dirty_ = true;
                        cab_picker_open_ = false;
                        return;
                    }
                }
                return;
            }

            // 1. Interactive draggable 2D Speaker Cone box (x: 192..392, y: 174..358)
            Rect cone_box{192, 174, 200, 184};
            if (is_down && cone_box.contains(ev.x, ev.y)) active_drag_ = DRAG_MIC_CONE;
            if (is_drag && active_drag_ == DRAG_MIC_CONE) {
                const float cx = 292.0f;
                const float u_cap = std::clamp(std::fabs(static_cast<float>(ev.x) - cx) / 84.0f, 0.0f, 1.0f);
                const float u_dist = std::clamp(1.0f - static_cast<float>(ev.y - 184) / 160.0f, 0.0f, 1.0f);
                engine_->slots[selected_slot_].p[0].store(u_cap, std::memory_order_relaxed);
                engine_->slots[selected_slot_].p[1].store(u_dist, std::memory_order_relaxed);
                rig_dirty_ = true;
                return;
            }

            if (is_down) {
                if (n_cabs > 0 && Rect{404, 174, 42, 34}.contains(ev.x, ev.y)) {
                    int nxt = (cur_cab + n_cabs - 1) % n_cabs;
                    engine_->slots[selected_slot_].mode.store((cur_mic << 8) | (nxt & 0xFF), std::memory_order_relaxed);
                    rig_dirty_ = true;
                    return;
                }
                if (n_cabs > 0 && Rect{450, 174, 280, 34}.contains(ev.x, ev.y)) {
                    cab_picker_page_ = cur_cab / 12;
                    cab_picker_open_ = true;
                    return;
                }
                if (n_cabs > 0 && Rect{734, 174, 42, 34}.contains(ev.x, ev.y)) {
                    int nxt = (cur_cab + 1) % n_cabs;
                    engine_->slots[selected_slot_].mode.store((cur_mic << 8) | (nxt & 0xFF), std::memory_order_relaxed);
                    rig_dirty_ = true;
                    return;
                }
                for (int m = 0; m < 6; ++m) {
                    if (Rect{192 + m * 98, 372, 92, 38}.contains(ev.x, ev.y)) {
                        engine_->slots[selected_slot_].mode.store((m << 8) | (cur_cab & 0xFF), std::memory_order_relaxed);
                        engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                        rig_dirty_ = true;
                        return;
                    }
                }
                const int kw = 93;
                const int kcy = 276;
                for (int p = 0; p < 4; ++p) {
                    const int cx = 404 + p * kw + kw / 2;
                    AxisTarget tgt{selected_slot_, p};
                    if (Rect{cx - 42, kcy + 56, 40, 24}.contains(ev.x, ev.y)) { map_x_ = tgt; return; }
                    if (Rect{cx + 2,  kcy + 56, 40, 24}.contains(ev.x, ev.y)) { map_y_ = tgt; return; }
                    if (Rect{cx - 44, kcy - 48, 88, 102}.contains(ev.x, ev.y)) {
                        if (check_knob_double_tap(tgt)) return;
                        active_drag_ = DRAG_KNOB;
                        drag_target_ = tgt;
                        drag_start_y_ = ev.y;
                        drag_start_val_ = get_target_norm(tgt);
                        return;
                    }
                }
            }
            if (is_drag && active_drag_ == DRAG_KNOB) {
                const float delta = static_cast<float>(drag_start_y_ - ev.y) / 180.0f;
                set_target_norm(drag_target_, drag_start_val_ + delta, false);
            }
            return;
        }

        // Dedicated Full-Width Touch-Drawable 10-Band Studio RTA Graphic EQ!
        if (stype == SLOT_RTA_EQ && engine_) {
            Rect eq_box{192, 174, 476, 184};
            if (is_down && eq_box.contains(ev.x, ev.y)) active_drag_ = DRAG_EXP_VIZ;
            if (is_drag && active_drag_ == DRAG_EXP_VIZ) {
                const int b = std::clamp((ev.x - 200) * RtaGraphicEqPedal::NBANDS / 460, 0, RtaGraphicEqPedal::NBANDS - 1);
                const float db = std::clamp((266.0f - static_cast<float>(ev.y)) / 74.0f * 12.0f, -12.0f, 12.0f);
                engine_->slot_rta_eq(selected_slot_).band_db[b].store(db, std::memory_order_relaxed);
                engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                rig_dirty_ = true;
                return;
            }
            if (is_down) {
                // Output Level Knob on far right (cx=726, kcy=256)
                AxisTarget tgt{selected_slot_, 0};
                if (Rect{684, 312, 40, 24}.contains(ev.x, ev.y)) { map_x_ = tgt; return; }
                if (Rect{728, 312, 40, 24}.contains(ev.x, ev.y)) { map_y_ = tgt; return; }
                if (Rect{682, 200, 88, 108}.contains(ev.x, ev.y)) {
                    if (check_knob_double_tap(tgt)) return;
                    active_drag_ = DRAG_KNOB; drag_target_ = tgt; drag_start_y_ = ev.y; drag_start_val_ = get_target_norm(tgt);
                    return;
                }
                // 4 Studio Curve Preset Buttons at bottom (y: 372..410)
                for (int m = 0; m < 4; ++m) {
                    if (Rect{192 + m * 147, 372, 141, 38}.contains(ev.x, ev.y)) {
                        engine_->slot_rta_eq(selected_slot_).apply_preset(m);
                        engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                        rig_dirty_ = true;
                        return;
                    }
                }
            }
            if (is_drag && active_drag_ == DRAG_KNOB) {
                const float delta = static_cast<float>(drag_start_y_ - ev.y) / 180.0f;
                set_target_norm(drag_target_, drag_start_val_ + delta, false);
            }
            return;
        }

        // Interactive Split-Faceplate Touch Handler for Visualized Pedals (13 visual engines!)
        if (stype == SLOT_COMP || stype == SLOT_CLOUD || stype == SLOT_CHAOS ||
            stype == SLOT_MODAL || stype == SLOT_SPECTRAL || stype == SLOT_LIFE ||
            stype == SLOT_BOW || stype == SLOT_LOOPER || stype == SLOT_GRAVITY ||
            stype == SLOT_BOIDS || stype == SLOT_DESTROY || stype == SLOT_SWELL ||
            stype == SLOT_ACOUSTIC) {
            // 1. Interactive 2D Visualizer Pad (x: 192..392, y: 174..358)
            Rect vbox{192, 174, 200, 184};
            if (is_down && vbox.contains(ev.x, ev.y)) {
                if (stype == SLOT_CLOUD) {
                    const int cm = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
                    engine_->slots[selected_slot_].mode.store(cm ^ (1 << 8), std::memory_order_relaxed);
                    engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                    rig_dirty_ = true;
                    return;
                }
                if (stype == SLOT_LOOPER && engine_->looper) {
                    engine_->looper->trigger_cmd(TapLooperPedal::CMD_REC_PLAY);
                    return;
                }
                if (stype == SLOT_GRAVITY) {
                    const float ux = std::clamp(static_cast<float>(ev.x - 196) / 192.0f, 0.0f, 1.0f);
                    const float uy = std::clamp(static_cast<float>(ev.y - 180) / 172.0f, 0.0f, 1.0f);
                    engine_->slot_gravity_fling(selected_slot_, ux, uy);
                    return;
                }
                if (stype == SLOT_CHAOS || stype == SLOT_MODAL || stype == SLOT_SPECTRAL ||
                    stype == SLOT_LIFE || stype == SLOT_BOW || stype == SLOT_BOIDS) {
                    active_drag_ = DRAG_EXP_VIZ;
                }
            }
            if (is_drag && active_drag_ == DRAG_EXP_VIZ) {
                const float ux = std::clamp(static_cast<float>(ev.x - 196) / 192.0f, 0.0f, 1.0f);
                const float uy = std::clamp(1.0f - static_cast<float>(ev.y - 180) / 172.0f, 0.0f, 1.0f);
                if (stype == SLOT_LIFE) {
                    engine_->slot_life_paint(selected_slot_, ux, 1.0f - uy, 2);
                    return;
                } else if (stype == SLOT_BOIDS) {
                    engine_->slot_boids_target(selected_slot_, ux, 1.0f - uy);
                    return;
                } else if (stype == SLOT_CHAOS) {
                    engine_->slots[selected_slot_].p[0].store(ux, std::memory_order_relaxed); // Chaos/K
                    engine_->slots[selected_slot_].p[1].store(uy, std::memory_order_relaxed); // Rate/F0
                } else if (stype == SLOT_MODAL) {
                    engine_->slots[selected_slot_].p[1].store(ux, std::memory_order_relaxed); // Strike Pos
                    engine_->slots[selected_slot_].p[0].store(uy, std::memory_order_relaxed); // Decay
                } else if (stype == SLOT_SPECTRAL) {
                    engine_->slots[selected_slot_].p[0].store(ux, std::memory_order_relaxed); // Morph/Vowel
                    engine_->slots[selected_slot_].p[1].store(uy, std::memory_order_relaxed); // Reso
                } else if (stype == SLOT_BOW) {
                    engine_->slots[selected_slot_].p[0].store(ux, std::memory_order_relaxed); // Bow Pressure
                    engine_->slots[selected_slot_].p[1].store(uy, std::memory_order_relaxed); // Bow Velocity
                }
                rig_dirty_ = true;
                return;
            }

            if (is_down) {
                // 2. Compact 3 or 4 Knobs + [PAD X] / [PAD Y] on the right (x: 404..776, kcy=276)
                const int nk = type_num_params(stype);
                const int kw = (nk > 0) ? (372 / nk) : 93;
                const int kcy = 276;
                for (int p = 0; p < nk; ++p) {
                    const int cx = 404 + p * kw + kw / 2;
                    AxisTarget tgt{selected_slot_, p};
                    if (Rect{cx - 42, kcy + 56, 40, 24}.contains(ev.x, ev.y)) { map_x_ = tgt; return; }
                    if (Rect{cx + 2,  kcy + 56, 40, 24}.contains(ev.x, ev.y)) { map_y_ = tgt; return; }
                    if (Rect{cx - 44, kcy - 48, 88, 102}.contains(ev.x, ev.y)) {
                        if (check_knob_double_tap(tgt)) return;
                        active_drag_ = DRAG_KNOB;
                        drag_target_ = tgt;
                        drag_start_y_ = ev.y;
                        drag_start_val_ = get_target_norm(tgt);
                        return;
                    }
                }
                // 3. Bottom Mode / Transport Strip (y: 372..410)
                if (stype == SLOT_COMP || stype == SLOT_LIFE) {
                    for (int m = 0; m < 3; ++m) {
                        if (Rect{192 + m * 196, 372, 188, 38}.contains(ev.x, ev.y)) {
                            engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                            rig_dirty_ = true;
                            return;
                        }
                    }
                } else if (stype == SLOT_CLOUD) {
                    const int cm = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
                    for (int m = 0; m < 5; ++m) {
                        if (Rect{192 + m * 92, 372, 86, 38}.contains(ev.x, ev.y)) {
                            engine_->slots[selected_slot_].mode.store((cm & ~0x0F) | m, std::memory_order_relaxed);
                            engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                            rig_dirty_ = true;
                            return;
                        }
                    }
                    if (Rect{654, 372, 122, 38}.contains(ev.x, ev.y)) {
                        engine_->slots[selected_slot_].mode.store(cm ^ (1 << 8), std::memory_order_relaxed);
                        engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                        rig_dirty_ = true;
                        return;
                    }
                } else if (stype == SLOT_CHAOS || stype == SLOT_BOW || stype == SLOT_GRAVITY ||
                           stype == SLOT_BOIDS || stype == SLOT_SWELL || stype == SLOT_ACOUSTIC) {
                    for (int m = 0; m < 4; ++m) {
                        if (Rect{192 + m * 147, 372, 141, 38}.contains(ev.x, ev.y)) {
                            engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                            engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                            rig_dirty_ = true;
                            return;
                        }
                    }
                } else if (stype == SLOT_MODAL || stype == SLOT_SPECTRAL || stype == SLOT_DESTROY) {
                    for (int m = 0; m < 5; ++m) {
                        if (Rect{192 + m * 118, 372, 112, 38}.contains(ev.x, ev.y)) {
                            engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                            engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                            rig_dirty_ = true;
                            return;
                        }
                    }
                } else if (stype == SLOT_LOOPER && engine_->looper) {
                    // 7 Transport Buttons: [REC/PLAY] [STOP] [UNDO] [Q-BPM] [0.5x] [REV] [CLR]
                    const int lm = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
                    if (Rect{192, 372, 102, 38}.contains(ev.x, ev.y)) { engine_->looper->trigger_cmd(TapLooperPedal::CMD_REC_PLAY); return; }
                    if (Rect{299, 372, 74,  38}.contains(ev.x, ev.y)) { engine_->looper->trigger_cmd(TapLooperPedal::CMD_STOP_PLAY); return; }
                    if (Rect{378, 372, 74,  38}.contains(ev.x, ev.y)) { engine_->looper->trigger_cmd(TapLooperPedal::CMD_UNDO); return; }
                    if (Rect{457, 372, 82,  38}.contains(ev.x, ev.y)) { engine_->slots[selected_slot_].mode.store(lm ^ 1, std::memory_order_relaxed); return; }
                    if (Rect{544, 372, 72,  38}.contains(ev.x, ev.y)) { engine_->slots[selected_slot_].mode.store(lm ^ 2, std::memory_order_relaxed); return; }
                    if (Rect{621, 372, 72,  38}.contains(ev.x, ev.y)) { engine_->slots[selected_slot_].mode.store(lm ^ 4, std::memory_order_relaxed); return; }
                    if (Rect{698, 372, 78,  38}.contains(ev.x, ev.y)) { engine_->looper->trigger_cmd(TapLooperPedal::CMD_CLEAR); return; }
                }
            }
            if (is_drag && active_drag_ == DRAG_KNOB) {
                const float delta = static_cast<float>(drag_start_y_ - ev.y) / 180.0f;
                set_target_norm(drag_target_, drag_start_val_ + delta, false);
            }
            return;
        }

        // Reverb 3x4 IR Grid Picker overlay inside SLOT_REVERB!
        if (stype == SLOT_REVERB && reverb_picker_open_) {
            if (!is_down) return;
            const int total_modes = 1 + engine_->num_reverb_irs();
            const int per_page = 12;
            const int max_page = std::max(0, (total_modes - 1) / per_page);
            if (Rect{520, 174, 72, 30}.contains(ev.x, ev.y)) { reverb_picker_page_ = std::max(0, reverb_picker_page_ - 1); return; }
            if (Rect{600, 174, 72, 30}.contains(ev.x, ev.y)) { reverb_picker_page_ = std::min(max_page, reverb_picker_page_ + 1); return; }
            if (Rect{684, 174, 92, 30}.contains(ev.x, ev.y)) { reverb_picker_open_ = false; return; }
            const int cw = 248, ch = 46, gx = 6, gy = 5;
            for (int k = 0; k < per_page; ++k) {
                const int m = reverb_picker_page_ * per_page + k;
                if (m >= total_modes) break;
                const int col = k % 3, row = k / 3;
                if (Rect{22 + col * (cw + gx), 212 + row * (ch + gy), cw, ch}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                    rig_dirty_ = true;
                    reverb_picker_open_ = false;
                    return;
                }
            }
            return;
        }

        // Mode switches at bottom of enclosure (DRIVE 5-mode TS9/TS808/SD1/Ge/LED, SPLIT Full/Xover, SUM Phase, AMP)
        if (is_down && stype == SLOT_DRIVE) {
            for (int m = 0; m < 7; ++m) {
                if (Rect{198 + m * 82, 372, 78, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        } else if (is_down && stype == SLOT_FUZZ) {
            for (int m = 0; m < 4; ++m) {
                if (Rect{200 + m * 144, 372, 138, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        } else if (is_down && stype == SLOT_SPLIT) {
            for (int m = 0; m < 2; ++m) {
                if (Rect{214 + m * 280, 372, 266, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    return;
                }
            }
        } else if (is_down && stype == SLOT_SUM) {
            for (int m = 0; m < 2; ++m) {
                if (Rect{214 + m * 280, 372, 266, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    return;
                }
            }
        } else if (is_down && stype == SLOT_WHAMMY) {
            for (int m = 0; m < 7; ++m) {
                if (Rect{198 + m * 82, 372, 78, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        } else if (is_down && stype == SLOT_HARMONY) {
            for (int m = 0; m < 4; ++m) {
                if (Rect{204 + m * 142, 372, 134, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        } else if (is_down && stype == SLOT_SHIMMER) {
            for (int m = 0; m < 5; ++m) {
                if (Rect{204 + m * 114, 372, 108, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                    rig_dirty_ = true;
                    return;
                }
            }
        } else if (is_down && stype == SLOT_SYNTH) {
            for (int m = 0; m < 5; ++m) {
                if (Rect{204 + m * 114, 372, 108, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        } else if (is_down && stype == SLOT_DELAY) {
            for (int m = 0; m < 6; ++m) {
                if (Rect{198 + m * 80, 372, 74, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    if (m > 0) apply_tempo_to_slot(selected_slot_, false);
                    rig_dirty_ = true;
                    return;
                }
            }
            if (Rect{678, 372, 98, 38}.contains(ev.x, ev.y)) {
                handle_tap_tempo();
                return;
            }
        } else if (is_down && stype == SLOT_TREM) {
            for (int m = 0; m < 5; ++m) {
                if (Rect{198 + m * 94, 372, 88, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    if (m > 0) apply_tempo_to_slot(selected_slot_, false);
                    rig_dirty_ = true;
                    return;
                }
            }
            if (Rect{668, 372, 108, 38}.contains(ev.x, ev.y)) {
                handle_tap_tempo();
                return;
            }
        } else if (is_down && stype == SLOT_CHORUS) {
            for (int m = 0; m < 4; ++m) {
                if (Rect{198 + m * 116, 372, 110, 38}.contains(ev.x, ev.y)) {
                    engine_->slots[selected_slot_].mode.store(m, std::memory_order_relaxed);
                    if (m > 0) apply_tempo_to_slot(selected_slot_, false);
                    rig_dirty_ = true;
                    return;
                }
            }
            if (Rect{662, 372, 114, 38}.contains(ev.x, ev.y)) {
                handle_tap_tempo();
                return;
            }
        } else if (is_down && stype == SLOT_REVERB) {
            const int total_modes = 1 + engine_->num_reverb_irs(); // 0=Algo Plate, 1..N=Convolution IRs
            const int cur = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            if (total_modes > 1 && Rect{204, 372, 52, 38}.contains(ev.x, ev.y)) {
                engine_->slots[selected_slot_].mode.store((cur + total_modes - 1) % total_modes, std::memory_order_relaxed);
                engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                rig_dirty_ = true;
                return;
            }
            if (total_modes > 1 && Rect{724, 372, 52, 38}.contains(ev.x, ev.y)) {
                engine_->slots[selected_slot_].mode.store((cur + 1) % total_modes, std::memory_order_relaxed);
                engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                rig_dirty_ = true;
                return;
            }
            if (Rect{264, 372, 452, 38}.contains(ev.x, ev.y) && total_modes > 1) {
                reverb_picker_page_ = std::clamp(cur / 12, 0, std::max(0, (total_modes - 1) / 12));
                reverb_picker_open_ = true;
                return;
            }
        } else if (is_down && stype == SLOT_AMP) {
            if (Rect{204, 372, 224, 38}.contains(ev.x, ev.y)) {
                return_tab_ = TAB_RIG;
                tab_ = TAB_AMPS;
                return;
            }
            if (Rect{436, 372, 166, 38}.contains(ev.x, ev.y)) {
                if (engine_->has_ref_preset(selected_preset_)) {
                    const int cur = engine_->amp_ab_mode.load(std::memory_order_relaxed);
                    if (cur == 0) engine_->select_ref_preset(selected_preset_);
                    engine_->amp_ab_mode.store(cur ^ 1, std::memory_order_relaxed);
                }
                return;
            }
            if (Rect{610, 372, 166, 38}.contains(ev.x, ev.y)) {
                map_x_ = {-1, 0}; map_y_ = {-1, 1}; pad_mode_ = MODE_XY; tab_ = TAB_PAD; return;
            }
        }

        // Rotary Knobs + [PAD X] / [PAD Y] buttons
        const int nk = type_num_params(stype);
        if (nk <= 0) return;
        const int area_x = 198, area_w = 578;
        const int slot_w = area_w / nk;
        const int knob_cy = 248;

        if (is_down) {
            for (int p = 0; p < nk; ++p) {
                const int cx = area_x + p * slot_w + slot_w / 2;
                AxisTarget tgt = (stype == SLOT_AMP && p >= 2) ? AxisTarget{-1, p - 2}
                                                               : AxisTarget{selected_slot_, p};
                if (Rect{cx - 50, knob_cy + 74, 46, 28}.contains(ev.x, ev.y)) { map_x_ = tgt; return; }
                if (Rect{cx + 4,  knob_cy + 74, 46, 28}.contains(ev.x, ev.y)) { map_y_ = tgt; return; }
                if (Rect{cx - 56, knob_cy - 64, 112, 132}.contains(ev.x, ev.y)) {
                    if (check_knob_double_tap(tgt)) return;
                    active_drag_ = DRAG_KNOB;
                    drag_target_ = tgt;
                    drag_start_y_ = ev.y;
                    drag_start_val_ = get_target_norm(tgt);
                    return;
                }
            }
        }
        if (is_drag && active_drag_ == DRAG_KNOB) {
            const float delta = static_cast<float>(drag_start_y_ - ev.y) / 180.0f;
            set_target_norm(drag_target_, drag_start_val_ + delta, false);
        }
    }

    void remap_axes_on_swap(int a, int b) noexcept {
        auto fix = [&](AxisTarget& t) {
            if (t.slot == a) t.slot = b;
            else if (t.slot == b) t.slot = a;
        };
        fix(map_x_);
        fix(map_y_);
    }

    void handle_io_midi_touch(const TouchEvent& ev) {
        if (!engine_) return;
        // Top close button
        if (Rect{684, 66, 94, 34}.contains(ev.x, ev.y)) {
            io_midi_open_ = false;
            engine_->midi_router.learn_armed = false;
            return;
        }
        // 4 Dual-Transformer Output Routing buttons (y: 112..152)
        for (int r = 0; r < 4; ++r) {
            if (Rect{22 + r * 190, 112, 182, 40}.contains(ev.x, ev.y)) {
                engine_->output_routing.store(r, std::memory_order_relaxed);
                return;
            }
        }
        // MIDI Reset Nexfoot Default button
        if (Rect{544, 166, 234, 30}.contains(ev.x, ev.y)) {
            engine_->midi_router.load_nexfoot_defaults();
            engine_->midi_router.save_to_disk("data_local/midi_map.bin");
            return;
        }
        // 10 Quick MIDI Learn Action Cards (2 cols x 5 rows, y: 204..414)
        static constexpr uint8_t ACTS[10] = {
            MIDI_ACT_RIG_PREV, MIDI_ACT_RIG_NEXT, MIDI_ACT_TAP_TEMPO, MIDI_ACT_TUNER_TOGGLE,
            MIDI_ACT_LOOPER_REC_PLAY, MIDI_ACT_LOOPER_STOP, MIDI_ACT_LOOPER_UNDO,
            MIDI_ACT_CLOUD_FREEZE, MIDI_ACT_PAD_X, MIDI_ACT_PAD_Y
        };
        for (int i = 0; i < 10; ++i) {
            const int col = i % 2, row = i / 2;
            const int rx = 22 + col * 380;
            const int ry = 204 + row * 42;
            if (Rect{rx + 292, ry + 4, 78, 30}.contains(ev.x, ev.y)) {
                if (engine_->midi_router.learn_armed && engine_->midi_router.learn_target.action == ACTS[i]) {
                    engine_->midi_router.learn_armed = false;
                } else {
                    engine_->midi_router.arm_learn(ACTS[i]);
                }
                return;
            }
        }
    }

    void handle_tuner_touch(const TouchEvent& ev) {
        if (Rect{210, 366, 210, 44}.contains(ev.x, ev.y)) {
            const bool cur = engine_->telemetry.tuner_mute.load(std::memory_order_relaxed);
            engine_->telemetry.tuner_mute.store(!cur, std::memory_order_relaxed);
            return;
        }
        if (Rect{440, 366, 150, 44}.contains(ev.x, ev.y)) {
            set_tuner_open(false);
            return;
        }
    }

    void handle_rigs_touch(const TouchEvent& ev, bool is_down) {
        if (!is_down) return;
        if (Rect{16, 60, 88, 38}.contains(ev.x, ev.y)) {
            save_rig_armed_ = false;
            tab_ = return_tab_;
            return;
        }
        // 1-tap quick overwrite of current active rig!
        if (Rect{112, 60, 156, 38}.contains(ev.x, ev.y) && active_rig_idx_ >= 0 && active_rig_idx_ < NUM_RIG_PRESETS) {
            const auto& cur = rig_presets_[active_rig_idx_];
            char nm[28];
            std::snprintf(nm, sizeof(nm), "%s", cur.occupied ? cur.name : "USER RIG");
            rig_presets_[active_rig_idx_] = capture_current_snapshot(nm, cur.color);
            save_rigs_to_disk();
            save_rig_armed_ = false;
            rig_dirty_ = false;
            return;
        }
        if (Rect{276, 60, 156, 38}.contains(ev.x, ev.y)) { save_rig_armed_ = !save_rig_armed_; return; }
        if (Rect{440, 60, 152, 38}.contains(ev.x, ev.y)) {
            for (int s = 0; s < NUM_SLOTS; ++s) engine_->set_slot_type(s, SLOT_EMPTY);
            engine_->set_slot_type(2, SLOT_AMP);
            engine_->set_slot_type(3, SLOT_CAB);
            save_rig_armed_ = false;
            rig_dirty_ = true;
            tab_ = TAB_RIG;
            return;
        }
        const int cw = 250, ch = 74, gapx = 9, gapy = 8;
        for (int i = 0; i < NUM_RIG_PRESETS; ++i) {
            const int col = i % 3, row = i / 3;
            if (Rect{16 + col * (cw + gapx), 108 + row * (ch + gapy), cw, ch}.contains(ev.x, ev.y)) {
                if (save_rig_armed_) {
                    char nm[28];
                    std::snprintf(nm, sizeof(nm), "USER RIG %02d", i + 1);
                    static constexpr uint32_t RCOLS[6] = {
                        pal::CYAN, pal::VIOLET, pal::RED, pal::MAGENTA, pal::GREEN, pal::AMBER
                    };
                    rig_presets_[i] = capture_current_snapshot(nm, RCOLS[i % 6]);
                    save_rigs_to_disk();
                    save_rig_armed_ = false;
                    active_rig_idx_ = i;
                    rig_dirty_ = false;
                } else if (rig_presets_[i].occupied) {
                    recall_snapshot(rig_presets_[i]);
                    active_rig_idx_ = i;
                    rig_dirty_ = false;
                    tab_ = return_tab_;
                }
                return;
            }
        }
    }

    void handle_amps_touch(const TouchEvent& ev, bool is_down, bool is_drag) {
        if (!bundle_) return;
        const int total = static_cast<int>(bundle_->presets.size());

        // Top bar (y: 58..94): [< BACK] [UMAP] [LIST] [CLONE] | paging | [SET TL] [SET TR] [SET BL] [SET BR]
        if (is_down && ev.y >= 56 && ev.y <= 96) {
            if (Rect{14, 58, 68, 34}.contains(ev.x, ev.y)) { tab_ = return_tab_; return; }
            if (Rect{86, 58, 56, 34}.contains(ev.x, ev.y)) { amps_submode_ = AMPS_UMAP; return; }
            if (Rect{146, 58, 52, 34}.contains(ev.x, ev.y)) { amps_submode_ = AMPS_LIST; return; }
            if (Rect{202, 58, 68, 34}.contains(ev.x, ev.y)) {
                amps_submode_ = AMPS_CLONE;
                clone_capture.scan_files();
                return;
            }

            if (amps_submode_ == AMPS_LIST) {
                const int per_page = 12;
                const int max_page = std::max(0, (total - 1) / per_page);
                if (Rect{276, 58, 36, 34}.contains(ev.x, ev.y)) { bank_page_ = std::max(0, bank_page_ - 1); return; }
                if (Rect{315, 58, 36, 34}.contains(ev.x, ev.y)) { bank_page_ = std::min(max_page, bank_page_ + 1); return; }
                if (Rect{354, 58, 36, 34}.contains(ev.x, ev.y)) { bank_page_ = std::max(0, bank_page_ - 10); return; }
                if (Rect{393, 58, 36, 34}.contains(ev.x, ev.y)) { bank_page_ = std::min(max_page, bank_page_ + 10); return; }
            }

            for (int c = 0; c < 4; ++c) {
                if (Rect{438 + c * 88, 58, 82, 34}.contains(ev.x, ev.y)) {
                    assign_corner_ = (assign_corner_ == c) ? -1 : c;
                    return;
                }
            }
            return;
        }

        if (amps_submode_ == AMPS_CLONE) {
            if (!is_down) return;
            // Left card (X_IN: YOUR GUITAR / DI) controls (x: 16..394, y: 102..330)
            if (Rect{28, 282, 118, 36}.contains(ev.x, ev.y)) {
                if (clone_capture.rec_target() == CloneCaptureManager::REC_IN) {
                    clone_capture.stop_record();
                } else {
                    use_live_input = true;
                    clone_capture.start_record(CloneCaptureManager::REC_IN);
                }
                return;
            }
            if (Rect{152, 282, 110, 36}.contains(ev.x, ev.y)) {
                clone_capture.cycle_file(true, -1);
                return;
            }
            if (Rect{268, 282, 114, 36}.contains(ev.x, ev.y)) {
                clone_capture.cycle_file(true, +1);
                return;
            }

            // Right card (X_OUT: TARGET AMP / SONG STEM) controls (x: 406..784, y: 102..330)
            if (Rect{418, 282, 118, 36}.contains(ev.x, ev.y)) {
                if (clone_capture.rec_target() == CloneCaptureManager::REC_OUT) {
                    clone_capture.stop_record();
                } else {
                    use_live_input = true;
                    clone_capture.start_record(CloneCaptureManager::REC_OUT);
                }
                return;
            }
            if (Rect{542, 282, 110, 36}.contains(ev.x, ev.y)) {
                clone_capture.cycle_file(false, -1);
                return;
            }
            if (Rect{658, 282, 114, 36}.contains(ev.x, ev.y)) {
                clone_capture.cycle_file(false, +1);
                return;
            }

            // Bottom Studio Bar (y: 340..426): Mode pills + [CLONE TO AMP BANK] + [OPEN ON UMAP]
            if (Rect{24, 352, 86, 32}.contains(ev.x, ev.y))  { clone_mode_ = CloneCaptureManager::MODE_AUTO; return; }
            if (Rect{116, 352, 92, 32}.contains(ev.x, ev.y)) { clone_mode_ = CloneCaptureManager::MODE_ALIGNED; return; }
            if (Rect{214, 352, 126, 32}.contains(ev.x, ev.y)) { clone_mode_ = CloneCaptureManager::MODE_TRANSFER; return; }

            if (Rect{352, 350, 268, 42}.contains(ev.x, ev.y)) {
                clone_capture.start_clone(clone_mode_);
                return;
            }
            if (Rect{630, 350, 146, 42}.contains(ev.x, ev.y)) {
                amps_submode_ = AMPS_UMAP;
                return;
            }
            return;
        }

        if (amps_submode_ == AMPS_UMAP) {
            const int ev_code = (ev.type == TouchEvent::DOWN) ? 0 : (ev.type == TouchEvent::MOVE ? 1 : 2);
            const int res = umap_view_.handle_touch(ev_code, ev.x, ev.y, *bundle_, *engine_, z_cur_);
            if (res == 1) {
                // Smooth K-NN IDW morphing in UMAP space!
                morph_mode_active_ = true;
                selected_preset_ = umap_view_.snapped_idx;
                engine_->update_amp_embedding(z_cur_.data(), umap_view_.blended_out_trim);
            } else if (res == 2 && umap_view_.snapped_idx >= 0) {
                if (assign_corner_ >= 0 && assign_corner_ < 4) {
                    corners_[assign_corner_] = static_cast<uint32_t>(umap_view_.snapped_idx);
                    assign_corner_ = -1;
                    apply_morph(morph_x_, morph_y_);
                } else {
                    selected_preset_ = umap_view_.snapped_idx;
                    morph_mode_active_ = false;
                    engine_->update_amp_embedding(z_cur_.data(), bundle_->presets[static_cast<size_t>(selected_preset_)].out_trim);
                }
            }
            return;
        }

        if (!is_down) return;
        const int per_page = 12;
        const int cw = 250, ch = 74, gapx = 9, gapy = 8;
        for (int k = 0; k < per_page; ++k) {
            const int idx = bank_page_ * per_page + k;
            if (idx >= total) break;
            const int col = k % 3, row = k / 3;
            if (Rect{16 + col * (cw + gapx), 104 + row * (ch + gapy), cw, ch}.contains(ev.x, ev.y)) {
                if (assign_corner_ >= 0 && assign_corner_ < 4) {
                    corners_[assign_corner_] = static_cast<uint32_t>(idx);
                    assign_corner_ = -1;
                    apply_morph(morph_x_, morph_y_);
                } else {
                    select_single_preset(idx);
                }
                return;
            }
        }
    }

    // ---- Rendering ----
    void draw_top_bar(gfx::Framebuffer& fb) {
        fb.fill_rect(0, 0, gfx::FB_W, 50, pal::PANEL);
        fb.draw_hline(0, gfx::FB_W - 1, 50, pal::BORDER);

        // 1. Two Primary Mode Tabs: [ PAD ]  [ RIG ]
        static constexpr const char* TABS[2] = {"PAD", "RIG"};
        for (int t = 0; t < 2; ++t) {
            const Rect r = tab_rect(t);
            const bool act = (!tuner_open_ && static_cast<int>(tab_) == t);
            fb.fill_rect(r.x, r.y, r.w, r.h, act ? pal::PANEL_HI : pal::BG);
            fb.stroke_rect(r.x, r.y, r.w, r.h, act ? pal::CYAN : pal::BORDER, act ? 2 : 1);
            fb.draw_text_centered(r.x, r.y, r.w, r.h, TABS[t], act ? pal::CYAN : pal::MUTED, 2);
        }

        // 2. Active Rig Navigator: [ < ] [ #01 RIG NAME*  v ] [ > ] (tap center to open RIGS browser!)
        const Rect rp = rig_prev_rect();
        const Rect rb = rig_box_rect();
        const Rect rn = rig_next_rect();
        const bool rigs_open = (!tuner_open_ && tab_ == TAB_RIGS);
        const bool is_ref_ab = (engine_->amp_ab_mode.load(std::memory_order_relaxed) == 1);
        const uint32_t rcol = is_ref_ab ? pal::AMBER : (rigs_open ? pal::CYAN : pal::BORDER);

        fb.fill_rect(rp.x, rp.y, rp.w, rp.h, pal::BG);
        fb.stroke_rect(rp.x, rp.y, rp.w, rp.h, pal::BORDER);
        fb.draw_text_centered(rp.x, rp.y, rp.w, rp.h, "<", pal::CYAN, 2);

        fb.fill_rect(rb.x, rb.y, rb.w, rb.h, rigs_open ? pal::PANEL_HI : pal::BG);
        fb.stroke_rect(rb.x, rb.y, rb.w, rb.h, rcol, (rigs_open || is_ref_ab) ? 2 : 1);
        char rhdr[36];
        if (is_ref_ab) {
            std::snprintf(rhdr, sizeof(rhdr), "A/B: ORIG A2 NAM!");
        } else {
            std::snprintf(rhdr, sizeof(rhdr), "RIG #%02d%s  %s",
                          active_rig_idx_ + 1, rig_dirty_ ? " *" : "", rigs_open ? "^" : "v");
        }
        fb.draw_text(rb.x + 8, rb.y + 4, rhdr,
                     is_ref_ab ? pal::AMBER : (rig_dirty_ ? pal::AMBER : (rigs_open ? pal::CYAN : pal::MUTED)), 1);
        const char* rname = (active_rig_idx_ >= 0 && active_rig_idx_ < NUM_RIG_PRESETS)
            ? rig_presets_[active_rig_idx_].name : "CUSTOM";
        fb.draw_text(rb.x + 8, rb.y + 19, rname, pal::TEXT, 1, 28);

        fb.fill_rect(rn.x, rn.y, rn.w, rn.h, pal::BG);
        fb.stroke_rect(rn.x, rn.y, rn.w, rn.h, pal::BORDER);
        fb.draw_text_centered(rn.x, rn.y, rn.w, rn.h, ">", pal::CYAN, 2);

        // 3. Global Tap Tempo Button with live blinking beat LED
        const Rect tr = tap_btn_rect();
        const float beat_ms = 60000.0f / std::clamp(tap_bpm_, 40.0f, 240.0f);
        const float elapsed_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - beat_anchor_).count();
        const float phase = std::fmod(std::max(0.0f, elapsed_ms), beat_ms) / beat_ms;
        const bool beat_flash = (phase < 0.22f);
        fb.fill_rect(tr.x, tr.y, tr.w, tr.h, beat_flash ? gfx::rgb(20, 44, 56) : pal::BG);
        fb.stroke_rect(tr.x, tr.y, tr.w, tr.h, beat_flash ? pal::CYAN : pal::BORDER, beat_flash ? 2 : 1);
        fb.fill_circle(tr.x + 12, tr.y + 11, 4, beat_flash ? pal::CYAN : gfx::rgb(46, 56, 72));
        fb.draw_text(tr.x + 22, tr.y + 7, "TAP BPM", beat_flash ? pal::CYAN : pal::MUTED, 1);
        char bpm_buf[24];
        std::snprintf(bpm_buf, sizeof(bpm_buf), "%3.0f BPM", tap_bpm_);
        fb.draw_text_centered(tr.x, tr.y + 17, tr.w, 18, bpm_buf, pal::TEXT, 1);

        // 4. Built-In Chromatic Tuner Toggle Button
        const Rect tunr = tuner_btn_rect();
        fb.fill_rect(tunr.x, tunr.y, tunr.w, tunr.h, tuner_open_ ? gfx::rgb(16, 52, 34) : pal::BG);
        fb.stroke_rect(tunr.x, tunr.y, tunr.w, tunr.h, tuner_open_ ? pal::GREEN : pal::BORDER, tuner_open_ ? 2 : 1);
        fb.draw_text_centered(tunr.x, tunr.y, tunr.w, tunr.h, "TUNE", tuner_open_ ? pal::GREEN : pal::TEXT, 1);

        // 5. Context-Aware Slot: DI Loop Switcher (in DI mode) OR Live Input Level Meter (in LIVE mode!)
        const Rect dr = di_btn_rect();
        if (use_live_input) {
            const float pin = std::clamp(engine_->telemetry.peak_in.load(std::memory_order_relaxed), 0.0f, 1.0f);
            const bool clip = (pin > 0.90f);
            fb.fill_rect(dr.x, dr.y, dr.w, dr.h, clip ? gfx::rgb(56, 16, 20) : pal::BG);
            fb.stroke_rect(dr.x, dr.y, dr.w, dr.h, clip ? pal::RED : pal::MAGENTA, 1);
            fb.draw_text(dr.x + 6, dr.y + 5, clip ? "IN CLIP!" : "LIVE IN", clip ? pal::RED : pal::MAGENTA, 1);
            fb.fill_rect(dr.x + 6, dr.y + 20, dr.w - 12, 11, pal::PANEL);
            const int bw = static_cast<int>((dr.w - 12) * std::min(1.0f, std::sqrt(pin)));
            fb.fill_rect(dr.x + 6, dr.y + 20, bw, 11, clip ? pal::RED : (pin > 0.55f ? pal::AMBER : pal::GREEN));
        } else {
            fb.fill_rect(dr.x, dr.y, dr.w, dr.h, gfx::rgb(16, 32, 44));
            fb.stroke_rect(dr.x, dr.y, dr.w, dr.h, pal::CYAN, 1);
            char di_hdr[32];
            const int n_di = static_cast<int>(di_names.size());
            if (n_di > 0) std::snprintf(di_hdr, sizeof(di_hdr), "DI %d/%d >", active_di_idx + 1, n_di);
            else          std::snprintf(di_hdr, sizeof(di_hdr), "DI LOOP");
            fb.draw_text(dr.x + 6, dr.y + 4, di_hdr, pal::CYAN, 1);
            const char* dname = (n_di > 0 && active_di_idx >= 0 && active_di_idx < n_di)
                ? di_names[static_cast<size_t>(active_di_idx)].c_str() : "NONE";
            fb.draw_text(dr.x + 6, dr.y + 19, dname, pal::TEXT, 1, 13);
        }

        // 6. Right Telemetry (Tap to open I/O + MIDI Drawer!): CPU % + Temp + Dual Stereo L/R Meters!
        const float cpu  = std::clamp(engine_->telemetry.cpu_load_pct.load(std::memory_order_relaxed), 0.0f, 100.0f);
        const float pkl  = std::clamp(engine_->telemetry.peak_out_l.load(std::memory_order_relaxed), 0.0f, 1.0f);
        const float pkr  = std::clamp(engine_->telemetry.peak_out_r.load(std::memory_order_relaxed), 0.0f, 1.0f);
        const float gr   = engine_->telemetry.limiter_gr_db.load(std::memory_order_relaxed);
        const float temp = engine_->telemetry.cpu_temp_c.load(std::memory_order_relaxed);
        const int route  = engine_->output_routing.load(std::memory_order_relaxed);
        static constexpr const char* RTAG[4] = {"ST", "NC", "DR", "MO"};
        if (io_midi_open_) fb.stroke_rect(661, 3, 134, 43, pal::CYAN, 1);
        char buf[32];
        if (gr < -0.5f) {
            std::snprintf(buf, sizeof(buf), "CPU%2.0f%% L%+.0f", cpu, gr);
        } else {
            std::snprintf(buf, sizeof(buf), "CPU %2.0f%%", cpu);
        }
        fb.draw_text(664, 6, buf, (gr < -2.0f) ? pal::AMBER : ((cpu > 75.0f) ? pal::RED : pal::MUTED), 1);
        if (temp > 0.0f && temp < 130.0f) {
            char tbuf[16];
            std::snprintf(tbuf, sizeof(tbuf), "%2.0fC", temp);
            const uint32_t tcol = (temp >= 75.0f) ? pal::RED : ((temp >= 65.0f) ? pal::AMBER : pal::GREEN);
            fb.draw_text(766, 6, tbuf, tcol, 1);
        }
        fb.fill_rect(664, 17, 128, 7, pal::BG);
        fb.fill_rect(664, 17, static_cast<int>(1.28f * cpu), 7, (cpu > 75.0f) ? pal::RED : pal::CYAN);

        // Dual L/R Stereo Output Meter + Routing Badge (ST/NC/DR/MO)
        fb.draw_text(664, 29, RTAG[std::clamp(route, 0, 3)], (route == OUT_STEREO) ? pal::CYAN : pal::AMBER, 1);
        fb.fill_rect(684, 27, 108, 6, pal::BG);
        fb.fill_rect(684, 27, static_cast<int>(108.0f * std::min(1.0f, std::sqrt(pkl))), 6,
                     (pkl > 0.85f) ? pal::RED : (pkl > 0.5f ? pal::AMBER : pal::GREEN));
        fb.fill_rect(684, 35, 108, 6, pal::BG);
        fb.fill_rect(684, 35, static_cast<int>(108.0f * std::min(1.0f, std::sqrt(pkr))), 6,
                     (pkr > 0.85f) ? pal::RED : (pkr > 0.5f ? pal::AMBER : pal::CYAN));
    }

    void draw_io_midi_overlay(gfx::Framebuffer& fb) {
        fb.fill_rect(12, 56, 776, 372, pal::PANEL);
        fb.stroke_rect(12, 56, 776, 372, pal::CYAN, 2);
        fb.draw_text(22, 74, "DUAL TRANSFORMER OUTPUT ROUTING  &  MIDI LEARN (LIVTRA NEXFOOT)", pal::CYAN, 1);
        fb.fill_rect(684, 66, 94, 34, pal::BG);
        fb.stroke_rect(684, 66, 94, 34, pal::CYAN, 2);
        fb.draw_text_centered(684, 66, 94, 34, "CLOSE", pal::CYAN, 1);

        // 1. 4 Dual-Output Routing Cards (y: 112..152)
        const int cur_r = engine_->output_routing.load(std::memory_order_relaxed);
        static constexpr const char* RTITLE[4] = {"STEREO L/R", "L:WET  R:NO-CAB", "L:WET  R:DRY DI", "DUAL MONO ISO"};
        static constexpr const char* RSUB[4]   = {"PING-PONG / WIDE FX", "FOH PA + REAL AMP", "WET + CLEAN RE-AMP", "IDENTICAL L = R"};
        for (int r = 0; r < 4; ++r) {
            const bool act = (cur_r == r);
            const int rx = 22 + r * 190;
            fb.fill_rect(rx, 112, 182, 40, act ? gfx::rgb(14, 46, 58) : pal::BG);
            fb.stroke_rect(rx, 112, 182, 40, act ? pal::CYAN : pal::BORDER, act ? 2 : 1);
            fb.draw_text_centered(rx, 116, 182, 16, RTITLE[r], act ? pal::CYAN : pal::TEXT, 1);
            fb.draw_text_centered(rx, 133, 182, 14, RSUB[r], pal::MUTED, 1);
        }

        // 2. MIDI Learn Status Bar + Nexfoot Default Reset (y: 166..196)
        const auto& mr = engine_->midi_router;
        fb.fill_rect(22, 166, 514, 30, mr.learn_armed ? gfx::rgb(64, 24, 28) : pal::BG);
        fb.stroke_rect(22, 166, 514, 30, mr.learn_armed ? pal::RED : pal::BORDER);
        fb.draw_text(32, 177, mr.last_status.c_str(), mr.learn_armed ? pal::AMBER : pal::GREEN, 1, 78);

        fb.fill_rect(544, 166, 234, 30, pal::BG);
        fb.stroke_rect(544, 166, 234, 30, pal::AMBER);
        fb.draw_text_centered(544, 166, 234, 30, "LOAD LIVTRA NEXFOOT DEFAULT", pal::AMBER, 1);

        // 3. 10 Interactive MIDI Learn Rows (2 cols x 5 rows)
        static constexpr uint8_t ACTS[10] = {
            MIDI_ACT_RIG_PREV, MIDI_ACT_RIG_NEXT, MIDI_ACT_TAP_TEMPO, MIDI_ACT_TUNER_TOGGLE,
            MIDI_ACT_LOOPER_REC_PLAY, MIDI_ACT_LOOPER_STOP, MIDI_ACT_LOOPER_UNDO,
            MIDI_ACT_CLOUD_FREEZE, MIDI_ACT_PAD_X, MIDI_ACT_PAD_Y
        };
        for (int i = 0; i < 10; ++i) {
            const int col = i % 2, row = i / 2;
            const int rx = 22 + col * 380;
            const int ry = 204 + row * 42;
            const bool learning = (mr.learn_armed && mr.learn_target.action == ACTS[i]);

            // Find current binding string
            char bstr[32] = "UNBOUND";
            for (int b = 0; b < mr.num_bindings; ++b) {
                if (mr.bindings[b].action == ACTS[i]) {
                    std::snprintf(bstr, sizeof(bstr), "%s #%u",
                                  mr.bindings[b].kind == MIDI_KIND_CC ? "CC" : (mr.bindings[b].kind == MIDI_KIND_PC ? "PC" : "NOTE"),
                                  mr.bindings[b].number);
                    break;
                }
            }

            fb.fill_rect(rx, ry, 374, 38, learning ? gfx::rgb(52, 22, 28) : pal::BG);
            fb.stroke_rect(rx, ry, 374, 38, learning ? pal::RED : pal::BORDER, learning ? 2 : 1);
            fb.draw_text(rx + 10, ry + 15, MidiRouter::action_name(ACTS[i]), pal::TEXT, 1);
            fb.draw_text(rx + 190, ry + 15, bstr, pal::CYAN, 1);

            fb.fill_rect(rx + 292, ry + 4, 78, 30, learning ? pal::RED : pal::PANEL_HI);
            fb.stroke_rect(rx + 292, ry + 4, 78, 30, learning ? pal::RED : pal::AMBER);
            fb.draw_text_centered(rx + 292, ry + 4, 78, 30, learning ? "WAIT..." : "LEARN",
                                  learning ? pal::BG : pal::AMBER, 1);
        }
    }

    void draw_tuner_overlay(gfx::Framebuffer& fb) {
        fb.fill_rect(14, 58, 772, 370, pal::PANEL);
        fb.stroke_rect(14, 58, 772, 370, pal::GREEN, 2);
        fb.draw_text_centered(14, 68, 772, 20, "CHROMATIC STAGE TUNER  (A4 = 440.0 Hz  |  YIN TRACKER)", pal::MUTED, 1);

        const bool pitched = engine_->telemetry.tuner_pitched.load(std::memory_order_relaxed);
        const float freq = engine_->telemetry.tuner_freq_hz.load(std::memory_order_relaxed);
        const bool valid = pitched && (freq >= 55.0f && freq <= 1300.0f);

        static constexpr const char* NOTES[12] = {"C","C#","D","Eb","E","F","F#","G","Ab","A","Bb","B"};
        int midi_n = -1;
        float cents = 0.0f;
        char note_str[16] = "--";
        char info_str[64] = "PLAY AN OPEN STRING...";
        uint32_t tune_col = pal::MUTED;

        if (valid) {
            const float midi_f = 69.0f + 12.0f * std::log2(freq / 440.0f);
            midi_n = static_cast<int>(std::round(midi_f));
            cents = std::clamp((midi_f - static_cast<float>(midi_n)) * 100.0f, -50.0f, 50.0f);
            const int pc = ((midi_n % 12) + 12) % 12;
            const int oct = (midi_n / 12) - 1;
            std::snprintf(note_str, sizeof(note_str), "%s%d", NOTES[pc], oct);
            const bool in_tune = (std::fabs(cents) <= 3.5f);
            tune_col = in_tune ? pal::GREEN : (std::fabs(cents) <= 12.0f ? pal::AMBER : pal::RED);
            if (in_tune) {
                std::snprintf(info_str, sizeof(info_str), "%.1f Hz   |   IN TUNE  (%+.1f ct)", freq, cents);
            } else {
                std::snprintf(info_str, sizeof(info_str), "%.1f Hz   |   %+.1f cents  (%s)",
                              freq, cents, (cents < 0.0f) ? "FLAT - TUNE UP" : "SHARP - TUNE DOWN");
            }
        }

        // Giant centered Note Display
        fb.fill_rect(260, 96, 280, 96, pal::BG);
        fb.stroke_rect(260, 96, 280, 96, tune_col, 2);
        if (valid && std::fabs(cents) <= 3.5f) fb.draw_glow(400, 144, 62, pal::GREEN, 100);
        fb.draw_text_centered(260, 106, 280, 76, note_str, tune_col, 4);
        fb.draw_text_centered(14, 200, 772, 20, info_str, valid ? pal::TEXT : pal::MUTED, 1);

        // High-contrast Strobe/Needle Bar (-50 ct .. 0 .. +50 ct)
        const int bx = 80, by = 230, bw = 640, bh = 50;
        const int mid_x = bx + bw / 2;
        fb.fill_rect(bx, by, bw, bh, pal::BG);
        fb.stroke_rect(bx, by, bw, bh, pal::BORDER, 2);
        // Center green target zone (+/- 3.5 cents)
        fb.fill_rect(mid_x - 22, by + 2, 44, bh - 4, gfx::rgb(14, 44, 26));
        fb.draw_vline(mid_x, by, by + bh - 1, pal::GREEN);
        for (int ct = -40; ct <= 40; ct += 10) {
            if (ct == 0) continue;
            const int tx = mid_x + (ct * (bw / 2)) / 50;
            fb.draw_vline(tx, by + 36, by + bh - 2, pal::BORDER);
        }
        fb.draw_text(bx + 6, by + 6, "-50 FLAT", pal::MUTED, 1);
        fb.draw_text(bx + bw - 62, by + 6, "+50 SHARP", pal::MUTED, 1);

        if (valid) {
            const int nx = mid_x + static_cast<int>((cents / 50.0f) * (bw / 2 - 12));
            const int bar_l = std::min(mid_x, nx);
            const int bar_w = std::max(6, std::abs(nx - mid_x));
            fb.fill_rect(bar_l, by + 16, bar_w, 18, gfx::blend_rgb(pal::BG, tune_col, 140));
            fb.fill_rect(nx - 4, by + 6, 9, bh - 12, tune_col);
        }

        // Standard 6-string Guitar Reference Pills
        static constexpr const char* STRINGS[6] = {"E2  82Hz", "A2 110Hz", "D3 147Hz", "G3 196Hz", "B3 247Hz", "E4 330Hz"};
        static constexpr int SMIDI[6] = {40, 45, 50, 55, 59, 64};
        for (int i = 0; i < 6; ++i) {
            const bool match = (valid && midi_n == SMIDI[i]);
            const int sx = 80 + i * 108;
            fb.fill_rect(sx, 298, 100, 42, match ? gfx::rgb(18, 52, 34) : pal::BG);
            fb.stroke_rect(sx, 298, 100, 42, match ? tune_col : pal::BORDER, match ? 2 : 1);
            fb.draw_text_centered(sx, 298, 100, 42, STRINGS[i], match ? pal::TEXT : pal::MUTED, 1);
        }

        // Mute Output + Close Buttons
        const bool muted = engine_->telemetry.tuner_mute.load(std::memory_order_relaxed);
        fb.fill_rect(210, 366, 210, 44, muted ? gfx::rgb(68, 18, 22) : pal::BG);
        fb.stroke_rect(210, 366, 210, 44, muted ? pal::RED : pal::AMBER, 2);
        fb.draw_text_centered(210, 366, 210, 44, muted ? "OUTPUT MUTED (TAP)" : "MUTE WHILE TUNING",
                              muted ? pal::RED : pal::AMBER, 1);

        fb.fill_rect(440, 366, 150, 44, pal::PANEL_HI);
        fb.stroke_rect(440, 366, 150, 44, pal::CYAN, 2);
        fb.draw_text_centered(440, 366, 150, 44, "CLOSE TUNER", pal::CYAN, 1);
    }

    void draw_bottom_bar(gfx::Framebuffer& fb) {
        fb.fill_rect(0, 436, gfx::FB_W, 44, pal::PANEL);
        fb.draw_hline(0, gfx::FB_W - 1, 436, pal::BORDER);

        const Rect pb = play_btn_rect();
        fb.fill_rect(pb.x, pb.y, pb.w, pb.h, audio_paused ? gfx::rgb(52, 22, 26) : gfx::rgb(18, 48, 32));
        fb.stroke_rect(pb.x, pb.y, pb.w, pb.h, audio_paused ? pal::RED : pal::GREEN);
        fb.draw_text_centered(pb.x, pb.y, pb.w, pb.h, audio_paused ? "PAUSE" : "PLAY",
                              audio_paused ? pal::RED : pal::GREEN, 1);

        const Rect ib = input_btn_rect();
        fb.fill_rect(ib.x, ib.y, ib.w, ib.h, use_live_input ? gfx::rgb(52, 20, 46) : pal::BG);
        fb.stroke_rect(ib.x, ib.y, ib.w, ib.h, use_live_input ? pal::MAGENTA : pal::BORDER);
        fb.draw_text_centered(ib.x, ib.y, ib.w, ib.h, use_live_input ? "LIVE" : "DI LOOP",
                              use_live_input ? pal::MAGENTA : pal::TEXT, 1);

        for (int s = 0; s < NUM_SLOTS; ++s) {
            const Rect r = bottom_slot_rect(s);
            const int t = engine_->slots[s].type.load(std::memory_order_relaxed);
            const bool on = engine_->slots[s].enabled.load(std::memory_order_relaxed);
            const bool sel = (tab_ == TAB_RIG && selected_slot_ == s);
            const bool par = slot_in_parallel_zone(s);
            const int lane = engine_->slots[s].lane.load(std::memory_order_relaxed);
            const uint32_t col = type_color(t);

            if (t == SLOT_EMPTY) {
                fb.fill_rect(r.x, r.y, r.w, r.h, pal::BG);
                fb.stroke_rect(r.x, r.y, r.w, r.h, sel ? pal::TEXT : gfx::rgb(34, 40, 54), sel ? 2 : 1);
                fb.draw_text_centered(r.x, r.y, r.w, r.h, "+", pal::MUTED, 1);
            } else {
                fb.fill_rect(r.x, r.y, r.w, r.h, on ? gfx::blend_rgb(pal::BG, col, 52) : pal::BG);
                fb.stroke_rect(r.x, r.y, r.w, r.h, sel ? pal::TEXT : (on ? col : pal::BORDER), sel ? 2 : 1);
                fb.fill_circle(r.x + 7, r.y + r.h / 2, 3, on ? col : gfx::rgb(46, 52, 66));
                fb.draw_text(r.x + 14, r.y + 12, type_short(t), on ? pal::TEXT : pal::MUTED, 1, 9);
                if (par) {
                    fb.fill_rect(r.x + r.w - 11, r.y + 2, 9, 10, lane == 1 ? pal::MAGENTA : pal::CYAN);
                    fb.draw_text(r.x + r.w - 9, r.y + 3, lane == 1 ? "B" : "A", pal::BG, 1);
                }
            }
            if (s + 1 < NUM_SLOTS) {
                fb.draw_hline(r.x + r.w, r.x + r.w + 5, r.y + r.h / 2, par ? pal::MAGENTA : pal::BORDER);
            }
        }
    }

    void draw_pad_tab(gfx::Framebuffer& fb) {
        const bool is_xy = (pad_mode_ == MODE_XY);
        fb.fill_rect(SIDE_X, 58, 100, 36, is_xy ? pal::CYAN : pal::PANEL);
        fb.stroke_rect(SIDE_X, 58, 100, 36, pal::CYAN);
        fb.draw_text_centered(SIDE_X, 58, 100, 36, "XY AXIS", is_xy ? pal::BG : pal::CYAN, 2);

        fb.fill_rect(SIDE_X + 106, 58, 100, 36, !is_xy ? pal::MAGENTA : pal::PANEL);
        fb.stroke_rect(SIDE_X + 106, 58, 100, 36, pal::MAGENTA);
        fb.draw_text_centered(SIDE_X + 106, 58, 100, 36, "ZONES", !is_xy ? pal::BG : pal::MAGENTA, 2);

        if (is_xy) draw_pad_xy_mode(fb);
        else       draw_pad_zones_mode(fb);
    }

    void draw_pad_xy_mode(gfx::Framebuffer& fb) {
        const uint32_t cx_col = target_color(map_x_);
        const uint32_t cy_col = target_color(map_y_);
        const bool is_morph = (map_x_.slot < 0 && map_x_.param == 0 && map_y_.slot < 0 && map_y_.param == 1);

        if (is_morph) {
            fb.fill_bilinear_rect(PAD_X, PAD_Y, PAD_W, PAD_H,
                                  gfx::rgb(12, 36, 56), gfx::rgb(46, 36, 14),
                                  gfx::rgb(48, 16, 46), gfx::rgb(64, 16, 22));
        } else {
            fb.fill_bilinear_rect(PAD_X, PAD_Y, PAD_W, PAD_H,
                                  gfx::blend_rgb(pal::BG, cy_col, 42),
                                  gfx::blend_rgb(pal::BG, gfx::lerp_rgb(cx_col, cy_col, 0.5f), 64),
                                  pal::BG,
                                  gfx::blend_rgb(pal::BG, cx_col, 42));
        }

        for (int i = 1; i < 8; ++i) {
            fb.draw_vline(PAD_X + (PAD_W * i) / 8, PAD_Y, PAD_Y + PAD_H - 1, cx_col, 32);
            fb.draw_hline(PAD_X, PAD_X + PAD_W - 1, PAD_Y + (PAD_H * i) / 8, cy_col, 32);
        }
        fb.stroke_rect(PAD_X, PAD_Y, PAD_W, PAD_H, cx_col, 2);

        char nx[32], ny[32], vx[24], vy[24];
        format_target_name(map_x_, nx, sizeof(nx));
        format_target_name(map_y_, ny, sizeof(ny));
        format_target_val(map_x_, vx, sizeof(vx));
        format_target_val(map_y_, vy, sizeof(vy));

        if (is_morph && bundle_ && !bundle_->presets.empty()) {
            fb.draw_text(PAD_X + 10, PAD_Y + 10, bundle_->presets[corners_[0]].name, pal::CYAN, 1, 28);
            fb.draw_text(PAD_X + PAD_W - 172, PAD_Y + 10, bundle_->presets[corners_[1]].name, pal::AMBER, 1, 28);
            fb.draw_text(PAD_X + 10, PAD_Y + PAD_H - 18, bundle_->presets[corners_[2]].name, pal::MAGENTA, 1, 28);
            fb.draw_text(PAD_X + PAD_W - 172, PAD_Y + PAD_H - 18, bundle_->presets[corners_[3]].name, pal::RED, 1, 28);
        } else {
            char lx[64], ly[64];
            std::snprintf(lx, sizeof(lx), "X: %s = %s", nx, vx);
            std::snprintf(ly, sizeof(ly), "Y: %s = %s", ny, vy);
            fb.draw_text(PAD_X + 12, PAD_Y + 12, ly, cy_col, 2);
            fb.draw_text(PAD_X + 12, PAD_Y + PAD_H - 24, lx, cx_col, 2);
        }

        for (int i = 0; i < TRAIL_LEN; ++i) {
            const int idx = (trail_head_ + i) % TRAIL_LEN;
            if (trail_[idx].x > 0) {
                fb.fill_circle(trail_[idx].x, trail_[idx].y, 3, cx_col, static_cast<uint8_t>(14 + i * 10));
            }
        }
        const float ux = get_target_norm(map_x_);
        const float uy_raw = get_target_norm(map_y_);
        const bool y_is_morph = (map_y_.slot < 0 && map_y_.param == 1);
        const int rx = PAD_X + static_cast<int>(ux * PAD_W);
        const int ry = PAD_Y + static_cast<int>((y_is_morph ? uy_raw : (1.0f - uy_raw)) * PAD_H);
        fb.draw_hline(PAD_X + 2, PAD_X + PAD_W - 3, ry, cy_col, 90);
        fb.draw_vline(rx, PAD_Y + 2, PAD_Y + PAD_H - 3, cx_col, 90);
        fb.draw_glow(rx, ry, 44, cx_col, 160);
        fb.stroke_circle(rx, ry, 18, cx_col, 2);
        fb.fill_circle(rx, ry, 6, pal::TEXT);

        fb.draw_text(SIDE_X, 108, "X-AXIS TARGET", pal::CYAN, 1);
        fb.draw_text(SIDE_X + SIDE_W - static_cast<int>(std::strlen(vx)) * 6, 108, vx, pal::TEXT, 1);
        fb.fill_rect(SIDE_X, 126, 34, 36, pal::PANEL);
        fb.stroke_rect(SIDE_X, 126, 34, 36, pal::CYAN);
        fb.draw_text_centered(SIDE_X, 126, 34, 36, "<", pal::CYAN, 2);
        fb.fill_rect(SIDE_X + 36, 126, SIDE_W - 72, 36, pal::PANEL_HI);
        fb.stroke_rect(SIDE_X + 36, 126, SIDE_W - 72, 36, pal::BORDER);
        fb.draw_text_centered(SIDE_X + 36, 126, SIDE_W - 72, 36, nx, pal::TEXT, 1);
        fb.fill_rect(SIDE_X + SIDE_W - 34, 126, 34, 36, pal::PANEL);
        fb.stroke_rect(SIDE_X + SIDE_W - 34, 126, 34, 36, pal::CYAN);
        fb.draw_text_centered(SIDE_X + SIDE_W - 34, 126, 34, 36, ">", pal::CYAN, 2);

        fb.draw_text(SIDE_X, 180, "Y-AXIS TARGET", pal::MAGENTA, 1);
        fb.draw_text(SIDE_X + SIDE_W - static_cast<int>(std::strlen(vy)) * 6, 180, vy, pal::TEXT, 1);
        fb.fill_rect(SIDE_X, 198, 34, 36, pal::PANEL);
        fb.stroke_rect(SIDE_X, 198, 34, 36, pal::MAGENTA);
        fb.draw_text_centered(SIDE_X, 198, 34, 36, "<", pal::MAGENTA, 2);
        fb.fill_rect(SIDE_X + 36, 198, SIDE_W - 72, 36, pal::PANEL_HI);
        fb.stroke_rect(SIDE_X + 36, 198, SIDE_W - 72, 36, pal::BORDER);
        fb.draw_text_centered(SIDE_X + 36, 198, SIDE_W - 72, 36, ny, pal::TEXT, 1);
        fb.fill_rect(SIDE_X + SIDE_W - 34, 198, 34, 36, pal::PANEL);
        fb.stroke_rect(SIDE_X + SIDE_W - 34, 198, 34, 36, pal::MAGENTA);
        fb.draw_text_centered(SIDE_X + SIDE_W - 34, 198, 34, 36, ">", pal::MAGENTA, 2);

        fb.fill_rect(SIDE_X, 260, 100, 40, pal::PANEL);
        fb.stroke_rect(SIDE_X, 260, 100, 40, pal::CYAN);
        fb.draw_text_centered(SIDE_X, 260, 100, 40, "4-WAY AMP", pal::CYAN, 1);

        fb.fill_rect(SIDE_X + 106, 260, 100, 40, pal::PANEL);
        fb.stroke_rect(SIDE_X + 106, 260, 100, 40, pal::GREEN);
        fb.draw_text_centered(SIDE_X + 106, 260, 100, 40, "PICK AMPS", pal::GREEN, 1);

        fb.fill_rect(SIDE_X, 310, SIDE_W, 40, pal::PANEL);
        fb.stroke_rect(SIDE_X, 310, SIDE_W, 40, pal::BORDER);
        fb.draw_text_centered(SIDE_X, 310, SIDE_W, 40, "SWAP X <-> Y AXES", pal::TEXT, 1);

        fb.fill_rect(SIDE_X, 360, SIDE_W, 46, pal::PANEL);
        fb.stroke_rect(SIDE_X, 360, SIDE_W, 46, pal::AMBER);
        fb.draw_text_centered(SIDE_X, 360, SIDE_W, 46, "EDIT MODULAR RIG >", pal::AMBER, 1);
    }

    void draw_pad_zones_mode(gfx::Framebuffer& fb) {
        const int zw = (PAD_W - 8) / 2;
        const int zh = (PAD_H - 8) / 2;
        for (int z = 0; z < 4; ++z) {
            const int col = z % 2, row = z / 2;
            const int zx = PAD_X + col * (zw + 8);
            const int zy = PAD_Y + row * (zh + 8);
            const auto& sc = zones_[z];
            const bool act = (active_zone_ == z);
            const uint32_t bg = act ? gfx::blend_rgb(pal::PANEL, sc.color, 72)
                                    : gfx::blend_rgb(pal::BG, sc.color, 26);
            fb.fill_rect(zx, zy, zw, zh, bg);
            fb.stroke_rect(zx, zy, zw, zh, capture_zone_armed_ ? pal::RED : (act ? sc.color : pal::BORDER),
                           act || capture_zone_armed_ ? 3 : 1);

            char zhdr[24];
            std::snprintf(zhdr, sizeof(zhdr), "ZONE %d", z + 1);
            fb.draw_text(zx + 14, zy + 14, zhdr, sc.color, 2);
            fb.draw_text_centered(zx, zy + 62, zw, 28, sc.name, pal::TEXT, 2);

            char chain[80] = "";
            for (int s = 0; s < NUM_SLOTS; ++s) {
                if (sc.slots[s].type != SLOT_EMPTY && sc.slots[s].enabled) {
                    if (chain[0] != '\0') std::strncat(chain, ">", sizeof(chain) - std::strlen(chain) - 1);
                    std::strncat(chain, type_short(sc.slots[s].type), sizeof(chain) - std::strlen(chain) - 1);
                }
            }
            fb.draw_text_centered(zx, zy + 114, zw, 20, chain[0] ? chain : "BYPASS", pal::MUTED, 1);
            if (capture_zone_armed_) {
                fb.draw_text_centered(zx, zy + zh - 28, zw, 18, "TAP TO SAVE CURRENT RIG", pal::RED, 1);
            }
        }

        fb.fill_rect(SIDE_X, 110, SIDE_W, 50, capture_zone_armed_ ? pal::RED : pal::PANEL);
        fb.stroke_rect(SIDE_X, 110, SIDE_W, 50, pal::RED, 2);
        fb.draw_text_centered(SIDE_X, 110, SIDE_W, 50,
                              capture_zone_armed_ ? "TAP ANY ZONE..." : "CAPTURE RIG->ZONE",
                              capture_zone_armed_ ? pal::BG : pal::TEXT, 1);

        for (int z = 0; z < 4; ++z) {
            const int y = 178 + z * 58;
            const bool act = (active_zone_ == z);
            fb.fill_rect(SIDE_X, y, SIDE_W, 48, act ? pal::PANEL_HI : pal::PANEL);
            fb.stroke_rect(SIDE_X, y, SIDE_W, 48, act ? zones_[z].color : pal::BORDER, act ? 2 : 1);
            char lbl[40];
            std::snprintf(lbl, sizeof(lbl), "Z%d: %s", z + 1, zones_[z].name);
            fb.draw_text(SIDE_X + 10, y + 18, lbl, act ? zones_[z].color : pal::TEXT, 1, 30);
        }
    }

    void draw_rig_tab(gfx::Framebuffer& fb) {
        // 1. Top 8-Slot Modular Signal Chain Strip with [WDF]/[NAM]/[IR] badges & Parallel Lane markers!
        for (int s = 0; s < NUM_SLOTS; ++s) {
            const Rect r = top_slot_rect(s);
            const int t = engine_->slots[s].type.load(std::memory_order_relaxed);
            const bool on = engine_->slots[s].enabled.load(std::memory_order_relaxed);
            const bool sel = (selected_slot_ == s);
            const bool par = slot_in_parallel_zone(s);
            const int lane = engine_->slots[s].lane.load(std::memory_order_relaxed);
            const uint32_t col = type_color(t);

            if (t == SLOT_EMPTY) {
                fb.fill_rect(r.x, r.y, r.w, r.h, sel ? pal::PANEL_HI : pal::BG);
                fb.stroke_rect(r.x, r.y, r.w, r.h, sel ? pal::CYAN : gfx::rgb(42, 48, 64), sel ? 2 : 1);
                char sl[12];
                std::snprintf(sl, sizeof(sl), "%d: +", s + 1);
                fb.draw_text_centered(r.x, r.y, r.w, r.h, sl, sel ? pal::CYAN : pal::MUTED, 1);
            } else {
                fb.fill_rect(r.x, r.y, r.w, r.h, sel ? gfx::blend_rgb(pal::PANEL, col, 64) : pal::PANEL);
                fb.stroke_rect(r.x, r.y, r.w, r.h, sel ? pal::TEXT : (on ? col : pal::BORDER), sel ? 2 : 1);
                // Active LED + compact engine badge (WDF / NAM / IR / DSP / PAR)
                fb.fill_circle(r.x + 10, r.y + 11, 4, on ? col : gfx::rgb(44, 50, 64));
                const char* badge = type_engine_badge(t);
                if (badge[0]) {
                    fb.draw_text(r.x + r.w - static_cast<int>(std::strlen(badge)) * 6 - 5, r.y + 7,
                                 badge, badge_color(t), 1);
                }
                fb.draw_text_centered(r.x, r.y + 22, r.w, 18, type_short(t), on || sel ? pal::TEXT : pal::MUTED, 1);
                if (par) {
                    const uint32_t lc = (lane == 1) ? pal::MAGENTA : pal::CYAN;
                    fb.fill_rect(r.x + 4, r.y + r.h - 12, r.w - 8, 10, lc);
                    fb.draw_text_centered(r.x + 4, r.y + r.h - 12, r.w - 8, 10,
                                          lane == 1 ? "PATH B" : "PATH A", pal::BG, 1);
                }
            }

            if (s + 1 < NUM_SLOTS) {
                const int ax = r.x + r.w + 1;
                const int ay = r.y + r.h / 2;
                const uint32_t ac = par ? pal::MAGENTA : pal::MUTED;
                fb.draw_hline(ax, ax + 8, ay, ac);
                fb.draw_line(ax + 5, ay - 3, ax + 8, ay, ac);
                fb.draw_line(ax + 5, ay + 3, ax + 8, ay, ac);
            }
        }

        const int stype = engine_->slots[selected_slot_].type.load(std::memory_order_relaxed);

        // 2A. Categorized 6-Tab Musical Module Picker (33 engines in roomy 3x2 cards!)
        if (picking_effect_ || stype == SLOT_EMPTY) {
            fb.fill_rect(12, 124, 776, 304, pal::PANEL);
            fb.stroke_rect(12, 124, 776, 304, pal::CYAN, 2);
            char hdr[64];
            std::snprintf(hdr, sizeof(hdr), "SLOT %d  |  PICK A MODULE (33 ENGINES)", selected_slot_ + 1);
            fb.draw_text(22, 136, hdr, pal::CYAN, 2);

            fb.fill_rect(662, 130, 114, 28, pal::BG);
            fb.stroke_rect(662, 130, 114, 28, pal::RED);
            fb.draw_text_centered(662, 130, 114, 28, "CLEAR SLOT", pal::RED, 1);

            // 6 Category Tabs (y: 164..194)
            for (int c = 0; c < PICK_CATS; ++c) {
                const auto& cd = picker_cat_def(c);
                const bool act = (picker_cat_ == c);
                const int tx = 20 + c * 126;
                fb.fill_rect(tx, 164, 122, 30, act ? cd.color : pal::BG);
                fb.stroke_rect(tx, 164, 122, 30, act ? cd.color : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(tx, 164, 122, 30, cd.name, act ? pal::BG : cd.color, 1);
            }

            // 3x2 Spacious Module Cards (y: 202..412)
            const auto& def = picker_cat_def(picker_cat_);
            const int cw = 246, ch = 100, gapx = 8, gapy = 8;
            for (int k = 0; k < def.count; ++k) {
                const int col = k % 3, row = k / 3;
                const int x = 20 + col * (cw + gapx);
                const int y = 202 + row * (ch + gapy);
                const int pt = def.types[k];
                const uint32_t c = type_color(pt);
                fb.fill_rect(x, y, cw, ch, gfx::blend_rgb(pal::BG, c, 28));
                fb.stroke_rect(x, y, cw, ch, c, 2);

                const char* bg = type_engine_badge(pt);
                if (bg[0]) {
                    const int bw = static_cast<int>(std::strlen(bg)) * 6 + 10;
                    fb.fill_rect(x + cw - bw - 8, y + 8, bw, 16, badge_color(pt));
                    fb.draw_text_centered(x + cw - bw - 8, y + 8, bw, 16, bg, pal::BG, 1);
                }

                fb.draw_text(x + 12, y + 18, type_short(pt), c, 2, 13);
                fb.draw_text(x + 12, y + 52, type_full(pt), pal::TEXT, 1, 36);
                fb.draw_text(x + 12, y + 72, def.desc[k], pal::MUTED, 1, 36);
            }
            return;
        }

        // 2B. Dedicated Stompbox / Amp / Cab / LiveWDF Circuit / Routing Enclosure View
        const uint32_t col = type_color(stype);
        const bool on = engine_->slots[selected_slot_].enabled.load(std::memory_order_relaxed);
        const bool in_par = slot_in_parallel_zone(selected_slot_);
        const int lane = engine_->slots[selected_slot_].lane.load(std::memory_order_relaxed);

        fb.fill_rect(12, 124, 776, 304, gfx::blend_rgb(pal::PANEL, col, 18));
        fb.stroke_rect(12, 124, 776, 304, on ? col : pal::BORDER, 2);

        // Header: Slot # + Category + Engine Badge ([WDF]/[NAM]/[IR]) + Action Buttons
        char title[64];
        std::snprintf(title, sizeof(title), "S%d %s", selected_slot_ + 1, type_full(stype));
        fb.draw_text(22, 142, title, col, 1, 26);
        const char* badge = type_engine_badge(stype);
        if (badge[0]) {
            const int bx = 22 + static_cast<int>(std::min<size_t>(26, std::strlen(title))) * 6 + 8;
            const int bw = static_cast<int>(std::strlen(badge)) * 6 + 10;
            fb.fill_rect(bx, 138, bw, 16, badge_color(stype));
            fb.draw_text_centered(bx, 138, bw, 16, badge, pal::BG, 1);
        }

        auto draw_hdr_btn = [&](int x, int w, const char* lbl, uint32_t bc, bool fill_solid = false, bool enabled_btn = true) {
            fb.fill_rect(x, 134, w, 30, fill_solid ? bc : pal::BG);
            fb.stroke_rect(x, 134, w, 30, enabled_btn ? bc : pal::BORDER);
            fb.draw_text_centered(x, 134, w, 30, lbl, fill_solid ? pal::BG : (enabled_btn ? bc : pal::MUTED), 1);
        };
        if (stype == SLOT_CIRCUIT) {
            draw_hdr_btn(180, 56, "BROWSE", pal::AMBER,   circuit_submode_ == CIRCUIT_BROWSE, true);
            draw_hdr_btn(240, 58, "SCHEM",  pal::CYAN,    circuit_submode_ == CIRCUIT_SCHEMATIC, true);
            draw_hdr_btn(302, 60, "SCOPE",  pal::MAGENTA, circuit_submode_ == CIRCUIT_SCOPE, true);
        }
        if (in_par) {
            draw_hdr_btn(368, 72, lane == 1 ? "PATH B" : "PATH A", lane == 1 ? pal::MAGENTA : pal::CYAN, true, true);
        }
        draw_hdr_btn(446, 82, "< MOVE", pal::TEXT, false, selected_slot_ > 0);
        draw_hdr_btn(534, 82, "MOVE >", pal::TEXT, false, selected_slot_ + 1 < NUM_SLOTS);
        draw_hdr_btn(622, 78, "CHANGE", pal::AMBER, false, true);
        draw_hdr_btn(706, 72, "CLEAR",  pal::RED, false, true);

        if (stype == SLOT_CIRCUIT) {
            draw_circuit_slot_body(fb, on, col);
            return;
        }

        // Left Stomp Footswitch & Glowing LED
        fb.fill_rect(24, 174, 154, 240, pal::BG);
        fb.stroke_rect(24, 174, 154, 240, on ? col : pal::BORDER, 2);
        if (on) fb.draw_glow(101, 214, 24, col, 180);
        fb.fill_circle(101, 214, 10, on ? col : gfx::rgb(46, 52, 66));
        fb.stroke_circle(101, 214, 11, pal::TEXT, 1);

        fb.fill_circle(101, 306, 40, gfx::rgb(52, 58, 72));
        fb.stroke_circle(101, 306, 40, gfx::rgb(120, 130, 152), 2);
        fb.fill_circle(101, 306, 25, gfx::rgb(86, 94, 114));
        fb.fill_circle(101, 306, 15, gfx::rgb(148, 158, 178));
        fb.draw_text_centered(24, 372, 154, 24, on ? "ACTIVE (TAP)" : "BYPASSED", on ? col : pal::MUTED, 1);

        if (stype == SLOT_CAB && engine_) {
            const int cur_mode = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            const int cur_cab  = cur_mode & 0xFF;
            const int cur_mic  = (cur_mode >> 8) & 0x07;
            const int n_cabs   = engine_->num_cabs();

            if (cab_picker_open_) {
                const int per_page = 12;
                const int max_page = std::max(0, (n_cabs - 1) / per_page);
                cab_picker_page_ = std::clamp(cab_picker_page_, 0, max_page);
                fb.fill_rect(18, 170, 764, 246, pal::PANEL);
                char hdr[96];
                std::snprintf(hdr, sizeof(hdr), "SELECT CABINET IR (%d LOADED)  -  PAGE %d/%d",
                              n_cabs, cab_picker_page_ + 1, max_page + 1);
                fb.draw_text(24, 184, hdr, pal::AMBER, 1);
                fb.fill_rect(520, 174, 72, 30, pal::BG); fb.stroke_rect(520, 174, 72, 30, pal::BORDER);
                fb.draw_text_centered(520, 174, 72, 30, "< PRV", pal::TEXT, 1);
                fb.fill_rect(600, 174, 72, 30, pal::BG); fb.stroke_rect(600, 174, 72, 30, pal::BORDER);
                fb.draw_text_centered(600, 174, 72, 30, "NXT >", pal::TEXT, 1);
                fb.fill_rect(684, 174, 92, 30, pal::BG); fb.stroke_rect(684, 174, 92, 30, pal::AMBER);
                fb.draw_text_centered(684, 174, 92, 30, "CLOSE", pal::AMBER, 1);

                const int cw = 248, ch = 46, gx = 6, gy = 5;
                for (int k = 0; k < per_page; ++k) {
                    const int idx = cab_picker_page_ * per_page + k;
                    if (idx >= n_cabs) break;
                    const int col = k % 3, row = k / 3;
                    const int rx = 22 + col * (cw + gx);
                    const int ry = 212 + row * (ch + gy);
                    const bool act = (idx == cur_cab);
                    fb.fill_rect(rx, ry, cw, ch, act ? gfx::rgb(54, 38, 16) : pal::BG);
                    fb.stroke_rect(rx, ry, cw, ch, act ? pal::AMBER : pal::BORDER, act ? 2 : 1);
                    char lb[48];
                    std::snprintf(lb, sizeof(lb), "#%02d %s", idx + 1, engine_->cab_name(idx));
                    fb.draw_text(rx + 8, ry + 16, lb, act ? pal::AMBER : pal::TEXT, 1, 38);
                }
                return;
            }

            const float cap_v  = engine_->slots[selected_slot_].p[0].load(std::memory_order_relaxed);
            const float dist_v = engine_->slots[selected_slot_].p[1].load(std::memory_order_relaxed);
            const float ang_v  = engine_->slots[selected_slot_].p[2].load(std::memory_order_relaxed);

            // 1. Interactive 2D Speaker Cone + Live Moving Virtual Microphone Graphic (x: 192..392, y: 174..358)
            fb.fill_rect(192, 174, 200, 184, pal::BG);
            fb.stroke_rect(192, 174, 200, 184, pal::AMBER);
            const int scx = 292, scy = 266;
            // Ribbed speaker basket + paper cone rings + center dust cap
            fb.fill_circle(scx, scy, 78, gfx::rgb(26, 26, 30));
            fb.stroke_circle(scx, scy, 78, gfx::rgb(82, 86, 98), 3);
            fb.stroke_circle(scx, scy, 62, gfx::rgb(48, 50, 58), 1);
            fb.stroke_circle(scx, scy, 46, gfx::rgb(48, 50, 58), 1);
            fb.fill_circle(scx, scy, 24, gfx::rgb(38, 40, 48));
            fb.stroke_circle(scx, scy, 24, gfx::rgb(96, 100, 114), 2);
            fb.draw_hline(scx - 78, scx + 78, scy, pal::AMBER, 40);
            fb.draw_vline(scx, scy - 78, scy + 78, pal::AMBER, 40);

            // Virtual Microphone position (moves right with Cap->Edge, up with Distance, tilts with Angle!)
            const int mx = scx + static_cast<int>(cap_v * 72.0f);
            const int my = 336 - static_cast<int>(dist_v * 140.0f);
            const float ang_rad = ang_v * 0.7854f; // 0..45 deg
            const int tip_x = mx - static_cast<int>(std::sin(ang_rad) * 14.0f);
            const int tip_y = my - static_cast<int>(std::cos(ang_rad) * 14.0f);
            fb.draw_glow(mx, my, 24, pal::CYAN, 140);
            fb.draw_line(mx, my, tip_x, tip_y, pal::TEXT);
            fb.fill_circle(mx, my, 8, pal::CYAN);
            fb.stroke_circle(mx, my, 10, pal::TEXT, 1);
            fb.draw_text(198, 179, "DRAG MIC ON CONE", pal::MUTED, 1);

            // 2. Cabinet IR Selector Bar (cycles all 16 real studio IRs!)
            fb.fill_rect(404, 174, 42, 34, pal::BG);
            fb.stroke_rect(404, 174, 42, 34, pal::AMBER);
            fb.draw_text_centered(404, 174, 42, 34, "<", pal::AMBER, 2);

            fb.fill_rect(450, 174, 280, 34, pal::BG);
            fb.stroke_rect(450, 174, 280, 34, pal::AMBER);
            char cab_hdr[64];
            const char* cn = engine_->cab_name(cur_cab);
            std::snprintf(cab_hdr, sizeof(cab_hdr), "%02d/%02d %s  v", cur_cab + 1, engine_->num_cabs(), cn);
            fb.draw_text_centered(450, 174, 280, 34, cab_hdr, pal::TEXT, 1);

            fb.fill_rect(734, 174, 42, 34, pal::BG);
            fb.stroke_rect(734, 174, 42, 34, pal::AMBER);
            fb.draw_text_centered(734, 174, 42, 34, ">", pal::AMBER, 2);

            // 3. 4 Compact Mic Placement Rotary Knobs + [X] / [Y] Kaoss mapping badges
            const int kw = 93;
            const int kcy = 276;
            for (int p = 0; p < 4; ++p) {
                const int cx = 404 + p * kw + kw / 2;
                AxisTarget tgt{selected_slot_, p};
                char val[24];
                format_slot_param(SLOT_CAB, p, get_target_norm(tgt), val, sizeof(val));
                fb.draw_rotary_knob(cx, kcy, 27, get_target_norm(tgt), pal::AMBER, param_label(SLOT_CAB, p), val);

                const bool is_x = (map_x_ == tgt);
                const bool is_y = (map_y_ == tgt);
                fb.fill_rect(cx - 42, kcy + 56, 40, 24, is_x ? pal::CYAN : pal::BG);
                fb.stroke_rect(cx - 42, kcy + 56, 40, 24, is_x ? pal::CYAN : pal::BORDER);
                fb.draw_text_centered(cx - 42, kcy + 56, 40, 24, "PAD X", is_x ? pal::BG : pal::MUTED, 1);

                fb.fill_rect(cx + 2, kcy + 56, 40, 24, is_y ? pal::MAGENTA : pal::BG);
                fb.stroke_rect(cx + 2, kcy + 56, 40, 24, is_y ? pal::MAGENTA : pal::BORDER);
                fb.draw_text_centered(cx + 2, kcy + 56, 40, 24, "PAD Y", is_y ? pal::BG : pal::MUTED, 1);
            }

            // 4. 6 Iconic Studio Microphone Selector Buttons at bottom
            static constexpr const char* MICS[6] = {"RAW/FLAT", "SM57", "R121 RIB", "MD421", "U87 COND", "E906"};
            for (int m = 0; m < 6; ++m) {
                const bool act = (cur_mic == m);
                fb.fill_rect(192 + m * 98, 372, 92, 38, act ? gfx::rgb(52, 36, 16) : pal::BG);
                fb.stroke_rect(192 + m * 98, 372, 92, 38, act ? pal::AMBER : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 98, 372, 92, 38, MICS[m], act ? pal::AMBER : pal::MUTED, 1);
            }
            return;
        }

        // Full-Width Touch-Drawable 10-Band RTA Graphic EQ
        if (stype == SLOT_RTA_EQ && engine_) {
            draw_rta_eq_faceplate(fb, col);
            return;
        }

        // Split-Faceplate Live Visualizers for 13 interactive visual engines
        if ((stype == SLOT_COMP || stype == SLOT_CLOUD || stype == SLOT_CHAOS ||
             stype == SLOT_MODAL || stype == SLOT_SPECTRAL || stype == SLOT_LIFE ||
             stype == SLOT_BOW || stype == SLOT_LOOPER || stype == SLOT_GRAVITY ||
             stype == SLOT_BOIDS || stype == SLOT_DESTROY || stype == SLOT_SWELL ||
             stype == SLOT_ACOUSTIC) && engine_) {
            draw_experimental_faceplate(fb, stype, col);
            return;
        }

        // 3x4 Reverb IR Grid Picker Overlay inside SLOT_REVERB
        if (stype == SLOT_REVERB && reverb_picker_open_) {
            const int total_modes = 1 + engine_->num_reverb_irs();
            const int cur_m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            const int per_page = 12;
            const int max_page = std::max(0, (total_modes - 1) / per_page);
            reverb_picker_page_ = std::clamp(reverb_picker_page_, 0, max_page);
            fb.fill_rect(18, 170, 764, 246, pal::PANEL);
            char hdr[96];
            std::snprintf(hdr, sizeof(hdr), "SELECT REVERB ENGINE / CONVOLUTION IR (%d)  -  PAGE %d/%d",
                          total_modes, reverb_picker_page_ + 1, max_page + 1);
            fb.draw_text(24, 184, hdr, pal::CYAN, 1);
            fb.fill_rect(520, 174, 72, 30, pal::BG); fb.stroke_rect(520, 174, 72, 30, pal::BORDER);
            fb.draw_text_centered(520, 174, 72, 30, "< PRV", pal::TEXT, 1);
            fb.fill_rect(600, 174, 72, 30, pal::BG); fb.stroke_rect(600, 174, 72, 30, pal::BORDER);
            fb.draw_text_centered(600, 174, 72, 30, "NXT >", pal::TEXT, 1);
            fb.fill_rect(684, 174, 92, 30, pal::BG); fb.stroke_rect(684, 174, 92, 30, pal::CYAN);
            fb.draw_text_centered(684, 174, 92, 30, "CLOSE", pal::CYAN, 1);

            const int cw = 248, ch = 46, gx = 6, gy = 5;
            for (int k = 0; k < per_page; ++k) {
                const int m = reverb_picker_page_ * per_page + k;
                if (m >= total_modes) break;
                const int col = k % 3, row = k / 3;
                const int rx = 22 + col * (cw + gx);
                const int ry = 212 + row * (ch + gy);
                const bool act = (m == cur_m);
                const uint32_t bc = (m == 0) ? pal::BLUE : pal::CYAN;
                fb.fill_rect(rx, ry, cw, ch, act ? gfx::rgb(16, 44, 56) : pal::BG);
                fb.stroke_rect(rx, ry, cw, ch, act ? bc : pal::BORDER, act ? 2 : 1);
                char lb[56];
                if (m == 0) std::snprintf(lb, sizeof(lb), "[ALGO] STUDIO FDN PLATE");
                else        std::snprintf(lb, sizeof(lb), "[IR %02d] %s", m, engine_->reverb_ir_name(m - 1));
                fb.draw_text(rx + 8, ry + 16, lb, act ? bc : pal::TEXT, 1, 38);
            }
            return;
        }

        // Boutique Rotary Knobs + one-tap [PAD X] / [PAD Y] mappers
        const int nk = type_num_params(stype);
        const int area_x = 198, area_w = 578;
        const int slot_w = (nk > 0) ? (area_w / nk) : area_w;
        const int knob_cy = 248;

        for (int p = 0; p < nk; ++p) {
            const int cx = area_x + p * slot_w + slot_w / 2;
            AxisTarget tgt = (stype == SLOT_AMP && p >= 2) ? AxisTarget{-1, p - 2}
                                                           : AxisTarget{selected_slot_, p};
            char val[24];
            format_slot_param(stype, p, get_target_norm(tgt), val, sizeof(val));
            const char* lbl = param_label(stype, p);
            if (stype == SLOT_REVERB && p == 3 &&
                engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed) >= 1) {
                lbl = "PRE-DLY";
            }
            fb.draw_rotary_knob(cx, knob_cy, 36, get_target_norm(tgt), col, lbl, val);

            const bool is_x = (map_x_ == tgt);
            const bool is_y = (map_y_ == tgt);
            fb.fill_rect(cx - 50, knob_cy + 74, 46, 28, is_x ? pal::CYAN : pal::BG);
            fb.stroke_rect(cx - 50, knob_cy + 74, 46, 28, is_x ? pal::CYAN : pal::BORDER);
            fb.draw_text_centered(cx - 50, knob_cy + 74, 46, 28, "PAD X", is_x ? pal::BG : pal::MUTED, 1);

            fb.fill_rect(cx + 4, knob_cy + 74, 46, 28, is_y ? pal::MAGENTA : pal::BG);
            fb.stroke_rect(cx + 4, knob_cy + 74, 46, 28, is_y ? pal::MAGENTA : pal::BORDER);
            fb.draw_text_centered(cx + 4, knob_cy + 74, 46, 28, "PAD Y", is_y ? pal::BG : pal::MUTED, 1);
        }

        // Bottom enclosure mode strip
        if (stype == SLOT_DRIVE) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* MLABS[7] = {"TS-9", "TS-808", "SD-1", "1N34A GE", "RED LED", "KLON '94", "RAT '79"};
            for (int i = 0; i < 7; ++i) {
                const bool act = (m == i);
                fb.fill_rect(198 + i * 82, 372, 78, 38, act ? gfx::rgb(18, 52, 34) : pal::BG);
                fb.stroke_rect(198 + i * 82, 372, 78, 38, act ? pal::GREEN : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(198 + i * 82, 372, 78, 38, MLABS[i], act ? pal::GREEN : pal::MUTED, 1);
            }
        } else if (stype == SLOT_FUZZ) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* FLABS[4] = {"FUZZ FACE", "OP-AMP '78", "MUFF BYPASS", "RAM'S HEAD"};
            for (int i = 0; i < 4; ++i) {
                const bool act = (m == i);
                fb.fill_rect(200 + i * 144, 372, 138, 38, act ? gfx::rgb(54, 18, 46) : pal::BG);
                fb.stroke_rect(200 + i * 144, 372, 138, 38, act ? pal::MAGENTA : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(200 + i * 144, 372, 138, 38, FLABS[i], act ? pal::MAGENTA : pal::MUTED, 1);
            }
        } else if (stype == SLOT_SPLIT) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* MLABS[2] = {"FULL PARALLEL (A=IN, B=IN)", "CROSSOVER (A=HIGHS, B=LOWS)"};
            for (int i = 0; i < 2; ++i) {
                const bool act = (m == i);
                fb.fill_rect(214 + i * 280, 372, 266, 38, act ? gfx::rgb(52, 20, 48) : pal::BG);
                fb.stroke_rect(214 + i * 280, 372, 266, 38, act ? pal::MAGENTA : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(214 + i * 280, 372, 266, 38, MLABS[i], act ? pal::MAGENTA : pal::MUTED, 1);
            }
        } else if (stype == SLOT_SUM) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* MLABS[2] = {"PHASE: NORMAL (A + B)", "PHASE: INVERT B (A - B)"};
            for (int i = 0; i < 2; ++i) {
                const bool act = (m == i);
                fb.fill_rect(214 + i * 280, 372, 266, 38, act ? gfx::rgb(52, 20, 48) : pal::BG);
                fb.stroke_rect(214 + i * 280, 372, 266, 38, act ? pal::MAGENTA : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(214 + i * 280, 372, 266, 38, MLABS[i], act ? pal::MAGENTA : pal::MUTED, 1);
            }
        } else if (stype == SLOT_WHAMMY) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* WL[7] = {"+2 OCT", "+1 OCT", "+5TH", "DETUNE", "-1 OCT", "DIVE -2", "+/-1 OCT"};
            for (int i = 0; i < 7; ++i) {
                const bool act = (m == i);
                fb.fill_rect(198 + i * 82, 372, 78, 38, act ? gfx::rgb(58, 18, 22) : pal::BG);
                fb.stroke_rect(198 + i * 82, 372, 78, 38, act ? pal::RED : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(198 + i * 82, 372, 78, 38, WL[i], act ? pal::RED : pal::MUTED, 1);
            }
        } else if (stype == SLOT_HARMONY) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* HL[4] = {"MAJOR", "NAT MINOR", "DORIAN", "HARM MINOR"};
            for (int i = 0; i < 4; ++i) {
                const bool act = (m == i);
                fb.fill_rect(204 + i * 142, 372, 134, 38, act ? gfx::rgb(16, 48, 48) : pal::BG);
                fb.stroke_rect(204 + i * 142, 372, 134, 38, act ? pal::TEAL : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(204 + i * 142, 372, 134, 38, HL[i], act ? pal::TEAL : pal::MUTED, 1);
            }
        } else if (stype == SLOT_SHIMMER) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* SHL[5] = {"+1 OCT", "+5TH", "OCT + 5TH", "SUB -1 OCT", "BLACKHOLE"};
            for (int i = 0; i < 5; ++i) {
                const bool act = (m == i);
                fb.fill_rect(204 + i * 114, 372, 108, 38, act ? gfx::rgb(14, 46, 58) : pal::BG);
                fb.stroke_rect(204 + i * 114, 372, 108, 38, act ? pal::CYAN : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(204 + i * 114, 372, 108, 38, SHL[i], act ? pal::CYAN : pal::MUTED, 1);
            }
        } else if (stype == SLOT_SYNTH) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* SL[5] = {"SUPER SAW", "MOOG SUB", "ACID 303", "SYNC LEAD", "ORGAN PAD"};
            for (int i = 0; i < 5; ++i) {
                const bool act = (m == i);
                fb.fill_rect(204 + i * 114, 372, 108, 38, act ? gfx::rgb(38, 22, 62) : pal::BG);
                fb.stroke_rect(204 + i * 114, 372, 108, 38, act ? pal::VIOLET : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(204 + i * 114, 372, 108, 38, SL[i], act ? pal::VIOLET : pal::MUTED, 1);
            }
        } else if (stype == SLOT_DELAY) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* DL[6] = {"FREE ms", "1/4", ".1/8 DOT", "1/8", "1/8 TRIP", "1/16"};
            for (int i = 0; i < 6; ++i) {
                const bool act = (m == i);
                fb.fill_rect(198 + i * 80, 372, 74, 38, act ? gfx::rgb(36, 22, 62) : pal::BG);
                fb.stroke_rect(198 + i * 80, 372, 74, 38, act ? pal::VIOLET : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(198 + i * 80, 372, 74, 38, DL[i], act ? pal::VIOLET : pal::MUTED, 1);
            }
            char tb[24];
            std::snprintf(tb, sizeof(tb), "TAP %.0f", tap_bpm_);
            fb.fill_rect(678, 372, 98, 38, gfx::rgb(16, 40, 52));
            fb.stroke_rect(678, 372, 98, 38, pal::CYAN, 2);
            fb.draw_text_centered(678, 372, 98, 38, tb, pal::CYAN, 1);
        } else if (stype == SLOT_TREM) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* TL[5] = {"FREE Hz", "1/4", "1/8", "1/8 TRIP", "1/16"};
            for (int i = 0; i < 5; ++i) {
                const bool act = (m == i);
                fb.fill_rect(198 + i * 94, 372, 88, 38, act ? gfx::rgb(52, 36, 16) : pal::BG);
                fb.stroke_rect(198 + i * 94, 372, 88, 38, act ? pal::AMBER : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(198 + i * 94, 372, 88, 38, TL[i], act ? pal::AMBER : pal::MUTED, 1);
            }
            char tb[24];
            std::snprintf(tb, sizeof(tb), "TAP %.0f", tap_bpm_);
            fb.fill_rect(668, 372, 108, 38, gfx::rgb(16, 40, 52));
            fb.stroke_rect(668, 372, 108, 38, pal::CYAN, 2);
            fb.draw_text_centered(668, 372, 108, 38, tb, pal::CYAN, 1);
        } else if (stype == SLOT_CHORUS) {
            const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            static constexpr const char* CL[4] = {"FREE Hz", "1/2 SYNC", "1/4 SYNC", "1/8 SYNC"};
            for (int i = 0; i < 4; ++i) {
                const bool act = (m == i);
                fb.fill_rect(198 + i * 116, 372, 110, 38, act ? gfx::rgb(14, 48, 46) : pal::BG);
                fb.stroke_rect(198 + i * 116, 372, 110, 38, act ? pal::TEAL : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(198 + i * 116, 372, 110, 38, CL[i], act ? pal::TEAL : pal::MUTED, 1);
            }
            char tb[24];
            std::snprintf(tb, sizeof(tb), "TAP %.0f", tap_bpm_);
            fb.fill_rect(662, 372, 114, 38, gfx::rgb(16, 40, 52));
            fb.stroke_rect(662, 372, 114, 38, pal::CYAN, 2);
            fb.draw_text_centered(662, 372, 114, 38, tb, pal::CYAN, 1);
        } else if (stype == SLOT_REVERB) {
            const int rm = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
            const int n_irs = engine_->num_reverb_irs();
            const bool is_ir = (rm >= 1 && rm <= n_irs);
            const uint32_t rc = is_ir ? pal::CYAN : pal::BLUE;
            fb.fill_rect(204, 372, 52, 38, pal::BG);
            fb.stroke_rect(204, 372, 52, 38, rc);
            fb.draw_text_centered(204, 372, 52, 38, "<", rc, 2);

            fb.fill_rect(264, 372, 452, 38, is_ir ? gfx::rgb(14, 38, 48) : pal::BG);
            fb.stroke_rect(264, 372, 452, 38, rc, is_ir ? 2 : 1);
            char rbuf[72];
            if (is_ir) {
                std::snprintf(rbuf, sizeof(rbuf), "IR [%02d/%02d]: %s   v", rm, n_irs, engine_->reverb_ir_name(rm - 1));
            } else {
                std::snprintf(rbuf, sizeof(rbuf), "ALGO: STUDIO PLATE  (TAP TO PICK %d IRs  v)", n_irs);
            }
            fb.draw_text_centered(264, 372, 452, 38, rbuf, is_ir ? pal::CYAN : pal::TEXT, 1);

            fb.fill_rect(724, 372, 52, 38, pal::BG);
            fb.stroke_rect(724, 372, 52, 38, rc);
            fb.draw_text_centered(724, 372, 52, 38, ">", rc, 2);
        } else if (stype == SLOT_AMP) {
            fb.fill_rect(204, 372, 224, 38, pal::BG);
            fb.stroke_rect(204, 372, 224, 38, pal::CYAN);
            char abuf[48];
            if (!morph_mode_active_ && bundle_ && selected_preset_ >= 0 &&
                selected_preset_ < static_cast<int>(bundle_->presets.size())) {
                std::snprintf(abuf, sizeof(abuf), "%s", bundle_->presets[selected_preset_].name);
            } else {
                std::snprintf(abuf, sizeof(abuf), "UMAP GALAXY (%zu AMPS)", bundle_ ? bundle_->presets.size() : 0);
            }
            fb.draw_text_centered(204, 372, 224, 38, abuf, pal::CYAN, 1);

            const bool is_ref = (engine_->amp_ab_mode.load(std::memory_order_relaxed) == 1);
            const bool has_ref = engine_->has_ref_preset(selected_preset_);
            const uint32_t abc = has_ref ? (is_ref ? pal::AMBER : pal::GREEN) : pal::BORDER;
            fb.fill_rect(436, 372, 166, 38, is_ref ? pal::AMBER : pal::BG);
            fb.stroke_rect(436, 372, 166, 38, abc, is_ref ? 2 : 1);
            fb.draw_text_centered(436, 372, 166, 38,
                                  is_ref ? "A/B: ORIG A2 NAM" : (has_ref ? "A/B: UNIVERSAL" : "NO REF BANK"),
                                  is_ref ? pal::BG : abc, 1);

            fb.fill_rect(610, 372, 166, 38, pal::BG);
            fb.stroke_rect(610, 372, 166, 38, pal::AMBER);
            fb.draw_text_centered(610, 372, 166, 38, "4-WAY MORPH PAD", pal::AMBER, 1);
        } else {
            fb.draw_text(204, 386, "DRAG KNOBS UP/DOWN  |  DOUBLE-TAP KNOB TO RESET  |  [PAD X]/[PAD Y] TO MAP",
                         pal::MUTED, 1);
        }
    }

    void draw_rta_eq_faceplate(gfx::Framebuffer& fb, uint32_t col) {
        const auto& eq = engine_->slot_rta_eq(selected_slot_);
        const int ex = 192, ey = 174, ew = 476, eh = 184;
        const int mid_y = ey + eh / 2;
        fb.fill_rect(ex, ey, ew, eh, pal::BG);
        fb.stroke_rect(ex, ey, ew, eh, col, 2);
        fb.draw_hline(ex + 6, ex + ew - 6, mid_y, pal::BORDER);
        fb.draw_hline(ex + 6, ex + ew - 6, mid_y - 37, gfx::rgb(30, 36, 48));
        fb.draw_hline(ex + 6, ex + ew - 6, mid_y + 37, gfx::rgb(30, 36, 48));

        // 1. Live 32-Band FFT RTA Spectrum behind the EQ curve!
        for (int b = 0; b < RtaGraphicEqPedal::VIZ_BINS; ++b) {
            const int bx = ex + 8 + b * 14;
            const int bh = std::max(2, static_cast<int>(std::clamp(eq.viz_rta[b], 0.0f, 1.0f) * 146.0f));
            fb.fill_rect(bx, ey + eh - 16 - bh, 11, bh, gfx::rgb(22, 48, 66));
        }

        // 2. Touch-Drawable 10-Band ISO EQ Curve & Glowing Nodes!
        static constexpr const char* BLAB[10] = {"63","125","250","500","1k","2k","4k","8k","12k","16k"};
        int px = -1, py = -1;
        for (int i = 0; i < RtaGraphicEqPedal::NBANDS; ++i) {
            const float db = eq.band_db[i].load(std::memory_order_relaxed);
            const int nx = ex + 24 + i * 47;
            const int ny = mid_y - static_cast<int>((db / 12.0f) * 74.0f);
            if (px >= 0) fb.draw_line(px, py, nx, ny, pal::CYAN);
            fb.draw_vline(nx, mid_y, ny, gfx::blend_rgb(pal::BG, pal::CYAN, 110));
            fb.draw_glow(nx, ny, 10, pal::CYAN, 140);
            fb.fill_circle(nx, ny, 4, std::fabs(db) > 0.3f ? pal::AMBER : pal::TEXT);
            fb.draw_text(nx - 9, ey + eh - 12, BLAB[i], pal::MUTED, 1);
            px = nx; py = ny;
        }
        fb.draw_text(ex + 8, ey + 5, "DRAW 10-BAND EQ CURVE OVER LIVE 32-BAND FFT RTA (+/-12 dB)", pal::CYAN, 1);

        // 3. Output Trim Knob on the right
        AxisTarget tgt{selected_slot_, 0};
        char val[24];
        format_slot_param(SLOT_RTA_EQ, 0, get_target_norm(tgt), val, sizeof(val));
        fb.draw_rotary_knob(726, 256, 30, get_target_norm(tgt), col, "OUTPUT", val);
        const bool is_x = (map_x_ == tgt), is_y = (map_y_ == tgt);
        fb.fill_rect(684, 312, 40, 24, is_x ? pal::CYAN : pal::BG);
        fb.stroke_rect(684, 312, 40, 24, is_x ? pal::CYAN : pal::BORDER);
        fb.draw_text_centered(684, 312, 40, 24, "PAD X", is_x ? pal::BG : pal::MUTED, 1);
        fb.fill_rect(728, 312, 40, 24, is_y ? pal::MAGENTA : pal::BG);
        fb.stroke_rect(728, 312, 40, 24, is_y ? pal::MAGENTA : pal::BORDER);
        fb.draw_text_centered(728, 312, 40, 24, "PAD Y", is_y ? pal::BG : pal::MUTED, 1);

        // 4. 4 Studio Curve Presets at bottom
        const int m = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
        static constexpr const char* PL[4] = {"RESET FLAT", "METAL SCOOP", "SOLO MID BOOST", "STUDIO AIR & TIGHT"};
        for (int i = 0; i < 4; ++i) {
            const bool act = (m == i);
            fb.fill_rect(192 + i * 147, 372, 141, 38, act ? gfx::rgb(14, 46, 58) : pal::BG);
            fb.stroke_rect(192 + i * 147, 372, 141, 38, act ? pal::CYAN : pal::BORDER, act ? 2 : 1);
            fb.draw_text_centered(192 + i * 147, 372, 141, 38, PL[i], act ? pal::CYAN : pal::MUTED, 1);
        }
    }

    void draw_experimental_faceplate(gfx::Framebuffer& fb, int stype, uint32_t col) {
        const int mode = engine_->slots[selected_slot_].mode.load(std::memory_order_relaxed);
        const int vx = 192, vy = 174, vw = 200, vh = 184;
        fb.fill_rect(vx, vy, vw, vh, pal::BG);
        fb.stroke_rect(vx, vy, vw, vh, col, 2);

        char eq_banner[80] = "";

        if (stype == SLOT_CHAOS) {
            const auto& pv = engine_->slot_chaos_viz(selected_slot_);
            const int cx = vx + vw / 2, cy = vy + vh / 2 + 4;
            if (mode == 3) {
                // Kuramoto 8-Voice Unit-Circle Synchronization Visualizer!
                const int rad = 64;
                fb.draw_hline(cx - rad - 10, cx + rad + 10, cy, pal::BORDER, 90);
                fb.draw_vline(cx, cy - rad - 10, cy + rad + 10, pal::BORDER, 90);
                fb.stroke_circle(cx, cy, rad, gfx::rgb(64, 72, 96), 1);
                // Mean-field Order Parameter Vector R * exp(i * psi)
                const int rx = cx + static_cast<int>(std::cos(pv.k_order_psi) * pv.k_order_r * rad);
                const int ry = cy - static_cast<int>(std::sin(pv.k_order_psi) * pv.k_order_r * rad);
                const uint32_t rc = (pv.k_order_r > 0.75f) ? pal::GREEN : pal::CYAN;
                fb.draw_line(cx, cy, rx, ry, rc);
                fb.draw_glow(rx, ry, 18, rc, 150);
                fb.fill_circle(rx, ry, 4, pal::TEXT);
                for (int i = 0; i < 8; ++i) {
                    const int ox = cx + static_cast<int>(std::cos(pv.k_theta[i]) * rad);
                    const int oy = cy - static_cast<int>(std::sin(pv.k_theta[i]) * rad);
                    fb.draw_glow(ox, oy, 10, pal::MAGENTA, 120);
                    fb.fill_circle(ox, oy, 4, pal::MAGENTA);
                }
                char sl[32];
                std::snprintf(sl, sizeof(sl), "KURAMOTO SYNC R=%.0f%%", pv.k_order_r * 100.0f);
                fb.draw_text(vx + 6, vy + 5, sl, rc, 1);
                std::snprintf(eq_banner, sizeof(eq_banner), "dth/dt = w_i + (K/8) sum sin(th_j-th_i)");
            } else {
                // Live 128-point Glowing Phase-Space Attractor Portrait!
                fb.draw_hline(vx + 8, vx + vw - 8, cy, pal::BORDER, 80);
                fb.draw_vline(cx, vy + 18, vy + vh - 8, pal::BORDER, 80);
                const int head = pv.head.load(std::memory_order_acquire);
                const int npts = ChaosPhysicsPedal::TRAIL_CAP;
                int prev_x = -1, prev_y = -1;
                for (int k = 0; k < npts; ++k) {
                    const int idx = (head + 1 + k) & (npts - 1);
                    const int px = cx + static_cast<int>(std::clamp(pv.px[idx], -1.0f, 1.0f) * 86.0f);
                    const int py = cy - static_cast<int>(std::clamp(pv.py[idx], -1.0f, 1.0f) * 74.0f);
                    const float frac = static_cast<float>(k) / static_cast<float>(npts - 1);
                    const uint32_t tc = gfx::lerp_rgb(gfx::rgb(28, 22, 54), (mode == 1 ? pal::CYAN : (mode == 2 ? pal::AMBER : pal::MAGENTA)), frac);
                    if (prev_x >= 0 && std::abs(px - prev_x) < 90 && std::abs(py - prev_y) < 90) {
                        fb.draw_line(prev_x, prev_y, px, py, tc);
                    }
                    prev_x = px; prev_y = py;
                }
                if (prev_x >= 0) {
                    fb.draw_glow(prev_x, prev_y, 18, col, 180);
                    fb.fill_circle(prev_x, prev_y, 4, pal::TEXT);
                }
                if (mode == 0) {
                    fb.draw_text(vx + 6, vy + 5, "PHASE SPACE (x, dx/dt)", pal::MAGENTA, 1);
                    std::snprintf(eq_banner, sizeof(eq_banner), "DUFFING: x'' + dx' - ax + bx^3 = g*u(t)");
                } else if (mode == 1) {
                    fb.draw_text(vx + 6, vy + 5, "LORENZ BUTTERFLY (x, z)", pal::CYAN, 1);
                    std::snprintf(eq_banner, sizeof(eq_banner), "LORENZ 3D: s=10, r=24..46, b=8/3 [RK4]");
                } else {
                    fb.draw_text(vx + 6, vy + 5, "LIMIT CYCLE (x, dx/dt)", pal::AMBER, 1);
                    std::snprintf(eq_banner, sizeof(eq_banner), "VAN DER POL: x'' - u(1-x^2)x' + w0^2 x");
                }
            }
            fb.draw_text(vx + 6, vy + vh - 12, "DRAG: CHAOS x RATE", pal::MUTED, 1);
        } else if (stype == SLOT_MODAL) {
            const float* e = engine_->slot_modal_energy(selected_slot_);
            const float pos = engine_->slots[selected_slot_].p[1].load(std::memory_order_relaxed);
            fb.draw_text(vx + 6, vy + 5, "16-MODE EIGEN SPECTRUM", pal::AMBER, 1);
            for (int i = 0; i < ModalResonatorPedal::NMODES; ++i) {
                const int bx = vx + 10 + i * 11;
                const float lv = std::clamp(std::sqrt(e[i] * 2.2f), 0.0f, 1.0f);
                const int bh = std::max(3, static_cast<int>(lv * 130.0f));
                const uint32_t bc = gfx::lerp_rgb(pal::AMBER, pal::RED, static_cast<float>(i) / 15.0f);
                fb.fill_rect(bx, vy + 158 - bh, 8, bh, bc);
            }
            // Virtual Strike / Pickup Position crosshair
            const int sx = vx + 10 + static_cast<int>(pos * 176.0f);
            fb.draw_vline(sx, vy + 22, vy + 162, pal::CYAN);
            fb.fill_circle(sx, vy + 26, 4, pal::CYAN);
            fb.draw_text(vx + 6, vy + vh - 12, "DRAG: STRIKE POS x DECAY", pal::MUTED, 1);
            static constexpr const char* MEQ[5] = {
                "PDE: 16-MODE CHLADNI STEEL PLATE",
                "PDE: TIBETAN SINGING BOWL MODES",
                "PDE: CRYSTAL GLASS HARP HARMONICS",
                "PDE: YIN SYMPATHETIC SITAR STRINGS",
                "PDE: ACOUSTIC CELLO BODY MODES"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", MEQ[std::clamp(mode, 0, 4)]);
        } else if (stype == SLOT_CLOUD) {
            const auto& cv = engine_->slot_cloud_viz(selected_slot_);
            const bool frozen = ((mode >> 8) & 1) != 0;
            const int cx = vx + vw / 2, cy = vy + vh / 2 + 4;
            const int rad = 64;
            fb.stroke_circle(cx, cy, rad, frozen ? pal::CYAN : gfx::rgb(58, 72, 90), frozen ? 2 : 1);
            fb.stroke_circle(cx, cy, rad - 14, gfx::rgb(34, 42, 56), 1);
            // Live write head dot
            const float wa = cv.write_norm * 6.2831853f - 1.570796f;
            const int wx = cx + static_cast<int>(std::cos(wa) * (rad + 6));
            const int wy = cy + static_cast<int>(std::sin(wa) * (rad + 6));
            fb.fill_circle(wx, wy, 4, frozen ? pal::RED : pal::GREEN);
            // 8 glowing micro-grain playheads!
            for (int i = 0; i < GranularCloudPedal::NUM_GRAINS; ++i) {
                if (cv.grain_env[i] < 0.03f) continue;
                const float ga = cv.grain_pos[i] * 6.2831853f - 1.570796f;
                const int gx = cx + static_cast<int>(std::cos(ga) * (rad - 6));
                const int gy = cy + static_cast<int>(std::sin(ga) * (rad - 6));
                const uint32_t gc = (cv.grain_pitch[i] < 0.0f) ? pal::MAGENTA : (cv.grain_pitch[i] > 1.2f ? pal::AMBER : pal::TEAL);
                fb.draw_glow(gx, gy, static_cast<int>(8 + cv.grain_env[i] * 14), gc, 150);
                fb.fill_circle(gx, gy, 3, pal::TEXT);
            }
            fb.draw_text(vx + 6, vy + 5, frozen ? "CHORD FROZEN! (TAP)" : "2.7s GRANULAR RING", frozen ? pal::CYAN : pal::TEAL, 1);
            fb.draw_text_centered(vx, cy - 8, vw, 16, frozen ? "FROZEN" : "LIVE REC", frozen ? pal::CYAN : pal::MUTED, 1);
            fb.draw_text(vx + 6, vy + vh - 12, "TAP RING TO FREEZE CHORD", pal::MUTED, 1);
            std::snprintf(eq_banner, sizeof(eq_banner), "8-GRAIN MICRO-LOOPER  |  %s", frozen ? "BUFFER FROZEN" : "CAPTURING LIVE");
        } else if (stype == SLOT_SPECTRAL) {
            const float* sb = engine_->slot_spectral_bands(selected_slot_);
            const float mv = engine_->slots[selected_slot_].p[0].load(std::memory_order_relaxed);
            fb.draw_text(vx + 6, vy + 5, mode == 0 ? "VOWEL FORMANT RESPONSE" : "512-PT STFT SPECTRUM", pal::VIOLET, 1);
            for (int b = 0; b < SpectralFormantPedal::VIZ_BANDS; ++b) {
                const int bx = vx + 6 + b * 6;
                const int bh = std::max(2, static_cast<int>(std::clamp(sb[b], 0.0f, 1.0f) * 130.0f));
                const uint32_t bc = gfx::lerp_rgb(pal::CYAN, pal::MAGENTA, static_cast<float>(b) / 31.0f);
                fb.fill_rect(bx, vy + 158 - bh, 4, bh, bc);
            }
            if (mode == 0) {
                const int mx = vx + 12 + static_cast<int>(mv * 176.0f);
                fb.draw_vline(mx, vy + 22, vy + 160, pal::AMBER);
                fb.draw_text(vx + 8, vy + vh - 12, "OO    OH    AH    EH    EE", pal::AMBER, 1);
            } else {
                fb.draw_text(vx + 6, vy + vh - 12, "DRAG: MORPH x RESO", pal::MUTED, 1);
            }
            static constexpr const char* SEQ[5] = {
                "3-FORMANT VOCAL TRACT MORPH (ZERO LAT)",
                "STFT 512: MAGNITUDE BLUR + PHASE SMEAR",
                "STFT 512: TOP-K CRYSTAL HARMONIC GATE",
                "STFT 512: ZERO-PHASE ROBOT VOCODER",
                "STFT 512: INFINITE SPECTRAL FREEZE"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", SEQ[std::clamp(mode, 0, 4)]);
        } else if (stype == SLOT_LIFE) {
            // Live 24x24 2D Reaction-Diffusion / Game of Life / Wave Tank Interactive Heatmap!
            const auto& grid = engine_->slot_life_grid(selected_slot_);
            const int cell_w = 8, cell_h = 6;
            const int gx0 = vx + 4, gy0 = vy + 18;
            for (int r = 0; r < CellularLifePedal::GRID; ++r) {
                for (int c = 0; c < CellularLifePedal::GRID; ++c) {
                    const float v = std::clamp(grid[r][c], 0.0f, 1.0f);
                    if (v > 0.02f) {
                        uint32_t cc;
                        if (mode == 0)      cc = gfx::lerp_rgb(gfx::rgb(14, 28, 48), pal::GREEN, v);
                        else if (mode == 1) cc = gfx::lerp_rgb(gfx::rgb(20, 38, 56), pal::CYAN, v);
                        else                cc = gfx::lerp_rgb(gfx::rgb(24, 18, 56), pal::MAGENTA, v);
                        fb.fill_rect(gx0 + c * cell_w, gy0 + r * cell_h, cell_w - 1, cell_h - 1, cc);
                    }
                }
            }
            fb.draw_text(vx + 6, vy + 5,
                         mode == 0 ? "GRAY-SCOTT 2D PDE" : (mode == 1 ? "CONWAY LIFE 24x24" : "2D WAVE TANK PDE"),
                         pal::GREEN, 1);
            fb.draw_text(vx + 6, vy + vh - 12, "DRAW WITH FINGER TO SEED!", pal::AMBER, 1);
            static constexpr const char* LEQ[3] = {
                "du/dt=Du*L(u)-uv^2+F(1-u) [8-BAND PAN]",
                "CONWAY 2D CELLULAR SPECTRAL SEQUENCER",
                "d2u/dt2 = c^2 * L(u) - g*du/dt [2D FDTD]"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", LEQ[std::clamp(mode, 0, 2)]);
        } else if (stype == SLOT_BOW) {
            // Live Helmholtz String Displacement Waveform + Stick-Slip Rosin Friction Bar!
            const float* w = engine_->slot_bow_wave(selected_slot_);
            const float stick = std::clamp(engine_->slot_bow_stick(selected_slot_), 0.0f, 1.0f);
            const float fhz = engine_->slot_bow_freq(selected_slot_);
            char bhdr[36];
            std::snprintf(bhdr, sizeof(bhdr), "WAVEGUIDE %.1f Hz", fhz);
            fb.draw_text(vx + 6, vy + 5, bhdr, pal::AMBER, 1);
            const int mid_y = vy + 86;
            fb.draw_hline(vx + 8, vx + vw - 8, mid_y, pal::BORDER, 90);
            int px = -1, py = -1;
            for (int i = 0; i < BowedStringPedal::VIZ_N; ++i) {
                const int x = vx + 8 + (i * (vw - 16)) / (BowedStringPedal::VIZ_N - 1);
                const int y = mid_y - static_cast<int>(std::clamp(w[i], -1.0f, 1.0f) * 52.0f);
                if (px >= 0) fb.draw_line(px, py, x, y, pal::AMBER);
                px = x; py = y;
            }
            // Stick-slip rosin coupling bar
            fb.draw_text(vx + 8, vy + 144, "ROSIN STICK-SLIP", pal::MUTED, 1);
            fb.fill_rect(vx + 8, vy + 156, vw - 16, 10, pal::PANEL);
            fb.fill_rect(vx + 8, vy + 156, static_cast<int>((vw - 16) * stick), 10,
                         gfx::lerp_rgb(pal::CYAN, pal::AMBER, stick));
            fb.draw_text(vx + 6, vy + vh - 12, "DRAG: PRESSURE x VELOCITY", pal::MUTED, 1);
            static constexpr const char* BEQ[4] = {
                "HELMHOLTZ VIOLIN BOW + ROSIN FRICTION",
                "HELMHOLTZ CELLO BOW + WOODY BODY",
                "INFINITE MAGNETIC EBOW SUSTAIN",
                "HURDY-GURDY WHEEL + FIFTH DRONE"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", BEQ[std::clamp(mode, 0, 3)]);
        } else if (stype == SLOT_LOOPER && engine_->looper) {
            // Live 20-Second Circular Tape Waveform Ring!
            const auto& lp = *engine_->looper;
            const int st = lp.state.load(std::memory_order_relaxed);
            const float pn = lp.play_norm.load(std::memory_order_relaxed);
            const float lsec = lp.loop_sec.load(std::memory_order_relaxed);
            const int cx = vx + vw / 2, cy = vy + vh / 2 + 4;
            const int rad = 60;
            const uint32_t sc = (st == TapLooperPedal::ST_RECORD) ? pal::RED
                              : (st == TapLooperPedal::ST_OVERDUB ? pal::AMBER
                              : (st == TapLooperPedal::ST_PLAY ? pal::GREEN : pal::MUTED));
            fb.stroke_circle(cx, cy, rad, sc, 2);
            // 64 radial waveform bars around the ring!
            for (int b = 0; b < TapLooperPedal::VIZ_BINS; ++b) {
                const float pk = std::clamp(lp.viz_peaks[b] * 2.0f, 0.0f, 1.0f);
                if (pk < 0.02f) continue;
                const float a = (static_cast<float>(b) / static_cast<float>(TapLooperPedal::VIZ_BINS)) * 6.2831853f - 1.570796f;
                const int r0 = rad - static_cast<int>(pk * 16.0f);
                const int r1 = rad + static_cast<int>(pk * 12.0f);
                fb.draw_line(cx + static_cast<int>(std::cos(a) * r0), cy + static_cast<int>(std::sin(a) * r0),
                             cx + static_cast<int>(std::cos(a) * r1), cy + static_cast<int>(std::sin(a) * r1), sc);
            }
            // Moving playhead cursor
            if (st == TapLooperPedal::ST_PLAY || st == TapLooperPedal::ST_OVERDUB || st == TapLooperPedal::ST_RECORD) {
                const float pa = pn * 6.2831853f - 1.570796f;
                const int px = cx + static_cast<int>(std::cos(pa) * rad);
                const int py = cy + static_cast<int>(std::sin(pa) * rad);
                fb.draw_glow(px, py, 14, sc, 180);
                fb.fill_circle(px, py, 4, pal::TEXT);
            }
            static constexpr const char* ST_TXT[5] = {"EMPTY", "REC...", "PLAYING", "OVERDUB", "STOPPED"};
            fb.draw_text(vx + 6, vy + 5, "20s QUANTIZED TAPE LOOP", sc, 1);
            fb.draw_text_centered(vx, cy - 14, vw, 16, ST_TXT[std::clamp(st, 0, 4)], sc, 1);
            char dur[24];
            std::snprintf(dur, sizeof(dur), "%.1fs", lsec);
            fb.draw_text_centered(vx, cy + 4, vw, 16, dur, pal::TEXT, 1);
            fb.draw_text(vx + 6, vy + vh - 12, "TAP RING: REC/PLAY/OVERDUB", pal::MUTED, 1);
            std::snprintf(eq_banner, sizeof(eq_banner), "LOOPER  |  %.0f BPM  |  %s",
                          tap_bpm_, lp.has_undo.load(std::memory_order_relaxed) ? "UNDO READY" : "NO UNDO YET");
        } else if (stype == SLOT_GRAVITY) {
            // Live N-Body Solar System Orbital Polyrhythm Visualizer!
            const auto* pv = engine_->slot_gravity_viz(selected_slot_);
            const int cx = vx + vw / 2, cy = vy + vh / 2 + 4;
            fb.draw_hline(vx + 6, vx + vw - 6, cy, gfx::rgb(52, 68, 92)); // Meridian trigger line!
            fb.draw_glow(cx, cy, 18, pal::AMBER, 160);
            fb.fill_circle(cx, cy, 5, pal::TEXT);
            static constexpr uint32_t PCOL[4] = {pal::CYAN, pal::MAGENTA, pal::GREEN, pal::AMBER};
            for (int i = 0; i < GravityOrbitDelayPedal::MAX_PLANETS; ++i) {
                if (!pv[i].active) continue;
                int prev_x = -1, prev_y = -1;
                const int h = pv[i].trail_head;
                for (int k = 0; k < GravityOrbitDelayPedal::TRAIL_LEN; ++k) {
                    const int idx = (h + 1 + k) % GravityOrbitDelayPedal::TRAIL_LEN;
                    const int px = cx + static_cast<int>(pv[i].trail_x[idx] * 86.0f);
                    const int py = cy - static_cast<int>(pv[i].trail_y[idx] * 74.0f);
                    const float frac = static_cast<float>(k) / static_cast<float>(GravityOrbitDelayPedal::TRAIL_LEN - 1);
                    const uint32_t tc = gfx::lerp_rgb(pal::BG, PCOL[i], frac * 0.85f);
                    if (prev_x >= 0 && std::abs(px - prev_x) < 70 && std::abs(py - prev_y) < 70) {
                        fb.draw_line(prev_x, prev_y, px, py, tc);
                    }
                    prev_x = px; prev_y = py;
                }
                const int px = cx + static_cast<int>(pv[i].x * 86.0f);
                const int py = cy - static_cast<int>(pv[i].y * 74.0f);
                fb.draw_glow(px, py, static_cast<int>(10 + pv[i].flash * 16), PCOL[i], 180);
                fb.fill_circle(px, py, 4, pv[i].flash > 0.35f ? pal::TEXT : PCOL[i]);
            }
            fb.draw_text(vx + 6, vy + 5, "N-BODY ORBITAL DELAY", pal::CYAN, 1);
            fb.draw_text(vx + 6, vy + vh - 12, "TAP TO FLING A PLANET!", pal::AMBER, 1);
            static constexpr const char* GEQ[4] = {
                "VERLET ODE: 2-BODY KEPLER POLYRHYTHM",
                "VERLET ODE: 3-BODY ORBITAL ECHO TAP",
                "VERLET ODE: 4-BODY MUTUAL GRAVITY CHAOS",
                "VERLET ODE: HARMONIC +OCT/+5TH PLANETS"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", GEQ[std::clamp(mode, 0, 3)]);
        } else if (stype == SLOT_BOIDS) {
            // Live 12-Boid Craig Reynolds Flocking Arena!
            const auto& bv = engine_->slot_boids_viz(selected_slot_);
            const int tx = vx + 8 + static_cast<int>(bv.target_x * (vw - 16));
            const int ty = vy + 20 + static_cast<int>(bv.target_y * (vh - 34));
            fb.stroke_circle(tx, ty, 8, pal::CYAN, 1);
            for (int i = 0; i < BoidsSwarmChorusPedal::NBOIDS; ++i) {
                const int bx = vx + 8 + static_cast<int>(bv.x[i] * (vw - 16));
                const int by = vy + 20 + static_cast<int>(bv.y[i] * (vh - 34));
                const int tail_x = bx - static_cast<int>(bv.vx[i] * 26.0f);
                const int tail_y = by - static_cast<int>(bv.vy[i] * 26.0f);
                const uint32_t bc = gfx::lerp_rgb(pal::TEAL, pal::MAGENTA, bv.x[i]);
                fb.draw_line(tail_x, tail_y, bx, by, bc);
                fb.draw_glow(bx, by, 8, bc, 120);
                fb.fill_circle(bx, by, 3, pal::TEXT);
            }
            fb.draw_text(vx + 6, vy + 5, "12-BOID FLOCKING CHORUS", pal::TEAL, 1);
            fb.draw_text(vx + 6, vy + vh - 12, "DRAG TO LEAD THE FLOCK!", pal::CYAN, 1);
            static constexpr const char* BQ[4] = {
                "CRAIG REYNOLDS FLOCK (L/R PAN + DOPPLER)",
                "PREDATOR SWARM (GUITAR SCATTERS FLOCK)",
                "STARLING MURMURATION TIGHT CHOIR",
                "ORBITAL VORTEX SWIRL AROUND FINGER"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", BQ[std::clamp(mode, 0, 3)]);
        } else if (stype == SLOT_DESTROY) {
            const float* w = engine_->slot_destroy_wave(selected_slot_);
            fb.draw_text(vx + 6, vy + 5, "LO-FI / DESTROY SCOPE", pal::RED, 1);
            const int mid_y = vy + vh / 2 + 4;
            fb.draw_hline(vx + 8, vx + vw - 8, mid_y, pal::BORDER, 90);
            int px = -1, py = -1;
            for (int i = 0; i < LofiDestroyPedal::VIZ_N; ++i) {
                const int x = vx + 8 + (i * (vw - 16)) / (LofiDestroyPedal::VIZ_N - 1);
                const int y = mid_y - static_cast<int>(std::clamp(w[i], -1.0f, 1.0f) * 62.0f);
                if (px >= 0) fb.draw_line(px, py, x, y, pal::RED);
                px = x; py = y;
            }
            static constexpr const char* DEQ[5] = {
                "VINYL WARBLE + TAPE FLUTTER + DUST",
                "8-BIT SAMPLE-RATE + BIT-DEPTH CRUSHER",
                "YIN HARMONIC RING MOD (STAYS IN KEY!)",
                "BUCHLA 259 WEST-COAST WAVEFOLDER",
                "GLITCH MICRO-SLICE STUTTER (GRIT>45%)"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", DEQ[std::clamp(mode, 0, 4)]);
        } else if (stype == SLOT_SWELL) {
            const float* tr = engine_->slot_swell_trace(selected_slot_);
            fb.draw_text(vx + 6, vy + 5, "ENVELOPE / SWEEP TRACE", pal::TEAL, 1);
            int px = -1, py = -1;
            for (int i = 0; i < AutoSwellEnvPedal::VIZ_N; ++i) {
                const int x = vx + 8 + (i * (vw - 16)) / (AutoSwellEnvPedal::VIZ_N - 1);
                const int y = vy + 158 - static_cast<int>(std::clamp(tr[i], 0.0f, 1.0f) * 126.0f);
                if (px >= 0) fb.draw_line(px, py, x, y, pal::TEAL);
                px = x; py = y;
            }
            static constexpr const char* SWQ[4] = {
                "AUTO-SWELL VIOLIN VOLUME (ZERO PICK)",
                "MU-TRON III UPWARD FUNK ENVELOPE WAH",
                "MU-TRON III DOWNWARD RESONANT SWEEP",
                "TAP-BPM RHYTHMIC SIDECHAIN PUMP"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", SWQ[std::clamp(mode, 0, 3)]);
        } else if (stype == SLOT_ACOUSTIC) {
            const float be = std::clamp(engine_->slot_acoustic_body_env(selected_slot_) * 4.5f, 0.0f, 1.0f);
            const float te = std::clamp(engine_->slot_acoustic_top_env(selected_slot_) * 4.5f, 0.0f, 1.0f);
            const int cx = vx + vw / 2, cy = vy + vh / 2 + 4;
            fb.fill_circle(cx, cy, 42, gfx::rgb(16, 12, 10));
            fb.stroke_circle(cx, cy, 44, pal::AMBER, 2);
            fb.stroke_circle(cx, cy, static_cast<int>(50 + be * 24), pal::AMBER, 1);
            fb.stroke_circle(cx, cy, static_cast<int>(54 + te * 26), pal::CYAN, 1);
            for (int s = -2; s <= 3; ++s) {
                fb.draw_vline(cx - 16 + (s + 2) * 6, vy + 22, vy + vh - 16, gfx::rgb(180, 150, 96), 120);
            }
            fb.draw_text(vx + 6, vy + 5, "ACOUSTIC BODY RESONATOR", pal::AMBER, 1);
            static constexpr const char* AEQ[4] = {
                "MARTIN DREADNOUGHT BODY + AIR CAVITY",
                "WARM CEDAR CLASSICAL NYLON PARLOR",
                "12-STRING DREADNOUGHT + TOP OCTAVE",
                "METALLIC ALUMINUM-CONE DOBRO RESO"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", AEQ[std::clamp(mode, 0, 3)]);
        } else {
            // SLOT_COMP: Analog Studio VU Gain-Reduction Meter!
            const float gr = std::clamp(engine_->slot_comp_gr_db(selected_slot_), -20.0f, 0.0f);
            fb.draw_text(vx + 6, vy + 5, "GAIN REDUCTION (VU)", pal::BLUE, 1);
            const int cx = vx + vw / 2, cy = vy + 148;
            const int rad = 84;
            for (int db = 0; db <= 20; db += 4) {
                const float ang = -0.75f - (static_cast<float>(db) / 20.0f) * 1.65f; // right (0dB) -> left (-20dB)
                const int tx1 = cx + static_cast<int>(std::cos(ang) * (rad - 10));
                const int ty1 = cy + static_cast<int>(std::sin(ang) * (rad - 10));
                const int tx2 = cx + static_cast<int>(std::cos(ang) * rad);
                const int ty2 = cy + static_cast<int>(std::sin(ang) * rad);
                fb.draw_line(tx1, ty1, tx2, ty2, db >= 12 ? pal::RED : pal::AMBER);
            }
            const float n_ang = -0.75f - (std::fabs(gr) / 20.0f) * 1.65f;
            const int nx = cx + static_cast<int>(std::cos(n_ang) * (rad - 14));
            const int ny = cy + static_cast<int>(std::sin(n_ang) * (rad - 14));
            fb.draw_line(cx, cy, nx, ny, pal::AMBER);
            fb.fill_circle(cx, cy, 6, pal::TEXT);
            char grb[32];
            std::snprintf(grb, sizeof(grb), "GR: %+.1f dB", gr);
            fb.draw_text_centered(vx, vy + 158, vw, 18, grb, gr < -6.0f ? pal::AMBER : pal::GREEN, 1);
            static constexpr const char* CEQ[3] = {
                "OPTICAL LA-2A SOFT-KNEE LEVELER",
                "FET 1176 ULTRA-FAST PUNCH + WARMTH",
                "STUDIO VCA CLEAN BUS COMPRESSOR"
            };
            std::snprintf(eq_banner, sizeof(eq_banner), "%s", CEQ[std::clamp(mode, 0, 2)]);
        }

        // Top Equation / Telemetry Banner above right-side knobs (x: 404..776, y: 174..206)
        fb.fill_rect(404, 174, 372, 32, pal::BG);
        fb.stroke_rect(404, 174, 372, 32, col);
        fb.draw_text_centered(404, 174, 372, 32, eq_banner, pal::TEXT, 1);

        // 3 or 4 Compact Rotary Knobs + [PAD X] / [PAD Y] on the right (x: 404..776, kcy=276)
        const int nk = type_num_params(stype);
        const int kw = (nk > 0) ? (372 / nk) : 93;
        const int kcy = 276;
        for (int p = 0; p < nk; ++p) {
            const int cx = 404 + p * kw + kw / 2;
            AxisTarget tgt{selected_slot_, p};
            char val[24];
            format_slot_param(stype, p, get_target_norm(tgt), val, sizeof(val));
            const char* lbl = param_label(stype, p);
            if (stype == SLOT_CHAOS && mode == 3 && p == 0) lbl = "COUPLE K";
            if (stype == SLOT_CHAOS && mode == 2 && p == 1) lbl = "HARMONIC";
            if (stype == SLOT_SPECTRAL && mode == 0 && p == 0) lbl = "VOWEL";
            if (stype == SLOT_SPECTRAL && mode == 2 && p == 0) lbl = "CRYSTAL";
            fb.draw_rotary_knob(cx, kcy, 27, get_target_norm(tgt), col, lbl, val);

            const bool is_x = (map_x_ == tgt);
            const bool is_y = (map_y_ == tgt);
            fb.fill_rect(cx - 42, kcy + 56, 40, 24, is_x ? pal::CYAN : pal::BG);
            fb.stroke_rect(cx - 42, kcy + 56, 40, 24, is_x ? pal::CYAN : pal::BORDER);
            fb.draw_text_centered(cx - 42, kcy + 56, 40, 24, "PAD X", is_x ? pal::BG : pal::MUTED, 1);

            fb.fill_rect(cx + 2, kcy + 56, 40, 24, is_y ? pal::MAGENTA : pal::BG);
            fb.stroke_rect(cx + 2, kcy + 56, 40, 24, is_y ? pal::MAGENTA : pal::BORDER);
            fb.draw_text_centered(cx + 2, kcy + 56, 40, 24, "PAD Y", is_y ? pal::BG : pal::MUTED, 1);
        }

        // Bottom Mode Selector Strip (y: 372..410)
        if (stype == SLOT_COMP) {
            static constexpr const char* CL[3] = {"OPTICAL LA-2A", "FET 1176 PUNCH", "CLEAN VCA"};
            for (int m = 0; m < 3; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 196, 372, 188, 38, act ? gfx::rgb(16, 34, 62) : pal::BG);
                fb.stroke_rect(192 + m * 196, 372, 188, 38, act ? pal::BLUE : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 196, 372, 188, 38, CL[m], act ? pal::BLUE : pal::MUTED, 1);
            }
        } else if (stype == SLOT_CLOUD) {
            static constexpr const char* GL[5] = {"CLOUD +OCT", "REVERSE", "FIFTHS", "HALF-SPD", "SCATTER"};
            const int gm = mode & 0x0F;
            const bool frozen = ((mode >> 8) & 1) != 0;
            for (int m = 0; m < 5; ++m) {
                const bool act = (gm == m);
                fb.fill_rect(192 + m * 92, 372, 86, 38, act ? gfx::rgb(14, 48, 46) : pal::BG);
                fb.stroke_rect(192 + m * 92, 372, 86, 38, act ? pal::TEAL : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 92, 372, 86, 38, GL[m], act ? pal::TEAL : pal::MUTED, 1);
            }
            fb.fill_rect(654, 372, 122, 38, frozen ? pal::CYAN : pal::BG);
            fb.stroke_rect(654, 372, 122, 38, frozen ? pal::CYAN : pal::AMBER, 2);
            fb.draw_text_centered(654, 372, 122, 38, frozen ? "FROZEN (ON)" : "FREEZE CHORD",
                                  frozen ? pal::BG : pal::AMBER, 1);
        } else if (stype == SLOT_CHAOS) {
            static constexpr const char* CHL[4] = {"DUFFING ODE", "LORENZ 3D", "VAN DER POL", "KURAMOTO 8"};
            for (int m = 0; m < 4; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 147, 372, 141, 38, act ? gfx::rgb(54, 18, 46) : pal::BG);
                fb.stroke_rect(192 + m * 147, 372, 141, 38, act ? pal::MAGENTA : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 147, 372, 141, 38, CHL[m], act ? pal::MAGENTA : pal::MUTED, 1);
            }
        } else if (stype == SLOT_MODAL) {
            static constexpr const char* MDL[5] = {"STEEL PLATE", "SINGING BOWL", "GLASS HARP", "SITAR SYMP", "CELLO BODY"};
            for (int m = 0; m < 5; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 118, 372, 112, 38, act ? gfx::rgb(54, 36, 14) : pal::BG);
                fb.stroke_rect(192 + m * 118, 372, 112, 38, act ? pal::AMBER : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 118, 372, 112, 38, MDL[m], act ? pal::AMBER : pal::MUTED, 1);
            }
        } else if (stype == SLOT_LIFE) {
            static constexpr const char* LL[3] = {"GRAY-SCOTT PDE", "GAME OF LIFE", "WAVE TANK 2D"};
            for (int m = 0; m < 3; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 196, 372, 188, 38, act ? gfx::rgb(16, 48, 32) : pal::BG);
                fb.stroke_rect(192 + m * 196, 372, 188, 38, act ? pal::GREEN : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 196, 372, 188, 38, LL[m], act ? pal::GREEN : pal::MUTED, 1);
            }
        } else if (stype == SLOT_BOW) {
            static constexpr const char* BL[4] = {"VIOLIN BOW", "CELLO BOW", "INFINITE EBOW", "HURDY-GURDY"};
            for (int m = 0; m < 4; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 147, 372, 141, 38, act ? gfx::rgb(54, 36, 14) : pal::BG);
                fb.stroke_rect(192 + m * 147, 372, 141, 38, act ? pal::AMBER : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 147, 372, 141, 38, BL[m], act ? pal::AMBER : pal::MUTED, 1);
            }
        } else if (stype == SLOT_LOOPER && engine_->looper) {
            const int st = engine_->looper->state.load(std::memory_order_relaxed);
            const bool q_on = (mode & 1) != 0;
            const bool h_on = (mode & 2) != 0;
            const bool r_on = (mode & 4) != 0;
            const bool has_u = engine_->looper->has_undo.load(std::memory_order_relaxed);
            auto draw_lbtn = [&](int x, int w, const char* lbl, uint32_t bc, bool act) {
                fb.fill_rect(x, 372, w, 38, act ? gfx::blend_rgb(pal::BG, bc, 90) : pal::BG);
                fb.stroke_rect(x, 372, w, 38, act ? bc : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(x, 372, w, 38, lbl, act ? pal::TEXT : pal::MUTED, 1);
            };
            const char* rlbl = (st == TapLooperPedal::ST_RECORD) ? "PLAY"
                             : (st == TapLooperPedal::ST_PLAY ? "OVERDUB"
                             : (st == TapLooperPedal::ST_OVERDUB ? "PLAY" : "REC"));
            draw_lbtn(192, 102, rlbl, (st == TapLooperPedal::ST_RECORD || st == TapLooperPedal::ST_OVERDUB) ? pal::RED : pal::GREEN, true);
            draw_lbtn(299, 74,  st == TapLooperPedal::ST_STOPPED ? "PLAY" : "STOP", pal::AMBER, st == TapLooperPedal::ST_STOPPED);
            draw_lbtn(378, 74,  "UNDO", pal::CYAN, has_u);
            draw_lbtn(457, 82,  "Q-BPM", pal::CYAN, q_on);
            draw_lbtn(544, 72,  "0.5x", pal::VIOLET, h_on);
            draw_lbtn(621, 72,  "REV", pal::MAGENTA, r_on);
            draw_lbtn(698, 78,  "CLEAR", pal::RED, false);
        } else if (stype == SLOT_GRAVITY) {
            static constexpr const char* GRL[4] = {"KEPLER 2-BODY", "BINARY 3-BODY", "CHAOS 4-BODY", "HARMONIC RING"};
            for (int m = 0; m < 4; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 147, 372, 141, 38, act ? gfx::rgb(14, 46, 58) : pal::BG);
                fb.stroke_rect(192 + m * 147, 372, 141, 38, act ? pal::CYAN : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 147, 372, 141, 38, GRL[m], act ? pal::CYAN : pal::MUTED, 1);
            }
        } else if (stype == SLOT_BOIDS) {
            static constexpr const char* BDL[4] = {"LUSH FLOCK", "PREDATOR", "MURMURATION", "VORTEX SWIRL"};
            for (int m = 0; m < 4; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 147, 372, 141, 38, act ? gfx::rgb(14, 48, 46) : pal::BG);
                fb.stroke_rect(192 + m * 147, 372, 141, 38, act ? pal::TEAL : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 147, 372, 141, 38, BDL[m], act ? pal::TEAL : pal::MUTED, 1);
            }
        } else if (stype == SLOT_DESTROY) {
            static constexpr const char* DSL[5] = {"VINYL WARBLE", "8-BIT CRUSH", "HARM RINGMOD", "WAVEFOLDER", "STUTTER"};
            for (int m = 0; m < 5; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 118, 372, 112, 38, act ? gfx::rgb(60, 18, 22) : pal::BG);
                fb.stroke_rect(192 + m * 118, 372, 112, 38, act ? pal::RED : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 118, 372, 112, 38, DSL[m], act ? pal::RED : pal::MUTED, 1);
            }
        } else if (stype == SLOT_SWELL) {
            static constexpr const char* SWL[4] = {"AUTO-SWELL", "MU-TRON UP", "MU-TRON DOWN", "BPM PUMP"};
            for (int m = 0; m < 4; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 147, 372, 141, 38, act ? gfx::rgb(14, 48, 46) : pal::BG);
                fb.stroke_rect(192 + m * 147, 372, 141, 38, act ? pal::TEAL : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 147, 372, 141, 38, SWL[m], act ? pal::TEAL : pal::MUTED, 1);
            }
        } else if (stype == SLOT_ACOUSTIC) {
            static constexpr const char* ACL[4] = {"DREADNOUGHT", "NYLON PARLOR", "12-STRING", "DOBRO RESO"};
            for (int m = 0; m < 4; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 147, 372, 141, 38, act ? gfx::rgb(54, 36, 14) : pal::BG);
                fb.stroke_rect(192 + m * 147, 372, 141, 38, act ? pal::AMBER : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 147, 372, 141, 38, ACL[m], act ? pal::AMBER : pal::MUTED, 1);
            }
        } else if (stype == SLOT_SPECTRAL) {
            static constexpr const char* SPL[5] = {"VOWEL MORPH", "SPEC BLUR", "CRYSTAL TOPK", "ROBOT VOC", "SPEC FREEZE"};
            for (int m = 0; m < 5; ++m) {
                const bool act = (mode == m);
                fb.fill_rect(192 + m * 118, 372, 112, 38, act ? gfx::rgb(38, 22, 62) : pal::BG);
                fb.stroke_rect(192 + m * 118, 372, 112, 38, act ? pal::VIOLET : pal::BORDER, act ? 2 : 1);
                fb.draw_text_centered(192 + m * 118, 372, 112, 38, SPL[m], act ? pal::VIOLET : pal::MUTED, 1);
            }
        }
    }

    void draw_rigs_tab(gfx::Framebuffer& fb) {
        fb.fill_rect(16, 60, 88, 38, pal::PANEL);
        fb.stroke_rect(16, 60, 88, 38, pal::CYAN);
        fb.draw_text_centered(16, 60, 88, 38, "< BACK", pal::CYAN, 1);

        char sv_lbl[32];
        std::snprintf(sv_lbl, sizeof(sv_lbl), "SAVE #%02d%s", active_rig_idx_ + 1, rig_dirty_ ? " *" : "");
        fb.fill_rect(112, 60, 156, 38, rig_dirty_ ? gfx::rgb(58, 38, 14) : pal::PANEL);
        fb.stroke_rect(112, 60, 156, 38, rig_dirty_ ? pal::AMBER : pal::GREEN, rig_dirty_ ? 2 : 1);
        fb.draw_text_centered(112, 60, 156, 38, sv_lbl, rig_dirty_ ? pal::AMBER : pal::GREEN, 1);

        fb.fill_rect(276, 60, 156, 38, save_rig_armed_ ? pal::RED : pal::PANEL);
        fb.stroke_rect(276, 60, 156, 38, pal::RED, save_rig_armed_ ? 2 : 1);
        fb.draw_text_centered(276, 60, 156, 38,
                              save_rig_armed_ ? "TAP SLOT BELOW" : "SAVE AS SLOT...",
                              save_rig_armed_ ? pal::BG : pal::TEXT, 1);

        fb.fill_rect(440, 60, 152, 38, pal::PANEL);
        fb.stroke_rect(440, 60, 152, 38, pal::CYAN);
        fb.draw_text_centered(440, 60, 152, 38, "+ NEW CLEAN RIG", pal::CYAN, 1);

        fb.draw_text(604, 74, "AUTO-SAVED: rigs.bin", pal::MUTED, 1);

        const int cw = 250, ch = 74, gapx = 9, gapy = 8;
        for (int i = 0; i < NUM_RIG_PRESETS; ++i) {
            const int col = i % 3, row = i / 3;
            const int rx = 16 + col * (cw + gapx);
            const int ry = 108 + row * (ch + gapy);
            const auto& r = rig_presets_[i];
            const bool act = (active_rig_idx_ == i);

            fb.fill_rect(rx, ry, cw, ch, act ? gfx::blend_rgb(pal::PANEL, r.color, 48)
                                             : (r.occupied ? pal::PANEL : pal::BG));
            fb.stroke_rect(rx, ry, cw, ch, save_rig_armed_ ? pal::RED : (act ? r.color : pal::BORDER),
                           act || save_rig_armed_ ? 2 : 1);

            char hdr[36];
            std::snprintf(hdr, sizeof(hdr), "#%02d  %s", i + 1, r.name);
            fb.draw_text(rx + 10, ry + 10, hdr, r.occupied ? pal::TEXT : pal::MUTED, 1, 38);

            if (r.occupied) {
                char chain[96] = "";
                for (int s = 0; s < NUM_SLOTS; ++s) {
                    if (r.slots[s].type != SLOT_EMPTY) {
                        if (chain[0] != '\0') std::strncat(chain, ">", sizeof(chain) - std::strlen(chain) - 1);
                        std::strncat(chain, type_short(r.slots[s].type), sizeof(chain) - std::strlen(chain) - 1);
                    }
                }
                fb.draw_text(rx + 10, ry + 34, chain[0] ? chain : "EMPTY CHAIN", r.color, 1, 38);
                fb.draw_text(rx + 10, ry + 54, save_rig_armed_ ? "TAP TO OVERWRITE" : "TAP TO LOAD RIG",
                             save_rig_armed_ ? pal::RED : pal::MUTED, 1);
            } else {
                fb.draw_text(rx + 10, ry + 40, save_rig_armed_ ? "TAP TO SAVE HERE" : "(EMPTY PRESET SLOT)",
                             save_rig_armed_ ? pal::RED : pal::MUTED, 1);
            }
        }
    }

    void draw_clone_studio(gfx::Framebuffer& fb) {
        const auto st = clone_capture.status();
        const auto rec_t = clone_capture.rec_target();
        const float rec_p = clone_capture.rec_progress();

        auto draw_wave_card = [&](int cx, int cy, int cw, int ch, const char* title, const char* sub,
                                  const std::string& label, const float* bins, bool has_aud, bool is_rec, uint32_t col) {
            fb.fill_rect(cx, cy, cw, ch, pal::PANEL);
            fb.stroke_rect(cx, cy, cw, ch, is_rec ? pal::RED : col, is_rec ? 2 : 1);
            fb.draw_text(cx + 12, cy + 10, title, col, 1);
            fb.draw_text(cx + 12, cy + 26, sub, pal::MUTED, 1);

            // Source label pill
            fb.fill_rect(cx + 12, cy + 44, cw - 24, 24, pal::BG);
            fb.stroke_rect(cx + 12, cy + 44, cw - 24, 24, has_aud ? col : pal::BORDER);
            fb.draw_text(cx + 20, cy + 52, label.c_str(), has_aud ? pal::TEXT : pal::MUTED, 1, 42);

            // Live 64-bar Waveform Oscilloscope
            const int wx = cx + 12, wy = cy + 76, ww = cw - 24, wh = 96;
            fb.fill_rect(wx, wy, ww, wh, gfx::rgb(8, 11, 18));
            fb.stroke_rect(wx, wy, ww, wh, pal::BORDER);
            const int mid_y = wy + wh / 2;
            fb.draw_hline(wx + 2, wx + ww - 3, mid_y, gfx::rgb(26, 34, 48));

            const float bw_f = static_cast<float>(ww - 8) / static_cast<float>(CloneCaptureManager::WAVE_BINS);
            for (int b = 0; b < CloneCaptureManager::WAVE_BINS; ++b) {
                const float v = std::clamp(bins[b], 0.0f, 1.0f);
                const int bh = std::max(1, static_cast<int>(v * (wh * 0.44f)));
                const int bx = wx + 4 + static_cast<int>(b * bw_f);
                const int bw = std::max(2, static_cast<int>(bw_f) - 1);
                const uint32_t bc = is_rec ? pal::RED : gfx::lerp_rgb(gfx::rgb(22, 72, 92), col, 0.35f + 0.65f * v);
                fb.fill_rect(bx, mid_y - bh, bw, bh * 2, bc);
            }
            if (is_rec) {
                const int pw = static_cast<int>((ww - 4) * std::clamp(rec_p, 0.0f, 1.0f));
                fb.fill_rect(wx + 2, wy + wh - 6, pw, 4, pal::RED);
                char rtxt[32];
                std::snprintf(rtxt, sizeof(rtxt), "REC %.1fs / 4.0s", rec_p * 4.0f);
                fb.draw_text(wx + 8, wy + 6, rtxt, pal::RED, 1);
            }

            // Action buttons row (y = cy + 180 = 282)
            const int by = cy + 180;
            fb.fill_rect(cx + 12, by, 118, 36, is_rec ? pal::RED : gfx::rgb(42, 16, 22));
            fb.stroke_rect(cx + 12, by, 118, 36, pal::RED, is_rec ? 2 : 1);
            fb.draw_text_centered(cx + 12, by, 118, 36, is_rec ? "STOP REC" : "REC LIVE 4S", is_rec ? pal::BG : pal::RED, 1);

            fb.fill_rect(cx + 136, by, 110, 36, pal::BG);
            fb.stroke_rect(cx + 136, by, 110, 36, col);
            fb.draw_text_centered(cx + 136, by, 110, 36, "< PREV WAV", col, 1);

            fb.fill_rect(cx + 252, by, 114, 36, pal::BG);
            fb.stroke_rect(cx + 252, by, 114, 36, col);
            fb.draw_text_centered(cx + 252, by, 114, 36, "NEXT WAV >", col, 1);
        };

        draw_wave_card(16, 102, 378, 228,
                       "X_IN : YOUR GUITAR / DI",
                       "STRUM YOUR GUITAR OR PICK A DI LOOP",
                       clone_capture.in_label(), clone_capture.wave_in(),
                       clone_capture.has_in(), rec_t == CloneCaptureManager::REC_IN, pal::CYAN);

        draw_wave_card(406, 102, 378, 228,
                       "X_OUT : TARGET AMP OR SONG STEM",
                       "RECORD AMP RETURN OR DROP WAV IN CAPTURES/",
                       clone_capture.out_label(), clone_capture.wave_out(),
                       clone_capture.has_out(), rec_t == CloneCaptureManager::REC_OUT, pal::MAGENTA);

        // Bottom Studio Bar (y: 340..428)
        fb.fill_rect(16, 340, 768, 88, pal::PANEL);
        fb.stroke_rect(16, 340, 768, 88, pal::BORDER, 2);

        auto mode_pill = [&](int px, int pw, const char* lbl, CloneCaptureManager::CloneMode m, uint32_t c) {
            const bool act = (clone_mode_ == m);
            fb.fill_rect(px, 352, pw, 32, act ? c : pal::BG);
            fb.stroke_rect(px, 352, pw, 32, c, act ? 2 : 1);
            fb.draw_text_centered(px, 352, pw, 32, lbl, act ? pal::BG : c, 1);
        };
        mode_pill(24, 86, "AUTO GATE", CloneCaptureManager::MODE_AUTO, pal::CYAN);
        mode_pill(116, 92, "ALIGNED", CloneCaptureManager::MODE_ALIGNED, pal::AMBER);
        mode_pill(214, 126, "SONG TRANSFER", CloneCaptureManager::MODE_TRANSFER, pal::MAGENTA);

        const bool busy = (st == CloneCaptureManager::ST_CLONING);
        const bool ready = clone_capture.has_in() && clone_capture.has_out() && !busy;
        const uint32_t btn_col = busy ? pal::AMBER : (ready ? pal::GREEN : pal::BORDER);
        fb.fill_rect(352, 350, 268, 42, busy ? gfx::rgb(52, 38, 12) : (ready ? gfx::rgb(14, 52, 34) : pal::BG));
        fb.stroke_rect(352, 350, 268, 42, btn_col, 2);
        fb.draw_text_centered(352, 350, 268, 42,
                              busy ? "CLONING AMP TRANSFER..." : "CLONE TO AMP BANK +",
                              btn_col, 1);

        fb.fill_rect(630, 350, 146, 42, pal::BG);
        fb.stroke_rect(630, 350, 146, 42, pal::CYAN, 1);
        fb.draw_text_centered(630, 350, 146, 42, "PLAY ON UMAP >", pal::CYAN, 1);

        // Status / Nearest Factory Amp readout strip
        const std::string msg = clone_capture.status_message();
        const uint32_t msg_col = (st == CloneCaptureManager::ST_DONE) ? pal::GREEN
                               : (st == CloneCaptureManager::ST_ERROR ? pal::RED
                               : (busy ? pal::AMBER : pal::MUTED));
        fb.draw_text(24, 404, msg.c_str(), msg_col, 1, 92);
    }

    void draw_amps_tab(gfx::Framebuffer& fb) {
        if (!bundle_) return;
        const int per_page = 12;
        const int total = static_cast<int>(bundle_->presets.size());
        const int max_page = std::max(0, (total - 1) / per_page);
        const int n_clones = (bundle_->num_factory_presets > 0 && bundle_->presets.size() >= bundle_->num_factory_presets)
                           ? static_cast<int>(bundle_->presets.size() - bundle_->num_factory_presets) : 0;

        // Top Switcher: [< BACK] [UMAP] [LIST] [CLONE] | paging/hint | [SET TL] [SET TR] [SET BL] [SET BR]
        fb.fill_rect(14, 58, 68, 34, pal::PANEL);
        fb.stroke_rect(14, 58, 68, 34, pal::AMBER);
        fb.draw_text_centered(14, 58, 68, 34, "< BACK", pal::AMBER, 1);

        fb.fill_rect(86, 58, 56, 34, amps_submode_ == AMPS_UMAP ? pal::CYAN : pal::PANEL);
        fb.stroke_rect(86, 58, 56, 34, pal::CYAN);
        fb.draw_text_centered(86, 58, 56, 34, "UMAP", amps_submode_ == AMPS_UMAP ? pal::BG : pal::CYAN, 1);

        fb.fill_rect(146, 58, 52, 34, amps_submode_ == AMPS_LIST ? pal::CYAN : pal::PANEL);
        fb.stroke_rect(146, 58, 52, 34, pal::CYAN);
        fb.draw_text_centered(146, 58, 52, 34, "LIST", amps_submode_ == AMPS_LIST ? pal::BG : pal::CYAN, 1);

        fb.fill_rect(202, 58, 68, 34, amps_submode_ == AMPS_CLONE ? pal::MAGENTA : pal::PANEL);
        fb.stroke_rect(202, 58, 68, 34, pal::MAGENTA);
        fb.draw_text_centered(202, 58, 68, 34, "CLONE", amps_submode_ == AMPS_CLONE ? pal::BG : pal::MAGENTA, 1);

        if (amps_submode_ == AMPS_UMAP) {
            char hint[48];
            if (n_clones > 0) std::snprintf(hint, sizeof(hint), "%d AMPS (+%d CLONE)", total, n_clones);
            else std::snprintf(hint, sizeof(hint), "DRAG MORPH | %d", total);
            fb.draw_text(278, 71, hint, n_clones > 0 ? pal::MAGENTA : pal::MUTED, 1);
        } else if (amps_submode_ == AMPS_CLONE) {
            fb.draw_text(278, 71, "AMP & SONG CLONER", pal::MAGENTA, 1);
        } else {
            fb.fill_rect(276, 58, 36, 34, pal::PANEL);
            fb.stroke_rect(276, 58, 36, 34, pal::BORDER);
            fb.draw_text_centered(276, 58, 36, 34, "<", pal::TEXT, 1);

            fb.fill_rect(315, 58, 36, 34, pal::PANEL);
            fb.stroke_rect(315, 58, 36, 34, pal::BORDER);
            fb.draw_text_centered(315, 58, 36, 34, ">", pal::TEXT, 1);

            fb.fill_rect(354, 58, 36, 34, pal::PANEL);
            fb.stroke_rect(354, 58, 36, 34, pal::BORDER);
            fb.draw_text_centered(354, 58, 36, 34, "-10", pal::MUTED, 1);

            fb.fill_rect(393, 58, 36, 34, pal::PANEL);
            fb.stroke_rect(393, 58, 36, 34, pal::BORDER);
            fb.draw_text_centered(393, 58, 36, 34, "+10", pal::MUTED, 1);
        }

        static constexpr const char* CTAGS[4] = {"SET TL", "SET TR", "SET BL", "SET BR"};
        static constexpr uint32_t CCOLS[4] = {pal::CYAN, pal::AMBER, pal::MAGENTA, pal::RED};
        for (int c = 0; c < 4; ++c) {
            const bool act = (assign_corner_ == c);
            fb.fill_rect(438 + c * 88, 58, 82, 34, act ? CCOLS[c] : pal::PANEL);
            fb.stroke_rect(438 + c * 88, 58, 82, 34, CCOLS[c]);
            fb.draw_text_centered(438 + c * 88, 58, 82, 34, CTAGS[c], act ? pal::BG : CCOLS[c], 1);
        }

        if (amps_submode_ == AMPS_UMAP) {
            umap_view_.render(fb, *bundle_, *engine_, assign_corner_);
            return;
        }
        if (amps_submode_ == AMPS_CLONE) {
            draw_clone_studio(fb);
            return;
        }

        const int cw = 250, ch = 74, gapx = 9, gapy = 8;
        for (int k = 0; k < per_page; ++k) {
            const int idx = bank_page_ * per_page + k;
            if (idx >= total) break;
            const auto& pr = bundle_->presets[idx];
            const int col = k % 3, row = k / 3;
            const int rx = 16 + col * (cw + gapx);
            const int ry = 104 + row * (ch + gapy);
            const bool sel = (!morph_mode_active_ && selected_preset_ == idx);
            const bool is_clone = (pr.unseen == 2u);

            fb.fill_rect(rx, ry, cw, ch, sel ? pal::PANEL_HI : pal::PANEL);
            fb.stroke_rect(rx, ry, cw, ch, sel ? pal::GREEN : (is_clone ? pal::MAGENTA : pal::BORDER), sel ? 2 : 1);
            fb.draw_text(rx + 10, ry + 10, pr.name, is_clone ? pal::MAGENTA : pal::TEXT, 1, 38);

            char meta[80];
            const char* tag = is_clone ? "CLONE " : (pr.unseen ? "UNSEEN" : "TRAIN ");
            std::snprintf(meta, sizeof(meta), "#%04d  %s  GAIN:%2.0f%%  P%d/%d", idx,
                          tag, pr.gain_score * 100.0f, bank_page_ + 1, max_page + 1);
            fb.draw_text(rx + 10, ry + 32, meta, is_clone ? pal::MAGENTA : (pr.unseen ? pal::AMBER : pal::MUTED), 1);

            fb.fill_rect(rx + 10, ry + 52, cw - 20, 8, pal::BG);
            const float g = std::clamp(pr.gain_score, 0.0f, 1.0f);
            fb.fill_rect(rx + 10, ry + 52, static_cast<int>((cw - 20) * g), 8,
                         gfx::lerp_rgb(pal::CYAN, pal::RED, g));
        }
    }

    // ---- LiveWDF Circuit Slot Helpers (Knobs + Categorized Browser + Interactive Schematic Editor) ----
    std::vector<int> filtered_livewdf_indices() const {
        std::vector<int> out;
        if (!engine_) return out;
        for (size_t i = 0; i < engine_->livewdf_catalog.entries.size(); ++i) {
            if (engine_->livewdf_catalog.entries[i].category == circuit_browse_cat_) {
                out.push_back(static_cast<int>(i));
            }
        }
        return out;
    }

    void handle_circuit_slot_touch(const TouchEvent& ev, bool is_down, bool is_drag) {
        auto& host = engine_->livewdf_hosts[selected_slot_];

        // Mode 2: Interactive 2D Schematic Editor
        if (circuit_submode_ == CIRCUIT_SCHEMATIC) {
            float p4[4];
            for (int i = 0; i < 4; ++i) p4[i] = engine_->slots[selected_slot_].p[i].load(std::memory_order_relaxed);
            const int ev_code = (ev.type == TouchEvent::DOWN) ? 0 : (ev.type == TouchEvent::MOVE ? 1 : 2);
            schematic_view_.handle_touch(ev_code, ev.x, ev.y, host, p4);
            for (int i = 0; i < 4; ++i) engine_->slots[selected_slot_].p[i].store(p4[i], std::memory_order_relaxed);
            return;
        }

        // Mode 1: Categorized LiveWDF Circuit Library Browser (Pedals / Amps / Studio / User Mods)
        if (circuit_submode_ == CIRCUIT_BROWSE) {
            if (!is_down) return;
            // Category pills (y: 172..202)
            for (int c = 0; c < LWDF_CAT_COUNT; ++c) {
                if (Rect{20 + c * 116, 172, 110, 30}.contains(ev.x, ev.y)) {
                    if (c == LWDF_CAT_USER) engine_->livewdf_catalog.scan(); // Refresh newly saved mods!
                    circuit_browse_cat_ = c;
                    circuit_browse_page_ = 0;
                    return;
                }
            }
            auto list = filtered_livewdf_indices();
            const int per_page = 12;
            const int max_page = std::max(0, (static_cast<int>(list.size()) - 1) / per_page);
            if (Rect{566, 172, 66, 30}.contains(ev.x, ev.y)) {
                circuit_browse_page_ = std::max(0, circuit_browse_page_ - 1);
                return;
            }
            if (Rect{712, 172, 66, 30}.contains(ev.x, ev.y)) {
                circuit_browse_page_ = std::min(max_page, circuit_browse_page_ + 1);
                return;
            }
            // 3 x 4 circuit cards (y: 208..418)
            const int cw = 248, ch = 48, gx = 6, gy = 5;
            for (int k = 0; k < per_page; ++k) {
                const int idx_in_list = circuit_browse_page_ * per_page + k;
                if (idx_in_list >= static_cast<int>(list.size())) break;
                const int col = k % 3, row = k / 3;
                if (Rect{20 + col * (cw + gx), 208 + row * (ch + gy), cw, ch}.contains(ev.x, ev.y)) {
                    engine_->load_livewdf_circuit(selected_slot_, list[static_cast<size_t>(idx_in_list)]);
                    engine_->slots[selected_slot_].enabled.store(true, std::memory_order_relaxed);
                    circuit_pot_page_ = 0;
                    circuit_submode_ = CIRCUIT_KNOBS;
                    schematic_view_.fit_to_host(host);
                    return;
                }
            }
            return;
        }

        // Mode 0: Stompbox / Potentiometer / Switch Enclosure
        if (is_down && Rect{24, 174, 154, 240}.contains(ev.x, ev.y)) {
            toggle_slot(selected_slot_);
            return;
        }

        const int n_cat = static_cast<int>(engine_->livewdf_catalog.entries.size());
        if (is_down && n_cat > 0) {
            if (Rect{194, 174, 42, 32}.contains(ev.x, ev.y)) {
                const int nxt = (host.catalog_idx + n_cat - 1) % n_cat;
                engine_->load_livewdf_circuit(selected_slot_, nxt);
                circuit_pot_page_ = 0;
                return;
            }
            if (Rect{734, 174, 42, 32}.contains(ev.x, ev.y)) {
                const int nxt = (host.catalog_idx + 1) % n_cat;
                engine_->load_livewdf_circuit(selected_slot_, nxt);
                circuit_pot_page_ = 0;
                return;
            }
            if (Rect{240, 174, 490, 32}.contains(ev.x, ev.y)) {
                circuit_submode_ = CIRCUIT_BROWSE;
                return;
            }
        }

        // Potentiometer page toggle if circuit has > 4 pots (e.g. Marshall JCM800 / Mesa Dual Rec)
        const int total_pots = host.pot_count;
        const int max_pot_pages = std::max(1, (total_pots + 3) / 4);
        if (is_down && max_pot_pages > 1 && Rect{684, 212, 92, 24}.contains(ev.x, ev.y)) {
            circuit_pot_page_ = (circuit_pot_page_ + 1) % max_pot_pages;
            return;
        }

        // Bottom strip: Live switches (switchControlGroups) + [EDIT LIVE SCHEMATIC] shortcut!
        if (is_down && ev.y >= 372 && ev.y <= 410 && ev.x >= 194) {
            const int n_sw = std::min(host.switch_count, 3);
            for (int s = 0; s < n_sw; ++s) {
                if (Rect{194 + s * 130, 372, 124, 38}.contains(ev.x, ev.y)) {
                    const int nth = std::max(2, host.switch_throws[s]);
                    host.set_switch(s, (host.get_switch(s) + 1) % nth);
                    return;
                }
            }
            if (Rect{194 + n_sw * 130, 372, 582 - n_sw * 130, 38}.contains(ev.x, ev.y)) {
                circuit_submode_ = CIRCUIT_SCHEMATIC;
                schematic_view_.fit_to_host(host);
                return;
            }
        }

        // Up to 4 visible rotary knobs on current pot page (y: 222..364)
        const int start_p = circuit_pot_page_ * 4;
        const int vis_n = std::clamp(total_pots - start_p, 0, 4);
        if (vis_n > 0) {
            const int area_x = 194, area_w = 582;
            const int slot_w = area_w / vis_n;
            const int knob_cy = 276;

            if (is_down) {
                for (int i = 0; i < vis_n; ++i) {
                    const int pi = start_p + i;
                    const int cx = area_x + i * slot_w + slot_w / 2;
                    if (pi < 4) {
                        AxisTarget tgt{selected_slot_, pi};
                        if (Rect{cx - 46, knob_cy + 56, 42, 24}.contains(ev.x, ev.y)) { map_x_ = tgt; return; }
                        if (Rect{cx + 4,  knob_cy + 56, 42, 24}.contains(ev.x, ev.y)) { map_y_ = tgt; return; }
                    }
                    if (Rect{cx - 48, knob_cy - 52, 96, 106}.contains(ev.x, ev.y)) {
                        active_drag_ = DRAG_LWDF_POT;
                        drag_lwdf_pot_idx_ = pi;
                        drag_start_y_ = ev.y;
                        drag_start_val_ = (pi < 4)
                            ? engine_->slots[selected_slot_].p[pi].load(std::memory_order_relaxed)
                            : host.get_pot(pi);
                        return;
                    }
                }
            }
            if (is_drag && active_drag_ == DRAG_LWDF_POT) {
                const float nv = std::clamp(drag_start_val_ + static_cast<float>(drag_start_y_ - ev.y) / 180.0f, 0.0f, 1.0f);
                if (drag_lwdf_pot_idx_ >= 0 && drag_lwdf_pot_idx_ < 4) {
                    engine_->slots[selected_slot_].p[drag_lwdf_pot_idx_].store(nv, std::memory_order_relaxed);
                }
                host.set_pot(drag_lwdf_pot_idx_, nv);
            }
        }
    }

    void draw_circuit_slot_body(gfx::Framebuffer& fb, bool on, uint32_t col) {
        auto& host = engine_->livewdf_hosts[selected_slot_];

        // Submode 3: Live Analog Transfer-Curve Oscilloscope (V_out vs V_in + Live Waveform!)
        if (circuit_submode_ == CIRCUIT_SCOPE) {
            // Left: Transfer Curve Scope V_out(V_in) (x: 22..386, y: 174..414)
            const int sx = 22, sy = 174, sw = 364, sh = 240;
            const int cx = sx + sw / 2, cy = sy + sh / 2;
            fb.fill_rect(sx, sy, sw, sh, pal::BG);
            fb.stroke_rect(sx, sy, sw, sh, pal::MAGENTA, 2);
            fb.draw_hline(sx + 8, sx + sw - 8, cy, pal::BORDER, 90);
            fb.draw_vline(cx, sy + 18, sy + sh - 8, pal::BORDER, 90);
            // Reference unity gain line (V_out = V_in)
            fb.draw_line(sx + 24, sy + sh - 20, sx + sw - 24, sy + 20, gfx::rgb(52, 62, 84));

            const int head = host.scope_head.load(std::memory_order_acquire);
            const int npts = LiveWdfSlotHost::SCOPE_CAP;
            float pk_in = 1e-4f, pk_out = 1e-4f;
            for (int k = 0; k < npts; ++k) {
                pk_in  = std::max(pk_in,  std::fabs(host.scope_in[k]));
                pk_out = std::max(pk_out, std::fabs(host.scope_out[k]));
            }
            const float inv_in  = 1.0f / std::max(0.15f, pk_in);
            const float inv_out = 1.0f / std::max(0.15f, pk_out);
            for (int k = 0; k < npts; ++k) {
                const int idx = (head + 1 + k) & (npts - 1);
                const float nx = std::clamp(host.scope_in[idx]  * inv_in,  -1.0f, 1.0f);
                const float ny = std::clamp(host.scope_out[idx] * inv_out, -1.0f, 1.0f);
                const int px = cx + static_cast<int>(nx * 155.0f);
                const int py = cy - static_cast<int>(ny * 96.0f);
                const float frac = static_cast<float>(k) / static_cast<float>(npts - 1);
                const uint32_t tc = gfx::lerp_rgb(gfx::rgb(32, 60, 48), pal::GREEN, frac);
                fb.fill_circle(px, py, (k == npts - 1) ? 3 : 2, tc);
            }
            char shdr[64];
            std::snprintf(shdr, sizeof(shdr), "TRANSFER CURVE V_out(V_in)  |  %s", host.circuit_name.c_str());
            fb.draw_text(sx + 8, sy + 5, shdr, pal::MAGENTA, 1, 56);
            fb.draw_text(sx + 8, sy + sh - 13, "SWAP DIODES IN [SCHEM] TO WATCH CLIPPING KNEE BEND!", pal::MUTED, 1);

            // Right: Live Input (Cyan) vs Clipped Output (Green) Time-Domain Oscilloscope!
            const int wx = 398, wy = 174, ww = 378, wh = 240;
            const int wmid = wy + wh / 2;
            fb.fill_rect(wx, wy, ww, wh, pal::BG);
            fb.stroke_rect(wx, wy, ww, wh, pal::GREEN, 2);
            fb.draw_hline(wx + 8, wx + ww - 8, wmid, pal::BORDER, 90);
            int pin_x = -1, pin_y = -1, pout_x = -1, pout_y = -1;
            for (int k = 0; k < npts; ++k) {
                const int idx = (head + 1 + k) & (npts - 1);
                const int x = wx + 8 + (k * (ww - 16)) / (npts - 1);
                const int yi = wmid - static_cast<int>(std::clamp(host.scope_in[idx]  * inv_in,  -1.0f, 1.0f) * 86.0f);
                const int yo = wmid - static_cast<int>(std::clamp(host.scope_out[idx] * inv_out, -1.0f, 1.0f) * 86.0f);
                if (pin_x >= 0) {
                    fb.draw_line(pin_x, pin_y, x, yi, gfx::rgb(32, 110, 140));
                    fb.draw_line(pout_x, pout_y, x, yo, pal::GREEN);
                }
                pin_x = x; pin_y = yi; pout_x = x; pout_y = yo;
            }
            char whdr[64];
            std::snprintf(whdr, sizeof(whdr), "WAVEFORM: IN=%.2f (CYAN)  OUT=%.2f (GREEN)", pk_in, pk_out);
            fb.draw_text(wx + 8, wy + 5, whdr, pal::GREEN, 1, 58);
            fb.draw_text(wx + 8, wy + wh - 13, "TAP [SCOPE] TO RETURN TO KNOBS  |  [SCHEM] TO EDIT PARTS", pal::MUTED, 1);
            return;
        }

        // Submode 2: Interactive 2D Schematic Editor
        if (circuit_submode_ == CIRCUIT_SCHEMATIC) {
            schematic_view_.render(fb, host);
            return;
        }

        // Submode 1: Categorized LiveWDF Circuit Library Browser
        if (circuit_submode_ == CIRCUIT_BROWSE) {
            static constexpr const char* CAT_NAMES[LWDF_CAT_COUNT] = {"PEDALS", "TUBE AMPS", "STUDIO", "USER MODS"};
            static constexpr uint32_t CAT_COLS[LWDF_CAT_COUNT] = {pal::GREEN, pal::AMBER, pal::CYAN, pal::MAGENTA};
            for (int c = 0; c < LWDF_CAT_COUNT; ++c) {
                const bool act = (circuit_browse_cat_ == c);
                fb.fill_rect(20 + c * 116, 172, 110, 30, act ? CAT_COLS[c] : pal::BG);
                fb.stroke_rect(20 + c * 116, 172, 110, 30, CAT_COLS[c]);
                fb.draw_text_centered(20 + c * 116, 172, 110, 30, CAT_NAMES[c], act ? pal::BG : CAT_COLS[c], 1);
            }

            auto list = filtered_livewdf_indices();
            const int per_page = 12;
            const int max_page = std::max(0, (static_cast<int>(list.size()) - 1) / per_page);
            circuit_browse_page_ = std::clamp(circuit_browse_page_, 0, max_page);

            fb.fill_rect(566, 172, 66, 30, pal::BG);
            fb.stroke_rect(566, 172, 66, 30, pal::BORDER);
            fb.draw_text_centered(566, 172, 66, 30, "< PREV", pal::TEXT, 1);

            char pg[24];
            std::snprintf(pg, sizeof(pg), "%d/%d", circuit_browse_page_ + 1, max_page + 1);
            fb.draw_text_centered(636, 172, 72, 30, pg, pal::MUTED, 1);

            fb.fill_rect(712, 172, 66, 30, pal::BG);
            fb.stroke_rect(712, 172, 66, 30, pal::BORDER);
            fb.draw_text_centered(712, 172, 66, 30, "NEXT >", pal::TEXT, 1);

            const int cw = 248, ch = 48, gx = 6, gy = 5;
            const uint32_t cc = CAT_COLS[std::clamp(circuit_browse_cat_, 0, LWDF_CAT_COUNT - 1)];
            for (int k = 0; k < per_page; ++k) {
                const int idx_in_list = circuit_browse_page_ * per_page + k;
                if (idx_in_list >= static_cast<int>(list.size())) break;
                const int cat_idx = list[static_cast<size_t>(idx_in_list)];
                const auto& e = engine_->livewdf_catalog.entries[static_cast<size_t>(cat_idx)];
                const int ccol = k % 3, row = k / 3;
                const int rx = 20 + ccol * (cw + gx);
                const int ry = 208 + row * (ch + gy);
                const bool act = (host.catalog_idx == cat_idx);
                fb.fill_rect(rx, ry, cw, ch, act ? gfx::blend_rgb(pal::BG, cc, 62) : pal::BG);
                fb.stroke_rect(rx, ry, cw, ch, act ? cc : pal::BORDER, act ? 2 : 1);
                fb.draw_text(rx + 8, ry + 10, e.name.c_str(), act ? pal::TEXT : pal::TEXT, 1, 38);
                fb.draw_text(rx + 8, ry + 30, act ? "LOADED (TAP TO KEEP)" : "TAP TO COMPILE & LOAD",
                             act ? cc : pal::MUTED, 1);
            }
            if (list.empty()) {
                fb.draw_text_centered(20, 260, 760, 40, "NO SCHEMATICS IN THIS CATEGORY YET (EDIT & SAVE ONE!)",
                                      pal::MUTED, 1);
            }
            return;
        }

        // Submode 0: Boutique Stompbox + Live Circuit Knobs & Switches
        fb.fill_rect(24, 174, 154, 240, pal::BG);
        fb.stroke_rect(24, 174, 154, 240, on ? col : pal::BORDER, 2);
        if (on) fb.draw_glow(101, 214, 24, col, 180);
        fb.fill_circle(101, 214, 10, on ? col : gfx::rgb(46, 52, 66));
        fb.stroke_circle(101, 214, 11, pal::TEXT, 1);
        fb.fill_circle(101, 306, 40, gfx::rgb(52, 58, 72));
        fb.stroke_circle(101, 306, 40, gfx::rgb(120, 130, 152), 2);
        fb.fill_circle(101, 306, 25, gfx::rgb(86, 94, 114));
        fb.fill_circle(101, 306, 15, gfx::rgb(148, 158, 178));
        fb.draw_text_centered(24, 372, 154, 24, on ? "ACTIVE (TAP)" : "BYPASSED", on ? col : pal::MUTED, 1);

        // Top Circuit Selector Bar
        fb.fill_rect(194, 174, 42, 32, pal::BG);
        fb.stroke_rect(194, 174, 42, 32, pal::GREEN);
        fb.draw_text_centered(194, 174, 42, 32, "<", pal::GREEN, 2);

        fb.fill_rect(240, 174, 490, 32, pal::BG);
        fb.stroke_rect(240, 174, 490, 32, host.modified ? pal::AMBER : pal::GREEN);
        char ctitle[96];
        std::snprintf(ctitle, sizeof(ctitle), "%s%s  [%s]",
                      host.circuit_name.c_str(), host.modified ? " *MOD*" : "", host.status_msg.c_str());
        fb.draw_text_centered(240, 174, 490, 32, ctitle, pal::TEXT, 1);

        fb.fill_rect(734, 174, 42, 32, pal::BG);
        fb.stroke_rect(734, 174, 42, 32, pal::GREEN);
        fb.draw_text_centered(734, 174, 42, 32, ">", pal::GREEN, 2);

        // Live Potentiometers (up to 4 per page, paged if >4 pots)
        const int total_pots = host.pot_count;
        const int max_pot_pages = std::max(1, (total_pots + 3) / 4);
        circuit_pot_page_ = std::clamp(circuit_pot_page_, 0, max_pot_pages - 1);
        if (max_pot_pages > 1) {
            char pgl[32];
            std::snprintf(pgl, sizeof(pgl), "KNOBS %d/%d >", circuit_pot_page_ + 1, max_pot_pages);
            fb.fill_rect(684, 212, 92, 22, pal::BG);
            fb.stroke_rect(684, 212, 92, 22, pal::CYAN);
            fb.draw_text_centered(684, 212, 92, 22, pgl, pal::CYAN, 1);
        }

        const int start_p = circuit_pot_page_ * 4;
        const int vis_n = std::clamp(total_pots - start_p, 0, 4);
        if (vis_n > 0) {
            const int area_x = 194, area_w = 582;
            const int slot_w = area_w / vis_n;
            const int knob_cy = 276;
            for (int i = 0; i < vis_n; ++i) {
                const int pi = start_p + i;
                const int cx = area_x + i * slot_w + slot_w / 2;
                const float v = (pi < 4)
                    ? engine_->slots[selected_slot_].p[pi].load(std::memory_order_relaxed)
                    : host.get_pot(pi);
                char vbuf[16];
                std::snprintf(vbuf, sizeof(vbuf), "%.0f%%", v * 100.0f);
                fb.draw_rotary_knob(cx, knob_cy, 30, v, pal::GREEN, host.pot_names[pi].c_str(), vbuf);

                if (pi < 4) {
                    AxisTarget tgt{selected_slot_, pi};
                    const bool is_x = (map_x_ == tgt);
                    const bool is_y = (map_y_ == tgt);
                    fb.fill_rect(cx - 46, knob_cy + 56, 42, 24, is_x ? pal::CYAN : pal::BG);
                    fb.stroke_rect(cx - 46, knob_cy + 56, 42, 24, is_x ? pal::CYAN : pal::BORDER);
                    fb.draw_text_centered(cx - 46, knob_cy + 56, 42, 24, "PAD X", is_x ? pal::BG : pal::MUTED, 1);

                    fb.fill_rect(cx + 4, knob_cy + 56, 42, 24, is_y ? pal::MAGENTA : pal::BG);
                    fb.stroke_rect(cx + 4, knob_cy + 56, 42, 24, is_y ? pal::MAGENTA : pal::BORDER);
                    fb.draw_text_centered(cx + 4, knob_cy + 56, 42, 24, "PAD Y", is_y ? pal::BG : pal::MUTED, 1);
                }
            }
        } else {
            fb.draw_text_centered(194, 260, 582, 40, "FIXED CIRCUIT (NO POTS) - TAP SCHEMATIC TO EDIT PARTS!",
                                  pal::MUTED, 1);
        }

        // Bottom Row: Live Switch Toggles + [OPEN LIVE SCHEMATIC EDITOR] button
        const int n_sw = std::min(host.switch_count, 3);
        for (int s = 0; s < n_sw; ++s) {
            const int th = host.get_switch(s);
            const int nth = std::max(2, host.switch_throws[s]);
            char slbl[32];
            std::snprintf(slbl, sizeof(slbl), "%s:%d/%d", host.switch_names[s].c_str(), th + 1, nth);
            fb.fill_rect(194 + s * 130, 372, 124, 38, th > 0 ? gfx::rgb(46, 36, 14) : pal::BG);
            fb.stroke_rect(194 + s * 130, 372, 124, 38, pal::AMBER, th > 0 ? 2 : 1);
            fb.draw_text_centered(194 + s * 130, 372, 124, 38, slbl, pal::AMBER, 1);
        }
        const int sx = 194 + n_sw * 130;
        const int sw = 582 - n_sw * 130;
        fb.fill_rect(sx, 372, sw, 38, gfx::rgb(12, 38, 48));
        fb.stroke_rect(sx, 372, sw, 38, pal::CYAN, 2);
        fb.draw_text_centered(sx, 372, sw, 38, "OPEN LIVE SCHEMATIC EDITOR >", pal::CYAN, 1);
    }

    const ModelBundle* bundle_ = nullptr;
    ModelBundle* mut_bundle_ = nullptr;
    PedalboardEngine* engine_ = nullptr;
    std::string rigs_path_ = "data_local/rigs.bin";

    Tab tab_ = TAB_PAD;
    Tab return_tab_ = TAB_PAD;
    PadMode pad_mode_ = MODE_XY;
    int selected_slot_ = 2;
    bool picking_effect_ = false;
    int picker_cat_ = 0;
    bool tuner_open_ = false;
    bool io_midi_open_ = false;
    bool cab_picker_open_ = false;
    int cab_picker_page_ = 0;
    bool reverb_picker_open_ = false;
    int reverb_picker_page_ = 0;
    bool rig_dirty_ = false;

    float tap_bpm_ = 120.0f;
    float tap_intervals_ms_[4] = {500.0f, 500.0f, 500.0f, 500.0f};
    int tap_interval_cnt_ = 0;
    bool tap_has_prev_ = false;
    std::chrono::steady_clock::time_point last_tap_time_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point beat_anchor_ = std::chrono::steady_clock::now();

    std::chrono::steady_clock::time_point last_knob_tap_time_ = std::chrono::steady_clock::now();
    AxisTarget last_knob_tap_target_{-99, -99};
    bool last_knob_tap_valid_ = false;
    CircuitSubMode circuit_submode_ = CIRCUIT_KNOBS;
    int circuit_browse_cat_ = LWDF_CAT_PEDAL;
    int circuit_browse_page_ = 0;
    int circuit_pot_page_ = 0;
    int drag_lwdf_pot_idx_ = 0;
    SchematicEditorView schematic_view_;

    AxisTarget map_x_{-1, 0};
    AxisTarget map_y_{-1, 1};

    DragMode active_drag_ = DRAG_NONE;
    AxisTarget drag_target_{-1, 0};
    int drag_start_y_ = 0;
    float drag_start_val_ = 0.0f;

    bool morph_mode_active_ = true;
    int selected_preset_ = 0;
    int bank_page_ = 0;
    int assign_corner_ = -1;
    AmpsSubMode amps_submode_ = AMPS_UMAP;
    CloneCaptureManager::CloneMode clone_mode_ = CloneCaptureManager::MODE_AUTO;
    UmapAmpView umap_view_;
    uint32_t corners_[4] = {0, 1, 2, 3};
    float morph_x_ = 0.15f;
    float morph_y_ = 0.15f;
    std::vector<float> z_cur_;

    RigSnapshot rig_presets_[NUM_RIG_PRESETS];
    int active_rig_idx_ = 0;
    bool save_rig_armed_ = false;

    RigSnapshot zones_[4];
    int active_zone_ = -1;
    bool capture_zone_armed_ = false;

    struct Pt { int x = -1, y = -1; };
    static constexpr int TRAIL_LEN = 20;
    Pt trail_[TRAIL_LEN] = {};
    int trail_head_ = 0;
};

} // namespace nam3::ui
