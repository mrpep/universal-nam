#pragma once
// Zero-Dependency Bare-Metal MIDI 1.0 Router, Expression Pedal Engine & 1-Tap MIDI Learn!
// Pre-configured with a Livtra Nexfoot Factory Profile + persistent save/load (`data_local/midi_map.bin`).
// Works identically over USB-MIDI on Linux (`/dev/snd/midiC*D*`), WebSocket MIDI, and bare-metal `rsta2/circle`!

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace nam3 {

enum MidiMsgKind : uint8_t {
    MIDI_KIND_NONE = 0,
    MIDI_KIND_CC   = 1, // Control Change (0xB0)
    MIDI_KIND_PC   = 2, // Program Change (0xC0)
    MIDI_KIND_NOTE = 3  // Note On (0x90)
};

enum MidiAction : uint8_t {
    MIDI_ACT_NONE            = 0,
    MIDI_ACT_RIG_PREV        = 1,
    MIDI_ACT_RIG_NEXT        = 2,
    MIDI_ACT_RIG_PC          = 3, // Program Change direct rig # (0..11)
    MIDI_ACT_TAP_TEMPO       = 4,
    MIDI_ACT_TUNER_TOGGLE    = 5,
    MIDI_ACT_SLOT_TOGGLE     = 6, // Toggle bypass of slot `slot`
    MIDI_ACT_CLOUD_FREEZE    = 7, // Toggle Freeze on any active SLOT_CLOUD
    MIDI_ACT_LOOPER_REC_PLAY = 8,
    MIDI_ACT_LOOPER_STOP     = 9,
    MIDI_ACT_LOOPER_UNDO     = 10,
    MIDI_ACT_PARAM_CC        = 11, // Continuous Expression/CC -> (slot, param); slot=-1 = AMP MORPH X/Y!
    MIDI_ACT_PAD_X           = 12, // Expression Pedal -> Current PAD X target!
    MIDI_ACT_PAD_Y           = 13  // Expression Pedal -> Current PAD Y target!
};

struct MidiBinding {
    uint8_t kind = MIDI_KIND_NONE;
    uint8_t number = 0; // CC# / Note# (ignored for MIDI_ACT_RIG_PC)
    uint8_t action = MIDI_ACT_NONE;
    uint8_t flags = 0;
    int8_t  slot = -1;
    int8_t  param = 0;
    uint8_t pad0 = 0, pad1 = 0;
};

struct MidiEvent {
    uint8_t kind = MIDI_KIND_NONE;
    uint8_t channel = 0;
    uint8_t data1 = 0;
    uint8_t data2 = 0;
};

// Lock-free SPSC queue for passing raw MIDI events from USB/UART/Web thread -> UI/Engine thread!
class MidiEventQueue {
public:
    static constexpr int CAP = 64;
    static constexpr int MASK = CAP - 1;

    bool push(const MidiEvent& ev) noexcept {
        const int w = w_.load(std::memory_order_relaxed);
        const int nw = (w + 1) & MASK;
        if (nw == r_.load(std::memory_order_acquire)) return false;
        buf_[w] = ev;
        w_.store(nw, std::memory_order_release);
        return true;
    }

    bool pop(MidiEvent& out) noexcept {
        const int r = r_.load(std::memory_order_relaxed);
        if (r == w_.load(std::memory_order_acquire)) return false;
        out = buf_[r];
        r_.store((r + 1) & MASK, std::memory_order_release);
        return true;
    }

    // Parse raw MIDI 1.0 byte stream (supports running status!)
    void feed_bytes(const uint8_t* data, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) {
            const uint8_t b = data[i];
            if (b >= 0xF8u) continue; // Ignore realtime clock/active-sensing
            if (b & 0x80u) {
                status_ = b;
                d_idx_ = 0;
                const uint8_t hi = b & 0xF0u;
                expected_ = (hi == 0xC0u || hi == 0xD0u) ? 1 : ((hi >= 0x80u && hi <= 0xE0u) ? 2 : 0);
                continue;
            }
            if (expected_ == 0) continue;
            d_[d_idx_++] = b;
            if (d_idx_ >= expected_) {
                d_idx_ = 0;
                const uint8_t hi = status_ & 0xF0u;
                const uint8_t ch = status_ & 0x0Fu;
                if (hi == 0xB0u)      push({MIDI_KIND_CC, ch, d_[0], d_[1]});
                else if (hi == 0xC0u) push({MIDI_KIND_PC, ch, d_[0], 127});
                else if (hi == 0x90u && d_[1] > 0) push({MIDI_KIND_NOTE, ch, d_[0], d_[1]});
            }
        }
    }

private:
    MidiEvent buf_[CAP] = {};
    std::atomic<int> w_{0};
    std::atomic<int> r_{0};
    uint8_t status_ = 0;
    uint8_t d_[2] = {};
    int d_idx_ = 0;
    int expected_ = 0;
};

class MidiRouter {
public:
    static constexpr uint32_t MAGIC = 0x4D494431u; // "MID1"
    static constexpr int MAX_BINDINGS = 24;

    MidiBinding bindings[MAX_BINDINGS] = {};
    int num_bindings = 0;

    // 1-Tap MIDI Learn State
    bool learn_armed = false;
    MidiBinding learn_target{};
    std::string last_status = "LIVTRA NEXFOOT PROFILE READY";

    MidiRouter() { load_nexfoot_defaults(); }

    void load_nexfoot_defaults() noexcept {
        num_bindings = 0;
        auto add = [&](uint8_t kind, uint8_t num, uint8_t act, int8_t sl = -1, int8_t pr = 0) {
            if (num_bindings >= MAX_BINDINGS) return;
            bindings[num_bindings++] = {kind, num, act, 0, sl, pr, 0, 0};
        };
        // Standard Livtra Nexfoot 4-Switch + EXP + Bank PC default mapping!
        add(MIDI_KIND_PC, 0,  MIDI_ACT_RIG_PC);          // Any PC 0..11 loads Rig #1..#12
        add(MIDI_KIND_CC, 20, MIDI_ACT_RIG_PREV);        // SW1: Prev Rig
        add(MIDI_KIND_CC, 21, MIDI_ACT_RIG_NEXT);        // SW2: Next Rig
        add(MIDI_KIND_CC, 22, MIDI_ACT_TAP_TEMPO);       // SW3: Tap Tempo
        add(MIDI_KIND_CC, 23, MIDI_ACT_LOOPER_REC_PLAY); // SW4: Looper Rec/Play/Dub
        add(MIDI_KIND_CC, 24, MIDI_ACT_LOOPER_STOP);     // SW5 / Long: Looper Stop
        add(MIDI_KIND_CC, 25, MIDI_ACT_LOOPER_UNDO);     // SW6: Looper Undo
        add(MIDI_KIND_CC, 26, MIDI_ACT_CLOUD_FREEZE);    // SW7: Granular Freeze
        add(MIDI_KIND_CC, 27, MIDI_ACT_TUNER_TOGGLE);    // SW8: Stage Tuner
        add(MIDI_KIND_CC, 11, MIDI_ACT_PAD_X);           // EXP1 (CC #11): Kaoss PAD X!
        add(MIDI_KIND_CC, 1,  MIDI_ACT_PAD_Y);           // EXP2 / ModWheel (CC #1): Kaoss PAD Y!
        last_status = "LIVTRA NEXFOOT DEFAULT MAP";
    }

    void arm_learn(uint8_t action, int8_t slot = -1, int8_t param = 0) {
        learn_armed = true;
        learn_target = {MIDI_KIND_NONE, 0, action, 0, slot, param, 0, 0};
        char buf[64];
        std::snprintf(buf, sizeof(buf), "LEARNING %s... MOVE MIDI CTRL!", action_name(action));
        last_status = buf;
    }

    bool consume_learn(const MidiEvent& ev, const char* save_path = nullptr) {
        if (!learn_armed) return false;
        learn_target.kind = ev.kind;
        learn_target.number = ev.data1;
        // Replace existing binding with same action+slot+param, or append
        int dst = -1;
        for (int i = 0; i < num_bindings; ++i) {
            if (bindings[i].action == learn_target.action &&
                bindings[i].slot == learn_target.slot &&
                bindings[i].param == learn_target.param) {
                dst = i;
                break;
            }
        }
        if (dst < 0 && num_bindings < MAX_BINDINGS) dst = num_bindings++;
        if (dst >= 0) bindings[dst] = learn_target;
        learn_armed = false;

        char buf[72];
        std::snprintf(buf, sizeof(buf), "LEARNED: %s #%u -> %s",
                      ev.kind == MIDI_KIND_CC ? "CC" : (ev.kind == MIDI_KIND_PC ? "PC" : "NOTE"),
                      ev.data1, action_name(learn_target.action));
        last_status = buf;
        if (save_path) save_to_disk(save_path);
        return true;
    }

    void save_to_disk(const char* path) const {
        if (!path) return;
        std::FILE* f = std::fopen(path, "wb");
        if (!f) return;
        const uint32_t magic = MAGIC;
        const uint32_t cnt = static_cast<uint32_t>(num_bindings);
        std::fwrite(&magic, sizeof(uint32_t), 1, f);
        std::fwrite(&cnt, sizeof(uint32_t), 1, f);
        std::fwrite(bindings, sizeof(MidiBinding), cnt, f);
        std::fclose(f);
    }

    void load_from_disk(const char* path) {
        if (!path) return;
        std::FILE* f = std::fopen(path, "rb");
        if (!f) return;
        uint32_t magic = 0, cnt = 0;
        if (std::fread(&magic, sizeof(uint32_t), 1, f) == 1 &&
            std::fread(&cnt, sizeof(uint32_t), 1, f) == 1 &&
            magic == MAGIC && cnt <= MAX_BINDINGS) {
            if (std::fread(bindings, sizeof(MidiBinding), cnt, f) == cnt) {
                num_bindings = static_cast<int>(cnt);
                last_status = "LOADED CUSTOM MIDI MAP";
            }
        }
        std::fclose(f);
    }

    static const char* action_name(uint8_t act) noexcept {
        switch (act) {
            case MIDI_ACT_RIG_PREV:        return "RIG PREV";
            case MIDI_ACT_RIG_NEXT:        return "RIG NEXT";
            case MIDI_ACT_RIG_PC:          return "RIG SELECT (PC)";
            case MIDI_ACT_TAP_TEMPO:       return "TAP TEMPO";
            case MIDI_ACT_TUNER_TOGGLE:    return "STAGE TUNER";
            case MIDI_ACT_SLOT_TOGGLE:     return "SLOT BYPASS";
            case MIDI_ACT_CLOUD_FREEZE:    return "CLOUD FREEZE";
            case MIDI_ACT_LOOPER_REC_PLAY: return "LOOPER REC/PLAY";
            case MIDI_ACT_LOOPER_STOP:     return "LOOPER STOP";
            case MIDI_ACT_LOOPER_UNDO:     return "LOOPER UNDO";
            case MIDI_ACT_PARAM_CC:        return "KNOB / EXP CC";
            case MIDI_ACT_PAD_X:           return "EXP -> PAD X";
            case MIDI_ACT_PAD_Y:           return "EXP -> PAD Y";
            default:                       return "UNASSIGNED";
        }
    }
};

} // namespace nam3
