#pragma once
// Generative 2D PDE / Cellular Automata, Helmholtz Bowed-String Waveguide, and
// 20-Second Quantized Tap-Tempo Looper for NAM3 (Bare-Metal rsta2/circle Compatible).
// Zero heap allocations on the audio thread, deterministic CPU, native stereo L/R support!

#include "effects.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nam3 {

// ============================================================================
// 1. 2D Cellular Automata & Gray-Scott Reaction-Diffusion Spectral Sequencer
// ============================================================================
class CellularLifePedal {
public:
    enum Mode {
        MODE_GRAY_SCOTT = 0, // 2D Reaction-Diffusion PDE: du/dt = Du*L(u) - u*v^2 + F(1-u)
        MODE_GAME_LIFE  = 1, // Conway's 2D Cellular Automata stepped at musical rate
        MODE_WAVE_TANK  = 2  // 2D Damped Wave Equation PDE: d2u/dt2 = c^2 * L(u) - g * du/dt
    };

    static constexpr int GRID = 24;
    static constexpr int BANDS = 8;

    bool enabled = true;
    int mode = MODE_GRAY_SCOTT;
    float evolve = 0.50f;   // PDE feed/kill morph / step speed / wave speed
    float sens = 0.60f;     // Guitar transient seeding sensitivity
    float mix = 0.55f;      // Wet/dry blend
    float reso = 0.65f;     // Harmonic resonator Q / stereo shimmer depth

    // Lock-free 24x24 field snapshot for live 2D touchscreen visualizer!
    float viz_grid[GRID][GRID] = {};
    float band_activity[BANDS] = {};

    CellularLifePedal() { reset(); }

    void reset() noexcept {
        for (int y = 0; y < GRID; ++y) {
            for (int x = 0; x < GRID; ++x) {
                u_[y][x] = 1.0f;
                v_[y][x] = 0.0f;
                w_cur_[y][x] = 0.0f;
                w_prev_[y][x] = 0.0f;
                life_[y][x] = 0;
                viz_grid[y][x] = 0.0f;
            }
        }
        // Seed a small organic center drop so Gray-Scott / Wave Tank is alive immediately
        paint_cell(0.5f, 0.5f, 2);
        for (int b = 0; b < BANDS; ++b) {
            ic1_[b] = ic2_[b] = 0.0f;
            band_activity[b] = 0.0f;
            band_smooth_[b] = 0.0f;
        }
        env_fast_ = env_slow_ = 0.0f;
        step_acc_ = 0;
        last_mode_ = mode;
    }

    // Direct touchscreen finger painting onto the 2D PDE / Cellular Automata grid!
    void paint_cell(float nx, float ny, int radius = 2) noexcept {
        const int cx = std::clamp(static_cast<int>(nx * GRID), 1, GRID - 2);
        const int cy = std::clamp(static_cast<int>(ny * GRID), 1, GRID - 2);
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                if (dx * dx + dy * dy > radius * radius) continue;
                const int gx = (cx + dx + GRID) % GRID;
                const int gy = (cy + dy + GRID) % GRID;
                u_[gy][gx] = 0.50f;
                v_[gy][gx] = 0.35f;
                w_cur_[gy][gx] = 1.0f;
                life_[gy][gx] = 1;
            }
        }
    }

    inline void process_sample_stereo(float x, float& out_l, float& out_r, float sr = 48000.0f) noexcept {
        if (!enabled) { out_l = out_r = x; return; }
        if (mode != last_mode_) {
            last_mode_ = mode;
            paint_cell(0.5f, 0.5f, 2);
        }

        // Transient detector seeds live waves/cells from guitar pick attacks!
        const float ax = std::fabs(x);
        env_fast_ += ((ax > env_fast_) ? 0.04f : 0.002f) * (ax - env_fast_);
        env_slow_ += 0.00025f * (ax - env_slow_);
        if (env_fast_ > env_slow_ * (1.8f - sens * 0.65f) + 0.045f * (1.2f - sens) && seed_cd_ <= 0) {
            rng_ = rng_ * 1664525u + 1013904223u;
            const float rx = 0.15f + 0.70f * (static_cast<float>((rng_ >> 8) & 0xFFu) / 255.0f);
            const float ry = 0.15f + 0.70f * (static_cast<float>((rng_ >> 16) & 0xFFu) / 255.0f);
            paint_cell(rx, ry, 2);
            seed_cd_ = 3600; // ~75 ms cooldown
        }
        if (seed_cd_ > 0) --seed_cd_;

        // Step the 2D PDE / Cellular Automaton periodically (super cheap: ~0.3% CPU on Pi 4!)
        const int step_period = (mode == MODE_GAME_LIFE)
            ? static_cast<int>(sr / (2.0f + evolve * 14.0f)) // 2..16 Hz rhythmic steps
            : (mode == MODE_WAVE_TANK ? 240 : 180);         // ~200..266 Hz smooth PDE fluid updates
        if (++step_acc_ >= step_period) {
            step_acc_ = 0;
            step_field();
        }

        // 8-band stereo resonant spectral bank modulated by the 8 columns of the 2D grid!
        // Pentatonic / lush quartal voicing: E3, G3, A3, B3, D4, E4, G4, B4
        static constexpr float FREQS[BANDS] = {164.81f, 196.00f, 220.00f, 246.94f, 293.66f, 329.63f, 392.00f, 493.88f};
        static constexpr float PAN_L[BANDS] = {0.95f, 0.85f, 0.72f, 0.58f, 0.42f, 0.28f, 0.16f, 0.08f};
        static constexpr float PAN_R[BANDS] = {0.08f, 0.16f, 0.28f, 0.42f, 0.58f, 0.72f, 0.85f, 0.95f};

        const float q_val = 4.0f + reso * 22.0f;
        const float k_damp = 1.0f / q_val;
        float wl = 0.0f, wr = 0.0f;
        const float pitch_mul = 0.75f + evolve * 0.75f;
        for (int b = 0; b < BANDS; ++b) {
            band_smooth_[b] += 0.004f * (band_activity[b] - band_smooth_[b]);
            const float fc = std::clamp(FREQS[b] * pitch_mul, 80.0f, sr * 0.35f);
            const float g = std::tan(3.14159265f * fc / sr);
            const float a1 = 1.0f / (1.0f + g * (g + k_damp));
            const float a2 = g * a1;
            const float a3 = g * a2;
            const float v3 = x - ic2_[b];
            const float v1 = a1 * ic1_[b] + a2 * v3;
            const float v2 = ic2_[b] + a2 * ic1_[b] + a3 * v3;
            ic1_[b] = 2.0f * v1 - ic1_[b];
            ic2_[b] = 2.0f * v2 - ic2_[b];
            const float mod_v = v1 * (0.08f + 1.45f * band_smooth_[b]);
            wl += mod_v * PAN_L[b];
            wr += mod_v * PAN_R[b];
        }

        const float m = std::clamp(mix, 0.0f, 1.0f);
        out_l = x * (1.0f - 0.5f * m) + std::tanh(wl * 0.95f) * m;
        out_r = x * (1.0f - 0.5f * m) + std::tanh(wr * 0.95f) * m;
    }

private:
    void step_field() noexcept {
        if (mode == MODE_GRAY_SCOTT) {
            // Classic Gray-Scott Reaction-Diffusion PDE (Coral / Mitosis / Maze regimes!)
            const float F = 0.024f + evolve * 0.036f;
            const float k = 0.056f + evolve * 0.009f;
            const float Du = 0.18f, Dv = 0.09f;
            float un[GRID][GRID], vn[GRID][GRID];
            for (int y = 0; y < GRID; ++y) {
                const int ym = (y + GRID - 1) % GRID;
                const int yp = (y + 1) % GRID;
                for (int x = 0; x < GRID; ++x) {
                    const int xm = (x + GRID - 1) % GRID;
                    const int xp = (x + 1) % GRID;
                    const float u = u_[y][x], v = v_[y][x];
                    const float lu = 0.20f * (u_[ym][x] + u_[yp][x] + u_[y][xm] + u_[y][xp])
                                   + 0.05f * (u_[ym][xm] + u_[ym][xp] + u_[yp][xm] + u_[yp][xp]) - u;
                    const float lv = 0.20f * (v_[ym][x] + v_[yp][x] + v_[y][xm] + v_[y][xp])
                                   + 0.05f * (v_[ym][xm] + v_[ym][xp] + v_[yp][xm] + v_[yp][xp]) - v;
                    const float uvv = u * v * v;
                    un[y][x] = std::clamp(u + (Du * lu - uvv + F * (1.0f - u)), 0.0f, 1.0f);
                    vn[y][x] = std::clamp(v + (Dv * lv + uvv - (F + k) * v),     0.0f, 1.0f);
                }
            }
            float total_v = 0.0f;
            for (int y = 0; y < GRID; ++y) {
                for (int x = 0; x < GRID; ++x) {
                    u_[y][x] = un[y][x];
                    v_[y][x] = vn[y][x];
                    viz_grid[y][x] = std::clamp(v_[y][x] * 2.6f, 0.0f, 1.0f);
                    total_v += v_[y][x];
                }
            }
            if (total_v < 0.05f) paint_cell(0.5f, 0.5f, 2); // Auto-reseed if pattern extinguishes
        } else if (mode == MODE_GAME_LIFE) {
            uint8_t nxt[GRID][GRID];
            int alive = 0;
            for (int y = 0; y < GRID; ++y) {
                const int ym = (y + GRID - 1) % GRID;
                const int yp = (y + 1) % GRID;
                for (int x = 0; x < GRID; ++x) {
                    const int xm = (x + GRID - 1) % GRID;
                    const int xp = (x + 1) % GRID;
                    const int nb = life_[ym][xm] + life_[ym][x] + life_[ym][xp]
                                 + life_[y][xm]                 + life_[y][xp]
                                 + life_[yp][xm] + life_[yp][x] + life_[yp][xp];
                    const uint8_t st = life_[y][x];
                    nxt[y][x] = (st && (nb == 2 || nb == 3)) || (!st && nb == 3) ? 1 : 0;
                    alive += nxt[y][x];
                }
            }
            for (int y = 0; y < GRID; ++y) {
                for (int x = 0; x < GRID; ++x) {
                    life_[y][x] = nxt[y][x];
                    viz_grid[y][x] = nxt[y][x] ? 1.0f : (viz_grid[y][x] * 0.55f);
                }
            }
            if (alive < 5) paint_cell(0.5f, 0.5f, 2);
        } else {
            // 2D Damped Wave Equation PDE (FDTD Leapfrog!)
            const float c2 = 0.06f + evolve * 0.16f;
            const float damp = 0.965f;
            float wn[GRID][GRID];
            for (int y = 0; y < GRID; ++y) {
                const int ym = std::max(0, y - 1);
                const int yp = std::min(GRID - 1, y + 1);
                for (int x = 0; x < GRID; ++x) {
                    const int xm = std::max(0, x - 1);
                    const int xp = std::min(GRID - 1, x + 1);
                    const float lap = w_cur_[ym][x] + w_cur_[yp][x] + w_cur_[y][xm] + w_cur_[y][xp] - 4.0f * w_cur_[y][x];
                    wn[y][x] = std::clamp((2.0f * w_cur_[y][x] - w_prev_[y][x] + c2 * lap) * damp, -1.5f, 1.5f);
                }
            }
            for (int y = 0; y < GRID; ++y) {
                for (int x = 0; x < GRID; ++x) {
                    w_prev_[y][x] = w_cur_[y][x];
                    w_cur_[y][x] = wn[y][x];
                    viz_grid[y][x] = std::clamp(std::fabs(wn[y][x]) * 1.4f, 0.0f, 1.0f);
                }
            }
        }

        // Pool 24 columns into 8 spectral bands (3 columns per band)
        for (int b = 0; b < BANDS; ++b) {
            float acc = 0.0f;
            for (int y = 0; y < GRID; ++y) {
                for (int c = 0; c < 3; ++c) acc += viz_grid[y][b * 3 + c];
            }
            band_activity[b] = std::clamp(acc / (GRID * 3.0f) * 2.2f, 0.0f, 1.0f);
        }
    }

    float u_[GRID][GRID] = {}, v_[GRID][GRID] = {};
    float w_cur_[GRID][GRID] = {}, w_prev_[GRID][GRID] = {};
    uint8_t life_[GRID][GRID] = {};
    float ic1_[BANDS] = {}, ic2_[BANDS] = {};
    float band_smooth_[BANDS] = {};
    float env_fast_ = 0.0f, env_slow_ = 0.0f;
    int step_acc_ = 0;
    int seed_cd_ = 0;
    int last_mode_ = 0;
    uint32_t rng_ = 0x1234ABCDu;
};

// ============================================================================
// 2. Helmholtz Physical Bowed-String & EBow Waveguide (Stick-Slip Rosin ODE)
// ============================================================================
class BowedStringPedal {
public:
    enum Mode {
        MODE_VIOLIN = 0, // Bright bowed violin (octave-up harmonic richness)
        MODE_CELLO  = 1, // Deep resonant cello body + fundamental warmth
        MODE_EBOW   = 2, // Pure silky infinite magnetic EBow sustain
        MODE_GURDY  = 3  // Medieval Hurdy-Gurdy wheel + continuous fifth drone!
    };

    static constexpr int DLEN = 2048;
    static constexpr int DMASK = DLEN - 1;
    static constexpr int VIZ_N = 64;

    bool enabled = true;
    int mode = MODE_CELLO;
    float pressure = 0.55f; // Bow pressure / EBow magnetic force
    float velocity = 0.50f; // Bow velocity / Sustain bloom speed
    float mix = 0.65f;      // Wet/dry blend
    float tone = 0.60f;     // Body warmth / rosin brightness

    // Live 64-sample string displacement waveform + stick/slip state for UI!
    float viz_wave[VIZ_N] = {};
    float viz_stick = 0.0f;
    float viz_freq_hz = 164.8f;

    void reset() noexcept {
        std::memset(nut_line_, 0, sizeof(nut_line_));
        std::memset(bridge_line_, 0, sizeof(bridge_line_));
        std::memset(viz_wave, 0, sizeof(viz_wave));
        w_nut_ = w_br_ = 0;
        lp_z_ = 0.0f;
        body_ic1_ = body_ic2_ = 0.0f;
        env_ = 0.0f;
        f0_smooth_ = 164.8f;
        drone_ph_ = 0.0f;
        viz_cnt_ = 0;
        pitch_tracker_.reset();
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        pitch_tracker_.feed(x, sr);
        const float ax = std::fabs(x);
        env_ += ((ax > env_) ? 0.008f : 0.00035f) * (ax - env_);

        if (pitch_tracker_.pitched && pitch_tracker_.freq_hz >= 65.0f && pitch_tracker_.freq_hz <= 1100.0f) {
            const float target_f = (mode == MODE_VIOLIN) ? (pitch_tracker_.freq_hz * 2.0f) : pitch_tracker_.freq_hz;
            f0_smooth_ += 0.004f * (std::clamp(target_f, 65.0f, 1400.0f) - f0_smooth_);
        }
        viz_freq_hz = f0_smooth_;

        // Split fractional waveguide string around bow contact point (beta = 0.14..0.24 from bridge)
        const float total_delay = std::clamp(sr / f0_smooth_ - 1.5f, 24.0f, static_cast<float>(DLEN - 32));
        const float beta = (mode == MODE_VIOLIN) ? 0.13f : (mode == MODE_GURDY ? 0.16f : 0.22f);
        const float d_bridge = std::max(6.0f, total_delay * beta);
        const float d_nut    = std::max(12.0f, total_delay * (1.0f - beta));

        auto read_frac = [](const float* buf, int wp, float d) noexcept -> float {
            float rp = static_cast<float>(wp) - d;
            while (rp < 0.0f) rp += static_cast<float>(DLEN);
            const int i0 = static_cast<int>(rp) & DMASK;
            const int i1 = (i0 + 1) & DMASK;
            const float fr = rp - std::floor(rp);
            return buf[i0] + fr * (buf[i1] - buf[i0]);
        };

        const float v_nut_in = read_frac(nut_line_, w_nut_, d_nut);
        const float v_br_in  = read_frac(bridge_line_, w_br_, d_bridge);

        // String velocity at bow point
        const float v_str = v_nut_in + v_br_in;
        const float play_gate = std::clamp((env_ - 0.006f) * 32.0f, 0.0f, 1.0f);
        const float v_bow = (0.12f + velocity * 0.45f) * play_gate;
        const float dv = v_bow - v_str;

        // McIntyre-Woodhouse / Helmholtz nonlinear rosin stick-slip reflection curve!
        //   rho(dv) = 1 / (1 + |slope * dv + offset|^4)
        float bow_exc = 0.0f;
        if (mode == MODE_EBOW) {
            // Smooth sinusoidal magnetic feedback (zero rosin scrape!)
            bow_exc = std::tanh((v_str + x * 1.4f) * (1.15f + pressure * 1.3f)) * 0.18f * play_gate;
            viz_stick = play_gate;
        } else {
            const float slope = 2.8f + (1.0f - pressure) * 5.0f;
            const float mu_raw = std::clamp(1.0f / std::pow(std::fabs(slope * dv) + 0.72f, 4.0f), 0.01f, 0.98f);
            bow_exc = dv * mu_raw * (0.25f + pressure * 0.42f);
            viz_stick = mu_raw;
        }

        // Reflection at nut (-0.985) and damped reflection at bridge (frequency-dependent LPF)
        const float br_damp = 0.25f + tone * 0.62f;
        lp_z_ += br_damp * (v_br_in - lp_z_);
        const float refl_br = -0.975f * lp_z_;
        const float refl_nut = -0.985f * v_nut_in;

        const float to_nut = std::tanh(refl_br + bow_exc + x * 0.24f);
        const float to_br  = std::tanh(refl_nut + bow_exc + x * 0.24f);

        nut_line_[w_nut_] = to_nut;
        bridge_line_[w_br_] = to_br;
        w_nut_ = (w_nut_ + 1) & DMASK;
        w_br_  = (w_br_ + 1) & DMASK;

        float sig = (to_br - refl_br) * 0.85f;
        if (mode == MODE_GURDY) {
            // Add warm resonant fifth drone string (A2/E3 wheel drone!)
            drone_ph_ += (f0_smooth_ * 0.75f) / sr;
            if (drone_ph_ >= 1.0f) drone_ph_ -= 1.0f;
            const float saw = (2.0f * drone_ph_ - 1.0f);
            sig += saw * 0.14f * play_gate;
        }

        // Woody acoustic body formant resonator (~240 Hz cello / ~460 Hz violin)
        const float body_fc = (mode == MODE_VIOLIN) ? 480.0f : (mode == MODE_CELLO ? 220.0f : 320.0f);
        const float g = std::tan(3.14159265f * body_fc / sr);
        const float k = 0.35f;
        const float a1 = 1.0f / (1.0f + g * (g + k));
        const float a2 = g * a1;
        const float a3 = g * a2;
        const float v3 = sig - body_ic2_;
        const float v1 = a1 * body_ic1_ + a2 * v3;
        const float v2 = body_ic2_ + a2 * body_ic1_ + a3 * v3;
        body_ic1_ = 2.0f * v1 - body_ic1_;
        body_ic2_ = 2.0f * v2 - body_ic2_;
        const float wet = std::tanh((sig * 0.75f + v1 * 0.55f) * 1.15f);

        if ((++viz_cnt_ & 15) == 0) {
            const int idx = (viz_cnt_ >> 4) & (VIZ_N - 1);
            viz_wave[idx] = std::clamp(wet * 1.3f, -1.0f, 1.0f);
        }

        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - 0.65f * m) + wet * m;
    }

private:
    float nut_line_[DLEN] = {};
    float bridge_line_[DLEN] = {};
    int w_nut_ = 0, w_br_ = 0;
    float lp_z_ = 0.0f;
    float body_ic1_ = 0.0f, body_ic2_ = 0.0f;
    float env_ = 0.0f;
    float f0_smooth_ = 164.8f;
    float drone_ph_ = 0.0f;
    uint32_t viz_cnt_ = 0;
    GuitarPitchTracker pitch_tracker_;
};

// ============================================================================
// 3. 20-Second Quantized Tap-Tempo Looper (REC / PLAY / OVERDUB / UNDO / REV / 0.5x)
// ============================================================================
class TapLooperPedal {
public:
    enum State : int {
        ST_EMPTY   = 0,
        ST_RECORD  = 1,
        ST_PLAY    = 2,
        ST_OVERDUB = 3,
        ST_STOPPED = 4
    };
    enum Cmd : int {
        CMD_NONE       = 0,
        CMD_REC_PLAY   = 1, // Single-footswitch classic Boss/Ditto cycle: EMPTY->REC->PLAY->OVERDUB->PLAY
        CMD_STOP_PLAY  = 2, // Toggle STOPPED <-> PLAY
        CMD_UNDO       = 3, // Swap main loop with backup layer!
        CMD_CLEAR      = 4  // Erase loop cleanly
    };

    static constexpr int MAX_SAMPLES = 960000; // 20.0 seconds @ 48 kHz (3.84 MB)
    static constexpr int VIZ_BINS = 64;

    std::atomic<int> pending_cmd{CMD_NONE};
    std::atomic<int> state{ST_EMPTY};
    std::atomic<bool> reverse{false};
    std::atomic<bool> half_speed{false};
    std::atomic<bool> quantize_bpm{false};
    std::atomic<float> bpm{120.0f};
    std::atomic<float> loop_level{0.85f};
    std::atomic<float> overdub_fb{0.96f};
    std::atomic<float> tone{0.80f};
    std::atomic<bool> has_undo{false};
    std::atomic<float> play_norm{0.0f};
    std::atomic<float> loop_sec{0.0f};

    float viz_peaks[VIZ_BINS] = {};

    TapLooperPedal() {
        main_buf_.assign(MAX_SAMPLES, 0.0f);
        undo_buf_.assign(MAX_SAMPLES, 0.0f);
    }

    void trigger_cmd(int c) noexcept {
        pending_cmd.store(c, std::memory_order_release);
    }

    inline float process_sample(float x, bool enabled, float sr = 48000.0f) noexcept {
        // Consume UI / MIDI footswitch commands atomically at sample boundary
        const int cmd = pending_cmd.exchange(CMD_NONE, std::memory_order_acq_rel);
        if (cmd != CMD_NONE) handle_cmd(cmd, sr);

        if (!enabled) return x;

        const int st = state.load(std::memory_order_relaxed);
        if (st == ST_EMPTY || st == ST_STOPPED) {
            play_norm.store(0.0f, std::memory_order_relaxed);
            return x;
        }

        if (st == ST_RECORD) {
            if (rec_len_ < MAX_SAMPLES) {
                main_buf_[static_cast<size_t>(rec_len_)] = x;
                const int vb = std::min(VIZ_BINS - 1, (rec_len_ * VIZ_BINS) / std::max(1, rec_len_ + 1));
                viz_peaks[vb] = std::max(viz_peaks[vb], std::fabs(x));
                ++rec_len_;
                loop_sec.store(static_cast<float>(rec_len_) / sr, std::memory_order_relaxed);
                play_norm.store(static_cast<float>(rec_len_) / static_cast<float>(MAX_SAMPLES), std::memory_order_relaxed);
            } else {
                finish_record(sr);
            }
            return x;
        }

        // ST_PLAY or ST_OVERDUB
        if (loop_len_ <= 64) return x;
        const bool rev = reverse.load(std::memory_order_relaxed);
        const bool hlf = half_speed.load(std::memory_order_relaxed);
        const float rate = (hlf ? 0.5f : 1.0f) * (rev ? -1.0f : 1.0f);

        const int i0 = std::clamp(static_cast<int>(play_pos_), 0, loop_len_ - 1);
        const int i1 = (i0 + 1) % loop_len_;
        const float fr = play_pos_ - std::floor(play_pos_);
        float lp_samp = main_buf_[static_cast<size_t>(i0)] + fr * (main_buf_[static_cast<size_t>(i1)] - main_buf_[static_cast<size_t>(i0)]);

        if (st == ST_OVERDUB && !hlf) {
            const float fb = std::clamp(overdub_fb.load(std::memory_order_relaxed), 0.5f, 1.0f);
            main_buf_[static_cast<size_t>(i0)] = std::clamp(main_buf_[static_cast<size_t>(i0)] * fb + x, -2.5f, 2.5f);
            const int vb = (i0 * VIZ_BINS) / loop_len_;
            viz_peaks[vb] = std::max(viz_peaks[vb], std::fabs(main_buf_[static_cast<size_t>(i0)]));
        }

        play_pos_ += rate;
        if (play_pos_ >= static_cast<float>(loop_len_)) play_pos_ -= static_cast<float>(loop_len_);
        if (play_pos_ < 0.0f) play_pos_ += static_cast<float>(loop_len_);
        play_norm.store(play_pos_ / static_cast<float>(loop_len_), std::memory_order_relaxed);

        const float lp_a = 0.08f + std::clamp(tone.load(std::memory_order_relaxed), 0.0f, 1.0f) * 0.88f;
        lp_z_ += lp_a * (lp_samp - lp_z_);

        const float lv = std::clamp(loop_level.load(std::memory_order_relaxed), 0.0f, 1.4f);
        return x + lp_z_ * lv;
    }

private:
    void finish_record(float sr) noexcept {
        int len = std::max(2400, rec_len_);
        // Optional Tap-Tempo beat quantization: snap length cleanly to nearest whole beat!
        if (quantize_bpm.load(std::memory_order_relaxed)) {
            const float beat_samps = sr * (60.0f / std::clamp(bpm.load(std::memory_order_relaxed), 40.0f, 240.0f));
            const int beats = std::max(1, static_cast<int>(std::round(static_cast<float>(len) / beat_samps)));
            const int qlen = std::clamp(static_cast<int>(std::round(beats * beat_samps)), 2400, MAX_SAMPLES);
            if (qlen > len) {
                std::fill(main_buf_.begin() + len, main_buf_.begin() + qlen, 0.0f);
            }
            len = qlen;
        }
        // Apply 3 ms click-free edge crossfade at loop seam!
        const int fade = std::min(144, len / 8);
        for (int i = 0; i < fade; ++i) {
            const float g = static_cast<float>(i) / static_cast<float>(fade);
            main_buf_[static_cast<size_t>(i)] *= g;
            main_buf_[static_cast<size_t>(len - 1 - i)] *= g;
        }
        loop_len_ = len;
        play_pos_ = 0.0f;
        loop_sec.store(static_cast<float>(loop_len_) / sr, std::memory_order_relaxed);
        rebuild_viz_peaks();
        state.store(ST_PLAY, std::memory_order_relaxed);
    }

    void rebuild_viz_peaks() noexcept {
        std::memset(viz_peaks, 0, sizeof(viz_peaks));
        if (loop_len_ <= 0) return;
        const int step = std::max(1, loop_len_ / (VIZ_BINS * 16));
        for (int i = 0; i < loop_len_; i += step) {
            const int b = std::min(VIZ_BINS - 1, (i * VIZ_BINS) / loop_len_);
            viz_peaks[b] = std::max(viz_peaks[b], std::fabs(main_buf_[static_cast<size_t>(i)]));
        }
    }

    void handle_cmd(int cmd, float sr) noexcept {
        const int st = state.load(std::memory_order_relaxed);
        if (cmd == CMD_CLEAR) {
            loop_len_ = 0;
            rec_len_ = 0;
            play_pos_ = 0.0f;
            has_undo.store(false, std::memory_order_relaxed);
            loop_sec.store(0.0f, std::memory_order_relaxed);
            play_norm.store(0.0f, std::memory_order_relaxed);
            std::memset(viz_peaks, 0, sizeof(viz_peaks));
            state.store(ST_EMPTY, std::memory_order_relaxed);
            return;
        }
        if (cmd == CMD_STOP_PLAY) {
            if (st == ST_PLAY || st == ST_OVERDUB) state.store(ST_STOPPED, std::memory_order_relaxed);
            else if (st == ST_RECORD) finish_record(sr);
            else if (st == ST_STOPPED && loop_len_ > 0) { play_pos_ = 0.0f; state.store(ST_PLAY, std::memory_order_relaxed); }
            return;
        }
        if (cmd == CMD_UNDO) {
            if (has_undo.load(std::memory_order_relaxed) && loop_len_ > 0) {
                for (int i = 0; i < loop_len_; ++i) std::swap(main_buf_[static_cast<size_t>(i)], undo_buf_[static_cast<size_t>(i)]);
                rebuild_viz_peaks();
                state.store(ST_PLAY, std::memory_order_relaxed);
            }
            return;
        }
        if (cmd == CMD_REC_PLAY) {
            if (st == ST_EMPTY) {
                rec_len_ = 0;
                has_undo.store(false, std::memory_order_relaxed);
                std::memset(viz_peaks, 0, sizeof(viz_peaks));
                state.store(ST_RECORD, std::memory_order_relaxed);
            } else if (st == ST_RECORD) {
                finish_record(sr);
            } else if (st == ST_PLAY) {
                // Save undo snapshot before overdubbing!
                if (loop_len_ > 0) {
                    std::memcpy(undo_buf_.data(), main_buf_.data(), static_cast<size_t>(loop_len_) * sizeof(float));
                    has_undo.store(true, std::memory_order_relaxed);
                }
                state.store(ST_OVERDUB, std::memory_order_relaxed);
            } else if (st == ST_OVERDUB) {
                state.store(ST_PLAY, std::memory_order_relaxed);
            } else if (st == ST_STOPPED && loop_len_ > 0) {
                play_pos_ = 0.0f;
                state.store(ST_PLAY, std::memory_order_relaxed);
            }
        }
    }

    std::vector<float> main_buf_;
    std::vector<float> undo_buf_;
    int loop_len_ = 0;
    int rec_len_ = 0;
    float play_pos_ = 0.0f;
    float lp_z_ = 0.0f;
};

} // namespace nam3
