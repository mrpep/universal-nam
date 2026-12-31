#pragma once
// Innovative & Boutique Guitar DSP Effects for NAM3 (Bare-Metal rsta2/circle Compatible):
// Zero heap allocations on the audio thread, zero external libraries, deterministic O(N) CPU.
//
// Includes 6 powerhouse modules + lock-free real-time visualization telemetry:
//   1. StudioCompressorPedal   (Optical LA-2A / FET 1176 / VCA Punch + live GR meter)
//   2. ShimmerReverbPedal      (8-line Hadamard FDN with internal +12/+7/-12st pitch-feedback!)
//   3. GranularCloudPedal      (3.0s 8-grain micro-looper with FREEZE latch + reverse/octave/scatter)
//   4. ChaosPhysicsPedal       (Real-time RK4 Differential Equations Lab:
//                               - Mode 0: Driven Duffing Double-Well Oscillator  x''+dx'+ax+bx^3=g*u(t)
//                               - Mode 1: Guitar-Coupled 3D Lorenz Attractor     (sigma, rho, beta)
//                               - Mode 2: Pitch-Tracked Van der Pol Feedback     x''-mu(1-x^2)x'+w0^2 x=g*u(t)
//                               - Mode 3: 8-Voice Kuramoto Synchronizing Swarm   dth_i/dt = w_i + (K/8) sum sin(th_j-th_i)
//                               + Lock-free 128-point live Phase-Space Trajectory ring buffer!)
//   5. ModalResonatorPedal     (16-mode coupled 2nd-order physical resonator bank:
//                               Steel Plate / Singing Bowl / Glass Harp / Sympathetic Sitar / Cello Body)
//   6. SpectralFormantPedal    (Zero-latency 2D Vowel Formant Morph A-E-I-O-U + 512-pt STFT
//                               Spectral Blur / Crystal Top-K / Robot Vocoder / Spectral Freeze!)

#include "effects.hpp"
#include "ir_reverb.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nam3 {

// ============================================================================
// 1. Studio Optical / FET / VCA Compressor
// ============================================================================
class StudioCompressorPedal {
public:
    enum Mode { MODE_OPTO = 0, MODE_FET = 1, MODE_VCA = 2 };

    bool enabled = true;
    int mode = MODE_OPTO;
    float threshold_db = -24.0f; // -48 .. -4 dB
    float ratio = 4.0f;          // 1.5 .. 16.0
    float release_ms = 140.0f;   // 20 .. 600 ms
    float makeup_db = 6.0f;      // 0 .. 20 dB
    float last_gr_db = 0.0f;     // <= 0.0 dB for live VU meter

    void reset() noexcept {
        env_ = 0.0f;
        gr_s_ = 0.0f;
        last_gr_db = 0.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) { last_gr_db = 0.0f; return x; }
        const float atk_ms = (mode == MODE_FET) ? 0.6f : (mode == MODE_VCA ? 4.0f : 12.0f);
        const float rel_eff = (mode == MODE_OPTO) ? (release_ms * 1.45f) : release_ms;
        const float a_atk = 1.0f - std::exp(-1.0f / std::max(1.0f, atk_ms * 0.001f * sr));
        const float a_rel = 1.0f - std::exp(-1.0f / std::max(1.0f, rel_eff * 0.001f * sr));

        const float ax = std::fabs(x) + 1e-9f;
        const float c = (ax > env_) ? a_atk : a_rel;
        env_ += c * (ax - env_);

        const float env_db = 20.0f * std::log10(env_ + 1e-7f);
        const float knee = (mode == MODE_OPTO) ? 8.0f : (mode == MODE_VCA ? 4.0f : 2.0f);
        const float over = env_db - threshold_db;
        float gr_db = 0.0f;
        if (over > -knee * 0.5f) {
            const float slope = 1.0f - 1.0f / std::max(1.1f, ratio);
            if (over >= knee * 0.5f) {
                gr_db = -over * slope;
            } else {
                const float t = (over + knee * 0.5f) / knee;
                gr_db = -0.5f * knee * t * t * slope;
            }
        }
        gr_db = std::clamp(gr_db, -28.0f, 0.0f);
        gr_s_ += 0.08f * (gr_db - gr_s_);
        last_gr_db = gr_s_;

        const float total_db = gr_s_ + makeup_db;
        const float g = std::pow(10.0f, total_db * 0.05f);
        float y = x * g;
        // Subtle transformer/FET warmth when driven hard
        if (mode == MODE_FET) y = std::tanh(y * 1.15f) * 0.92f;
        return y;
    }

private:
    float env_ = 0.0f;
    float gr_s_ = 0.0f;
};

// ============================================================================
// 2. Shimmer Pitch-Feedback FDN Reverb (BigSky / Blackhole Style)
// ============================================================================
class ShimmerReverbPedal {
public:
    enum Mode {
        MODE_OCT_UP = 0,   // Classic +12st angelic shimmer
        MODE_FIFTH  = 1,   // +7st fifth cathedral bloom
        MODE_DUAL   = 2,   // +12st + +7st orchestral choir
        MODE_SUB    = 3,   // -12st dark abyssal organ shimmer
        MODE_BLACKHOLE = 4 // Massive modulated non-linear wash + gentle +12st sparkle
    };

    bool enabled = true;
    int mode = MODE_OCT_UP;
    float decay = 0.78f;    // 0 .. 1
    float shimmer = 0.55f;  // 0 .. 1 (pitch-shift injection into feedback loop)
    float mix = 0.42f;      // 0 .. 1
    float damp = 0.45f;     // 0 (bright) .. 1 (warm dark)

    void reset() noexcept {
        for (int i = 0; i < 8; ++i) {
            std::memset(dline_[i], 0, sizeof(dline_[i]));
            widx_[i] = 0;
            lp_[i] = 0.0f;
        }
        std::memset(ap1_, 0, sizeof(ap1_));
        std::memset(ap2_, 0, sizeof(ap2_));
        ap1_i_ = ap2_i_ = 0;
        ps1_.reset();
        ps2_.reset();
        lfo_ph_ = 0.0f;
        hp_z_ = hp_x_ = 0.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        // Input allpass diffusion smear
        float s = ap_step(ap1_, AP1_LEN, ap1_i_, x, 0.55f);
        s = ap_step(ap2_, AP2_LEN, ap2_i_, s, 0.55f);

        lfo_ph_ += (mode == MODE_BLACKHOLE ? 0.45f : 0.22f) / sr;
        if (lfo_ph_ >= 1.0f) lfo_ph_ -= 1.0f;
        const float mod = std::sin(6.2831853f * lfo_ph_);

        const float fb = (mode == MODE_BLACKHOLE)
            ? (0.58f + decay * 0.37f)
            : (0.48f + decay * 0.46f);
        const float lp_c = 0.14f + (1.0f - std::clamp(damp, 0.0f, 1.0f)) * 0.62f;

        // Read 8 prime-length delay lines with gentle modulation
        float v[8];
        float tank_sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const float m = ((i & 1) ? mod : -mod) * (mode == MODE_BLACKHOLE ? 14.0f : 5.0f);
            const int dl = LENS[i];
            float rpos = static_cast<float>(widx_[i]) - static_cast<float>(dl) + m;
            while (rpos < 0.0f) rpos += static_cast<float>(MAX_DL);
            while (rpos >= static_cast<float>(MAX_DL)) rpos -= static_cast<float>(MAX_DL);
            const int i0 = static_cast<int>(rpos);
            const int i1 = (i0 + 1) & (MAX_DL - 1);
            const float fr = rpos - static_cast<float>(i0);
            const float raw = dline_[i][i0] + fr * (dline_[i][i1] - dline_[i][i0]);
            lp_[i] += lp_c * (raw - lp_[i]);
            v[i] = lp_[i];
            tank_sum += v[i];
        }

        // Pitch-shift tank sum inside feedback loop!
        const float tank_mono = tank_sum * 0.25f;
        float shim_sig = 0.0f;
        if (mode == MODE_OCT_UP) {
            shim_sig = ps1_.process_sample(tank_mono, 2.0f);
        } else if (mode == MODE_FIFTH) {
            shim_sig = ps1_.process_sample(tank_mono, 1.498307f);
        } else if (mode == MODE_DUAL) {
            shim_sig = 0.58f * ps1_.process_sample(tank_mono, 2.0f)
                     + 0.48f * ps2_.process_sample(tank_mono, 1.498307f);
        } else if (mode == MODE_SUB) {
            shim_sig = ps1_.process_sample(tank_mono, 0.5f);
        } else {
            // Blackhole: detuned wide chorus + subtle shimmer halo
            shim_sig = 0.65f * ps1_.process_sample(tank_mono, 2.0f)
                     + 0.40f * ps2_.process_sample(tank_mono, 1.007f);
        }

        // Fast 8x8 Walsh-Hadamard orthogonal mixing matrix (O(N log N), 1/sqrt(8) = 0.35355)
        float a[8];
        for (int i = 0; i < 8; i += 2) { a[i] = v[i] + v[i + 1]; a[i + 1] = v[i] - v[i + 1]; }
        float b[8];
        for (int i = 0; i < 8; i += 4) {
            b[i] = a[i] + a[i + 2]; b[i + 1] = a[i + 1] + a[i + 3];
            b[i + 2] = a[i] - a[i + 2]; b[i + 3] = a[i + 1] - a[i + 3];
        }
        float h[8];
        for (int i = 0; i < 4; ++i) {
            h[i]     = (b[i] + b[i + 4]) * 0.353553f;
            h[i + 4] = (b[i] - b[i + 4]) * 0.353553f;
        }

        const float sh_amt = std::clamp(shimmer, 0.0f, 1.0f) * 0.52f;
        for (int i = 0; i < 8; ++i) {
            const float sign = (i & 1) ? -1.0f : 1.0f;
            const float inj = s * (0.28f * sign) + shim_sig * (sh_amt * sign);
            const float nxt = std::tanh(h[i] * fb + inj); // Soft ceiling keeps infinite shimmer musical!
            dline_[i][widx_[i]] = nxt;
            widx_[i] = (widx_[i] + 1) & (MAX_DL - 1);
        }

        float wet = (v[0] - v[1] + v[2] - v[3] + v[4] - v[5] + v[6] - v[7]) * 0.34f;
        // Gentle console HPF (~120 Hz) keeps low-end from muddying
        const float hp = 0.985f * (hp_z_ + wet - hp_x_);
        hp_x_ = wet;
        hp_z_ = hp;

        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - 0.5f * m) + hp * m;
    }

private:
    static constexpr int MAX_DL = 4096;
    static constexpr int LENS[8] = {1277, 1559, 1877, 2141, 2473, 2819, 3187, 3557};
    static constexpr int AP1_LEN = 347;
    static constexpr int AP2_LEN = 521;

    static inline float ap_step(float* buf, int len, int& idx, float x, float g) noexcept {
        const float d = buf[idx];
        const float y = -g * x + d;
        buf[idx] = x + g * y;
        if (++idx >= len) idx = 0;
        return y;
    }

    // Lush dual-tap crossfading granular pitch voice tailored for cathedral shimmer tails
    struct ShimmerPitchVoice {
        static constexpr int BLEN = 4096;
        static constexpr int BMASK = BLEN - 1;
        static constexpr float WIN = 2048.0f; // ~42.7 ms smooth grain window
        float buf[BLEN] = {};
        int wp = 0;
        float ph = 0.0f;

        void reset() noexcept {
            std::memset(buf, 0, sizeof(buf));
            wp = 0;
            ph = 0.0f;
        }
        inline float read_lin(float delay) const noexcept {
            float rp = static_cast<float>(wp) - delay;
            while (rp < 0.0f) rp += static_cast<float>(BLEN);
            const int i0 = static_cast<int>(rp) & BMASK;
            const int i1 = (i0 + 1) & BMASK;
            const float fr = rp - std::floor(rp);
            return buf[i0] + fr * (buf[i1] - buf[i0]);
        }
        inline float process_sample(float x, float ratio) noexcept {
            buf[wp] = x;
            wp = (wp + 1) & BMASK;
            ph += (1.0f - ratio) / WIN;
            ph -= std::floor(ph);
            const float ph2 = ph + 0.5f - std::floor(ph + 0.5f);
            const float w1 = 0.5f - 0.5f * std::cos(6.2831853f * ph);
            const float w2 = 0.5f - 0.5f * std::cos(6.2831853f * ph2);
            return read_lin(ph * WIN + 8.0f) * w1 + read_lin(ph2 * WIN + 8.0f) * w2;
        }
    };

    float dline_[8][MAX_DL] = {};
    int widx_[8] = {};
    float lp_[8] = {};
    float ap1_[AP1_LEN] = {};
    float ap2_[AP2_LEN] = {};
    int ap1_i_ = 0, ap2_i_ = 0;
    ShimmerPitchVoice ps1_, ps2_;
    float lfo_ph_ = 0.0f;
    float hp_z_ = 0.0f, hp_x_ = 0.0f;
};

// ============================================================================
// 3. Granular Micro-Looper & Chord Freeze ("MOOD / Microcosm" Cloud)
// ============================================================================
class GranularCloudPedal {
public:
    enum Mode {
        MODE_CLOUD_OCT = 0, // Lush mix of unison + octave-up angelic grains
        MODE_REVERSE   = 1, // Dreamy backwards tape micro-grains
        MODE_FIFTHS    = 2, // Unison + 5th + octave harmonic cloud
        MODE_HALF_SPD  = 3, // Slow tape-stretch octave-down ambient bed
        MODE_SCATTER   = 4  // Playful randomized micro-stutter & pitch sparkle
    };

    static constexpr int BUF_LEN = 131072; // ~2.73 seconds @ 48 kHz (power of 2)
    static constexpr int BUF_MASK = BUF_LEN - 1;
    static constexpr int NUM_GRAINS = 8;

    bool enabled = true;
    bool freeze = false;
    int mode = MODE_CLOUD_OCT;
    float grain_size = 0.45f; // 40 ms .. 420 ms
    float density = 0.65f;    // Grain spawn overlap rate
    float mix = 0.45f;        // 0 .. 1
    float tone = 0.65f;       // LPF warmth/sparkle

    // Live UI Telemetry for Circular Cloud Visualizer
    struct VizState {
        float write_norm = 0.0f;
        float grain_pos[NUM_GRAINS] = {};
        float grain_env[NUM_GRAINS] = {};
        float grain_pitch[NUM_GRAINS] = {};
    };
    VizState viz;

    void reset() noexcept {
        std::memset(buf_, 0, sizeof(buf_));
        wptr_ = 0;
        spawn_timer_ = 0;
        lp_z_ = 0.0f;
        for (int i = 0; i < NUM_GRAINS; ++i) grains_[i] = Grain{};
        viz = VizState{};
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        if (!freeze) {
            buf_[wptr_] = x;
            wptr_ = (wptr_ + 1) & BUF_MASK;
        }

        const int g_len = static_cast<int>((0.045f + grain_size * 0.36f) * sr);
        const int spawn_gap = std::max(256, static_cast<int>(g_len / (1.5f + density * 5.5f)));
        if (--spawn_timer_ <= 0) {
            spawn_grain(g_len);
            spawn_timer_ = spawn_gap;
        }

        float sum = 0.0f;
        float wsum = 0.35f;
        for (int i = 0; i < NUM_GRAINS; ++i) {
            auto& g = grains_[i];
            if (!g.active) {
                viz.grain_env[i] = 0.0f;
                continue;
            }
            const float ph = static_cast<float>(g.age) / static_cast<float>(g.len);
            // Fast Hann window: 0.5 * (1 - cos(2*pi*ph))
            const float win = 0.5f - 0.5f * std::cos(6.2831853f * ph);
            const int i0 = static_cast<int>(g.pos) & BUF_MASK;
            const int i1 = (i0 + 1) & BUF_MASK;
            const float fr = g.pos - std::floor(g.pos);
            const float samp = buf_[i0] + fr * (buf_[i1] - buf_[i0]);
            sum += samp * win;
            wsum += win * 0.45f;

            g.pos += g.rate;
            if (g.pos < 0.0f) g.pos += static_cast<float>(BUF_LEN);
            if (g.pos >= static_cast<float>(BUF_LEN)) g.pos -= static_cast<float>(BUF_LEN);
            if (++g.age >= g.len) g.active = false;

            viz.grain_pos[i] = g.pos * (1.0f / static_cast<float>(BUF_LEN));
            viz.grain_env[i] = win;
            viz.grain_pitch[i] = g.rate;
        }
        viz.write_norm = static_cast<float>(wptr_) * (1.0f / static_cast<float>(BUF_LEN));

        const float wet_raw = sum / std::sqrt(wsum);
        const float lp_a = 0.06f + std::clamp(tone, 0.0f, 1.0f) * 0.72f;
        lp_z_ += lp_a * (wet_raw - lp_z_);

        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - 0.45f * m) + lp_z_ * (m * 1.15f);
    }

private:
    struct Grain {
        bool active = false;
        float pos = 0.0f;
        float rate = 1.0f;
        int age = 0;
        int len = 4096;
    };

    inline float rand01() noexcept {
        rng_ = rng_ * 1664525u + 1013904223u;
        return static_cast<float>((rng_ >> 8) & 0xFFFFu) * (1.0f / 65536.0f);
    }

    void spawn_grain(int g_len) noexcept {
        int slot = -1;
        for (int i = 0; i < NUM_GRAINS; ++i) {
            if (!grains_[i].active) { slot = i; break; }
        }
        if (slot < 0) slot = static_cast<int>(rng_ % NUM_GRAINS);

        auto& g = grains_[slot];
        g.active = true;
        g.age = 0;
        g.len = std::max(1024, static_cast<int>(g_len * (0.8f + 0.4f * rand01())));

        const float r = rand01();
        if (mode == MODE_CLOUD_OCT) {
            g.rate = (r < 0.45f) ? 2.0f : (r < 0.85f ? 1.0f : -1.0f);
        } else if (mode == MODE_REVERSE) {
            g.rate = (r < 0.25f) ? -2.0f : -1.0f;
        } else if (mode == MODE_FIFTHS) {
            g.rate = (r < 0.35f) ? 1.4983f : (r < 0.65f ? 2.0f : 1.0f);
        } else if (mode == MODE_HALF_SPD) {
            g.rate = (r < 0.70f) ? 0.5f : -0.5f;
        } else {
            static constexpr float SCAT[5] = {0.5f, 1.0f, 1.4983f, 2.0f, -1.5f};
            g.rate = SCAT[static_cast<int>(r * 5.0f) % 5];
        }

        // Start inside safe recent window so playback head never overtakes live write head
        const float lookback = freeze
            ? (rand01() * static_cast<float>(BUF_LEN - 4096))
            : (static_cast<float>(g.len) * 2.1f + rand01() * 32000.0f);
        float p = static_cast<float>(wptr_) - lookback;
        while (p < 0.0f) p += static_cast<float>(BUF_LEN);
        g.pos = p;
    }

    float buf_[BUF_LEN] = {};
    int wptr_ = 0;
    int spawn_timer_ = 0;
    float lp_z_ = 0.0f;
    uint32_t rng_ = 0xCAFEBABEu;
    Grain grains_[NUM_GRAINS];
};

// ============================================================================
// 4. Chaos & Differential Equations Physics Lab (Live Phase-Space Portrait!)
// ============================================================================
class ChaosPhysicsPedal {
public:
    enum Mode {
        MODE_DUFFING   = 0, // Driven Double-Well Oscillator:  x'' + d*x' - a*x + b*x^3 = g*u(t)
        MODE_LORENZ    = 1, // Guitar-Coupled 3D Lorenz Attractor modulating Filter/Fold/Detune
        MODE_VANDERPOL = 2, // Pitch-Tracked Van der Pol Self-Oscillating Acoustic Feedback
        MODE_KURAMOTO  = 3  // 8-Voice Kuramoto Synchronizing Coupled-Oscillator Chorus/Cloud
    };

    static constexpr int TRAIL_CAP = 256;

    bool enabled = true;
    int mode = MODE_DUFFING;
    float chaos = 0.55f;   // Nonlinearity / Coupling K / Feedback Bloom
    float rate = 0.50f;    // Natural omega / Attractor speed / Harmonic target
    float mix = 0.65f;     // Wet/dry blend
    float tone = 0.65f;    // Output smoothing / damping

    // Lock-free Phase-Space Telemetry (read by UI thread at ~30 FPS!)
    struct PhaseViz {
        float px[TRAIL_CAP] = {}; // Normalized [-1, +1]
        float py[TRAIL_CAP] = {}; // Normalized [-1, +1]
        std::atomic<int> head{0};
        // Kuramoto 8-voice phases & synchronization order parameter R in [0, 1]
        float k_theta[8] = {};
        float k_order_r = 0.0f;
        float k_order_psi = 0.0f;
    };
    PhaseViz viz;

    void reset() noexcept {
        duff_x_ = 0.1f; duff_v_ = 0.0f;
        lor_x_ = 0.1f; lor_y_ = 0.0f; lor_z_ = 20.0f;
        vdp_x_ = 0.02f; vdp_v_ = 0.0f;
        env_ = 0.0f;
        lp_z_ = 0.0f;
        dc_x_ = dc_y_ = 0.0f;
        svf_ic1_ = svf_ic2_ = 0.0f;
        for (int i = 0; i < 8; ++i) {
            k_th_[i] = static_cast<float>(i) * 0.785398f;
            viz.k_theta[i] = k_th_[i];
        }
        std::memset(k_dline_, 0, sizeof(k_dline_));
        k_wptr_ = 0;
        pitch_tracker_.reset();
        viz_decim_ = 0;
        for (int i = 0; i < TRAIL_CAP; ++i) { viz.px[i] = 0.0f; viz.py[i] = 0.0f; }
        viz.head.store(0, std::memory_order_relaxed);
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        const float ax = std::fabs(x);
        env_ += ((ax > env_) ? 0.008f : 0.0004f) * (ax - env_);

        float wet = x;
        float vx = 0.0f, vy = 0.0f;

        if (mode == MODE_DUFFING) {
            // Driven Double-Well Duffing ODE: x'' + delta*x' - alpha*x + beta*x^3 = gamma*u(t)
            // Solved with 2-substep RK4 for unconditional audio-rate stability!
            const float omega = 2.0f * 3.14159265f * (90.0f + rate * 620.0f);
            const float delta = 0.22f + (1.0f - tone) * 0.55f;
            const float alpha = 1.0f + chaos * 2.2f;
            const float beta  = 1.2f + chaos * 4.5f;
            const float gamma = (4.0f + chaos * 28.0f) * x;
            const float dt = (omega / sr) * 0.5f;

            for (int sub = 0; sub < 2; ++sub) {
                auto acc = [&](float px, float pv) noexcept -> float {
                    const float cx = std::clamp(px, -3.5f, 3.5f);
                    return gamma - delta * pv + alpha * cx - beta * cx * cx * cx;
                };
                const float k1x = duff_v_;
                const float k1v = acc(duff_x_, duff_v_);
                const float k2x = duff_v_ + 0.5f * dt * k1v;
                const float k2v = acc(duff_x_ + 0.5f * dt * k1x, k2x);
                const float k3x = duff_v_ + 0.5f * dt * k2v;
                const float k3v = acc(duff_x_ + 0.5f * dt * k2x, k3x);
                const float k4x = duff_v_ + dt * k3v;
                const float k4v = acc(duff_x_ + dt * k3x, k4x);
                duff_x_ = std::clamp(duff_x_ + (dt / 6.0f) * (k1x + 2.0f * k2x + 2.0f * k3x + k4x), -3.5f, 3.5f);
                duff_v_ = std::clamp(duff_v_ + (dt / 6.0f) * (k1v + 2.0f * k2v + 2.0f * k3v + k4v), -8.0f, 8.0f);
            }
            // DC-block resting well offset so silence stays dead quiet!
            const float dc_out = 0.996f * (dc_y_ + duff_x_ - dc_x_);
            dc_x_ = duff_x_;
            dc_y_ = dc_out;
            // Gentle envelope gate so double-well snaps smoothly to zero when string stops
            const float gate = std::clamp(env_ * 22.0f, 0.0f, 1.0f);
            wet = std::tanh(dc_out * 0.95f) * (0.25f + 0.75f * gate);
            vx = std::clamp(duff_x_ * 0.52f, -1.0f, 1.0f);
            vy = std::clamp(duff_v_ * 0.34f, -1.0f, 1.0f);
        } else if (mode == MODE_LORENZ) {
            // Guitar-Coupled 3D Lorenz Attractor:
            //   dx/dt = sigma*(y - x)
            //   dy/dt = x*(rho - z) - y
            //   dz/dt = x*y - beta*z
            const float sigma = 10.0f;
            const float rho   = 24.0f + chaos * 10.0f + std::min(12.0f, env_ * 65.0f);
            const float beta  = 2.666667f;
            const float dt    = (0.8f + rate * 14.0f) / sr;

            auto step = [&](float lx, float ly, float lz, float& dx, float& dy, float& dz) noexcept {
                dx = sigma * (ly - lx);
                dy = lx * (rho - lz) - ly + x * 18.0f;
                dz = lx * ly - beta * lz;
            };
            float k1x, k1y, k1z, k2x, k2y, k2z;
            step(lor_x_, lor_y_, lor_z_, k1x, k1y, k1z);
            step(lor_x_ + 0.5f * dt * k1x, lor_y_ + 0.5f * dt * k1y, lor_z_ + 0.5f * dt * k1z, k2x, k2y, k2z);
            lor_x_ = std::clamp(lor_x_ + dt * k2x, -30.0f, 30.0f);
            lor_y_ = std::clamp(lor_y_ + dt * k2y, -35.0f, 35.0f);
            lor_z_ = std::clamp(lor_z_ + dt * k2z,   0.0f, 60.0f);

            // Re-seed if attractor ever collapses near origin
            if (std::fabs(lor_x_) < 1e-4f && std::fabs(lor_y_) < 1e-4f) { lor_x_ = 0.25f; lor_z_ = 22.0f; }

            // Map (lor_x, lor_z) to resonant filter sweep + subtle harmonic wavefold!
            const float nx = std::clamp(lor_x_ * 0.045f, -1.0f, 1.0f);
            const float nz = std::clamp((lor_z_ - 26.0f) * 0.045f, -1.0f, 1.0f);
            const float fc = std::clamp(260.0f * std::pow(2.0f, (nx * 2.2f + 2.4f)), 110.0f, 6200.0f);
            const float g = std::tan(3.14159265f * fc / sr);
            const float k = 1.6f - chaos * 1.15f; // Higher resonance as chaos grows
            const float a1 = 1.0f / (1.0f + g * (g + k));
            const float a2 = g * a1;
            const float a3 = g * a2;
            const float v3 = x - svf_ic2_;
            const float v1 = a1 * svf_ic1_ + a2 * v3;
            const float v2 = svf_ic2_ + a2 * svf_ic1_ + a3 * v3;
            svf_ic1_ = 2.0f * v1 - svf_ic1_;
            svf_ic2_ = 2.0f * v2 - svf_ic2_;

            const float fold_amt = 1.0f + chaos * (1.8f + nz * 0.9f);
            wet = std::sin(std::clamp(v2 * fold_amt * 2.2f, -3.0f, 3.0f)) * 0.55f + v1 * 0.65f;
            vx = nx;
            vy = nz;
        } else if (mode == MODE_VANDERPOL) {
            // Pitch-Tracked Van der Pol Self-Oscillating Acoustic Feedback:
            //   x'' - mu*(1 - x^2)*x' + omega0^2 * x = drive * u(t)
            pitch_tracker_.feed(x, sr);
            const float base_f = (pitch_tracker_.pitched && pitch_tracker_.freq_hz > 65.0f)
                ? pitch_tracker_.freq_hz : 164.8f;
            // Rate knob selects harmonic bloom target: Fundamental -> +5th -> +1 Oct -> +Oct+5th!
            const float harm_mult = (rate < 0.25f) ? 1.0f : (rate < 0.55f ? 1.5f : (rate < 0.85f ? 2.0f : 3.0f));
            const float f0 = std::clamp(base_f * harm_mult, 65.0f, 2200.0f);
            const float w0 = 2.0f * 3.14159265f * f0;
            const float sustain_gate = std::clamp((env_ - 0.008f) * 35.0f, 0.0f, 1.0f);
            // Positive damping when silent (dies out cleanly), negative nonlinear damping when playing (blooms!)
            const float mu = -0.35f + sustain_gate * (0.45f + chaos * 1.45f);
            const float dt = (w0 / sr) * 0.5f;
            const float force = x * (2.5f + chaos * 6.0f);

            for (int sub = 0; sub < 2; ++sub) {
                const float x_c = std::clamp(vdp_x_, -2.8f, 2.8f);
                const float a1 = mu * (1.0f - x_c * x_c) * vdp_v_ - x_c + force;
                const float xm = vdp_x_ + 0.5f * dt * vdp_v_;
                const float vm = vdp_v_ + 0.5f * dt * a1;
                const float xm_c = std::clamp(xm, -2.8f, 2.8f);
                const float a2 = mu * (1.0f - xm_c * xm_c) * vm - xm_c + force;
                vdp_x_ = std::clamp(vdp_x_ + dt * vm, -2.8f, 2.8f);
                vdp_v_ = std::clamp(vdp_v_ + dt * a2, -4.5f, 4.5f);
            }
            wet = std::tanh(vdp_x_ * 0.45f) * sustain_gate * 0.85f + x * 0.65f;
            vx = std::clamp(vdp_x_ * 0.44f, -1.0f, 1.0f);
            vy = std::clamp(vdp_v_ * 0.32f, -1.0f, 1.0f);
        } else {
            // Mode 3: 8-Voice Kuramoto Synchronizing Coupled-Oscillator Swarm!
            //   dtheta_i/dt = omega_i + (K / 8) * sum_j sin(theta_j - theta_i)
            k_dline_[k_wptr_] = x;
            k_wptr_ = (k_wptr_ + 1) & (K_DLEN - 1);

            // Compute mean-field order parameter R*exp(i*psi) = (1/8) * sum exp(i*theta_j) (O(N) exact!)
            float sum_c = 0.0f, sum_s = 0.0f;
            for (int i = 0; i < 8; ++i) {
                sum_c += std::cos(k_th_[i]);
                sum_s += std::sin(k_th_[i]);
            }
            const float mc = sum_c * 0.125f;
            const float ms = sum_s * 0.125f;
            const float R  = std::sqrt(mc * mc + ms * ms);
            const float psi = std::atan2(ms, mc);
            viz.k_order_r = R;
            viz.k_order_psi = psi;

            const float K = chaos * 14.0f; // Sweeps cleanly across critical sync threshold K_c!
            const float base_rad = (0.35f + rate * 4.5f) * 6.2831853f;
            static constexpr float DET[8] = {-1.35f, -0.92f, -0.51f, -0.18f, 0.21f, 0.56f, 0.97f, 1.41f};

            float chorus_sum = 0.0f;
            for (int i = 0; i < 8; ++i) {
                const float wi = base_rad * (1.0f + 0.32f * DET[i]);
                const float dth = wi + K * R * std::sin(psi - k_th_[i]);
                k_th_[i] += dth / sr;
                if (k_th_[i] > 6.2831853f) k_th_[i] -= 6.2831853f;
                if (k_th_[i] < 0.0f)       k_th_[i] += 6.2831853f;
                viz.k_theta[i] = k_th_[i];

                // Modulated fractional delay tap driven by oscillator i
                const float d_ms = 6.5f + 5.2f * std::sin(k_th_[i]) + static_cast<float>(i) * 1.1f;
                float rpos = static_cast<float>(k_wptr_) - d_ms * 0.001f * sr;
                while (rpos < 0.0f) rpos += static_cast<float>(K_DLEN);
                const int i0 = static_cast<int>(rpos) & (K_DLEN - 1);
                const int i1 = (i0 + 1) & (K_DLEN - 1);
                const float fr = rpos - std::floor(rpos);
                chorus_sum += k_dline_[i0] + fr * (k_dline_[i1] - k_dline_[i0]);
            }
            wet = chorus_sum * 0.16f;
            vx = mc;
            vy = ms;
        }

        // Output damping LPF
        const float lp_a = 0.08f + std::clamp(tone, 0.0f, 1.0f) * 0.84f;
        lp_z_ += lp_a * (wet - lp_z_);

        // Mode-adaptive phase-space decimation:
        //   Audio-rate Duffing/Van der Pol -> every 4 samples (smooth curved figure-8 / limit cycle!)
        //   Slow 3D Lorenz butterfly      -> every 96 samples (multi-wing butterfly trail!)
        const int viz_step = (mode == MODE_LORENZ) ? 96 : ((mode == MODE_KURAMOTO) ? 32 : 4);
        if (++viz_decim_ >= viz_step) {
            viz_decim_ = 0;
            const int h = (viz.head.load(std::memory_order_relaxed) + 1) & (TRAIL_CAP - 1);
            viz.px[h] = vx;
            viz.py[h] = vy;
            viz.head.store(h, std::memory_order_release);
        }

        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - m) + lp_z_ * m;
    }

private:
    static constexpr int K_DLEN = 2048;

    float duff_x_ = 0.1f, duff_v_ = 0.0f;
    float lor_x_ = 0.1f, lor_y_ = 0.0f, lor_z_ = 20.0f;
    float vdp_x_ = 0.02f, vdp_v_ = 0.0f;
    float env_ = 0.0f;
    float lp_z_ = 0.0f;
    float dc_x_ = 0.0f, dc_y_ = 0.0f;
    float svf_ic1_ = 0.0f, svf_ic2_ = 0.0f;
    float k_th_[8] = {};
    float k_dline_[K_DLEN] = {};
    int k_wptr_ = 0;
    int viz_decim_ = 0;
    GuitarPitchTracker pitch_tracker_;
};

// ============================================================================
// 5. Modal Physical Resonator & Sympathetic Strings (16-Mode PDE Bank)
// ============================================================================
class ModalResonatorPedal {
public:
    enum Mode {
        MODE_PLATE = 0, // Chladni 2D Steel Plate eigenmodes
        MODE_BOWL  = 1, // Tibetan Singing Bowl inharmonic partials
        MODE_GLASS = 2, // Crystal Glass Harp shimmering harmonics
        MODE_SITAR = 3, // Pitch-tracked sympathetic sitar/harp strings!
        MODE_CELLO = 4  // Warm woody acoustic cello body resonances
    };

    static constexpr int NMODES = 16;

    bool enabled = true;
    int mode = MODE_PLATE;
    float decay = 0.65f;    // Resonator Q / ringing decay time
    float position = 0.35f; // Virtual strike/pickup position x in [0.05..0.95] (shapes eigen-gains!)
    float mix = 0.45f;      // 0 .. 1
    float tune = 0.50f;     // Fundamental tuning shift (-12 .. +12 semitones)

    // Live 16-mode energy spectrum for UI visualizer
    float viz_energy[NMODES] = {};

    void reset() noexcept {
        for (int i = 0; i < NMODES; ++i) {
            ic1_[i] = ic2_[i] = 0.0f;
            viz_energy[i] = 0.0f;
        }
        pitch_tracker_.reset();
        symp_f0_ = 110.0f;
        upd_cnt_ = 0;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        if (mode == MODE_SITAR) {
            pitch_tracker_.feed(x, sr);
            if (pitch_tracker_.pitched && pitch_tracker_.freq_hz >= 75.0f && pitch_tracker_.freq_hz <= 660.0f) {
                symp_f0_ += 0.002f * (pitch_tracker_.freq_hz - symp_f0_);
            }
        }

        // Refresh modal coefficients every 32 samples (smooth + super cheap!)
        if ((upd_cnt_++ & 31) == 0) update_modes(sr);

        float sum = 0.0f;
        for (int i = 0; i < NMODES; ++i) {
            // Exact trapezoidal bandpass resonator (guaranteed stable for any Q!)
            const float v3 = x - ic2_[i];
            const float v1 = a1_[i] * ic1_[i] + a2_[i] * v3;
            const float v2 = ic2_[i] + a2_[i] * ic1_[i] + a3_[i] * v3;
            ic1_[i] = 2.0f * v1 - ic1_[i];
            ic2_[i] = 2.0f * v2 - ic2_[i];

            const float out_i = v1 * gain_[i];
            sum += out_i;
            const float e = std::fabs(out_i);
            viz_energy[i] = std::max(e, viz_energy[i] * 0.996f);
        }

        const float wet = std::tanh(sum * 0.55f);
        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - 0.5f * m) + wet * m;
    }

private:
    void update_modes(float sr) noexcept {
        static constexpr float R_PLATE[NMODES] = {
            1.00f, 1.59f, 2.14f, 2.30f, 2.92f, 3.16f, 3.50f, 3.60f,
            4.15f, 4.48f, 5.10f, 5.42f, 6.08f, 6.75f, 7.42f, 8.21f
        };
        static constexpr float R_BOWL[NMODES] = {
            1.00f, 2.71f, 2.74f, 5.15f, 5.21f, 8.12f, 8.19f, 11.4f,
            1.50f, 3.85f, 6.40f, 9.20f, 12.1f, 14.3f, 16.8f, 19.2f
        };
        static constexpr float R_GLASS[NMODES] = {
            1.00f, 2.00f, 3.00f, 4.00f, 5.01f, 6.02f, 7.04f, 8.05f,
            1.50f, 2.50f, 3.50f, 4.50f, 5.51f, 6.52f, 7.53f, 9.06f
        };
        // Pentatonic / Sitar sympathetic scale ratios
        static constexpr float R_SITAR[NMODES] = {
            1.000f, 1.125f, 1.250f, 1.500f, 1.667f, 2.000f, 2.250f, 2.500f,
            3.000f, 3.333f, 4.000f, 4.500f, 5.000f, 6.000f, 7.500f, 8.000f
        };
        static constexpr float R_CELLO[NMODES] = {
            1.00f, 1.48f, 1.92f, 2.38f, 2.86f, 3.41f, 4.10f, 4.78f,
            5.55f, 6.42f, 7.30f, 8.40f, 9.60f, 11.1f, 12.8f, 14.5f
        };

        const float* ratios = R_PLATE;
        float f_base = 165.0f;
        if (mode == MODE_BOWL)       { ratios = R_BOWL;  f_base = 196.0f; }
        else if (mode == MODE_GLASS) { ratios = R_GLASS; f_base = 261.6f; }
        else if (mode == MODE_SITAR) { ratios = R_SITAR; f_base = symp_f0_; }
        else if (mode == MODE_CELLO) { ratios = R_CELLO; f_base = 110.0f; }

        const float pitch_shift = std::pow(2.0f, (tune - 0.5f) * 2.0f); // +/- 1 octave
        const float pos = 0.06f + std::clamp(position, 0.0f, 1.0f) * 0.88f;
        const float q_base = 18.0f + std::pow(std::clamp(decay, 0.0f, 1.0f), 1.8f) * 240.0f;

        for (int i = 0; i < NMODES; ++i) {
            const float fc = std::clamp(f_base * ratios[i] * pitch_shift, 55.0f, sr * 0.38f);
            // Higher modes damp faster physically (realistic air + internal material viscosity)
            const float q_i = std::max(6.0f, q_base / (1.0f + 0.14f * static_cast<float>(i)));
            const float g = std::tan(3.14159265f * fc / sr);
            const float k = 1.0f / q_i;
            a1_[i] = 1.0f / (1.0f + g * (g + k));
            a2_[i] = g * a1_[i];
            a3_[i] = g * a2_[i];
            // Eigenfunction amplitude at virtual strike position: sin((i+1) * pi * pos)
            const float modal_amp = std::fabs(std::sin(3.14159265f * static_cast<float>(i + 1) * pos));
            gain_[i] = (0.15f + 0.85f * modal_amp) * (1.25f / (1.0f + 0.18f * static_cast<float>(i))) * (0.28f / std::sqrt(q_i * 0.06f + 1.0f));
        }
    }

    float a1_[NMODES] = {}, a2_[NMODES] = {}, a3_[NMODES] = {}, gain_[NMODES] = {};
    float ic1_[NMODES] = {}, ic2_[NMODES] = {};
    GuitarPitchTracker pitch_tracker_;
    float symp_f0_ = 110.0f;
    uint32_t upd_cnt_ = 0;
};

// ============================================================================
// 6. Spectral / FFT Playground & Zero-Latency 2D Vowel Formant Morph
// ============================================================================
class SpectralFormantPedal {
public:
    enum Mode {
        MODE_VOWEL   = 0, // Zero-latency 3-formant Vowel Morph (OO -> OH -> AH -> EH -> EE)
        MODE_BLUR    = 1, // STFT Spectral Magnitude Blur + Phase Smear (icy ethereal pads)
        MODE_CRYSTAL = 2, // STFT Top-K Harmonic Sparkle (music-box glass chords!)
        MODE_ROBOT   = 3, // STFT Zero-Phase Robotic Metallic Vocoder
        MODE_FREEZE  = 4  // STFT Spectral Freeze (infinite glassy chord hold!)
    };

    static constexpr int N = 512;
    static constexpr int HOP = 256;
    static constexpr int BINS = 257;
    static constexpr int VIZ_BANDS = 32;

    bool enabled = true;
    int mode = MODE_VOWEL;
    float morph = 0.50f;  // Vowel X / Blur amount / Top-K / Freeze update
    float reso = 0.55f;   // Formant Q / Vowel brightness / Spectral shift
    float mix = 0.65f;    // 0 .. 1
    float tone = 0.70f;   // Output LPF

    float viz_bands[VIZ_BANDS] = {};

    SpectralFormantPedal() {
        for (int i = 0; i < N; ++i) {
            // sqrt-Hann window for perfect 50%-overlap COLA reconstruction!
            const float h = 0.5f - 0.5f * std::cos(6.2831853f * static_cast<float>(i) / static_cast<float>(N));
            win_[i] = std::sqrt(std::max(0.0f, h));
        }
        reset();
    }

    void reset() noexcept {
        for (int k = 0; k < 3; ++k) f_ic1_[k] = f_ic2_[k] = 0.0f;
        std::memset(in_ring_, 0, sizeof(in_ring_));
        std::memset(ola_buf_, 0, sizeof(ola_buf_));
        std::memset(blur_mag_, 0, sizeof(blur_mag_));
        std::memset(freeze_mag_, 0, sizeof(freeze_mag_));
        std::memset(phase_acc_, 0, sizeof(phase_acc_));
        std::memset(viz_bands, 0, sizeof(viz_bands));
        hop_pos_ = 0;
        freeze_latched_ = false;
        lp_z_ = 0.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        float wet = x;
        if (mode == MODE_VOWEL) {
            freeze_latched_ = false;
            // 5 iconic vocal formant anchors: OO, OH, AH, EH, EE
            static constexpr float F1[5] = {300.0f, 500.0f, 730.0f, 530.0f, 270.0f};
            static constexpr float F2[5] = {870.0f, 900.0f, 1090.0f, 1840.0f, 2290.0f};
            static constexpr float F3[5] = {2240.0f, 2500.0f, 2440.0f, 2480.0f, 3010.0f};
            const float pos = std::clamp(morph, 0.0f, 1.0f) * 4.0f;
            const int i0 = std::min(3, static_cast<int>(pos));
            const float fr = pos - static_cast<float>(i0);
            const float shift = 0.78f + reso * 0.55f;
            const float fc[3] = {
                (F1[i0] + fr * (F1[i0 + 1] - F1[i0])) * shift,
                (F2[i0] + fr * (F2[i0 + 1] - F2[i0])) * shift,
                (F3[i0] + fr * (F3[i0 + 1] - F3[i0])) * shift
            };
            const float qv[3] = {5.5f + reso * 8.0f, 7.0f + reso * 10.0f, 9.0f + reso * 10.0f};
            const float gw[3] = {1.10f, 0.85f, 0.45f};

            float vsum = 0.0f;
            for (int k = 0; k < 3; ++k) {
                const float g = std::tan(3.14159265f * std::clamp(fc[k], 120.0f, sr * 0.35f) / sr);
                const float damp = 1.0f / qv[k];
                const float a1 = 1.0f / (1.0f + g * (g + damp));
                const float a2 = g * a1;
                const float a3 = g * a2;
                const float v3 = x - f_ic2_[k];
                const float v1 = a1 * f_ic1_[k] + a2 * v3;
                const float v2 = f_ic2_[k] + a2 * f_ic1_[k] + a3 * v3;
                f_ic1_[k] = 2.0f * v1 - f_ic1_[k];
                f_ic2_[k] = 2.0f * v2 - f_ic2_[k];
                vsum += v1 * gw[k];
            }
            wet = std::tanh(vsum * 1.45f);

            // Populate smooth formant frequency response curve for live visualizer
            if ((++viz_cnt_ & 127) == 0) {
                for (int b = 0; b < VIZ_BANDS; ++b) {
                    const float fb_hz = 160.0f * std::pow(24.0f, static_cast<float>(b) / static_cast<float>(VIZ_BANDS - 1));
                    float resp = 0.05f;
                    for (int k = 0; k < 3; ++k) {
                        const float d = (fb_hz - fc[k]) / (fc[k] / qv[k] + 40.0f);
                        resp += gw[k] / (1.0f + d * d);
                    }
                    viz_bands[b] = std::clamp(resp * 0.55f, 0.0f, 1.0f);
                }
            }
        } else {
            // 512-pt 50%-overlap STFT Spectral Engine!
            in_ring_[HOP + hop_pos_] = x;
            wet = ola_buf_[hop_pos_];
            ola_buf_[hop_pos_] = 0.0f;
            if (++hop_pos_ >= HOP) {
                process_stft_frame();
                hop_pos_ = 0;
            }
        }

        const float lp_a = 0.08f + std::clamp(tone, 0.0f, 1.0f) * 0.85f;
        lp_z_ += lp_a * (wet - lp_z_);

        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - 0.55f * m) + lp_z_ * m;
    }

private:
    void process_stft_frame() noexcept {
        alignas(32) float frame[N];
        alignas(32) float re[BINS], im[BINS];
        for (int i = 0; i < N; ++i) frame[i] = in_ring_[i] * win_[i];
        // Shift input ring by HOP
        std::memcpy(in_ring_, in_ring_ + HOP, HOP * sizeof(float));

        fft_.forward_real(frame, re, im);

        float mag[BINS];
        float max_mag = 1e-6f;
        for (int k = 0; k < BINS; ++k) {
            mag[k] = std::sqrt(re[k] * re[k] + im[k] * im[k]);
            if (mag[k] > max_mag) max_mag = mag[k];
        }

        if (mode == MODE_BLUR) {
            freeze_latched_ = false;
            const float keep = 0.55f + morph * 0.435f; // up to 0.985 slow ethereal smear
            for (int k = 0; k < BINS; ++k) {
                blur_mag_[k] = keep * blur_mag_[k] + (1.0f - keep) * mag[k];
                // Subtle natural phase drift for glassy shimmer
                rng_ = rng_ * 1664525u + 1013904223u;
                const float jitter = (static_cast<float>((rng_ >> 16) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f) * reso * 1.4f;
                const float ph = std::atan2(im[k], re[k]) + jitter;
                re[k] = blur_mag_[k] * std::cos(ph);
                im[k] = blur_mag_[k] * std::sin(ph);
                mag[k] = blur_mag_[k];
            }
        } else if (mode == MODE_CRYSTAL) {
            freeze_latched_ = false;
            // Spectral Sparkle: gate bins below dynamic threshold (keeps top-K brightest harmonics!)
            const float thresh = max_mag * (0.04f + morph * 0.42f);
            for (int k = 0; k < BINS; ++k) {
                const float m_k = mag[k];
                const float gain = (m_k >= thresh) ? (1.15f + reso * 0.5f) : (m_k / (thresh + 1e-6f) * 0.08f);
                re[k] *= gain;
                im[k] *= gain;
                mag[k] *= gain;
            }
        } else if (mode == MODE_ROBOT) {
            freeze_latched_ = false;
            // Zero-phase metallic comb/robot vocoder with optional resonant formant tilt
            const float tilt = (reso - 0.5f) * 1.5f;
            for (int k = 0; k < BINS; ++k) {
                const float w = 1.0f + tilt * (static_cast<float>(k) / static_cast<float>(BINS));
                const float m_out = mag[k] * std::clamp(w, 0.2f, 2.2f);
                const float ph = morph * 3.14159f * static_cast<float>(k & 1);
                re[k] = m_out * std::cos(ph);
                im[k] = m_out * std::sin(ph);
                mag[k] = m_out;
            }
        } else {
            // MODE_FREEZE: capture bright spectrum and evolve phases organically!
            if (!freeze_latched_ || morph < 0.15f) {
                for (int k = 0; k < BINS; ++k) freeze_mag_[k] = 0.7f * freeze_mag_[k] + 0.3f * mag[k];
                if (max_mag > 0.35f) freeze_latched_ = true;
            } else {
                const float blend = (1.0f - morph) * 0.08f;
                for (int k = 0; k < BINS; ++k) freeze_mag_[k] = (1.0f - blend) * freeze_mag_[k] + blend * mag[k];
            }
            for (int k = 0; k < BINS; ++k) {
                // Natural bin frequency phase increment + slight organic shimmer drift
                phase_acc_[k] += 3.14159265f * static_cast<float>(k) + (0.04f + reso * 0.18f) * std::sin(static_cast<float>(k) * 1.7f);
                if (phase_acc_[k] > 6.2831853f) phase_acc_[k] -= 6.2831853f;
                re[k] = freeze_mag_[k] * std::cos(phase_acc_[k]);
                im[k] = freeze_mag_[k] * std::sin(phase_acc_[k]);
                mag[k] = freeze_mag_[k];
            }
        }

        // Update 32-band log-spaced spectrum for live UI visualizer
        for (int b = 0; b < VIZ_BANDS; ++b) {
            const int k0 = 1 + (b * 180) / VIZ_BANDS;
            const int k1 = std::min(BINS - 1, 1 + ((b + 1) * 180) / VIZ_BANDS);
            float pk = 0.0f;
            for (int k = k0; k <= k1; ++k) pk = std::max(pk, mag[k]);
            const float v = std::clamp(std::log1p(pk * 0.65f) * 0.38f, 0.0f, 1.0f);
            viz_bands[b] = std::max(v, viz_bands[b] * 0.78f);
        }

        alignas(32) float out_t[N];
        fft_.inverse_real(re, im, out_t);
        // Slide previous hop's tail [HOP..N-1] down to [0..HOP-1] before overlap-adding the new frame!
        std::memcpy(ola_buf_, ola_buf_ + HOP, HOP * sizeof(float));
        std::memset(ola_buf_ + HOP, 0, HOP * sizeof(float));
        for (int i = 0; i < N; ++i) {
            ola_buf_[i] += out_t[i] * win_[i];
        }
    }

    Radix2FFT512 fft_;
    float win_[N] = {};
    float in_ring_[N] = {};
    float ola_buf_[N] = {};
    float blur_mag_[BINS] = {};
    float freeze_mag_[BINS] = {};
    float phase_acc_[BINS] = {};
    float f_ic1_[3] = {}, f_ic2_[3] = {};
    int hop_pos_ = 0;
    bool freeze_latched_ = false;
    float lp_z_ = 0.0f;
    uint32_t rng_ = 0x517CC1B7u;
    uint32_t viz_cnt_ = 0;
};

} // namespace nam3
