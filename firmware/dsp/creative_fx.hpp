#pragma once
// 6 Additional Creative, Studio & Physics-Simulation Guitar DSP Engines for NAM3
// (Zero heap allocations on audio thread, bare-metal rsta2/circle compatible, native Stereo L/R!):
//   1. GravityOrbitDelayPedal  (N-Body Velocity-Verlet Orbital Polyrhythm Delay + finger planet fling!)
//   2. BoidsSwarmChorusPedal   (12-Voice Craig Reynolds Flocking Spatial Stereo Chorus/Choir!)
//   3. RtaGraphicEqPedal       (10-Band Touch-Drawable Studio ISO EQ + Live 32-Band 512-pt FFT RTA!)
//   4. LofiDestroyPedal        (Vinyl Warble / 8-Bit Crush / YIN Harmonic Ring Mod / Buchla Wavefolder / Stutter)
//   5. AutoSwellEnvPedal       (Violin Auto-Swell / Mu-Tron III Up & Down / BPM Sidechain Pump)
//   6. AcousticBodyPedal       (Electric-to-Acoustic Dreadnought / Nylon / 12-String / Dobro Sculptor)

#include "effects.hpp"
#include "ir_reverb.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nam3 {

// ============================================================================
// 1. N-Body Gravity Orbital Polyrhythm Delay (Symplectic Velocity-Verlet ODE!)
// ============================================================================
class GravityOrbitDelayPedal {
public:
    enum Mode {
        MODE_KEPLER2  = 0, // 2 planets in crisp golden-ratio elliptical orbits
        MODE_BINARY3  = 1, // 3 interacting planets creating shifting polyrhythms
        MODE_CHAOS4   = 2, // 4 mutually gravitating bodies (orbital resonance & slingshots!)
        MODE_HARMONIC = 3  // 4 planets with harmonic pitched echo ratios (+oct / +5th / -oct)
    };

    static constexpr int MAX_PLANETS = 4;
    static constexpr int TRAIL_LEN = 48;
    static constexpr int DLEN = 96000; // 2.0 seconds @ 48 kHz

    bool enabled = true;
    int mode = MODE_BINARY3;
    float gravity = 0.50f;  // Central gravitational constant G (controls orbital speed!)
    float feedback = 0.52f; // Echo feedback amount
    float mix = 0.48f;      // Wet/dry blend
    float tone = 0.65f;     // Echo LPF warmth

    struct PlanetViz {
        float x = 0.0f, y = 0.0f;         // Normalized [-1, +1]
        float flash = 0.0f;               // Meridian crossing flash [0..1]
        float trail_x[TRAIL_LEN] = {};
        float trail_y[TRAIL_LEN] = {};
        int trail_head = 0;
        bool active = false;
    };
    PlanetViz viz[MAX_PLANETS];

    GravityOrbitDelayPedal() {
        dline_.assign(DLEN, 0.0f);
        reset();
    }

    void reset() noexcept {
        std::fill(dline_.begin(), dline_.end(), 0.0f);
        wptr_ = 0;
        lp_l_ = lp_r_ = 0.0f;
        ode_cnt_ = 0;
        init_orbits();
    }

    // Fling a planet into a custom new orbit directly from touchscreen tap/drag!
    void fling_planet(float nx, float ny) noexcept {
        const float px = std::clamp((nx - 0.5f) * 1.7f, -0.88f, 0.88f);
        const float py = std::clamp((0.5f - ny) * 1.7f, -0.88f, 0.88f);
        const float r = std::max(0.18f, std::sqrt(px * px + py * py));
        const float g_val = 0.25f + gravity * 1.6f;
        // Tangential orbital velocity for a clean elliptical orbit around origin!
        const float v_circ = std::sqrt(g_val / r) * 0.88f;
        const int idx = fling_idx_++ % active_count();
        p_[idx].x = px;
        p_[idx].y = py;
        p_[idx].vx = -py / r * v_circ;
        p_[idx].vy =  px / r * v_circ;
        p_[idx].prev_y = py;
        for (int k = 0; k < TRAIL_LEN; ++k) {
            viz[idx].trail_x[k] = px;
            viz[idx].trail_y[k] = py;
        }
    }

    inline void process_sample_stereo(float x, float& out_l, float& out_r, float sr = 48000.0f) noexcept {
        if (!enabled) { out_l = out_r = x; return; }
        const int np = active_count();

        // Advance symplectic Velocity-Verlet N-body gravity every 48 samples (1000 Hz smooth ODE!)
        if (++ode_cnt_ >= 48) {
            ode_cnt_ = 0;
            step_verlet(np, 48.0f / sr);
        }

        // Read echoes from each orbiting planet (delay time = orbital radius, pan = x!)
        float sum_l = 0.0f, sum_r = 0.0f;
        static constexpr float H_RATIOS[4] = {1.0f, 1.4983f, 2.0f, 0.5f};
        for (int i = 0; i < np; ++i) {
            const float r = std::clamp(std::sqrt(p_[i].x * p_[i].x + p_[i].y * p_[i].y), 0.12f, 1.0f);
            const float d_sec = 0.055f + r * 0.72f;
            float rp = static_cast<float>(wptr_) - d_sec * sr;
            if (mode == MODE_HARMONIC) {
                p_[i].grain_ph += (1.0f - H_RATIOS[i]) / 1024.0f;
                p_[i].grain_ph -= std::floor(p_[i].grain_ph);
                rp -= p_[i].grain_ph * 1024.0f;
            }
            while (rp < 0.0f) rp += static_cast<float>(DLEN);
            const int i0 = static_cast<int>(rp) % DLEN;
            const int i1 = (i0 + 1) % DLEN;
            const float fr = rp - std::floor(rp);
            const float tap = dline_[static_cast<size_t>(i0)] + fr * (dline_[static_cast<size_t>(i1)] - dline_[static_cast<size_t>(i0)]);

            // Meridian-crossing ping envelope pulses loudly when planet sweeps across x-axis!
            p_[i].ping_env *= 0.9994f;
            const float gain = 0.22f + 0.78f * p_[i].ping_env;
            const float pan = std::clamp(0.5f + p_[i].x * 0.55f, 0.05f, 0.95f);
            sum_l += tap * gain * (1.0f - pan);
            sum_r += tap * gain * pan;
        }

        const float lp_a = 0.08f + std::clamp(tone, 0.0f, 1.0f) * 0.78f;
        lp_l_ += lp_a * (sum_l - lp_l_);
        lp_r_ += lp_a * (sum_r - lp_r_);

        const float fb_sig = std::tanh((lp_l_ + lp_r_) * 0.5f * (feedback * 0.85f));
        dline_[static_cast<size_t>(wptr_)] = x + fb_sig;
        if (++wptr_ >= DLEN) wptr_ = 0;

        const float m = std::clamp(mix, 0.0f, 1.0f);
        out_l = x * (1.0f - 0.45f * m) + lp_l_ * (m * 1.15f);
        out_r = x * (1.0f - 0.45f * m) + lp_r_ * (m * 1.15f);
    }

private:
    struct Planet {
        float x = 0.5f, y = 0.0f;
        float vx = 0.0f, vy = 1.0f;
        float prev_y = 0.0f;
        float ping_env = 0.5f;
        float grain_ph = 0.0f;
    };

    int active_count() const noexcept {
        return (mode == MODE_KEPLER2) ? 2 : (mode == MODE_BINARY3 ? 3 : 4);
    }

    void init_orbits() noexcept {
        static constexpr float INIT_R[4]  = {0.34f, 0.56f, 0.76f, 0.46f};
        static constexpr float INIT_EC[4] = {0.92f, 0.78f, 0.84f, 1.08f};
        static constexpr float INIT_AN[4] = {0.0f, 2.1f, 4.2f, 1.1f};
        const float g_val = 0.25f + gravity * 1.6f;
        for (int i = 0; i < MAX_PLANETS; ++i) {
            const float r = INIT_R[i];
            const float a = INIT_AN[i];
            p_[i].x = std::cos(a) * r;
            p_[i].y = std::sin(a) * r;
            const float v = std::sqrt(g_val / r) * INIT_EC[i];
            p_[i].vx = -std::sin(a) * v;
            p_[i].vy =  std::cos(a) * v;
            p_[i].prev_y = p_[i].y;
            p_[i].ping_env = 0.4f;
            viz[i].x = p_[i].x;
            viz[i].y = p_[i].y;
            viz[i].flash = 0.0f;
            viz[i].trail_head = 0;
            for (int k = 0; k < TRAIL_LEN; ++k) {
                viz[i].trail_x[k] = p_[i].x;
                viz[i].trail_y[k] = p_[i].y;
            }
        }
    }

    void step_verlet(int np, float dt) noexcept {
        const float g_val = (0.35f + gravity * 2.8f);
        const float dt_eff = dt * (1.2f + gravity * 2.2f);
        const float eps2 = 0.025f;
        const bool mutual = (mode == MODE_CHAOS4);

        auto accel = [&](int idx, float px, float py, float& ax, float& ay) noexcept {
            const float r2 = px * px + py * py + eps2;
            const float inv_r3 = 1.0f / (r2 * std::sqrt(r2));
            ax = -g_val * px * inv_r3;
            ay = -g_val * py * inv_r3;
            if (mutual) {
                for (int j = 0; j < np; ++j) {
                    if (j == idx) continue;
                    const float dx = p_[j].x - px;
                    const float dy = p_[j].y - py;
                    const float d2 = dx * dx + dy * dy + 0.06f;
                    const float ir3 = 0.08f * g_val / (d2 * std::sqrt(d2));
                    ax += dx * ir3;
                    ay += dy * ir3;
                }
            }
        };

        for (int i = 0; i < MAX_PLANETS; ++i) viz[i].active = (i < np);
        for (int i = 0; i < np; ++i) {
            float ax0, ay0, ax1, ay1;
            accel(i, p_[i].x, p_[i].y, ax0, ay0);
            const float nx = p_[i].x + p_[i].vx * dt_eff + 0.5f * ax0 * dt_eff * dt_eff;
            const float ny = p_[i].y + p_[i].vy * dt_eff + 0.5f * ay0 * dt_eff * dt_eff;
            accel(i, nx, ny, ax1, ay1);
            p_[i].vx += 0.5f * (ax0 + ax1) * dt_eff;
            p_[i].vy += 0.5f * (ay0 + ay1) * dt_eff;
            p_[i].x = nx;
            p_[i].y = ny;

            // Softly recapture escaped planets so orbits never leave the screen forever
            const float r = std::sqrt(p_[i].x * p_[i].x + p_[i].y * p_[i].y);
            if (r > 0.94f) {
                p_[i].x *= 0.94f / r;
                p_[i].y *= 0.94f / r;
                p_[i].vx *= 0.85f;
                p_[i].vy *= 0.85f;
            }
            // Detect meridian crossing (y crosses 0!) -> trigger orbital echo pulse!
            if ((p_[i].prev_y < 0.0f && p_[i].y >= 0.0f) || (p_[i].prev_y > 0.0f && p_[i].y <= 0.0f)) {
                p_[i].ping_env = 1.0f;
                viz[i].flash = 1.0f;
            }
            p_[i].prev_y = p_[i].y;
            viz[i].x = p_[i].x;
            viz[i].y = p_[i].y;
            viz[i].flash *= 0.92f;
            if ((trail_decim_ & 3) == 0) {
                const int h = (viz[i].trail_head + 1) % TRAIL_LEN;
                viz[i].trail_x[h] = p_[i].x;
                viz[i].trail_y[h] = p_[i].y;
                viz[i].trail_head = h;
            }
        }
        ++trail_decim_;
    }

    std::vector<float> dline_;
    int wptr_ = 0;
    float lp_l_ = 0.0f, lp_r_ = 0.0f;
    int ode_cnt_ = 0;
    int trail_decim_ = 0;
    int fling_idx_ = 0;
    Planet p_[MAX_PLANETS];
};

// ============================================================================
// 2. 12-Voice Boids Flocking Spatial Chorus & Pitch Swarm (Craig Reynolds Sim!)
// ============================================================================
class BoidsSwarmChorusPedal {
public:
    enum Mode {
        MODE_FLOCK    = 0, // Classic smooth organic 12-boid flocking stereo choir
        MODE_PREDATOR = 1, // Guitar transients scatter the flock dynamically!
        MODE_MURMUR   = 2, // Tight high-cohesion shimmering starling murmuration
        MODE_VORTEX   = 3  // Swirl around the user's touch target point
    };

    static constexpr int NBOIDS = 12;
    static constexpr int DLEN = 4096;
    static constexpr int DMASK = DLEN - 1;

    bool enabled = true;
    int mode = MODE_FLOCK;
    float cohesion = 0.55f; // Flock cohesion vs scatter
    float speed = 0.45f;    // Flight speed -> Doppler pitch detune depth
    float mix = 0.50f;      // Wet/dry blend
    float spread = 0.75f;   // Stereo width

    struct BoidViz {
        float x[NBOIDS] = {};  // [0..1]
        float y[NBOIDS] = {};  // [0..1]
        float vx[NBOIDS] = {};
        float vy[NBOIDS] = {};
        float target_x = 0.5f;
        float target_y = 0.5f;
    };
    BoidViz viz;

    BoidsSwarmChorusPedal() { reset(); }

    void reset() noexcept {
        std::memset(dline_, 0, sizeof(dline_));
        wptr_ = 0;
        sim_cnt_ = 0;
        env_ = 0.0f;
        viz.target_x = 0.5f;
        viz.target_y = 0.5f;
        for (int i = 0; i < NBOIDS; ++i) {
            const float a = static_cast<float>(i) * (6.2831853f / NBOIDS);
            b_[i].x = 0.5f + 0.25f * std::cos(a);
            b_[i].y = 0.5f + 0.25f * std::sin(a);
            b_[i].vx = -0.3f * std::sin(a);
            b_[i].vy =  0.3f * std::cos(a);
            b_[i].d_smooth = 10.0f + static_cast<float>(i) * 1.5f;
            viz.x[i] = b_[i].x; viz.y[i] = b_[i].y;
            viz.vx[i] = b_[i].vx; viz.vy[i] = b_[i].vy;
        }
    }

    void set_target(float nx, float ny) noexcept {
        viz.target_x = std::clamp(nx, 0.05f, 0.95f);
        viz.target_y = std::clamp(ny, 0.05f, 0.95f);
    }

    inline void process_sample_stereo(float x, float& out_l, float& out_r, float sr = 48000.0f) noexcept {
        if (!enabled) { out_l = out_r = x; return; }

        dline_[wptr_] = x;
        wptr_ = (wptr_ + 1) & DMASK;

        const float ax = std::fabs(x);
        env_ += ((ax > env_) ? 0.01f : 0.0005f) * (ax - env_);

        // Step 12-boid flocking simulation at 200 Hz (~0.2% CPU!)
        if (++sim_cnt_ >= 240) {
            sim_cnt_ = 0;
            step_boids(240.0f / sr);
        }

        float sum_l = 0.0f, sum_r = 0.0f;
        const float sw = std::clamp(spread, 0.0f, 1.0f);
        for (int i = 0; i < NBOIDS; ++i) {
            // Smooth delay tap modulated by boid's vertical position + velocity Doppler!
            const float target_ms = 4.5f + b_[i].y * 18.0f + b_[i].vx * (3.5f + speed * 4.0f);
            b_[i].d_smooth += 0.003f * (std::clamp(target_ms, 2.0f, 34.0f) - b_[i].d_smooth);

            float rp = static_cast<float>(wptr_) - b_[i].d_smooth * 0.001f * sr;
            while (rp < 0.0f) rp += static_cast<float>(DLEN);
            const int i0 = static_cast<int>(rp) & DMASK;
            const int i1 = (i0 + 1) & DMASK;
            const float fr = rp - std::floor(rp);
            const float tap = dline_[i0] + fr * (dline_[i1] - dline_[i0]);

            const float pan = 0.5f + (b_[i].x - 0.5f) * sw;
            sum_l += tap * (1.0f - pan);
            sum_r += tap * pan;
        }
        const float scale = 1.0f / 4.8f;
        const float m = std::clamp(mix, 0.0f, 1.0f);
        out_l = x * (1.0f - 0.5f * m) + sum_l * scale * m;
        out_r = x * (1.0f - 0.5f * m) + sum_r * scale * m;
    }

private:
    struct Boid {
        float x = 0.5f, y = 0.5f;
        float vx = 0.1f, vy = 0.0f;
        float d_smooth = 10.0f;
    };

    void step_boids(float dt) noexcept {
        const float max_v = 0.18f + speed * 0.72f;
        const float coh_w = (mode == MODE_MURMUR ? 2.2f : 0.6f) + cohesion * 1.8f;
        const float sep_w = (mode == MODE_PREDATOR ? 1.8f + env_ * 6.0f : 1.1f);
        const float ali_w = 0.8f + cohesion * 1.0f;
        const float tx = viz.target_x, ty = viz.target_y;

        for (int i = 0; i < NBOIDS; ++i) {
            float cx = 0, cy = 0, avx = 0, avy = 0, sx = 0, sy = 0;
            int cnt = 0;
            for (int j = 0; j < NBOIDS; ++j) {
                if (i == j) continue;
                const float dx = b_[j].x - b_[i].x;
                const float dy = b_[j].y - b_[i].y;
                const float d2 = dx * dx + dy * dy;
                if (d2 < 0.12f) {
                    cx += b_[j].x; cy += b_[j].y;
                    avx += b_[j].vx; avy += b_[j].vy;
                    ++cnt;
                    if (d2 < 0.012f && d2 > 1e-6f) {
                        const float inv = 0.012f / d2;
                        sx -= dx * inv; sy -= dy * inv;
                    }
                }
            }
            float fx = 0, fy = 0;
            if (cnt > 0) {
                const float inv_c = 1.0f / static_cast<float>(cnt);
                fx += (cx * inv_c - b_[i].x) * coh_w + (avx * inv_c - b_[i].vx) * ali_w;
                fy += (cy * inv_c - b_[i].y) * coh_w + (avy * inv_c - b_[i].vy) * ali_w;
            }
            fx += sx * sep_w;
            fy += sy * sep_w;

            // Gentle attraction (or vortex swirl!) toward touch target
            const float tdx = tx - b_[i].x;
            const float tdy = ty - b_[i].y;
            if (mode == MODE_VORTEX) {
                fx += (tdx * 1.2f - tdy * 2.2f);
                fy += (tdy * 1.2f + tdx * 2.2f);
            } else if (mode == MODE_PREDATOR && env_ > 0.15f) {
                // Guitar loudness burst scatters boids away from center!
                fx -= tdx * (env_ * 5.0f);
                fy -= tdy * (env_ * 5.0f);
            } else {
                fx += tdx * 1.15f;
                fy += tdy * 1.15f;
            }

            // Soft arena walls
            if (b_[i].x < 0.08f) fx += 3.5f;
            if (b_[i].x > 0.92f) fx -= 3.5f;
            if (b_[i].y < 0.08f) fy += 3.5f;
            if (b_[i].y > 0.92f) fy -= 3.5f;

            b_[i].vx += fx * dt;
            b_[i].vy += fy * dt;
            const float spd = std::sqrt(b_[i].vx * b_[i].vx + b_[i].vy * b_[i].vy) + 1e-6f;
            if (spd > max_v) {
                b_[i].vx *= max_v / spd;
                b_[i].vy *= max_v / spd;
            } else if (spd < max_v * 0.25f) {
                b_[i].vx *= (max_v * 0.25f) / spd;
                b_[i].vy *= (max_v * 0.25f) / spd;
            }
            b_[i].x = std::clamp(b_[i].x + b_[i].vx * dt, 0.04f, 0.96f);
            b_[i].y = std::clamp(b_[i].y + b_[i].vy * dt, 0.04f, 0.96f);
            viz.x[i] = b_[i].x; viz.y[i] = b_[i].y;
            viz.vx[i] = b_[i].vx; viz.vy[i] = b_[i].vy;
        }
    }

    float dline_[DLEN] = {};
    int wptr_ = 0;
    int sim_cnt_ = 0;
    float env_ = 0.0f;
    Boid b_[NBOIDS];
};

// ============================================================================
// 3. Touch-Drawable 10-Band Studio ISO Graphic EQ + Live 32-Band FFT RTA
// ============================================================================
class RtaGraphicEqPedal {
public:
    static constexpr int NBANDS = 10;
    static constexpr int VIZ_BINS = 32;
    static constexpr float ISO_HZ[NBANDS] = {
        63.0f, 125.0f, 250.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f, 8000.0f, 12000.0f, 16000.0f
    };

    bool enabled = true;
    std::atomic<float> band_db[NBANDS]; // -12.0 .. +12.0 dB (drawn directly by touchscreen!)
    float output_db = 0.0f;
    float viz_rta[VIZ_BINS] = {};

    RtaGraphicEqPedal() {
        for (int i = 0; i < NBANDS; ++i) band_db[i].store(0.0f, std::memory_order_relaxed);
        reset();
    }

    void apply_preset(int p) noexcept {
        static constexpr float PRES[4][NBANDS] = {
            { 0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f}, // FLAT
            {+3.5f, +2.0f, -1.5f, -5.0f, -6.0f, -2.0f, +3.0f, +4.0f, +2.5f, +1.0f}, // MID SCOOP (METAL)
            {-2.0f, -1.0f, +1.5f, +4.0f, +5.5f, +4.0f, +1.5f, -1.0f, -2.0f, -3.0f}, // SOLO MID HONK
            {-4.0f, +1.5f, +0.5f, -1.0f,  0.0f, +2.0f, +3.5f, +5.0f, +4.5f, +3.0f}  // STUDIO AIR & TIGHT
        };
        const int idx = std::clamp(p, 0, 3);
        for (int i = 0; i < NBANDS; ++i) band_db[i].store(PRES[idx][i], std::memory_order_relaxed);
    }

    void reset() noexcept {
        for (int i = 0; i < NBANDS; ++i) {
            z1_[i] = z2_[i] = 0.0f;
            cached_db_[i] = 999.0f;
        }
        std::memset(rta_buf_, 0, sizeof(rta_buf_));
        std::memset(viz_rta, 0, sizeof(viz_rta));
        rta_pos_ = 0;
        upd_cnt_ = 0;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        if ((upd_cnt_++ & 63) == 0) update_biquads(sr);

        float y = x;
        for (int i = 0; i < NBANDS; ++i) {
            if (std::fabs(cached_db_[i]) < 0.08f) continue; // Zero cost on flat bands!
            const float out = b0_[i] * y + z1_[i];
            z1_[i] = b1_[i] * y - a1_[i] * out + z2_[i];
            z2_[i] = b2_[i] * y - a2_[i] * out;
            y = out;
        }
        y *= std::pow(10.0f, output_db * 0.05f);

        // Live 512-pt FFT RTA spectrum capture (runs every 1024 samples -> ~46 Hz, ~0.15% CPU!)
        if (rta_pos_ < 512) rta_buf_[rta_pos_] = y;
        if (++rta_pos_ >= 1024) {
            rta_pos_ = 0;
            compute_rta();
        }
        return y;
    }

private:
    void update_biquads(float sr) noexcept {
        for (int i = 0; i < NBANDS; ++i) {
            const float db = std::clamp(band_db[i].load(std::memory_order_relaxed), -12.0f, 12.0f);
            if (std::fabs(db - cached_db_[i]) < 0.05f) continue;
            cached_db_[i] = db;
            const float A = std::pow(10.0f, db / 40.0f);
            const float w0 = 2.0f * 3.14159265f * std::clamp(ISO_HZ[i], 40.0f, sr * 0.42f) / sr;
            const float cw = std::cos(w0), sw = std::sin(w0);
            const float Q = 1.41f; // Exact 1-octave graphic EQ Q
            const float alpha = sw / (2.0f * Q);
            const float b0 = 1.0f + alpha * A;
            const float b1 = -2.0f * cw;
            const float b2 = 1.0f - alpha * A;
            const float a0 = 1.0f + alpha / A;
            const float a1 = -2.0f * cw;
            const float a2 = 1.0f - alpha / A;
            const float inv = 1.0f / a0;
            b0_[i] = b0 * inv; b1_[i] = b1 * inv; b2_[i] = b2 * inv;
            a1_[i] = a1 * inv; a2_[i] = a2 * inv;
        }
    }

    void compute_rta() noexcept {
        alignas(32) float w[512];
        alignas(32) float re[257], im[257];
        for (int i = 0; i < 512; ++i) {
            const float h = 0.5f - 0.5f * std::cos(6.2831853f * static_cast<float>(i) / 512.0f);
            w[i] = rta_buf_[i] * h;
        }
        fft_.forward_real(w, re, im);
        for (int b = 0; b < VIZ_BINS; ++b) {
            // Log-spaced bins from ~60 Hz (bin 1) to ~16 kHz (bin 172)
            const float f0 = 1.0f * std::pow(172.0f, static_cast<float>(b) / static_cast<float>(VIZ_BINS));
            const float f1 = 1.0f * std::pow(172.0f, static_cast<float>(b + 1) / static_cast<float>(VIZ_BINS));
            const int k0 = std::clamp(static_cast<int>(f0), 1, 255);
            const int k1 = std::clamp(static_cast<int>(std::ceil(f1)), k0, 256);
            float pk = 0.0f;
            for (int k = k0; k <= k1; ++k) pk = std::max(pk, std::sqrt(re[k] * re[k] + im[k] * im[k]));
            const float lv = std::clamp(std::log1p(pk * 0.45f) * 0.42f, 0.0f, 1.0f);
            viz_rta[b] = std::max(lv, viz_rta[b] * 0.72f);
        }
    }

    float b0_[NBANDS] = {}, b1_[NBANDS] = {}, b2_[NBANDS] = {}, a1_[NBANDS] = {}, a2_[NBANDS] = {};
    float z1_[NBANDS] = {}, z2_[NBANDS] = {};
    float cached_db_[NBANDS] = {};
    float rta_buf_[512] = {};
    int rta_pos_ = 0;
    uint32_t upd_cnt_ = 0;
    Radix2FFT512 fft_;
};

// ============================================================================
// 4. Lo-Fi / 8-Bit Crusher / YIN Harmonic Ring Mod / Buchla Wavefolder / Stutter
// ============================================================================
class LofiDestroyPedal {
public:
    enum Mode {
        MODE_VINYL      = 0, // Tape/Vinyl warble + warm vintage filter + subtle dust crackle
        MODE_BITCRUSH   = 1, // Smooth Sample-Rate Reducer + Bit-Depth Quantizer
        MODE_RINGMOD    = 2, // YIN Pitch-Tracked Harmonic Ring Modulator (stays in key!)
        MODE_WAVEFOLDER = 3, // Buchla 259 multi-stage West-Coast wavefolder
        MODE_STUTTER    = 4  // Beat-synced rhythmic glitch stutter
    };

    static constexpr int VIZ_N = 64;
    static constexpr int STUT_LEN = 16384;

    bool enabled = true;
    int mode = MODE_VINYL;
    float amount = 0.55f; // Warble / Crush / Ring Ratio / Fold Gain / Stutter Speed
    float grit = 0.50f;   // Crackle / Bit-depth / Ring Mix / Symmetry / Gate
    float mix = 0.75f;    // Wet/dry blend
    float tone = 0.65f;   // Output LPF

    float viz_wave[VIZ_N] = {};

    void reset() noexcept {
        std::memset(v_dline_, 0, sizeof(v_dline_));
        std::memset(stut_buf_, 0, sizeof(stut_buf_));
        std::memset(viz_wave, 0, sizeof(viz_wave));
        v_wp_ = stut_wp_ = stut_rp_ = 0;
        lfo1_ = lfo2_ = ring_ph_ = 0.0f;
        hold_samp_ = 0.0f;
        hold_cnt_ = 0.0f;
        lp_z_ = hp_z_ = hp_x_ = 0.0f;
        pitch_tracker_.reset();
        viz_cnt_ = 0;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;
        float wet = x;

        if (mode == MODE_VINYL) {
            v_dline_[v_wp_] = x;
            v_wp_ = (v_wp_ + 1) & (V_DLEN - 1);
            lfo1_ += (0.55f + amount * 1.4f) / sr;
            lfo2_ += (5.8f + amount * 4.5f) / sr;
            if (lfo1_ >= 1.0f) lfo1_ -= 1.0f;
            if (lfo2_ >= 1.0f) lfo2_ -= 1.0f;
            const float warble_ms = 6.0f + (std::sin(6.2831853f * lfo1_) * 2.8f + std::sin(6.2831853f * lfo2_) * 0.55f) * amount;
            float rp = static_cast<float>(v_wp_) - warble_ms * 0.001f * sr;
            while (rp < 0.0f) rp += static_cast<float>(V_DLEN);
            const int i0 = static_cast<int>(rp) & (V_DLEN - 1);
            const int i1 = (i0 + 1) & (V_DLEN - 1);
            const float fr = rp - std::floor(rp);
            wet = v_dline_[i0] + fr * (v_dline_[i1] - v_dline_[i0]);
            // Subtle vinyl dust pops
            rng_ = rng_ * 1664525u + 1013904223u;
            if ((rng_ & 0xFFFFu) < static_cast<uint32_t>(grit * 14.0f)) {
                wet += (static_cast<float>(static_cast<int32_t>(rng_)) * (1.0f / 2147483648.0f)) * 0.14f;
            }
            // Vintage midrange band-limit (~180 Hz HPF + warm saturation)
            const float hp = 0.976f * (hp_z_ + wet - hp_x_);
            hp_x_ = wet; hp_z_ = hp;
            wet = std::tanh(hp * (1.1f + grit * 0.9f));
        } else if (mode == MODE_BITCRUSH) {
            const float srr = 1.0f + amount * amount * 46.0f; // 48 kHz -> ~1 kHz
            hold_cnt_ += 1.0f;
            if (hold_cnt_ >= srr) {
                hold_cnt_ -= srr;
                const float levels = std::pow(2.0f, 12.0f - grit * 9.5f); // 12-bit down to 2.5-bit!
                hold_samp_ = std::round(x * levels) / levels;
            }
            wet = hold_samp_;
        } else if (mode == MODE_RINGMOD) {
            // Pitch-tracked Harmonic Ring Modulator! Stays musically in key with guitar chords!
            pitch_tracker_.feed(x, sr);
            const float f0 = (pitch_tracker_.pitched && pitch_tracker_.freq_hz > 65.0f) ? pitch_tracker_.freq_hz : 220.0f;
            static constexpr float RM_RAT[5] = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f};
            const float ratio = RM_RAT[std::clamp(static_cast<int>(amount * 4.99f), 0, 4)];
            const float fc = std::clamp(f0 * ratio * (0.98f + grit * 0.04f), 40.0f, 4000.0f);
            ring_ph_ += fc / sr;
            if (ring_ph_ >= 1.0f) ring_ph_ -= 1.0f;
            wet = x * std::sin(6.2831853f * ring_ph_) * 1.45f;
        } else if (mode == MODE_WAVEFOLDER) {
            // Buchla 259 multi-stage West-Coast Wavefolder!
            const float drive = 1.2f + amount * 9.5f;
            const float bias = (grit - 0.5f) * 0.8f;
            float s = x * drive + bias;
            s = std::sin(s);
            s = std::sin(s * (1.2f + amount * 2.2f));
            wet = s * 0.72f;
        } else {
            // MODE_STUTTER: Rhythmic glitch micro-repeat!
            const int slice = std::clamp(static_cast<int>((0.025f + (1.0f - amount) * 0.16f) * sr), 512, STUT_LEN - 1);
            stut_buf_[stut_wp_] = x;
            if (++stut_wp_ >= STUT_LEN) stut_wp_ = 0;
            if (grit > 0.45f) {
                // Repeat locked micro-slice with soft edge window
                const int idx = (stut_wp_ - slice + stut_rp_ + STUT_LEN) % STUT_LEN;
                const float win = std::min(1.0f, std::min(static_cast<float>(stut_rp_), static_cast<float>(slice - stut_rp_)) * 0.02f);
                wet = stut_buf_[idx] * win;
                if (++stut_rp_ >= slice) stut_rp_ = 0;
            } else {
                stut_rp_ = 0;
                wet = x;
            }
        }

        const float lp_a = 0.08f + std::clamp(tone, 0.0f, 1.0f) * 0.86f;
        lp_z_ += lp_a * (wet - lp_z_);

        if ((++viz_cnt_ & 15) == 0) {
            viz_wave[(viz_cnt_ >> 4) & (VIZ_N - 1)] = std::clamp(lp_z_ * 1.3f, -1.0f, 1.0f);
        }

        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - m) + lp_z_ * m;
    }

private:
    static constexpr int V_DLEN = 2048;
    float v_dline_[V_DLEN] = {};
    float stut_buf_[STUT_LEN] = {};
    int v_wp_ = 0, stut_wp_ = 0, stut_rp_ = 0;
    float lfo1_ = 0.0f, lfo2_ = 0.0f, ring_ph_ = 0.0f;
    float hold_samp_ = 0.0f, hold_cnt_ = 0.0f;
    float lp_z_ = 0.0f, hp_z_ = 0.0f, hp_x_ = 0.0f;
    uint32_t rng_ = 0xDEADBEEFu;
    uint32_t viz_cnt_ = 0;
    GuitarPitchTracker pitch_tracker_;
};

// ============================================================================
// 5. Auto-Swell Volume Pedal / Mu-Tron III Envelope Filter / BPM Sidechain Pump
// ============================================================================
class AutoSwellEnvPedal {
public:
    enum Mode {
        MODE_SWELL       = 0, // Violin / Ambient Auto-Swell (removes pick attack!)
        MODE_MUTRON_UP   = 1, // Jerry Garcia / Funk upward resonant envelope filter
        MODE_MUTRON_DOWN = 2, // Downward-sweeping funky envelope filter
        MODE_BPM_PUMP    = 3  // Beat-synced rhythmic sidechain ducking pump!
    };

    static constexpr int VIZ_N = 64;

    bool enabled = true;
    int mode = MODE_SWELL;
    float attack = 0.45f; // Swell rise time (40ms..1.4s) / Filter Sensitivity / Pump depth
    float sens = 0.55f;   // Trigger threshold / Filter Resonance Q / Pump shape
    float mix = 0.90f;    // Wet/dry blend
    float tone = 0.55f;   // Base cutoff / brightness
    float bpm = 120.0f;

    float viz_trace[VIZ_N] = {};

    void reset() noexcept {
        env_ = 0.0f;
        swell_gain_ = 0.0f;
        ic1_ = ic2_ = 0.0f;
        pump_ph_ = 0.0f;
        viz_cnt_ = 0;
        std::memset(viz_trace, 0, sizeof(viz_trace));
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        const float ax = std::fabs(x);
        env_ += ((ax > env_) ? 0.015f : 0.00055f) * (ax - env_);

        float wet = x;
        float trace_v = 0.0f;

        if (mode == MODE_SWELL) {
            const float thresh = 0.008f + (1.0f - sens) * 0.08f;
            const float rise_sec = 0.045f + attack * attack * 1.35f;
            const float a_rise = 1.0f - std::exp(-1.0f / (rise_sec * sr));
            const float a_fall = 1.0f - std::exp(-1.0f / (0.035f * sr));
            const float tgt = (env_ > thresh) ? 1.0f : 0.0f;
            // Re-trigger gently on sharp new note attack from quiet
            if (ax > env_ * 3.5f && ax > thresh * 1.6f && swell_gain_ > 0.6f) {
                swell_gain_ *= 0.15f;
            }
            swell_gain_ += ((tgt > swell_gain_) ? a_rise : a_fall) * (tgt - swell_gain_);
            wet = x * swell_gain_;
            trace_v = swell_gain_;
        } else if (mode == MODE_MUTRON_UP || mode == MODE_MUTRON_DOWN) {
            const float base_hz = 180.0f + tone * 520.0f;
            const float env_n = std::clamp(env_ * (3.0f + attack * 22.0f), 0.0f, 1.0f);
            const float sweep = (mode == MODE_MUTRON_UP) ? env_n : (1.0f - env_n);
            const float fc = std::clamp(base_hz * std::pow(10.0f, sweep * 1.15f), 110.0f, 5400.0f);
            const float g = std::tan(3.14159265f * fc / sr);
            const float k = 1.0f / (1.8f + sens * 7.5f);
            const float a1 = 1.0f / (1.0f + g * (g + k));
            const float a2 = g * a1;
            const float a3 = g * a2;
            const float v3 = x - ic2_;
            const float v1 = a1 * ic1_ + a2 * v3;
            const float v2 = ic2_ + a2 * ic1_ + a3 * v3;
            ic1_ = 2.0f * v1 - ic1_;
            ic2_ = 2.0f * v2 - ic2_;
            wet = std::tanh((v1 * 1.55f + v2 * 0.45f));
            trace_v = sweep;
        } else {
            // MODE_BPM_PUMP: Beat-synced sidechain ducking!
            const float mult = (tone > 0.6f) ? 2.0f : 1.0f; // 1/4 or 1/8 note pump
            pump_ph_ += (std::clamp(bpm, 40.0f, 240.0f) / 60.0f * mult) / sr;
            if (pump_ph_ >= 1.0f) pump_ph_ -= 1.0f;
            const float curve = std::pow(pump_ph_, 0.35f + sens * 1.4f);
            const float gain = 1.0f - attack * (1.0f - curve);
            wet = x * gain;
            trace_v = gain;
        }

        if ((++viz_cnt_ & 511) == 0) {
            viz_trace[(viz_cnt_ >> 9) & (VIZ_N - 1)] = std::clamp(trace_v, 0.0f, 1.0f);
        }

        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - m) + wet * m;
    }

private:
    float env_ = 0.0f;
    float swell_gain_ = 0.0f;
    float ic1_ = 0.0f, ic2_ = 0.0f;
    float pump_ph_ = 0.0f;
    uint32_t viz_cnt_ = 0;
};

// ============================================================================
// 6. Electric-to-Acoustic Guitar Body Sculptor & 12-String Shimmer
// ============================================================================
class AcousticBodyPedal {
public:
    enum Mode {
        MODE_DREADNOUGHT = 0, // Deep Martin D-28 dreadnought woody resonance + sparkle
        MODE_NYLON       = 1, // Warm classical cedar/nylon parlor body
        MODE_12STRING    = 2, // Dreadnought + high-passed crystalline +12st top-string sparkle!
        MODE_DOBRO       = 3  // Metallic aluminum-cone resonator Dobro bite
    };

    bool enabled = true;
    int mode = MODE_DREADNOUGHT;
    float body = 0.60f;    // Acoustic body cavity resonance
    float top = 0.62f;     // Acoustic top sparkle / 12-string shimmer blend
    float mix = 0.85f;     // Wet/dry blend
    float level = 0.65f;   // Output trim

    float viz_body_env = 0.0f;
    float viz_top_env = 0.0f;

    void reset() noexcept {
        for (int k = 0; k < 4; ++k) ic1_[k] = ic2_[k] = 0.0f;
        hp_z_ = hp_x_ = 0.0f;
        sh_wp_ = 0; sh_ph_ = 0.0f;
        std::memset(sh_buf_, 0, sizeof(sh_buf_));
        viz_body_env = viz_top_env = 0.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        // 4-mode acoustic soundboard & Helmholtz air-cavity resonator bank!
        static constexpr float F_BODY[4][4] = {
            {108.0f, 218.0f, 435.0f, 2850.0f}, // Dreadnought (air + top + back + string air)
            {122.0f, 248.0f, 510.0f, 1650.0f}, // Classical Nylon (warm mellow top)
            {112.0f, 226.0f, 450.0f, 3400.0f}, // 12-String Bright
            {190.0f, 640.0f, 1480.0f, 3100.0f} // Metallic Dobro Resonator Cone!
        };
        static constexpr float Q_BODY[4][4] = {
            {4.5f, 3.8f, 3.2f, 1.4f},
            {4.0f, 3.2f, 2.8f, 1.2f},
            {4.2f, 3.5f, 3.0f, 1.6f},
            {5.0f, 6.5f, 7.2f, 3.5f}
        };

        const int m_idx = std::clamp(mode, 0, 3);
        float body_sum = 0.0f;
        float top_sig = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float g = std::tan(3.14159265f * F_BODY[m_idx][k] / sr);
            const float damp = 1.0f / Q_BODY[m_idx][k];
            const float a1 = 1.0f / (1.0f + g * (g + damp));
            const float a2 = g * a1;
            const float a3 = g * a2;
            const float v3 = x - ic2_[k];
            const float v1 = a1 * ic1_[k] + a2 * v3;
            const float v2 = ic2_[k] + a2 * ic1_[k] + a3 * v3;
            ic1_[k] = 2.0f * v1 - ic1_[k];
            ic2_[k] = 2.0f * v2 - ic2_[k];
            if (k < 3) body_sum += v1 * (k == 0 ? 0.55f : (k == 1 ? 0.45f : 0.35f));
            else       top_sig = v1;
        }

        // Scoop electric magnetic-pickup mid mud (~650 Hz) gently & add crisp piezo top air
        const float hp = 0.88f * (hp_z_ + x - hp_x_);
        hp_x_ = x; hp_z_ = hp;
        float wet = x * 0.55f + body_sum * (0.35f + body * 1.15f) + (top_sig + hp * 0.55f) * (0.25f + top * 1.05f);

        // In 12-STRING mode: blend a crystalline +12st octave-up shimmer on the high strings only!
        if (mode == MODE_12STRING) {
            sh_buf_[sh_wp_] = hp;
            sh_wp_ = (sh_wp_ + 1) & (SH_LEN - 1);
            sh_ph_ -= 1.0f / 1536.0f; // ratio 2.0 -> (1 - 2)/WIN
            sh_ph_ -= std::floor(sh_ph_);
            const float ph2 = sh_ph_ + 0.5f - std::floor(sh_ph_ + 0.5f);
            auto rd = [&](float d) noexcept {
                float rp = static_cast<float>(sh_wp_) - d;
                while (rp < 0.0f) rp += static_cast<float>(SH_LEN);
                const int i0 = static_cast<int>(rp) & (SH_LEN - 1);
                const int i1 = (i0 + 1) & (SH_LEN - 1);
                const float fr = rp - std::floor(rp);
                return sh_buf_[i0] + fr * (sh_buf_[i1] - sh_buf_[i0]);
            };
            const float w1 = 0.5f - 0.5f * std::cos(6.2831853f * sh_ph_);
            const float w2 = 0.5f - 0.5f * std::cos(6.2831853f * ph2);
            const float oct = rd(sh_ph_ * 1536.0f + 8.0f) * w1 + rd(ph2 * 1536.0f + 8.0f) * w2;
            wet += oct * (0.25f + top * 0.65f);
        }

        viz_body_env = std::max(std::fabs(body_sum), viz_body_env * 0.992f);
        viz_top_env  = std::max(std::fabs(top_sig + hp * 0.5f), viz_top_env * 0.992f);

        wet = std::tanh(wet * (0.5f + level * 0.9f));
        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - m) + wet * m;
    }

private:
    static constexpr int SH_LEN = 4096;
    float ic1_[4] = {}, ic2_[4] = {};
    float hp_z_ = 0.0f, hp_x_ = 0.0f;
    float sh_buf_[SH_LEN] = {};
    int sh_wp_ = 0;
    float sh_ph_ = 0.0f;
};

} // namespace nam3
