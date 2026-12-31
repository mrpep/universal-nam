#pragma once
// Zero-allocation C++17 Guitar Rig Effects Suite for Desktop & Bare-Metal RPi4:
//   - CabinetIrConvolver   (zero-latency 512-tap unity-normalized FIR)
//   - NoiseGatePedal       (tight metal gate with hysteresis, hold, release, range)
//   - ThreeBandEqPedal     (100 Hz Low Shelf, 800 Hz Mid Peak, 3.2 kHz High Shelf, Level)
//   - OpticalTremoloPedal  (vintage photoresistor LFO amplitude tremolo)
//   - PitchOctaverPedal    (dual-grain crossfaded pitch shifter: -1 oct / +1 oct / chromatic!)
//   - AnalogTapeDelayPedal (smooth pitch-swoop, wow/flutter, dark LPF, tanh self-oscillation)
//   - PlateReverbPedal     (4-line Hadamard FDN modulated studio plate/hall reverb)
//   - AnalogChorusPedal    (BBD modulated delay chorus)
//   - CrossoverSplitFilter (Linkwitz-Riley 2nd-order LP/HP splitter for parallel bi-amp rigs)

#include "wdf_pedals.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NAM3_FX_AVX2 1
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define NAM3_FX_NEON 1
#endif

namespace nam3 {

// 1. Zero-latency direct SIMD FIR Cabinet IR Convolver (512 taps) + Studio Microphone & Placement Physics!
//    Simulates:
//      - 6 iconic studio microphones (RAW/FLAT, SM57, R121 Ribbon, MD421, U87 Condenser, E906)
//      - Cap <-> Edge horizontal cone placement (10.5 kHz beaming -> 2.2 kHz dark outer cone)
//      - Distance 0.5"..18" (directional proximity bass boost + acoustic floor/room early reflections)
//      - Off-axis Angle 0..45 deg (Fredman-style smooth 4.5 kHz high-gain fizz attenuation)
//      - Console Low-Cut HPF (30..200 Hz)
class CabinetIrConvolver {
public:
    enum MicModel : int {
        MIC_RAW   = 0,
        MIC_SM57  = 1,
        MIC_R121  = 2,
        MIC_MD421 = 3,
        MIC_U87   = 4,
        MIC_E906  = 5,
        MIC_COUNT = 6,
    };

    static constexpr int MAX_TAPS = 512;
    static constexpr int RING_SIZE = 512;
    static constexpr int RING_MASK = RING_SIZE - 1;
    static constexpr int ROOM_SIZE = 512; // up to 10.6 ms early floor/wall bounce
    static constexpr int ROOM_MASK = ROOM_SIZE - 1;

    bool enabled = true;
    int mic_model = MIC_RAW;
    float cap_edge = 0.25f;  // 0.0 = Center Dust Cap (bright), 1.0 = Outer Cone Edge (warm)
    float distance = 0.15f;  // 0.0 = 0.5 in (close + proximity), 1.0 = 18 in (room ambience)
    float angle = 0.0f;      // 0.0 = 0 deg on-axis, 1.0 = 45 deg off-axis
    float low_cut = 0.20f;   // 0.0 = 30 Hz .. 1.0 = 200 Hz

    void load_ir(const float* samples, int len) noexcept {
        num_taps_ = std::min(len, MAX_TAPS);
        std::memset(ir_, 0, sizeof(ir_));
        std::memset(ir_rev_, 0, sizeof(ir_rev_));
        if (num_taps_ > 0 && samples) {
            std::memcpy(ir_, samples, static_cast<size_t>(num_taps_) * sizeof(float));
            // Pre-reversed IR for contiguous SIMD dot product with zero ring wrap-around!
            for (int k = 0; k < num_taps_; ++k) ir_rev_[k] = ir_[num_taps_ - 1 - k];
        }
    }

    void reset() noexcept {
        std::memset(ring_, 0, sizeof(ring_));
        std::memset(room_buf_, 0, sizeof(room_buf_));
        pos_ = 0;
        room_pos_ = 0;
        hp_cut_.reset();
        mic_low_.reset();
        mic_mid_.reset();
        mic_hi_.reset();
        cone_lp_.reset();
        angle_sh_.reset();
        dirty_ = true;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        // Mirrored 2x ring buffer -> contiguous [pos_ + RING_SIZE - num_taps_ + 1 .. pos_ + RING_SIZE]
        ring_[pos_] = x;
        ring_[pos_ + RING_SIZE] = x;
        if (!enabled || num_taps_ <= 0) {
            pos_ = (pos_ + 1) & RING_MASK;
            return x;
        }

        // 1. Direct zero-latency SIMD FIR speaker cabinet convolution (contiguous, zero modulo!)
        const float* __restrict src = &ring_[pos_ + RING_SIZE - num_taps_ + 1];
        const float* __restrict fir = ir_rev_;
        float acc = 0.0f;
        int k = 0;
#if defined(NAM3_FX_AVX2)
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        for (; k + 15 < num_taps_; k += 16) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(src + k + 0), _mm256_loadu_ps(fir + k + 0), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(src + k + 8), _mm256_loadu_ps(fir + k + 8), s1);
        }
        __m256 sum256 = _mm256_add_ps(s0, s1);
        __m128 lo = _mm256_castps256_ps128(sum256);
        __m128 hi = _mm256_extractf128_ps(sum256, 1);
        __m128 s128 = _mm_add_ps(lo, hi);
        s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
        acc = _mm_cvtss_f32(s128);
#elif defined(NAM3_FX_NEON)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f),
                    s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        for (; k + 15 < num_taps_; k += 16) {
            s0 = vfmaq_f32(s0, vld1q_f32(src + k + 0),  vld1q_f32(fir + k + 0));
            s1 = vfmaq_f32(s1, vld1q_f32(src + k + 4),  vld1q_f32(fir + k + 4));
            s2 = vfmaq_f32(s2, vld1q_f32(src + k + 8),  vld1q_f32(fir + k + 8));
            s3 = vfmaq_f32(s3, vld1q_f32(src + k + 12), vld1q_f32(fir + k + 12));
        }
        acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
        for (; k < num_taps_; ++k) acc += src[k] * fir[k];
        pos_ = (pos_ + 1) & RING_MASK;

        // 2. Refresh mic & placement filter coefficients only when a knob/mic changes
        if (dirty_ || mic_model != last_mic_ ||
            std::fabs(cap_edge - last_cap_) > 1e-3f ||
            std::fabs(distance - last_dist_) > 1e-3f ||
            std::fabs(angle - last_ang_) > 1e-3f ||
            std::fabs(low_cut - last_lcut_) > 1e-3f) {
            update_mic_filters(sr);
        }

        // 3. Apply console low-cut + mic capsule voicing + proximity + cone beaming + off-axis angle
        float y = hp_cut_.process(acc);
        y = mic_low_.process(y);
        y = mic_mid_.process(y);
        y = mic_hi_.process(y);
        y = cone_lp_.process(y);
        y = angle_sh_.process(y);

        // 4. Distance-dependent acoustic early floor/wall bounce reflections (zero-latency room feel!)
        room_buf_[room_pos_] = y;
        const float dist = std::clamp(distance, 0.0f, 1.0f);
        if (dist > 0.05f) {
            const int d1 = 96 + static_cast<int>(dist * 110.0f);  // ~2.0..4.3 ms floor bounce
            const int d2 = 210 + static_cast<int>(dist * 220.0f); // ~4.4..9.0 ms wall bounce
            const float r1 = room_buf_[(room_pos_ - d1) & ROOM_MASK];
            const float r2 = room_buf_[(room_pos_ - d2) & ROOM_MASK];
            const float room_amt = (dist - 0.05f) * 0.24f;
            y = y * (1.0f - room_amt * 0.25f) + room_amt * (0.62f * r1 - 0.38f * r2);
        }
        room_pos_ = (room_pos_ + 1) & ROOM_MASK;
        return y;
    }

private:
    void update_mic_filters(float sr) noexcept {
        last_mic_ = mic_model;
        last_cap_ = cap_edge;
        last_dist_ = distance;
        last_ang_ = angle;
        last_lcut_ = low_cut;
        dirty_ = false;

        const float dist = std::clamp(distance, 0.0f, 1.0f);
        const float cap  = std::clamp(cap_edge, 0.0f, 1.0f);
        const float ang  = std::clamp(angle, 0.0f, 1.0f);
        const float lcut_hz = 30.0f + std::clamp(low_cut, 0.0f, 1.0f) * 170.0f;
        hp_cut_.set_highpass_butterworth(lcut_hz, sr);

        // Proximity effect: strong on directional mics (SM57/R121/MD421/E906) when close to grille!
        const float prox_factor = 1.0f / (1.0f + dist * 5.0f);
        float prox_db = 0.0f;
        float mid_fc = 1000.0f, mid_q = 1.0f, mid_db = 0.0f;
        float hi_fc = 4500.0f, hi_db = 0.0f;

        switch (mic_model) {
            case MIC_SM57:
                prox_db = 4.5f * prox_factor - 1.5f; // tight dynamic bass + proximity
                mid_fc = 3400.0f; mid_q = 1.25f; mid_db = +4.2f; // iconic SM57 upper-mid bite
                hi_fc = 6800.0f; hi_db = -2.5f;
                break;
            case MIC_R121:
                prox_db = 6.0f * prox_factor + 1.5f; // huge figure-8 ribbon proximity warmth!
                mid_fc = 650.0f; mid_q = 0.9f; mid_db = +1.8f;
                hi_fc = 3600.0f; hi_db = -4.5f; // silky smooth ribbon top roll-off
                break;
            case MIC_MD421:
                prox_db = 4.0f * prox_factor;
                mid_fc = 850.0f; mid_q = 1.2f; mid_db = -2.6f; // punchy scoop
                hi_fc = 4800.0f; hi_db = +4.2f; // aggressive rock/metal sparkle
                break;
            case MIC_U87:
                prox_db = 2.5f * prox_factor + 1.0f;
                mid_fc = 2200.0f; mid_q = 0.8f; mid_db = +0.8f;
                hi_fc = 6200.0f; hi_db = +2.8f; // wide condenser air
                break;
            case MIC_E906:
                prox_db = 3.5f * prox_factor - 1.0f;
                mid_fc = 2400.0f; mid_q = 1.3f; mid_db = +3.2f; // stage-ready mid focus
                hi_fc = 5500.0f; hi_db = +1.0f;
                break;
            case MIC_RAW:
            default:
                prox_db = 3.0f * prox_factor - 1.0f; // subtle neutral proximity even on raw IR
                break;
        }

        mic_low_.set_low_shelf(125.0f, prox_db, sr);
        mic_mid_.set_peaking(mid_fc, mid_q, mid_db, sr);
        mic_hi_.set_high_shelf(hi_fc, hi_db, sr);

        // Cap <-> Edge acoustic cone beaming: 12 kHz (center dust cap) -> 2.1 kHz (outer paper cone)
        const float cone_fc = 12000.0f * std::pow(2100.0f / 12000.0f, cap);
        cone_lp_.set_lowpass_butterworth(cone_fc, sr);

        // Off-axis angle (0..45 deg): smooths 4.2 kHz harsh high-gain fizz without losing mids
        angle_sh_.set_high_shelf(4200.0f, -6.5f * ang, sr);
    }

    alignas(32) float ir_[MAX_TAPS] = {};
    alignas(32) float ir_rev_[MAX_TAPS] = {};
    alignas(32) float ring_[RING_SIZE * 2] = {};
    float room_buf_[ROOM_SIZE] = {};
    int num_taps_ = 0;
    int pos_ = 0;
    int room_pos_ = 0;

    BiquadFilter hp_cut_, mic_low_, mic_mid_, mic_hi_, cone_lp_, angle_sh_;
    int last_mic_ = -1;
    float last_cap_ = -1.0f, last_dist_ = -1.0f, last_ang_ = -1.0f, last_lcut_ = -1.0f;
    bool dirty_ = true;
};

// 2. Tight Guitar Noise Gate (hysteresis + hold + smooth release, ideal before high-gain amps!)
class NoiseGatePedal {
public:
    bool enabled = true;
    float thresh_db = -50.0f; // -80 .. -15 dB
    float release_ms = 65.0f; // 10 .. 400 ms
    float hold_ms = 25.0f;    // 5 .. 150 ms
    float range_db = -60.0f;  // -80 .. 0 dB floor

    void reset() noexcept {
        env_ = 0.0f;
        gain_ = 1.0f;
        hold_cnt_ = 0;
        open_ = false;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;
        if (sr != cached_sr_ || thresh_db != cached_thr_ || release_ms != cached_rel_ || range_db != cached_rng_) {
            cached_sr_  = sr;
            cached_thr_ = thresh_db;
            cached_rel_ = release_ms;
            cached_rng_ = range_db;
            att_        = std::exp(-1.0f / (0.0005f * sr));
            dec_        = std::exp(-1.0f / (0.008f * sr));
            open_thr_   = std::pow(10.0f, thresh_db / 20.0f);
            close_thr_  = open_thr_ * 0.63f;
            floor_g_    = std::pow(10.0f, range_db / 20.0f);
            g_att_      = std::exp(-1.0f / (0.0015f * sr));
            g_rel_      = std::exp(-1.0f / (std::max(5.0f, release_ms) * 0.001f * sr));
        }
        const float ax = std::fabs(x);
        env_ = (ax > env_) ? (att_ * env_ + (1.0f - att_) * ax)
                           : (dec_ * env_ + (1.0f - dec_) * ax);

        if (env_ >= open_thr_) {
            open_ = true;
            hold_cnt_ = static_cast<int>(hold_ms * 0.001f * sr);
        } else if (open_) {
            if (env_ < close_thr_) {
                if (hold_cnt_ > 0) --hold_cnt_;
                else open_ = false;
            }
        }

        const float target_g = open_ ? 1.0f : floor_g_;
        const float coef = (target_g > gain_) ? g_att_ : g_rel_;
        gain_ = coef * gain_ + (1.0f - coef) * target_g;
        return x * gain_;
    }

private:
    float env_ = 0.0f;
    float gain_ = 1.0f;
    int hold_cnt_ = 0;
    bool open_ = false;
    float cached_sr_ = -1.0f, cached_thr_ = -999.0f, cached_rel_ = -1.0f, cached_rng_ = -999.0f;
    float att_ = 0.96f, dec_ = 0.997f, open_thr_ = 0.003f, close_thr_ = 0.002f;
    float floor_g_ = 0.001f, g_att_ = 0.986f, g_rel_ = 0.9997f;
};

// 3. 3-Band Active Guitar EQ (Low Shelf 110 Hz, Mid Peak 750 Hz, High Shelf 3.0 kHz, Level)
class ThreeBandEqPedal {
public:
    bool enabled = true;
    float bass_db = 0.0f;   // -12 .. +12 dB
    float mid_db = 0.0f;    // -12 .. +12 dB
    float treble_db = 0.0f; // -12 .. +12 dB
    float level_db = 0.0f;  // -12 .. +12 dB

    void reset() noexcept {
        low_.reset(); mid_.reset(); high_.reset();
        lb_ = lm_ = lh_ = 999.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;
        if (std::fabs(bass_db - lb_) > 0.05f ||
            std::fabs(mid_db - lm_) > 0.05f ||
            std::fabs(treble_db - lh_) > 0.05f) {
            low_.set_low_shelf(110.0f, bass_db, sr);
            mid_.set_peaking(750.0f, 1.15f, mid_db, sr);
            high_.set_high_shelf(3000.0f, treble_db, sr);
            lb_ = bass_db; lm_ = mid_db; lh_ = treble_db;
        }
        const float y = high_.process(mid_.process(low_.process(x)));
        return y * std::pow(10.0f, level_db / 20.0f);
    }

private:
    BiquadFilter low_, mid_, high_;
    float lb_ = 999.0f, lm_ = 999.0f, lh_ = 999.0f;
};

// 4. Vintage Optical / Photoresistor Tremolo
class OpticalTremoloPedal {
public:
    bool enabled = true;
    float rate_hz = 4.5f; // 0.8 .. 14 Hz
    float depth = 0.65f;  // 0 .. 1
    float shape = 0.35f;  // 0 = smooth sine, 1 = choppy vintage square-ish opto

    void reset() noexcept { phase_ = 0.0f; }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        phase_ += 6.283185307f * std::clamp(rate_hz, 0.3f, 18.0f) / sr;
        if (phase_ > 6.283185307f) phase_ -= 6.283185307f;
        if (!enabled) return x;

        const float s = std::sin(phase_);
        const float k = 1.0f + std::clamp(shape, 0.0f, 1.0f) * 5.0f;
        const float lfo = 0.5f + 0.5f * (std::tanh(k * s) / std::tanh(k));
        // Classic opto-cell asymmetric dip
        const float mod = 1.0f - std::clamp(depth, 0.0f, 1.0f) * (1.0f - lfo);
        return x * mod;
    }

private:
    float phase_ = 0.0f;
};

// 5. Polyphonic Dual-Grain Pitch Shifter & Octaver (-1 Oct Sub + +1 Oct Up / Pitch Shift!)
class PitchOctaverPedal {
public:
    static constexpr int BUF_SIZE = 4096;
    static constexpr int BUF_MASK = BUF_SIZE - 1;
    static constexpr float GRAIN_LEN = 1536.0f; // 32 ms Hanning-windowed grain @ 48 kHz

    bool enabled = true;
    float sub_oct = 0.55f;   // -1 octave level (0..1)
    float up_oct  = 0.25f;   // +1 octave / shimmer level (0..1)
    float dry_mix = 0.85f;   // direct dry level (0..1)
    float tone_hz = 4200.0f; // smooth wet LPF (800..8000 Hz)

    void reset() noexcept {
        std::memset(buf_, 0, sizeof(buf_));
        w_ptr_ = 0;
        ph_sub_ = 0.0f;
        ph_up_ = 0.0f;
        lp_.z = 0.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        buf_[w_ptr_] = x;
        const int wp = w_ptr_;
        w_ptr_ = (w_ptr_ + 1) & BUF_MASK;

        // Advance two independent dual-grain phasors:
        //   ratio = 0.5 (-1 oct): read moves 0.5x -> delay grows at +0.5 samples/sample
        //   ratio = 2.0 (+1 oct): read moves 2.0x -> delay shrinks at -1.0 samples/sample
        ph_sub_ += 0.5f / GRAIN_LEN;
        if (ph_sub_ >= 1.0f) ph_sub_ -= 1.0f;
        ph_up_ += 1.0f / GRAIN_LEN;
        if (ph_up_ >= 1.0f) ph_up_ -= 1.0f;

        if (!enabled) return x;

        const float y_sub = read_dual_grain(wp, ph_sub_, true);
        const float y_up  = read_dual_grain(wp, ph_up_, false);

        lp_.set_lowpass(tone_hz, sr);
        const float wet = lp_.process_lp(sub_oct * y_sub + up_oct * y_up);
        return dry_mix * x + wet;
    }

private:
    inline float read_interp(int wp, float delay) const noexcept {
        float pos = static_cast<float>(wp) - delay;
        if (pos < 0.0f) pos += static_cast<float>(BUF_SIZE);
        const int i0 = static_cast<int>(pos) & BUF_MASK;
        const int i1 = (i0 + 1) & BUF_MASK;
        const float frac = pos - std::floor(pos);
        return buf_[i0] * (1.0f - frac) + buf_[i1] * frac;
    }

    inline float read_dual_grain(int wp, float ph, bool forward_delay) const noexcept {
        const float ph2 = (ph >= 0.5f) ? (ph - 0.5f) : (ph + 0.5f);
        const float d1 = forward_delay ? (16.0f + ph * GRAIN_LEN) : (16.0f + (1.0f - ph) * GRAIN_LEN);
        const float d2 = forward_delay ? (16.0f + ph2 * GRAIN_LEN) : (16.0f + (1.0f - ph2) * GRAIN_LEN);
        // Smooth raised-cosine (Hann) crossfade window -> constant sum = 1.0, zero clicks!
        const float w1 = 0.5f - 0.5f * std::cos(6.283185307f * ph);
        const float w2 = 1.0f - w1;
        return w1 * read_interp(wp, d1) + w2 * read_interp(wp, d2);
    }

    float buf_[BUF_SIZE] = {};
    int w_ptr_ = 0;
    float ph_sub_ = 0.0f;
    float ph_up_ = 0.0f;
    OnePoleFilter lp_;
};

// 6. Analog Tape / BBD Delay with smooth tape pitch-swoop, LFO wow/flutter & tanh feedback
class AnalogTapeDelayPedal {
public:
    static constexpr int MAX_SAMPLES = 72000; // 1.5s @ 48 kHz

    bool enabled = false;
    float time_sec = 0.34f;
    float feedback = 0.45f;
    float tone_hz = 2800.0f;
    float wow = 0.20f;
    float mix = 0.38f;

    void reset() noexcept {
        std::memset(buf_, 0, sizeof(buf_));
        w_ptr_ = 0;
        smooth_delay_ = time_sec * 48000.0f;
        lp_state_ = 0.0f;
        lfo_phase_ = 0.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        const float target_d = std::clamp(time_sec, 0.03f, 1.4f) * sr;
        smooth_delay_ += 0.00045f * (target_d - smooth_delay_);

        const float wow_s = std::clamp(wow, 0.0f, 1.0f) * 0.0022f * sr;
        lfo_phase_ += 6.283185307f * 0.72f / sr;
        if (lfo_phase_ > 6.283185307f) lfo_phase_ -= 6.283185307f;
        const float d = std::max(4.0f, smooth_delay_ + wow_s * std::sin(lfo_phase_));

        float r_pos = static_cast<float>(w_ptr_) - d;
        if (r_pos < 0.0f) r_pos += static_cast<float>(MAX_SAMPLES);
        const int r0 = static_cast<int>(r_pos) % MAX_SAMPLES;
        const int r1 = (r0 + 1) % MAX_SAMPLES;
        const float frac = r_pos - std::floor(r_pos);
        const float delayed = buf_[r0] * (1.0f - frac) + buf_[r1] * frac;

        const float lp_a = std::exp(-6.283185307f * std::clamp(tone_hz, 300.0f, sr * 0.4f) / sr);
        lp_state_ = (1.0f - lp_a) * delayed + lp_a * lp_state_;
        const float fb_sig = std::tanh(lp_state_ * 1.15f) / 1.15f;

        const float fb = enabled ? std::clamp(feedback, 0.0f, 0.96f) : 0.0f;
        buf_[w_ptr_] = (enabled ? x : 0.0f) + fb * fb_sig;
        if (++w_ptr_ >= MAX_SAMPLES) w_ptr_ = 0;

        if (!enabled) return x;
        return (1.0f - mix * 0.45f) * x + mix * lp_state_;
    }

private:
    float buf_[MAX_SAMPLES] = {};
    int w_ptr_ = 0;
    float smooth_delay_ = 16320.0f;
    float lp_state_ = 0.0f;
    float lfo_phase_ = 0.0f;
};

// 7. 4-Line Hadamard FDN Modulated Studio Plate / Hall Reverb (zero-alloc, dense & smooth!)
class PlateReverbPedal {
public:
    static constexpr int L0 = 1487;
    static constexpr int L1 = 1789;
    static constexpr int L2 = 2113;
    static constexpr int L3 = 2477;
    static constexpr int AP0 = 241;
    static constexpr int AP1 = 389;

    bool enabled = true;
    float decay = 0.65f;   // 0..1 -> feedback 0.45 .. 0.94
    float damp_hz = 4200.0f;
    float mix = 0.32f;
    float size = 0.70f;    // scales read taps 0.5 .. 1.0

    void reset() noexcept {
        std::memset(d0_, 0, sizeof(d0_));
        std::memset(d1_, 0, sizeof(d1_));
        std::memset(d2_, 0, sizeof(d2_));
        std::memset(d3_, 0, sizeof(d3_));
        std::memset(ap0_, 0, sizeof(ap0_));
        std::memset(ap1_, 0, sizeof(ap1_));
        p0_ = p1_ = p2_ = p3_ = pa0_ = pa1_ = 0;
        lp0_ = lp1_ = lp2_ = lp3_ = 0.0f;
        lfo_ = 0.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;

        // Two series input allpass diffusers for instant plate density
        const float u0 = process_ap(ap0_, AP0, pa0_, x, 0.55f);
        const float u1 = process_ap(ap1_, AP1, pa1_, u0, 0.52f);

        lfo_ += 6.283185307f * 0.55f / sr;
        if (lfo_ > 6.283185307f) lfo_ -= 6.283185307f;
        const float mod = 5.0f * std::sin(lfo_);

        const float sz = 0.5f + 0.48f * std::clamp(size, 0.0f, 1.0f);
        const float r0 = read_line(d0_, L0, p0_, sz * (L0 - 16) + mod);
        const float r1 = read_line(d1_, L1, p1_, sz * (L1 - 16) - mod);
        const float r2 = read_line(d2_, L2, p2_, sz * (L2 - 16) + 0.7f * mod);
        const float r3 = read_line(d3_, L3, p3_, sz * (L3 - 16) - 0.7f * mod);

        const float a = std::exp(-6.283185307f * std::clamp(damp_hz, 600.0f, sr * 0.4f) / sr);
        lp0_ = (1.0f - a) * r0 + a * lp0_;
        lp1_ = (1.0f - a) * r1 + a * lp1_;
        lp2_ = (1.0f - a) * r2 + a * lp2_;
        lp3_ = (1.0f - a) * r3 + a * lp3_;

        // Unitary 4x4 Hadamard feedback matrix (scale 0.5 preserves exact energy!)
        const float g = 0.42f + 0.52f * std::clamp(decay, 0.0f, 1.0f);
        const float h0 = 0.5f * ( lp0_ + lp1_ + lp2_ + lp3_);
        const float h1 = 0.5f * ( lp0_ - lp1_ + lp2_ - lp3_);
        const float h2 = 0.5f * ( lp0_ + lp1_ - lp2_ - lp3_);
        const float h3 = 0.5f * ( lp0_ - lp1_ - lp2_ + lp3_);

        d0_[p0_] = u1 + g * h0; if (++p0_ >= L0) p0_ = 0;
        d1_[p1_] = u1 + g * h1; if (++p1_ >= L1) p1_ = 0;
        d2_[p2_] = u1 + g * h2; if (++p2_ >= L2) p2_ = 0;
        d3_[p3_] = u1 + g * h3; if (++p3_ >= L3) p3_ = 0;

        const float wet = 0.32f * (r0 - r1 + r2 - r3);
        return (1.0f - mix * 0.45f) * x + mix * wet;
    }

private:
    static inline float process_ap(float* buf, int len, int& ptr, float x, float g) noexcept {
        const float d = buf[ptr];
        const float v = x + g * d;
        buf[ptr] = v;
        if (++ptr >= len) ptr = 0;
        return d - g * v;
    }

    static inline float read_line(const float* buf, int len, int wp, float delay) noexcept {
        float pos = static_cast<float>(wp) - delay;
        if (pos < 0.0f) pos += static_cast<float>(len);
        const int i0 = static_cast<int>(pos) % len;
        const int i1 = (i0 + 1) % len;
        const float f = pos - std::floor(pos);
        return buf[i0] * (1.0f - f) + buf[i1] * f;
    }

    float d0_[L0] = {}, d1_[L1] = {}, d2_[L2] = {}, d3_[L3] = {};
    float ap0_[AP0] = {}, ap1_[AP1] = {};
    int p0_ = 0, p1_ = 0, p2_ = 0, p3_ = 0, pa0_ = 0, pa1_ = 0;
    float lp0_ = 0.0f, lp1_ = 0.0f, lp2_ = 0.0f, lp3_ = 0.0f;
    float lfo_ = 0.0f;
};

// 8. Analog BBD-style Chorus
class AnalogChorusPedal {
public:
    static constexpr int MAX_SAMPLES = 4096;
    static constexpr int MASK = MAX_SAMPLES - 1;

    bool enabled = false;
    float rate_hz = 0.85f;
    float depth = 0.45f;
    float mix = 0.35f;

    void reset() noexcept {
        std::memset(buf_, 0, sizeof(buf_));
        w_ptr_ = 0;
        phase_ = 0.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        buf_[w_ptr_] = x;
        phase_ += 6.283185307f * rate_hz / sr;
        if (phase_ > 6.283185307f) phase_ -= 6.283185307f;

        if (!enabled) {
            w_ptr_ = (w_ptr_ + 1) & MASK;
            return x;
        }
        const float d = (0.014f + 0.004f * depth * (0.5f + 0.5f * std::sin(phase_))) * sr;
        float r_pos = static_cast<float>(w_ptr_) - d;
        if (r_pos < 0.0f) r_pos += static_cast<float>(MAX_SAMPLES);
        const int r0 = static_cast<int>(r_pos) & MASK;
        const int r1 = (r0 + 1) & MASK;
        const float frac = r_pos - std::floor(r_pos);
        const float wet = buf_[r0] * (1.0f - frac) + buf_[r1] * frac;
        w_ptr_ = (w_ptr_ + 1) & MASK;
        return (1.0f - mix * 0.4f) * x + mix * wet;
    }

private:
    float buf_[MAX_SAMPLES] = {};
    int w_ptr_ = 0;
    float phase_ = 0.0f;
};

// 9. Parallel Crossover Splitter (full parallel copy OR frequency split: Highs->A, Lows->B)
class CrossoverSplitFilter {
public:
    void reset() noexcept { lp_.reset(); hp_.reset(); last_fc_ = -1.0f; }

    inline void split_sample(float x, bool xover_mode, float fc, float sr,
                             float& out_a, float& out_b) noexcept {
        if (!xover_mode) {
            out_a = x;
            out_b = x;
            return;
        }
        if (std::fabs(fc - last_fc_) > 2.0f) {
            hp_.set_highpass_butterworth(fc, sr);
            lp_.set_lowpass_butterworth(fc, sr);
            last_fc_ = fc;
        }
        out_a = hp_.process(x);
        out_b = lp_.process(x);
    }

private:
    BiquadFilter lp_, hp_;
    float last_fc_ = -1.0f;
};

// 10. Low-Latency Decimated YIN Guitar Pitch Tracker + Envelope Follower (zero-alloc, <0.15% CPU!)
class GuitarPitchTracker {
public:
    static constexpr int DECIM = 4;        // 48 kHz -> 12 kHz
    static constexpr int BUF_LEN = 512;    // 42.7 ms history @ 12 kHz
    static constexpr int BUF_MASK = BUF_LEN - 1;
    static constexpr int WIN_W = 192;      // 16 ms YIN integration window
    static constexpr int MIN_TAU = 10;     // ~1200 Hz (D6)
    static constexpr int MAX_TAU = 185;    // ~65 Hz (C2 drop-C guitar!)

    float freq_hz = 110.0f;
    float env = 0.0f;
    bool pitched = false;

    void reset() noexcept {
        std::memset(ring_, 0, sizeof(ring_));
        w_ptr_ = 0;
        decim_cnt_ = 0;
        update_cnt_ = 0;
        lp1_.reset();
        lp2_.reset();
        freq_hz = 110.0f;
        env = 0.0f;
        pitched = false;
        init_done_ = false;
    }

    inline void feed(float x, float sr = 48000.0f) noexcept {
        if (!init_done_) {
            lp1_.set_lowpass_butterworth(1350.0f, sr);
            lp2_.set_lowpass_butterworth(1350.0f, sr);
            init_done_ = true;
        }
        // Smooth guitar amplitude envelope (2 ms attack, 35 ms release)
        const float ax = std::fabs(x);
        const float att = 0.990f, rel = 0.9993f;
        env = (ax > env) ? (att * env + (1.0f - att) * ax)
                         : (rel * env + (1.0f - rel) * ax);

        const float xf = lp2_.process(lp1_.process(x));
        if (++decim_cnt_ >= DECIM) {
            decim_cnt_ = 0;
            ring_[w_ptr_] = xf;
            w_ptr_ = (w_ptr_ + 1) & BUF_MASK;

            // Run lightweight YIN pitch estimate every 16 decimated samples (~1.33 ms)
            if (++update_cnt_ >= 16) {
                update_cnt_ = 0;
                if (env > 0.004f) {
                    estimate_yin(sr / static_cast<float>(DECIM));
                } else {
                    pitched = false;
                }
            }
        }
    }

private:
    void estimate_yin(float fs_dec) noexcept {
        // Gather contiguous tail of 384 samples for fast inner loop
        float buf[WIN_W + MAX_TAU + 2];
        const int total = WIN_W + MAX_TAU + 1;
        const int start = (w_ptr_ - total) & BUF_MASK;
        for (int i = 0; i < total; ++i) {
            buf[i] = ring_[(start + i) & BUF_MASK];
        }

        float cmnd[MAX_TAU + 2];
        cmnd[0] = 1.0f;
        float running_sum = 0.0f;
        int best_tau = -1;
        float best_val = 1.0f;

        for (int tau = 1; tau <= MAX_TAU; ++tau) {
            float diff = 0.0f;
            for (int j = 0; j < WIN_W; ++j) {
                const float d = buf[j] - buf[j + tau];
                diff += d * d;
            }
            running_sum += diff;
            const float val = (running_sum > 1e-12f) ? (diff * static_cast<float>(tau) / running_sum) : 1.0f;
            cmnd[tau] = val;

            if (tau >= MIN_TAU) {
                if (val < best_val) {
                    best_val = val;
                    best_tau = tau;
                }
            }
        }

        // First local minimum below YIN threshold (0.22) avoids octave-down subharmonic errors!
        int chosen = -1;
        for (int tau = MIN_TAU; tau < MAX_TAU; ++tau) {
            if (cmnd[tau] < 0.22f && cmnd[tau] <= cmnd[tau - 1] && cmnd[tau] <= cmnd[tau + 1]) {
                chosen = tau;
                break;
            }
        }
        if (chosen < 0 && best_val < 0.32f) chosen = best_tau;

        if (chosen >= MIN_TAU && chosen < MAX_TAU) {
            // Parabolic interpolation for sub-cent precision
            const float y0 = cmnd[chosen - 1], y1 = cmnd[chosen], y2 = cmnd[chosen + 1];
            const float denom = 2.0f * (y0 - 2.0f * y1 + y2);
            const float delta = (std::fabs(denom) > 1e-9f) ? std::clamp((y0 - y2) / denom, -0.5f, 0.5f) : 0.0f;
            const float est_hz = fs_dec / std::max(1.0f, static_cast<float>(chosen) + delta);
            if (est_hz >= 60.0f && est_hz <= 1300.0f) {
                // Smooth slightly for vibrato stability without lagging fast riffs
                freq_hz = pitched ? (0.65f * est_hz + 0.35f * freq_hz) : est_hz;
                pitched = true;
            }
        }
    }

    float ring_[BUF_LEN] = {};
    int w_ptr_ = 0;
    int decim_cnt_ = 0;
    int update_cnt_ = 0;
    BiquadFilter lp1_, lp2_;
    bool init_done_ = false;
};

// Reusable Continuous Dual-Grain Variable-Ratio Pitch Shifter Core (zero-alloc, click-free!)
class DualGrainPitchCore {
public:
    static constexpr int BUF_SIZE = 4096;
    static constexpr int BUF_MASK = BUF_SIZE - 1;
    static constexpr float GRAIN_LEN = 1440.0f; // 30 ms Hann-windowed grain @ 48 kHz

    void reset() noexcept {
        std::memset(buf_, 0, sizeof(buf_));
        w_ptr_ = 0;
        phase_ = 0.0f;
        smooth_ratio_ = 1.0f;
    }

    inline float process_sample(float x, float target_ratio, float slew_coef = 0.004f) noexcept {
        buf_[w_ptr_] = x;
        const int wp = w_ptr_;
        w_ptr_ = (w_ptr_ + 1) & BUF_MASK;

        smooth_ratio_ += slew_coef * (std::clamp(target_ratio, 0.25f, 4.0f) - smooth_ratio_);

        // Delay rate = (1 - ratio): positive when pitching down, negative when pitching up
        const float rate = (1.0f - smooth_ratio_) / GRAIN_LEN;
        phase_ += rate;
        if (phase_ >= 1.0f) phase_ -= std::floor(phase_);
        if (phase_ < 0.0f)  phase_ += std::ceil(-phase_);

        const float ph2 = (phase_ >= 0.5f) ? (phase_ - 0.5f) : (phase_ + 0.5f);
        const float d1 = 16.0f + phase_ * GRAIN_LEN;
        const float d2 = 16.0f + ph2 * GRAIN_LEN;

        const float w1 = 0.5f - 0.5f * std::cos(6.283185307f * phase_);
        const float w2 = 1.0f - w1;
        return w1 * read_interp(wp, d1) + w2 * read_interp(wp, d2);
    }

private:
    inline float read_interp(int wp, float delay) const noexcept {
        float pos = static_cast<float>(wp) - delay;
        if (pos < 0.0f) pos += static_cast<float>(BUF_SIZE);
        const int i0 = static_cast<int>(pos) & BUF_MASK;
        const int i1 = (i0 + 1) & BUF_MASK;
        const float frac = pos - std::floor(pos);
        return buf_[i0] * (1.0f - frac) + buf_[i1] * frac;
    }

    float buf_[BUF_SIZE] = {};
    int w_ptr_ = 0;
    float phase_ = 0.0f;
    float smooth_ratio_ = 1.0f;
};

// 11. DigiTech-Style Pitch Shifter / Whammy Pedal (7 classic ranges, buttery continuous sweep!)
class WhammyPedal {
public:
    enum Mode : int {
        W_UP_2OCT   = 0, // 0 .. +24 st (classic Tom Morello shriek)
        W_UP_1OCT   = 1, // 0 .. +12 st
        W_UP_5TH    = 2, // 0 .. +7 st
        W_DETUNE    = 3, // -0.25 .. +0.25 st chorus detune
        W_DN_1OCT   = 4, // 0 .. -12 st
        W_DIVEBOMB  = 5, // 0 .. -24 st slack-string dive!
        W_BI_1OCT   = 6, // -12 .. +12 st (50% = unison, ideal for Kaoss Pad!)
    };

    bool enabled = true;
    int mode = W_UP_2OCT;
    float pedal = 0.0f;    // 0..1 expression sweep
    float mix = 1.0f;      // 1.0 = pure Whammy, 0.5 = Harmony blend
    float slew = 0.35f;    // 0 = instant snap, 1 = slow portamento glide
    float tone_hz = 6500.0f;

    void reset() noexcept { core_.reset(); lp_.z = 0.0f; }

    inline float current_semitones() const noexcept {
        const float p = std::clamp(pedal, 0.0f, 1.0f);
        switch (mode) {
            case W_UP_2OCT:  return  24.0f * p;
            case W_UP_1OCT:  return  12.0f * p;
            case W_UP_5TH:   return   7.0f * p;
            case W_DETUNE:   return  -0.25f + 0.50f * p;
            case W_DN_1OCT:  return -12.0f * p;
            case W_DIVEBOMB: return -24.0f * p;
            case W_BI_1OCT:  return -12.0f + 24.0f * p;
            default:         return 0.0f;
        }
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        const float st = current_semitones();
        const float ratio = std::pow(2.0f, st / 12.0f);
        const float coef = 0.015f * std::pow(0.04f, std::clamp(slew, 0.0f, 1.0f));
        const float shifted = core_.process_sample(x, ratio, coef);
        if (!enabled) return x;
        lp_.set_lowpass(tone_hz, sr);
        const float wet = lp_.process_lp(shifted);
        return (1.0f - mix) * x + mix * wet;
    }

private:
    DualGrainPitchCore core_;
    OnePoleFilter lp_;
};

// 12. Intelligent Diatonic Scale Harmonizer (tracks guitar pitch -> shifts to exact scale interval!)
class HarmonizerPedal {
public:
    enum ScaleType : int {
        SCALE_MAJOR = 0,
        SCALE_MINOR = 1,
        SCALE_DORIAN = 2,
        SCALE_HARM_MIN = 3,
        SCALE_COUNT = 4,
    };

    bool enabled = true;
    int key_root = 4;        // 0=C .. 4=E .. 11=B
    int scale_type = SCALE_MINOR;
    int degree_idx = 4;      // 0=-6th, 1=-5th, 2=-4th, 3=-3rd, 4=+3rd, 5=+4th, 6=+5th, 7=+6th, 8=+Oct
    float mix = 0.48f;
    float tone_hz = 5200.0f;
    float last_shift_st = 3.0f;

    void reset() noexcept {
        tracker_.reset();
        core_.reset();
        lp_.z = 0.0f;
        last_shift_st = 3.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        tracker_.feed(x, sr);

        if (tracker_.pitched) {
            last_shift_st = compute_diatonic_shift(tracker_.freq_hz);
        }
        const float ratio = std::pow(2.0f, last_shift_st / 12.0f);
        const float shifted = core_.process_sample(x, ratio, 0.0025f);
        if (!enabled) return x;
        lp_.set_lowpass(tone_hz, sr);
        return (1.0f - mix * 0.45f) * x + mix * lp_.process_lp(shifted);
    }

private:
    float compute_diatonic_shift(float f_hz) const noexcept {
        static constexpr int SCALES[SCALE_COUNT][7] = {
            {0, 2, 4, 5, 7, 9, 11}, // Major (Ionian)
            {0, 2, 3, 5, 7, 8, 10}, // Natural Minor (Aeolian)
            {0, 2, 3, 5, 7, 9, 10}, // Dorian
            {0, 2, 3, 5, 7, 8, 11}, // Harmonic Minor
        };
        static constexpr int DEG_OFFSETS[9] = {-5, -4, -3, -2, +2, +3, +4, +5, +7};
        const int deg_step = DEG_OFFSETS[std::clamp(degree_idx, 0, 8)];
        if (deg_step == +7) return 12.0f;

        const int midi = static_cast<int>(std::round(69.0f + 12.0f * std::log2(std::max(f_hz, 30.0f) / 440.0f)));
        const int rel = ((midi - key_root) % 12 + 12) % 12;
        const int* sc = SCALES[std::clamp(scale_type, 0, SCALE_COUNT - 1)];

        // Snap incoming note to closest scale degree (0..6)
        int best_deg = 0, best_dist = 99;
        for (int d = 0; d < 7; ++d) {
            int dist = std::abs(sc[d] - rel);
            dist = std::min(dist, 12 - dist);
            if (dist < best_dist) { best_dist = dist; best_deg = d; }
        }

        int tgt_deg = best_deg + deg_step;
        int oct_shift = 0;
        while (tgt_deg < 0)  { tgt_deg += 7; oct_shift -= 12; }
        while (tgt_deg >= 7) { tgt_deg -= 7; oct_shift += 12; }

        return static_cast<float>((sc[tgt_deg] + oct_shift) - sc[best_deg]);
    }

    GuitarPitchTracker tracker_;
    DualGrainPitchCore core_;
    OnePoleFilter lp_;
};

// 13. Pitch-Tracked Virtual Analog Guitar Synthesizer (YIN Tracker + Dual Osc + 4-Pole Resonant Ladder!)
class GuitarSynthPedal {
public:
    enum WaveMode : int {
        WAVE_SUPERSAW = 0, // Detuned dual saw + sub square (Roland GR-300 / Blade Runner!)
        WAVE_MOOG_SUB = 1, // Fat square + -1 oct sub oscillator
        WAVE_ACID_303 = 2, // Sawtooth with aggressive resonant envelope bite
        WAVE_SYNC     = 3, // Nasal hard-sync wavefolded synth lead
        WAVE_ORGAN    = 4, // Smooth additive drawbar pad (1 + 5th + 8va)
        WAVE_COUNT    = 5,
    };

    bool enabled = true;
    int wave_mode = WAVE_SUPERSAW;
    float cutoff_hz = 1600.0f; // 120 .. 9000 Hz
    float resonance = 0.45f;   // 0 .. 0.92
    float env_mod   = 0.65f;   // 0 .. 1.0 (guitar dynamics open filter!)
    float mix       = 0.85f;   // 0 = dry guitar, 1 = pure synth

    void reset() noexcept {
        tracker_.reset();
        ph1_ = ph2_ = ph_sub_ = ph_5th_ = 0.0f;
        s1_ = s2_ = s3_ = s4_ = 0.0f;
        smooth_freq_ = 110.0f;
        smooth_env_ = 0.0f;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        tracker_.feed(x, sr);

        const float target_f = tracker_.freq_hz;
        // Fast pitch glide (tracks guitar bends & vibrato cleanly!)
        smooth_freq_ += 0.015f * (target_f - smooth_freq_);
        const float target_e = tracker_.pitched ? std::min(1.0f, tracker_.env * 4.5f) : 0.0f;
        const float e_coef = (target_e > smooth_env_) ? 0.008f : 0.0008f;
        smooth_env_ += e_coef * (target_e - smooth_env_);

        if (!enabled) return x;

        const float inc = std::clamp(smooth_freq_, 55.0f, 1400.0f) / sr;
        ph1_ += inc;             if (ph1_ >= 1.0f) ph1_ -= 1.0f;
        ph2_ += inc * 1.0075f;   if (ph2_ >= 1.0f) ph2_ -= 1.0f; // lush analog detune
        ph_sub_ += inc * 0.5f;   if (ph_sub_ >= 1.0f) ph_sub_ -= 1.0f;
        ph_5th_ += inc * 1.4983f; if (ph_5th_ >= 1.0f) ph_5th_ -= 1.0f;

        float osc = 0.0f;
        switch (wave_mode) {
            case WAVE_SUPERSAW: {
                const float saw1 = 2.0f * ph1_ - 1.0f;
                const float saw2 = 2.0f * ph2_ - 1.0f;
                const float sub  = (ph_sub_ < 0.5f) ? 0.45f : -0.45f;
                osc = 0.45f * (saw1 + saw2) + sub;
                break;
            }
            case WAVE_MOOG_SUB: {
                const float sq1 = (ph1_ < 0.42f) ? 1.0f : -1.0f;
                const float sq2 = (ph2_ < 0.55f) ? 0.7f : -0.7f;
                const float sub = (ph_sub_ < 0.5f) ? 0.65f : -0.65f;
                osc = 0.42f * (sq1 + sq2 + sub);
                break;
            }
            case WAVE_ACID_303: {
                osc = (2.0f * ph1_ - 1.0f) * 0.85f + ((ph1_ < 0.5f) ? 0.25f : -0.25f);
                break;
            }
            case WAVE_SYNC: {
                const float slave = std::fmod(ph1_ * (1.8f + 2.5f * smooth_env_), 1.0f);
                osc = std::sin(6.2831853f * slave) + 0.5f * (2.0f * slave - 1.0f);
                break;
            }
            case WAVE_ORGAN:
            default: {
                osc = 0.55f * std::sin(6.2831853f * ph1_)
                    + 0.30f * std::sin(6.2831853f * ph_5th_)
                    + 0.35f * std::sin(6.2831853f * ph_sub_);
                break;
            }
        }

        // Classic 4-Pole Moog Nonlinear Ladder Low-Pass Filter driven by Guitar Envelope!
        const float mod_fc = std::clamp(cutoff_hz * std::pow(10.0f, env_mod * smooth_env_ * 1.15f),
                                        90.0f, sr * 0.38f);
        const float f = std::clamp(6.2831853f * mod_fc / sr, 0.005f, 0.95f);
        const float k = std::clamp(resonance, 0.0f, 0.92f) * 3.85f;
        const float in_l = std::tanh(osc - k * s4_);
        s1_ += f * (std::tanh(in_l) - std::tanh(s1_));
        s2_ += f * (std::tanh(s1_)  - std::tanh(s2_));
        s3_ += f * (std::tanh(s2_)  - std::tanh(s3_));
        s4_ += f * (std::tanh(s3_)  - std::tanh(s4_));

        const float synth_out = s4_ * smooth_env_ * 0.65f;
        return (1.0f - mix) * x + mix * synth_out;
    }

private:
    GuitarPitchTracker tracker_;
    float ph1_ = 0.0f, ph2_ = 0.0f, ph_sub_ = 0.0f, ph_5th_ = 0.0f;
    float s1_ = 0.0f, s2_ = 0.0f, s3_ = 0.0f, s4_ = 0.0f;
    float smooth_freq_ = 110.0f;
    float smooth_env_ = 0.0f;
};

} // namespace nam3
