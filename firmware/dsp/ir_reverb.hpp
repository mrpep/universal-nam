#pragma once
// Zero-Latency Uniform Partitioned Overlap-Save (UPOLS) FFT Convolution Reverb Engine.
//
// Designed for Hard Real-Time Bare-Metal RPi4 (ARM64 NEON) & x86_64 (AVX2):
//   - Partition 0 (samples 0..255): Direct zero-latency SIMD FIR -> ZERO added latency!
//   - Partitions 1..P (samples 256..123,135 = up to 2.56 sec @ 48 kHz):
//       512-pt Radix-2 FFT Overlap-Save with NEON/AVX2 complex FMA across FDL!
//   - Zero external FFT libraries, zero audio-thread heap allocations, lock-free IR swap.
//   - Built-in Pre-Delay (0..120 ms), Decay Tail Shaping, Lo-Cut/Hi-Cut Tone, and Wet/Dry Mix.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NAM3_CONV_AVX2 1
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define NAM3_CONV_NEON 1
#endif

namespace nam3 {

// Lightweight zero-dependency in-place Radix-2 Cooley-Tukey FFT (N = 512, split re/im arrays)
class Radix2FFT512 {
public:
    static constexpr int N = 512;
    static constexpr int LOG2N = 9;
    static constexpr int BINS = N / 2 + 1; // 257 non-redundant Hermitian bins

    Radix2FFT512() { init_tables(); }

    void forward_real(const float* __restrict x_in, float* __restrict out_re, float* __restrict out_im) const noexcept {
        alignas(32) float re[N];
        alignas(32) float im[N];
        for (int i = 0; i < N; ++i) {
            const int r = bitrev_[i];
            re[i] = x_in[r];
            im[i] = 0.0f;
        }
        fft_core(re, im, false);
        std::memcpy(out_re, re, BINS * sizeof(float));
        std::memcpy(out_im, im, BINS * sizeof(float));
    }

    void inverse_real(const float* __restrict in_re, const float* __restrict in_im, float* __restrict x_out) const noexcept {
        alignas(32) float re[N];
        alignas(32) float im[N];
        // Reconstruct full Hermitian spectrum in bit-reversed order directly
        for (int i = 0; i < N; ++i) {
            const int r = bitrev_[i];
            if (r < BINS) {
                re[i] = in_re[r];
                im[i] = in_im[r];
            } else {
                const int conj_k = N - r;
                re[i] = in_re[conj_k];
                im[i] = -in_im[conj_k];
            }
        }
        fft_core(re, im, true);
        constexpr float inv_n = 1.0f / static_cast<float>(N);
        for (int i = 0; i < N; ++i) x_out[i] = re[i] * inv_n;
    }

private:
    void init_tables() noexcept {
        for (int i = 0; i < N; ++i) {
            int x = i, r = 0;
            for (int b = 0; b < LOG2N; ++b) {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev_[i] = r;
        }
        constexpr double kPi = 3.14159265358979323846;
        for (int k = 0; k < N / 2; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(N);
            tw_re_[k] = static_cast<float>(std::cos(ang));
            tw_im_[k] = static_cast<float>(std::sin(ang));
        }
    }

    void fft_core(float* __restrict re, float* __restrict im, bool inverse) const noexcept {
        const float sign = inverse ? -1.0f : 1.0f;
        for (int stage = 1; stage <= LOG2N; ++stage) {
            const int m = 1 << stage;
            const int half = m >> 1;
            const int step = N >> stage;
            for (int k = 0; k < N; k += m) {
                for (int j = 0; j < half; ++j) {
                    const int tw_idx = j * step;
                    const float wr = tw_re_[tw_idx];
                    const float wi = tw_im_[tw_idx] * sign;
                    const int i0 = k + j;
                    const int i1 = i0 + half;
                    const float ur = re[i0], ui = im[i0];
                    const float vr = re[i1] * wr - im[i1] * wi;
                    const float vi = re[i1] * wi + im[i1] * wr;
                    re[i0] = ur + vr;
                    im[i0] = ui + vi;
                    re[i1] = ur - vr;
                    im[i1] = ui - vi;
                }
            }
        }
    }

    int bitrev_[N] = {};
    alignas(32) float tw_re_[N / 2] = {};
    alignas(32) float tw_im_[N / 2] = {};
};

// Pre-partitioned frequency-domain Reverb IR (built once at load time, read-only on audio thread!)
struct PreparedReverbIr {
    static constexpr int B = 256;          // Partition size (5.33 ms @ 48 kHz)
    static constexpr int N = 512;          // FFT size (2 * B)
    static constexpr int BINS = 257;       // N/2 + 1
    static constexpr int BINS_PAD = 264;   // Multiple of 8 for clean AVX2/NEON vectorization!
    static constexpr int MAX_PARTS = 480;  // Up to 256 + 480*256 = 123,136 samples = 2.56 sec @ 48kHz!

    std::string name;
    int num_samples = 0;
    int num_parts = 0; // Number of FFT tail partitions (excluding h0)
    float norm_gain = 1.0f;
    alignas(32) float h0_rev[B] = {}; // Reversed samples [0..255] for zero-latency direct SIMD FIR
    // Flattened tail partition spectra: [p * BINS_PAD + bin]
    std::vector<float> H_re;
    std::vector<float> H_im;

    void build(const std::string& ir_name, const float* samples, int len, const Radix2FFT512& fft) {
        name = ir_name;
        const int max_len = B + MAX_PARTS * B;
        num_samples = std::min(len, max_len);
        std::memset(h0_rev, 0, sizeof(h0_rev));
        if (num_samples <= 0 || !samples) {
            num_parts = 0;
            H_re.clear();
            H_im.clear();
            return;
        }

        // Normalize IR energy gently so switching reverb IRs keeps consistent loudness
        double energy = 0.0;
        for (int i = 0; i < num_samples; ++i) energy += static_cast<double>(samples[i]) * samples[i];
        const float norm = (energy > 1e-10) ? static_cast<float>(0.65 / std::sqrt(energy)) : 1.0f;
        norm_gain = norm;

        // Partition 0 (samples 0..255, reversed for contiguous SIMD dot product)
        for (int k = 0; k < B; ++k) {
            const float v = (k < num_samples) ? (samples[k] * norm) : 0.0f;
            h0_rev[B - 1 - k] = v;
        }

        // Tail partitions 1..P
        const int tail_len = std::max(0, num_samples - B);
        num_parts = std::min(MAX_PARTS, (tail_len + B - 1) / B);
        H_re.assign(static_cast<size_t>(num_parts) * BINS_PAD, 0.0f);
        H_im.assign(static_cast<size_t>(num_parts) * BINS_PAD, 0.0f);

        alignas(32) float h_pad[N];
        alignas(32) float tmp_re[BINS];
        alignas(32) float tmp_im[BINS];
        for (int p = 0; p < num_parts; ++p) {
            std::memset(h_pad, 0, sizeof(h_pad));
            const int src_off = (p + 1) * B;
            const int copy_n = std::min(B, num_samples - src_off);
            for (int k = 0; k < copy_n; ++k) h_pad[k] = samples[src_off + k] * norm;
            fft.forward_real(h_pad, tmp_re, tmp_im);
            std::memcpy(&H_re[static_cast<size_t>(p) * BINS_PAD], tmp_re, BINS * sizeof(float));
            std::memcpy(&H_im[static_cast<size_t>(p) * BINS_PAD], tmp_im, BINS * sizeof(float));
        }
    }
};

// Hard Real-Time Zero-Latency Partitioned FFT Convolution Reverb Pedal!
class ConvolutionReverbPedal {
public:
    static constexpr int B = PreparedReverbIr::B;
    static constexpr int N = PreparedReverbIr::N;
    static constexpr int BINS = PreparedReverbIr::BINS;
    static constexpr int BINS_PAD = PreparedReverbIr::BINS_PAD;
    static constexpr int MAX_PARTS = PreparedReverbIr::MAX_PARTS;
    static constexpr int FDL_SLOTS = 512; // Power of 2 >= MAX_PARTS for zero-cost masking
    static constexpr int FDL_MASK = FDL_SLOTS - 1;
    static constexpr int PREDELAY_CAP = 8192; // Up to ~170 ms @ 48 kHz
    static constexpr int PREDELAY_MASK = PREDELAY_CAP - 1;

    bool enabled = true;
    float decay = 1.0f;       // 0.15 .. 1.0 (fraction of tail partitions + smooth end-fade!)
    float mix = 0.35f;        // 0.0 .. 1.0
    float damping = 0.55f;    // 0.0 (bright 16kHz) .. 1.0 (warm dark 1.8kHz)
    float predelay_ms = 12.0f;// 0 .. 120 ms

    void reset() noexcept {
        std::memset(h0_ring_, 0, sizeof(h0_ring_));
        std::memset(in_time_, 0, sizeof(in_time_));
        std::memset(tail_out_, 0, sizeof(tail_out_));
        std::memset(predelay_buf_, 0, sizeof(predelay_buf_));
        std::memset(fdl_re_, 0, sizeof(fdl_re_));
        std::memset(fdl_im_, 0, sizeof(fdl_im_));
        h0_pos_ = 0;
        blk_pos_ = 0;
        fdl_head_ = 0;
        pd_pos_ = 0;
        lp_z_ = 0.0f;
        hp_z_ = 0.0f;
        hp_x_ = 0.0f;
    }

    // Bind a prepared IR (pointer stays valid in PedalboardEngine's reverb_ir_bank_)
    void set_ir(const PreparedReverbIr* ir) noexcept {
        if (ir != ir_) {
            ir_ = ir;
            reset();
        }
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled || !ir_ || ir_->num_samples <= 0) return x;

        // 1. Optional pre-delay (separates dry pick attack from lush convolution space!)
        predelay_buf_[pd_pos_] = x;
        const int pd_samps = std::clamp(static_cast<int>(predelay_ms * 0.001f * sr), 0, PREDELAY_CAP - 2);
        const float x_in = predelay_buf_[(pd_pos_ - pd_samps) & PREDELAY_MASK];
        pd_pos_ = (pd_pos_ + 1) & PREDELAY_MASK;

        // 2. Partition 0: Zero-latency direct 256-tap SIMD FIR (mirrored 2x ring!)
        h0_ring_[h0_pos_] = x_in;
        h0_ring_[h0_pos_ + B] = x_in;
        const float* __restrict src = &h0_ring_[h0_pos_ + 1];
        const float* __restrict fir = ir_->h0_rev;
        float y0 = dot256_simd(src, fir);
        h0_pos_ = (h0_pos_ + 1) & (B - 1);

        // 3. Collect input for FFT tail + read pre-computed tail output sample
        in_time_[B + blk_pos_] = x_in;
        const float y_tail = tail_out_[blk_pos_];
        ++blk_pos_;

        if (blk_pos_ >= B) {
            process_fft_block();
            blk_pos_ = 0;
        }

        // 4. Gentle console HPF (~110 Hz keeps low end tight!) + Damping LPF on wet tail
        float wet = y0 + y_tail;
        const float hp_y = 0.985f * (hp_z_ + wet - hp_x_);
        hp_x_ = wet;
        hp_z_ = hp_y;
        const float lp_a = 0.08f + (1.0f - std::clamp(damping, 0.0f, 1.0f)) * 0.78f;
        lp_z_ += lp_a * (hp_y - lp_z_);
        wet = lp_z_;

        const float m = std::clamp(mix, 0.0f, 1.0f);
        return x * (1.0f - 0.55f * m) + wet * m;
    }

    // Direct impulse helper (bypass tone/mix/predelay) for bit-exact unit verification!
    float process_raw_impulse(float x_in) noexcept {
        if (!ir_ || ir_->num_samples <= 0) return 0.0f;
        h0_ring_[h0_pos_] = x_in;
        h0_ring_[h0_pos_ + B] = x_in;
        const float y0 = dot256_simd(&h0_ring_[h0_pos_ + 1], ir_->h0_rev);
        h0_pos_ = (h0_pos_ + 1) & (B - 1);

        in_time_[B + blk_pos_] = x_in;
        const float y_tail = tail_out_[blk_pos_];
        ++blk_pos_;
        if (blk_pos_ >= B) {
            process_fft_block();
            blk_pos_ = 0;
        }
        return y0 + y_tail;
    }

    const Radix2FFT512& fft() const noexcept { return fft_; }

private:
    static inline float dot256_simd(const float* __restrict a, const float* __restrict b) noexcept {
#if defined(NAM3_CONV_AVX2)
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        for (int k = 0; k < B; k += 16) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 0), _mm256_loadu_ps(b + k + 0), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), s1);
        }
        __m256 sum = _mm256_add_ps(s0, s1);
        __m128 lo = _mm256_castps256_ps128(sum);
        __m128 hi = _mm256_extractf128_ps(sum, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
#elif defined(NAM3_CONV_NEON)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f),
                    s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        for (int k = 0; k < B; k += 16) {
            s0 = vfmaq_f32(s0, vld1q_f32(a + k + 0),  vld1q_f32(b + k + 0));
            s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4),  vld1q_f32(b + k + 4));
            s2 = vfmaq_f32(s2, vld1q_f32(a + k + 8),  vld1q_f32(b + k + 8));
            s3 = vfmaq_f32(s3, vld1q_f32(a + k + 12), vld1q_f32(b + k + 12));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
        float acc = 0.0f;
        for (int k = 0; k < B; ++k) acc += a[k] * b[k];
        return acc;
#endif
    }

    static inline void cmac_bins_simd(
        float* __restrict acc_re, float* __restrict acc_im,
        const float* __restrict x_re, const float* __restrict x_im,
        const float* __restrict h_re, const float* __restrict h_im,
        float weight
    ) noexcept {
#if defined(NAM3_CONV_AVX2)
        const __m256 vw = _mm256_set1_ps(weight);
        for (int k = 0; k < BINS_PAD; k += 8) {
            const __m256 xr = _mm256_load_ps(x_re + k);
            const __m256 xi = _mm256_load_ps(x_im + k);
            const __m256 hr = _mm256_mul_ps(_mm256_loadu_ps(h_re + k), vw);
            const __m256 hi = _mm256_mul_ps(_mm256_loadu_ps(h_im + k), vw);
            __m256 ar = _mm256_load_ps(acc_re + k);
            __m256 ai = _mm256_load_ps(acc_im + k);
            ar = _mm256_fmadd_ps(xr, hr, ar);
            ar = _mm256_fnmadd_ps(xi, hi, ar);
            ai = _mm256_fmadd_ps(xr, hi, ai);
            ai = _mm256_fmadd_ps(xi, hr, ai);
            _mm256_store_ps(acc_re + k, ar);
            _mm256_store_ps(acc_im + k, ai);
        }
#elif defined(NAM3_CONV_NEON)
        const float32x4_t vw = vdupq_n_f32(weight);
        for (int k = 0; k < BINS_PAD; k += 4) {
            const float32x4_t xr = vld1q_f32(x_re + k);
            const float32x4_t xi = vld1q_f32(x_im + k);
            const float32x4_t hr = vmulq_f32(vld1q_f32(h_re + k), vw);
            const float32x4_t hi = vmulq_f32(vld1q_f32(h_im + k), vw);
            float32x4_t ar = vld1q_f32(acc_re + k);
            float32x4_t ai = vld1q_f32(acc_im + k);
            ar = vfmaq_f32(ar, xr, hr);
            ar = vfmsq_f32(ar, xi, hi);
            ai = vfmaq_f32(ai, xr, hi);
            ai = vfmaq_f32(ai, xi, hr);
            vst1q_f32(acc_re + k, ar);
            vst1q_f32(acc_im + k, ai);
        }
#else
        for (int k = 0; k < BINS; ++k) {
            const float hr = h_re[k] * weight;
            const float hi = h_im[k] * weight;
            acc_re[k] += x_re[k] * hr - x_im[k] * hi;
            acc_im[k] += x_re[k] * hi + x_im[k] * hr;
        }
#endif
    }

    void process_fft_block() noexcept {
        // Forward FFT of [prev_256, curr_256] -> store into FDL at fdl_head_
        fdl_head_ = (fdl_head_ + 1) & FDL_MASK;
        float* __restrict cur_re = fdl_re_[fdl_head_];
        float* __restrict cur_im = fdl_im_[fdl_head_];
        std::memset(cur_re + BINS, 0, (BINS_PAD - BINS) * sizeof(float));
        std::memset(cur_im + BINS, 0, (BINS_PAD - BINS) * sizeof(float));
        fft_.forward_real(in_time_, cur_re, cur_im);

        // Slide input window: prev_256 <- curr_256
        std::memcpy(in_time_, in_time_ + B, B * sizeof(float));

        const int total_p = ir_->num_parts;
        if (total_p <= 0) {
            std::memset(tail_out_, 0, sizeof(tail_out_));
            return;
        }

        // Decay control smoothly trims active tail partitions (also saves CPU when tightened!)
        const float d_clamped = std::clamp(decay, 0.15f, 1.0f);
        const int active_p = std::clamp(static_cast<int>(std::ceil(total_p * d_clamped)), 1, total_p);

        alignas(32) float acc_re[BINS_PAD] = {};
        alignas(32) float acc_im[BINS_PAD] = {};
        const float* __restrict H_re_base = ir_->H_re.data();
        const float* __restrict H_im_base = ir_->H_im.data();

        for (int p = 0; p < active_p; ++p) {
            const int slot = (fdl_head_ - p) & FDL_MASK;
            // Smooth cosine fade on the last 4 partitions if user shortened decay < 1.0
            float w = 1.0f;
            if (active_p < total_p && p >= active_p - 4) {
                const float frac = static_cast<float>(active_p - p) / 5.0f;
                w = frac * frac;
            }
            cmac_bins_simd(
                acc_re, acc_im,
                fdl_re_[slot], fdl_im_[slot],
                H_re_base + static_cast<size_t>(p) * BINS_PAD,
                H_im_base + static_cast<size_t>(p) * BINS_PAD,
                w
            );
        }

        alignas(32) float ifft_time[N];
        fft_.inverse_real(acc_re, acc_im, ifft_time);
        // Valid linear overlap-save output lives in second half [B .. N-1]!
        std::memcpy(tail_out_, ifft_time + B, B * sizeof(float));
    }

    Radix2FFT512 fft_;
    const PreparedReverbIr* ir_ = nullptr;

    alignas(32) float h0_ring_[B * 2] = {};
    alignas(32) float in_time_[N] = {};
    alignas(32) float tail_out_[B] = {};
    float predelay_buf_[PREDELAY_CAP] = {};
    alignas(32) float fdl_re_[FDL_SLOTS][BINS_PAD] = {};
    alignas(32) float fdl_im_[FDL_SLOTS][BINS_PAD] = {};

    int h0_pos_ = 0;
    int blk_pos_ = 0;
    int fdl_head_ = 0;
    int pd_pos_ = 0;
    float lp_z_ = 0.0f;
    float hp_z_ = 0.0f;
    float hp_x_ = 0.0f;
};

} // namespace nam3
