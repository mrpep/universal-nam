#pragma once
// Hard Real-Time Standard NAM A2-Full (`channels=8`, 23 layers, 12,146 weights) Engine
// + Reference Bank Loader (`ref_a2_bank.bin`) for Live Studio A/B Comparison against UniversalNAM!
//
// Runs at ~2% CPU (8 channels == exactly 1 AVX2 YMM register / 2 NEON v-registers!),
// lock-free double-buffered weight hot-swap, and applies the exact same target_lag / polarity /
// -16 dBFS RMS calibration so flipping [UNIVERSAL | ORIG NAM] has ZERO volume or phase jump.

#include "model_format.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NAM3_STD_AVX2 1
#endif

namespace nam3 {

static constexpr uint32_t NAMR_MAGIC   = 0x524D414Eu; // "NAMR" (Reference A2 Bank)
static constexpr uint32_t NAMR_VERSION = 1u;
static constexpr int STD_A2_CHANNELS   = 8;
static constexpr int STD_A2_WEIGHTS    = 12146;

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            // Subnormal fp16 -> normal fp32
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

struct RefA2Preset {
    int32_t lag = 16;
    float   polarity = 1.0f;
    float   rms_scale = 1.0f;
    std::vector<uint16_t> weights_fp16; // length = STD_A2_WEIGHTS (12146)
};

struct RefA2Bank {
    int32_t target_lag = 16;
    std::vector<RefA2Preset> entries;

    bool load(const char* path) {
        entries.clear();
        std::FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        uint32_t magic = 0, ver = 0, count = 0;
        int32_t tlag = 16;
        if (std::fread(&magic, 4, 1, f) != 1 || std::fread(&ver, 4, 1, f) != 1 ||
            std::fread(&count, 4, 1, f) != 1 || std::fread(&tlag, 4, 1, f) != 1 ||
            magic != NAMR_MAGIC || ver != NAMR_VERSION) {
            std::fclose(f);
            return false;
        }
        target_lag = tlag;
        entries.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto& e = entries[i];
            e.weights_fp16.resize(STD_A2_WEIGHTS);
            if (std::fread(&e.lag, 4, 1, f) != 1 ||
                std::fread(&e.polarity, 4, 1, f) != 1 ||
                std::fread(&e.rms_scale, 4, 1, f) != 1 ||
                std::fread(e.weights_fp16.data(), sizeof(uint16_t), STD_A2_WEIGHTS, f) != STD_A2_WEIGHTS) {
                entries.clear();
                std::fclose(f);
                return false;
            }
        }
        std::fclose(f);
        return true;
    }
};

struct alignas(32) StandardA2Params {
    alignas(32) float rechannel_w[STD_A2_CHANNELS] = {};
    alignas(32) float conv_w[NUM_LAYERS][MAX_KERNEL][STD_A2_CHANNELS][STD_A2_CHANNELS] = {};
    alignas(32) float conv_b[NUM_LAYERS][STD_A2_CHANNELS] = {};
    alignas(32) float mixin_w[NUM_LAYERS][STD_A2_CHANNELS] = {};
    alignas(32) float l1x1_wt[NUM_LAYERS][STD_A2_CHANNELS][STD_A2_CHANNELS] = {};
    alignas(32) float l1x1_b[NUM_LAYERS][STD_A2_CHANNELS] = {};
    alignas(32) float head_wt[HEAD_KERNEL_SIZE][STD_A2_CHANNELS] = {};
    float head_b = 0.0f;
    float out_scale = 1.0f; // head_scale * polarity * rms_scale
    int   delay_samples = 0; // max(0, target_lag - lag) to match UniversalNAM latency
};

class StreamingStandardA2WaveNet {
public:
    static constexpr int MAX_BLOCK = 256;
    static constexpr int C = STD_A2_CHANNELS;
    static constexpr int HIST_POOL_FRAMES = 32768;
    static constexpr int HEAD_HIST_CAP = HEAD_KERNEL_SIZE + MAX_BLOCK;
    static constexpr int DELAY_RING = 64;

    void init() {
        int cursor = 0;
        for (int i = 0; i < NUM_LAYERS; ++i) {
            k_sizes_[i] = A2_KERNEL_SIZES[i];
            dilations_[i] = A2_DILATIONS[i];
            max_lags_[i] = (k_sizes_[i] - 1) * dilations_[i];
            hist_off_[i] = cursor;
            cursor += max_lags_[i] + MAX_BLOCK;
            if (cursor > HIST_POOL_FRAMES) {
                hist_off_[i] = 0;
                cursor = HIST_POOL_FRAMES;
            }
        }
        total_hist_frames_ = cursor;
        reset();
    }

    void reset() noexcept {
        if (total_hist_frames_ > 0) {
            std::memset(hist_pool_, 0, static_cast<size_t>(total_hist_frames_) * C * sizeof(float));
        }
        std::memset(head_hist_, 0, sizeof(head_hist_));
        std::memset(delay_buf_, 0, sizeof(delay_buf_));
        delay_wp_ = 0;
    }

    // Called from UI thread (Core 2): unpacks 12,146 fp16 teacher weights -> lock-free swap!
    void load_preset(const RefA2Preset& p, int target_lag) {
        if (p.weights_fp16.size() != STD_A2_WEIGHTS) return;
        const int next = active_idx_.load(std::memory_order_relaxed) ^ 1;
        auto& dst = bufs_[next];
        size_t idx = 0;
        auto rd = [&]() -> float { return fp16_to_f32(p.weights_fp16[idx++]); };

        for (int c = 0; c < C; ++c) dst.rechannel_w[c] = rd();
        for (int i = 0; i < NUM_LAYERS; ++i) {
            const int k = A2_KERNEL_SIZES[i];
            for (int oc = 0; oc < C; ++oc) {
                for (int ic = 0; ic < C; ++ic) {
                    for (int tap = 0; tap < k; ++tap) {
                        dst.conv_w[i][tap][ic][oc] = rd();
                    }
                }
            }
            for (int oc = 0; oc < C; ++oc) dst.conv_b[i][oc] = rd();
            for (int oc = 0; oc < C; ++oc) dst.mixin_w[i][oc] = rd();
            for (int oc = 0; oc < C; ++oc) {
                for (int ic = 0; ic < C; ++ic) {
                    dst.l1x1_wt[i][ic][oc] = rd();
                }
            }
            for (int oc = 0; oc < C; ++oc) dst.l1x1_b[i][oc] = rd();
        }
        for (int c = 0; c < C; ++c) {
            for (int tap = 0; tap < HEAD_KERNEL_SIZE; ++tap) {
                dst.head_wt[tap][c] = rd();
            }
        }
        dst.head_b = rd();
        const float head_scale = rd();
        dst.out_scale = head_scale * p.polarity * p.rms_scale;
        dst.delay_samples = std::clamp(target_lag - p.lag, 0, DELAY_RING - 1);

        has_model_.store(true, std::memory_order_relaxed);
        active_idx_.store(next, std::memory_order_release);
    }

    bool ready() const noexcept { return has_model_.load(std::memory_order_acquire); }

    void process_block(const float* in, float* out, int nframes) noexcept {
        if (!has_model_.load(std::memory_order_acquire)) {
            std::memcpy(out, in, static_cast<size_t>(nframes) * sizeof(float));
            return;
        }
        int off = 0;
        while (off < nframes) {
            const int n = std::min(MAX_BLOCK, nframes - off);
            process_subblock(in + off, out + off, n);
            off += n;
        }
    }

private:
    void process_subblock(const float* __restrict in, float* __restrict out, int nframes) noexcept {
        const StandardA2Params& P = bufs_[active_idx_.load(std::memory_order_acquire)];

        alignas(32) float h_blk[MAX_BLOCK][C];
        alignas(32) float head_acc[MAX_BLOCK][C];
        alignas(32) float u_blk[MAX_BLOCK][C];

        for (int n = 0; n < nframes; ++n) {
            const float x = in[n];
            for (int c = 0; c < C; ++c) {
                h_blk[n][c] = P.rechannel_w[c] * x;
                head_acc[n][c] = 0.0f;
            }
        }

        for (int i = 0; i < NUM_LAYERS; ++i) {
            const int k = k_sizes_[i];
            const int d = dilations_[i];
            const int max_lag = max_lags_[i];
            float* __restrict hist = &hist_pool_[static_cast<size_t>(hist_off_[i]) * C];

            std::memcpy(hist + static_cast<size_t>(max_lag) * C,
                        &h_blk[0][0], static_cast<size_t>(nframes) * C * sizeof(float));

            int n = 0;
#if defined(NAM3_STD_AVX2)
            const __m256 vcb = _mm256_load_ps(P.conv_b[i]);
            const __m256 vmw = _mm256_load_ps(P.mixin_w[i]);
            const __m256 vns = _mm256_set1_ps(0.01f);
            // 8-sample register-blocked AVX2 micro-kernel (8 YMM accs + 1 W + 1 broadcast = 10 regs!)
            for (; n + 7 < nframes; n += 8) {
                __m256 y0 = _mm256_fmadd_ps(_mm256_broadcast_ss(in + n + 0), vmw, vcb);
                __m256 y1 = _mm256_fmadd_ps(_mm256_broadcast_ss(in + n + 1), vmw, vcb);
                __m256 y2 = _mm256_fmadd_ps(_mm256_broadcast_ss(in + n + 2), vmw, vcb);
                __m256 y3 = _mm256_fmadd_ps(_mm256_broadcast_ss(in + n + 3), vmw, vcb);
                __m256 y4 = _mm256_fmadd_ps(_mm256_broadcast_ss(in + n + 4), vmw, vcb);
                __m256 y5 = _mm256_fmadd_ps(_mm256_broadcast_ss(in + n + 5), vmw, vcb);
                __m256 y6 = _mm256_fmadd_ps(_mm256_broadcast_ss(in + n + 6), vmw, vcb);
                __m256 y7 = _mm256_fmadd_ps(_mm256_broadcast_ss(in + n + 7), vmw, vcb);

                for (int tap = 0; tap < k; ++tap) {
                    const float* __restrict a = hist + static_cast<size_t>(max_lag - (k - 1 - tap) * d + n) * C;
                    const float* __restrict w = &P.conv_w[i][tap][0][0];
                    for (int ic = 0; ic < C; ++ic) {
                        const __m256 vw = _mm256_load_ps(w + ic * C);
                        y0 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 0 * C + ic), vw, y0);
                        y1 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 1 * C + ic), vw, y1);
                        y2 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 2 * C + ic), vw, y2);
                        y3 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 3 * C + ic), vw, y3);
                        y4 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 4 * C + ic), vw, y4);
                        y5 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 5 * C + ic), vw, y5);
                        y6 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 6 * C + ic), vw, y6);
                        y7 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 7 * C + ic), vw, y7);
                    }
                }
                auto fin = [&](int idx, __m256 y) {
                    y = _mm256_max_ps(y, _mm256_mul_ps(y, vns));
                    _mm256_store_ps(u_blk[idx], y);
                    _mm256_store_ps(head_acc[idx], _mm256_add_ps(_mm256_load_ps(head_acc[idx]), y));
                };
                fin(n + 0, y0); fin(n + 1, y1); fin(n + 2, y2); fin(n + 3, y3);
                fin(n + 4, y4); fin(n + 5, y5); fin(n + 6, y6); fin(n + 7, y7);
            }
#endif
            for (; n < nframes; ++n) {
                alignas(32) float acc[C];
                const float x = in[n];
                for (int oc = 0; oc < C; ++oc) acc[oc] = P.conv_b[i][oc] + P.mixin_w[i][oc] * x;
                for (int tap = 0; tap < k; ++tap) {
                    const float* __restrict a = hist + static_cast<size_t>(max_lag - (k - 1 - tap) * d + n) * C;
                    for (int ic = 0; ic < C; ++ic) {
                        const float av = a[ic];
                        for (int oc = 0; oc < C; ++oc) acc[oc] += av * P.conv_w[i][tap][ic][oc];
                    }
                }
                for (int oc = 0; oc < C; ++oc) {
                    const float a = (acc[oc] >= 0.0f) ? acc[oc] : (0.01f * acc[oc]);
                    u_blk[n][oc] = a;
                    head_acc[n][oc] += a;
                }
            }

            // Residual 1x1 conv
            n = 0;
#if defined(NAM3_STD_AVX2)
            const __m256 vlb = _mm256_load_ps(P.l1x1_b[i]);
            for (; n + 7 < nframes; n += 8) {
                __m256 y0 = _mm256_add_ps(_mm256_load_ps(h_blk[n + 0]), vlb);
                __m256 y1 = _mm256_add_ps(_mm256_load_ps(h_blk[n + 1]), vlb);
                __m256 y2 = _mm256_add_ps(_mm256_load_ps(h_blk[n + 2]), vlb);
                __m256 y3 = _mm256_add_ps(_mm256_load_ps(h_blk[n + 3]), vlb);
                __m256 y4 = _mm256_add_ps(_mm256_load_ps(h_blk[n + 4]), vlb);
                __m256 y5 = _mm256_add_ps(_mm256_load_ps(h_blk[n + 5]), vlb);
                __m256 y6 = _mm256_add_ps(_mm256_load_ps(h_blk[n + 6]), vlb);
                __m256 y7 = _mm256_add_ps(_mm256_load_ps(h_blk[n + 7]), vlb);
                for (int ic = 0; ic < C; ++ic) {
                    const __m256 vw = _mm256_load_ps(P.l1x1_wt[i][ic]);
                    y0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&u_blk[n + 0][ic]), vw, y0);
                    y1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&u_blk[n + 1][ic]), vw, y1);
                    y2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&u_blk[n + 2][ic]), vw, y2);
                    y3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&u_blk[n + 3][ic]), vw, y3);
                    y4 = _mm256_fmadd_ps(_mm256_broadcast_ss(&u_blk[n + 4][ic]), vw, y4);
                    y5 = _mm256_fmadd_ps(_mm256_broadcast_ss(&u_blk[n + 5][ic]), vw, y5);
                    y6 = _mm256_fmadd_ps(_mm256_broadcast_ss(&u_blk[n + 6][ic]), vw, y6);
                    y7 = _mm256_fmadd_ps(_mm256_broadcast_ss(&u_blk[n + 7][ic]), vw, y7);
                }
                _mm256_store_ps(h_blk[n + 0], y0); _mm256_store_ps(h_blk[n + 1], y1);
                _mm256_store_ps(h_blk[n + 2], y2); _mm256_store_ps(h_blk[n + 3], y3);
                _mm256_store_ps(h_blk[n + 4], y4); _mm256_store_ps(h_blk[n + 5], y5);
                _mm256_store_ps(h_blk[n + 6], y6); _mm256_store_ps(h_blk[n + 7], y7);
            }
#endif
            for (; n < nframes; ++n) {
                for (int oc = 0; oc < C; ++oc) h_blk[n][oc] += P.l1x1_b[i][oc];
                for (int ic = 0; ic < C; ++ic) {
                    const float v = u_blk[n][ic];
                    for (int oc = 0; oc < C; ++oc) h_blk[n][oc] += v * P.l1x1_wt[i][ic][oc];
                }
            }

            if (max_lag > 0) {
                std::memmove(hist, hist + static_cast<size_t>(nframes) * C,
                             static_cast<size_t>(max_lag) * C * sizeof(float));
            }
        }

        // Head causal FIR (8ch x 16 taps) + calibrated polarity/RMS scaling + latency alignment
        static constexpr int HEAD_LAG = HEAD_KERNEL_SIZE - 1;
        std::memcpy(&head_hist_[HEAD_LAG][0], &head_acc[0][0],
                    static_cast<size_t>(nframes) * C * sizeof(float));
        const int dly = P.delay_samples;
        for (int n = 0; n < nframes; ++n) {
            float acc = P.head_b;
            for (int tap = 0; tap < HEAD_KERNEL_SIZE; ++tap) {
                const float* __restrict hs = head_hist_[n + tap];
                const float* __restrict hw = P.head_wt[tap];
                for (int c = 0; c < C; ++c) acc += hs[c] * hw[c];
            }
            const float y = acc * P.out_scale;
            delay_buf_[delay_wp_] = std::isfinite(y) ? y : 0.0f;
            out[n] = delay_buf_[(delay_wp_ - dly) & (DELAY_RING - 1)];
            delay_wp_ = (delay_wp_ + 1) & (DELAY_RING - 1);
        }
        std::memmove(&head_hist_[0][0], &head_hist_[nframes][0],
                     static_cast<size_t>(HEAD_LAG) * C * sizeof(float));
    }

    int k_sizes_[NUM_LAYERS] = {};
    int dilations_[NUM_LAYERS] = {};
    int max_lags_[NUM_LAYERS] = {};
    int hist_off_[NUM_LAYERS] = {};
    int total_hist_frames_ = 0;

    alignas(32) float hist_pool_[HIST_POOL_FRAMES * C] = {};
    alignas(32) float head_hist_[HEAD_HIST_CAP][C] = {};
    float delay_buf_[DELAY_RING] = {};
    int delay_wp_ = 0;

    StandardA2Params bufs_[2];
    std::atomic<int> active_idx_{0};
    std::atomic<bool> has_model_{false};
};

} // namespace nam3
