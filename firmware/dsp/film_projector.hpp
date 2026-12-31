#pragma once
// Pure C++17 FiLM + Hypernetwork Projector & Materialized Effective Audio Weights.
// Runs ONLY on the UI / control thread (Core 2 on RPi4) when `z` changes; never called
// inside the hard real-time audio loop! Folds post-FiLM, head_scale, and hyper deltas
// directly into effective conv weights for ZERO extra per-sample MACs on RPi4.

#include "model_format.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace nam3 {

// Effective per-amp parameters consumed directly by the real-time audio thread (Core 1).
// Stored in a lock-free double buffer so audio never waits on the UI thread.
struct alignas(64) EffectiveAmpParams {
    float input_gain = 1.0f;
    alignas(32) float rechannel_w[CHANNELS] = {};
    // Pre-activation FiLM: u = pre_scale[i][c] * u + pre_bias[i][c]
    alignas(32) float pre_scale[NUM_LAYERS][CHANNELS] = {};
    alignas(32) float pre_bias[NUM_LAYERS][CHANNELS] = {};
    // Effective temporal dilated conv (packed [tap][ic][oc], base + hyper_conv LoRA delta!)
    alignas(32) float conv_w[NUM_LAYERS][MAX_KERNEL][CHANNELS][CHANNELS] = {};
    alignas(32) float conv_b[NUM_LAYERS][CHANNELS] = {};
    alignas(32) float mixin_w[NUM_LAYERS][CHANNELS] = {};
    // Effective 1x1 conv (base + delta_1x1_w, with post-FiLM gamma/beta already folded in!)
    alignas(32) float l1x1_w[NUM_LAYERS][CHANNELS][CHANNELS] = {};
    alignas(32) float l1x1_b[NUM_LAYERS][CHANNELS] = {};
    // Effective head FIR (base + delta_head_w, with head_scale * out_gain already folded in!)
    alignas(32) float head_w[CHANNELS][HEAD_KERNEL_SIZE] = {};
    float head_b = 0.0f;
};

class FiLMProjectorEngine {
public:
    void init(const ModelBundle& bundle) {
        bundle_ = &bundle;
        const int H = bundle.proj.hidden_dim;
        h1_.resize(H);
        h2_.resize(H);
        raw_.resize(bundle.proj.total_out);
        if (bundle.proj.hyper_rank > 0) {
            const size_t n_uv = static_cast<size_t>(NUM_LAYERS) * CHANNELS * bundle.proj.hyper_rank;
            u_buf_.resize(n_uv);
            v_buf_.resize(n_uv);
        }
        if (bundle.proj.conv_rank > 0) {
            const size_t n_cu = static_cast<size_t>(NUM_LAYERS) * CHANNELS * bundle.proj.conv_rank;
            size_t n_cv = 0;
            for (int i = 0; i < NUM_LAYERS; ++i) {
                n_cv += static_cast<size_t>(bundle.proj.conv_rank) * CHANNELS * A2_KERNEL_SIZES[i];
            }
            cu_buf_.resize(n_cu);
            cv_buf_.resize(n_cv);
        }
    }

    // Materialize `z` (length = emb_dim) -> `EffectiveAmpParams` (exact match with PyTorch!).
    void compute(const float* z, EffectiveAmpParams& out) {
        const auto& B = *bundle_;
        const auto& P = B.proj;
        const int E = P.emb_dim;
        const int H = P.hidden_dim;
        const uint32_t fl = B.header.flags;
        const bool bounded = (fl & FLAG_BOUNDED_HYPER) != 0;

        // Layer 1: Linear -> LayerNorm -> SiLU
        linear(z, E, P.fc1_w.data(), P.fc1_b.data(), h1_.data(), H);
        layernorm_silu(h1_.data(), P.ln1_w.data(), P.ln1_b.data(), H);

        // Layer 2: Linear -> LayerNorm -> SiLU
        linear(h1_.data(), H, P.fc2_w.data(), P.fc2_b.data(), h2_.data(), H);
        layernorm_silu(h2_.data(), P.ln2_w.data(), P.ln2_b.data(), H);

        // Out projection
        linear(h2_.data(), H, P.out_w.data(), P.out_b.data(), raw_.data(), P.total_out);

        int cursor = 0;
        // 1. Pre-activation FiLM: (N, 2, C)
        for (int i = 0; i < NUM_LAYERS; ++i) {
            const float* g_ptr = &raw_[cursor + (i * 2 + 0) * CHANNELS];
            const float* b_ptr = &raw_[cursor + (i * 2 + 1) * CHANNELS];
            for (int c = 0; c < CHANNELS; ++c) {
                float g = g_ptr[c];
                float b = b_ptr[c];
                if (bounded) {
                    g = 2.5f * std::tanh(g / 2.5f);
                    b = 2.0f * std::tanh(b / 2.0f);
                }
                out.pre_scale[i][c] = 1.0f + g;
                out.pre_bias[i][c] = b;
            }
        }
        cursor += 2 * NUM_LAYERS * CHANNELS;

        // 2. Post-1x1 FiLM (temporarily read, then folded directly into effective l1x1_w / l1x1_b!)
        float g_post[NUM_LAYERS][CHANNELS];
        float b_post[NUM_LAYERS][CHANNELS];
        if (fl & FLAG_LAYER1X1_POST_FILM) {
            for (int i = 0; i < NUM_LAYERS; ++i) {
                const float* g_ptr = &raw_[cursor + (i * 2 + 0) * CHANNELS];
                const float* b_ptr = &raw_[cursor + (i * 2 + 1) * CHANNELS];
                for (int c = 0; c < CHANNELS; ++c) {
                    float g = g_ptr[c];
                    float b = b_ptr[c];
                    if (bounded) {
                        g = 2.0f * std::tanh(g / 2.0f);
                        b = std::tanh(b);
                    }
                    g_post[i][c] = 1.0f + g;
                    b_post[i][c] = b;
                }
            }
            cursor += 2 * NUM_LAYERS * CHANNELS;
        } else {
            for (int i = 0; i < NUM_LAYERS; ++i) {
                for (int c = 0; c < CHANNELS; ++c) {
                    g_post[i][c] = 1.0f;
                    b_post[i][c] = 0.0f;
                }
            }
        }

        // 3. Head FiLM
        float out_gain = 1.0f;
        float out_bias = 0.0f;
        if (fl & FLAG_HEAD_FILM) {
            const float gh = std::max(-3.0f, std::min(3.0f, raw_[cursor]));
            out_gain = std::exp(gh);
            out_bias = raw_[cursor + 1];
            cursor += 2;
        }

        // 4. Input gain FiLM
        if (fl & FLAG_INPUT_GAIN_FILM) {
            const float gi = std::max(-3.0f, std::min(4.0f, raw_[cursor]));
            out.input_gain = std::exp(gi);
            cursor += 1;
        } else {
            out.input_gain = 1.0f;
        }

        // 4b. Optional per-amp rechannel delta (1 -> C)
        if (fl & FLAG_RECHANNEL_FILM) {
            for (int c = 0; c < CHANNELS; ++c) {
                float dr = raw_[cursor++];
                if (bounded) dr = std::tanh(dr);
                out.rechannel_w[c] = B.rechannel_w[c] + dr;
            }
        } else {
            for (int c = 0; c < CHANNELS; ++c) out.rechannel_w[c] = B.rechannel_w[c];
        }

        // 5. Hyper-Head FIR delta (read first; folded with optional CondConv head basis below!)
        const float head_mult = B.header.head_scale * out_gain;
        float head_w_raw[CHANNELS][HEAD_KERNEL_SIZE];
        float head_b_raw = B.head_b;
        if (fl & FLAG_HYPER_HEAD) {
            const float* dhw = &raw_[cursor];
            cursor += CHANNELS * HEAD_KERNEL_SIZE;
            float dhb = raw_[cursor++];
            if (bounded) dhb = 0.50f * std::tanh(dhb);
            for (int c = 0; c < CHANNELS; ++c) {
                for (int k = 0; k < HEAD_KERNEL_SIZE; ++k) {
                    float dw = dhw[c * HEAD_KERNEL_SIZE + k];
                    if (bounded) dw = P.hyper_head_cap * std::tanh(dw);
                    head_w_raw[c][k] = B.head_w[c][k] + dw;
                }
            }
            head_b_raw = B.head_b + dhb;
        } else {
            for (int c = 0; c < CHANNELS; ++c) {
                for (int k = 0; k < HEAD_KERNEL_SIZE; ++k) {
                    head_w_raw[c][k] = B.head_w[c][k];
                }
            }
        }

        // 5b. Optional delta_conv_b & delta_mixin_w (present when conv_rank > 0 OR basis_k > 0)
        const int rc = P.conv_rank;
        const int M  = P.basis_k;
        if (rc > 0 || M > 0) {
            for (int i = 0; i < NUM_LAYERS; ++i) {
                const float* dcb = &raw_[cursor + (i * 2 + 0) * CHANNELS];
                const float* dmw = &raw_[cursor + (i * 2 + 1) * CHANNELS];
                for (int c = 0; c < CHANNELS; ++c) {
                    float cb = dcb[c], mw = dmw[c];
                    if (bounded) {
                        cb = 0.50f * std::tanh(cb);
                        mw = 0.35f * std::tanh(mw);
                    }
                    out.conv_b[i][c] = B.layers[i].conv_b[c] + cb;
                    out.mixin_w[i][c] = B.layers[i].mixin_w[c] + mw;
                }
            }
            cursor += 2 * NUM_LAYERS * CHANNELS;
        } else {
            for (int i = 0; i < NUM_LAYERS; ++i) {
                for (int c = 0; c < CHANNELS; ++c) {
                    out.conv_b[i][c] = B.layers[i].conv_b[c];
                    out.mixin_w[i][c] = B.layers[i].mixin_w[c];
                }
            }
        }

        // 5c. Optional CondConv basis mixing alphas (v4): alpha_conv[N][M], alpha_1x1[N][M], alpha_head[M]
        std::vector<float> alpha_conv, alpha_1x1, alpha_head;
        if (M > 0) {
            const float acap = P.basis_alpha_cap;
            alpha_conv.resize(static_cast<size_t>(NUM_LAYERS) * M);
            alpha_1x1.resize(static_cast<size_t>(NUM_LAYERS) * M);
            alpha_head.resize(static_cast<size_t>(M));
            for (size_t idx = 0; idx < alpha_conv.size(); ++idx) {
                float a = raw_[cursor++];
                alpha_conv[idx] = bounded ? (acap * std::tanh(a / acap)) : a;
            }
            for (size_t idx = 0; idx < alpha_1x1.size(); ++idx) {
                float a = raw_[cursor++];
                alpha_1x1[idx] = bounded ? (acap * std::tanh(a / acap)) : a;
            }
            for (int m = 0; m < M; ++m) {
                float a = raw_[cursor++];
                alpha_head[m] = bounded ? (acap * std::tanh(a / acap)) : a;
            }
            for (int m = 0; m < M; ++m) {
                const float am = alpha_head[m];
                const float* hb = &P.head_bases[static_cast<size_t>(m) * CHANNELS * HEAD_KERNEL_SIZE];
                for (int c = 0; c < CHANNELS; ++c) {
                    for (int k = 0; k < HEAD_KERNEL_SIZE; ++k) {
                        head_w_raw[c][k] += am * hb[c * HEAD_KERNEL_SIZE + k];
                    }
                }
            }
        }
        for (int c = 0; c < CHANNELS; ++c) {
            for (int k = 0; k < HEAD_KERNEL_SIZE; ++k) {
                out.head_w[c][k] = head_w_raw[c][k] * head_mult;
            }
        }
        out.head_b = head_b_raw * head_mult + out_bias;

        // 5d. Base conv_w + optional LoRA conv delta + optional CondConv full-rank basis sum
        for (int i = 0; i < NUM_LAYERS; ++i) {
            const auto& src = B.layers[i];
            for (int tap = 0; tap < src.kernel_size; ++tap) {
                for (int ic = 0; ic < CHANNELS; ++ic) {
                    for (int oc = 0; oc < CHANNELS; ++oc) {
                        out.conv_w[i][tap][ic][oc] =
                            src.conv_w[(oc * CHANNELS + ic) * src.kernel_size + tap];
                    }
                }
            }
        }
        if (rc > 0) {
            const int n_cu = NUM_LAYERS * CHANNELS * rc;
            linear(h2_.data(), H, P.cu_w.data(), P.cu_b.data(), cu_buf_.data(), n_cu);
            linear(h2_.data(), H, P.cv_w.data(), P.cv_b.data(), cv_buf_.data(), static_cast<int>(cv_buf_.size()));

            const float inv_sqrt_rc = 1.0f / std::sqrt(static_cast<float>(rc));
            const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(NUM_LAYERS));
            size_t cv_off = 0;
            for (int i = 0; i < NUM_LAYERS; ++i) {
                const int k_i = B.layers[i].kernel_size;
                const int ck = CHANNELS * k_i;
                const float* ui = &cu_buf_[static_cast<size_t>(i) * CHANNELS * rc];
                const float* vi = &cv_buf_[cv_off];
                cv_off += static_cast<size_t>(rc) * ck;
                for (int oc = 0; oc < CHANNELS; ++oc) {
                    const float* u_row = ui + oc * rc;
                    for (int ic = 0; ic < CHANNELS; ++ic) {
                        for (int tap = 0; tap < k_i; ++tap) {
                            const int col = ic * k_i + tap;
                            float acc = 0.0f;
                            for (int q = 0; q < rc; ++q) acc += u_row[q] * vi[q * ck + col];
                            const float prod = acc * inv_sqrt_rc;
                            const float dw = bounded ? (P.hyper_conv_cap * std::tanh(prod)) : (prod * inv_sqrt_n);
                            out.conv_w[i][tap][ic][oc] += dw;
                        }
                    }
                }
            }
        }
        if (M > 0) {
            const float conv_cap = P.basis_conv_cap;
            for (int i = 0; i < NUM_LAYERS; ++i) {
                const int k_i = B.layers[i].kernel_size;
                const size_t stride_m = static_cast<size_t>(CHANNELS) * CHANNELS * k_i;
                const float* ac_i = &alpha_conv[static_cast<size_t>(i) * M];
                const float* cb_all = P.conv_bases[i].data();
                float dw_buf[MAX_KERNEL][CHANNELS][CHANNELS] = {};
                for (int m = 0; m < M; ++m) {
                    const float am = ac_i[m];
                    const float* bm = cb_all + static_cast<size_t>(m) * stride_m;
                    for (int oc = 0; oc < CHANNELS; ++oc) {
                        for (int ic = 0; ic < CHANNELS; ++ic) {
                            const float* bt = bm + (oc * CHANNELS + ic) * k_i;
                            for (int tap = 0; tap < k_i; ++tap) {
                                dw_buf[tap][ic][oc] += am * bt[tap];
                            }
                        }
                    }
                }
                for (int tap = 0; tap < k_i; ++tap) {
                    for (int ic = 0; ic < CHANNELS; ++ic) {
                        for (int oc = 0; oc < CHANNELS; ++oc) {
                            float dw = dw_buf[tap][ic][oc];
                            if (bounded) dw = conv_cap * std::tanh(dw / conv_cap);
                            out.conv_w[i][tap][ic][oc] += dw;
                        }
                    }
                }
            }
        }

        // 6. Hyper-1x1 LoRA + CondConv 1x1 basis + fold post-FiLM directly into l1x1_w / l1x1_b!
        const int r = P.hyper_rank;
        float l1x1_raw[NUM_LAYERS][CHANNELS][CHANNELS];
        for (int i = 0; i < NUM_LAYERS; ++i) {
            for (int oc = 0; oc < CHANNELS; ++oc) {
                for (int ic = 0; ic < CHANNELS; ++ic) {
                    l1x1_raw[i][oc][ic] = B.layers[i].l1x1_w[oc][ic];
                }
            }
        }
        if (r > 0) {
            const int n_uv = NUM_LAYERS * CHANNELS * r;
            linear(h2_.data(), H, P.hu_w.data(), P.hu_b.data(), u_buf_.data(), n_uv);
            linear(h2_.data(), H, P.hv_w.data(), P.hv_b.data(), v_buf_.data(), n_uv);

            const float inv_sqrt_r = 1.0f / std::sqrt(static_cast<float>(r));
            const float bounded_scale = P.hyper_1x1_cap / std::sqrt(static_cast<float>(NUM_LAYERS));
            const float raw_scale = 1.0f / std::sqrt(static_cast<float>(NUM_LAYERS * r));

            for (int i = 0; i < NUM_LAYERS; ++i) {
                const float* ui = &u_buf_[i * CHANNELS * r];
                const float* vi = &v_buf_[i * r * CHANNELS];
                for (int oc = 0; oc < CHANNELS; ++oc) {
                    for (int ic = 0; ic < CHANNELS; ++ic) {
                        float acc = 0.0f;
                        for (int q = 0; q < r; ++q) acc += ui[oc * r + q] * vi[q * CHANNELS + ic];
                        const float dw = bounded
                            ? (bounded_scale * std::tanh(acc * inv_sqrt_r))
                            : (acc * raw_scale);
                        l1x1_raw[i][oc][ic] += dw;
                    }
                }
            }
        }
        if (M > 0) {
            const float c1_cap = P.basis_1x1_cap / std::sqrt(static_cast<float>(NUM_LAYERS));
            for (int i = 0; i < NUM_LAYERS; ++i) {
                const float* a1_i = &alpha_1x1[static_cast<size_t>(i) * M];
                const float* b_layer = &P.l1x1_bases[static_cast<size_t>(i) * M * CHANNELS * CHANNELS];
                float dw1[CHANNELS][CHANNELS] = {};
                for (int m = 0; m < M; ++m) {
                    const float am = a1_i[m];
                    const float* bm = b_layer + static_cast<size_t>(m) * CHANNELS * CHANNELS;
                    for (int oc = 0; oc < CHANNELS; ++oc) {
                        for (int ic = 0; ic < CHANNELS; ++ic) {
                            dw1[oc][ic] += am * bm[oc * CHANNELS + ic];
                        }
                    }
                }
                for (int oc = 0; oc < CHANNELS; ++oc) {
                    for (int ic = 0; ic < CHANNELS; ++ic) {
                        float dw = dw1[oc][ic];
                        if (bounded) dw = c1_cap * std::tanh(dw / c1_cap);
                        l1x1_raw[i][oc][ic] += dw;
                    }
                }
            }
        }
        for (int i = 0; i < NUM_LAYERS; ++i) {
            for (int oc = 0; oc < CHANNELS; ++oc) {
                const float gp = g_post[i][oc];
                for (int ic = 0; ic < CHANNELS; ++ic) {
                    out.l1x1_w[i][oc][ic] = l1x1_raw[i][oc][ic] * gp;
                }
                out.l1x1_b[i][oc] = B.layers[i].l1x1_b[oc] * gp + b_post[i][oc];
            }
        }
    }

private:
    static void linear(const float* x, int in_d, const float* w, const float* b, float* y, int out_d) {
        for (int o = 0; o < out_d; ++o) {
            const float* wo = &w[static_cast<size_t>(o) * in_d];
            float acc = b[o];
            for (int i = 0; i < in_d; ++i) acc += wo[i] * x[i];
            y[o] = acc;
        }
    }

    static void layernorm_silu(float* x, const float* gamma, const float* beta, int d) {
        float mean = 0.0f;
        for (int i = 0; i < d; ++i) mean += x[i];
        mean /= static_cast<float>(d);
        float var = 0.0f;
        for (int i = 0; i < d; ++i) {
            float diff = x[i] - mean;
            var += diff * diff;
        }
        const float inv_std = 1.0f / std::sqrt(var / static_cast<float>(d) + 1e-5f);
        for (int i = 0; i < d; ++i) {
            const float n = (x[i] - mean) * inv_std * gamma[i] + beta[i];
            x[i] = n / (1.0f + std::exp(-n)); // SiLU
        }
    }

    const ModelBundle* bundle_ = nullptr;
    std::vector<float> h1_, h2_, raw_, u_buf_, v_buf_, cu_buf_, cv_buf_;
};

} // namespace nam3
