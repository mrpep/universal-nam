#pragma once
// Binary `.nam3` model + preset bank + cabinet IR format for bare-metal RPi4 & desktop simulator.
// Zero external dependencies; plain little-endian float32 / uint32 layout.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace nam3 {

static constexpr uint32_t NAM3_MAGIC = 0x334D414Eu; // "NAM3"
static constexpr uint32_t NAM3_VERSION = 6u;        // v1..v4, v5=caps+out_trim, v6=basis_alpha_cap!
static constexpr uint32_t NAMC_MAGIC = 0x434D414Eu; // "NAMC" (user_clones.bin persistent cloned amps!)
static constexpr uint32_t NAMC_VERSION = 1u;
static constexpr int NUM_LAYERS = 23;
static constexpr int CHANNELS = 16;
static constexpr int HEAD_KERNEL_SIZE = 16;
static constexpr int MAX_KERNEL = 15;

static constexpr int A2_KERNEL_SIZES[NUM_LAYERS] = {
    6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6,
    15, 15,
    6, 6, 6, 6, 6, 6, 6,
};

static constexpr int A2_DILATIONS[NUM_LAYERS] = {
    1, 3, 7, 17, 41, 101, 239,
    1, 3, 7, 17, 41, 101, 239,
    1, 13,
    1, 3, 7, 17, 41, 101, 239,
};

enum ModelFlags : uint32_t {
    FLAG_LAYER1X1_POST_FILM = 1u << 0,
    FLAG_HEAD_FILM          = 1u << 1,
    FLAG_INPUT_GAIN_FILM    = 1u << 2,
    FLAG_HYPER_HEAD         = 1u << 3,
    FLAG_BOUNDED_HYPER      = 1u << 4,
    FLAG_RECHANNEL_FILM     = 1u << 5,
};

struct FileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t channels;
    uint32_t num_layers;
    uint32_t head_kernel_size;
    uint32_t emb_dim;
    uint32_t film_hidden_dim;
    uint32_t hyper_1x1_rank;
    uint32_t flags;
    uint32_t num_presets;
    uint32_t num_cabs;
    uint32_t corner_indices[4]; // TL, TR, BL, BR preset indices for the Kaoss morph pad
    float    negative_slope;
    float    head_scale;
};

struct V2HyperHeader {
    uint32_t hyper_conv_rank = 0;
    float    hyper_1x1_cap   = 0.20f;
    float    hyper_conv_cap  = 0.35f;
    float    hyper_head_cap  = 0.20f;
};

struct PresetEntry {
    char name[48];
    uint32_t unseen;
    float gain_score;
    float umap_x = 0.5f; // Normalized [0, 1] 2D UMAP coordinate!
    float umap_y = 0.5f;
    float out_trim = 1.0f; // Per-amp real-guitar loudness auto-level trim (v5)!
    std::vector<float> z; // length = emb_dim
};

struct CabIrEntry {
    char name[32];
    std::vector<float> samples; // up to 4096 mono float32 @ 48 kHz
};

struct LayerBaseWeights {
    int kernel_size = 6;
    int dilation = 1;
    std::vector<float> conv_w;   // [C][C][k]
    float conv_b[CHANNELS] = {};
    float mixin_w[CHANNELS] = {};
    float l1x1_w[CHANNELS][CHANNELS] = {};
    float l1x1_b[CHANNELS] = {};
};

struct ProjectorWeights {
    int emb_dim = 64;
    int hidden_dim = 128;
    int total_out = 0;
    int hyper_rank = 0;
    int conv_rank = 0;
    int basis_k = 0;
    float hyper_1x1_cap = 0.20f;
    float hyper_conv_cap = 0.35f;
    float hyper_head_cap = 0.20f;
    float basis_conv_cap = 0.85f;
    float basis_1x1_cap = 0.85f;
    float basis_alpha_cap = 2.0f;

    // Trunk: Linear(emb->H) -> LN -> SiLU -> Linear(H->H) -> LN -> SiLU
    std::vector<float> fc1_w, fc1_b, ln1_w, ln1_b;
    std::vector<float> fc2_w, fc2_b, ln2_w, ln2_b;
    // Main FiLM + hyper_head + optional delta_conv_b/mixin_w + basis alphas
    std::vector<float> out_w, out_b;
    // Optional LoRA hyper_u (H -> N*C*r) & hyper_v (H -> N*r*C)
    std::vector<float> hu_w, hu_b;
    std::vector<float> hv_w, hv_b;
    // Optional LoRA conv_u (H -> N*C*rc) & conv_v (H -> sum_i(rc*C*k_i))
    std::vector<float> cu_w, cu_b;
    std::vector<float> cv_w, cv_b;
    // Optional CondConv full-rank basis bank (v4): [M][C][C][k_i], [N][M][C][C], [M][C][head_k]
    std::vector<float> conv_bases[NUM_LAYERS];
    std::vector<float> l1x1_bases;
    std::vector<float> head_bases;
};

struct ModelBundle {
    FileHeader header{};
    float rechannel_w[CHANNELS] = {};
    LayerBaseWeights layers[NUM_LAYERS];
    float head_w[CHANNELS][HEAD_KERNEL_SIZE] = {};
    float head_b = 0.0f;
    ProjectorWeights proj;
    std::vector<PresetEntry> presets;
    std::vector<CabIrEntry> cabs;
    size_t num_factory_presets = 0; // presets[num_factory_presets..] are user-cloned amps!
};

// Load persistent user-cloned amps (`NAMC` v1) and append/refresh them onto `bundle.presets`.
// Returns number of user clones loaded (>= 0). Safe to call repeatedly for hot-reload!
inline int load_user_clones(const char* path, ModelBundle& bundle) {
    if (bundle.num_factory_presets == 0 && !bundle.presets.empty()) {
        bundle.num_factory_presets = bundle.presets.size();
    }
    FILE* f = std::fopen(path, "rb");
    if (!f) return 0;

    uint32_t hdr[4] = {};
    if (std::fread(hdr, sizeof(uint32_t), 4, f) != 4 ||
        hdr[0] != NAMC_MAGIC || hdr[1] != NAMC_VERSION ||
        hdr[2] != bundle.header.emb_dim) {
        std::fclose(f);
        return 0;
    }
    const uint32_t count = std::min<uint32_t>(hdr[3], 512u);
    const size_t E = bundle.header.emb_dim;
    bundle.presets.resize(bundle.num_factory_presets);

    int loaded = 0;
    for (uint32_t i = 0; i < count; ++i) {
        PresetEntry pr{};
        uint32_t mflags = 0;
        if (std::fread(pr.name, 1, sizeof(pr.name), f) != sizeof(pr.name) ||
            std::fread(&mflags, sizeof(uint32_t), 1, f) != 1 ||
            std::fread(&pr.gain_score, sizeof(float), 1, f) != 1 ||
            std::fread(&pr.umap_x, sizeof(float), 1, f) != 1 ||
            std::fread(&pr.umap_y, sizeof(float), 1, f) != 1 ||
            std::fread(&pr.out_trim, sizeof(float), 1, f) != 1) {
            break;
        }
        pr.z.resize(E);
        if (std::fread(pr.z.data(), sizeof(float), E, f) != E) break;
        pr.name[sizeof(pr.name) - 1] = '\0';
        pr.unseen = 2u; // Tag 2 = User Cloned Amp (glowing magenta star on UMAP & LIST!)
        if (!(pr.out_trim > 0.05f && pr.out_trim < 10.0f)) pr.out_trim = 1.0f;
        bundle.presets.push_back(std::move(pr));
        ++loaded;
    }
    std::fclose(f);
    return loaded;
}

inline bool read_exact(std::FILE* f, void* dst, size_t bytes) {
    return bytes == 0 || std::fread(dst, 1, bytes, f) == bytes;
}

inline bool load_nam3_file(const char* path, ModelBundle& out) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;

    if (!read_exact(f, &out.header, sizeof(FileHeader))) { std::fclose(f); return false; }
    if (out.header.magic != NAM3_MAGIC ||
        out.header.version < 1u || out.header.version > NAM3_VERSION) {
        std::fclose(f);
        return false;
    }
    if (out.header.channels != CHANNELS || out.header.num_layers != NUM_LAYERS ||
        out.header.head_kernel_size != HEAD_KERNEL_SIZE) {
        std::fclose(f);
        return false;
    }

    V2HyperHeader v2{};
    if (out.header.version >= 2u) {
        if (!read_exact(f, &v2, sizeof(V2HyperHeader))) { std::fclose(f); return false; }
    }
    uint32_t hyper_basis_k = 0;
    float basis_conv_cap = 0.85f;
    float basis_1x1_cap = 0.85f;
    float basis_alpha_cap = 2.0f;
    if (out.header.version >= 4u) {
        if (!read_exact(f, &hyper_basis_k, sizeof(uint32_t))) { std::fclose(f); return false; }
    }
    if (out.header.version >= 5u) {
        if (!read_exact(f, &basis_conv_cap, sizeof(float)) ||
            !read_exact(f, &basis_1x1_cap, sizeof(float))) {
            std::fclose(f);
            return false;
        }
    }
    if (out.header.version >= 6u) {
        if (!read_exact(f, &basis_alpha_cap, sizeof(float))) {
            std::fclose(f);
            return false;
        }
    }

    if (!read_exact(f, out.rechannel_w, sizeof(out.rechannel_w))) { std::fclose(f); return false; }
    for (int i = 0; i < NUM_LAYERS; ++i) {
        auto& L = out.layers[i];
        L.kernel_size = A2_KERNEL_SIZES[i];
        L.dilation = A2_DILATIONS[i];
        L.conv_w.resize(CHANNELS * CHANNELS * L.kernel_size);
        if (!read_exact(f, L.conv_w.data(), L.conv_w.size() * sizeof(float)) ||
            !read_exact(f, L.conv_b, sizeof(L.conv_b)) ||
            !read_exact(f, L.mixin_w, sizeof(L.mixin_w)) ||
            !read_exact(f, L.l1x1_w, sizeof(L.l1x1_w)) ||
            !read_exact(f, L.l1x1_b, sizeof(L.l1x1_b))) {
            std::fclose(f);
            return false;
        }
    }
    if (!read_exact(f, out.head_w, sizeof(out.head_w)) ||
        !read_exact(f, &out.head_b, sizeof(float))) {
        std::fclose(f);
        return false;
    }

    // Projector weights
    auto& P = out.proj;
    P.emb_dim = static_cast<int>(out.header.emb_dim);
    P.hidden_dim = static_cast<int>(out.header.film_hidden_dim);
    P.hyper_rank = static_cast<int>(out.header.hyper_1x1_rank);
    P.conv_rank = static_cast<int>(v2.hyper_conv_rank);
    P.basis_k = static_cast<int>(hyper_basis_k);
    P.hyper_1x1_cap = v2.hyper_1x1_cap;
    P.hyper_conv_cap = v2.hyper_conv_cap;
    P.hyper_head_cap = v2.hyper_head_cap;
    P.basis_conv_cap = basis_conv_cap;
    P.basis_1x1_cap = basis_1x1_cap;
    P.basis_alpha_cap = basis_alpha_cap;

    const uint32_t fl = out.header.flags;
    const int n_pre = 2 * NUM_LAYERS * CHANNELS;
    const int n_post = (fl & FLAG_LAYER1X1_POST_FILM) ? (2 * NUM_LAYERS * CHANNELS) : 0;
    const int n_head = (fl & FLAG_HEAD_FILM) ? 2 : 0;
    const int n_in = (fl & FLAG_INPUT_GAIN_FILM) ? 1 : 0;
    const int n_rechannel = (fl & FLAG_RECHANNEL_FILM) ? CHANNELS : 0;
    const int n_hhead = (fl & FLAG_HYPER_HEAD) ? (CHANNELS * HEAD_KERNEL_SIZE + 1) : 0;
    const int n_conv_extra = (P.conv_rank > 0 || P.basis_k > 0) ? (2 * NUM_LAYERS * CHANNELS) : 0;
    const int n_basis_alphas = (P.basis_k > 0) ? (2 * NUM_LAYERS * P.basis_k + P.basis_k) : 0;
    P.total_out = n_pre + n_post + n_head + n_in + n_rechannel + n_hhead + n_conv_extra + n_basis_alphas;

    auto read_vec = [&](std::vector<float>& v, size_t n) -> bool {
        v.resize(n);
        return read_exact(f, v.data(), n * sizeof(float));
    };

    const int E = P.emb_dim, H = P.hidden_dim;
    if (!read_vec(P.fc1_w, H * E) || !read_vec(P.fc1_b, H) ||
        !read_vec(P.ln1_w, H)     || !read_vec(P.ln1_b, H) ||
        !read_vec(P.fc2_w, H * H) || !read_vec(P.fc2_b, H) ||
        !read_vec(P.ln2_w, H)     || !read_vec(P.ln2_b, H) ||
        !read_vec(P.out_w, P.total_out * H) || !read_vec(P.out_b, P.total_out)) {
        std::fclose(f);
        return false;
    }

    if (P.hyper_rank > 0) {
        const size_t n_uv = static_cast<size_t>(NUM_LAYERS) * CHANNELS * P.hyper_rank;
        if (!read_vec(P.hu_w, n_uv * H) || !read_vec(P.hu_b, n_uv) ||
            !read_vec(P.hv_w, n_uv * H) || !read_vec(P.hv_b, n_uv)) {
            std::fclose(f);
            return false;
        }
    }

    if (P.conv_rank > 0) {
        const size_t n_cu = static_cast<size_t>(NUM_LAYERS) * CHANNELS * P.conv_rank;
        size_t n_cv = 0;
        for (int i = 0; i < NUM_LAYERS; ++i) {
            n_cv += static_cast<size_t>(P.conv_rank) * CHANNELS * A2_KERNEL_SIZES[i];
        }
        if (!read_vec(P.cu_w, n_cu * H) || !read_vec(P.cu_b, n_cu) ||
            !read_vec(P.cv_w, n_cv * H) || !read_vec(P.cv_b, n_cv)) {
            std::fclose(f);
            return false;
        }
    }

    if (P.basis_k > 0) {
        const size_t M = static_cast<size_t>(P.basis_k);
        for (int i = 0; i < NUM_LAYERS; ++i) {
            const size_t sz = M * CHANNELS * CHANNELS * static_cast<size_t>(A2_KERNEL_SIZES[i]);
            if (!read_vec(P.conv_bases[i], sz)) { std::fclose(f); return false; }
        }
        if (!read_vec(P.l1x1_bases, static_cast<size_t>(NUM_LAYERS) * M * CHANNELS * CHANNELS) ||
            !read_vec(P.head_bases, M * CHANNELS * HEAD_KERNEL_SIZE)) {
            std::fclose(f);
            return false;
        }
    }

    // Presets
    out.presets.resize(out.header.num_presets);
    for (uint32_t i = 0; i < out.header.num_presets; ++i) {
        auto& pr = out.presets[i];
        if (!read_exact(f, pr.name, sizeof(pr.name)) ||
            !read_exact(f, &pr.unseen, sizeof(uint32_t)) ||
            !read_exact(f, &pr.gain_score, sizeof(float))) {
            std::fclose(f);
            return false;
        }
        if (out.header.version >= 3u) {
            if (!read_exact(f, &pr.umap_x, sizeof(float)) ||
                !read_exact(f, &pr.umap_y, sizeof(float))) {
                std::fclose(f);
                return false;
            }
        }
        pr.out_trim = 1.0f;
        if (out.header.version >= 5u) {
            if (!read_exact(f, &pr.out_trim, sizeof(float))) {
                std::fclose(f);
                return false;
            }
            if (!(pr.out_trim > 0.05f && pr.out_trim < 10.0f)) pr.out_trim = 1.0f;
        }
        if (!read_vec(pr.z, E)) {
            std::fclose(f);
            return false;
        }
        pr.name[sizeof(pr.name) - 1] = '\0';
    }
    // For v1/v2 bundles without stored UMAP coordinates, synthesize clean deterministic 2D coords
    if (out.header.version < 3u && !out.presets.empty()) {
        float min_y = 1e9f, max_y = -1e9f;
        std::vector<float> ys(out.presets.size(), 0.0f);
        for (size_t i = 0; i < out.presets.size(); ++i) {
            float acc = 0.0f;
            for (size_t d = 0; d < out.presets[i].z.size(); ++d) {
                acc += out.presets[i].z[d] * ((d & 1u) ? -1.0f : 1.0f);
            }
            ys[i] = acc;
            min_y = std::min(min_y, acc);
            max_y = std::max(max_y, acc);
        }
        const float span = std::max(1e-5f, max_y - min_y);
        for (size_t i = 0; i < out.presets.size(); ++i) {
            out.presets[i].umap_x = std::clamp(0.06f + 0.88f * out.presets[i].gain_score, 0.02f, 0.98f);
            out.presets[i].umap_y = std::clamp(0.06f + 0.88f * ((ys[i] - min_y) / span), 0.02f, 0.98f);
        }
    }

    // Cabinet IRs
    out.cabs.resize(out.header.num_cabs);
    for (uint32_t i = 0; i < out.header.num_cabs; ++i) {
        uint32_t len = 0;
        auto& cb = out.cabs[i];
        if (!read_exact(f, cb.name, sizeof(cb.name)) ||
            !read_exact(f, &len, sizeof(uint32_t)) ||
            !read_vec(cb.samples, len)) {
            std::fclose(f);
            return false;
        }
        cb.name[sizeof(cb.name) - 1] = '\0';
    }

    std::fclose(f);
    out.num_factory_presets = out.presets.size();
    load_user_clones("data_local/user_clones.bin", out);
    return true;
}

} // namespace nam3
