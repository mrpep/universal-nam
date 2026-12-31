#pragma once
// Minimal zero-dependency RIFF WAV loader (16-bit PCM or 32-bit IEEE float -> mono float32).
// Works identically on desktop Linux and bare-metal RPi4 (SD card).

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace nam3 {

inline bool load_wav_mono(const char* path, std::vector<float>& out, uint32_t& out_sr) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;

    char riff[12];
    if (std::fread(riff, 1, 12, f) != 12 ||
        std::memcmp(riff, "RIFF", 4) != 0 ||
        std::memcmp(riff + 8, "WAVE", 4) != 0) {
        std::fclose(f);
        return false;
    }

    uint16_t audio_fmt = 0, num_ch = 0, bits_per_sample = 0;
    uint32_t sr = 48000;
    bool got_fmt = false;

    while (true) {
        char hdr[8];
        if (std::fread(hdr, 1, 8, f) != 8) break;
        uint32_t chunk_sz = 0;
        std::memcpy(&chunk_sz, hdr + 4, 4);

        if (std::memcmp(hdr, "fmt ", 4) == 0 && chunk_sz >= 16) {
            uint8_t fmt[40] = {};
            const size_t rd = std::min<size_t>(chunk_sz, sizeof(fmt));
            if (std::fread(fmt, 1, rd, f) != rd) break;
            std::memcpy(&audio_fmt, fmt + 0, 2);
            std::memcpy(&num_ch, fmt + 2, 2);
            std::memcpy(&sr, fmt + 4, 4);
            std::memcpy(&bits_per_sample, fmt + 14, 2);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): real subformat sits in fmt[24..25]
            if (audio_fmt == 0xFFFEu && rd >= 26) {
                std::memcpy(&audio_fmt, fmt + 24, 2);
            }
            if (chunk_sz > rd) std::fseek(f, static_cast<long>(chunk_sz - rd), SEEK_CUR);
            got_fmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0 && got_fmt && num_ch > 0) {
            out_sr = sr;
            const float inv_ch = 1.0f / static_cast<float>(num_ch);
            if (audio_fmt == 3 && bits_per_sample == 32) {
                const size_t n_frames = chunk_sz / (4u * num_ch);
                std::vector<float> tmp(n_frames * num_ch);
                if (std::fread(tmp.data(), sizeof(float), tmp.size(), f) != tmp.size()) {
                    std::fclose(f);
                    return false;
                }
                out.resize(n_frames);
                for (size_t i = 0; i < n_frames; ++i) {
                    float s = 0.0f;
                    for (uint16_t c = 0; c < num_ch; ++c) s += tmp[i * num_ch + c];
                    out[i] = s * inv_ch;
                }
                std::fclose(f);
                return true;
            } else if (audio_fmt == 1 && bits_per_sample == 24) {
                const size_t n_frames = chunk_sz / (3u * num_ch);
                std::vector<uint8_t> tmp(n_frames * 3u * num_ch);
                if (std::fread(tmp.data(), 1, tmp.size(), f) != tmp.size()) {
                    std::fclose(f);
                    return false;
                }
                out.resize(n_frames);
                for (size_t i = 0; i < n_frames; ++i) {
                    float s = 0.0f;
                    for (uint16_t c = 0; c < num_ch; ++c) {
                        const size_t off = (i * num_ch + c) * 3u;
                        int32_t v = static_cast<int32_t>(tmp[off]) |
                                    (static_cast<int32_t>(tmp[off + 1]) << 8) |
                                    (static_cast<int32_t>(tmp[off + 2]) << 16);
                        if (v & 0x00800000) v |= 0xFF000000;
                        s += static_cast<float>(v) * (1.0f / 8388608.0f);
                    }
                    out[i] = s * inv_ch;
                }
                std::fclose(f);
                return true;
            } else if (audio_fmt == 1 && bits_per_sample == 16) {
                const size_t n_frames = chunk_sz / (2u * num_ch);
                std::vector<int16_t> tmp(n_frames * num_ch);
                if (std::fread(tmp.data(), sizeof(int16_t), tmp.size(), f) != tmp.size()) {
                    std::fclose(f);
                    return false;
                }
                out.resize(n_frames);
                for (size_t i = 0; i < n_frames; ++i) {
                    float s = 0.0f;
                    for (uint16_t c = 0; c < num_ch; ++c) s += static_cast<float>(tmp[i * num_ch + c]) / 32768.0f;
                    out[i] = s * inv_ch;
                }
                std::fclose(f);
                return true;
            }
            break;
        } else {
            std::fseek(f, static_cast<long>(chunk_sz + (chunk_sz & 1u)), SEEK_CUR);
        }
    }

    std::fclose(f);
    return false;
}

} // namespace nam3
