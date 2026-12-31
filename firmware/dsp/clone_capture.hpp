#pragma once
// Lock-Free Live 4s Audio Capture + Async One-Click Amp Cloner Bridge (`clone_capture.hpp`).
//
// Audio thread: calls `feed_audio_rt(in_mono, n)` — zero allocation, zero mutex, zero overhead
// when not actively recording.
// UI thread: triggers 4s live recording for X_IN (your guitar) or X_OUT (target amp/return),
// picks WAV files from `data_local/captures/` or `data_local/di_loops/`, and launches
// `scripts/clone_amp.py` on a background worker thread to append a new 192D cloned amp into
// `data_local/user_clones.bin` + hot-load it into `ModelBundle::presets`!

#include "model_format.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nam3 {

class CloneCaptureManager {
public:
    static constexpr int MAX_REC_SAMPLES = 48000 * 4; // 4.0 seconds @ 48 kHz
    static constexpr int WAVE_BINS = 64;

    enum RecTarget : int { REC_NONE = 0, REC_IN = 1, REC_OUT = 2 };
    enum CloneMode : int { MODE_AUTO = 0, MODE_ALIGNED = 1, MODE_TRANSFER = 2 };
    enum Status : int { ST_IDLE = 0, ST_RECORDING = 1, ST_CLONING = 2, ST_DONE = 3, ST_ERROR = 4 };

    CloneCaptureManager() {
        buf_in_.assign(MAX_REC_SAMPLES, 0.0f);
        buf_out_.assign(MAX_REC_SAMPLES, 0.0f);
        std::memset(wave_in_, 0, sizeof(wave_in_));
        std::memset(wave_out_, 0, sizeof(wave_out_));
        scan_files();
    }

    ~CloneCaptureManager() {
        if (worker_.joinable()) worker_.join();
    }

    // ---- Audio Thread (hard real-time, lock-free, zero alloc!) ----
    void feed_audio_rt(const float* in_mono, int n) noexcept {
        const int tgt = rec_target_.load(std::memory_order_acquire);
        if (tgt == REC_NONE || !in_mono || n <= 0) return;
        int pos = rec_pos_.load(std::memory_order_relaxed);
        float* dst = (tgt == REC_IN) ? buf_in_.data() : buf_out_.data();
        float* wbins = (tgt == REC_IN) ? wave_in_ : wave_out_;
        const int bin_step = MAX_REC_SAMPLES / WAVE_BINS;

        for (int i = 0; i < n && pos < MAX_REC_SAMPLES; ++i, ++pos) {
            const float s = in_mono[i];
            dst[pos] = s;
            const int b = std::min(WAVE_BINS - 1, pos / bin_step);
            const float a = std::fabs(s);
            if (a > wbins[b]) wbins[b] = a;
        }
        rec_pos_.store(pos, std::memory_order_release);
        if (pos >= MAX_REC_SAMPLES) {
            if (tgt == REC_IN) has_in_audio_.store(true, std::memory_order_release);
            else has_out_audio_.store(true, std::memory_order_release);
            rec_target_.store(REC_NONE, std::memory_order_release);
            status_.store(ST_IDLE, std::memory_order_release);
        }
    }

    // ---- UI Thread Helpers ----
    void start_record(RecTarget tgt) {
        if (status_.load(std::memory_order_relaxed) == ST_CLONING) return;
        rec_target_.store(REC_NONE, std::memory_order_release);
        if (tgt == REC_IN) {
            std::fill(buf_in_.begin(), buf_in_.end(), 0.0f);
            std::memset(wave_in_, 0, sizeof(wave_in_));
            in_label_ = "LIVE GUITAR (4.0s)";
            in_file_path_.clear();
            has_in_audio_.store(false, std::memory_order_release);
        } else if (tgt == REC_OUT) {
            std::fill(buf_out_.begin(), buf_out_.end(), 0.0f);
            std::memset(wave_out_, 0, sizeof(wave_out_));
            out_label_ = "LIVE TARGET (4.0s)";
            out_file_path_.clear();
            has_out_audio_.store(false, std::memory_order_release);
        }
        rec_pos_.store(0, std::memory_order_release);
        status_.store(ST_RECORDING, std::memory_order_release);
        rec_target_.store(tgt, std::memory_order_release);
    }

    void stop_record() {
        const int tgt = rec_target_.exchange(REC_NONE, std::memory_order_acq_rel);
        const int pos = rec_pos_.load(std::memory_order_relaxed);
        if (tgt == REC_IN && pos > 24000) has_in_audio_.store(true, std::memory_order_release);
        if (tgt == REC_OUT && pos > 24000) has_out_audio_.store(true, std::memory_order_release);
        if (status_.load(std::memory_order_relaxed) == ST_RECORDING) {
            status_.store(ST_IDLE, std::memory_order_release);
        }
    }

    // Load a WAV file (16-bit PCM or 32-bit float) into X_IN or X_OUT preview & file path
    bool load_wav_slot(bool is_in, const std::string& path, const std::string& disp_name) {
        if (rec_target_.load(std::memory_order_relaxed) != REC_NONE) return false;
        std::vector<float> tmp;
        if (!read_wav_preview(path.c_str(), tmp)) return false;
        if (is_in) {
            in_file_path_ = path;
            in_label_ = disp_name;
            fill_wave_bins(tmp, wave_in_);
            has_in_audio_.store(true, std::memory_order_release);
        } else {
            out_file_path_ = path;
            out_label_ = disp_name;
            fill_wave_bins(tmp, wave_out_);
            has_out_audio_.store(true, std::memory_order_release);
        }
        return true;
    }

    void scan_files() {
        in_files_.clear();
        out_files_.clear();
        auto scan_dir = [](const char* dir, std::vector<std::pair<std::string, std::string>>& dst) {
            DIR* d = opendir(dir);
            if (!d) return;
            std::vector<std::string> names;
            while (struct dirent* ent = readdir(d)) {
                std::string n = ent->d_name;
                if (n.size() > 4 && (n.substr(n.size() - 4) == ".wav" || n.substr(n.size() - 4) == ".WAV")) {
                    names.push_back(n);
                }
            }
            closedir(d);
            std::sort(names.begin(), names.end());
            for (const auto& n : names) {
                std::string disp = n.substr(0, n.size() - 4);
                for (char& c : disp) {
                    if (c == '_') c = ' ';
                    else if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
                }
                dst.push_back({std::string(dir) + "/" + n, disp});
            }
        };
        scan_dir("data_local/di_loops", in_files_);
        scan_dir("data_local/captures", in_files_);
        scan_dir("data_local/captures", out_files_);
        // Also allow picking di_loops in out_files only if captures is empty
        if (out_files_.empty()) {
            scan_dir("data_local/di_loops", out_files_);
        }
        // Auto-select first available DI for X_IN so user is 1-tap ready!
        if (!has_in_audio_.load() && !in_files_.empty()) {
            in_file_idx_ = 0;
            load_wav_slot(true, in_files_[0].first, in_files_[0].second);
        }
        if (!has_out_audio_.load() && !out_files_.empty()) {
            out_file_idx_ = 0;
            load_wav_slot(false, out_files_[0].first, out_files_[0].second);
        }
    }

    void cycle_file(bool is_in, int delta) {
        scan_files();
        auto& list = is_in ? in_files_ : out_files_;
        if (list.empty()) return;
        int& idx = is_in ? in_file_idx_ : out_file_idx_;
        const int n = static_cast<int>(list.size());
        idx = (idx + delta + n) % n;
        load_wav_slot(is_in, list[static_cast<size_t>(idx)].first, list[static_cast<size_t>(idx)].second);
    }

    // Trigger asynchronous background cloning via `scripts/clone_amp.py`
    bool start_clone(CloneMode mode, const std::string& custom_name = "") {
        if (status_.load(std::memory_order_relaxed) == ST_CLONING) return false;
        if (!has_in_audio_.load() || !has_out_audio_.load()) {
            set_message("NEED BOTH X_IN AND X_OUT AUDIO!");
            status_.store(ST_ERROR, std::memory_order_release);
            return false;
        }
        if (worker_.joinable()) worker_.join();

        std::string in_path = in_file_path_;
        std::string out_path = out_file_path_;
        if (in_path.empty()) {
            in_path = "/tmp/nam3_clone_in.wav";
            const int n = std::max(48000, std::min(MAX_REC_SAMPLES, rec_pos_.load() > 0 ? rec_pos_.load() : MAX_REC_SAMPLES));
            write_wav_f32_48k(in_path.c_str(), buf_in_.data(), n);
        }
        if (out_path.empty()) {
            out_path = "/tmp/nam3_clone_out.wav";
            const int n = std::max(48000, std::min(MAX_REC_SAMPLES, rec_pos_.load() > 0 ? rec_pos_.load() : MAX_REC_SAMPLES));
            write_wav_f32_48k(out_path.c_str(), buf_out_.data(), n);
        }

        std::string name = custom_name;
        if (name.empty()) {
            ++clone_counter_;
            char buf[48];
            std::string stem = out_label_;
            if (stem.size() > 22) stem.resize(22);
            std::snprintf(buf, sizeof(buf), "CLONE #%02d %s", clone_counter_, stem.c_str());
            name = buf;
        }
        const char* mode_str = (mode == MODE_ALIGNED) ? "aligned" : (mode == MODE_TRANSFER ? "transfer" : "auto");

        status_.store(ST_CLONING, std::memory_order_release);
        set_message("ENCODING AMP TRANSFER ON CPU...");

        worker_ = std::thread([this, in_path, out_path, name, mode_str]() {
            const char* py = "python3";
            if (FILE* f = std::fopen(".venv/bin/python", "r")) { std::fclose(f); py = ".venv/bin/python"; }
            std::string cmd = std::string(py) + " scripts/clone_amp.py"
                + " --in-wav \"" + in_path + "\""
                + " --out-wav \"" + out_path + "\""
                + " --name \"" + name + "\""
                + " --mode " + mode_str + " 2>&1";

            FILE* pipe = popen(cmd.c_str(), "r");
            if (!pipe) {
                set_message("ERR: FAILED TO LAUNCH CLONER");
                status_.store(ST_ERROR, std::memory_order_release);
                return;
            }
            std::string output;
            char line[512];
            while (std::fgets(line, sizeof(line), pipe)) {
                output += line;
            }
            const int rc = pclose(pipe);
            if (rc != 0 || output.find("\"ok\": true") == std::string::npos) {
                std::string err = "CLONE FAILED (CHECK ENCODER CKPT)";
                if (!output.empty()) {
                    size_t pos = output.find_last_not_of("\r\n");
                    if (pos != std::string::npos) {
                        size_t start = output.find_last_of('\n', pos);
                        err = output.substr(start == std::string::npos ? 0 : start + 1, 56);
                    }
                }
                set_message(err);
                status_.store(ST_ERROR, std::memory_order_release);
                return;
            }

            // Parse mode, gate, and nearest factory amp from JSON summary cleanly
            auto extract_str = [&](const char* key) -> std::string {
                std::string k = std::string("\"") + key + "\": \"";
                size_t p = output.find(k);
                if (p == std::string::npos) return "";
                p += k.size();
                size_t e = output.find('"', p);
                return (e != std::string::npos) ? output.substr(p, e - p) : "";
            };
            auto extract_num = [&](const char* key) -> std::string {
                std::string k = std::string("\"") + key + "\": ";
                size_t p = output.find(k);
                if (p == std::string::npos) return "";
                p += k.size();
                size_t e = output.find_first_of(",}", p);
                return (e != std::string::npos) ? output.substr(p, e - p) : "";
            };
            std::string r_mode = extract_str("mode");
            std::string r_gate = extract_num("gate");
            std::string r_near;
            size_t np = output.find("\"nearest\": [\"");
            if (np != std::string::npos) {
                np += 13;
                size_t ne = output.find('"', np);
                if (ne != std::string::npos) r_near = output.substr(np, std::min<size_t>(28, ne - np));
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                last_cloned_name_ = name;
                last_nearest_ = r_near;
                last_mode_badge_ = r_mode + " g=" + r_gate;
                status_msg_ = "READY! [" + r_mode + " g=" + r_gate + "] NEAR: " + r_near;
            }
            hot_reload_pending_.store(true, std::memory_order_release);
            status_.store(ST_DONE, std::memory_order_release);
        });
        return true;
    }

    // Called from UI thread: returns index of newly cloned preset if hot-reload just happened, else -1
    int poll_hot_reload(ModelBundle& bundle) {
        if (!hot_reload_pending_.exchange(false, std::memory_order_acq_rel)) return -1;
        const int n = load_user_clones("data_local/user_clones.bin", bundle);
        if (n <= 0 || bundle.presets.empty()) return -1;
        return static_cast<int>(bundle.presets.size()) - 1;
    }

    // Getters for UI rendering
    Status status() const noexcept { return static_cast<Status>(status_.load(std::memory_order_relaxed)); }
    RecTarget rec_target() const noexcept { return static_cast<RecTarget>(rec_target_.load(std::memory_order_relaxed)); }
    float rec_progress() const noexcept { return static_cast<float>(rec_pos_.load(std::memory_order_relaxed)) / MAX_REC_SAMPLES; }
    bool has_in() const noexcept { return has_in_audio_.load(std::memory_order_relaxed); }
    bool has_out() const noexcept { return has_out_audio_.load(std::memory_order_relaxed); }
    const float* wave_in() const noexcept { return wave_in_; }
    const float* wave_out() const noexcept { return wave_out_; }
    const std::string& in_label() const noexcept { return in_label_; }
    const std::string& out_label() const noexcept { return out_label_; }
    int num_in_files() const noexcept { return static_cast<int>(in_files_.size()); }
    int num_out_files() const noexcept { return static_cast<int>(out_files_.size()); }

    std::string status_message() const {
        std::lock_guard<std::mutex> lk(mu_);
        return status_msg_;
    }
    std::string last_nearest() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_nearest_;
    }

private:
    void set_message(const std::string& m) {
        std::lock_guard<std::mutex> lk(mu_);
        status_msg_ = m;
    }

    static void fill_wave_bins(const std::vector<float>& samples, float out_bins[WAVE_BINS]) {
        std::memset(out_bins, 0, sizeof(float) * WAVE_BINS);
        if (samples.empty()) return;
        const size_t n = samples.size();
        float max_p = 1e-4f;
        for (int b = 0; b < WAVE_BINS; ++b) {
            const size_t i0 = (static_cast<size_t>(b) * n) / WAVE_BINS;
            const size_t i1 = std::max(i0 + 1, (static_cast<size_t>(b + 1) * n) / WAVE_BINS);
            float p = 0.0f;
            for (size_t i = i0; i < i1 && i < n; ++i) p = std::max(p, std::fabs(samples[i]));
            out_bins[b] = p;
            max_p = std::max(max_p, p);
        }
        const float inv = 1.0f / max_p;
        for (int b = 0; b < WAVE_BINS; ++b) out_bins[b] *= inv;
    }

    static bool read_wav_preview(const char* path, std::vector<float>& out) {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        uint8_t h[12];
        if (std::fread(h, 1, 12, f) != 12 || std::memcmp(h, "RIFF", 4) != 0 || std::memcmp(h + 8, "WAVE", 4) != 0) {
            std::fclose(f);
            return false;
        }
        uint16_t fmt = 0, ch = 1, bps = 16;
        uint32_t data_sz = 0;
        long data_off = -1;
        while (true) {
            uint8_t chdr[8];
            if (std::fread(chdr, 1, 8, f) != 8) break;
            uint32_t csz = static_cast<uint32_t>(chdr[4]) | (static_cast<uint32_t>(chdr[5]) << 8) |
                           (static_cast<uint32_t>(chdr[6]) << 16) | (static_cast<uint32_t>(chdr[7]) << 24);
            if (std::memcmp(chdr, "fmt ", 4) == 0 && csz >= 16) {
                uint8_t fb[16];
                if (std::fread(fb, 1, 16, f) != 16) break;
                fmt = static_cast<uint16_t>(fb[0] | (fb[1] << 8));
                ch = static_cast<uint16_t>(fb[2] | (fb[3] << 8));
                bps = static_cast<uint16_t>(fb[14] | (fb[15] << 8));
                if (csz > 16) std::fseek(f, static_cast<long>(csz - 16), SEEK_CUR);
            } else if (std::memcmp(chdr, "data", 4) == 0) {
                data_off = std::ftell(f);
                data_sz = csz;
                break;
            } else {
                std::fseek(f, static_cast<long>(csz + (csz & 1u)), SEEK_CUR);
            }
        }
        if (data_off < 0 || ch == 0 || (bps != 16 && bps != 24 && bps != 32)) {
            std::fclose(f);
            return false;
        }
        const uint32_t frame_bytes = ch * (bps / 8);
        const uint32_t total_frames = std::min<uint32_t>(data_sz / frame_bytes, 48000u * 10u);
        std::vector<uint8_t> raw(static_cast<size_t>(total_frames) * frame_bytes);
        if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
            std::fclose(f);
            return false;
        }
        std::fclose(f);
        out.resize(total_frames);
        for (uint32_t i = 0; i < total_frames; ++i) {
            const uint8_t* p = &raw[static_cast<size_t>(i) * frame_bytes];
            float s = 0.0f;
            if (fmt == 3 && bps == 32) {
                std::memcpy(&s, p, 4);
            } else if (bps == 16) {
                int16_t v = static_cast<int16_t>(p[0] | (p[1] << 8));
                s = static_cast<float>(v) / 32768.0f;
            } else if (bps == 24) {
                int32_t v = (static_cast<int32_t>(p[0]) << 8) | (static_cast<int32_t>(p[1]) << 16) | (static_cast<int32_t>(p[2]) << 24);
                s = static_cast<float>(v >> 8) / 8388608.0f;
            }
            out[i] = s;
        }
        return !out.empty();
    }

    static bool write_wav_f32_48k(const char* path, const float* data, int n) {
        FILE* f = std::fopen(path, "wb");
        if (!f) return false;
        const uint32_t sr = 48000u;
        const uint16_t ch = 1u, bps = 32u, fmt = 3u; // IEEE float32
        const uint32_t byte_rate = sr * ch * (bps / 8);
        const uint16_t block_align = ch * (bps / 8);
        const uint32_t data_sz = static_cast<uint32_t>(n) * sizeof(float);
        const uint32_t riff_sz = 36u + data_sz;
        std::fwrite("RIFF", 1, 4, f);
        std::fwrite(&riff_sz, 4, 1, f);
        std::fwrite("WAVEfmt ", 1, 8, f);
        const uint32_t fmt_sz = 16u;
        std::fwrite(&fmt_sz, 4, 1, f);
        std::fwrite(&fmt, 2, 1, f);
        std::fwrite(&ch, 2, 1, f);
        std::fwrite(&sr, 4, 1, f);
        std::fwrite(&byte_rate, 4, 1, f);
        std::fwrite(&block_align, 2, 1, f);
        std::fwrite(&bps, 2, 1, f);
        std::fwrite("data", 1, 4, f);
        std::fwrite(&data_sz, 4, 1, f);
        std::fwrite(data, sizeof(float), static_cast<size_t>(n), f);
        std::fclose(f);
        return true;
    }

    std::vector<float> buf_in_;
    std::vector<float> buf_out_;
    float wave_in_[WAVE_BINS];
    float wave_out_[WAVE_BINS];
    std::atomic<int> rec_target_{REC_NONE};
    std::atomic<int> rec_pos_{0};
    std::atomic<int> status_{ST_IDLE};
    std::atomic<bool> has_in_audio_{false};
    std::atomic<bool> has_out_audio_{false};
    std::atomic<bool> hot_reload_pending_{false};

    std::string in_file_path_;
    std::string out_file_path_;
    std::string in_label_ = "NONE";
    std::string out_label_ = "NONE";
    std::vector<std::pair<std::string, std::string>> in_files_;
    std::vector<std::pair<std::string, std::string>> out_files_;
    int in_file_idx_ = 0;
    int out_file_idx_ = 0;
    int clone_counter_ = 0;

    mutable std::mutex mu_;
    std::string status_msg_ = "PICK OR RECORD X_IN (YOUR GUITAR) + X_OUT (AMP/SONG)";
    std::string last_cloned_name_;
    std::string last_nearest_;
    std::string last_mode_badge_;
    std::thread worker_;
};

} // namespace nam3
