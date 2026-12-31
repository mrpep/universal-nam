#pragma once
// Thin runtime-loaded (`dlopen`) PulseAudio Simple API wrapper (zero -dev headers required!).
// Mirrors the exact AudioHAL interface that will later be backed by bare-metal RPi4 I2S DMA.

#include <cstdint>
#include <cstdio>
#include <dlfcn.h>

namespace nam3::desktop {

// Exact PulseAudio C ABI structs (x86_64 / aarch64 Linux)
struct pa_sample_spec {
    int32_t  format;   // PA_SAMPLE_FLOAT32LE = 5
    uint32_t rate;     // 48000
    uint8_t  channels; // 1 or 2
};

struct pa_buffer_attr {
    uint32_t maxlength;
    uint32_t tlength;
    uint32_t prebuf;
    uint32_t minreq;
    uint32_t fragsize;
};

static constexpr int PA_STREAM_PLAYBACK  = 1;
static constexpr int PA_STREAM_RECORD    = 2;
static constexpr int PA_SAMPLE_FLOAT32LE = 5;

class PulseAudioSimple {
public:
    ~PulseAudioSimple() { close(); }

    bool open(bool record, uint32_t sample_rate = 48000, uint8_t channels = 2,
              uint32_t target_frames = 512, const char* stream_name = "NAM3 Audio") {
        lib_ = dlopen("libpulse-simple.so.0", RTLD_LAZY);
        if (!lib_) {
            std::fprintf(stderr, "[audio] dlopen(libpulse-simple.so.0) failed: %s\n", dlerror());
            return false;
        }
        fn_new_   = reinterpret_cast<FnNew>(dlsym(lib_, "pa_simple_new"));
        fn_write_ = reinterpret_cast<FnWrite>(dlsym(lib_, "pa_simple_write"));
        fn_read_  = reinterpret_cast<FnRead>(dlsym(lib_, "pa_simple_read"));
        fn_free_  = reinterpret_cast<FnFree>(dlsym(lib_, "pa_simple_free"));
        if (!fn_new_ || !fn_write_ || !fn_read_ || !fn_free_) {
            std::fprintf(stderr, "[audio] Missing symbols in libpulse-simple.so.0\n");
            close();
            return false;
        }

        pa_sample_spec ss{PA_SAMPLE_FLOAT32LE, sample_rate, channels};
        const uint32_t bytes_per_frame = static_cast<uint32_t>(channels) * sizeof(float);
        const uint32_t target_bytes = target_frames * bytes_per_frame;
        pa_buffer_attr attr{
            static_cast<uint32_t>(-1), // maxlength
            record ? static_cast<uint32_t>(-1) : target_bytes, // tlength
            static_cast<uint32_t>(-1), // prebuf
            static_cast<uint32_t>(-1), // minreq
            record ? target_bytes : static_cast<uint32_t>(-1), // fragsize
        };

        int err = 0;
        handle_ = fn_new_(nullptr, "NAM3 Simulator",
                          record ? PA_STREAM_RECORD : PA_STREAM_PLAYBACK,
                          nullptr, stream_name, &ss, nullptr, &attr, &err);
        if (!handle_) {
            std::fprintf(stderr, "[audio] pa_simple_new(record=%d) failed (err=%d)\n",
                         record ? 1 : 0, err);
            close();
            return false;
        }
        return true;
    }

    bool write(const float* interleaved, size_t num_floats) {
        if (!handle_) return false;
        int err = 0;
        return fn_write_(handle_, interleaved, num_floats * sizeof(float), &err) >= 0;
    }

    bool read(float* out, size_t num_floats) {
        if (!handle_) return false;
        int err = 0;
        return fn_read_(handle_, out, num_floats * sizeof(float), &err) >= 0;
    }

    void close() {
        if (handle_ && fn_free_) {
            fn_free_(handle_);
            handle_ = nullptr;
        }
        if (lib_) {
            dlclose(lib_);
            lib_ = nullptr;
        }
    }

    bool is_open() const { return handle_ != nullptr; }

private:
    using FnNew = void* (*)(const char*, const char*, int, const char*, const char*,
                            const pa_sample_spec*, const void*, const pa_buffer_attr*, int*);
    using FnWrite = int (*)(void*, const void*, size_t, int*);
    using FnRead  = int (*)(void*, void*, size_t, int*);
    using FnFree  = void (*)(void*);

    void* lib_ = nullptr;
    void* handle_ = nullptr;
    FnNew fn_new_ = nullptr;
    FnWrite fn_write_ = nullptr;
    FnRead fn_read_ = nullptr;
    FnFree fn_free_ = nullptr;
};

} // namespace nam3::desktop
