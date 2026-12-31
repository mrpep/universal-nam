#pragma once
// Zero-dependency Linux USB-MIDI / ALSA RawMIDI reader (`/dev/snd/midiC*D*`).
// Auto-connects to plugged-in MIDI controllers (e.g. Livtra Nexfoot) without libasound!

#include "../dsp/midi_router.hpp"
#include <atomic>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <thread>
#include <unistd.h>

namespace nam3 {

class RawMidiInputThread {
public:
    ~RawMidiInputThread() { stop(); }

    void start(MidiEventQueue& queue) {
        if (running_.load()) return;
        queue_ = &queue;
        running_.store(true);
        th_ = std::thread([this]() { loop(); });
    }

    void stop() {
        running_.store(false);
        if (th_.joinable()) th_.join();
    }

    bool connected() const noexcept { return connected_.load(std::memory_order_relaxed); }

private:
    static std::string find_midi_device() {
        DIR* d = ::opendir("/dev/snd");
        if (!d) return {};
        std::string found;
        while (auto* ent = ::readdir(d)) {
            if (std::strncmp(ent->d_name, "midiC", 5) == 0) {
                found = std::string("/dev/snd/") + ent->d_name;
                break;
            }
        }
        ::closedir(d);
        return found;
    }

    void loop() {
        int fd = -1;
        uint8_t buf[64];
        while (running_.load(std::memory_order_relaxed)) {
            if (fd < 0) {
                const std::string dev = find_midi_device();
                if (!dev.empty()) {
                    fd = ::open(dev.c_str(), O_RDONLY | O_NONBLOCK);
                    if (fd >= 0) {
                        connected_.store(true, std::memory_order_relaxed);
                        std::fprintf(stderr, "[MIDI] Connected to %s\n", dev.c_str());
                    }
                }
                if (fd < 0) {
                    connected_.store(false, std::memory_order_relaxed);
                    ::usleep(500000); // Re-scan every 500 ms for hot-plugged Nexfoot!
                    continue;
                }
            }
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            const int r = ::poll(&pfd, 1, 100);
            if (r > 0 && (pfd.revents & POLLIN)) {
                const ssize_t n = ::read(fd, buf, sizeof(buf));
                if (n > 0 && queue_) {
                    queue_->feed_bytes(buf, static_cast<size_t>(n));
                } else if (n <= 0) {
                    ::close(fd);
                    fd = -1;
                    connected_.store(false, std::memory_order_relaxed);
                }
            } else if (r > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
                ::close(fd);
                fd = -1;
                connected_.store(false, std::memory_order_relaxed);
            }
        }
        if (fd >= 0) ::close(fd);
        connected_.store(false, std::memory_order_relaxed);
    }

    MidiEventQueue* queue_ = nullptr;
    std::atomic<bool> running_{false};
    std::atomic<bool> connected_{false};
    std::thread th_;
};

} // namespace nam3
