// NAM3 Bare-Metal-Mirroring Laptop Simulator (800x480 X11 Framebuffer + PulseAudio).
// Exercises the EXACT same C++17 DSP engine and 800x480 pixel framebuffer UI that will
// compile for bare-metal Raspberry Pi 4 (rsta2/circle + 5" DSI touch + I2S HAT).
//
// Usage:
//   ./nam3_sim [model.nam3] [di_loop.wav]
// Controls:
//   Mouse drag/click = 5" Capacitive Touch
//   1..4 = Switch tabs (PAD / RIG / RIGS / AMPS)
//   Space = Play / Pause DI loop
//   D = Cycle guitar DI loop (power chords, chugs, rock riffs, clean, lead...)
//   C = Cycle Cabinet IR
//   Esc / Q = Quit

#include "../dsp/model_format.hpp"
#include "../dsp/pedalboard.hpp"
#include "../ui/fb_gfx.hpp"
#include "../ui/kaoss_ui.hpp"
#include "audio_pulse_dl.hpp"
#include "midi_alsa_raw.hpp"
#include "wav_reader.hpp"

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

static void pin_current_thread_core(int core_id) {
#if defined(__linux__)
    const unsigned ncpu = std::thread::hardware_concurrency();
    if (ncpu >= 4 && core_id >= 0 && core_id < static_cast<int>(ncpu)) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(core_id, &mask);
        pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
    }
#endif
}

static float read_soc_temp_c() {
    static const char* kPaths[] = {
        "/sys/class/thermal/thermal_zone0/temp",
        "/sys/class/hwmon/hwmon0/temp1_input",
        "/sys/class/hwmon/hwmon1/temp1_input",
    };
    for (const char* p : kPaths) {
        if (std::FILE* f = std::fopen(p, "r")) {
            long milli = 0;
            const bool ok = (std::fscanf(f, "%ld", &milli) == 1);
            std::fclose(f);
            if (ok && milli > 1000 && milli < 130000) {
                return static_cast<float>(milli) * 0.001f;
            }
        }
    }
    return -1.0f;
}

int main(int argc, char** argv) {
    const char* model_path = (argc > 1) ? argv[1] : "data_local/model.nam3";
    const char* di_path    = (argc > 2) ? argv[2] : "data_local/di_loop.wav";
    const int pa_buf_frames = (argc > 3) ? std::max(256, std::atoi(argv[3])) : 1024; // 21.3ms glitch-free desktop default

    nam3::ModelBundle bundle;
    if (!nam3::load_nam3_file(model_path, bundle)) {
        std::fprintf(stderr, "ERROR: Cannot load %s\n", model_path);
        return 1;
    }

    struct DiLoopEntry {
        std::string name;
        std::vector<float> audio;
    };
    std::vector<DiLoopEntry> di_bank;
    auto try_add_di = [&](const std::string& p) {
        std::vector<float> buf;
        uint32_t sr_tmp = 48000;
        if (nam3::load_wav_mono(p.c_str(), buf, sr_tmp) && !buf.empty()) {
            di_bank.push_back({std::filesystem::path(p).filename().string(), std::move(buf)});
        }
    };
    try_add_di(di_path);
    // Also auto-load all curated DI loops in data_local/di_loops/ so pressing 'D' cycles live!
    const std::filesystem::path loops_dir("data_local/di_loops");
    if (std::filesystem::exists(loops_dir) && std::filesystem::is_directory(loops_dir)) {
        std::vector<std::string> found;
        for (const auto& entry : std::filesystem::directory_iterator(loops_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".wav") {
                const std::string p_str = entry.path().string();
                if (std::filesystem::path(p_str).filename() != std::filesystem::path(di_path).filename()) {
                    found.push_back(p_str);
                }
            }
        }
        std::sort(found.begin(), found.end());
        for (const auto& p : found) try_add_di(p);
    }
    if (di_bank.empty()) {
        std::fprintf(stderr, "WARN: Could not load %s; generating fallback test chord.\n", di_path);
        std::vector<float> fb_audio(48000 * 4);
        for (size_t i = 0; i < fb_audio.size(); ++i) {
            const float t = static_cast<float>(i) / 48000.0f;
            const float env = std::exp(-1.5f * std::fmod(t, 1.0f));
            fb_audio[i] = 0.14f * env * (std::sin(6.28318f * 110.0f * t) +
                                         0.7f * std::sin(6.28318f * 164.81f * t) +
                                         0.5f * std::sin(6.28318f * 220.0f * t));
        }
        di_bank.push_back({"fallback_chord", std::move(fb_audio)});
    }
    std::atomic<int> active_di{0};

    std::printf("NAM3 Simulator | Model: %s (%zu presets, %zu cabs) | DI Bank: %zu loops (press 'D' to cycle!)\n",
                model_path, bundle.presets.size(), bundle.cabs.size(), di_bank.size());
    std::printf("  Active DI [1/%zu]: %s (%.1fs)\n",
                di_bank.size(), di_bank[0].name.c_str(),
                static_cast<double>(di_bank[0].audio.size()) / 48000.0);

    // Static allocation of PedalboardEngine on heap once at startup (matches bare-metal static BSS)
    auto rig = std::make_unique<nam3::PedalboardEngine>();
    rig->init(bundle);

    nam3::ui::KaossUI ui;
    ui.init(bundle, *rig);
    {
        std::vector<std::string> disp_names;
        disp_names.reserve(di_bank.size());
        for (const auto& e : di_bank) {
            std::string s = e.name;
            if (s.size() > 4 && s.substr(s.size() - 4) == ".wav") s.resize(s.size() - 4);
            if (s.size() > 3 && s[0] >= '0' && s[0] <= '9' && s[1] >= '0' && s[1] <= '9' && s[2] == '_') {
                s = s.substr(3);
            }
            for (char& ch : s) {
                if (ch == '_') ch = ' ';
                else if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
            }
            disp_names.push_back(std::move(s));
        }
        ui.set_di_names(std::move(disp_names));
    }

    std::atomic<bool> running{true};
    std::atomic<bool> paused{false};
    std::atomic<bool> live_in{false};

    // Auto-connect USB-MIDI controllers (e.g. Livtra Nexfoot) via Linux RawMIDI
    nam3::RawMidiInputThread midi_in;
    midi_in.start(rig->midi_queue);

    // Enable lock-free Core-2 async morphing (UI never stalls on FiLMProjector; latest-wins!)
    rig->set_async_morph_enabled(true);
    rig->telemetry.cpu_temp_c.store(read_soc_temp_c(), std::memory_order_relaxed);
    std::thread morph_thread([&]() {
        pin_current_thread_core(2);
        auto last_temp = std::chrono::steady_clock::now();
        while (running.load(std::memory_order_relaxed)) {
            const bool did_morph = rig->service_pending_morph();
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_temp).count() >= 1000) {
                rig->telemetry.cpu_temp_c.store(read_soc_temp_c(), std::memory_order_relaxed);
                last_temp = now;
            }
            // Pace morphs to ~30 Hz max so CondConv bases never thrash RPi4 shared L2 cache
            std::this_thread::sleep_for(std::chrono::milliseconds(did_morph ? 25 : 8));
        }
    });

    // Dedicated real-time audio worker thread (pinned to Core 1, mirrors bare-metal RPi4!)
    std::thread audio_thread([&]() {
        pin_current_thread_core(1);
        nam3::desktop::PulseAudioSimple pa_out;
        nam3::desktop::PulseAudioSimple pa_in;
        const bool audio_ok = pa_out.open(false, 48000, 2, static_cast<uint32_t>(pa_buf_frames), "NAM3 Guitar Rig");
        if (!audio_ok) {
            std::fprintf(stderr, "[audio] Running in silent fallback mode (no PulseAudio server).\n");
        }

        // 256-sample desktop IO blocks (5.33 ms, 4x fewer PulseAudio IPC calls -> zero drops!)
        // Inside PedalboardEngine, StreamingFiLMA2WaveNet still executes in L1-cached 64-sample sub-blocks.
        constexpr int BLOCK = 256;
        float in_blk[BLOCK];
        float out_l[BLOCK];
        float out_r[BLOCK];
        float out_stereo[BLOCK * 2];
        size_t di_pos = 0;
        int last_di_idx = 0;
        float smooth_cpu = 0.0f;
        const double block_budget_us = (1e6 * BLOCK) / 48000.0;
        uint64_t total_blocks = 0;
        uint64_t xrun_blocks = 0;
        double max_dsp_ms = 0.0;

        std::printf("[audio] Buffer=%d frames (%.1f ms) | Block=%d frames (%.2f ms) | Algorithmic latency=0.17 ms (8 samp)\n",
                    pa_buf_frames, 1000.0 * pa_buf_frames / 48000.0, BLOCK, block_budget_us * 1e-3);

        while (running.load(std::memory_order_relaxed)) {
            if (paused.load(std::memory_order_relaxed)) {
                std::memset(out_stereo, 0, sizeof(out_stereo));
                if (audio_ok) pa_out.write(out_stereo, BLOCK * 2);
                else std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }

            if (live_in.load(std::memory_order_relaxed)) {
                if (!pa_in.is_open()) pa_in.open(true, 48000, 1, static_cast<uint32_t>(pa_buf_frames / 2), "NAM3 Live Guitar In");
                if (pa_in.is_open() && pa_in.read(in_blk, BLOCK)) {
                    // Got live mono audio block
                } else {
                    std::memset(in_blk, 0, sizeof(in_blk));
                }
            } else {
                if (pa_in.is_open()) pa_in.close();
                const int di_idx = std::clamp(active_di.load(std::memory_order_relaxed), 0, static_cast<int>(di_bank.size()) - 1);
                if (di_idx != last_di_idx) { di_pos = 0; last_di_idx = di_idx; }
                const auto& cur_di = di_bank[static_cast<size_t>(di_idx)].audio;
                for (int i = 0; i < BLOCK; ++i) {
                    in_blk[i] = cur_di[di_pos++];
                    if (di_pos >= cur_di.size()) di_pos = 0;
                }
            }

            ui.clone_capture.feed_audio_rt(in_blk, BLOCK);
            const auto t0 = std::chrono::steady_clock::now();
            rig->process_block_stereo(in_blk, out_l, out_r, BLOCK, 48000.0f);
            const auto t1 = std::chrono::steady_clock::now();
            const double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            const double elapsed_ms = elapsed_us * 1e-3;
            max_dsp_ms = std::max(max_dsp_ms, elapsed_ms);
            ++total_blocks;
            if (elapsed_us > block_budget_us) ++xrun_blocks;

            const float inst_cpu = static_cast<float>(100.0 * elapsed_us / block_budget_us);
            smooth_cpu = 0.94f * smooth_cpu + 0.06f * inst_cpu;
            rig->telemetry.cpu_load_pct.store(smooth_cpu, std::memory_order_relaxed);

            if (total_blocks % 375 == 0) { // every ~2.0 sec
                std::printf("[audio] DSP=%.2f ms/%.2f ms (avg %.1f%% CPU, peak %.2f ms) | overruns=%llu/%llu\n",
                            smooth_cpu * 0.01 * block_budget_us * 1e-3, block_budget_us * 1e-3,
                            smooth_cpu, max_dsp_ms,
                            static_cast<unsigned long long>(xrun_blocks),
                            static_cast<unsigned long long>(total_blocks));
                std::fflush(stdout);
                max_dsp_ms = 0.0;
            }

            for (int i = 0; i < BLOCK; ++i) {
                out_stereo[i * 2 + 0] = out_l[i];
                out_stereo[i * 2 + 1] = out_r[i];
            }
            if (audio_ok) {
                pa_out.write(out_stereo, BLOCK * 2);
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(5333));
            }
        }
    });

    // Open exact 800x480 X11 window backed by our raw uint32_t framebuffer
    pin_current_thread_core(3);
    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) {
        std::fprintf(stderr, "ERROR: Cannot open X11 display (is DISPLAY set?).\n");
        running.store(false);
        audio_thread.join();
        morph_thread.join();
        return 1;
    }

    const int screen = DefaultScreen(dpy);
    Visual* vis = DefaultVisual(dpy, screen);
    const int depth = DefaultDepth(dpy, screen);

    Window win = XCreateSimpleWindow(dpy, RootWindow(dpy, screen), 100, 100,
                                     nam3::gfx::FB_W, nam3::gfx::FB_H, 0,
                                     BlackPixel(dpy, screen), BlackPixel(dpy, screen));
    XStoreName(dpy, win, "NAM3 Bare-Metal RPi4 Simulator (800x480 5\" Kaoss Pad)");

    // Lock window size to exact 800x480 5" touchscreen resolution
    XSizeHints* sh = XAllocSizeHints();
    sh->flags = PMinSize | PMaxSize;
    sh->min_width = sh->max_width = nam3::gfx::FB_W;
    sh->min_height = sh->max_height = nam3::gfx::FB_H;
    XSetWMNormalHints(dpy, win, sh);
    XFree(sh);

    Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);
    XSelectInput(dpy, win, ExposureMask | KeyPressMask | ButtonPressMask | ButtonReleaseMask | Button1MotionMask);
    XMapWindow(dpy, win);

    GC gc = XCreateGC(dpy, win, 0, nullptr);
    auto fb_mem = std::make_unique<uint32_t[]>(nam3::gfx::FB_W * nam3::gfx::FB_H);
    nam3::gfx::Framebuffer fb{fb_mem.get(), nam3::gfx::FB_W, nam3::gfx::FB_H};

    XImage* ximg = XCreateImage(dpy, vis, static_cast<unsigned int>(depth), ZPixmap, 0,
                                reinterpret_cast<char*>(fb_mem.get()),
                                nam3::gfx::FB_W, nam3::gfx::FB_H, 32, 0);

    const bool is_ssh_x11 = (std::getenv("SSH_CONNECTION") != nullptr);
    bool mouse_down = false;
    while (running.load(std::memory_order_relaxed)) {
        bool has_motion = false;
        int last_mx = 0, last_my = 0;
        while (XPending(dpy) > 0) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            if (ev.type == ClientMessage && static_cast<Atom>(ev.xclient.data.l[0]) == wm_delete) {
                running.store(false);
            } else if (ev.type == KeyPress) {
                KeySym ks = XLookupKeysym(&ev.xkey, 0);
                if (ks == XK_Escape || ks == XK_q || ks == XK_Q) {
                    running.store(false);
                } else if (ks == XK_space) {
                    ui.audio_paused = !ui.audio_paused;
                } else if (ks == XK_d || ks == XK_D) {
                    ui.cycle_di_loop(1);
                } else if (ks == XK_c || ks == XK_C) {
                    if (rig->num_cabs() > 0) {
                        for (int s = 0; s < nam3::NUM_SLOTS; ++s) {
                            if (rig->slots[s].type.load() == nam3::SLOT_CAB) {
                                int m = rig->slots[s].mode.load();
                                int idx = ((m & 0xFF) + 1) % rig->num_cabs();
                                rig->slots[s].mode.store((m & 0xFF00) | (idx & 0xFF));
                            }
                        }
                    }
                } else if (ks >= XK_1 && ks <= XK_4) {
                    const int tab_x = 80 + static_cast<int>(ks - XK_1) * 86 + 30;
                    ui.handle_touch({nam3::ui::TouchEvent::DOWN, tab_x, 20});
                    ui.handle_touch({nam3::ui::TouchEvent::UP, tab_x, 20});
                }
            } else if (ev.type == ButtonPress && ev.xbutton.button == Button1) {
                mouse_down = true;
                has_motion = false;
                ui.handle_touch({nam3::ui::TouchEvent::DOWN, ev.xbutton.x, ev.xbutton.y});
            } else if (ev.type == MotionNotify && mouse_down) {
                // Coalesce queued mouse/touch drag events -> latest-wins per frame!
                has_motion = true;
                last_mx = ev.xmotion.x;
                last_my = ev.xmotion.y;
            } else if (ev.type == ButtonRelease && ev.xbutton.button == Button1) {
                if (has_motion) {
                    ui.handle_touch({nam3::ui::TouchEvent::MOVE, last_mx, last_my});
                    has_motion = false;
                }
                mouse_down = false;
                ui.handle_touch({nam3::ui::TouchEvent::UP, ev.xbutton.x, ev.xbutton.y});
            }
        }
        if (has_motion && mouse_down) {
            ui.handle_touch({nam3::ui::TouchEvent::MOVE, last_mx, last_my});
        }

        paused.store(ui.audio_paused, std::memory_order_relaxed);
        live_in.store(ui.use_live_input, std::memory_order_relaxed);
        if (ui.active_di_idx != active_di.load(std::memory_order_relaxed)) {
            const int next_di = std::clamp(ui.active_di_idx, 0, static_cast<int>(di_bank.size()) - 1);
            active_di.store(next_di, std::memory_order_relaxed);
            char title_buf[160];
            std::snprintf(title_buf, sizeof(title_buf), "NAM3 Simulator | DI [%d/%zu]: %s",
                          next_di + 1, di_bank.size(), di_bank[static_cast<size_t>(next_di)].name.c_str());
            XStoreName(dpy, win, title_buf);
            std::printf("[DI] Switched [%d/%zu]: %s\n",
                        next_di + 1, di_bank.size(), di_bank[static_cast<size_t>(next_di)].name.c_str());
            std::fflush(stdout);
        }

        ui.render(fb);
        XPutImage(dpy, win, gc, ximg, 0, 0, 0, 0, nam3::gfx::FB_W, nam3::gfx::FB_H);
        XFlush(dpy);

        // Local DSI/HDMI: 60 fps dragging / 25 fps idle. Remote SSH X11: 20 fps dragging / 10 fps idle (avoids Wi-Fi queue lag!)
        const int sleep_ms = is_ssh_x11 ? (mouse_down ? 50 : 100) : (mouse_down ? 16 : 40);
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }

    // Prevent XDestroyImage from freeing our unique_ptr buffer
    ximg->data = nullptr;
    XDestroyImage(ximg);
    XFreeGC(dpy, gc);
    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);

    audio_thread.join();
    morph_thread.join();
    return 0;
}
