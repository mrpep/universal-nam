// NAM3 Remote Touchscreen + Live WebAudio Server (800x480 Dirty-Tile RGB565 + 48kHz PCM WebSocket).
// Turns any phone or laptop browser into the exact 5" capacitive touchscreen for Raspberry Pi 4!
//
// Architecture (mirrors bare-metal RPi4 3-core split):
//   - Core 1: Hard real-time audio DSP (`PedalboardEngine`, 256-sample blocks, lock-free audio ring)
//   - Core 2: Async `FiLMProjector` morphing (latest-wins seqlock) + 1 Hz SoC temperature monitor
//   - Core 3: 800x480 `KaossUI` render + 32x32 dirty-tile RGB565 diff + HTTP/WebSocket server
//
// Usage:
//   ./nam3_web [model.nam3] [di_loop.wav] [port=8080]

#include "../dsp/model_format.hpp"
#include "../dsp/pedalboard.hpp"
#include "../ui/fb_gfx.hpp"
#include "../ui/kaoss_ui.hpp"
#include "midi_alsa_raw.hpp"
#include "wav_reader.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

static std::atomic<bool> g_running{true};
static void on_sigint(int) { g_running.store(false, std::memory_order_relaxed); }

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
            if (ok && milli > 1000 && milli < 130000) return static_cast<float>(milli) * 0.001f;
        }
    }
    return -1.0f;
}

// Compact RFC 3174 SHA-1 + Base64 for RFC 6455 WebSocket handshake (zero external libs!)
static inline uint32_t rol32(uint32_t v, int bits) { return (v << bits) | (v >> (32 - bits)); }

static void sha1_digest(const uint8_t* data, size_t len, uint8_t out[20]) {
    uint32_t h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu, h3 = 0x10325476u, h4 = 0xC3D2E1F0u;
    std::vector<uint8_t> msg(data, data + len);
    msg.push_back(0x80u);
    while ((msg.size() % 64) != 56) msg.push_back(0x00u);
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));

    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(msg[off + i * 4 + 0]) << 24) |
                   (uint32_t(msg[off + i * 4 + 1]) << 16) |
                   (uint32_t(msg[off + i * 4 + 2]) << 8)  |
                   (uint32_t(msg[off + i * 4 + 3]));
        }
        for (int i = 16; i < 80; ++i) w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20)      { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d;            k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
            else             { f = b ^ c ^ d;            k = 0xCA62C1D6u; }
            uint32_t t = rol32(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rol32(b, 30); b = a; a = t;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    const uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((hs[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8)  & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFFu);
    }
}

static std::string base64_encode(const uint8_t* in, size_t len) {
    static const char* kB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = uint32_t(in[i]) << 16;
        if (i + 1 < len) v |= uint32_t(in[i + 1]) << 8;
        if (i + 2 < len) v |= uint32_t(in[i + 2]);
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? kB64[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? kB64[v & 63] : '=');
    }
    return out;
}

static bool send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{fd, POLLOUT, 0};
            if (::poll(&pfd, 1, 500) <= 0) return false;
        } else {
            return false;
        }
    }
    return true;
}

static bool ws_send_binary(int fd, const uint8_t* payload, size_t len) {
    uint8_t hdr[10];
    size_t hlen = 0;
    hdr[0] = 0x82u; // FIN + binary opcode
    if (len < 126) {
        hdr[1] = static_cast<uint8_t>(len);
        hlen = 2;
    } else if (len < 65536) {
        hdr[1] = 126u;
        hdr[2] = static_cast<uint8_t>((len >> 8) & 0xFFu);
        hdr[3] = static_cast<uint8_t>(len & 0xFFu);
        hlen = 4;
    } else {
        hdr[1] = 127u;
        for (int i = 0; i < 8; ++i) hdr[2 + i] = static_cast<uint8_t>((uint64_t(len) >> ((7 - i) * 8)) & 0xFFu);
        hlen = 10;
    }
    return send_all(fd, hdr, hlen) && send_all(fd, payload, len);
}

// Lock-free SPSC Stereo Interleaved PCM audio ring (Core 1 -> WebSocket sender)
struct AudioRing {
    static constexpr uint32_t CAP = 65536; // 32,768 stereo frames (~0.68s @ 48kHz, power of 2)
    static constexpr uint32_t MASK = CAP - 1;
    int16_t buf[CAP] = {};
    std::atomic<uint32_t> wp{0};
    std::atomic<uint32_t> rp{0};

    void push_stereo(const float* l, const float* r, int n) noexcept {
        uint32_t w = wp.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) {
            const float sl = std::clamp(l[i], -1.0f, 1.0f);
            const float sr = std::clamp(r[i], -1.0f, 1.0f);
            buf[(w + static_cast<uint32_t>(i * 2 + 0)) & MASK] = static_cast<int16_t>(std::lrintf(sl * 32767.0f));
            buf[(w + static_cast<uint32_t>(i * 2 + 1)) & MASK] = static_cast<int16_t>(std::lrintf(sr * 32767.0f));
        }
        wp.store(w + static_cast<uint32_t>(n * 2), std::memory_order_release);
    }

    uint32_t pop(int16_t* dst, uint32_t max_n) noexcept {
        const uint32_t w = wp.load(std::memory_order_acquire);
        uint32_t r = rp.load(std::memory_order_relaxed);
        uint32_t avail = w - r;
        if (avail > CAP) { // overrun -> skip to freshest 2048 stereo frames (4096 int16)
            r = w - 4096u;
            avail = 4096u;
        }
        uint32_t n = std::min(avail, max_n) & ~1u; // always even (L+R pairs)
        for (uint32_t i = 0; i < n; ++i) dst[i] = buf[(r + i) & MASK];
        rp.store(r + n, std::memory_order_release);
        return n;
    }

    void clear() noexcept {
        rp.store(wp.load(std::memory_order_acquire), std::memory_order_release);
    }
};

static inline uint16_t argb_to_rgb565(uint32_t px) noexcept {
    const uint32_t r = (px >> 16) & 0xFFu;
    const uint32_t g = (px >> 8)  & 0xFFu;
    const uint32_t b = px & 0xFFu;
    return static_cast<uint16_t>(((r & 0xF8u) << 8) | ((g & 0xFCu) << 3) | (b >> 3));
}

// Mobile-friendly HTML5 5" Capacitive Touchscreen + WebAudio Receiver (self-contained!)
static const char* kIndexHtml = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover">
<title>NAM3 RPi4 Live Touchscreen</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; -webkit-user-select: none; user-select: none; }
  html, body {
    width: 100%; height: 100%; background: #0a0c10; color: #e2e8f0;
    font-family: system-ui, -apple-system, sans-serif; overflow: hidden;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
  }
  #bar {
    width: 100%; max-width: 960px; display: flex; align-items: center; justify-content: space-between;
    padding: 6px 10px; font-size: 13px; background: #11151d; border-bottom: 1px solid #263042;
    gap: 8px; flex-wrap: wrap;
  }
  .btn {
    background: #1e293b; color: #f8fafc; border: 1px solid #38bdf8; border-radius: 6px;
    padding: 6px 12px; font-size: 13px; font-weight: 600; cursor: pointer;
  }
  .btn.on { background: #065f46; border-color: #34d399; }
  #status { color: #94a3b8; font-family: monospace; font-size: 12px; }
  #stage {
    flex: 1; width: 100%; display: flex; align-items: center; justify-content: center;
    padding: 4px; overflow: hidden;
  }
  canvas {
    width: min(100vw - 8px, calc((100vh - 52px) * 800 / 480));
    height: auto; aspect-ratio: 800 / 480;
    border: 1px solid #334155; border-radius: 6px; background: #000;
    touch-action: none; image-rendering: pixelated; cursor: crosshair;
  }
</style>
</head>
<body>
<div id="bar">
  <div style="display:flex;gap:8px;align-items:center">
    <button id="audioBtn" class="btn">Enable Audio</button>
    <button id="fsBtn" class="btn">Fullscreen</button>
    <button id="diBtn" class="btn">Next DI</button>
    <label class="btn" style="border-color:#f472b6;color:#f472b6">Drop WAV<input id="wavUp" type="file" accept=".wav,audio/wav" style="display:none"></label>
  </div>
  <span id="status">Connecting...</span>
</div>
<div id="stage">
  <canvas id="cv" width="800" height="480"></canvas>
</div>
<script>
const W = 800, H = 480, TILE = 32;
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d', { alpha: false });
const imgData = ctx.createImageData(W, H);
const rgba32 = new Uint32Array(imgData.data.buffer);
const statusEl = document.getElementById('status');
const audioBtn = document.getElementById('audioBtn');

// Precompute RGB565 -> ABGR32 lookup table (little-endian Canvas ImageData)
const lut565 = new Uint32Array(65536);
for (let c = 0; c < 65536; c++) {
  const r = ((c >> 11) & 31) * 255 / 31 | 0;
  const g = ((c >> 5)  & 63) * 255 / 63 | 0;
  const b = (c & 31) * 255 / 31 | 0;
  lut565[c] = (0xFF << 24) | (b << 16) | (g << 8) | r;
}

// Smooth jitter-buffered WebAudio player (zero crackles over Wi-Fi!)
let actx = null, audioOn = false, nextPlayTime = 0;
function enableAudio() {
  if (!actx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    actx = new AC({ sampleRate: 48000, latencyHint: 'interactive' });
  }
  if (actx.state === 'suspended') actx.resume();
  audioOn = !audioOn;
  nextPlayTime = 0;
  audioBtn.textContent = audioOn ? 'Audio: ON' : 'Enable Audio';
  audioBtn.classList.toggle('on', audioOn);
  if (ws && ws.readyState === 1) ws.send(audioOn ? 'A 1' : 'A 0');
}
audioBtn.addEventListener('click', enableAudio);
document.getElementById('fsBtn').addEventListener('click', () => {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
  else document.exitFullscreen?.();
});
document.getElementById('diBtn').addEventListener('click', () => {
  if (ws && ws.readyState === 1) ws.send('K d');
});
document.getElementById('wavUp').addEventListener('change', async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  statusEl.textContent = 'Uploading ' + f.name + '...';
  try {
    const res = await fetch('/upload?name=' + encodeURIComponent(f.name), { method: 'POST', body: f });
    statusEl.textContent = res.ok ? ('Uploaded ' + f.name + ' -> captures/') : 'Upload failed';
  } catch (err) { statusEl.textContent = 'Upload error'; }
  e.target.value = '';
});

function schedulePcm16(int16Arr) {
  if (!audioOn || !actx || actx.state !== 'running') return;
  const frames = int16Arr.length >> 1;
  if (frames <= 0) return;
  const abuf = actx.createBuffer(2, frames, 48000);
  const chL = abuf.getChannelData(0);
  const chR = abuf.getChannelData(1);
  for (let i = 0; i < frames; i++) {
    chL[i] = int16Arr[i * 2] * (1.0 / 32768.0);
    chR[i] = int16Arr[i * 2 + 1] * (1.0 / 32768.0);
  }
  const src = actx.createBufferSource();
  src.buffer = abuf;
  src.connect(actx.destination);
  const now = actx.currentTime;
  // Target 90ms Wi-Fi jitter cushion; resync cleanly if underrun or >240ms behind
  if (nextPlayTime < now + 0.015 || nextPlayTime > now + 0.24) {
    nextPlayTime = now + 0.090;
  }
  src.start(nextPlayTime);
  nextPlayTime += frames / 48000.0;
}

let ws = null, frames = 0, bytesRx = 0, lastStat = performance.now();
function connect() {
  const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
  ws = new WebSocket(proto + location.host + '/ws');
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    statusEl.textContent = 'Live RPi4 Connected';
    if (audioOn) ws.send('A 1');
  };
  ws.onclose = () => {
    statusEl.textContent = 'Reconnecting...';
    setTimeout(connect, 1000);
  };
  ws.onmessage = (ev) => {
    const ab = ev.data;
    if (!(ab instanceof ArrayBuffer) || ab.byteLength < 4) return;
    bytesRx += ab.byteLength;
    const u8 = new Uint8Array(ab);
    const kind = u8[0];
    if (kind === 1) {
      // Dirty 32x32 RGB565 tile update
      const dv = new DataView(ab);
      const count = dv.getUint16(2, true);
      let off = 4;
      for (let t = 0; t < count; t++) {
        const tx = u8[off], ty = u8[off + 1];
        off += 2;
        const x0 = tx * TILE, y0 = ty * TILE;
        const tw = Math.min(TILE, W - x0), th = Math.min(TILE, H - y0);
        const px = new Uint16Array(ab, off, tw * th);
        off += tw * th * 2;
        let p = 0;
        for (let dy = 0; dy < th; dy++) {
          let dst = (y0 + dy) * W + x0;
          for (let dx = 0; dx < tw; dx++) rgba32[dst++] = lut565[px[p++]];
        }
      }
      ctx.putImageData(imgData, 0, 0);
      frames++;
      const now = performance.now();
      if (now - lastStat >= 1000) {
        const kbps = (bytesRx / 1024 / ((now - lastStat) / 1000)).toFixed(0);
        statusEl.textContent = `RPi4 Live | ${frames} fps | ${kbps} KB/s`;
        frames = 0; bytesRx = 0; lastStat = now;
      }
    } else if (kind === 2) {
      // 48kHz mono int16 PCM audio packet
      const pcm = new Int16Array(ab, 4);
      schedulePcm16(pcm);
    }
  };
}
connect();

// Pointer Events (unified finger touch + mouse drag with exact 800x480 mapping!)
let dragging = false, lastMoveSent = 0;
function toFbCoords(ev) {
  const r = cv.getBoundingClientRect();
  const x = Math.max(0, Math.min(W - 1, Math.round((ev.clientX - r.left) * W / r.width)));
  const y = Math.max(0, Math.min(H - 1, Math.round((ev.clientY - r.top) * H / r.height)));
  return [x, y];
}
cv.addEventListener('pointerdown', (ev) => {
  ev.preventDefault();
  cv.setPointerCapture(ev.pointerId);
  dragging = true;
  const [x, y] = toFbCoords(ev);
  if (ws && ws.readyState === 1) ws.send(`D ${x} ${y}`);
});
cv.addEventListener('pointermove', (ev) => {
  if (!dragging) return;
  ev.preventDefault();
  const now = performance.now();
  if (now - lastMoveSent < 28) return; // ~35 Hz smooth drag cap
  lastMoveSent = now;
  const [x, y] = toFbCoords(ev);
  if (ws && ws.readyState === 1) ws.send(`M ${x} ${y}`);
});
function endDrag(ev) {
  if (!dragging) return;
  dragging = false;
  const [x, y] = toFbCoords(ev);
  if (ws && ws.readyState === 1) ws.send(`U ${x} ${y}`);
}
cv.addEventListener('pointerup', endDrag);
cv.addEventListener('pointercancel', endDrag);

window.addEventListener('keydown', (ev) => {
  if (!ws || ws.readyState !== 1) return;
  if (ev.key === ' ') { ev.preventDefault(); ws.send('K space'); }
  else if ('1234dcDC'.includes(ev.key)) ws.send('K ' + ev.key.toLowerCase());
});
</script>
</body>
</html>
)HTML";

} // namespace

int main(int argc, char** argv) {
    ::signal(SIGINT, on_sigint);
    ::signal(SIGTERM, on_sigint);
    ::signal(SIGPIPE, SIG_IGN);

    const char* model_path = (argc > 1) ? argv[1] : "data_local/model.nam3";
    const char* di_path    = (argc > 2) ? argv[2] : "data_local/di_loops/01_power_chords.wav";
    const int   port       = (argc > 3) ? std::atoi(argv[3]) : 8080;

    nam3::ModelBundle bundle;
    if (!nam3::load_nam3_file(model_path, bundle)) {
        std::fprintf(stderr, "ERROR: Cannot load %s\n", model_path);
        return 1;
    }

    struct DiLoopEntry { std::string name; std::vector<float> audio; };
    std::vector<DiLoopEntry> di_bank;
    auto try_add_di = [&](const std::string& p) {
        std::vector<float> buf;
        uint32_t sr_tmp = 48000;
        if (nam3::load_wav_mono(p.c_str(), buf, sr_tmp) && !buf.empty()) {
            di_bank.push_back({std::filesystem::path(p).filename().string(), std::move(buf)});
        }
    };
    try_add_di(di_path);
    const std::filesystem::path loops_dir("data_local/di_loops");
    if (std::filesystem::exists(loops_dir) && std::filesystem::is_directory(loops_dir)) {
        std::vector<std::string> found;
        for (const auto& e : std::filesystem::directory_iterator(loops_dir)) {
            if (e.is_regular_file() && e.path().extension() == ".wav") {
                const std::string p_str = e.path().string();
                if (std::filesystem::path(p_str).filename() != std::filesystem::path(di_path).filename()) {
                    found.push_back(p_str);
                }
            }
        }
        std::sort(found.begin(), found.end());
        for (const auto& p : found) try_add_di(p);
    }
    if (di_bank.empty()) {
        std::vector<float> fb_audio(48000 * 4);
        for (size_t i = 0; i < fb_audio.size(); ++i) {
            const float t = static_cast<float>(i) / 48000.0f;
            fb_audio[i] = 0.14f * std::exp(-1.5f * std::fmod(t, 1.0f)) * std::sin(6.28318f * 110.0f * t);
        }
        di_bank.push_back({"fallback", std::move(fb_audio)});
    }

    auto rig = std::make_unique<nam3::PedalboardEngine>();
    rig->init(bundle);

    auto ui = std::make_unique<nam3::ui::KaossUI>();
    ui->init(bundle, *rig);
    {
        std::vector<std::string> disp_names;
        for (const auto& e : di_bank) {
            std::string s = e.name;
            if (s.size() > 4 && s.substr(s.size() - 4) == ".wav") s.resize(s.size() - 4);
            if (s.size() > 3 && s[0] >= '0' && s[0] <= '9' && s[1] >= '0' && s[1] <= '9' && s[2] == '_') s = s.substr(3);
            for (char& ch : s) {
                if (ch == '_') ch = ' ';
                else if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
            }
            disp_names.push_back(std::move(s));
        }
        ui->set_di_names(std::move(disp_names));
    }

    std::atomic<int> active_di{0};
    std::atomic<bool> paused{false};
    auto audio_ring = std::make_unique<AudioRing>();

    // Core 2: Lock-free async FiLMProjector morphing + 1 Hz SoC temperature monitor
    rig->set_async_morph_enabled(true);
    rig->telemetry.cpu_temp_c.store(read_soc_temp_c(), std::memory_order_relaxed);
    std::thread morph_thread([&]() {
        pin_current_thread_core(2);
        auto last_temp = std::chrono::steady_clock::now();
        while (g_running.load(std::memory_order_relaxed)) {
            const bool did_morph = rig->service_pending_morph();
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_temp).count() >= 1000) {
                rig->telemetry.cpu_temp_c.store(read_soc_temp_c(), std::memory_order_relaxed);
                last_temp = now;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(did_morph ? 25 : 8));
        }
    });

    // Auto-connect USB-MIDI controllers (e.g. Livtra Nexfoot) via Linux RawMIDI
    nam3::RawMidiInputThread midi_in;
    midi_in.start(rig->midi_queue);

    // Core 1: Hard Real-Time 48kHz Audio DSP thread (strictly paced wall-clock cadence!)
    std::thread audio_thread([&]() {
        pin_current_thread_core(1);
        constexpr int BLOCK = 256;
        constexpr double BLOCK_US = (1e6 * BLOCK) / 48000.0; // 5333.33 us
        float in_blk[BLOCK], out_l[BLOCK], out_r[BLOCK];
        size_t di_pos = 0;
        int last_di_idx = 0;
        float smooth_cpu = 0.0f;
        uint64_t total_blocks = 0, xrun_blocks = 0;
        double max_dsp_ms = 0.0;

        auto next_wake = std::chrono::steady_clock::now();
        while (g_running.load(std::memory_order_relaxed)) {
            if (paused.load(std::memory_order_relaxed)) {
                std::memset(out_l, 0, sizeof(out_l));
                std::memset(out_r, 0, sizeof(out_r));
                audio_ring->push_stereo(out_l, out_r, BLOCK);
            } else {
                const int di_idx = std::clamp(active_di.load(std::memory_order_relaxed), 0, static_cast<int>(di_bank.size()) - 1);
                if (di_idx != last_di_idx) { di_pos = 0; last_di_idx = di_idx; }
                const auto& cur_di = di_bank[static_cast<size_t>(di_idx)].audio;
                for (int i = 0; i < BLOCK; ++i) {
                    in_blk[i] = cur_di[di_pos++];
                    if (di_pos >= cur_di.size()) di_pos = 0;
                }
                ui->clone_capture.feed_audio_rt(in_blk, BLOCK);
                const auto t0 = std::chrono::steady_clock::now();
                rig->process_block_stereo(in_blk, out_l, out_r, BLOCK, 48000.0f);
                const auto t1 = std::chrono::steady_clock::now();
                audio_ring->push_stereo(out_l, out_r, BLOCK);

                const double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                max_dsp_ms = std::max(max_dsp_ms, elapsed_us * 1e-3);
                ++total_blocks;
                if (elapsed_us > BLOCK_US) ++xrun_blocks;
                smooth_cpu = 0.94f * smooth_cpu + 0.06f * static_cast<float>(100.0 * elapsed_us / BLOCK_US);
                rig->telemetry.cpu_load_pct.store(smooth_cpu, std::memory_order_relaxed);
                if (total_blocks % 375 == 0) {
                    std::printf("[audio] DSP=%.2f ms/5.33 ms (avg %.1f%% CPU, peak %.2f ms, temp %.1fC) | overruns=%llu/%llu\n",
                                smooth_cpu * 0.01 * BLOCK_US * 1e-3, smooth_cpu, max_dsp_ms,
                                rig->telemetry.cpu_temp_c.load(std::memory_order_relaxed),
                                static_cast<unsigned long long>(xrun_blocks),
                                static_cast<unsigned long long>(total_blocks));
                    std::fflush(stdout);
                    max_dsp_ms = 0.0;
                }
            }
            next_wake += std::chrono::microseconds(5333);
            const auto now = std::chrono::steady_clock::now();
            if (next_wake > now) std::this_thread::sleep_until(next_wake);
            else if (now - next_wake > std::chrono::milliseconds(40)) next_wake = now;
        }
    });

    // Core 3: HTTP + WebSocket Dirty-Tile Framebuffer + WebAudio Server
    pin_current_thread_core(3);
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 4) != 0) {
        std::perror("bind/listen");
        g_running.store(false);
        audio_thread.join();
        morph_thread.join();
        return 1;
    }

    std::printf("NAM3 Remote Touchscreen LIVE -> http://0.0.0.0:%d/ (%zu presets, %zu cabs, %zu DI loops)\n",
                port, bundle.presets.size(), bundle.cabs.size(), di_bank.size());
    std::fflush(stdout);

    auto fb_mem = std::make_unique<uint32_t[]>(nam3::gfx::FB_W * nam3::gfx::FB_H);
    nam3::gfx::Framebuffer fb{fb_mem.get(), nam3::gfx::FB_W, nam3::gfx::FB_H};
    std::vector<uint16_t> cur565(nam3::gfx::FB_W * nam3::gfx::FB_H, 0);
    std::vector<uint16_t> prev565(nam3::gfx::FB_W * nam3::gfx::FB_H, 0xFFFFu);
    std::vector<uint8_t> tile_pkt;
    tile_pkt.reserve(128 * 1024);

    constexpr int TILE = 32;
    constexpr int TILES_X = (nam3::gfx::FB_W + TILE - 1) / TILE; // 25
    constexpr int TILES_Y = (nam3::gfx::FB_H + TILE - 1) / TILE; // 15

    int ws_fd = -1;
    bool ws_audio_on = false;
    bool force_full_frame = true;
    std::vector<uint8_t> rx_buf;

    auto close_ws = [&]() {
        if (ws_fd >= 0) { ::close(ws_fd); ws_fd = -1; }
        ws_audio_on = false;
        rx_buf.clear();
    };

    auto handle_ws_cmd = [&](const std::string& msg) {
        if (msg.empty()) return;
        char cmd = msg[0];
        if (cmd == 'D' || cmd == 'M' || cmd == 'U') {
            int x = 0, y = 0;
            if (std::sscanf(msg.c_str() + 1, "%d %d", &x, &y) == 2) {
                const auto et = (cmd == 'D') ? nam3::ui::TouchEvent::DOWN
                              : (cmd == 'M') ? nam3::ui::TouchEvent::MOVE
                                             : nam3::ui::TouchEvent::UP;
                ui->handle_touch({et, x, y});
            }
        } else if (cmd == 'A') {
            int en = 0;
            if (std::sscanf(msg.c_str() + 1, "%d", &en) == 1) {
                ws_audio_on = (en != 0);
                if (ws_audio_on) audio_ring->clear();
            }
        } else if (cmd == 'K') {
            std::string k = msg.size() > 2 ? msg.substr(2) : "";
            if (k == "space") ui->audio_paused = !ui->audio_paused;
            else if (k == "d") ui->cycle_di_loop(1);
            else if (k == "c" && rig->num_cabs() > 0) {
                for (int s = 0; s < nam3::NUM_SLOTS; ++s) {
                    if (rig->slots[s].type.load() == nam3::SLOT_CAB) {
                        int m = rig->slots[s].mode.load();
                        int idx = ((m & 0xFF) + 1) % rig->num_cabs();
                        rig->slots[s].mode.store((m & 0xFF00) | (idx & 0xFF));
                    }
                }
            } else if (k.size() == 1 && k[0] >= '1' && k[0] <= '4') {
                const int tab_x = 80 + static_cast<int>(k[0] - '1') * 86 + 30;
                ui->handle_touch({nam3::ui::TouchEvent::DOWN, tab_x, 20});
                ui->handle_touch({nam3::ui::TouchEvent::UP, tab_x, 20});
            }
        }
    };

    auto last_vid = std::chrono::steady_clock::now();
    std::vector<uint8_t> audio_pkt(4 + 4096 * 2);

    while (g_running.load(std::memory_order_relaxed)) {
        pollfd pfds[2];
        int nfds = 1;
        pfds[0] = {srv, POLLIN, 0};
        if (ws_fd >= 0) { pfds[1] = {ws_fd, POLLIN, 0}; nfds = 2; }
        ::poll(pfds, static_cast<nfds_t>(nfds), 12);

        // Accept HTTP page request or WebSocket upgrade
        if (pfds[0].revents & POLLIN) {
            int cfd = ::accept(srv, nullptr, nullptr);
            if (cfd >= 0) {
                timeval tv{1, 0};
                setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                char req[4096];
                ssize_t n = ::recv(cfd, req, sizeof(req) - 1, 0);
                if (n > 0) {
                    req[n] = '\0';
                    std::string sreq(req, static_cast<size_t>(n));
                    if (sreq.find("Upgrade: websocket") != std::string::npos ||
                        sreq.find("Upgrade: WebSocket") != std::string::npos) {
                        size_t kp = sreq.find("Sec-WebSocket-Key:");
                        if (kp == std::string::npos) kp = sreq.find("sec-websocket-key:");
                        if (kp != std::string::npos) {
                            kp += 18;
                            while (kp < sreq.size() && (sreq[kp] == ' ' || sreq[kp] == '\t')) ++kp;
                            size_t ke = sreq.find("\r\n", kp);
                            std::string key = sreq.substr(kp, ke - kp);
                            std::string combo = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
                            uint8_t sha[20];
                            sha1_digest(reinterpret_cast<const uint8_t*>(combo.data()), combo.size(), sha);
                            std::string acc = base64_encode(sha, 20);
                            std::string resp =
                                "HTTP/1.1 101 Switching Protocols\r\n"
                                "Upgrade: websocket\r\n"
                                "Connection: Upgrade\r\n"
                                "Sec-WebSocket-Accept: " + acc + "\r\n\r\n";
                            if (send_all(cfd, resp.data(), resp.size())) {
                                close_ws();
                                ws_fd = cfd;
                                int nodelay = 1;
                                setsockopt(ws_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
                                fcntl(ws_fd, F_SETFL, fcntl(ws_fd, F_GETFL, 0) | O_NONBLOCK);
                                force_full_frame = true;
                                audio_ring->clear();
                                std::printf("[web] Client connected!\n");
                                std::fflush(stdout);
                                cfd = -1;
                            }
                        }
                    } else if (sreq.rfind("POST /upload", 0) == 0) {
                        // Save uploaded WAV stem straight into data_local/captures/ for 1-tap cloning!
                        std::string fname = "uploaded_stem.wav";
                        size_t np = sreq.find("name=");
                        if (np != std::string::npos) {
                            np += 5;
                            size_t ne = sreq.find_first_of(" &\r\n", np);
                            std::string raw_n = sreq.substr(np, ne == std::string::npos ? std::string::npos : ne - np);
                            std::string clean;
                            for (size_t i = 0; i < raw_n.size() && clean.size() < 44; ++i) {
                                char c = raw_n[i];
                                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.') {
                                    clean.push_back(c);
                                } else if (c == '%' && i + 2 < raw_n.size()) {
                                    clean.push_back('_');
                                    i += 2;
                                }
                            }
                            if (!clean.empty()) fname = clean;
                        }
                        if (fname.size() < 4 || (fname.substr(fname.size() - 4) != ".wav" && fname.substr(fname.size() - 4) != ".WAV")) {
                            fname += ".wav";
                        }
                        size_t cl_pos = sreq.find("Content-Length:");
                        if (cl_pos == std::string::npos) cl_pos = sreq.find("content-length:");
                        size_t body_off = sreq.find("\r\n\r\n");
                        size_t content_len = 0;
                        if (cl_pos != std::string::npos) {
                            content_len = static_cast<size_t>(std::strtoull(sreq.c_str() + cl_pos + 15, nullptr, 10));
                        }
                        if (body_off != std::string::npos && content_len > 44 && content_len <= 32u * 1024u * 1024u) {
                            std::vector<uint8_t> body;
                            body.reserve(content_len);
                            const size_t have = sreq.size() - (body_off + 4);
                            body.insert(body.end(), reinterpret_cast<const uint8_t*>(sreq.data() + body_off + 4),
                                        reinterpret_cast<const uint8_t*>(sreq.data() + body_off + 4 + std::min(have, content_len)));
                            uint8_t buf[8192];
                            while (body.size() < content_len) {
                                ssize_t r = ::recv(cfd, buf, std::min(sizeof(buf), content_len - body.size()), 0);
                                if (r <= 0) break;
                                body.insert(body.end(), buf, buf + r);
                            }
                            ::mkdir("data_local/captures", 0755);
                            std::string out_p = "data_local/captures/" + fname;
                            if (FILE* wf = std::fopen(out_p.c_str(), "wb")) {
                                std::fwrite(body.data(), 1, body.size(), wf);
                                std::fclose(wf);
                                ui->clone_capture.scan_files();
                                std::printf("[web] Uploaded capture WAV: %s (%zu bytes)\n", out_p.c_str(), body.size());
                                std::fflush(stdout);
                            }
                            const char* ok_r = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK";
                            send_all(cfd, ok_r, std::strlen(ok_r));
                        } else {
                            const char* bad_r = "HTTP/1.1 400 Bad Request\r\nContent-Length: 3\r\nConnection: close\r\n\r\nBAD";
                            send_all(cfd, bad_r, std::strlen(bad_r));
                        }
                    } else {
                        const size_t blen = std::strlen(kIndexHtml);
                        std::string hdr =
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/html; charset=utf-8\r\n"
                            "Cache-Control: no-store\r\n"
                            "Content-Length: " + std::to_string(blen) + "\r\n"
                            "Connection: close\r\n\r\n";
                        send_all(cfd, hdr.data(), hdr.size());
                        send_all(cfd, kIndexHtml, blen);
                    }
                }
                if (cfd >= 0) ::close(cfd);
            }
        }

        // Read & parse incoming WebSocket touch/key frames (coalesce consecutive M moves!)
        if (ws_fd >= 0 && (nfds == 2) && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            uint8_t tmp[4096];
            while (true) {
                ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
                if (n > 0) { rx_buf.insert(rx_buf.end(), tmp, tmp + n); }
                else if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) { close_ws(); break; }
                else break;
            }
            std::string latest_move;
            size_t pos = 0;
            while (ws_fd >= 0 && pos + 2 <= rx_buf.size()) {
                const uint8_t b0 = rx_buf[pos], b1 = rx_buf[pos + 1];
                const uint8_t op = b0 & 0x0Fu;
                const bool masked = (b1 & 0x80u) != 0;
                uint64_t plen = b1 & 0x7Fu;
                size_t hdr_len = 2;
                if (plen == 126) {
                    if (pos + 4 > rx_buf.size()) break;
                    plen = (uint64_t(rx_buf[pos + 2]) << 8) | rx_buf[pos + 3];
                    hdr_len = 4;
                } else if (plen == 127) {
                    if (pos + 10 > rx_buf.size()) break;
                    plen = 0;
                    for (int i = 0; i < 8; ++i) plen = (plen << 8) | rx_buf[pos + 2 + i];
                    hdr_len = 10;
                }
                const size_t mask_len = masked ? 4 : 0;
                if (pos + hdr_len + mask_len + plen > rx_buf.size()) break;
                if (op == 8) { close_ws(); break; } // Close frame
                if (op == 1 || op == 2) {
                    std::string payload(static_cast<size_t>(plen), '\0');
                    const uint8_t* mkey = masked ? &rx_buf[pos + hdr_len] : nullptr;
                    const uint8_t* pdata = &rx_buf[pos + hdr_len + mask_len];
                    for (size_t i = 0; i < plen; ++i) payload[i] = static_cast<char>(masked ? (pdata[i] ^ mkey[i & 3]) : pdata[i]);
                    if (!payload.empty() && payload[0] == 'M') {
                        latest_move = std::move(payload);
                    } else {
                        if (!latest_move.empty()) { handle_ws_cmd(latest_move); latest_move.clear(); }
                        handle_ws_cmd(payload);
                    }
                }
                pos += hdr_len + mask_len + static_cast<size_t>(plen);
            }
            if (!latest_move.empty()) handle_ws_cmd(latest_move);
            if (pos > 0 && ws_fd >= 0) rx_buf.erase(rx_buf.begin(), rx_buf.begin() + static_cast<std::ptrdiff_t>(pos));
        }

        paused.store(ui->audio_paused, std::memory_order_relaxed);
        if (ui->active_di_idx != active_di.load(std::memory_order_relaxed)) {
            active_di.store(std::clamp(ui->active_di_idx, 0, static_cast<int>(di_bank.size()) - 1),
                            std::memory_order_relaxed);
        }

        if (ws_fd >= 0) {
            // 1. Stream queued 48kHz int16 PCM audio packets (~21.3 ms chunks = 1024 samples)
            if (ws_audio_on) {
                int16_t* pcm_dst = reinterpret_cast<int16_t*>(audio_pkt.data() + 4);
                const uint32_t got = audio_ring->pop(pcm_dst, 2048);
                if (got >= 1024) {
                    audio_pkt[0] = 2u; audio_pkt[1] = 0; audio_pkt[2] = 0; audio_pkt[3] = 0;
                    if (!ws_send_binary(ws_fd, audio_pkt.data(), 4 + static_cast<size_t>(got) * 2)) {
                        close_ws();
                    }
                }
            }

            // 2. Render & push ONLY dirty 32x32 RGB565 tiles at ~25 FPS!
            const auto now = std::chrono::steady_clock::now();
            if (ws_fd >= 0 && (force_full_frame || std::chrono::duration_cast<std::chrono::milliseconds>(now - last_vid).count() >= 40)) {
                last_vid = now;
                ui->render(fb);
                for (int i = 0; i < nam3::gfx::FB_W * nam3::gfx::FB_H; ++i) {
                    cur565[static_cast<size_t>(i)] = argb_to_rgb565(fb_mem[i]);
                }

                tile_pkt.resize(4);
                tile_pkt[0] = 1u; tile_pkt[1] = 0u;
                uint16_t dirty_cnt = 0;

                for (int ty = 0; ty < TILES_Y; ++ty) {
                    for (int tx = 0; tx < TILES_X; ++tx) {
                        const int x0 = tx * TILE, y0 = ty * TILE;
                        const int tw = std::min(TILE, nam3::gfx::FB_W - x0);
                        const int th = std::min(TILE, nam3::gfx::FB_H - y0);
                        bool dirty = force_full_frame;
                        if (!dirty) {
                            for (int dy = 0; dy < th && !dirty; ++dy) {
                                const size_t row = static_cast<size_t>((y0 + dy) * nam3::gfx::FB_W + x0);
                                if (std::memcmp(&cur565[row], &prev565[row], static_cast<size_t>(tw) * 2) != 0) dirty = true;
                            }
                        }
                        if (dirty) {
                            ++dirty_cnt;
                            tile_pkt.push_back(static_cast<uint8_t>(tx));
                            tile_pkt.push_back(static_cast<uint8_t>(ty));
                            const size_t base = tile_pkt.size();
                            tile_pkt.resize(base + static_cast<size_t>(tw * th) * 2);
                            uint8_t* dst = &tile_pkt[base];
                            for (int dy = 0; dy < th; ++dy) {
                                const size_t row = static_cast<size_t>((y0 + dy) * nam3::gfx::FB_W + x0);
                                std::memcpy(dst, &cur565[row], static_cast<size_t>(tw) * 2);
                                std::memcpy(&prev565[row], &cur565[row], static_cast<size_t>(tw) * 2);
                                dst += static_cast<size_t>(tw) * 2;
                            }
                        }
                    }
                }
                force_full_frame = false;
                if (dirty_cnt > 0) {
                    tile_pkt[2] = static_cast<uint8_t>(dirty_cnt & 0xFFu);
                    tile_pkt[3] = static_cast<uint8_t>((dirty_cnt >> 8) & 0xFFu);
                    if (!ws_send_binary(ws_fd, tile_pkt.data(), tile_pkt.size())) {
                        close_ws();
                    }
                }
            }
        }
    }

    close_ws();
    ::close(srv);
    audio_thread.join();
    morph_thread.join();
    return 0;
}
