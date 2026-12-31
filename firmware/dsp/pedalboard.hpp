#pragma once
// Modular 8-Slot, Hard Real-Time, Zero-Allocation Guitar Rig Engine with Parallel Routing!
//
// Unified Musical Categories (each tagged with its DSP engine badge: [WDF], [NAM], [IR], [DSP], [PAR]):
//   GATE, WAH, DRIVE, FUZZ, AMP, CAB, EQ, TREM, OCTAVE, DELAY, REVERB, CHORUS, SPLIT, SUM
//
// Parallel Routing (`SPLIT` ... `SUM`):
//   Place `SPLIT` in any slot i and `SUM` in any later slot j > i.
//   Every slot s between i and j has a selectable `lane` (0 = PATH A, 1 = PATH B)!
//   `SPLIT` either duplicates full-range audio to both paths (`mode=0: FULL`) or splits via
//   a crossover filter (`mode=1: XOVER`, Highs -> Path A, Lows -> Path B for bi-amp rigs!).
//   `SUM` mixes Path A + Path B (with balance, Path A gain, Path B gain, and optional phase invert!).

#include "creative_fx.hpp"
#include "effects.hpp"
#include "experimental_fx.hpp"
#include "film_a2_wavenet.hpp"
#include "generative_fx.hpp"
#include "ir_reverb.hpp"
#include "livewdf_bridge.hpp"
#include "midi_router.hpp"
#include "standard_a2_wavenet.hpp"
#include "wdf_pedals.hpp"
#include "../desktop/wav_reader.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace nam3 {

static constexpr int NUM_SLOTS = 8;
static constexpr int MAX_SLOT_PARAMS = 4;

enum SlotType : int {
    SLOT_EMPTY  = 0,
    SLOT_GATE   = 1,  // [DSP] Noise Gate
    SLOT_WAH    = 2,  // [WDF] CryBaby GCB-95 Wah
    SLOT_DRIVE  = 3,  // [WDF] Full-Schematic Ibanez TS-9 / TS-808 / SD-1 / Ge / LED
    SLOT_FUZZ   = 4,  // [WDF] Fuzz Face (2.5V-9V Battery Starve)
    SLOT_AMP    = 5,  // [NAM] Universal NAM A2 WaveNet
    SLOT_CAB    = 6,  // [IR]  512-tap Unity-Normalized Cabinet IR
    SLOT_EQ     = 7,  // [DSP] 3-Band Active Guitar EQ
    SLOT_TREM   = 8,  // [DSP] Vintage Optical Tremolo
    SLOT_OCTAVE = 9,  // [DSP] Dual-Grain Pitch / Octaver (-1 / +1 Oct)
    SLOT_DELAY   = 10, // [DSP] Analog Tape Echo
    SLOT_REVERB  = 11, // [DSP] 4-Line Hadamard FDN Plate Reverb
    SLOT_CHORUS  = 12, // [DSP] Analog BBD Chorus
    SLOT_WHAMMY  = 13, // [DSP] DigiTech-Style Pitch Shifter / Whammy (-24..+24 st)
    SLOT_HARMONY = 14, // [DSP] Intelligent Scale Harmonizer (YIN Pitch Tracker)
    SLOT_SYNTH   = 15, // [DSP] Pitch-Tracked Virtual Analog Guitar Synthesizer
    SLOT_SPLIT   = 16, // [PAR] Parallel Chain Splitter (Full or Crossover)
    SLOT_SUM     = 17, // [PAR] Parallel Chain Summer / Mixer
    SLOT_CIRCUIT = 18, // [WDF] LiveWDF Full Editable Schematic Circuit (Amps, Pedals, Studio!)
    SLOT_COMP     = 19, // [DSP] Studio Compressor (Optical LA-2A / FET 1176 / VCA)
    SLOT_SHIMMER  = 20, // [DSP] Pitch-Feedback Shimmer Reverb (+12/+7/-12st / Blackhole)
    SLOT_CLOUD    = 21, // [GRN] Granular Micro-Looper & Chord Freeze
    SLOT_CHAOS    = 22, // [ODE] Differential Equations Lab (Duffing / Lorenz / Van der Pol / Kuramoto)
    SLOT_MODAL    = 23, // [PDE] 16-Mode Physical Resonator & Sympathetic Sitar/Plate/Bowl
    SLOT_SPECTRAL = 24, // [FFT] Vowel Formant Morph & STFT Spectral Blur/Crystal/Robot/Freeze
    SLOT_LIFE     = 25, // [CA]  2D Gray-Scott Reaction-Diffusion / Game of Life / Wave Tank
    SLOT_BOW      = 26, // [WG]  Helmholtz Stick-Slip Bowed String & Infinite EBow Waveguide
    SLOT_LOOPER   = 27, // [LOP] 20-Second Quantized Tap-Tempo Looper (Rec/Play/Dub/Undo/Rev/0.5x)
    SLOT_GRAVITY  = 28, // [ODE] N-Body Velocity-Verlet Orbital Polyrhythm Delay
    SLOT_BOIDS    = 29, // [SIM] 12-Voice Boids Flocking Spatial Stereo Chorus/Choir
    SLOT_RTA_EQ   = 30, // [FFT] 10-Band Touch-Drawable Studio ISO EQ + Live 32-Band FFT RTA
    SLOT_DESTROY  = 31, // [LOF] Vinyl Warble / 8-Bit Crush / YIN Ring Mod / Buchla Wavefolder / Stutter
    SLOT_SWELL    = 32, // [ENV] Auto-Swell Violin Volume / Mu-Tron III Up & Down / BPM Pump
    SLOT_ACOUSTIC = 33, // [DSP] Electric-to-Acoustic Body Sculptor & 12-String Shimmer
    SLOT_TYPE_COUNT = 34,
};

enum OutputRouting : int {
    OUT_STEREO    = 0, // True Stereo L/R (Ping-Pong, Wide Reverb/Cloud/Life, Dual-Mic Spread)
    OUT_WET_NOCAB = 1, // L = Full Wet + Cab (FOH PA)  |  R = Amp Only No-Cab (Real Guitar Cab!)
    OUT_WET_DRY   = 2, // L = Full Wet Rig             |  R = Clean Dry Guitar DI (Re-amp / Bass)
    OUT_DUAL_MONO = 3, // L = Mono Sum                 |  R = Identical Mono Sum (Dual Iso Outs)
};

struct SlotConfig {
    int32_t  type = SLOT_EMPTY;
    uint8_t  enabled = 1;
    uint8_t  lane = 0; // 0 = Main / Path A, 1 = Parallel Path B (active between SPLIT and SUM!)
    uint16_t mode = 0; // DRIVE: diode mode; CAB: (mic<<8)|(cab&0xFF); REVERB: 0=Algo, 1..N=IR!
    float    p[MAX_SLOT_PARAMS] = {0.5f, 0.5f, 0.5f, 0.5f};
};

inline SlotConfig make_default_slot(int type) noexcept {
    SlotConfig s{};
    s.type = type;
    s.enabled = 1;
    s.mode = 0;
    s.lane = 0;
    switch (type) {
        case SLOT_GATE:   s.p[0] = 0.45f; s.p[1] = 0.25f; s.p[2] = 0.20f; s.p[3] = 0.85f; break; // thr, rel, hold, range
        case SLOT_WAH:    s.p[0] = 0.55f; s.p[1] = 0.44f; break;
        case SLOT_DRIVE:  s.p[0] = 0.58f; s.p[1] = 0.55f; s.p[2] = 0.62f; break; // drive, tone, vol
        case SLOT_FUZZ:   s.p[0] = 0.75f; s.p[1] = 1.00f; s.p[2] = 0.55f; break; // fuzz, V_cc, tone
        case SLOT_AMP:    s.p[0] = 0.33f; s.p[1] = 0.63f; s.p[2] = 0.15f; s.p[3] = 0.15f; break;
        case SLOT_CAB:    s.mode = (1u << 8) | 0u; s.p[0] = 0.25f; s.p[1] = 0.15f; s.p[2] = 0.10f; s.p[3] = 0.25f; break; // SM57 + cab 0; cap, dist, angle, lo-cut
        case SLOT_EQ:     s.p[0] = 0.50f; s.p[1] = 0.50f; s.p[2] = 0.50f; s.p[3] = 0.50f; break; // bass, mid, treble, lvl
        case SLOT_TREM:   s.p[0] = 0.32f; s.p[1] = 0.65f; s.p[2] = 0.35f; break; // rate, depth, shape
        case SLOT_OCTAVE: s.p[0] = 0.60f; s.p[1] = 0.22f; s.p[2] = 0.85f; s.p[3] = 0.50f; break; // sub, up, dry, tone
        case SLOT_DELAY:  s.p[0] = 0.36f; s.p[1] = 0.46f; s.p[2] = 0.42f; s.p[3] = 0.41f; break;
        case SLOT_REVERB: s.p[0] = 0.62f; s.p[1] = 0.38f; s.p[2] = 0.58f; s.p[3] = 0.68f; break; // decay, mix, damp, size
        case SLOT_CHORUS:  s.p[0] = 0.19f; s.p[1] = 0.48f; s.p[2] = 0.41f; break;
        case SLOT_WHAMMY:  s.mode = 0; s.p[0] = 0.00f; s.p[1] = 1.00f; s.p[2] = 0.30f; s.p[3] = 0.78f; break; // pedal, mix, slew, tone
        case SLOT_HARMONY: s.mode = 1; s.p[0] = 4.0f / 11.0f; s.p[1] = 0.50f; s.p[2] = 0.52f; s.p[3] = 0.65f; break; // E Minor +3rd!
        case SLOT_SYNTH:   s.mode = 0; s.p[0] = 0.52f; s.p[1] = 0.48f; s.p[2] = 0.65f; s.p[3] = 0.88f; break; // cutoff, reso, env, mix
        case SLOT_SPLIT:   s.p[0] = 0.35f; break; // xover freq (80..2000 Hz when mode==1)
        case SLOT_SUM:     s.p[0] = 0.50f; s.p[1] = 0.70f; s.p[2] = 0.70f; break; // blend A/B, gain A, gain B
        case SLOT_CIRCUIT:  s.p[0] = 0.50f; s.p[1] = 0.50f; s.p[2] = 0.50f; s.p[3] = 0.50f; break;
        case SLOT_COMP:     s.mode = 0; s.p[0] = 0.52f; s.p[1] = 0.35f; s.p[2] = 0.35f; s.p[3] = 0.30f; break;
        case SLOT_SHIMMER:  s.mode = 0; s.p[0] = 0.78f; s.p[1] = 0.58f; s.p[2] = 0.42f; s.p[3] = 0.45f; break;
        case SLOT_CLOUD:    s.mode = 0; s.p[0] = 0.45f; s.p[1] = 0.65f; s.p[2] = 0.48f; s.p[3] = 0.68f; break;
        case SLOT_CHAOS:    s.mode = 0; s.p[0] = 0.55f; s.p[1] = 0.45f; s.p[2] = 0.65f; s.p[3] = 0.68f; break;
        case SLOT_MODAL:    s.mode = 0; s.p[0] = 0.65f; s.p[1] = 0.35f; s.p[2] = 0.48f; s.p[3] = 0.50f; break;
        case SLOT_SPECTRAL: s.mode = 0; s.p[0] = 0.50f; s.p[1] = 0.55f; s.p[2] = 0.65f; s.p[3] = 0.72f; break;
        case SLOT_LIFE:     s.mode = 0; s.p[0] = 0.48f; s.p[1] = 0.60f; s.p[2] = 0.55f; s.p[3] = 0.65f; break;
        case SLOT_BOW:      s.mode = 1; s.p[0] = 0.55f; s.p[1] = 0.52f; s.p[2] = 0.72f; s.p[3] = 0.60f; break;
        case SLOT_LOOPER:   s.mode = 0; s.p[0] = 0.62f; s.p[1] = 0.90f; s.p[2] = 0.80f; s.p[3] = 0.50f; break;
        case SLOT_GRAVITY:  s.mode = 1; s.p[0] = 0.52f; s.p[1] = 0.52f; s.p[2] = 0.48f; s.p[3] = 0.68f; break;
        case SLOT_BOIDS:    s.mode = 0; s.p[0] = 0.55f; s.p[1] = 0.48f; s.p[2] = 0.52f; s.p[3] = 0.80f; break;
        case SLOT_RTA_EQ:   s.mode = 0; s.p[0] = 0.50f; s.p[1] = 0.50f; s.p[2] = 0.50f; s.p[3] = 0.50f; break;
        case SLOT_DESTROY:  s.mode = 0; s.p[0] = 0.55f; s.p[1] = 0.50f; s.p[2] = 0.72f; s.p[3] = 0.68f; break;
        case SLOT_SWELL:    s.mode = 0; s.p[0] = 0.45f; s.p[1] = 0.55f; s.p[2] = 0.90f; s.p[3] = 0.55f; break;
        case SLOT_ACOUSTIC: s.mode = 0; s.p[0] = 0.62f; s.p[1] = 0.64f; s.p[2] = 0.85f; s.p[3] = 0.62f; break;
        default:          s.enabled = 0; break;
    }
    return s;
}

struct AtomicSlotState {
    std::atomic<int>   type{SLOT_EMPTY};
    std::atomic<bool>  enabled{false};
    std::atomic<int>   mode{0};
    std::atomic<int>   lane{0};
    std::atomic<float> p[MAX_SLOT_PARAMS];

    AtomicSlotState() {
        for (int i = 0; i < MAX_SLOT_PARAMS; ++i) p[i].store(0.5f, std::memory_order_relaxed);
    }

    void load_from(const SlotConfig& cfg) noexcept {
        for (int i = 0; i < MAX_SLOT_PARAMS; ++i) p[i].store(cfg.p[i], std::memory_order_relaxed);
        mode.store(cfg.mode, std::memory_order_relaxed);
        lane.store(cfg.lane, std::memory_order_relaxed);
        enabled.store(cfg.enabled != 0, std::memory_order_relaxed);
        type.store(cfg.type, std::memory_order_release);
    }

    SlotConfig snapshot() const noexcept {
        SlotConfig c{};
        c.type = type.load(std::memory_order_acquire);
        c.enabled = enabled.load(std::memory_order_relaxed) ? 1 : 0;
        c.mode = static_cast<uint16_t>(mode.load(std::memory_order_relaxed));
        c.lane = static_cast<uint8_t>(lane.load(std::memory_order_relaxed));
        for (int i = 0; i < MAX_SLOT_PARAMS; ++i) c.p[i] = p[i].load(std::memory_order_relaxed);
        return c;
    }
};

struct SlotDspInstance {
    int last_type = SLOT_EMPTY;
    int active_cab = -1;
    int active_reverb_ir = -1;
    NoiseGatePedal gate;
    CryBabyWahPedal wah;
    WDFOverdrivePedal drive;
    WDFFuzzFacePedal fuzz;
    CabinetIrConvolver cab;
    ThreeBandEqPedal eq;
    OpticalTremoloPedal trem;
    PitchOctaverPedal octaver;
    AnalogTapeDelayPedal delay;
    PlateReverbPedal reverb;
    ConvolutionReverbPedal conv_reverb;
    AnalogChorusPedal chorus;
    WhammyPedal whammy;
    HarmonizerPedal harmony;
    GuitarSynthPedal synth;
    CrossoverSplitFilter splitter;
    StudioCompressorPedal comp;
    ShimmerReverbPedal shimmer;
    GranularCloudPedal cloud;
    ChaosPhysicsPedal chaos;
    ModalResonatorPedal modal;
    SpectralFormantPedal spectral;
    CellularLifePedal life;
    BowedStringPedal bow;
    GravityOrbitDelayPedal gravity;
    BoidsSwarmChorusPedal boids;
    RtaGraphicEqPedal rta_eq;
    LofiDestroyPedal destroy;
    AutoSwellEnvPedal swell;
    AcousticBodyPedal acoustic;

    void reset_all() noexcept {
        gate.reset(); wah.reset(); drive.reset(); fuzz.reset();
        cab.reset(); eq.reset(); trem.reset(); octaver.reset();
        delay.reset(); reverb.reset(); conv_reverb.reset(); chorus.reset();
        whammy.reset(); harmony.reset(); synth.reset(); splitter.reset();
        comp.reset(); shimmer.reset(); cloud.reset(); chaos.reset();
        modal.reset(); spectral.reset(); life.reset(); bow.reset();
        gravity.reset(); boids.reset(); rta_eq.reset(); destroy.reset();
        swell.reset(); acoustic.reset();
    }
};

struct RigTelemetry {
    std::atomic<float> peak_in{0.0f};
    std::atomic<float> peak_out{0.0f};
    std::atomic<float> peak_out_l{0.0f};
    std::atomic<float> peak_out_r{0.0f};
    std::atomic<float> limiter_gr_db{0.0f}; // <= 0.0 dB gain reduction from Master Limiter
    std::atomic<float> cpu_load_pct{0.0f};
    std::atomic<float> cpu_temp_c{-1.0f};   // SoC temperature in deg C (<0 = unavailable)
    std::atomic<float> master_vol{0.85f};
    std::atomic<bool>  tuner_enabled{false};
    std::atomic<bool>  tuner_mute{false};
    std::atomic<float> tuner_freq_hz{0.0f};
    std::atomic<bool>  tuner_pitched{false};
};

// Zero-latency, transparent dual-stage studio brickwall limiter + true-peak safety soft-clipper.
// Prevents harsh DAC clipping when stacking high-gain pedals/amps while keeping tone dynamics intact.
class MasterLimiter {
public:
    float threshold = 0.68f;   // -3.35 dBFS soft-knee start
    float ceiling   = 0.94f;   // -0.54 dBFS absolute true-peak ceiling
    float last_gr_db = 0.0f;

    void reset() noexcept {
        env_fast_ = 0.0f;
        env_slow_ = 0.0f;
        gain_s_   = 1.0f;
        last_gr_db = 0.0f;
    }

    inline float process_sample(float x, float sr) noexcept {
        if (sr != cached_sr_) {
            cached_sr_ = sr;
            a_atk_  = 1.0f - std::exp(-1.0f / (0.00025f * sr));
            a_relf_ = 1.0f - std::exp(-1.0f / (0.045f * sr));
            a_rels_ = 1.0f - std::exp(-1.0f / (0.220f * sr));
            a_grel_ = 1.0f - std::exp(-1.0f / (0.030f * sr));
        }
        const float ax = std::fabs(x);
        // Ultra-fast 0.25 ms peak attack + dual program-dependent release (45 ms transient / 220 ms sustain)
        env_fast_ += ((ax > env_fast_) ? a_atk_ : a_relf_) * (ax - env_fast_);
        env_slow_ += ((ax > env_slow_) ? (a_atk_ * 0.25f) : a_rels_) * (ax - env_slow_);
        const float env = std::max(env_fast_, env_slow_);

        float target_gain = 1.0f;
        if (env > threshold) {
            // Soft-knee 12:1 compression above threshold
            const float over_db = 20.0f * std::log10(env / threshold);
            const float knee_db = 3.0f;
            float red_db = 0.0f;
            if (over_db < knee_db) {
                const float r = over_db / knee_db;
                red_db = 0.5f * r * r * knee_db * (11.0f / 12.0f);
            } else {
                red_db = (over_db - 0.5f * knee_db) * (11.0f / 12.0f);
            }
            target_gain = std::pow(10.0f, -red_db / 20.0f);
            last_gr_db = -red_db;
        } else {
            last_gr_db = 0.0f;
        }

        const float a_g = (target_gain < gain_s_) ? 0.35f : a_grel_;
        gain_s_ += a_g * (target_gain - gain_s_);

        float y = x * gain_s_;
        // Stage 2: Smooth brickwall safety saturation above 0.84 -> asymptotic ceiling 0.94
        const float soft_start = 0.84f;
        const float ay = std::fabs(y);
        if (ay > soft_start) {
            const float headroom = ceiling - soft_start;
            const float shaped = soft_start + headroom * std::tanh((ay - soft_start) / headroom);
            y = (y >= 0.0f) ? shaped : -shaped;
        }
        return y;
    }

private:
    float env_fast_ = 0.0f;
    float env_slow_ = 0.0f;
    float gain_s_   = 1.0f;
    float cached_sr_ = -1.0f;
    float a_atk_ = 0.08f, a_relf_ = 0.00046f, a_rels_ = 0.000095f, a_grel_ = 0.00069f;
};

class PedalboardEngine {
public:
    AtomicSlotState slots[NUM_SLOTS];
    RigTelemetry telemetry;
    LiveWdfCatalog livewdf_catalog;
    LiveWdfSlotHost livewdf_hosts[NUM_SLOTS];
    RefA2Bank ref_bank;
    std::atomic<int> amp_ab_mode{0}; // 0 = Universal FiLM-A2 NAM, 1 = Original Standard A2 NAM teacher!
    std::atomic<int> output_routing{OUT_STEREO}; // Dual L/R Transformer Output Mode!
    std::unique_ptr<TapLooperPedal> looper;
    MidiEventQueue midi_queue;
    MidiRouter midi_router;

    void init(const ModelBundle& bundle, const char* ref_bank_path = "data_local/ref_a2_bank.bin") {
        bundle_ = &bundle;
        if (!looper) looper = std::make_unique<TapLooperPedal>();
        midi_router.load_from_disk("data_local/midi_map.bin");
        std::memset(st_ap1_, 0, sizeof(st_ap1_));
        std::memset(st_ap2_, 0, sizeof(st_ap2_));
        st_ap1_i_ = st_ap2_i_ = 0;
        amp_.init(bundle);
        ref_amp_.init();
        projector_.init(bundle);
        livewdf_catalog.scan();
        if (ref_bank_path && ref_bank.load(ref_bank_path)) {
            std::printf("[Pedalboard] Loaded %zu reference standard A2 NAM teachers from %s (A/B enabled!)\n",
                        ref_bank.entries.size(), ref_bank_path);
        }

        num_cabs_ = std::min(static_cast<int>(bundle.cabs.size()), MAX_CABS);
        cab_names_.clear();
        for (int i = 0; i < num_cabs_; ++i) {
            const auto& src = bundle.cabs[i].samples;
            const int len = std::min(static_cast<int>(src.size()), CabinetIrConvolver::MAX_TAPS);
            cab_lens_[i] = len;
            std::memset(cab_bank_[i], 0, sizeof(cab_bank_[i]));
            if (len > 0) std::memcpy(cab_bank_[i], src.data(), static_cast<size_t>(len) * sizeof(float));
            cab_names_.push_back(bundle.cabs[i].name);
        }
        // Auto-load any additional studio Cab IR WAVs from data_local/irs/ (up to MAX_CABS=128!)
        load_extra_cab_ir_folder("data_local/irs");
        load_extra_cab_ir_folder("../data_local/irs");
        // Auto-load long Convolution Reverb IR WAVs (up to 2.56s each!) from data_local/reverb_irs/
        reverb_ir_bank_.clear();
        load_reverb_ir_folder("data_local/reverb_irs");
        if (reverb_ir_bank_.empty()) load_reverb_ir_folder("../data_local/reverb_irs");
        if (!reverb_ir_bank_.empty()) {
            std::printf("[Pedalboard] Loaded %zu long Convolution Reverb IRs (up to 2.56s UPOLS FFT)!\n",
                        reverb_ir_bank_.size());
        }

        for (int s = 0; s < NUM_SLOTS; ++s) {
            dsp_[s].reset_all();
            dsp_[s].last_type = SLOT_EMPTY;
            dsp_[s].active_cab = -1;
            slots[s].load_from(make_default_slot(SLOT_EMPTY));
        }

        SlotConfig drv = make_default_slot(SLOT_DRIVE); drv.enabled = 0;
        SlotConfig amp = make_default_slot(SLOT_AMP);
        SlotConfig cab = make_default_slot(SLOT_CAB);
        SlotConfig rev = make_default_slot(SLOT_REVERB); rev.enabled = 0;
        slots[1].load_from(drv);
        slots[2].load_from(amp);
        slots[3].load_from(cab);
        slots[4].load_from(rev);

        if (!bundle.presets.empty()) {
            update_amp_embedding(bundle.presets[0].z.data(), bundle.presets[0].out_trim);
        }
        master_limiter_.reset();
    }

    void set_slot_type(int idx, int new_type) {
        if (idx < 0 || idx >= NUM_SLOTS) return;
        // Enforce single AMP (CPU budget) and single SPLIT / SUM pair for unambiguous parallel topology
        if (new_type == SLOT_AMP || new_type == SLOT_SPLIT || new_type == SLOT_SUM) {
            for (int s = 0; s < NUM_SLOTS; ++s) {
                if (s != idx && slots[s].type.load(std::memory_order_relaxed) == new_type) {
                    slots[s].load_from(make_default_slot(SLOT_EMPTY));
                }
            }
        }
        SlotConfig cfg = make_default_slot(new_type);
        // Preserve existing lane if inside a parallel region and placing a normal effect
        if (new_type != SLOT_EMPTY && new_type != SLOT_SPLIT && new_type != SLOT_SUM) {
            cfg.lane = static_cast<uint8_t>(slots[idx].lane.load(std::memory_order_relaxed));
        }
        slots[idx].load_from(cfg);
        if (new_type == SLOT_CIRCUIT && !livewdf_hosts[idx].has_doc && !livewdf_catalog.entries.empty()) {
            const int def_idx = livewdf_catalog.find_by_substring("Ibanez TS_808", LWDF_CAT_PEDAL);
            load_livewdf_circuit(idx, def_idx >= 0 ? def_idx : 0);
        }
    }

    bool load_livewdf_circuit(int slot_idx, int catalog_idx) {
        if (slot_idx < 0 || slot_idx >= NUM_SLOTS) return false;
        if (catalog_idx < 0 || catalog_idx >= static_cast<int>(livewdf_catalog.entries.size())) return false;
        const auto& e = livewdf_catalog.entries[static_cast<size_t>(catalog_idx)];
        float init_p4[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        const bool ok = livewdf_hosts[slot_idx].load_file(e.path, e.name, catalog_idx, 48000.0, init_p4);
        if (ok) {
            slots[slot_idx].mode.store(catalog_idx & 0xFF, std::memory_order_relaxed);
            for (int i = 0; i < 4; ++i) slots[slot_idx].p[i].store(init_p4[i], std::memory_order_relaxed);
        }
        return ok;
    }

    void swap_slots(int a, int b) {
        if (a < 0 || a >= NUM_SLOTS || b < 0 || b >= NUM_SLOTS || a == b) return;
        SlotConfig ca = slots[a].snapshot();
        SlotConfig cb = slots[b].snapshot();
        slots[a].load_from(cb);
        slots[b].load_from(ca);
        // If either slot is a LiveWDF circuit, reload its document into the new slot host
        if (cb.type == SLOT_CIRCUIT) load_livewdf_circuit(a, cb.mode);
        if (ca.type == SLOT_CIRCUIT) load_livewdf_circuit(b, ca.mode);
    }

    // Toggle lock-free Core-2 async morphing (UI never stalls on FiLMProjector; latest-wins!)
    void set_async_morph_enabled(bool en) noexcept {
        async_morph_enabled_.store(en, std::memory_order_release);
    }

    // Lock-free seqlock write of latest morph request (called by UI Core 3, <0.5 us!)
    void request_amp_embedding(const float* z, float auto_trim = 1.0f) noexcept {
        if (!bundle_ || !z) return;
        const int E = std::min(static_cast<int>(bundle_->header.emb_dim), MAX_EMB_DIM);
        const uint32_t seq = morph_seq_.load(std::memory_order_relaxed);
        morph_seq_.store(seq + 1u, std::memory_order_release); // odd = write in progress
        std::memcpy(morph_req_z_, z, static_cast<size_t>(E) * sizeof(float));
        morph_req_trim_ = std::clamp(auto_trim, 0.12f, 6.0f);
        morph_seq_.store(seq + 2u, std::memory_order_release); // even = valid & bumped
    }

    // Called from Morph Thread (Core 2 on bare-metal RPi4 or worker thread on desktop).
    // Returns true if a new amp morph was materialized and published lock-free to Core 1!
    bool service_pending_morph() {
        const uint32_t seq1 = morph_seq_.load(std::memory_order_acquire);
        if ((seq1 & 1u) != 0u || seq1 == morph_applied_seq_) return false;
        if (!bundle_) return false;
        const int E = std::min(static_cast<int>(bundle_->header.emb_dim), MAX_EMB_DIM);
        float z_local[MAX_EMB_DIM];
        float trim_local = 1.0f;
        std::memcpy(z_local, morph_req_z_, static_cast<size_t>(E) * sizeof(float));
        trim_local = morph_req_trim_;
        const uint32_t seq2 = morph_seq_.load(std::memory_order_acquire);
        if (seq1 != seq2) return false; // writer updated mid-copy; retry next poll!

        EffectiveAmpParams& dst = amp_.write_buffer();
        projector_.compute(z_local, dst);
        amp_.publish_params();
        amp_auto_trim_.store(trim_local, std::memory_order_relaxed);
        morph_applied_seq_ = seq1;
        return true;
    }

    void update_amp_embedding(const float* z, float auto_trim = 1.0f) {
        if (async_morph_enabled_.load(std::memory_order_acquire)) {
            request_amp_embedding(z, auto_trim);
            return;
        }
        EffectiveAmpParams& dst = amp_.write_buffer();
        projector_.compute(z, dst);
        amp_.publish_params();
        amp_auto_trim_.store(std::clamp(auto_trim, 0.12f, 6.0f), std::memory_order_relaxed);
    }

    bool has_ref_preset(int preset_idx) const noexcept {
        return preset_idx >= 0 && preset_idx < static_cast<int>(ref_bank.entries.size());
    }

    void select_ref_preset(int preset_idx) {
        if (has_ref_preset(preset_idx)) {
            ref_amp_.load_preset(ref_bank.entries[static_cast<size_t>(preset_idx)], ref_bank.target_lag);
        }
    }

    // Backward-compatible mono wrapper (runs full stereo chain and returns L channel)
    void process_block(const float* in, float* out, int nframes, float sr = 48000.0f) noexcept {
        alignas(32) float dummy_r[StreamingFiLMA2WaveNet::MAX_BLOCK];
        int off = 0;
        while (off < nframes) {
            const int blk = std::min(StreamingFiLMA2WaveNet::MAX_BLOCK, nframes - off);
            process_block_stereo(in + off, out + off, dummy_r, blk, sr);
            off += blk;
        }
    }

    // Hard real-time TRUE STEREO L/R block processor (Core 1): zero allocations, zero locks!
    void process_block_stereo(const float* in, float* out_l, float* out_r, int nframes, float sr = 48000.0f) noexcept {
        alignas(32) float bus_a[StreamingFiLMA2WaveNet::MAX_BLOCK];
        alignas(32) float bus_b[StreamingFiLMA2WaveNet::MAX_BLOCK];
        alignas(32) float bus_side[StreamingFiLMA2WaveNet::MAX_BLOCK]; // Stereo side diff: L=A+S, R=A-S
        alignas(32) float dry_buf[StreamingFiLMA2WaveNet::MAX_BLOCK];
        alignas(32) float pre_cab_buf[StreamingFiLMA2WaveNet::MAX_BLOCK];
        alignas(32) float tmp[StreamingFiLMA2WaveNet::MAX_BLOCK];
        float pk_in = 0.0f;
        float pk_l = 0.0f;
        float pk_r = 0.0f;
        float min_gr_db = 0.0f;
        const float global_master = telemetry.master_vol.load(std::memory_order_relaxed);
        const int route = output_routing.load(std::memory_order_relaxed);

        int off = 0;
        while (off < nframes) {
            const int blk = std::min(StreamingFiLMA2WaveNet::MAX_BLOCK, nframes - off);
            for (int n = 0; n < blk; ++n) {
                bus_a[n] = in[off + n];
                dry_buf[n] = bus_a[n];
                pre_cab_buf[n] = bus_a[n];
                bus_b[n] = 0.0f;
                bus_side[n] = 0.0f;
                pk_in = std::max(pk_in, std::fabs(bus_a[n]));
            }
            bool pre_cab_captured = false;

            if (telemetry.tuner_enabled.load(std::memory_order_relaxed)) {
                for (int n = 0; n < blk; ++n) tuner_tracker_.feed(bus_a[n], sr);
                telemetry.tuner_freq_hz.store(tuner_tracker_.freq_hz, std::memory_order_relaxed);
                telemetry.tuner_pitched.store(tuner_tracker_.pitched, std::memory_order_relaxed);
                if (telemetry.tuner_mute.load(std::memory_order_relaxed)) {
                    for (int n = 0; n < blk; ++n) { out_l[off + n] = 0.0f; out_r[off + n] = 0.0f; }
                    off += blk;
                    continue;
                }
            }

            bool in_parallel = false;

            for (int s = 0; s < NUM_SLOTS; ++s) {
                const int stype = slots[s].type.load(std::memory_order_acquire);
                auto& inst = dsp_[s];
                if (stype != inst.last_type) {
                    inst.reset_all();
                    inst.active_cab = -1;
                    inst.last_type = stype;
                }
                if (stype == SLOT_EMPTY) continue;

                const bool on = slots[s].enabled.load(std::memory_order_relaxed);
                const int mode = slots[s].mode.load(std::memory_order_relaxed);
                const int lane = slots[s].lane.load(std::memory_order_relaxed);
                const float p0 = slots[s].p[0].load(std::memory_order_relaxed);
                const float p1 = slots[s].p[1].load(std::memory_order_relaxed);
                const float p2 = slots[s].p[2].load(std::memory_order_relaxed);
                const float p3 = slots[s].p[3].load(std::memory_order_relaxed);

                if (stype == SLOT_SPLIT) {
                    const bool xover = (on && mode == 1);
                    const float fc = 80.0f * std::pow(2000.0f / 80.0f, p0);
                    for (int n = 0; n < blk; ++n) {
                        inst.splitter.split_sample(bus_a[n], xover, fc, sr, bus_a[n], bus_b[n]);
                    }
                    in_parallel = true;
                    continue;
                }

                if (stype == SLOT_SUM) {
                    if (in_parallel) {
                        const float blend = on ? std::clamp(p0, 0.0f, 1.0f) : 0.0f;
                        const float ga = on ? (p1 * 1.4f) : 1.0f;
                        const float gb = on ? (p2 * 1.4f) : 0.0f;
                        const float pol = (mode == 1) ? -1.0f : 1.0f;
                        const float wa = (1.0f - blend) * ga * 1.414f;
                        const float wb = blend * gb * 1.414f * pol;
                        for (int n = 0; n < blk; ++n) {
                            bus_a[n] = wa * bus_a[n] + wb * bus_b[n];
                        }
                        in_parallel = false;
                    }
                    continue;
                }

                // Route slot to Path A (`bus_a`) or Path B (`bus_b`) if currently inside a parallel split!
                float* target = (in_parallel && lane == 1) ? bus_b : bus_a;

                switch (stype) {
                    case SLOT_GATE: {
                        inst.gate.enabled = on;
                        inst.gate.thresh_db = -80.0f + p0 * 65.0f;
                        inst.gate.release_ms = 10.0f + p1 * 390.0f;
                        inst.gate.hold_ms = 5.0f + p2 * 145.0f;
                        inst.gate.range_db = -p3 * 80.0f;
                        for (int n = 0; n < blk; ++n) target[n] = inst.gate.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_WAH: {
                        inst.wah.enabled = on;
                        inst.wah.pedal = p0;
                        inst.wah.q = 1.5f + p1 * 7.5f;
                        for (int n = 0; n < blk; ++n) target[n] = inst.wah.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_DRIVE: {
                        inst.drive.enabled = on;
                        inst.drive.drive = p0;
                        inst.drive.tone = p1;
                        inst.drive.level = p2 * 1.4f;
                        inst.drive.diode_type = mode;
                        for (int n = 0; n < blk; ++n) target[n] = inst.drive.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_FUZZ: {
                        inst.fuzz.enabled = on;
                        inst.fuzz.mode = mode;
                        inst.fuzz.fuzz = p0;
                        inst.fuzz.v_cc = 2.5f + p1 * 6.5f;
                        inst.fuzz.level = (mode == 0) ? 0.75f : (0.15f + p1 * 1.45f);
                        inst.fuzz.tone = p2;
                        for (int n = 0; n < blk; ++n) target[n] = inst.fuzz.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_AMP: {
                        if (on) {
                            const float in_trim = 0.25f + p0 * 2.25f;
                            const float user_out_trim = p1 * 1.35f;
                            const bool is_ref = (amp_ab_mode.load(std::memory_order_relaxed) == 1 && ref_amp_.ready());
                            const float target_auto = is_ref ? 1.0f : amp_auto_trim_.load(std::memory_order_relaxed);
                            for (int n = 0; n < blk; ++n) target[n] *= in_trim;
                            if (is_ref) {
                                ref_amp_.process_block(target, tmp, blk);
                            } else {
                                amp_.process_block(target, tmp, blk);
                            }
                            for (int n = 0; n < blk; ++n) {
                                amp_auto_trim_s_ += 0.002f * (target_auto - amp_auto_trim_s_);
                                target[n] = tmp[n] * user_out_trim * amp_auto_trim_s_;
                            }
                        }
                        break;
                    }
                    case SLOT_CAB: {
                        // Snapshot pre-cab amp signal for Dual-Output [WET / NO-CAB] stage mode!
                        if (!pre_cab_captured) {
                            std::memcpy(pre_cab_buf, target, static_cast<size_t>(blk) * sizeof(float));
                            pre_cab_captured = true;
                        }
                        const int cab_idx = mode & 0xFF;
                        const int mic_id  = (mode >> 8) & 0x07;
                        inst.cab.enabled   = on;
                        inst.cab.mic_model = mic_id;
                        inst.cab.cap_edge  = p0;
                        inst.cab.distance  = p1;
                        inst.cab.angle     = p2;
                        inst.cab.low_cut   = p3;
                        if (cab_idx != inst.active_cab && cab_idx >= 0 && cab_idx < num_cabs_) {
                            inst.cab.load_ir(cab_bank_[cab_idx], cab_lens_[cab_idx]);
                            inst.active_cab = cab_idx;
                        }
                        for (int n = 0; n < blk; ++n) target[n] = inst.cab.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_EQ: {
                        inst.eq.enabled = on;
                        inst.eq.bass_db = (p0 - 0.5f) * 24.0f;
                        inst.eq.mid_db = (p1 - 0.5f) * 24.0f;
                        inst.eq.treble_db = (p2 - 0.5f) * 24.0f;
                        inst.eq.level_db = (p3 - 0.5f) * 24.0f;
                        for (int n = 0; n < blk; ++n) target[n] = inst.eq.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_TREM: {
                        inst.trem.enabled = on;
                        inst.trem.rate_hz = 0.8f + p0 * 13.2f;
                        inst.trem.depth = p1;
                        inst.trem.shape = p2;
                        for (int n = 0; n < blk; ++n) target[n] = inst.trem.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_OCTAVE: {
                        inst.octaver.enabled = on;
                        inst.octaver.sub_oct = p0;
                        inst.octaver.up_oct = p1;
                        inst.octaver.dry_mix = p2;
                        inst.octaver.tone_hz = 800.0f + p3 * 7200.0f;
                        for (int n = 0; n < blk; ++n) target[n] = inst.octaver.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_DELAY: {
                        inst.delay.enabled = on;
                        inst.delay.time_sec = 0.04f + p0 * 0.84f;
                        inst.delay.feedback = p1 * 0.94f;
                        inst.delay.mix = p2 * 0.85f;
                        inst.delay.tone_hz = 600.0f + p3 * 5400.0f;
                        for (int n = 0; n < blk; ++n) {
                            const float dry_s = target[n];
                            const float y = inst.delay.process_sample(dry_s, sr);
                            target[n] = y;
                            if (on && route == OUT_STEREO) {
                                // Stereo Ping-Pong side decorrelation on delay repeats!
                                const float wet_d = y - dry_s * (1.0f - 0.5f * inst.delay.mix);
                                bus_side[n] += stereo_allpass1(wet_d) * 0.72f;
                            }
                        }
                        break;
                    }
                    case SLOT_REVERB: {
                        const int ir_idx = mode - 1;
                        if (mode >= 1 && ir_idx < static_cast<int>(reverb_ir_bank_.size())) {
                            if (inst.active_reverb_ir != ir_idx) {
                                inst.conv_reverb.set_ir(&reverb_ir_bank_[static_cast<size_t>(ir_idx)]);
                                inst.active_reverb_ir = ir_idx;
                            }
                            inst.conv_reverb.enabled = on;
                            inst.conv_reverb.decay = 0.15f + p0 * 0.85f;
                            inst.conv_reverb.mix = p1 * 0.90f;
                            inst.conv_reverb.damping = 1.0f - p2; // p2 high = bright, low = dark (matches Plate!)
                            inst.conv_reverb.predelay_ms = p3 * 120.0f;
                            for (int n = 0; n < blk; ++n) {
                                const float dry_s = target[n];
                                const float y = inst.conv_reverb.process_sample(dry_s, sr);
                                target[n] = y;
                                if (on && route == OUT_STEREO) {
                                    const float wet_r = y - dry_s * (1.0f - 0.55f * inst.conv_reverb.mix);
                                    bus_side[n] += stereo_allpass2(wet_r) * 0.65f;
                                }
                            }
                        } else {
                            inst.reverb.enabled = on;
                            inst.reverb.decay = p0;
                            inst.reverb.mix = p1 * 0.90f;
                            inst.reverb.damp_hz = 900.0f + p2 * 7100.0f;
                            inst.reverb.size = p3;
                            for (int n = 0; n < blk; ++n) {
                                const float dry_s = target[n];
                                const float y = inst.reverb.process_sample(dry_s, sr);
                                target[n] = y;
                                if (on && route == OUT_STEREO) {
                                    const float wet_r = y - dry_s * (1.0f - 0.5f * inst.reverb.mix);
                                    bus_side[n] += stereo_allpass2(wet_r) * 0.65f;
                                }
                            }
                        }
                        break;
                    }
                    case SLOT_CHORUS: {
                        inst.chorus.enabled = on;
                        inst.chorus.rate_hz = 0.2f + p0 * 3.5f;
                        inst.chorus.depth = p1;
                        inst.chorus.mix = p2 * 0.85f;
                        for (int n = 0; n < blk; ++n) {
                            const float dry_s = target[n];
                            const float y = inst.chorus.process_sample(dry_s, sr);
                            target[n] = y;
                            if (on && route == OUT_STEREO) {
                                // Classic Roland JC-120 opposite-phase stereo chorus spread!
                                bus_side[n] += (y - dry_s) * 0.85f;
                            }
                        }
                        break;
                    }
                    case SLOT_WHAMMY: {
                        inst.whammy.enabled = on;
                        inst.whammy.mode = mode;
                        inst.whammy.pedal = p0;
                        inst.whammy.mix = p1;
                        inst.whammy.slew = p2;
                        inst.whammy.tone_hz = 1200.0f + p3 * 7800.0f;
                        for (int n = 0; n < blk; ++n) target[n] = inst.whammy.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_HARMONY: {
                        inst.harmony.enabled = on;
                        inst.harmony.scale_type = mode;
                        inst.harmony.key_root = std::clamp(static_cast<int>(std::round(p0 * 11.0f)), 0, 11);
                        inst.harmony.degree_idx = std::clamp(static_cast<int>(std::round(p1 * 8.0f)), 0, 8);
                        inst.harmony.mix = p2;
                        inst.harmony.tone_hz = 1200.0f + p3 * 6800.0f;
                        for (int n = 0; n < blk; ++n) target[n] = inst.harmony.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_SYNTH: {
                        inst.synth.enabled = on;
                        inst.synth.wave_mode = mode;
                        inst.synth.cutoff_hz = 120.0f * std::pow(9000.0f / 120.0f, p0);
                        inst.synth.resonance = p1 * 0.92f;
                        inst.synth.env_mod = p2;
                        inst.synth.mix = p3;
                        for (int n = 0; n < blk; ++n) target[n] = inst.synth.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_CIRCUIT: {
                        const float p4[4] = {p0, p1, p2, p3};
                        livewdf_hosts[s].process_block(target, blk, p4, on);
                        break;
                    }
                    case SLOT_COMP: {
                        inst.comp.enabled = on;
                        inst.comp.mode = mode;
                        inst.comp.threshold_db = -48.0f + p0 * 44.0f;
                        inst.comp.ratio = 1.5f + p1 * 14.5f;
                        inst.comp.release_ms = 20.0f + p2 * 580.0f;
                        inst.comp.makeup_db = p3 * 20.0f;
                        for (int n = 0; n < blk; ++n) target[n] = inst.comp.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_SHIMMER: {
                        inst.shimmer.enabled = on;
                        inst.shimmer.mode = mode;
                        inst.shimmer.decay = p0;
                        inst.shimmer.shimmer = p1;
                        inst.shimmer.mix = p2 * 0.90f;
                        inst.shimmer.damp = 1.0f - p3;
                        for (int n = 0; n < blk; ++n) target[n] = inst.shimmer.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_CLOUD: {
                        inst.cloud.enabled = on;
                        inst.cloud.mode = mode & 0x0F;
                        inst.cloud.freeze = ((mode >> 8) & 1) != 0;
                        inst.cloud.grain_size = p0;
                        inst.cloud.density = p1;
                        inst.cloud.mix = p2;
                        inst.cloud.tone = p3;
                        for (int n = 0; n < blk; ++n) target[n] = inst.cloud.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_CHAOS: {
                        inst.chaos.enabled = on;
                        inst.chaos.mode = mode;
                        inst.chaos.chaos = p0;
                        inst.chaos.rate = p1;
                        inst.chaos.mix = p2;
                        inst.chaos.tone = p3;
                        for (int n = 0; n < blk; ++n) target[n] = inst.chaos.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_MODAL: {
                        inst.modal.enabled = on;
                        inst.modal.mode = mode;
                        inst.modal.decay = p0;
                        inst.modal.position = p1;
                        inst.modal.mix = p2;
                        inst.modal.tune = p3;
                        for (int n = 0; n < blk; ++n) target[n] = inst.modal.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_SPECTRAL: {
                        inst.spectral.enabled = on;
                        inst.spectral.mode = mode;
                        inst.spectral.morph = p0;
                        inst.spectral.reso = p1;
                        inst.spectral.mix = p2;
                        inst.spectral.tone = p3;
                        for (int n = 0; n < blk; ++n) target[n] = inst.spectral.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_LIFE: {
                        inst.life.enabled = on;
                        inst.life.mode = mode;
                        inst.life.evolve = p0;
                        inst.life.sens = p1;
                        inst.life.mix = p2;
                        inst.life.reso = p3;
                        for (int n = 0; n < blk; ++n) {
                            float yl, yr;
                            inst.life.process_sample_stereo(target[n], yl, yr, sr);
                            target[n] = 0.5f * (yl + yr);
                            if (on && route == OUT_STEREO) bus_side[n] += 0.5f * (yl - yr);
                        }
                        break;
                    }
                    case SLOT_BOW: {
                        inst.bow.enabled = on;
                        inst.bow.mode = mode;
                        inst.bow.pressure = p0;
                        inst.bow.velocity = p1;
                        inst.bow.mix = p2;
                        inst.bow.tone = p3;
                        for (int n = 0; n < blk; ++n) target[n] = inst.bow.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_LOOPER: {
                        if (looper) {
                            looper->loop_level.store(p0 * 1.4f, std::memory_order_relaxed);
                            looper->overdub_fb.store(0.55f + p1 * 0.45f, std::memory_order_relaxed);
                            looper->tone.store(p2, std::memory_order_relaxed);
                            looper->quantize_bpm.store((mode & 1) != 0, std::memory_order_relaxed);
                            looper->half_speed.store((mode & 2) != 0, std::memory_order_relaxed);
                            looper->reverse.store((mode & 4) != 0, std::memory_order_relaxed);
                            for (int n = 0; n < blk; ++n) target[n] = looper->process_sample(target[n], on, sr);
                        }
                        break;
                    }
                    case SLOT_GRAVITY: {
                        inst.gravity.enabled = on;
                        inst.gravity.mode = mode;
                        inst.gravity.gravity = p0;
                        inst.gravity.feedback = p1;
                        inst.gravity.mix = p2;
                        inst.gravity.tone = p3;
                        for (int n = 0; n < blk; ++n) {
                            float yl, yr;
                            inst.gravity.process_sample_stereo(target[n], yl, yr, sr);
                            target[n] = 0.5f * (yl + yr);
                            if (on && route == OUT_STEREO) bus_side[n] += 0.5f * (yl - yr);
                        }
                        break;
                    }
                    case SLOT_BOIDS: {
                        inst.boids.enabled = on;
                        inst.boids.mode = mode;
                        inst.boids.cohesion = p0;
                        inst.boids.speed = p1;
                        inst.boids.mix = p2;
                        inst.boids.spread = p3;
                        for (int n = 0; n < blk; ++n) {
                            float yl, yr;
                            inst.boids.process_sample_stereo(target[n], yl, yr, sr);
                            target[n] = 0.5f * (yl + yr);
                            if (on && route == OUT_STEREO) bus_side[n] += 0.5f * (yl - yr);
                        }
                        break;
                    }
                    case SLOT_RTA_EQ: {
                        inst.rta_eq.enabled = on;
                        inst.rta_eq.output_db = (p0 - 0.5f) * 24.0f;
                        for (int n = 0; n < blk; ++n) target[n] = inst.rta_eq.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_DESTROY: {
                        inst.destroy.enabled = on;
                        inst.destroy.mode = mode;
                        inst.destroy.amount = p0;
                        inst.destroy.grit = p1;
                        inst.destroy.mix = p2;
                        inst.destroy.tone = p3;
                        for (int n = 0; n < blk; ++n) target[n] = inst.destroy.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_SWELL: {
                        inst.swell.enabled = on;
                        inst.swell.mode = mode;
                        inst.swell.attack = p0;
                        inst.swell.sens = p1;
                        inst.swell.mix = p2;
                        inst.swell.tone = p3;
                        inst.swell.bpm = looper ? looper->bpm.load(std::memory_order_relaxed) : 120.0f;
                        for (int n = 0; n < blk; ++n) target[n] = inst.swell.process_sample(target[n], sr);
                        break;
                    }
                    case SLOT_ACOUSTIC: {
                        inst.acoustic.enabled = on;
                        inst.acoustic.mode = mode;
                        inst.acoustic.body = p0;
                        inst.acoustic.top = p1;
                        inst.acoustic.mix = p2;
                        inst.acoustic.level = p3;
                        for (int n = 0; n < blk; ++n) target[n] = inst.acoustic.process_sample(target[n], sr);
                        break;
                    }
                    default: break;
                }
            }

            // If user placed SPLIT without a matching SUM yet, gently auto-sum 50/50 at chain end!
            if (in_parallel) {
                for (int n = 0; n < blk; ++n) {
                    const float a = bus_a[n], b = bus_b[n];
                    bus_a[n] = 0.707f * (a + b);
                    if (route == OUT_STEREO) bus_side[n] += 0.5f * (a - b);
                }
            }

            for (int n = 0; n < blk; ++n) {
                float raw_l = bus_a[n];
                float raw_r = bus_a[n];
                if (route == OUT_STEREO) {
                    raw_l = bus_a[n] + bus_side[n];
                    raw_r = bus_a[n] - bus_side[n];
                } else if (route == OUT_WET_NOCAB) {
                    raw_l = bus_a[n];
                    raw_r = pre_cab_captured ? pre_cab_buf[n] : bus_a[n];
                } else if (route == OUT_WET_DRY) {
                    raw_l = bus_a[n];
                    raw_r = dry_buf[n];
                }
                const float yl = master_limiter_.process_sample(raw_l * global_master, sr);
                const float yr = master_limiter_r_.process_sample(raw_r * global_master, sr);
                out_l[off + n] = yl;
                out_r[off + n] = yr;
                pk_l = std::max(pk_l, std::fabs(yl));
                pk_r = std::max(pk_r, std::fabs(yr));
                min_gr_db = std::min(min_gr_db, std::min(master_limiter_.last_gr_db, master_limiter_r_.last_gr_db));
            }
            off += blk;
        }

        const float prev_in = telemetry.peak_in.load(std::memory_order_relaxed);
        const float prev_l  = telemetry.peak_out_l.load(std::memory_order_relaxed);
        const float prev_r  = telemetry.peak_out_r.load(std::memory_order_relaxed);
        const float prev_gr = telemetry.limiter_gr_db.load(std::memory_order_relaxed);
        const float nl = std::max(pk_l, prev_l * 0.90f);
        const float nr = std::max(pk_r, prev_r * 0.90f);
        telemetry.peak_in.store(std::max(pk_in, prev_in * 0.90f), std::memory_order_relaxed);
        telemetry.peak_out_l.store(nl, std::memory_order_relaxed);
        telemetry.peak_out_r.store(nr, std::memory_order_relaxed);
        telemetry.peak_out.store(std::max(nl, nr), std::memory_order_relaxed);
        telemetry.limiter_gr_db.store(std::min(min_gr_db, prev_gr * 0.85f), std::memory_order_relaxed);
    }

    StreamingFiLMA2WaveNet& amp() { return amp_; }

    int num_cabs() const noexcept { return num_cabs_; }
    const char* cab_name(int idx) const noexcept {
        if (idx >= 0 && idx < static_cast<int>(cab_names_.size())) return cab_names_[static_cast<size_t>(idx)].c_str();
        return "NONE";
    }
    int num_reverb_irs() const noexcept { return static_cast<int>(reverb_ir_bank_.size()); }
    int add_reverb_ir(const std::string& name, const float* samples, int len) {
        if (static_cast<int>(reverb_ir_bank_.size()) >= MAX_REVERB_IRS) return -1;
        PreparedReverbIr prep;
        prep.build(name, samples, len, dsp_[0].conv_reverb.fft());
        if (prep.num_samples <= 0) return -1;
        reverb_ir_bank_.push_back(std::move(prep));
        return static_cast<int>(reverb_ir_bank_.size()); // 1-indexed mode ID
    }
    const char* reverb_ir_name(int idx) const noexcept {
        if (idx >= 0 && idx < static_cast<int>(reverb_ir_bank_.size())) return reverb_ir_bank_[static_cast<size_t>(idx)].name.c_str();
        return "NONE";
    }

    // Read-only live visualizer telemetry for UI (lock-free, zero allocation!)
    float slot_comp_gr_db(int s) const noexcept {
        return (s >= 0 && s < NUM_SLOTS) ? dsp_[s].comp.last_gr_db : 0.0f;
    }
    const GranularCloudPedal::VizState& slot_cloud_viz(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].cloud.viz;
    }
    const ChaosPhysicsPedal::PhaseViz& slot_chaos_viz(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].chaos.viz;
    }
    const float* slot_modal_energy(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].modal.viz_energy;
    }
    const float* slot_spectral_bands(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].spectral.viz_bands;
    }
    const float (&slot_life_grid(int s) const noexcept)[CellularLifePedal::GRID][CellularLifePedal::GRID] {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].life.viz_grid;
    }
    void slot_life_paint(int s, float nx, float ny, int radius = 2) noexcept {
        if (s >= 0 && s < NUM_SLOTS) dsp_[s].life.paint_cell(nx, ny, radius);
    }
    const float* slot_bow_wave(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].bow.viz_wave;
    }
    float slot_bow_stick(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].bow.viz_stick;
    }
    float slot_bow_freq(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].bow.viz_freq_hz;
    }
    const GravityOrbitDelayPedal::PlanetViz* slot_gravity_viz(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].gravity.viz;
    }
    void slot_gravity_fling(int s, float nx, float ny) noexcept {
        if (s >= 0 && s < NUM_SLOTS) dsp_[s].gravity.fling_planet(nx, ny);
    }
    const BoidsSwarmChorusPedal::BoidViz& slot_boids_viz(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].boids.viz;
    }
    void slot_boids_target(int s, float nx, float ny) noexcept {
        if (s >= 0 && s < NUM_SLOTS) dsp_[s].boids.set_target(nx, ny);
    }
    RtaGraphicEqPedal& slot_rta_eq(int s) noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].rta_eq;
    }
    const float* slot_destroy_wave(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].destroy.viz_wave;
    }
    const float* slot_swell_trace(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].swell.viz_trace;
    }
    float slot_acoustic_body_env(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].acoustic.viz_body_env;
    }
    float slot_acoustic_top_env(int s) const noexcept {
        return dsp_[std::clamp(s, 0, NUM_SLOTS - 1)].acoustic.viz_top_env;
    }

private:
    static constexpr int MAX_CABS = 128;
    static constexpr int MAX_REVERB_IRS = 64;
    static constexpr int MAX_EMB_DIM = 512;

    static std::vector<float> resample_linear(const std::vector<float>& in, uint32_t src_sr, uint32_t dst_sr) {
        if (in.empty() || src_sr == dst_sr || src_sr == 0) return in;
        const double ratio = static_cast<double>(dst_sr) / static_cast<double>(src_sr);
        const size_t out_n = std::max<size_t>(1, static_cast<size_t>(std::llround(in.size() * ratio)));
        std::vector<float> out(out_n);
        const double step = static_cast<double>(src_sr) / static_cast<double>(dst_sr);
        for (size_t i = 0; i < out_n; ++i) {
            const double pos = i * step;
            const size_t i0 = std::min(in.size() - 1, static_cast<size_t>(pos));
            const size_t i1 = std::min(in.size() - 1, i0 + 1);
            const float f = static_cast<float>(pos - static_cast<double>(i0));
            out[i] = in[i0] * (1.0f - f) + in[i1] * f;
        }
        return out;
    }

    static std::string clean_ir_label(const std::filesystem::path& p) {
        std::string s = p.stem().string();
        for (char& ch : s) if (ch == '_') ch = ' ';
        if (s.size() > 36) s.resize(36);
        return s;
    }

    void load_extra_cab_ir_folder(const char* dir_path) {
        const std::filesystem::path dir(dir_path);
        if (!std::filesystem::exists(dir) || !std::filesystem::is_directory(dir)) return;
        std::vector<std::filesystem::path> files;
        for (const auto& e : std::filesystem::directory_iterator(dir)) {
            if (e.is_regular_file() && (e.path().extension() == ".wav" || e.path().extension() == ".WAV")) {
                files.push_back(e.path());
            }
        }
        std::sort(files.begin(), files.end());
        int added = 0;
        for (const auto& f : files) {
            if (num_cabs_ >= MAX_CABS) break;
            const std::string label = clean_ir_label(f);
            bool dup = false;
            for (const auto& ex : cab_names_) {
                if (ex == label) { dup = true; break; }
            }
            if (dup) continue;
            std::vector<float> wav;
            uint32_t sr = 48000;
            if (!load_wav_mono(f.string().c_str(), wav, sr) || wav.empty()) continue;
            if (sr != 48000) wav = resample_linear(wav, sr, 48000);
            const int len = std::min(static_cast<int>(wav.size()), CabinetIrConvolver::MAX_TAPS);
            double e2 = 0.0;
            for (int k = 0; k < len; ++k) e2 += static_cast<double>(wav[k]) * wav[k];
            const float gain = (e2 > 1e-10) ? static_cast<float>(0.85 / std::sqrt(e2)) : 1.0f;
            std::memset(cab_bank_[num_cabs_], 0, sizeof(cab_bank_[num_cabs_]));
            for (int k = 0; k < len; ++k) cab_bank_[num_cabs_][k] = wav[k] * gain;
            cab_lens_[num_cabs_] = len;
            cab_names_.push_back(label);
            ++num_cabs_;
            ++added;
        }
        if (added > 0) {
            std::printf("[Pedalboard] Loaded +%d extra Cab IR WAVs from %s (total %d cabs)\n", added, dir_path, num_cabs_);
        }
    }

    void load_reverb_ir_folder(const char* dir_path) {
        const std::filesystem::path dir(dir_path);
        if (!std::filesystem::exists(dir) || !std::filesystem::is_directory(dir)) return;
        std::vector<std::filesystem::path> files;
        for (const auto& e : std::filesystem::directory_iterator(dir)) {
            if (e.is_regular_file() && (e.path().extension() == ".wav" || e.path().extension() == ".WAV")) {
                files.push_back(e.path());
            }
        }
        std::sort(files.begin(), files.end());
        Radix2FFT512 fft_prep;
        for (const auto& f : files) {
            if (static_cast<int>(reverb_ir_bank_.size()) >= MAX_REVERB_IRS) break;
            std::vector<float> wav;
            uint32_t sr = 48000;
            if (!load_wav_mono(f.string().c_str(), wav, sr) || wav.empty()) continue;
            if (sr != 48000) wav = resample_linear(wav, sr, 48000);
            PreparedReverbIr prep;
            prep.build(clean_ir_label(f), wav.data(), static_cast<int>(wav.size()), fft_prep);
            if (prep.num_samples > 0) reverb_ir_bank_.push_back(std::move(prep));
        }
    }

    inline float stereo_allpass1(float x) noexcept {
        const float d = st_ap1_[st_ap1_i_];
        const float y = -0.62f * x + d;
        st_ap1_[st_ap1_i_] = x + 0.62f * y;
        if (++st_ap1_i_ >= ST_AP1_LEN) st_ap1_i_ = 0;
        return y;
    }
    inline float stereo_allpass2(float x) noexcept {
        const float d = st_ap2_[st_ap2_i_];
        const float y = -0.58f * x + d;
        st_ap2_[st_ap2_i_] = x + 0.58f * y;
        if (++st_ap2_i_ >= ST_AP2_LEN) st_ap2_i_ = 0;
        return y;
    }

    static constexpr int ST_AP1_LEN = 389;
    static constexpr int ST_AP2_LEN = 613;
    float st_ap1_[ST_AP1_LEN] = {};
    float st_ap2_[ST_AP2_LEN] = {};
    int st_ap1_i_ = 0, st_ap2_i_ = 0;

    const ModelBundle* bundle_ = nullptr;
    FiLMProjectorEngine projector_;
    StreamingFiLMA2WaveNet amp_;
    StreamingStandardA2WaveNet ref_amp_;
    SlotDspInstance dsp_[NUM_SLOTS];
    GuitarPitchTracker tuner_tracker_;
    MasterLimiter master_limiter_;
    MasterLimiter master_limiter_r_;
    std::atomic<float> amp_auto_trim_{1.0f};
    float amp_auto_trim_s_ = 1.0f;

    // Lock-free Core-3 -> Core-2 latest-wins morph seqlock (zero <mutex>, bare-metal ready!)
    std::atomic<bool> async_morph_enabled_{false};
    std::atomic<uint32_t> morph_seq_{0u};
    uint32_t morph_applied_seq_ = 0u;
    alignas(32) float morph_req_z_[MAX_EMB_DIM] = {};
    float morph_req_trim_ = 1.0f;

    alignas(32) float cab_bank_[MAX_CABS][CabinetIrConvolver::MAX_TAPS] = {};
    int cab_lens_[MAX_CABS] = {};
    int num_cabs_ = 0;
    std::vector<std::string> cab_names_;
    std::vector<PreparedReverbIr> reverb_ir_bank_;
};

} // namespace nam3
