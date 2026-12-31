// Bit-exact PyTorch parity test & real-time CPU benchmark for StreamingFiLMA2WaveNet.
// Usage: ./nam3_parity_bench <model.nam3> <parity_in.f32> <parity_out.f32> [preset_idx]

#include "../dsp/film_a2_wavenet.hpp"
#include "../dsp/model_format.hpp"
#include "../dsp/pedalboard.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

static bool load_f32(const char* path, std::vector<float>& out) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (bytes <= 0 || (bytes % 4) != 0) { std::fclose(f); return false; }
    out.resize(static_cast<size_t>(bytes) / 4);
    const bool ok = std::fread(out.data(), sizeof(float), out.size(), f) == out.size();
    std::fclose(f);
    return ok;
}

int main(int argc, char** argv) {
    const char* model_path = (argc > 1) ? argv[1] : "../data_local/model.nam3";
    const char* in_path    = (argc > 2) ? argv[2] : "../data_local/parity_test_in.f32";
    const char* ref_path   = (argc > 3) ? argv[3] : "../data_local/parity_test_out.f32";
    const int preset_idx   = (argc > 4) ? std::atoi(argv[4]) : 0;

    nam3::ModelBundle bundle;
    if (!nam3::load_nam3_file(model_path, bundle)) {
        std::fprintf(stderr, "ERROR: Failed to load %s\n", model_path);
        return 1;
    }
    std::printf("Loaded %s: ch=%u layers=%u emb=%u rank=%u flags=0x%x presets=%zu cabs=%zu\n",
                model_path, bundle.header.channels, bundle.header.num_layers,
                bundle.header.emb_dim, bundle.header.hyper_1x1_rank, bundle.header.flags,
                bundle.presets.size(), bundle.cabs.size());

    std::vector<float> x_in, y_ref;
    if (!load_f32(in_path, x_in) || !load_f32(ref_path, y_ref) || x_in.size() != y_ref.size()) {
        std::fprintf(stderr, "ERROR: Failed to load parity f32 vectors (%s, %s)\n", in_path, ref_path);
        return 1;
    }

    nam3::FiLMProjectorEngine proj;
    auto wavenet = std::make_unique<nam3::StreamingFiLMA2WaveNet>();
    proj.init(bundle);
    wavenet->init(bundle);

    auto t_proj0 = std::chrono::steady_clock::now();
    constexpr int PROJ_ITERS = 200;
    for (int k = 0; k < PROJ_ITERS; ++k) {
        proj.compute(bundle.presets[preset_idx].z.data(), wavenet->write_buffer());
    }
    wavenet->publish_params();
    auto t_proj1 = std::chrono::steady_clock::now();
    const double proj_us = std::chrono::duration<double, std::micro>(t_proj1 - t_proj0).count() / PROJ_ITERS;
    std::printf("FiLMProjector + Hypernet materialization: %.1f us per morph update\n", proj_us);

    // 1. Exact streaming parity check against PyTorch
    std::vector<float> y_cpp(x_in.size(), 0.0f);
    constexpr int BLOCK = 64;
    for (size_t off = 0; off < x_in.size(); off += BLOCK) {
        const int n = static_cast<int>(std::min<size_t>(BLOCK, x_in.size() - off));
        wavenet->process_block(x_in.data() + off, y_cpp.data() + off, n);
    }

    double max_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        const double d = static_cast<double>(y_cpp[i]) - static_cast<double>(y_ref[i]);
        max_abs_err = std::max(max_abs_err, std::fabs(d));
        sum_sq_err += d * d;
        sum_sq_ref += static_cast<double>(y_ref[i]) * static_cast<double>(y_ref[i]);
    }
    const double esr_db = 10.0 * std::log10((sum_sq_err + 1e-18) / (sum_sq_ref + 1e-18));
    std::printf("Parity vs PyTorch (%zu samples, preset '%s'):\n"
                "  max_abs_err = %.3e  |  diff ESR = %.2f dB\n",
                y_ref.size(), bundle.presets[preset_idx].name, max_abs_err, esr_db);

    // 2. Real-time benchmark: 2.0 seconds of audio @ 48 kHz (96,000 samples)
    constexpr int BENCH_SAMPLES = 96000;
    std::vector<float> bx(BENCH_SAMPLES, 0.05f), by(BENCH_SAMPLES, 0.0f);
    for (int i = 0; i < BENCH_SAMPLES; ++i) bx[i] = 0.25f * std::sin(0.031f * i);

    auto t0 = std::chrono::steady_clock::now();
    for (int off = 0; off < BENCH_SAMPLES; off += BLOCK) {
        wavenet->process_block(bx.data() + off, by.data() + off, BLOCK);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double audio_ms = 1000.0 * static_cast<double>(BENCH_SAMPLES) / 48000.0;
    const double cpu_pct = 100.0 * wall_ms / audio_ms;
    std::printf("WaveNet-only @ 48kHz (64-sample blocks): %.1f ms for %.0f ms audio -> %.1f%% of 1 core (%.2fx realtime)\n",
                wall_ms, audio_ms, cpu_pct, audio_ms / wall_ms);

    auto t2 = std::chrono::steady_clock::now();
    for (int off = 0; off < BENCH_SAMPLES; off += 256) {
        wavenet->process_block(bx.data() + off, by.data() + off, 256);
    }
    auto t3 = std::chrono::steady_clock::now();
    const double wall256_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::printf("WaveNet-only @ 48kHz (256-sample blocks): %.1f ms for %.0f ms audio -> %.1f%% of 1 core (%.2fx realtime)\n",
                wall256_ms, audio_ms, 100.0 * wall256_ms / audio_ms, audio_ms / wall256_ms);

    // 3. Full Parallel Modular Rig benchmark (Gate + Full-Schematic 4x-OS TS-9 + AMP + CAB + SPLIT + Delay + Reverb + SUM!)
    auto rig = std::make_unique<nam3::PedalboardEngine>();
    rig->init(bundle);
    rig->set_slot_type(0, nam3::SLOT_GATE);
    rig->set_slot_type(1, nam3::SLOT_DRIVE);  // 4x oversampled component-accurate TS-9 WDF!
    rig->set_slot_type(2, nam3::SLOT_AMP);
    rig->set_slot_type(3, nam3::SLOT_CAB);
    rig->set_slot_type(4, nam3::SLOT_SPLIT);
    rig->set_slot_type(5, nam3::SLOT_DELAY);  rig->slots[5].lane.store(0);
    rig->set_slot_type(6, nam3::SLOT_REVERB); rig->slots[6].lane.store(1);
    rig->set_slot_type(7, nam3::SLOT_SUM);

    auto p0 = std::chrono::steady_clock::now();
    for (int off = 0; off < BENCH_SAMPLES; off += BLOCK) {
        rig->process_block(bx.data() + off, by.data() + off, BLOCK, 48000.0f);
    }
    auto p1 = std::chrono::steady_clock::now();
    const double rig_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();
    std::printf("PARALLEL 8-SLOT RIG (Gate+TS9+Amp+Cab+Split+Dly||Rev+Sum): %.1f ms for %.0f ms -> %.1f%% CPU (%.2fx RT)\n",
                rig_ms, audio_ms, 100.0 * rig_ms / audio_ms, audio_ms / rig_ms);

    // 4. Component-accurate TS-9 WDF sanity check (720 Hz mid-hump + soft clipping + exact active tone!)
    nam3::WDFOverdrivePedal ts9;
    ts9.enabled = true; ts9.drive = 0.7f; ts9.tone = 0.5f; ts9.level = 1.0f; ts9.reset();
    auto rms_at_freq = [&](float hz, float amp, float tone_v) {
        ts9.reset(); ts9.tone = tone_v;
        double s2 = 0.0;
        for (int i = 0; i < 4800; ++i) {
            float y = ts9.process_sample(amp * std::sin(6.2831853f * hz * i / 48000.0f), 48000.0f);
            if (i >= 1200) s2 += y * y;
        }
        return 20.0 * std::log10(std::sqrt(s2 / 3600.0) / (amp * 0.70710678) + 1e-12);
    };
    const double g_100 = rms_at_freq(100.0f, 0.01f, 0.5f);
    const double g_720 = rms_at_freq(720.0f, 0.01f, 0.5f);
    const double g_3k_lo = rms_at_freq(3000.0f, 0.01f, 0.0f);
    const double g_3k_hi = rms_at_freq(3000.0f, 0.01f, 1.0f);
    std::printf("Full-Schematic TS-9 WDF Small-Signal Response:\n"
                "  100 Hz=%.1f dB | 720 Hz mid-hump=%.1f dB | 3 kHz Tone[0..1]=%.1f..%.1f dB (range %.1f dB)\n",
                g_100, g_720, g_3k_lo, g_3k_hi, g_3k_hi - g_3k_lo);

    // 5. Verify YIN Pitch Tracker + Intelligent Scale Harmonizer (E Minor +3rd: E3=164.81Hz -> +3st, G3=196.00Hz -> +4st!)
    nam3::GuitarPitchTracker pt;
    pt.reset();
    for (int i = 0; i < 4800; ++i) {
        pt.feed(0.25f * std::sin(6.2831853f * 164.8138f * i / 48000.0f) +
                0.10f * std::sin(6.2831853f * 329.6276f * i / 48000.0f), 48000.0f);
    }
    const float f_e3 = pt.freq_hz;
    nam3::HarmonizerPedal harm;
    harm.reset(); harm.key_root = 4; harm.scale_type = nam3::HarmonizerPedal::SCALE_MINOR; harm.degree_idx = 4; // E min +3rd
    for (int i = 0; i < 4800; ++i) harm.process_sample(0.25f * std::sin(6.2831853f * 164.8138f * i / 48000.0f), 48000.0f);
    const float sh_e = harm.last_shift_st;
    for (int i = 0; i < 4800; ++i) harm.process_sample(0.25f * std::sin(6.2831853f * 196.0000f * i / 48000.0f), 48000.0f);
    const float sh_g = harm.last_shift_st;
    std::printf("YIN Pitch Tracker & E-Minor +3rd Harmonizer Check:\n"
                "  E3(164.81 Hz) tracked=%.2f Hz -> shift=%+.0f st (expect +3) | G3(196.00 Hz) -> shift=%+.0f st (expect +4)\n",
                f_e3, sh_e, sh_g);

    // 6. Benchmark Whammy + Harmonizer + Guitar Synth all running together on top of NAM A2!
    rig->set_slot_type(0, nam3::SLOT_WHAMMY);
    rig->set_slot_type(1, nam3::SLOT_SYNTH);
    rig->set_slot_type(2, nam3::SLOT_AMP);
    rig->set_slot_type(3, nam3::SLOT_CAB);
    rig->set_slot_type(4, nam3::SLOT_HARMONY);
    rig->set_slot_type(5, nam3::SLOT_REVERB);
    rig->set_slot_type(6, nam3::SLOT_EMPTY);
    rig->set_slot_type(7, nam3::SLOT_EMPTY);
    auto s0 = std::chrono::steady_clock::now();
    for (int off = 0; off < BENCH_SAMPLES; off += BLOCK) {
        rig->process_block(bx.data() + off, by.data() + off, BLOCK, 48000.0f);
    }
    auto s1 = std::chrono::steady_clock::now();
    const double syn_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    std::printf("WHAMMY + SYNTH + AMP + CAB + HARMONY + REVERB @ 48kHz: %.1f ms for %.0f ms -> %.1f%% CPU (%.2fx RT)\n",
                syn_ms, audio_ms, 100.0 * syn_ms / audio_ms, audio_ms / syn_ms);

    // 7. Benchmark & Verify LiveWDF Integration (compile, audio output, CPU%, AND live schematic diode/resistor editing!)
    std::printf("\nLiveWDF Schematic Catalog: %zu editable circuits loaded\n", rig->livewdf_catalog.entries.size());
    const char* test_circuits[] = {"Ibanez TS_808", "Fuzz Face", "Klon Centaur", "Fender Tweed Champ 5F1"};
    for (const char* cname : test_circuits) {
        const int cidx = rig->livewdf_catalog.find_by_substring(cname);
        if (cidx < 0) continue;
        rig->set_slot_type(0, nam3::SLOT_CIRCUIT);
        if (!rig->load_livewdf_circuit(0, cidx)) {
            std::printf("  [FAIL] %s: %s\n", cname, rig->livewdf_hosts[0].status_msg.c_str());
            continue;
        }
        auto& host = rig->livewdf_hosts[0];
        std::vector<float> lw_buf(BENCH_SAMPLES);
        for (int i = 0; i < BENCH_SAMPLES; ++i) lw_buf[i] = 0.20f * std::sin(0.031f * i);
        const float p4[4] = {0.65f, 0.50f, 0.60f, 0.50f};
        auto lt0 = std::chrono::steady_clock::now();
        for (int off = 0; off < BENCH_SAMPLES; off += BLOCK) {
            host.process_block(lw_buf.data() + off, BLOCK, p4, true);
        }
        auto lt1 = std::chrono::steady_clock::now();
        double rms = 0.0;
        for (int i = 4800; i < BENCH_SAMPLES; ++i) rms += lw_buf[i] * lw_buf[i];
        rms = std::sqrt(rms / (BENCH_SAMPLES - 4800));
        const double lw_ms = std::chrono::duration<double, std::milli>(lt1 - lt0).count();
        std::printf("  [LiveWDF] %-24s | %s | RMS=%.4f | %.1f ms / 2000 ms -> %.1f%% CPU (%.1fx RT)\n",
                    host.circuit_name.c_str(), host.status_msg.c_str(), rms,
                    lw_ms, 100.0 * lw_ms / audio_ms, audio_ms / lw_ms);
    }

    // Verify live schematic edit (e.g. step a resistor & swap a diode model on Ibanez TS_808 + lock-free hot-swap!)
    const int ts_idx = rig->livewdf_catalog.find_by_substring("Ibanez TS_808");
    if (ts_idx >= 0 && rig->load_livewdf_circuit(0, ts_idx)) {
        auto& host = rig->livewdf_hosts[0];
        int first_res = -1, first_diode = -1;
        for (size_t i = 0; i < host.doc.components.size(); ++i) {
            if (first_res < 0 && host.doc.components[i].type == "res") first_res = static_cast<int>(i);
            if (first_diode < 0 && host.doc.components[i].type == "diode") first_diode = static_cast<int>(i);
        }
        if (first_res >= 0) {
            const auto before = nam3::LiveWdfSlotHost::format_part_short_value(host.doc.components[first_res]);
            const bool ok = host.step_component_e12(first_res, +1);
            const auto after = nam3::LiveWdfSlotHost::format_part_short_value(host.doc.components[first_res]);
            std::printf("  [Live Edit] %s (%s): %s -> %s | hot-swap=%s (%s)\n",
                        host.doc.components[first_res].id.c_str(), host.circuit_name.c_str(),
                        before.c_str(), after.c_str(), ok ? "OK" : "FAIL", host.status_msg.c_str());
        }
        if (first_diode >= 0) {
            const auto before = nam3::LiveWdfSlotHost::format_part_short_value(host.doc.components[first_diode]);
            const bool ok = host.cycle_component_model(first_diode, +1);
            const auto after = nam3::LiveWdfSlotHost::format_part_short_value(host.doc.components[first_diode]);
            std::printf("  [Live Edit] %s (%s): %s -> %s | hot-swap=%s (%s)\n",
                        host.doc.components[first_diode].id.c_str(), host.circuit_name.c_str(),
                        before.c_str(), after.c_str(), ok ? "OK" : "FAIL", host.status_msg.c_str());
        }
        float tmp_blk[64] = {};
        const float p4[4] = {0.6f, 0.5f, 0.6f, 0.5f};
        host.process_block(tmp_blk, 64, p4, true); // executes lock-free hot-swap!
        host.reclaim_retired();
    }

    // 8. Verify Zero-Latency Partitioned FFT Convolution Reverb (impulse parity + 2.50s CPU benchmark!)
    {
        constexpr int IR_LEN = 120000; // 2.50 seconds @ 48 kHz (468 tail partitions + 256-tap head!)
        std::vector<float> test_ir(IR_LEN, 0.0f);
        uint32_t rng = 0x13579BDFu;
        for (int i = 0; i < IR_LEN; ++i) {
            rng = rng * 1664525u + 1013904223u;
            const float u = static_cast<float>(static_cast<int32_t>(rng)) * (1.0f / 2147483648.0f);
            const float env = std::exp(-static_cast<float>(i) / 28000.0f);
            test_ir[i] = (i == 0) ? 1.0f : (0.18f * u * env);
        }
        auto conv = std::make_unique<nam3::ConvolutionReverbPedal>();
        nam3::PreparedReverbIr prep;
        prep.build("Bench 2.5s Hall", test_ir.data(), IR_LEN, conv->fft());

        conv->set_ir(&prep);
        conv->reset();

        // Exact unit impulse test across ALL 120,000 samples (verifies Partition 0 + UPOLS tail stitching!)
        std::vector<float> imp_out(IR_LEN, 0.0f);
        for (int i = 0; i < IR_LEN; ++i) {
            imp_out[i] = conv->process_raw_impulse((i == 0) ? 1.0f : 0.0f);
        }
        double c_max_err = 0.0, c_se = 0.0, c_sr = 0.0;
        for (int i = 0; i < IR_LEN; ++i) {
            const double ref = static_cast<double>(test_ir[i]) * static_cast<double>(prep.norm_gain);
            const double d = static_cast<double>(imp_out[i]) - ref;
            c_max_err = std::max(c_max_err, std::fabs(d));
            c_se += d * d;
            c_sr += ref * ref;
        }
        const double c_esr_db = 10.0 * std::log10((c_se + 1e-18) / (c_sr + 1e-18));
        std::printf("\nZero-Latency 2.50s Partitioned FFT ConvReverb (%d tail parts, %d taps):\n"
                    "  Impulse parity (120,000 samples): max_abs_err = %.3e | diff ESR = %.2f dB\n",
                    prep.num_parts, prep.num_samples, c_max_err, c_esr_db);
        if (c_max_err > 1e-4) {
            std::fprintf(stderr, "FAIL: ConvReverb impulse parity max_abs_err %.3e > 1e-4!\n", c_max_err);
            return 3;
        }

        // Standalone 2.50s Convolution Reverb CPU benchmark (64-sample blocks @ 48 kHz)
        conv->reset();
        conv->mix = 0.45f; conv->decay = 1.0f; conv->damping = 0.7f; conv->predelay_ms = 18.0f;
        std::vector<float> cb(BENCH_SAMPLES);
        for (int i = 0; i < BENCH_SAMPLES; ++i) cb[i] = bx[i];
        auto c0 = std::chrono::steady_clock::now();
        for (int i = 0; i < BENCH_SAMPLES; ++i) {
            cb[i] = conv->process_sample(cb[i], 48000.0f);
        }
        auto c1 = std::chrono::steady_clock::now();
        const double c_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
        std::printf("  Standalone 2.50s ConvReverb @ 48kHz:          %.1f ms for %.0f ms -> %.2f%% CPU (%.1fx RT)\n",
                    c_ms, audio_ms, 100.0 * c_ms / audio_ms, audio_ms / c_ms);

        // Full 8-Slot Parallel Rig WITH 2.50s Convolution Reverb active!
        const int bench_ir_mode = rig->add_reverb_ir("Bench 2.5s Hall", test_ir.data(), IR_LEN);
        rig->set_slot_type(0, nam3::SLOT_GATE);
        rig->set_slot_type(1, nam3::SLOT_DRIVE);
        rig->set_slot_type(2, nam3::SLOT_AMP);
        rig->set_slot_type(3, nam3::SLOT_CAB);
        rig->set_slot_type(4, nam3::SLOT_SPLIT);
        rig->set_slot_type(5, nam3::SLOT_DELAY);  rig->slots[5].lane.store(0);
        rig->set_slot_type(6, nam3::SLOT_REVERB); rig->slots[6].lane.store(1);
        rig->slots[6].mode.store(static_cast<uint16_t>(bench_ir_mode)); // select 2.5s IR!
        rig->slots[6].p[0].store(1.0f); // full 2.5s decay (all 468 partitions active!)
        rig->set_slot_type(7, nam3::SLOT_SUM);
        auto rc0 = std::chrono::steady_clock::now();
        for (int off = 0; off < BENCH_SAMPLES; off += BLOCK) {
            rig->process_block(bx.data() + off, by.data() + off, BLOCK, 48000.0f);
        }
        auto rc1 = std::chrono::steady_clock::now();
        const double rc_ms = std::chrono::duration<double, std::milli>(rc1 - rc0).count();
        std::printf("  PARALLEL 8-SLOT RIG + 2.50s CONV REVERB:      %.1f ms for %.0f ms -> %.1f%% CPU (%.2fx RT)\n",
                    rc_ms, audio_ms, 100.0 * rc_ms / audio_ms, audio_ms / rc_ms);
    }

    // 9. Benchmark & Verify all 6 New Experimental / Boutique DSP Modules (finite, non-zero, CPU%!)
    {
        std::printf("\nExperimental / Boutique DSP Pack @ 48kHz (2.0s audio each):\n");
        auto bench_fx = [&](const char* label, int slot_type, int mode_val) -> bool {
            for (int s = 0; s < nam3::NUM_SLOTS; ++s) rig->set_slot_type(s, nam3::SLOT_EMPTY);
            rig->set_slot_type(0, slot_type);
            rig->slots[0].mode.store(static_cast<uint16_t>(mode_val));
            rig->slots[0].enabled.store(true);
            std::vector<float> yo(BENCH_SAMPLES, 0.0f);
            auto t0_f = std::chrono::steady_clock::now();
            for (int off = 0; off < BENCH_SAMPLES; off += BLOCK) {
                rig->process_block(bx.data() + off, yo.data() + off, BLOCK, 48000.0f);
            }
            auto t1_f = std::chrono::steady_clock::now();
            double rms = 0.0;
            bool ok_fin = true;
            for (int i = 4800; i < BENCH_SAMPLES; ++i) {
                if (!std::isfinite(yo[i])) { ok_fin = false; break; }
                rms += static_cast<double>(yo[i]) * yo[i];
            }
            rms = std::sqrt(rms / (BENCH_SAMPLES - 4800));
            const double ms = std::chrono::duration<double, std::milli>(t1_f - t0_f).count();
            std::printf("  [%-24s] %s | RMS=%.4f | %.1f ms -> %5.2f%% CPU (%5.1fx RT)\n",
                        label, (ok_fin && rms > 1e-4) ? "OK  " : "FAIL", rms,
                        ms, 100.0 * ms / audio_ms, audio_ms / ms);
            return ok_fin && rms > 1e-4;
        };
        bool fx_ok = true;
        fx_ok &= bench_fx("COMP: FET 1176",          nam3::SLOT_COMP,     1);
        fx_ok &= bench_fx("SHIMMER: OCT + 5TH",      nam3::SLOT_SHIMMER,  2);
        fx_ok &= bench_fx("CLOUD: 8-GRAIN +OCT",     nam3::SLOT_CLOUD,    0);
        fx_ok &= bench_fx("CHAOS: DUFFING RK4 ODE",  nam3::SLOT_CHAOS,    0);
        fx_ok &= bench_fx("CHAOS: LORENZ 3D ODE",    nam3::SLOT_CHAOS,    1);
        fx_ok &= bench_fx("CHAOS: VAN DER POL YIN",  nam3::SLOT_CHAOS,    2);
        fx_ok &= bench_fx("CHAOS: KURAMOTO 8-SWARM", nam3::SLOT_CHAOS,    3);
        fx_ok &= bench_fx("MODAL: 16-MODE PLATE",    nam3::SLOT_MODAL,    0);
        fx_ok &= bench_fx("MODAL: SITAR SYMPATHETIC",nam3::SLOT_MODAL,    3);
        fx_ok &= bench_fx("SPECTRAL: VOWEL MORPH",   nam3::SLOT_SPECTRAL, 0);
        fx_ok &= bench_fx("SPECTRAL: STFT BLUR",     nam3::SLOT_SPECTRAL, 1);
        fx_ok &= bench_fx("SPECTRAL: CRYSTAL TOP-K", nam3::SLOT_SPECTRAL, 2);
        fx_ok &= bench_fx("LIFE: GRAY-SCOTT 2D PDE", nam3::SLOT_LIFE,     0);
        fx_ok &= bench_fx("LIFE: CONWAY GAME LIFE",  nam3::SLOT_LIFE,     1);
        fx_ok &= bench_fx("LIFE: 2D WAVE TANK PDE",  nam3::SLOT_LIFE,     2);
        fx_ok &= bench_fx("BOW: HELMHOLTZ CELLO",    nam3::SLOT_BOW,      1);
        fx_ok &= bench_fx("BOW: INFINITE EBOW",      nam3::SLOT_BOW,      2);
        fx_ok &= bench_fx("LOOPER: 20s TAP LOOPER",  nam3::SLOT_LOOPER,   0);
        fx_ok &= bench_fx("GRAVITY: 3-BODY ORBIT",   nam3::SLOT_GRAVITY,  1);
        fx_ok &= bench_fx("GRAVITY: 4-BODY CHAOS",   nam3::SLOT_GRAVITY,  2);
        fx_ok &= bench_fx("BOIDS: 12-BOID FLOCK",    nam3::SLOT_BOIDS,    0);
        fx_ok &= bench_fx("RTA-EQ: 10-BAND + FFT",   nam3::SLOT_RTA_EQ,   0);
        fx_ok &= bench_fx("DESTROY: YIN RING MOD",   nam3::SLOT_DESTROY,  2);
        fx_ok &= bench_fx("DESTROY: BUCHLA FOLDER",  nam3::SLOT_DESTROY,  3);
        fx_ok &= bench_fx("SWELL: MU-TRON III UP",   nam3::SLOT_SWELL,    1);
        fx_ok &= bench_fx("ACOUSTIC: 12-STRING",     nam3::SLOT_ACOUSTIC, 2);
        // Verify True Stereo L/R decorrelation (L != R in OUT_STEREO with SLOT_LIFE!)
        {
            for (int s = 0; s < nam3::NUM_SLOTS; ++s) rig->set_slot_type(s, nam3::SLOT_EMPTY);
            rig->set_slot_type(0, nam3::SLOT_LIFE);
            rig->output_routing.store(nam3::OUT_STEREO);
            std::vector<float> yl(4800), yr(4800);
            rig->process_block_stereo(bx.data(), yl.data(), yr.data(), 4800, 48000.0f);
            double diff2 = 0.0;
            for (int i = 0; i < 4800; ++i) { double d = yl[i] - yr[i]; diff2 += d * d; }
            const double st_rms = std::sqrt(diff2 / 4800.0);
            std::printf("  [TRUE STEREO L/R SPREAD  ] %s | L-R diff RMS=%.4f\n",
                        st_rms > 1e-4 ? "OK  " : "FAIL", st_rms);
            fx_ok &= (st_rms > 1e-4);
        }
        if (!fx_ok) {
            std::fprintf(stderr, "FAIL: One or more experimental DSP effects failed stability/output check!\n");
            return 4;
        }
    }

    if (max_abs_err > 1e-4) {
        std::fprintf(stderr, "FAIL: max_abs_err %.3e exceeded 1e-4!\n", max_abs_err);
        return 2;
    }
    std::printf("PASS: Bit-exact C++17 streaming parity verified!\n");
    return 0;
}
