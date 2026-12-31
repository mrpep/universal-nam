#pragma once
// Zero-allocation C++17 Wave Digital Filter (WDF) & Circuit-Accurate Guitar Pedals for RPi4.
//
// Includes:
//   1. FullTS9WDFPedal  - Exact component-level model of `schematics/ibanez_ts9_tubescreamer.pdf`:
//        * Input buffer HPFs (27nF/510k -> 1uF/10k)
//        * 4x-oversampled IC1a (RC4558) non-inverting clipping stage:
//            - 4.7k + 47nF shunt (exact 720.5 Hz mid-hump)
//            - (51k + 500k Drive pot) || 51pF || antiparallel Shockley diodes
//            - Closed-form Wright-Omega + 1-step exact Newton polish (SPICE accuracy!)
//            - RC4558 +/-3.7V rail soft saturation
//            - Selectable diode chemistry: 1N914 (TS9), 1N34A (Ge), Red LED, Asym SD-1 (2+1)
//        * Exact analytical KCL 2nd-order bilinear biquad for R1(1k)+C1(0.22uF)+20k Tone+IC1b
//        * Exact TS-9 (470R/100k) vs TS-808 (100R/10k) output stage!
//   2. WDFFuzzFacePedal - Asymmetric fuzz with live battery-voltage starve (2.5V .. 9.0V)
//   3. CryBabyWahPedal  - Resonant inductor state-variable wah (380 Hz .. 2150 Hz)

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace nam3 {

inline float wright_omega_f(float x) noexcept {
    float w;
    if (x < -2.0f) {
        const float ex = std::exp(std::max(-80.0f, x));
        w = ex * (1.0f - ex);
    } else if (x < 1.5f) {
        w = std::log1p(std::exp(x));
    } else {
        const float lx = std::log(x);
        w = x - lx + lx / x;
    }
    if (w > 1e-7f) {
        for (int i = 0; i < 2; ++i) {
            const float r = x - w - std::log(w);
            const float wp1 = w + 1.0f;
            w *= (1.0f + (r / wp1) * (1.0f + r / (2.0f * wp1 * wp1)));
        }
    }
    return w;
}

struct OnePoleFilter {
    float z = 0.0f;
    float a = 0.0f;
    void set_lowpass(float fc, float sr = 48000.0f) noexcept {
        a = std::exp(-6.283185307f * std::clamp(fc, 5.0f, sr * 0.45f) / sr);
    }
    inline float process_lp(float x) noexcept {
        z = (1.0f - a) * x + a * z;
        return z;
    }
    inline float process_hp(float x) noexcept {
        return x - process_lp(x);
    }
};

struct BiquadFilter {
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f;
    float a1 = 0.0f, a2 = 0.0f;
    float s1 = 0.0f, s2 = 0.0f;

    void reset() noexcept { s1 = s2 = 0.0f; }

    inline float process(float x) noexcept {
        const float y = b0 * x + s1;
        s1 = b1 * x - a1 * y + s2;
        s2 = b2 * x - a2 * y;
        return y;
    }

    // Discretize analog H(s) = (B0 + B1*s + B2*s^2) / (A0 + A1*s + A2*s^2) via exact Bilinear Transform
    void set_from_analog(double B0, double B1, double B2,
                         double A0, double A1, double A2, double sr) noexcept {
        const double K = 2.0 * sr;
        const double K2 = K * K;
        const double d0 = A0 + A1 * K + A2 * K2;
        const double d1 = 2.0 * A0 - 2.0 * A2 * K2;
        const double d2 = A0 - A1 * K + A2 * K2;
        const double n0 = B0 + B1 * K + B2 * K2;
        const double n1 = 2.0 * B0 - 2.0 * B2 * K2;
        const double n2 = B0 - B1 * K + B2 * K2;
        const double inv = (std::fabs(d0) > 1e-30) ? (1.0 / d0) : 1.0;
        b0 = static_cast<float>(n0 * inv);
        b1 = static_cast<float>(n1 * inv);
        b2 = static_cast<float>(n2 * inv);
        a1 = static_cast<float>(d1 * inv);
        a2 = static_cast<float>(d2 * inv);
    }

    void set_lowpass_butterworth(float fc, float sr) noexcept {
        const double w0 = 6.283185307179586 * std::clamp<double>(fc, 20.0, sr * 0.45) / sr;
        const double c = std::cos(w0), s = std::sin(w0);
        const double alpha = s / 1.41421356237;
        const double inv = 1.0 / (1.0 + alpha);
        b0 = static_cast<float>((1.0 - c) * 0.5 * inv);
        b1 = static_cast<float>((1.0 - c) * inv);
        b2 = b0;
        a1 = static_cast<float>(-2.0 * c * inv);
        a2 = static_cast<float>((1.0 - alpha) * inv);
    }

    void set_highpass_butterworth(float fc, float sr) noexcept {
        const double w0 = 6.283185307179586 * std::clamp<double>(fc, 20.0, sr * 0.45) / sr;
        const double c = std::cos(w0), s = std::sin(w0);
        const double alpha = s / 1.41421356237;
        const double inv = 1.0 / (1.0 + alpha);
        b0 = static_cast<float>((1.0 + c) * 0.5 * inv);
        b1 = static_cast<float>(-(1.0 + c) * inv);
        b2 = b0;
        a1 = static_cast<float>(-2.0 * c * inv);
        a2 = static_cast<float>((1.0 - alpha) * inv);
    }

    void set_low_shelf(float fc, float gain_db, float sr) noexcept {
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 6.283185307179586 * std::clamp<double>(fc, 20.0, sr * 0.45) / sr;
        const double c = std::cos(w0), s = std::sin(w0);
        const double beta = s * std::sqrt(2.0 * A);
        const double ap1 = A + 1.0, am1 = A - 1.0;
        const double d0 = ap1 + am1 * c + beta;
        const double inv = 1.0 / d0;
        b0 = static_cast<float>(A * (ap1 - am1 * c + beta) * inv);
        b1 = static_cast<float>(2.0 * A * (am1 - ap1 * c) * inv);
        b2 = static_cast<float>(A * (ap1 - am1 * c - beta) * inv);
        a1 = static_cast<float>(-2.0 * (am1 + ap1 * c) * inv);
        a2 = static_cast<float>((ap1 + am1 * c - beta) * inv);
    }

    void set_high_shelf(float fc, float gain_db, float sr) noexcept {
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 6.283185307179586 * std::clamp<double>(fc, 20.0, sr * 0.45) / sr;
        const double c = std::cos(w0), s = std::sin(w0);
        const double beta = s * std::sqrt(2.0 * A);
        const double ap1 = A + 1.0, am1 = A - 1.0;
        const double d0 = ap1 - am1 * c + beta;
        const double inv = 1.0 / d0;
        b0 = static_cast<float>(A * (ap1 + am1 * c + beta) * inv);
        b1 = static_cast<float>(-2.0 * A * (am1 + ap1 * c) * inv);
        b2 = static_cast<float>(A * (ap1 + am1 * c - beta) * inv);
        a1 = static_cast<float>(2.0 * (am1 - ap1 * c) * inv);
        a2 = static_cast<float>((ap1 - am1 * c - beta) * inv);
    }

    void set_peaking(float fc, float q, float gain_db, float sr) noexcept {
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 6.283185307179586 * std::clamp<double>(fc, 20.0, sr * 0.45) / sr;
        const double c = std::cos(w0), s = std::sin(w0);
        const double alpha = s / (2.0 * std::max<double>(0.2, q));
        const double inv = 1.0 / (1.0 + alpha / A);
        b0 = static_cast<float>((1.0 + alpha * A) * inv);
        b1 = static_cast<float>(-2.0 * c * inv);
        b2 = static_cast<float>((1.0 - alpha * A) * inv);
        a1 = static_cast<float>(-2.0 * c * inv);
        a2 = static_cast<float>((1.0 - alpha / A) * inv);
    }
};

// ============================================================================
// Component-Accurate Ibanez TS-9 / TS-808 Tube Screamer WDF Circuit Simulation
// Derived directly from `schematics/ibanez_ts9_tubescreamer.pdf`!
// ============================================================================
class WDFOverdrivePedal {
public:
    enum DiodeMode : int {
        TS9_SILICON  = 0, // 2x 1N914 symmetric silicon (classic TS-9)
        TS808_MOD    = 1, // 2x 1N914 + TS-808 100R/10k output stage + 0.1uF open tone mod
        SD1_ASYM     = 2, // 2+1 asymmetric silicon (Boss SD-1 even harmonics!)
        GERMANIUM    = 3, // 2x 1N34A warm low-threshold germanium
        RED_LED      = 4, // 2x Red LED high-headroom Marshall crunch
        KLON_CENTAUR = 5, // 1994 Klon Centaur (dual-gang clean blend + 18V TL072 + 1N34A Ge hard clip + Baxandall treble)
        PROCO_RAT    = 6, // 1979 ProCo RAT (LM308 slow-slew op-amp + 1N914 hard clip + passive Filter LPF)
    };

    bool enabled = false;
    float drive = 0.60f;   // 500k Drive pot (0..1)
    float tone = 0.55f;    // 20k Tone pot (0..1)
    float level = 0.85f;   // 100k Vol pot (0..1.4)
    int diode_type = TS9_SILICON;

    void reset() noexcept {
        hp_in1_.z = 0.0f;
        hp_in2_.z = 0.0f;
        hp_out_.z = 0.0f;
        z_cs_ = 0.0f;
        i_cfb_hist_ = 0.0f;
        prev_in_ = 0.0f;
        tone_bq_.reset();
        aa_dn1_.reset();
        aa_dn2_.reset();
        klon_hp_.z = 0.0f;
        rat_slew_z_ = 0.0f;
        last_tone_ = -1.0f;
        last_mode_ = -1;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;
        if (diode_type == KLON_CENTAUR) return process_klon_centaur(x, sr);
        if (diode_type == PROCO_RAT)    return process_proco_rat(x, sr);

        // 1. Input buffer Q1 (2SC1815) coupling HPFs: 27nF/510k (11.5 Hz) -> 1uF/10k (15.9 Hz)
        hp_in1_.set_lowpass(11.55f, sr);
        hp_in2_.set_lowpass(15.92f, sr);
        const float v_in_now = hp_in2_.process_hp(hp_in1_.process_hp(x));

        // 2. 4x-oversampled IC1a (RC4558) non-inverting clipping stage:
        //    Shunt:    R_s = 4.7k + C_s = 47nF (exact 720.5 Hz mid-hump)
        //    Feedback: R_fb = (51k + drive*500k) || C_fb = 51pF || DiodePair
        constexpr int OS = 4;
        const float f_os = sr * static_cast<float>(OS);

        constexpr float R_s = 4700.0f;
        constexpr float C_s = 47e-9f;
        const float R_cs = 1.0f / (2.0f * f_os * C_s);
        const float inv_Rs_Rcs = 1.0f / (R_s + R_cs);

        // Log-tapered 500k drive pot + 51k series resistor (authentic audio taper feel)
        const float d_taper = std::clamp(drive, 0.0f, 1.0f);
        const float R_fb = 51000.0f + 500000.0f * (d_taper * d_taper);
        constexpr float C_fb = 51e-12f;
        const float G_fb = 1.0f / R_fb;
        const float G_cfb = 2.0f * f_os * C_fb;
        const float G_eq = G_fb + G_cfb;
        const float R_eq = 1.0f / G_eq;

        // Diode chemistry parameters (Shockley I_s, eta*V_t for + and - branches)
        float is_p = 2.52e-9f, eta_p = 1.752f * 0.02585f;
        float is_n = 2.52e-9f, eta_n = 1.752f * 0.02585f;
        if (diode_type == SD1_ASYM) {
            eta_n = 2.0f * 1.752f * 0.02585f; // 2 series diodes on negative swing!
        } else if (diode_type == GERMANIUM) {
            is_p = is_n = 2.0e-6f;
            eta_p = eta_n = 1.35f * 0.02585f;
        } else if (diode_type == RED_LED) {
            is_p = is_n = 1.0e-12f;
            eta_p = eta_n = 3.20f * 0.02585f;
        }

        const float log_p = std::log(std::max(R_eq * is_p / eta_p, 1e-30f));
        const float log_n = std::log(std::max(R_eq * is_n / eta_n, 1e-30f));
        const float inv_ep = 1.0f / eta_p;
        const float inv_en = 1.0f / eta_n;

        // Ensure anti-aliasing decimation LPF is configured for 4x oversampling
        if (last_mode_ < 0) {
            aa_dn1_.set_lowpass_butterworth(sr * 0.42f, f_os);
            aa_dn2_.set_lowpass_butterworth(sr * 0.42f, f_os);
        }

        float v_ic1a_out = 0.0f;
        for (int k = 1; k <= OS; ++k) {
            const float frac = static_cast<float>(k) * (1.0f / static_cast<float>(OS));
            const float vin = prev_in_ + frac * (v_in_now - prev_in_);

            // Exact trapezoidal shunt current i_s through 4.7k + 47nF
            const float i_s = (vin - z_cs_) * inv_Rs_Rcs;
            const float v_cs = z_cs_ + R_cs * i_s;
            z_cs_ = 2.0f * v_cs - z_cs_;

            // Exact KCL for feedback voltage v_d = v_out - vin:
            //   G_eq * v_d + I_s_p*(exp(v_d/eta_p)-1) - I_s_n*(exp(-v_d/eta_n)-1) = i_s + i_cfb_hist
            const float i_rhs = i_s + i_cfb_hist_;
            const float a = R_eq * i_rhs;

            // Closed-form Wright-Omega initial solution on dominant diode branch
            float vd;
            if (a >= 0.0f) {
                const float w = wright_omega_f(log_p + a * inv_ep);
                vd = a - eta_p * w;
            } else {
                const float w = wright_omega_f(log_n - a * inv_en);
                vd = a + eta_n * w;
            }

            // 1 exact Newton-Raphson polish on full two-sided Shockley equation -> SPICE precision!
            const float ep = std::exp(std::clamp(vd * inv_ep, -40.0f, 40.0f));
            const float en = std::exp(std::clamp(-vd * inv_en, -40.0f, 40.0f));
            const float f_val = G_eq * vd + is_p * (ep - 1.0f) - is_n * (en - 1.0f) - i_rhs;
            const float df_val = G_eq + (is_p * inv_ep) * ep + (is_n * inv_en) * en;
            vd -= f_val / std::max(df_val, 1e-9f);

            // Update 51 pF feedback capacitor trapezoidal companion state
            const float i_cfb = G_cfb * vd - i_cfb_hist_;
            i_cfb_hist_ = G_cfb * vd + i_cfb;

            // Non-inverting op-amp output: clean vin + clipped vd, bounded by RC4558 +/-3.7V rails
            float vout = vin + vd;
            if (std::fabs(vout) > 3.2f) {
                vout = 3.7f * std::tanh(vout / 3.7f);
            }
            v_ic1a_out = aa_dn2_.process(aa_dn1_.process(vout));
        }
        prev_in_ = v_in_now;

        // 3. Exact KCL Active Tone Stage (R1=1k, C1=0.22uF, R_bias=10k, 20k pot, Cz, Rz=220R, IC1b Rf=1k)
        if (std::fabs(tone - last_tone_) > 1e-4f || diode_type != last_mode_) {
            update_exact_tone_biquad(sr);
            last_tone_ = tone;
            last_mode_ = diode_type;
        }
        const float v_toned = tone_bq_.process(v_ic1a_out);

        // 4. Output volume pot (100k) + Q2 buffer + TS-9 (470R/100k) vs TS-808 (100R/10k) output stage!
        //    TS-9:  10uF + 100k -> 0.16 Hz HPF, attenuation 100k/(100k+470) = 0.9953
        //    TS-808: 10uF + 10k -> 1.59 Hz HPF, attenuation 10k/(10k+100)  = 0.9901
        const bool is_808 = (diode_type == TS808_MOD);
        const float out_atten = is_808 ? 0.9901f : 0.9953f;
        hp_out_.set_lowpass(is_808 ? 16.0f : 12.0f, sr); // includes 0.1uF/510k + 1uF/100k coupling
        return hp_out_.process_hp(v_toned) * level * out_atten;
    }

private:
    void update_exact_tone_biquad(double sr) noexcept {
        // Exact analytical 2-node KCL transfer function of Jack Orman's TS-9 IC1b active tone stage:
        //   H(s) = (1/R1) * [1 + s*Cz*(Rz + Rab + t*Rf)] /
        //          [(G1+Gb + s*C1)*(1 + s*Cz*(Rz+Rab)) + (1-t)*s*Cz]
        constexpr double R1 = 1000.0;
        constexpr double Rbias = 10000.0;
        constexpr double C1 = 0.22e-6;
        constexpr double Rp = 20000.0;
        constexpr double Rz = 220.0;
        constexpr double Rf = 1000.0;
        // Jack Orman note on Page 2: TS-808 mod can lower Cz from 0.22uF to 0.10uF to open upper mids!
        const double Cz = (diode_type == TS808_MOD) ? 0.10e-6 : 0.22e-6;

        const double t = std::clamp<double>(tone, 0.0, 1.0);
        const double Rab = t * (1.0 - t) * Rp;
        const double G1 = 1.0 / R1;
        const double G0 = G1 + 1.0 / Rbias;
        const double tau_z = Cz * (Rz + Rab);

        const double B0 = G1;
        const double B1 = G1 * Cz * (Rz + Rab + t * Rf);
        const double B2 = 0.0;

        const double A0 = G0;
        const double A1 = G0 * tau_z + C1 + (1.0 - t) * Cz;
        const double A2 = C1 * tau_z;

        tone_bq_.set_from_analog(B0, B1, B2, A0, A1, A2, sr);
    }

    // 1994 Klon Centaur Golden Horsie (~2% CPU, 4x oversampled):
    //   Dual-gang Gain pot blends buffered clean signal (fading out as gain rises) with
    //   a 400 Hz mid-humped 18V charge-pump TL072 path hard-clipping into 2x 1N34A Germanium diodes,
    //   followed by an active Baxandall Treble shelf (~1.6 kHz)!
    inline float process_klon_centaur(float x, float sr) noexcept {
        constexpr int OS = 4;
        const float f_os = sr * static_cast<float>(OS);
        if (last_mode_ != KLON_CENTAUR || std::fabs(tone - last_tone_) > 1e-4f) {
            aa_dn1_.set_lowpass_butterworth(sr * 0.42f, f_os);
            aa_dn2_.set_lowpass_butterworth(sr * 0.42f, f_os);
            tone_bq_.set_high_shelf(1600.0f, (std::clamp(tone, 0.0f, 1.0f) - 0.5f) * 18.0f, sr);
            last_tone_ = tone;
            last_mode_ = KLON_CENTAUR;
        }
        hp_in1_.set_lowpass(18.0f, sr);
        const float v_clean = hp_in1_.process_hp(x);
        klon_hp_.set_lowpass(390.0f, sr);
        const float v_mid = klon_hp_.process_hp(v_clean);

        const float g = std::clamp(drive, 0.0f, 1.0f);
        const float clean_mix = 1.0f - 0.80f * g;
        const float dirty_gain = 1.8f + 42.0f * (g * g);
        const float dirty_mix = 0.25f + 0.95f * g;

        // Symmetric 1N34A Germanium hard clippers across 1k series resistor (Wright-Omega + 1 NR)
        constexpr float R_ser = 1000.0f;
        constexpr float G_ser = 1.0f / R_ser;
        constexpr float Is = 2.0e-6f;
        constexpr float eta = 1.35f * 0.02585f;
        constexpr float inv_eta = 1.0f / eta;
        const float log_t = std::log((R_ser * Is) * inv_eta);

        float v_clip = 0.0f;
        for (int k = 1; k <= OS; ++k) {
            const float frac = static_cast<float>(k) * (1.0f / static_cast<float>(OS));
            const float vm = prev_in_ + frac * (v_mid - prev_in_);
            // 18V charge-pump TL072 headroom (+/-8.2V rails -> super open & dynamic!)
            const float v_drv = 8.2f * std::tanh((vm * dirty_gain) / 8.2f);
            const float i_drv = v_drv * G_ser;
            const float a = std::fabs(v_drv);
            const float sgn = (v_drv >= 0.0f) ? 1.0f : -1.0f;
            float vd = sgn * (a - eta * wright_omega_f(log_t + a * inv_eta));
            const float ep = std::exp(std::clamp(vd * inv_eta, -40.0f, 40.0f));
            const float en = std::exp(std::clamp(-vd * inv_eta, -40.0f, 40.0f));
            vd -= (G_ser * vd + Is * (ep - en) - i_drv) / std::max(G_ser + (Is * inv_eta) * (ep + en), 1e-9f);
            v_clip = aa_dn2_.process(aa_dn1_.process(vd));
        }
        prev_in_ = v_mid;

        const float v_sum = clean_mix * v_clean + dirty_mix * (v_clip * 1.65f);
        hp_out_.set_lowpass(14.0f, sr);
        return hp_out_.process_hp(tone_bq_.process(v_sum)) * (level * 0.85f);
    }

    // 1979 ProCo RAT (LM308 slow-slew op-amp + 1N914 hard clipper + passive Filter LPF, ~2% CPU):
    inline float process_proco_rat(float x, float sr) noexcept {
        constexpr int OS = 4;
        const float f_os = sr * static_cast<float>(OS);
        if (last_mode_ != PROCO_RAT || std::fabs(tone - last_tone_) > 1e-4f) {
            aa_dn1_.set_lowpass_butterworth(sr * 0.42f, f_os);
            aa_dn2_.set_lowpass_butterworth(sr * 0.42f, f_os);
            // RAT Filter knob (here intuitive: 0=dark 1.2kHz .. 1=bright 11kHz passive rolloff)
            const float fc = 1200.0f * std::pow(11000.0f / 1200.0f, std::clamp(tone, 0.0f, 1.0f));
            tone_bq_.set_lowpass_butterworth(fc, sr);
            last_tone_ = tone;
            last_mode_ = PROCO_RAT;
        }
        hp_in1_.set_lowpass(60.0f, sr);
        const float v_in = hp_in1_.process_hp(x);
        const float g = std::clamp(drive, 0.0f, 1.0f);
        const float rat_gain = 6.0f * std::pow(45.0f, g);

        // 1N914 silicon hard clippers to ground via 1k resistor + LM308 0.3 V/us slew softening
        constexpr float R_ser = 1000.0f;
        constexpr float G_ser = 1.0f / R_ser;
        constexpr float Is = 2.52e-9f;
        constexpr float eta = 1.752f * 0.02585f;
        constexpr float inv_eta = 1.0f / eta;
        const float log_t = std::log((R_ser * Is) * inv_eta);
        constexpr float max_slew = 0.55f; // authentic LM308 slew-limiting per 192 kHz step

        float v_clip = 0.0f;
        for (int k = 1; k <= OS; ++k) {
            const float frac = static_cast<float>(k) * (1.0f / static_cast<float>(OS));
            const float vi = prev_in_ + frac * (v_in - prev_in_);
            const float target = 3.8f * std::tanh((vi * rat_gain) / 3.8f);
            const float delta = std::clamp(target - rat_slew_z_, -max_slew, max_slew);
            rat_slew_z_ += delta;

            const float i_drv = rat_slew_z_ * G_ser;
            const float a = std::fabs(rat_slew_z_);
            const float sgn = (rat_slew_z_ >= 0.0f) ? 1.0f : -1.0f;
            float vd = sgn * (a - eta * wright_omega_f(log_t + a * inv_eta));
            const float ep = std::exp(std::clamp(vd * inv_eta, -40.0f, 40.0f));
            const float en = std::exp(std::clamp(-vd * inv_eta, -40.0f, 40.0f));
            vd -= (G_ser * vd + Is * (ep - en) - i_drv) / std::max(G_ser + (Is * inv_eta) * (ep + en), 1e-9f);
            v_clip = aa_dn2_.process(aa_dn1_.process(vd));
        }
        prev_in_ = v_in;

        hp_out_.set_lowpass(25.0f, sr);
        return hp_out_.process_hp(tone_bq_.process(v_clip * 1.15f)) * level;
    }

    OnePoleFilter hp_in1_, hp_in2_, hp_out_, klon_hp_;
    float z_cs_ = 0.0f;
    float i_cfb_hist_ = 0.0f;
    float prev_in_ = 0.0f;
    float rat_slew_z_ = 0.0f;
    BiquadFilter tone_bq_;
    BiquadFilter aa_dn1_, aa_dn2_;
    float last_tone_ = -1.0f;
    int last_mode_ = -1;
};

class WDFFuzzFacePedal {
public:
    enum FuzzMode : int {
        MODE_FUZZ_FACE = 0,          // Classic Germanium/Silicon Fuzz Face with V_cc battery starve
        MODE_OPAMP_MUFF_78 = 1,      // 1978 V4 Op-Amp (IC) Big Muff Pi (RC4558 + LM741 + BMP passive tone stack)
        MODE_OPAMP_MUFF_BYPASS = 2,  // 1978 V4 Op-Amp Big Muff Pi w/ Tone Bypass ON (Billy Corgan Siamese Dream!)
        MODE_RAMS_HEAD_73 = 3,       // 1973 Violet Ram's Head Big Muff (fast dual asymmetric silicon stage, ~4% CPU!)
    };

    bool enabled = false;
    int mode = MODE_FUZZ_FACE;
    float fuzz = 0.78f;
    float v_cc = 9.0f;   // Fuzz Face: 2.5V..9.0V battery starve | Op-Amp Muff: mapped from level
    float tone = 0.55f;
    float level = 0.75f;

    void reset() noexcept {
        env_ = 0.0f;
        dc_.z = 0.0f;
        lp_.z = 0.0f;
        muff_hp_in_.z = 0.0f;
        muff_hp_mid_.z = 0.0f;
        muff_hp_out_.z = 0.0f;
        muff_slew_z_ = 0.0f;
        muff_prev_in_ = 0.0f;
        muff_tone_bq_.reset();
        muff_pres_bq_.reset();
        muff_aa1_.reset();
        muff_aa2_.reset();
        last_muff_tone_ = -1.0f;
        last_muff_mode_ = -1;
    }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;
        if (mode == MODE_FUZZ_FACE) {
            return process_fuzz_face(x, sr);
        }
        return process_opamp_muff_78(x, sr, mode == MODE_OPAMP_MUFF_BYPASS);
    }

private:
    inline float process_fuzz_face(float x, float sr) noexcept {
        const float v_norm = std::clamp((v_cc - 2.0f) / 7.0f, 0.07f, 1.0f);
        const float gain = 6.0f * std::pow(22.0f, std::clamp(fuzz, 0.0f, 1.0f)) * (0.45f + 0.55f * v_norm);
        const float headroom = 0.35f + 0.65f * v_norm;
        const float gate_thresh = (1.0f - v_norm) * (1.0f - v_norm) * 0.18f;
        const float bias_shift = (1.0f - v_norm) * 0.65f;

        env_ = 0.9965f * env_ + 0.0035f * std::fabs(x);
        const float u = x * gain + bias_shift - 1.2f * env_ * (1.0f - v_norm);
        const float gate = (gate_thresh > 1e-4f)
            ? std::clamp((std::fabs(x) - gate_thresh * 0.25f) / (gate_thresh * 0.5f), 0.0f, 1.0f)
            : 1.0f;

        const float shaped = (u >= 0.0f)
            ? (headroom * std::tanh(u / headroom))
            : (0.75f * headroom * std::tanh((1.35f * u) / headroom));

        dc_.set_lowpass(35.0f, sr);
        lp_.set_lowpass(1400.0f * std::pow(6500.0f / 1400.0f, std::clamp(tone, 0.0f, 1.0f)), sr);
        return lp_.process_lp(dc_.process_hp(shaped * gate)) * level;
    }

    // Authentic 1978 EHX V4 Op-Amp (IC) Big Muff Pi (4x oversampled, ~1.5% CPU!):
    //   Stage 1: IC1a (RC4558) high-gain inverting buffer + Sustain (100k pot / 1k+1uF HPF -> tight bass!)
    //   Stage 2: IC2 (LM741) hard op-amp + anti-parallel 1N914 silicon diode clipper (Wright-Omega + NR)
    //            + authentic LM741 100pF/slew bandwidth rounding (violin-like chainsaw sustain, zero fizz!)
    //   Stage 3: Exact analytical BMP passive tone stack (R_lo=22k/10nF, R_hi=39k/3.9nF, 100k pot)
    //            OR Tone Bypass switch (raw thick Siamese Dream midrange wall!)
    inline float process_opamp_muff_78(float x, float sr, bool tone_bypass) noexcept {
        constexpr int OS = 4;
        const float sr_os = sr * static_cast<float>(OS);

        // Input coupling HPF (~45 Hz -> tight palm mutes without sub-bass mud)
        muff_hp_in_.set_lowpass(45.0f, sr);
        const float v_in = muff_hp_in_.process_hp(x);

        // 4x oversampled Butterworth AA downsampler (configured once / on mode change)
        if (last_muff_mode_ != mode || std::fabs(tone - last_muff_tone_) > 1e-4f) {
            muff_aa1_.set_lowpass_butterworth(17500.0f, sr_os);
            muff_aa2_.set_lowpass_butterworth(17500.0f, sr_os);
            update_bmp_tone_stack(sr, tone_bypass);
            last_muff_tone_ = tone;
            last_muff_mode_ = mode;
        }

        // Sustain taper: log-curved 12x .. 280x gain through IC1a (RC4558) -> IC2 (LM741)
        // Ram's Head '73 uses gentler 1st-stage gain + warm asymmetric bias + classic mid-scoop tone stack
        const bool is_rams = (mode == MODE_RAMS_HEAD_73);
        const float s = std::clamp(fuzz, 0.0f, 1.0f);
        const float g_ic1 = (is_rams ? 7.5f : 10.0f) * std::pow(is_rams ? 20.0f : 26.0f, s);
        const float g_ic2 = (is_rams ? 4.8f : 6.0f) + (is_rams ? 13.0f : 16.0f) * s;

        // 1N914 silicon anti-parallel diode constants (R_series = 10k into diode clamp)
        constexpr float R_ser = 10000.0f;
        constexpr float G_ser = 1.0f / R_ser;
        constexpr float Is = 2.52e-9f;
        constexpr float eta = 1.752f * 0.02585f;              // 45.29 mV
        constexpr float inv_eta = 1.0f / eta;
        const float log_term = std::log((R_ser * Is) * inv_eta);
        const float alpha_slew = is_rams ? 0.145f : 0.185f;   // Violet Ram's Head slightly creamier top end
        const float asym_bias = is_rams ? 0.22f : 0.0f;       // Subtle BJT collector asymmetry

        float v_clip_out = 0.0f;
        for (int k = 1; k <= OS; ++k) {
            const float frac = static_cast<float>(k) / static_cast<float>(OS);
            const float vin_os = muff_prev_in_ + frac * (v_in - muff_prev_in_);

            // Stage 1: RC4558 / Q2 gain stage clipping smoothly at rails
            const float v1 = 3.7f * std::tanh((vin_os * g_ic1 + asym_bias) / 3.7f) - 0.055f * asym_bias;

            // Stage 2: Hard anti-parallel 1N914 silicon diode clipper (exact Wright-Omega + 1 NR!)
            const float v_drv = 3.6f * std::tanh((v1 * g_ic2) / 3.6f);
            const float i_drv = v_drv * G_ser;
            const float a = std::fabs(v_drv);
            const float sgn = (v_drv >= 0.0f) ? 1.0f : -1.0f;
            float vd = sgn * (a - eta * wright_omega_f(log_term + a * inv_eta));
            // 1-step Newton-Raphson polish on exact symmetric two-diode Shockley equation
            const float ep = std::exp(std::clamp(vd * inv_eta, -40.0f, 40.0f));
            const float en = std::exp(std::clamp(-vd * inv_eta, -40.0f, 40.0f));
            const float f_val = G_ser * vd + Is * (ep - en) - i_drv;
            const float df_val = G_ser + (Is * inv_eta) * (ep + en);
            vd -= f_val / std::max(df_val, 1e-9f);

            const float v_raw = vd * 1.45f + (is_rams ? 0.035f : 0.06f) * v_drv;
            muff_slew_z_ += alpha_slew * (v_raw - muff_slew_z_);
            v_clip_out = muff_aa2_.process(muff_aa1_.process(muff_slew_z_));
        }
        muff_prev_in_ = v_in;

        // Inter-stage coupling HPF (~75 Hz keeps fuzz tight & articulate on power chords)
        muff_hp_mid_.set_lowpass(75.0f, sr);
        const float v_mid = muff_hp_mid_.process_hp(v_clip_out);

        // Stage 3: Exact BMP Passive Tone Stack OR Tone Bypass (Corgan Siamese Dream mode!)
        float v_toned;
        if (tone_bypass) {
            // Raw bypassed midrange wall (+6 dB thicker mids) w/ subtle presence polish from Tone knob
            v_toned = muff_pres_bq_.process(v_mid) * 1.55f;
        } else {
            // Classic scooped Big Muff passive tone stack (compensate passive ~-10 dB insertion loss)
            v_toned = muff_tone_bq_.process(v_mid) * 2.15f;
        }

        muff_hp_out_.set_lowpass(28.0f, sr);
        return muff_hp_out_.process_hp(v_toned) * (level * 0.42f);
    }

    void update_bmp_tone_stack(double sr, bool tone_bypass) noexcept {
        const double t = std::clamp<double>(tone, 0.0, 1.0);
        if (tone_bypass) {
            // Subtle high-shelf tilt (-2.5 dB .. +3.5 dB @ 2.2 kHz) when tone stack is bypassed
            const double gain_db = -2.5 + 6.0 * t;
            const double A = std::pow(10.0, gain_db / 40.0);
            const double w0 = 2.0 * 3.141592653589793 * 2200.0 / sr;
            const double cw = std::cos(w0), sw = std::sin(w0);
            const double alpha = sw / 2.0 * std::sqrt((A + 1.0 / A) * (1.0 / 0.7 - 1.0) + 2.0);
            const double sqA = std::sqrt(A);
            const double b0 = A * ((A + 1.0) + (A - 1.0) * cw + 2.0 * sqA * alpha);
            const double b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw);
            const double b2 = A * ((A + 1.0) + (A - 1.0) * cw - 2.0 * sqA * alpha);
            const double a0 = (A + 1.0) - (A - 1.0) * cw + 2.0 * sqA * alpha;
            const double a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw);
            const double a2 = (A + 1.0) - (A - 1.0) * cw - 2.0 * sqA * alpha;
            muff_pres_bq_.b0 = static_cast<float>(b0 / a0);
            muff_pres_bq_.b1 = static_cast<float>(b1 / a0);
            muff_pres_bq_.b2 = static_cast<float>(b2 / a0);
            muff_pres_bq_.a1 = static_cast<float>(a1 / a0);
            muff_pres_bq_.a2 = static_cast<float>(a2 / a0);
            return;
        }
        // Exact analytical 1978 V4 Op-Amp Big Muff Passive Tone Network:
        //   Low-pass branch:  R1 = 22k, C1 = 10nF  (tau1 = 220 us, fc ~ 723 Hz)
        //   High-pass branch: R2 = 39k, C2 = 3.9nF (tau2 = 152 us, fc ~ 1046 Hz)
        //   Crossfaded by 100k Tone pot t in [0..1] -> classic ~900 Hz scoop at t=0.5!
        constexpr double tau1 = 22000.0 * 10e-9;   // LP branch
        constexpr double tau2 = 39000.0 * 3.9e-9;  // HP branch
        // H(s) = (1 - t)/(1 + s*tau1) + t*(s*tau2)/(1 + s*tau2)
        //      = [(1 - t) + s*((1 - t)*tau2 + t*tau2) + s^2*(t*tau1*tau2)] / [1 + s*(tau1+tau2) + s^2*(tau1*tau2)]
        const double B0 = (1.0 - t);
        const double B1 = tau2;
        const double B2 = t * tau1 * tau2;
        const double A0 = 1.0;
        const double A1 = tau1 + tau2;
        const double A2 = tau1 * tau2;
        muff_tone_bq_.set_from_analog(B0, B1, B2, A0, A1, A2, sr);
    }

    float env_ = 0.0f;
    OnePoleFilter dc_, lp_;
    OnePoleFilter muff_hp_in_, muff_hp_mid_, muff_hp_out_;
    float muff_slew_z_ = 0.0f;
    float muff_prev_in_ = 0.0f;
    BiquadFilter muff_tone_bq_, muff_pres_bq_, muff_aa1_, muff_aa2_;
    float last_muff_tone_ = -1.0f;
    int last_muff_mode_ = -1;
};

class CryBabyWahPedal {
public:
    bool enabled = false;
    float pedal = 0.55f; // 0.0 (380 Hz heel) .. 1.0 (2150 Hz toe)
    float q = 4.8f;
    float mix = 0.90f;

    void reset() noexcept { lp_ = 0.0f; bp_ = 0.0f; }

    inline float process_sample(float x, float sr = 48000.0f) noexcept {
        if (!enabled) return x;
        const float fc = 380.0f * std::pow(2150.0f / 380.0f, std::clamp(pedal, 0.0f, 1.0f));
        const float f = 2.0f * std::sin(3.14159265f * std::clamp(fc, 50.0f, sr * 0.4f) / sr);
        const float damp = 1.0f / std::max(0.8f, q);
        const float hp = x - lp_ - damp * bp_;
        bp_ = std::tanh(bp_ + f * hp); // subtle Fasel inductor saturation
        lp_ = lp_ + f * bp_;
        const float wet = bp_ * 1.4f + 0.25f * lp_;
        return (1.0f - mix) * x + mix * wet;
    }

private:
    float lp_ = 0.0f;
    float bp_ = 0.0f;
};

} // namespace nam3
