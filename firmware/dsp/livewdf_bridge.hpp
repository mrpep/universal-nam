#pragma once
// Real-Time Lock-Free Bridge to Yahiake/LiveWDF (C++20 WDF Circuit Simulator)
// + Live Schematic Catalog & Interactive Component Editor Backend.
//
// Core 1 (Audio Thread): 100% wait-free, zero heap allocations, lock-free engine hot-swap,
//   live pot/rheostat/switch control updates, DC-blocking + NaN/clip safety guard.
// Core 2 (UI Thread):    Loads .livewdf schematics, exposes exact component coordinates/wires/pins,
//   supports live component value editing (E12 step, +/-20%, x10, /10) and device model swapping
//   (1N4148/1N34A/LED, 12AX7/12AT7/12AU7, AC128/BC108, etc.), recompiles WDF off-thread, hot-swaps.

#include "format/AcSource.h"
#include "format/ControlGroups.h"
#include "format/LiveWDFFile.h"
#include "format/PartLibrary.h"
#include "format/PartModels.h"
#include "format/PortImpedance.h"
#include "format/ValueFormat.h"
#include "wdf/Engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nam3 {

static constexpr int LIVEWDF_MAX_POTS     = 12;
static constexpr int LIVEWDF_MAX_SWITCHES = 6;

enum LiveWdfCategory : int {
    LWDF_CAT_PEDAL  = 0,
    LWDF_CAT_AMP    = 1,
    LWDF_CAT_STUDIO = 2,
    LWDF_CAT_USER   = 3,
    LWDF_CAT_COUNT  = 4,
};

struct LiveWdfCatalogEntry {
    std::string name;
    std::string path;
    int category = LWDF_CAT_PEDAL;
};

class LiveWdfCatalog {
public:
    std::vector<LiveWdfCatalogEntry> entries;

    void scan(const std::string& root_hint = "") {
        entries.clear();
        namespace fs = std::filesystem;

        std::vector<std::string> candidates;
        if (!root_hint.empty()) candidates.push_back(root_hint);
        candidates.push_back("firmware/third_party/LiveWDF/schematics");
        candidates.push_back("third_party/LiveWDF/schematics");
        candidates.push_back("../firmware/third_party/LiveWDF/schematics");

        fs::path base;
        for (const auto& c : candidates) {
            std::error_code ec;
            if (fs::exists(c, ec) && fs::is_directory(c, ec)) {
                base = c;
                break;
            }
        }

        auto add_dir = [&](const fs::path& dir, int cat, bool recursive) {
            std::error_code ec;
            if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return;
            auto handle_path = [&](const fs::path& p) {
                if (p.extension() != ".livewdf") return;
                const std::string stem = p.stem().string();
                // Skip pure DSP placeholders that aren't real WDF schematics
                if (stem.find("(DSP)") != std::string::npos) return;
                entries.push_back({stem, p.string(), cat});
            };
            if (recursive) {
                for (const auto& it : fs::recursive_directory_iterator(dir, ec)) {
                    if (it.is_regular_file(ec)) handle_path(it.path());
                }
            } else {
                for (const auto& it : fs::directory_iterator(dir, ec)) {
                    if (it.is_regular_file(ec)) handle_path(it.path());
                }
            }
        };

        if (!base.empty()) {
            add_dir(base / "pedals_fx", LWDF_CAT_PEDAL, false);
            add_dir(base / "amps",      LWDF_CAT_AMP,   false);
            add_dir(base / "studio",    LWDF_CAT_STUDIO, true);
        }
        add_dir("data_local/schematics", LWDF_CAT_USER, false);

        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            if (a.category != b.category) return a.category < b.category;
            return a.name < b.name;
        });
    }

    int find_by_substring(const char* needle, int preferred_cat = -1) const {
        if (!needle || !needle[0]) return entries.empty() ? -1 : 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (preferred_cat >= 0 && entries[i].category != preferred_cat) continue;
            if (entries[i].name.find(needle) != std::string::npos) return static_cast<int>(i);
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].name.find(needle) != std::string::npos) return static_cast<int>(i);
        }
        return entries.empty() ? -1 : 0;
    }
};

struct LiveWdfPotBinding {
    std::string name;
    std::vector<int> pot_indices;
    std::vector<int> varres_indices;
    float cur_pos = 0.5f;
};

struct LiveWdfSwitchBinding {
    std::string name;
    int num_throws = 2;
    int cur_throw = 0;
    struct Contact {
        int res_idx = -1;
        double ohms = 1.0e9;
    };
    std::vector<std::vector<Contact>> contacts_per_throw;
};

struct LiveWdfCompiledInstance {
    std::unique_ptr<wdf::Engine> engine;
    int in_idx = -1;
    int out_idx = -1;
    double input_scale = 1.0;
    double inv_output_scale = 1.0;
    double sample_rate = 48000.0;
    long long sample_counter = 0;
    bool has_ac = false;
    bool fast_output_only = false;

    std::vector<double> base_sources;
    std::vector<double> cur_sources;
    std::vector<wdf::LiveWDFDocument::SourceAc> ac_sources;

    std::vector<LiveWdfPotBinding> pots;
    std::vector<LiveWdfSwitchBinding> switches;

    // Pre-allocated control-update scratch buffers (zero heap allocs in audio callback!)
    std::vector<std::pair<int, double>> pot_moves;
    std::vector<std::pair<int, double>> varres_moves;
    std::vector<std::pair<int, double>> res_moves;

    // Gentle 10 Hz DC blocker on circuit output
    float dc_x1 = 0.0f;
    float dc_y1 = 0.0f;

    void apply_controls(const float* target_pots, int n_pots, const int* target_sw, int n_sw) noexcept {
        pot_moves.clear();
        varres_moves.clear();
        res_moves.clear();

        const int np = std::min<int>(n_pots, static_cast<int>(pots.size()));
        for (int i = 0; i < np; ++i) {
            const float v = std::clamp(target_pots[i], 0.0f, 1.0f);
            if (std::fabs(v - pots[i].cur_pos) > 0.002f) {
                pots[i].cur_pos = v;
                for (int idx : pots[i].pot_indices) pot_moves.emplace_back(idx, static_cast<double>(v));
                for (int idx : pots[i].varres_indices) varres_moves.emplace_back(idx, static_cast<double>(v));
            }
        }

        const int ns = std::min<int>(n_sw, static_cast<int>(switches.size()));
        for (int i = 0; i < ns; ++i) {
            const int th = std::clamp(target_sw[i], 0, std::max(0, switches[i].num_throws - 1));
            if (th != switches[i].cur_throw) {
                switches[i].cur_throw = th;
                if (th < static_cast<int>(switches[i].contacts_per_throw.size())) {
                    for (const auto& c : switches[i].contacts_per_throw[th]) {
                        if (c.res_idx >= 0) res_moves.emplace_back(c.res_idx, c.ohms);
                    }
                }
            }
        }

        if (!pot_moves.empty() || !varres_moves.empty() || !res_moves.empty()) {
            if (!engine->setLiveControls(pot_moves, varres_moves, res_moves)) {
                engine->setParametersByIndex(pot_moves, varres_moves, res_moves);
            }
        }
    }

    float process_sample(float x) noexcept {
        if (!engine || out_idx < 0) return x;
        const double vin = static_cast<double>(x) * input_scale;
        double vout = 0.0;

        if (!has_ac && engine->stepOutputOnly(vin, vout)) {
            // Fast compiled preview route!
        } else {
            if (has_ac) {
                for (size_t i = 0; i < ac_sources.size(); ++i) {
                    const auto& ac = ac_sources[i];
                    cur_sources[i] = wdf::sourceValueAt(base_sources[i], ac.ac, ac.freq, sample_rate, sample_counter);
                }
            }
            if (in_idx >= 0 && static_cast<size_t>(in_idx) < cur_sources.size()) {
                cur_sources[static_cast<size_t>(in_idx)] = vin;
            }
            const auto& nodes = engine->step(cur_sources.data(), cur_sources.size());
            if (static_cast<size_t>(out_idx) < nodes.size()) {
                vout = nodes[static_cast<size_t>(out_idx)];
            }
        }
        ++sample_counter;

        float y = static_cast<float>(vout * inv_output_scale);
        if (!std::isfinite(y)) {
            y = 0.0f;
            dc_x1 = 0.0f;
            dc_y1 = 0.0f;
        }
        // 1-pole DC blocker (~10 Hz @ 48 kHz)
        const float y_hp = y - dc_x1 + 0.9987f * dc_y1;
        dc_x1 = y;
        dc_y1 = y_hp;

        // Soft safety rail clamp (+/- 3.5) to protect downstream chain during wild schematic edits
        if (std::fabs(y_hp) > 3.5f) return 3.5f * std::tanh(y_hp / 3.5f);
        return y_hp;
    }
};

// Compiles a wdf::LiveWDFDocument into a real-time-ready LiveWdfCompiledInstance (runs on Core 2 / UI thread!)
inline std::unique_ptr<LiveWdfCompiledInstance> compile_livewdf_document(
    const wdf::LiveWDFDocument& doc,
    double sample_rate,
    bool enable_preview_routes,
    std::string& error_out,
    double* compile_ms_out = nullptr)
{
    const auto t0 = std::chrono::steady_clock::now();
    auto inst = std::make_unique<LiveWdfCompiledInstance>();
    inst->sample_rate = sample_rate;

    wdf::Circuit c;
    try {
        c = wdf::circuitWithPortImpedances(doc);
    } catch (const std::exception& e) {
        error_out = std::string("Circuit build: ") + e.what();
        return nullptr;
    }

    // Locate input voltage source
    inst->in_idx = -1;
    const std::string input_id = doc.inputId();
    if (!input_id.empty()) {
        for (size_t i = 0; i < c.src.size(); ++i) {
            if (c.src[i].name == input_id) { inst->in_idx = static_cast<int>(i); break; }
        }
    }
    if (inst->in_idx < 0) {
        for (size_t i = 0; i < c.src.size(); ++i) {
            if (c.src[i].name == "Vin" || c.src[i].name == "in" || c.src[i].ac != 0.0) {
                inst->in_idx = static_cast<int>(i);
                break;
            }
        }
    }
    if (inst->in_idx < 0 && !c.src.empty()) inst->in_idx = 0;

    inst->base_sources.reserve(c.src.size() + c.isrc.size());
    for (const auto& s : c.src) inst->base_sources.push_back(s.dc);
    for (const auto& s : c.isrc) inst->base_sources.push_back(s.dc);
    inst->cur_sources = inst->base_sources;
    inst->ac_sources = doc.sourceAcSettings(c);
    inst->has_ac = false;
    for (const auto& ac : inst->ac_sources) {
        if (ac.ac != 0.0 && ac.freq != 0.0) { inst->has_ac = true; break; }
    }

    inst->input_scale = doc.inputVoltsPerFullScale();
    const double fs_out = doc.outputFullScaleVolts();
    inst->inv_output_scale = (fs_out > 1e-6) ? (1.0 / fs_out) : 1.0;

    try {
        inst->engine = std::make_unique<wdf::Engine>(c, sample_rate);
    } catch (const std::exception& e) {
        error_out = std::string("WDF solve: ") + e.what();
        return nullptr;
    }

    inst->out_idx = inst->engine->nodeIndex(doc.outputNet());
    if (inst->out_idx < 0) {
        error_out = "Output net not found: " + doc.outputNet();
        return nullptr;
    }

    // Activate fast real-time routes (prepared off the audio thread!)
    const wdf::route::Mode mode = enable_preview_routes ? wdf::route::Mode::previewLive : wdf::route::Mode::fast;
    inst->engine->useRoutes(mode);
    if (inst->in_idx >= 0) {
        try {
            inst->engine->prepareRoutes(static_cast<size_t>(inst->in_idx), inst->out_idx,
                                        wdf::route::forMode(mode),
                                        enable_preview_routes && !inst->has_ac,
                                        doc.previewPeakVolts(), doc.allowPreviewInputPad, true);
        } catch (...) {
            // Fallback gracefully to fast exact route if preview route declines
            inst->engine->useRoutes(wdf::route::Mode::fast);
        }
    }

    // Short warmup to settle DC operating point and reactive transients
    auto warm = inst->base_sources;
    const int n_warm = doc.hasAcPowerSupply() ? 256 : 64;
    for (int k = -n_warm; k < 0; ++k) {
        if (inst->has_ac) {
            for (size_t i = 0; i < inst->ac_sources.size(); ++i) {
                warm[i] = wdf::sourceValueAt(inst->base_sources[i], inst->ac_sources[i].ac,
                                             inst->ac_sources[i].freq, sample_rate, k);
            }
        }
        inst->engine->step(warm.data(), warm.size());
    }

    // Resolve live potentiometers & rheostats (grouped by label, respecting doc.potOrder)
    const auto pot_groups = wdf::potControlGroups(doc);
    size_t max_pot_moves = 0, max_vr_moves = 0;
    for (const auto& g : pot_groups) {
        if (static_cast<int>(inst->pots.size()) >= LIVEWDF_MAX_POTS) break;
        LiveWdfPotBinding b;
        b.name = g.name;
        bool got_pos = false;
        for (const auto& m : g.members) {
            if (const int idx = inst->engine->potIndexByName(m.id); idx >= 0) b.pot_indices.push_back(idx);
            else if (const int vr = inst->engine->varResIndexByName(m.id); vr >= 0) b.varres_indices.push_back(vr);
            if (!got_pos) {
                for (const auto& comp : doc.components) {
                    if (comp.id == m.id) {
                        const auto it = comp.values.find("pos");
                        if (it != comp.values.end()) b.cur_pos = static_cast<float>(std::clamp(it->second, 0.0, 1.0));
                        got_pos = true;
                        break;
                    }
                }
            }
        }
        if (!b.pot_indices.empty() || !b.varres_indices.empty()) {
            max_pot_moves += b.pot_indices.size();
            max_vr_moves += b.varres_indices.size();
            inst->pots.push_back(std::move(b));
        }
    }

    // Resolve live switches (grouped by label, respecting doc.switchOrder)
    const auto sw_groups = wdf::switchControlGroups(doc);
    size_t max_res_moves = 0;
    for (const auto& g : sw_groups) {
        if (static_cast<int>(inst->switches.size()) >= LIVEWDF_MAX_SWITCHES) break;
        LiveWdfSwitchBinding sb;
        sb.name = g.name;
        sb.num_throws = 2;
        sb.cur_throw = 0;

        // Collect all components in this switch group
        std::vector<const wdf::SchematicComponent*> comps;
        for (const auto& m : g.members) {
            for (const auto& comp : doc.components) {
                if (comp.id == m.id && comp.type == "switch_res") {
                    comps.push_back(&comp);
                    sb.num_throws = std::max(sb.num_throws, wdf::switchResThrowCount(comp));
                    sb.cur_throw = wdf::switchResPosition(comp);
                    break;
                }
            }
        }
        if (comps.empty()) continue;

        sb.contacts_per_throw.resize(static_cast<size_t>(sb.num_throws));
        for (int th = 0; th < sb.num_throws; ++th) {
            for (const auto* comp : comps) {
                const int closed = wdf::switchResContact(*comp, th);
                const int nth = wdf::switchResThrowCount(*comp);
                for (int pos = 0; pos < nth; ++pos) {
                    const int contact = wdf::switchResContact(*comp, pos);
                    const std::string rname = comp->id + "_" + static_cast<char>('A' + contact);
                    const int ridx = inst->engine->resIndexByName(rname);
                    if (ridx >= 0) {
                        const double ohms = (contact == closed) ? wdf::kSpdtClosedOhms : wdf::kSpdtOpenOhms;
                        sb.contacts_per_throw[static_cast<size_t>(th)].push_back({ridx, ohms});
                    }
                }
            }
            max_res_moves = std::max(max_res_moves, sb.contacts_per_throw[static_cast<size_t>(th)].size());
        }
        inst->switches.push_back(std::move(sb));
    }

    inst->pot_moves.reserve(std::max<size_t>(4, max_pot_moves));
    inst->varres_moves.reserve(std::max<size_t>(4, max_vr_moves));
    inst->res_moves.reserve(std::max<size_t>(4, max_res_moves));

    const auto t1 = std::chrono::steady_clock::now();
    if (compile_ms_out) {
        *compile_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    error_out.clear();
    return inst;
}

// Per-slot lock-free LiveWDF host (UI thread edits/compiles; Audio thread runs wait-free!)
class LiveWdfSlotHost {
public:
    LiveWdfSlotHost() {
        for (int i = 0; i < LIVEWDF_MAX_POTS; ++i) pot_targets_[i].store(0.5f, std::memory_order_relaxed);
        for (int i = 0; i < LIVEWDF_MAX_SWITCHES; ++i) sw_targets_[i].store(0, std::memory_order_relaxed);
        for (int i = 0; i < RETIRE_RING; ++i) retired_[i].store(nullptr, std::memory_order_relaxed);
    }

    ~LiveWdfSlotHost() {
        reclaim_retired();
        delete pending_.exchange(nullptr, std::memory_order_acq_rel);
        delete active_;
        active_ = nullptr;
    }

    LiveWdfSlotHost(const LiveWdfSlotHost&) = delete;
    LiveWdfSlotHost& operator=(const LiveWdfSlotHost&) = delete;

    // ---- UI-thread state (Core 2) ----
    wdf::LiveWDFDocument doc;
    wdf::LiveWDFDocument factory_doc;
    int catalog_idx = -1;
    std::string circuit_name = "NONE";
    std::string status_msg = "EMPTY";
    bool has_doc = false;
    bool modified = false;
    bool preview_mode = true; // Fast compiled preview routes for real-time pedal/amp performance

    // Cached control metadata for UI rendering (updated on UI thread after compile)
    int pot_count = 0;
    std::string pot_names[LIVEWDF_MAX_POTS];
    int switch_count = 0;
    std::string switch_names[LIVEWDF_MAX_SWITCHES];
    int switch_throws[LIVEWDF_MAX_SWITCHES] = {};

    // Reclaim instances retired by audio thread (always called on UI thread!)
    void reclaim_retired() {
        for (int i = 0; i < RETIRE_RING; ++i) {
            if (auto* p = retired_[i].exchange(nullptr, std::memory_order_acquire)) {
                delete p;
            }
        }
    }

    bool load_file(const std::string& path, const std::string& display_name, int cat_idx,
                   double sample_rate = 48000.0, float* out_init_p4 = nullptr) {
        wdf::LiveWDFDocument loaded;
        std::string err;
        if (!wdf::LiveWDFDocument::loadFromFile(path, loaded, err)) {
            status_msg = "LOAD ERR: " + err;
            return false;
        }
        doc = loaded;
        factory_doc = loaded;
        catalog_idx = cat_idx;
        circuit_name = display_name.empty() ? loaded.name : display_name;
        has_doc = true;
        modified = false;
        return recompile_and_swap(sample_rate, true, out_init_p4);
    }

    bool recompile_and_swap(double sample_rate = 48000.0, bool reset_knobs_from_doc = false,
                            float* out_init_p4 = nullptr) {
        if (!has_doc) return false;
        reclaim_retired();

        // Sync current live pot positions back into doc before recompiling (if editing a component)
        if (!reset_knobs_from_doc) {
            sync_live_controls_into_doc();
        }

        std::string err;
        double ms = 0.0;
        auto inst = compile_livewdf_document(doc, sample_rate, preview_mode, err, &ms);
        if (!inst) {
            status_msg = "ERR: " + err.substr(0, 48);
            return false;
        }

        // Update UI metadata and atomic control targets
        pot_count = static_cast<int>(inst->pots.size());
        for (int i = 0; i < pot_count; ++i) {
            pot_names[i] = inst->pots[static_cast<size_t>(i)].name;
            if (reset_knobs_from_doc) {
                const float v = inst->pots[static_cast<size_t>(i)].cur_pos;
                pot_targets_[i].store(v, std::memory_order_relaxed);
                if (out_init_p4 && i < 4) out_init_p4[i] = v;
            }
        }
        switch_count = static_cast<int>(inst->switches.size());
        for (int i = 0; i < switch_count; ++i) {
            switch_names[i] = inst->switches[static_cast<size_t>(i)].name;
            switch_throws[i] = inst->switches[static_cast<size_t>(i)].num_throws;
            if (reset_knobs_from_doc) {
                sw_targets_[i].store(inst->switches[static_cast<size_t>(i)].cur_throw, std::memory_order_relaxed);
            }
        }

        // Publish wait-free to audio thread!
        auto* raw = inst.release();
        if (auto* unused = pending_.exchange(raw, std::memory_order_release)) {
            delete unused; // Audio thread hadn't picked up the previous pending one yet
        }

        char buf[64];
        std::snprintf(buf, sizeof(buf), "OK %.0fms | %dP %dSW", ms, pot_count, switch_count);
        status_msg = buf;
        return true;
    }

    void set_pot(int idx, float norm) noexcept {
        if (idx >= 0 && idx < LIVEWDF_MAX_POTS) {
            pot_targets_[idx].store(std::clamp(norm, 0.0f, 1.0f), std::memory_order_relaxed);
        }
    }

    float get_pot(int idx) const noexcept {
        if (idx >= 0 && idx < LIVEWDF_MAX_POTS) return pot_targets_[idx].load(std::memory_order_relaxed);
        return 0.5f;
    }

    void set_switch(int idx, int th) noexcept {
        if (idx >= 0 && idx < LIVEWDF_MAX_SWITCHES) {
            sw_targets_[idx].store(std::max(0, th), std::memory_order_relaxed);
        }
    }

    int get_switch(int idx) const noexcept {
        if (idx >= 0 && idx < LIVEWDF_MAX_SWITCHES) return sw_targets_[idx].load(std::memory_order_relaxed);
        return 0;
    }

    // ---- Schematic Component Editing Helpers (UI thread) ----
    static bool is_numeric_part(const wdf::SchematicComponent& c) {
        return c.type == "res" || c.type == "cap" || c.type == "ind" ||
               c.type == "pot" || c.type == "varres" || c.type == "rail" || c.type == "src";
    }

    static std::string primary_value_key(const wdf::SchematicComponent& c) {
        if (c.type == "pot" || c.type == "varres") return "totalR";
        if (c.type == "rail" || c.type == "src") return "dc";
        return "value";
    }

    static std::string primary_unit(const wdf::SchematicComponent& c) {
        if (c.type == "res" || c.type == "pot" || c.type == "varres") return "Ohm";
        if (c.type == "cap") return "F";
        if (c.type == "ind") return "H";
        if (c.type == "rail" || c.type == "src") return "V";
        return "";
    }

    static std::string format_part_short_value(const wdf::SchematicComponent& c) {
        if (c.type == "res") {
            auto it = c.values.find("value");
            return it != c.values.end() ? livewdf::editor::formatValue(it->second, "") : "?";
        }
        if (c.type == "cap") {
            auto it = c.values.find("value");
            return it != c.values.end() ? livewdf::editor::formatValue(it->second, "F") : "?";
        }
        if (c.type == "ind") {
            auto it = c.values.find("value");
            return it != c.values.end() ? livewdf::editor::formatValue(it->second, "H") : "?";
        }
        if (c.type == "pot" || c.type == "varres") {
            auto it = c.values.find("totalR");
            auto tp = c.properties.find("taper");
            return it != c.values.end()
                ? livewdf::editor::formatPotValue(it->second, tp != c.properties.end() ? tp->second : "Linear")
                : "POT";
        }
        if (c.type == "rail" || c.type == "src") {
            auto it = c.values.find("dc");
            return it != c.values.end() ? livewdf::editor::formatValue(it->second, "V") : "0V";
        }
        if (c.type == "switch_res") {
            char b[32];
            std::snprintf(b, sizeof(b), "POS %d/%d", wdf::switchResPosition(c) + 1, wdf::switchResThrowCount(c));
            return b;
        }
        if (auto it = c.properties.find("model"); it != c.properties.end() && !it->second.empty()) {
            return it->second;
        }
        if (auto it = c.properties.find("preset"); it != c.properties.end() && !it->second.empty()) {
            return it->second;
        }
        return c.type;
    }

    static std::string model_property_key(const wdf::SchematicComponent& c) {
        if (c.type == "mosfet" && c.properties.count("preset")) return "preset";
        return "model";
    }

    static std::vector<std::string> model_choices_for(const wdf::SchematicComponent& c) {
        auto v = livewdf::editor::propertyChoices(c.type, "model");
        if (v.empty() && c.type == "mosfet") v = livewdf::editor::propertyChoices(c.type, "preset");
        return v;
    }

    bool scale_component_value(int comp_idx, double factor, double sample_rate = 48000.0) {
        if (!has_doc || comp_idx < 0 || comp_idx >= static_cast<int>(doc.components.size())) return false;
        auto& c = doc.components[static_cast<size_t>(comp_idx)];
        if (!is_numeric_part(c)) return false;
        const std::string key = primary_value_key(c);
        double v = c.values.count(key) ? c.values[key] : 1000.0;
        if (c.type == "rail" || c.type == "src") {
            v = std::clamp(v * factor, -600.0, 600.0);
        } else if (c.type == "cap") {
            v = std::clamp(v * factor, 1e-12, 1e-2);
        } else if (c.type == "ind") {
            v = std::clamp(v * factor, 1e-6, 100.0);
        } else {
            v = std::clamp(v * factor, 1.0, 1e8);
        }
        c.values[key] = v;
        modified = true;
        return recompile_and_swap(sample_rate, false);
    }

    bool step_component_e12(int comp_idx, int dir, double sample_rate = 48000.0) {
        if (!has_doc || comp_idx < 0 || comp_idx >= static_cast<int>(doc.components.size())) return false;
        auto& c = doc.components[static_cast<size_t>(comp_idx)];
        if (!is_numeric_part(c)) return false;
        const std::string key = primary_value_key(c);
        double v = c.values.count(key) ? c.values[key] : 1000.0;
        if (c.type == "rail" || c.type == "src") {
            c.values[key] = std::clamp(v + (dir > 0 ? 1.0 : -1.0), -600.0, 600.0);
            modified = true;
            return recompile_and_swap(sample_rate, false);
        }
        static constexpr double E12[12] = {1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2};
        const double av = std::max(1e-15, std::fabs(v));
        int dec = static_cast<int>(std::floor(std::log10(av)));
        double mant = av / std::pow(10.0, dec);
        int best = 0;
        double best_d = 1e9;
        for (int i = 0; i < 12; ++i) {
            double d = std::fabs(mant - E12[i]);
            if (d < best_d) { best_d = d; best = i; }
        }
        best += (dir > 0 ? 1 : -1);
        if (best >= 12) { best = 0; ++dec; }
        if (best < 0)   { best = 11; --dec; }
        double nv = E12[best] * std::pow(10.0, dec);
        if (c.type == "cap") nv = std::clamp(nv, 1e-12, 1e-2);
        else if (c.type == "ind") nv = std::clamp(nv, 1e-6, 100.0);
        else nv = std::clamp(nv, 1.0, 1e8);
        c.values[key] = nv;
        modified = true;
        return recompile_and_swap(sample_rate, false);
    }

    bool cycle_component_model(int comp_idx, int dir, double sample_rate = 48000.0) {
        if (!has_doc || comp_idx < 0 || comp_idx >= static_cast<int>(doc.components.size())) return false;
        auto& c = doc.components[static_cast<size_t>(comp_idx)];
        if (c.type == "switch_res") {
            const int nth = wdf::switchResThrowCount(c);
            const int cur = wdf::switchResPosition(c);
            const int nxt = (cur + nth + (dir >= 0 ? 1 : -1)) % nth;
            c.properties["select"] = std::to_string(nxt);
            modified = true;
            return recompile_and_swap(sample_rate, false);
        }
        const auto choices = model_choices_for(c);
        if (choices.empty()) return false;
        const std::string key = model_property_key(c);
        const std::string cur = c.properties.count(key) ? c.properties[key] : "";
        int idx = 0;
        for (size_t i = 0; i < choices.size(); ++i) {
            if (livewdf::editor::choiceStorageText(key, choices[i]) == cur || choices[i] == cur) {
                idx = static_cast<int>(i);
                break;
            }
        }
        const int nxt = (idx + static_cast<int>(choices.size()) + (dir >= 0 ? 1 : -1)) % static_cast<int>(choices.size());
        c.properties[key] = livewdf::editor::choiceStorageText(key, choices[static_cast<size_t>(nxt)]);
        // Clear any per-unit BJT override values so the new transistor model card takes full effect!
        if (c.type == "bjt") {
            c.values.erase("is");
            c.values.erase("bf");
            c.values.erase("ise");
        }
        modified = true;
        return recompile_and_swap(sample_rate, false);
    }

    bool reset_component(int comp_idx, double sample_rate = 48000.0) {
        if (!has_doc || comp_idx < 0 || comp_idx >= static_cast<int>(doc.components.size())) return false;
        if (comp_idx < static_cast<int>(factory_doc.components.size())) {
            doc.components[static_cast<size_t>(comp_idx)] = factory_doc.components[static_cast<size_t>(comp_idx)];
            return recompile_and_swap(sample_rate, false);
        }
        return false;
    }

    bool reset_schematic(double sample_rate = 48000.0, float* out_init_p4 = nullptr) {
        if (!has_doc) return false;
        doc = factory_doc;
        modified = false;
        return recompile_and_swap(sample_rate, true, out_init_p4);
    }

    bool save_mod_to_disk(std::string& saved_path_out) const {
        if (!has_doc) return false;
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::create_directories("data_local/schematics", ec);
        std::string safe = circuit_name;
        for (char& ch : safe) {
            if (ch == '/' || ch == '\\' || ch == ':') ch = '_';
        }
        saved_path_out = "data_local/schematics/" + safe + "_mod.livewdf";
        return doc.saveToFile(saved_path_out);
    }

    // ---- Audio-thread block processor (Core 1: 100% wait-free, ZERO heap allocations!) ----
    void process_block(float* buf, int nframes, const float* slot_p4, bool enabled) noexcept {
        // 1. Lock-free check for newly compiled WDF engine from UI thread
        if (auto* nxt = pending_.exchange(nullptr, std::memory_order_acquire)) {
            if (active_) {
                const uint32_t slot = retire_wr_++ & (RETIRE_RING - 1);
                // Store old active instance for UI thread to free safely
                if (auto* prev_ret = retired_[slot].exchange(active_, std::memory_order_release)) {
                    // Should never happen unless >8 swaps occur before UI tick, but keep leak-free fallback
                    // (do not delete on RT thread; put back if still uncollected)
                    retired_[(slot + 1) & (RETIRE_RING - 1)].store(prev_ret, std::memory_order_release);
                }
            }
            active_ = nxt;
        }

        if (!enabled || !active_) return;

        // 2. Sync first 4 pots from slot's primary knobs (so Kaoss Pad XY maps directly onto LiveWDF pots!)
        float p_vals[LIVEWDF_MAX_POTS];
        for (int i = 0; i < 4; ++i) {
            p_vals[i] = slot_p4[i];
            pot_targets_[i].store(slot_p4[i], std::memory_order_relaxed);
        }
        for (int i = 4; i < LIVEWDF_MAX_POTS; ++i) {
            p_vals[i] = pot_targets_[i].load(std::memory_order_relaxed);
        }
        int s_vals[LIVEWDF_MAX_SWITCHES];
        for (int i = 0; i < LIVEWDF_MAX_SWITCHES; ++i) {
            s_vals[i] = sw_targets_[i].load(std::memory_order_relaxed);
        }

        active_->apply_controls(p_vals, LIVEWDF_MAX_POTS, s_vals, LIVEWDF_MAX_SWITCHES);

        for (int n = 0; n < nframes; ++n) {
            const float x_in = buf[n];
            const float y_out = active_->process_sample(x_in);
            buf[n] = y_out;
            if ((++scope_decim_ & 3u) == 0u) {
                const int h = (scope_head.load(std::memory_order_relaxed) + 1) & (SCOPE_CAP - 1);
                scope_in[h] = x_in;
                scope_out[h] = y_out;
                scope_head.store(h, std::memory_order_release);
            }
        }
    }

    static constexpr int SCOPE_CAP = 128;
    float scope_in[SCOPE_CAP] = {};
    float scope_out[SCOPE_CAP] = {};
    std::atomic<int> scope_head{0};

private:
    void sync_live_controls_into_doc() {
        const auto groups = wdf::potControlGroups(doc);
        for (size_t gi = 0; gi < groups.size() && gi < LIVEWDF_MAX_POTS; ++gi) {
            const double pos = static_cast<double>(pot_targets_[gi].load(std::memory_order_relaxed));
            for (const auto& m : groups[gi].members) {
                for (auto& comp : doc.components) {
                    if (comp.id == m.id) comp.values["pos"] = pos;
                }
            }
        }
        const auto sws = wdf::switchControlGroups(doc);
        for (size_t si = 0; si < sws.size() && si < LIVEWDF_MAX_SWITCHES; ++si) {
            const int th = sw_targets_[si].load(std::memory_order_relaxed);
            for (const auto& m : sws[si].members) {
                for (auto& comp : doc.components) {
                    if (comp.id == m.id) comp.properties["select"] = std::to_string(th);
                }
            }
        }
    }

    static constexpr int RETIRE_RING = 16;

    LiveWdfCompiledInstance* active_ = nullptr; // Audio-thread private!
    std::atomic<LiveWdfCompiledInstance*> pending_{nullptr};
    std::atomic<LiveWdfCompiledInstance*> retired_[RETIRE_RING];
    uint32_t retire_wr_ = 0;
    uint32_t scope_decim_ = 0;

    std::atomic<float> pot_targets_[LIVEWDF_MAX_POTS];
    std::atomic<int>   sw_targets_[LIVEWDF_MAX_SWITCHES];
};

} // namespace nam3
