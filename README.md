# UniversalNAM: Universal Neural Amp Modeler & Modular Multi-FX Console

**UniversalNAM** packs **3,258 unique guitar amplifiers** into a single real-time causal WaveNet conditioned on a continuous 192-dimensional amp embedding, paired with a zero-allocation C++20 DSP engine, 33 modular FX engines, and an 800x480 touchscreen / web interface targeting desktop Linux and Raspberry Pi 4.

Read the writeup and try the interactive 3,258-amp UMAP explorer on [leonardopepino.latentsound.com](https://leonardopepino.latentsound.com/blog/2026/universal-nam/), and download the pretrained v6 weights (`model_v6.nam3` + PyTorch checkpoint) from [Hugging Face (`lpepino/universal-nam`)](https://huggingface.co/lpepino/universal-nam).

![UniversalNAM Touchscreen Console UI](docs/ui_preview.png)

![UniversalNAM 33-Engine Modular FX & Physics Lab](docs/v4_creative_preview.png)

## Highlights

- **Universal Conditioned WaveNet (`nam3/models/film_a2_wavenet.py`):**
  - 23-layer dilated causal WaveNet (16 channels, 47K audio parameters) conditioned on a 192D amp embedding via a 2-layer MLP hypernetwork (`H = 1024`), input/rechannel FiLM, pre/post activation FiLM, and a `CondConv-64` full-rank weight template bank.
  - Matches 3,258 original TONE3000 NAM captures at **-14.73 dB** median shift-ESR on real guitar power chords (**-15.44 dB** on NAM's calibration probe, **86.5% < -10 dB**, **0.995x** timbre diversity).
  - Off-thread weight folding keeps the real-time audio callback identical in cost to a fixed WaveNet (**6.3%** single-core x86 CPU, **-109.88 dB** bit-exact C++17/20 parity against PyTorch).
- **Stage 2 Zero-Shot & Unaligned Tone Encoder (`nam3/models/amp_encoder_v2.py`):**
  - Unified `(X_IN, X_OUT)` transfer encoder with automatic coherence gating for both aligned amp captures and unaligned different-riff tone matching (`scripts/clone_amp.py`).
- **Real-Time C++20 DSP Engine & 33-Engine Pedalboard (`firmware/`):**
  - Lock-free double-buffered amp morphing, real UMAP 2D amp galaxy + 4-corner XY morph pad, and level-matched `UNIVERSAL NAM` vs. `ORIG A2 NAM` A/B switching.
  - Native 4x-oversampled SPICE-WDF overdrive, distortion, and fuzz pedals plus editable live schematics via [LiveWDF](https://github.com/Yahiake/LiveWDF).
  - 512-tap cabinet IR loader (32 cabs), 23 convolution reverb IRs, chromatic YIN tuner, tap tempo, MIDI control, and creative/physics DSP modules (N-body orbital gravity delay, 12-boid flocking chorus, chaotic ODE attractors, modal resonator, 10-band drawable RTA graphic EQ, West-Coast wavefolder, acoustic body resonator).
  - Desktop X11/PulseAudio simulator (`nam3_sim`), zero-dependency browser/phone remote UI (`nam3_web`), and parity benchmark (`nam3_parity_bench`).

## Repository Layout

```text
nam3/                  Python package (models, losses, on-the-fly fp16 teacher, TONE3000 tools)
scripts/               Stage 1 & Stage 2 training, .nam3 binary export, cloning CLI, UMAP blog builder
firmware/
  dsp/                 Header-only C++20 real-time DSP (WaveNet, CondConv projector, WDF, 33 FX)
  ui/                  800x480 software framebuffer UI (UMAP galaxy, XY morph pad, rig editor, schematic view)
  desktop/             X11 simulator (nam3_sim), HTTP/WebSocket remote (nam3_web), parity benchmark
docs/                  UI previews
tests/                 Pytest unit tests
```

## Quick Start

### 1. Python (Training, Export & Inference)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[audio,ml,dev]"
pytest
```

Main workflow scripts:
- **Pack `.nam` captures into an fp16 teacher bank:** `python scripts/pack_a2_teachers.py`
- **Train Stage 1 Universal Decoder-Only Model (`CondConv-64`):** `python scripts/train_all_amps_autodecoder_v6_colab.py`
- **Train Stage 2 Unified Embedding Encoder:** `python scripts/train_v6_encoder_embed_colab.py`
- **Export `.nam3` binary + UMAP coordinates:** `python scripts/export_v6_colab.py`
- **Clone an amp or song tone into `user_clones.bin`:** `python scripts/clone_amp.py --help`

### 2. C++20 Firmware & Interactive UI

Requires `g++` (C++20), `libx11-dev`, and `libpulse-dev` (on Debian/Ubuntu/Raspberry Pi OS). LiveWDF is fetched automatically as an external dependency:

```bash
cd firmware
make fetch-livewdf
make -j$(nproc)
```

Download `model_v6.nam3` from [lpepino/universal-nam](https://huggingface.co/lpepino/universal-nam) and run the interactive desktop simulator:

```bash
huggingface-cli download lpepino/universal-nam model_v6.nam3 --local-dir ../data_local
./build/nam3_sim ../data_local/model_v6.nam3
# Or start the phone/browser remote interface on http://localhost:8090:
./build/nam3_web ../data_local/model_v6.nam3
```

## Acknowledgments & Resources

UniversalNAM builds directly on several open-source projects, datasets, and research ideas:

- **[Neural Amp Modeler (NAM)](https://github.com/sdatkinson/neural-amp-modeler):** The WaveNet amp-modeling architecture, calibration probe, and open `.nam` model ecosystem by Steven Atkinson.
- **[TONE3000](https://www.tone3000.com/):** The community repository of `.nam` amplifier captures and speaker cabinet / reverb impulse responses used to distill and calibrate the 3,258-amp embedding space.
- **[LiveWDF](https://github.com/Yahiake/LiveWDF):** Real-time Wave Digital Filter circuit simulation and editable analog pedal schematics.
- **[OpenAIR (University of York)](https://www.openair.hosted.york.ac.uk/):** Open acoustic impulse response library used for realistic room and hall convolution reverbs.
- **[UMAP](https://github.com/lmcinnes/umap):** 2D manifold projection for navigating the learned 192D amp embedding space.
- **Conditioning foundations:** FiLM ([Perez et al., 2018](https://arxiv.org/abs/1709.07871)) and CondConv ([Yang et al., 2019](https://arxiv.org/abs/1904.04971)).

## Citation

If you build on UniversalNAM or find this useful in your work, please cite:

```bibtex
@misc{pepino2026universalnam,
  title  = {Universal Neural Amp Modeling: Packing 3,258 Guitar Amplifiers into One Real-Time WaveNet},
  author = {Pepino, Leonardo},
  year   = {2026},
  url    = {https://leonardopepino.latentsound.com/blog/2026/universal-nam/}
}
```

## Disclaimer

All amplifier, speaker cabinet, pedal, and manufacturer names referenced in preset labels, screenshots, or metadata are trademarks of their respective owners. Preset names are inherited from community-submitted capture metadata on TONE3000 and are used strictly for descriptive, educational, and research identification. UniversalNAM is not affiliated with, endorsed by, or sponsored by any amplifier, pedal, or audio equipment manufacturer, and no original third-party `.nam` files or impulse responses are redistributed in this repository. This is an independent personal project and does not represent the views or work of Google Deepmind.

## License

Code in this repository is released under the [MIT License](LICENSE). Third-party dependency [LiveWDF](https://github.com/Yahiake/LiveWDF) is fetched separately under its own license.
