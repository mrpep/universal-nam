CXX := g++
ARCH := $(shell uname -m)
CXXFLAGS := -std=c++20 -O3 -march=native -ffast-math -fno-finite-math-only -Wall -Wextra -Wno-unused-parameter -pthread
LIVEWDF_DIR := third_party/LiveWDF
LIVEWDF_INC := -isystem $(LIVEWDF_DIR)/src
LIVEWDF_FLAGS := -std=c++20 -O3 -march=native -I$(LIVEWDF_DIR)/src -DLIVEWDF_VERSION_STRING=\"0.1.0\" -pthread -Wno-unused-parameter
ifeq ($(ARCH),x86_64)
LIVEWDF_FLAGS += -DLIVEWDF_BUILD_AVX2
endif
BUILD_DIR := build
LIVEWDF_OBJ_DIR := $(BUILD_DIR)/livewdf_obj

LIVEWDF_SRCS := $(shell find $(LIVEWDF_DIR)/src -name '*.cpp' | sort)
LIVEWDF_OBJS := $(patsubst $(LIVEWDF_DIR)/src/%.cpp,$(LIVEWDF_OBJ_DIR)/%.o,$(LIVEWDF_SRCS))
LIVEWDF_LIB  := $(BUILD_DIR)/liblivewdf.a

DSP_HDRS := dsp/model_format.hpp dsp/clone_capture.hpp dsp/film_projector.hpp dsp/film_a2_wavenet.hpp dsp/standard_a2_wavenet.hpp dsp/wdf_pedals.hpp dsp/effects.hpp dsp/ir_reverb.hpp dsp/experimental_fx.hpp dsp/generative_fx.hpp dsp/creative_fx.hpp dsp/midi_router.hpp dsp/livewdf_bridge.hpp dsp/pedalboard.hpp
UI_HDRS  := ui/fb_gfx.hpp ui/schematic_view.hpp ui/umap_view.hpp ui/kaoss_ui.hpp

.PHONY: all clean bench sim web livewdf fetch-livewdf

all: $(BUILD_DIR)/nam3_parity_bench $(BUILD_DIR)/nam3_sim $(BUILD_DIR)/nam3_web

fetch-livewdf:
	@if [ ! -d "$(LIVEWDF_DIR)/src" ]; then \
		mkdir -p third_party && \
		git clone --depth 1 https://github.com/Yahiake/LiveWDF.git $(LIVEWDF_DIR); \
	fi

livewdf: $(LIVEWDF_LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# AVX2/FMA dispatched kernels on x86_64 only (kept out of LTO per LiveWDF CMakeLists.txt)
ifeq ($(ARCH),x86_64)
$(LIVEWDF_OBJ_DIR)/wdf/RuntimeKernelsAvx2.o: $(LIVEWDF_DIR)/src/wdf/RuntimeKernelsAvx2.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(LIVEWDF_FLAGS) -mavx2 -mfma -fno-lto -c $< -o $@
endif

$(LIVEWDF_OBJ_DIR)/%.o: $(LIVEWDF_DIR)/src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(LIVEWDF_FLAGS) -c $< -o $@

$(LIVEWDF_LIB): $(LIVEWDF_OBJS) | $(BUILD_DIR)
	ar rcs $@ $(LIVEWDF_OBJS)

# Strict IEEE float (no -ffast-math) for bit-exact parity benchmark verification
$(BUILD_DIR)/nam3_parity_bench: desktop/parity_bench.cpp $(DSP_HDRS) $(LIVEWDF_LIB) | $(BUILD_DIR)
	$(CXX) -std=c++20 -O3 -march=native $(LIVEWDF_INC) -Wall -Wextra -Wno-unused-parameter -pthread $< $(LIVEWDF_LIB) -o $@

$(BUILD_DIR)/nam3_sim: desktop/main_x11.cpp desktop/audio_pulse_dl.hpp desktop/wav_reader.hpp $(DSP_HDRS) $(UI_HDRS) $(LIVEWDF_LIB) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LIVEWDF_INC) $< $(LIVEWDF_LIB) -o $@ -lX11 -ldl

$(BUILD_DIR)/nam3_web: desktop/main_web.cpp desktop/wav_reader.hpp $(DSP_HDRS) $(UI_HDRS) $(LIVEWDF_LIB) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LIVEWDF_INC) $< $(LIVEWDF_LIB) -o $@

clean:
	rm -rf $(BUILD_DIR)
