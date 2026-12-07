# SphygmosNet C++ engine — dependency-free inference + streaming pipeline.
#
# make            — build sphygmos-cli (inference) and sphygmos-stream (streaming pipeline)
# make validate   — build + run numeric validation against PyTorch reference
#
# On macOS the build uses the Accelerate framework (im2col + sgemm conv, vectorized erf).
# Elsewhere it falls back to portable branch-free loops (same numerics, slower).

CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
    CXXFLAGS += -march=native -DSPHYG_USE_ACCELERATE -DACCELERATE_NEW_LAPACK
    LDFLAGS += -framework Accelerate
endif

RUNTIME_SRCS = sphygmos_runtime.cpp
STREAM_SRCS = wfdb.cpp dsp.cpp qrs.cpp features.cpp sphygmos_runtime.cpp sphygmos_stream.cpp
CLI_SRCS = sphygmos_runtime.cpp sphygmos_cli.cpp

all: sphygmos-cli sphygmos-stream

sphygmos-cli: $(CLI_SRCS) sphygmos_runtime.hpp
	$(CXX) $(CXXFLAGS) -I. $(CLI_SRCS) -o $@ $(LDFLAGS)

sphygmos-stream: $(STREAM_SRCS) sphygmos_runtime.hpp wfdb.hpp dsp.hpp qrs.hpp features.hpp generated_sos.hpp
	$(CXX) $(CXXFLAGS) -I. $(STREAM_SRCS) -o $@ $(LDFLAGS)

validate: all
	cd .. && .venv/bin/python scripts/validate_cpp_engine.py || python3 scripts/validate_cpp_engine.py

clean:
	rm -f sphygmos-cli sphygmos-stream

.PHONY: all validate clean
