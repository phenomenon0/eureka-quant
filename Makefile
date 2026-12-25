# Makefile — eureka-quant (Scratch-Only Build & Verification Harness)
#
# All build outputs MUST live outside the repository tree (default OUT=/tmp/eureka-quant-build).
# Never leave .o / binaries / .eukc / .lake artifacts inside the working tree.

OUT ?= /tmp/eureka-quant-build
CC ?= cc
CLANG ?= clang
GCC ?= gcc
METAL_STD ?= auto

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
CFLAGS_COMMON := -std=c11 -Iinclude -Wall -Wextra -Werror
ifeq ($(UNAME_S),Darwin)
  LDFLAGS_COMMON := -lm -lpthread
  ASAN_ENV := ASAN_OPTIONS=detect_leaks=0
  SHLIB_EXT := dylib
  SHLIB_OMP :=
else
  LDFLAGS_COMMON := -lm -ldl -lpthread
  ASAN_ENV := ASAN_OPTIONS=detect_leaks=1
  SHLIB_EXT := so
  SHLIB_OMP := -fopenmp
endif
ifneq (,$(filter x86_64 amd64 AMD64,$(UNAME_M)))
  CUDA_HOST_ARCH_FLAGS := -Xcompiler -msse4.2
else
  CUDA_HOST_ARCH_FLAGS :=
endif

CORE_SRCS := src/euq_llm.c src/euq_dit.c src/euq_mm.c src/euq_imix.c src/euq_planner.c
CLI_SRCS := src/euq_cli.c $(CORE_SRCS)
REPACK_SRCS := src/euq_inkling_repack.c src/euq_llm.c src/euq_imix.c src/vendor/clef3/json.c
IMIX_TEST_SRCS := tests/test_euq_imix.c src/euq_imix.c src/euq_planner.c src/euq_llm.c src/vendor/clef3/json.c

.PHONY: all build lib-imix lib-cuda-rt check-out test-c test-gcc test-asan test-metal test-lean verify clean

all: build

check-out:
	@repo_abs=$$(cd "$(CURDIR)" && pwd -P); \
	out_abs=$$(mkdir -p "$(OUT)" && cd "$(OUT)" && pwd -P); \
	case "$$out_abs" in \
	  "$$repo_abs"|"$$repo_abs"/*) \
	    echo "ERROR: OUT ($$out_abs) must be outside the repository ($$repo_abs)" >&2; \
	    exit 1 ;; \
	esac

build: check-out
	@mkdir -p "$(OUT)"
	$(CC) $(CFLAGS_COMMON) -O2 $(CLI_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/euq-cli"
	$(CC) $(CFLAGS_COMMON) -O2 $(REPACK_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/euq-inkling-repack"

lib-imix: check-out
	@mkdir -p "$(OUT)"
	$(CC) $(CFLAGS_COMMON) -O3 -fPIC -shared $(SHLIB_OMP) \
	  src/euq_imix.c src/euq_llm.c -lm -lpthread -o "$(OUT)/libeuq_imix.$(SHLIB_EXT)"
	@ls -lh "$(OUT)/libeuq_imix.$(SHLIB_EXT)"

CUDA_ARCH ?= sm_86
lib-cuda-rt: check-out
	@mkdir -p "$(OUT)"
	nvcc -O3 -arch=$(CUDA_ARCH) -Xcompiler -fPIC $(CUDA_HOST_ARCH_FLAGS) -shared \
	  -Iinclude -Ikernels/cuda kernels/cuda/euq_cuda_rt.cu -o "$(OUT)/libeuq_cuda_rt.$(SHLIB_EXT)"
	@ls -lh "$(OUT)/libeuq_cuda_rt.$(SHLIB_EXT)"

test-c: check-out
	@mkdir -p "$(OUT)/bin" "$(OUT)/tmp_llm" "$(OUT)/tmp_mm" "$(OUT)/tmp_imix"
	$(CC) $(CFLAGS_COMMON) -O2 tests/test_euq_llm.c src/euq_llm.c $(LDFLAGS_COMMON) -o "$(OUT)/bin/test_euq_llm"
	$(CC) $(CFLAGS_COMMON) -O2 $(IMIX_TEST_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/bin/test_euq_imix"
	$(CC) $(CFLAGS_COMMON) -O2 tests/euq_dit_test.c src/euq_dit.c $(LDFLAGS_COMMON) -o "$(OUT)/bin/euq_dit_test"
	$(CC) $(CFLAGS_COMMON) -O2 tests/euq_mm_test.c src/euq_mm.c $(LDFLAGS_COMMON) -o "$(OUT)/bin/euq_mm_test"
	$(CC) $(CFLAGS_COMMON) -O2 $(CLI_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/bin/euq-cli"
	$(CC) $(CFLAGS_COMMON) -O2 $(REPACK_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/bin/euq-inkling-repack"
	"$(OUT)/bin/test_euq_llm" --dir "$(OUT)/tmp_llm"
	"$(OUT)/bin/test_euq_imix" --dir "$(OUT)/tmp_imix"
	"$(OUT)/bin/euq_dit_test"
	"$(OUT)/bin/euq_mm_test" --dir "$(OUT)/tmp_mm"
	"$(OUT)/bin/euq-cli" plan inkling --tier balanced --json | grep -q '"ok":true.*"Inkling-2-Mini'
	"$(OUT)/bin/euq-cli" plan qwen4 --tier balanced --json | grep -q '"ok":true.*"Qwen4-35B-A3B'
	"$(OUT)/bin/euq-cli" verify "$(OUT)/tmp_llm/test_euq_llm_roundtrip.eukc" --strict --json | grep -q '"ok":true'
	"$(OUT)/bin/euq-cli" inspect "$(OUT)/tmp_llm/test_euq_llm_roundtrip.eukc" --json | grep -q '"n_tensors":5'
	"$(OUT)/bin/euq-inkling-repack" --help | grep -q 'euq_inkling_repack'
	@echo "PASS: test-c ($(CC)) all unit tests & CLI smoke checks passed."

test-gcc:
	$(MAKE) CC="$(GCC)" OUT="$(OUT)/gcc" test-c

test-asan: check-out
	@mkdir -p "$(OUT)/asan/bin" "$(OUT)/asan/tmp_llm" "$(OUT)/asan/tmp_mm" "$(OUT)/asan/tmp_imix"
	$(CLANG) $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	  tests/test_euq_llm.c src/euq_llm.c $(LDFLAGS_COMMON) -o "$(OUT)/asan/bin/test_euq_llm"
	$(CLANG) $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	  $(IMIX_TEST_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/asan/bin/test_euq_imix"
	$(CLANG) $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	  tests/euq_dit_test.c src/euq_dit.c $(LDFLAGS_COMMON) -o "$(OUT)/asan/bin/euq_dit_test"
	$(CLANG) $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	  tests/euq_mm_test.c src/euq_mm.c $(LDFLAGS_COMMON) -o "$(OUT)/asan/bin/euq_mm_test"
	$(CLANG) $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	  $(CLI_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/asan/bin/euq-cli"
	$(CLANG) $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	  $(REPACK_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/asan/bin/euq-inkling-repack"
	$(ASAN_ENV) "$(OUT)/asan/bin/test_euq_llm" --dir "$(OUT)/asan/tmp_llm"
	$(ASAN_ENV) "$(OUT)/asan/bin/test_euq_imix" --dir "$(OUT)/asan/tmp_imix"
	$(ASAN_ENV) "$(OUT)/asan/bin/euq_dit_test"
	$(ASAN_ENV) "$(OUT)/asan/bin/euq_mm_test" --dir "$(OUT)/asan/tmp_mm"
	$(ASAN_ENV) "$(OUT)/asan/bin/euq-cli" plan inkling --tier balanced --json | grep -q '"ok":true.*"Inkling-2-Mini'
	$(ASAN_ENV) "$(OUT)/asan/bin/euq-cli" plan qwen4 --tier balanced --json | grep -q '"ok":true.*"Qwen4-35B-A3B'
	$(ASAN_ENV) "$(OUT)/asan/bin/euq-cli" verify "$(OUT)/asan/tmp_llm/test_euq_llm_roundtrip.eukc" --strict --json | grep -q '"ok":true'
	$(ASAN_ENV) "$(OUT)/asan/bin/euq-cli" inspect "$(OUT)/asan/tmp_llm/test_euq_llm_roundtrip.eukc" --json | grep -q '"n_tensors":5'
	$(ASAN_ENV) "$(OUT)/asan/bin/euq-inkling-repack" --help | grep -q 'euq_inkling_repack'
	@echo "PASS: test-asan ($(CLANG) ASan+UBSan) all unit tests & CLI smoke checks passed."

test-metal: check-out
	@set -eu; \
	mkdir -p "$(OUT)/metal"; \
	if ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then \
	  tc=$$(xcodebuild -showComponent MetalToolchain 2>/dev/null | sed -n 's/^Toolchain Identifier:[[:space:]]*//p' | head -n 1); \
	  if [ -n "$$tc" ]; then export TOOLCHAINS="$$tc"; fi; \
	fi; \
	std="$(METAL_STD)"; \
	if [ "$$std" = "auto" ]; then \
	  for cand in metal4.1 metal4.0 metal3.2 metal3.1; do \
	    if printf 'kernel void _probe(){}\n' | xcrun -sdk macosx metal -std="$$cand" -x metal -c - -o "$(OUT)/metal/_probe.air" >/dev/null 2>&1; then \
	      std="$$cand"; break; \
	    fi; \
	  done; \
	fi; \
	echo "[metal] compiling shaders with -std=$$std -O3 -Wall -Wextra -Werror"; \
	xcrun -sdk macosx metal -std="$$std" -O3 -Wall -Wextra -Werror \
	  -c kernels/metal/euq_metal.metal -o "$(OUT)/metal/euq_metal.air"; \
	xcrun -sdk macosx metallib "$(OUT)/metal/euq_metal.air" -o "$(OUT)/metal/euq_metal.metallib"; \
	xcrun -sdk macosx metal -std="$$std" -O3 -Wall -Wextra -Werror \
	  -c kernels/metal/llb_inkling_peak_metal.metal -o "$(OUT)/metal/llb_inkling_peak_metal.air"; \
	xcrun -sdk macosx metallib "$(OUT)/metal/llb_inkling_peak_metal.air" -o "$(OUT)/metal/llb_inkling_peak_metal.metallib"; \
	ls -lh "$(OUT)/metal/euq_metal.metallib" "$(OUT)/metal/llb_inkling_peak_metal.metallib"

test-lean: check-out
	@set -eu; \
	rm -rf "$(OUT)/lean-build"; \
	cp -R lean "$(OUT)/lean-build"; \
	rm -rf "$(OUT)/lean-build/.lake"; \
	cd "$(OUT)/lean-build" && lake build

verify: test-c test-asan
	@git diff --check

clean: check-out
	rm -rf "$(OUT)"
