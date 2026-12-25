# Makefile — eureka-quant (Scratch-Only Build & Verification Harness)
#
# All build outputs MUST live outside the repository tree (default OUT=/tmp/eureka-quant-build).
# Never leave .o / binaries / .eukc / .lake artifacts inside the working tree.

OUT ?= /tmp/eureka-quant-build
CC ?= cc
CLANG ?= clang
GCC ?= gcc
PYTHON ?= python3

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
CFLAGS_COMMON := -std=c11 -Iinclude -Wall -Wextra -Werror
ifeq ($(UNAME_S),Darwin)
  LDFLAGS_COMMON := -lm -lpthread
  ASAN_ENV := ASAN_OPTIONS=detect_leaks=0
  SHLIB_EXT := dylib
  SHLIB_OMP :=
  CLANG_OMP :=
  CLANG_OMP_RPATH :=
  REQ_OMP_FLAG :=
else
  LDFLAGS_COMMON := -lm -ldl -lpthread
  ASAN_ENV := ASAN_OPTIONS=detect_leaks=1
  SHLIB_EXT := so
  SHLIB_OMP := -fopenmp
  CLANG_OMP := -fopenmp=libomp
  CLANG_LIBOMP_PATH := $(shell $(CLANG) -print-file-name=libomp.so 2>/dev/null)
  ifneq (,$(findstring /,$(CLANG_LIBOMP_PATH)))
    CLANG_OMP_RPATH := -Wl,-rpath,$(dir $(CLANG_LIBOMP_PATH))
  else
    CLANG_OMP_RPATH :=
  endif
  REQ_OMP_FLAG := -DEUQ_REQUIRE_OPENMP=1
endif
ENABLE_SSE42 ?= 1
ifeq ($(ENABLE_SSE42),1)
  ifneq (,$(filter x86_64 amd64 AMD64,$(UNAME_M)))
    ARCH_CRC_FLAGS := -msse4.2
  else
    ARCH_CRC_FLAGS :=
  endif
else
  ARCH_CRC_FLAGS :=
endif

CFLAGS_OPT := $(CFLAGS_COMMON) $(SHLIB_OMP) $(REQ_OMP_FLAG) $(ARCH_CRC_FLAGS)
CFLAGS_ASAN := $(CFLAGS_COMMON) $(CLANG_OMP) $(REQ_OMP_FLAG) $(ARCH_CRC_FLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
CORE_SRCS := src/euq_llm.c src/euq_imix.c
CLI_SRCS := src/euq_cli.c src/euq_llm.c
IMIX_TEST_SRCS := tests/test_euq_imix.c $(CORE_SRCS)

.PHONY: all build lib-imix check-out test-c test-gcc test-asan test-python test-lean verify clean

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
	$(CC) $(CFLAGS_OPT) -O2 $(CLI_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/euq-cli"

lib-imix: check-out
	@mkdir -p "$(OUT)"
	$(CC) $(CFLAGS_OPT) -O3 -fPIC -shared \
	  $(CORE_SRCS) -lm -lpthread -o "$(OUT)/libeuq_imix.$(SHLIB_EXT)"
	@ls -lh "$(OUT)/libeuq_imix.$(SHLIB_EXT)"

test-c: check-out
	@mkdir -p "$(OUT)/bin" "$(OUT)/tmp_llm" "$(OUT)/tmp_imix"
	$(CC) $(CFLAGS_OPT) -O2 tests/test_euq_llm.c src/euq_llm.c $(LDFLAGS_COMMON) -o "$(OUT)/bin/test_euq_llm"
	$(CC) $(CFLAGS_OPT) -O2 $(IMIX_TEST_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/bin/test_euq_imix"
	$(CC) $(CFLAGS_OPT) -O2 $(CLI_SRCS) $(LDFLAGS_COMMON) -o "$(OUT)/bin/euq-cli"
	"$(OUT)/bin/test_euq_llm" --dir "$(OUT)/tmp_llm"
	"$(OUT)/bin/test_euq_imix" --dir "$(OUT)/tmp_imix"
	"$(OUT)/bin/euq-cli" verify "$(OUT)/tmp_llm/test_euq_llm_roundtrip.eukc" --strict --json | grep -q '"ok":true'
	"$(OUT)/bin/euq-cli" inspect "$(OUT)/tmp_llm/test_euq_llm_roundtrip.eukc" --json | grep -q '"n_tensors":5'
	@echo "PASS: test-c ($(CC)) all unit tests & CLI checks passed."

test-gcc:
	$(MAKE) CC="$(GCC)" OUT="$(OUT)/gcc" test-c

test-asan: check-out
	@mkdir -p "$(OUT)/asan/bin" "$(OUT)/asan/tmp_llm" "$(OUT)/asan/tmp_imix"
	$(CLANG) $(CFLAGS_ASAN) \
	  tests/test_euq_llm.c src/euq_llm.c $(CLANG_OMP_RPATH) $(LDFLAGS_COMMON) -o "$(OUT)/asan/bin/test_euq_llm"
	$(CLANG) $(CFLAGS_ASAN) \
	  $(IMIX_TEST_SRCS) $(CLANG_OMP_RPATH) $(LDFLAGS_COMMON) -o "$(OUT)/asan/bin/test_euq_imix"
	$(CLANG) $(CFLAGS_ASAN) \
	  $(CLI_SRCS) $(CLANG_OMP_RPATH) $(LDFLAGS_COMMON) -o "$(OUT)/asan/bin/euq-cli"
	$(ASAN_ENV) "$(OUT)/asan/bin/test_euq_llm" --dir "$(OUT)/asan/tmp_llm"
	$(ASAN_ENV) "$(OUT)/asan/bin/test_euq_imix" --dir "$(OUT)/asan/tmp_imix"
	$(ASAN_ENV) "$(OUT)/asan/bin/euq-cli" verify "$(OUT)/asan/tmp_llm/test_euq_llm_roundtrip.eukc" --strict --json | grep -q '"ok":true'
	$(ASAN_ENV) "$(OUT)/asan/bin/euq-cli" inspect "$(OUT)/asan/tmp_llm/test_euq_llm_roundtrip.eukc" --json | grep -q '"n_tensors":5'
	@echo "PASS: test-asan ($(CLANG) ASan+UBSan) all unit tests & CLI checks passed."

test-python: build lib-imix
	$(PYTHON) tests/test_euq_python_audit.py --lib "$(OUT)/libeuq_imix.$(SHLIB_EXT)" --cli "$(OUT)/euq-cli"

test-lean: check-out
	@set -eu; \
	rm -rf "$(OUT)/lean-build"; \
	cp -R lean "$(OUT)/lean-build"; \
	rm -rf "$(OUT)/lean-build/.lake"; \
	cd "$(OUT)/lean-build" && lake build

verify: build lib-imix test-c test-asan
	@git diff --check

clean: check-out
	rm -rf "$(OUT)"
