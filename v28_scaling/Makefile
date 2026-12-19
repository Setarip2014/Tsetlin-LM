# v28 Wall #3 Scaling-Law Stack (Pure-Integer Streaming CMS + Warp-Per-Document CUDA)
UNAME_S   := $(shell uname -s)
UNAME_M   := $(shell uname -m)
PYTHON    ?= python3
CUDA_ARCH ?= native
NVCC      ?= nvcc

ifeq ($(UNAME_S),Darwin)
  CC ?= cc
  ifeq ($(UNAME_M),arm64)
    ARCH_FLAGS := -mcpu=native
  else
    ARCH_FLAGS := -march=native
  endif
  LIBOMP_PREFIX := $(firstword $(wildcard /opt/homebrew/opt/libomp /usr/local/opt/libomp))
  ifeq ($(LIBOMP_PREFIX),)
    LIBOMP_PREFIX := $(shell command -v brew >/dev/null 2>&1 && brew --prefix libomp 2>/dev/null)
  endif
  ifneq ($(wildcard $(LIBOMP_PREFIX)/include/omp.h),)
    OMP_CFLAGS  := -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
    OMP_LDFLAGS := -L$(LIBOMP_PREFIX)/lib -Wl,-rpath,$(LIBOMP_PREFIX)/lib -lomp
  else
    OMP_CFLAGS  := -Wno-unknown-pragmas
    OMP_LDFLAGS :=
  endif
  WARN_FLAGS := -Wall -Wextra -Wno-unknown-pragmas
else
  CC          ?= gcc
  ARCH_FLAGS  := -march=native
  OMP_CFLAGS  := -fopenmp
  OMP_LDFLAGS :=
  WARN_FLAGS  := -Wall -Wextra -Werror
endif

CFLAGS    := -O3 $(ARCH_FLAGS) $(OMP_CFLAGS) $(WARN_FLAGS) -shared -fPIC -I.
LDFLAGS   := $(OMP_LDFLAGS)
NVCCFLAGS := -O3 -arch=$(CUDA_ARCH) -Xcompiler -fPIC -shared -I.

.PHONY: all cpu cuda cuda-v30 audit-fp test-cpu test-gpu test-v30 test-v31 test-v32 v33_3 audit-fp-v33_3 test-v33_3 v33-4 audit-fp-v33-4 test-v33-4 v34 v34-cpu test-v34 test-v34-cpu v34-hybrid audit-fp-v34-hybrid test-v34-hybrid v34-1 audit-fp-v34-1 test-v34-1 clean

all: cpu

cpu: libv28_prefilter.so

libv28_prefilter.so: v28_stream_prefilter.c v28_integer_math.h
	$(CC) $(CFLAGS) -o $@ v28_stream_prefilter.c $(LDFLAGS)

cuda: libv28_cuda.so

cuda-v30: libv30_cuda.so

libv28_cuda.so: v28_cuda_trainer.cu v28_integer_math.h
	@if $(NVCC) $(NVCCFLAGS) -o $@ v28_cuda_trainer.cu; then \
		echo "[v28_cuda] Built $@ with -arch=$(CUDA_ARCH)"; \
	elif [ "$(CUDA_ARCH)" = "native" ]; then \
		echo "[v28_cuda] -arch=native unsupported by this nvcc; falling back to PTX JIT (-arch=compute_89)..."; \
		$(NVCC) -O3 -arch=compute_89 -Xcompiler -fPIC -shared -I. -o $@ v28_cuda_trainer.cu; \
	else \
		exit 1; \
	fi

libv30_cuda.so: v30_cuda_trainer.cu v28_integer_math.h v30_delta_mem.h
	@if $(NVCC) $(NVCCFLAGS) -o $@ v30_cuda_trainer.cu; then \
		echo "[v30_cuda] Built $@ with -arch=$(CUDA_ARCH)"; \
	elif [ "$(CUDA_ARCH)" = "native" ]; then \
		echo "[v30_cuda] -arch=native unsupported by this nvcc; falling back to PTX JIT (-arch=compute_89)..."; \
		$(NVCC) -O3 -arch=compute_89 -Xcompiler -fPIC -shared -I. -o $@ v30_cuda_trainer.cu; \
	else \
		exit 1; \
	fi

# Verify ZERO floating-point instructions in compiled C99 pre-filter binary
audit-fp: libv28_prefilter.so
	@echo "[v28] Auditing libv28_prefilter.so for floating-point instructions..."
	@FP_CNT=$$(objdump -d libv28_prefilter.so | awk '/^[[:space:]]*[0-9a-f]+:/ { m=$$0; sub(/^[^:]+:[[:space:]]*([0-9a-f]{2}[[:space:]]+)+/, "", m); split(m, a, /[[:space:]]+/); op=a[1]; if (op ~ /^(v?(add|sub|mul|div|fmadd|fmsub|sqrt|rsqrt|rcp|min|max|u?comi|cvt)[ps][sd]|f(add|sub|mul|div|ld|st|com|chs|abs))/) c++ } END { print c+0 }'); \
	echo "  FP instruction count = $$FP_CNT"; \
	test "$$FP_CNT" -eq 0

test-cpu: cpu audit-fp
	$(PYTHON) v28_scaling_law_suite.py --mode verify_math
	$(PYTHON) v28_scaling_law_suite.py --mode verify_cms

test-gpu: cpu cuda
	$(PYTHON) v28_scaling_law_suite.py --mode verify_gpu --cuda-arch $(CUDA_ARCH)

test-v30: cpu cuda-v30
	$(PYTHON) v30_scaling_suite.py --mode verify_v30 --cuda-arch $(CUDA_ARCH)

test-v31: cpu cuda-v30
	$(PYTHON) v30_scaling_suite.py --mode verify_v31 --cuda-arch $(CUDA_ARCH)

test-v32: cpu cuda-v30
	$(PYTHON) v30_scaling_suite.py --mode verify_v32 --cuda-arch $(CUDA_ARCH)

libv33_3_omp.so: ../tsetlin_v33_3_kernel.c
	$(CC) $(CFLAGS) -o $@ ../tsetlin_v33_3_kernel.c $(LDFLAGS)

audit-fp-v33_3: libv33_3_omp.so
	@echo "[v33.3] Auditing libv33_3_omp.so for floating-point instructions ($(UNAME_S)/$(UNAME_M))..."
	@FP_CNT=$$(objdump -d libv33_3_omp.so | awk '/^[[:space:]]*[0-9a-f]+:/ { m=$$0; sub(/^[^:]+:[[:space:]]*([0-9a-f]+[[:space:]]+)+/, "", m); split(m, a, /[[:space:]]+/); op=a[1]; if (op == "fmov" && m ~ /(^|[^a-zA-Z0-9_])([wx][0-9]+|[wx]zr)([^a-zA-Z0-9_]|$$)/) next; if (op ~ /^(v?(add|sub|mul|div|fmadd|fmsub|fnmadd|fnmsub|sqrt|rsqrt|rcp|min|max|u?comi|cvt|round|hadd|hsub|dp|blend)[ps][sd]|f(add|sub|mul|div|madd|msub|nmadd|nmsub|sqrt|cmp|cmpe|cvt|mov|abs|neg|min|max|csel|rint|ld|st|com|chs|init|cw)|[su]cvtf)/) c++ } END { print c+0 }'); \
	echo "  FP instruction count = $$FP_CNT"; \
	test "$$FP_CNT" -eq 0

v33_3: libv33_3_omp.so audit-fp-v33_3

test-v33_3: v33_3
	$(PYTHON) -m py_compile ../tsetlin_lm_v33_3.py v33_3_fineweb_gate.py
	$(PYTHON) ../tsetlin_lm_v33_3.py --help > /dev/null
	$(PYTHON) v33_3_fineweb_gate.py --help > /dev/null

libv34_scan_cpu.so: v34_scan_cpu.c
	$(CC) $(CFLAGS) -o $@ v34_scan_cpu.c $(LDFLAGS) -lm

libv34_scan_cuda.so: v34_scan_cuda.cu
	@if $(NVCC) $(NVCCFLAGS) -o $@ v34_scan_cuda.cu; then \
		echo "[v34_cuda] Built $@ with -arch=$(CUDA_ARCH)"; \
	elif [ "$(CUDA_ARCH)" = "native" ]; then \
		echo "[v34_cuda] -arch=native unsupported by this nvcc; falling back to PTX JIT (-arch=compute_89)..."; \
		$(NVCC) -O3 -arch=compute_89 -Xcompiler -fPIC -shared -I. -o $@ v34_scan_cuda.cu; \
	else \
		exit 1; \
	fi

v34-cpu: libv34_scan_cpu.so

v34: libv34_scan_cpu.so libv34_scan_cuda.so

test-v34-cpu: v34-cpu
	$(PYTHON) -m py_compile v34_mingru_gate.py
	$(PYTHON) v34_mingru_gate.py --mode verify

test-v34: v34
	$(PYTHON) -m py_compile v34_mingru_gate.py
	$(PYTHON) v34_mingru_gate.py --mode verify --cuda-arch $(CUDA_ARCH)

libv34_hybrid.so: ../tsetlin_v34_hybrid_kernel.c v28_integer_math.h
	$(CC) $(CFLAGS) -I.. -o $@ ../tsetlin_v34_hybrid_kernel.c $(LDFLAGS)

audit-fp-v34-hybrid: libv34_hybrid.so
	@echo "[v34-hybrid] Auditing libv34_hybrid.so for floating-point instructions ($(UNAME_S)/$(UNAME_M))..."
	@FP_CNT=$$(objdump -d libv34_hybrid.so | awk '/^[[:space:]]*[0-9a-f]+:/ { m=$$0; sub(/^[^:]+:[[:space:]]*([0-9a-f]+[[:space:]]+)+/, "", m); split(m, a, /[[:space:]]+/); op=a[1]; if (op == "fmov" && m ~ /(^|[^a-zA-Z0-9_])([wx][0-9]+|[wx]zr)([^a-zA-Z0-9_]|$$)/) next; if (op ~ /^(v?(add|sub|mul|div|fmadd|fmsub|fnmadd|fnmsub|sqrt|rsqrt|rcp|min|max|u?comi|cvt|round|hadd|hsub|dp|blend)[ps][sd]|f(add|sub|mul|div|madd|msub|nmadd|nmsub|sqrt|cmp|cmpe|cvt|mov|abs|neg|min|max|csel|rint|ld|st|com|chs|init|cw)|[su]cvtf)/) c++ } END { print c+0 }'); \
	KW_CNT=$$(grep -nE '\b(float|double)\b' ../tsetlin_v34_hybrid_kernel.c | wc -l); \
	echo "  FP instruction count = $$FP_CNT | FP keyword count = $$KW_CNT"; \
	test "$$FP_CNT" -eq 0 && test "$$KW_CNT" -eq 0

v34-hybrid: libv34_hybrid.so audit-fp-v34-hybrid

test-v34-hybrid: v34-hybrid
	$(PYTHON) -m py_compile ../tsetlin_lm_v34_hybrid.py ../tinystories_300k_bench.py ../cp1_chat_demo.py ../cp1_gpt_baseline.py
	$(PYTHON) ../tsetlin_lm_v34_hybrid.py --help > /dev/null
	$(PYTHON) ../cp1_chat_demo.py --help > /dev/null
	$(PYTHON) ../tsetlin_lm_v34_hybrid.py --mode verify

libv34_1.so: ../tsetlin_v34_1_kernel.c v28_integer_math.h
	$(CC) $(CFLAGS) -I.. -o $@ ../tsetlin_v34_1_kernel.c $(LDFLAGS)

audit-fp-v34-1: libv34_1.so
	@echo "[v34.1] Auditing libv34_1.so for floating-point instructions ($(UNAME_S)/$(UNAME_M))..."
	@FP_CNT=$$(objdump -d libv34_1.so | awk '/^[[:space:]]*[0-9a-f]+:/ { m=$$0; sub(/^[^:]+:[[:space:]]*([0-9a-f]+[[:space:]]+)+/, "", m); split(m, a, /[[:space:]]+/); op=a[1]; if (op == "fmov" && m ~ /(^|[^a-zA-Z0-9_])([wx][0-9]+|[wx]zr)([^a-zA-Z0-9_]|$$)/) next; if (op ~ /^(v?(add|sub|mul|div|fmadd|fmsub|fnmadd|fnmsub|sqrt|rsqrt|rcp|min|max|u?comi|cvt|round|hadd|hsub|dp|blend)[ps][sd]|f(add|sub|mul|div|madd|msub|nmadd|nmsub|sqrt|cmp|cmpe|cvt|mov|abs|neg|min|max|csel|rint|ld|st|com|chs|init|cw)|[su]cvtf)/) c++ } END { print c+0 }'); \
	KW_CNT=$$(grep -nE '\b(float|double)\b' ../tsetlin_v34_1_kernel.c | wc -l); \
	echo "  FP instruction count = $$FP_CNT | FP keyword count = $$KW_CNT"; \
	test "$$FP_CNT" -eq 0 && test "$$KW_CNT" -eq 0

v34-1: libv34_1.so audit-fp-v34-1

test-v34-1: v34-1
	$(PYTHON) -m py_compile ../tsetlin_lm_v34_1.py ../tinystories_300k_bench.py ../cp1_chat_demo.py
	$(PYTHON) ../tsetlin_lm_v34_1.py --help > /dev/null
	$(PYTHON) ../tsetlin_lm_v34_1.py --mode verify

libv33_4_omp.so: ../tsetlin_v33_4_kernel.c
	$(CC) $(CFLAGS) -o $@ ../tsetlin_v33_4_kernel.c $(LDFLAGS)

audit-fp-v33-4: libv33_4_omp.so
	@echo "[v33.4] Auditing libv33_4_omp.so for floating-point instructions ($(UNAME_S)/$(UNAME_M))..."
	@FP_CNT=$$(objdump -d libv33_4_omp.so | awk '/^[[:space:]]*[0-9a-f]+:/ { m=$$0; sub(/^[^:]+:[[:space:]]*([0-9a-f]+[[:space:]]+)+/, "", m); split(m, a, /[[:space:]]+/); op=a[1]; if (op == "fmov" && m ~ /(^|[^a-zA-Z0-9_])([wx][0-9]+|[wx]zr)([^a-zA-Z0-9_]|$$)/) next; if (op ~ /^(v?(add|sub|mul|div|fmadd|fmsub|fnmadd|fnmsub|sqrt|rsqrt|rcp|min|max|u?comi|cvt|round|hadd|hsub|dp|blend)[ps][sd]|f(add|sub|mul|div|madd|msub|nmadd|nmsub|sqrt|cmp|cmpe|cvt|mov|abs|neg|min|max|csel|rint|ld|st|com|chs|init|cw)|[su]cvtf)/) c++ } END { print c+0 }'); \
	KW_CNT=$$(grep -nE '\b(float|double)\b' ../tsetlin_v33_4_kernel.c | wc -l); \
	echo "  FP instruction count = $$FP_CNT | FP keyword count = $$KW_CNT"; \
	test "$$FP_CNT" -eq 0 && test "$$KW_CNT" -eq 0

v33-4: libv33_4_omp.so audit-fp-v33-4

test-v33-4: v33_3 v33-4
	$(PYTHON) -m py_compile ../tsetlin_lm_v33_4.py ../tinystories_300k_bench.py ../cp1_chat_demo.py
	$(PYTHON) ../tsetlin_lm_v33_4.py --help > /dev/null
	$(PYTHON) ../tsetlin_lm_v33_4.py --mode verify

clean:
	rm -f libv28_prefilter.so libv28_cuda.so libv30_cuda.so libv33_3_omp.so libv33_4_omp.so libv34_scan_cpu.so libv34_scan_cuda.so libv34_hybrid.so libv34_1.so
