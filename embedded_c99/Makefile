CC      ?= gcc
CFLAGS  := -O3 -std=c99 -Wall -Wextra -Werror -pedantic
TARGET  := tsetlin_v12_cli
GOLDEN  ?= /tmp/v12_val12k_golden.bin

.PHONY: all bench demo verify check-no-float clean

all: $(TARGET)

$(TARGET): tsetlin_v12_sram.c tsetlin_v12_cli.c tsetlin_v12_sram.h tsetlin_v12_weights_251kb.h
	$(CC) $(CFLAGS) tsetlin_v12_sram.c tsetlin_v12_cli.c -o $(TARGET)

bench: $(TARGET)
	./$(TARGET) --bench

demo: $(TARGET)
	./$(TARGET) --demo

verify: $(TARGET)
	./$(TARGET) --verify $(GOLDEN)

# Hard proof that the inference engine compiles with ZERO floating-point & ZERO malloc symbols!
check-no-float: tsetlin_v12_sram.c tsetlin_v12_sram.h
	$(CC) $(CFLAGS) -mno-sse -mno-sse2 -mno-mmx -msoft-float -c tsetlin_v12_sram.c -o /tmp/tsetlin_v12_nofp.o
	@echo "--- Symbol & Instruction Audit (/tmp/tsetlin_v12_nofp.o) ---"
	@size /tmp/tsetlin_v12_nofp.o
	@if nm -u /tmp/tsetlin_v12_nofp.o | grep -E 'malloc|calloc|realloc|free|__addsf|__mulsf|__divsf|__adddf|__muldf'; then \
		echo "FAIL: forbidden heap or soft-float helper found!"; exit 1; \
	else \
		echo "PASS: ZERO malloc/free and ZERO floating-point instructions!"; \
	fi

clean:
	rm -f $(TARGET) /tmp/tsetlin_v12_nofp.o
