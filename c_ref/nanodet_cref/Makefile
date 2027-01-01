CC     ?= gcc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra

cref: src/main.c src/nn.c src/ops.c src/nn.h
	$(CC) $(CFLAGS) src/main.c src/nn.c src/ops.c -o $@

test_ops: tests/test_ops.c src/nn.c src/ops.c src/nn.h
	$(CC) $(CFLAGS) tests/test_ops.c src/nn.c src/ops.c -o $@

test: test_ops
	./test_ops

run: cref
	./cref model/nanodet.bin input/random.bin golden

# NPU 비교용 파일 만들기 / 비교하기: make npu_check NPU=npu_out.hex
npu_files: run
	python3 tools/npu_check.py make input/random.bin golden npu

npu_check:
	python3 tools/npu_check.py check npu $(NPU)

clean:
	rm -rf cref test_ops golden

.PHONY: test run npu_files npu_check clean
