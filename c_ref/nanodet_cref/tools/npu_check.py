"""NPU 최종 출력 검사. DDR 모양은 NPU 공통조건서 v1.1 5장을 따른다.

  python tools/npu_check.py make input/random.bin golden npu
      npu/ddr_in.hex   NPU에 넣을 입력 (IN_ADDR부터)
      npu/ddr_out.hex  정답 (OUT_ADDR부터)

  python tools/npu_check.py check npu npu_out.hex
      NPU가 쓴 DDR 내용을 정답과 비교해 PASS / FAIL 출력

hex 형식: 한 줄에 8바이트, 주소가 작은 바이트가 하위([7:0], 줄의 오른쪽 끝).
테스트벤치는 reg [63:0] mem [...] 에 $readmemh로 읽고 $writememh로 저장하면 된다.
"""
import os
import sys
import numpy as np

# 이름, 골든 파일, 세로, 가로, 채널, 줄 간격, OUT_ADDR부터의 위치
OUTS = [("검출 P3", "83_head3.out.bin", 44, 60, 39, 2344, 0x00000),
        ("검출 P4", "88_head4.out.bin", 22, 30, 39, 1176, 0x1A000),
        ("검출 P5", "93_head5.out.bin", 11, 15, 39, 592, 0x21000),
        ("차선", "96_lane.out.bin", 44, 60, 3, 184, 0x23000)]
SIZE = 0x23000 + 44 * 184


def write_hex(path, data):
    with open(path, "w", newline="\n") as f:
        for row in data.reshape(-1, 8):
            f.write(row[::-1].tobytes().hex() + "\n")


def read_hex(path):
    """바이트 배열과, 값이 x/z인 자리를 돌려준다. 주석과 @주소도 처리한다."""
    data, unknown = np.zeros(SIZE, np.uint8), np.ones(SIZE, bool)
    addr = 0
    with open(path) as f:
        for line in f:
            for w in line.split("//")[0].replace("_", "").split():
                if w[0] == "@":
                    addr = int(w[1:], 16) * 8
                    continue
                if len(w) != 16:
                    sys.exit(f"한 줄이 8바이트(16글자)가 아님: {w}")
                for i in range(8):
                    b = w[14 - 2 * i:16 - 2 * i]
                    if addr + i < SIZE and not set(b.lower()) & set("xz"):
                        data[addr + i], unknown[addr + i] = int(b, 16), False
                addr += 8
    return data, unknown


def make(input_bin, gold, out):
    os.makedirs(out, exist_ok=True)
    write_hex(os.path.join(out, "ddr_in.hex"), np.fromfile(input_bin, np.uint8))  # 1440은 8의 배수
    ddr = np.zeros(SIZE, np.uint8)
    for _, name, h, w, c, stride, off in OUTS:
        rows = np.fromfile(os.path.join(gold, name), np.uint8).reshape(h, w * c)
        for y in range(h):
            ddr[off + y * stride:off + y * stride + w * c] = rows[y]
    write_hex(os.path.join(out, "ddr_out.hex"), ddr)
    print(f"{out}/ddr_in.hex, {out}/ddr_out.hex 저장")


def check(answer, npu):
    want, _ = read_hex(os.path.join(answer, "ddr_out.hex"))
    got, unknown = read_hex(npu)
    diff = (want != got) | unknown
    ok = True
    for name, _, h, w, c, stride, off in OUTS:          # 출력 사이의 빈 곳은 보지 않는다
        d = diff[off:off + h * stride]
        if not d.any():
            print(f"{name}: 같음")
            continue
        ok = False
        i = int(np.argmax(d))
        y, b = divmod(i, stride)
        where = f"가로 {b // c} 채널 {b % c}" if b < w * c else "줄 끝 0 채우기"
        val = "안 써짐(x)" if unknown[off + i] else np.int8(got[off + i])
        print(f"{name}: {int(d.sum())}바이트 다름. 처음: 세로 {y} {where}, "
              f"주소 +0x{off + i:05X}, NPU {val} / 정답 {np.int8(want[off + i])}")
    if not ok and (got.reshape(-1, 8)[:, ::-1].ravel() == want)[:44 * 2344].all():
        print("힌트: 8바이트 안의 순서가 거꾸로다")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "make":
        make(a[1], a[2], a[3])
    elif len(a) == 3 and a[0] == "check":
        sys.exit(check(a[1], a[2]))
    else:
        sys.exit(__doc__)
