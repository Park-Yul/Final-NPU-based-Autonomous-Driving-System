# NanoDet 골든모델

입력 영상 한 장에 대한 **NPU의 정답**을 만들고, NPU 출력이 맞는지 검사한다.
계산식과 메모리 모양은 NPU 공통조건서 v1.1의 4장, 5장을 따른다.

- NPU 팀은 **1, 2번**만 읽으면 된다. C 컴파일은 필요 없고 Python과 numpy만 있으면 된다.
- 골든모델을 고치거나 다시 뽑을 사람은 4번부터 읽는다.

> **주의: 가중치가 같아야 한다.** 지금 정답은 12/23에 배포된 INT8 가중치(`nanodet_05x_canonical`)로 만들었다.
> 입력 값은 0~127, conv1의 패딩 값은 0이다. 카메라 직접 입력용 가중치가 나오면 정답도 다시 배포한다.

## 1. NPU 출력 검사하기

**① 테스트벤치에서 입력을 읽고, 끝나면 출력을 저장한다.**

```verilog
reg [63:0] in_mem  [0:63359];   // IN_ADDR부터
reg [63:0] out_mem [0:18931];   // OUT_ADDR부터. 번호 = (DDR 주소 - OUT_ADDR) / 8

initial $readmemh("npu/ddr_in.hex", in_mem);

// STATUS 완료가 1이 된 뒤
$writememh("npu_out.hex", out_mem);
```

**② 비교한다.**

```
python tools/npu_check.py check npu npu_out.hex
```

**③ 결과를 본다.** 틀리면 출력마다 처음 틀린 위치가 나온다.

```
검출 P3: 1바이트 다름. 처음: 세로 1 가로 1 채널 17, 주소 +0x00960, NPU 0 / 정답 4
검출 P4: 같음
검출 P5: 같음
차선: 같음
FAIL
```

## 2. 파일 형식

`npu/ddr_in.hex`, `npu/ddr_out.hex`는 한 줄에 8바이트다. **주소가 작은 바이트가 `[7:0]`**(줄의 오른쪽 끝)이다.

입력은 352×480×3, HWC, RGB 순서이고 한 줄 간격은 1440바이트다.

| 출력 | 세로×가로×채널 | 한 줄 | 줄 간격 | OUT_ADDR부터 |
|---|---|---|---|---|
| 검출 P3 | 44×60×39 | 2340 | 2344 | `0x00000` |
| 검출 P4 | 22×30×39 | 1170 | 1176 | `0x1A000` |
| 검출 P5 | 11×15×39 | 585 | 592 | `0x21000` |
| 차선 | 44×60×3 | 180 | 184 | `0x23000` |

- 한 줄이 8의 배수가 되도록 뒤를 0으로 채우고, 이 0도 검사한다.
- 출력과 출력 사이의 빈 곳은 검사하지 않는다.
- 39채널 순서는 종류 6, 박스 32, 거리 1이다.

## 3. 어느 층부터 틀렸는지 찾기

최종 출력이 틀리면 층별 정답과 앞에서부터 비교한다. 층별 정답은 이렇게 만든다(gcc 필요).

```
gcc -O2 -std=c99 src/main.c src/nn.c src/ops.c -o cref
./cref model/nanodet.bin input/random.bin golden --hex
```

`golden/번호_층이름.hex`가 97개 생긴다. 번호와 이름은 `공통_층목록.csv`와 같다.
**최종 출력 파일과 형식이 다르다.** 한 줄에 1바이트, HWC 순서이고 줄 끝을 0으로 채우지 않는다.
한 층만 필요하면 `--until 0`처럼 마지막 층 번호를 붙인다(0번부터 그 층까지 나온다).

## 4. 정답 다시 만들기

| 할 일 | 명령 |
|---|---|
| 함수별 테스트 | `make test` |
| 97층 실행, 층별 출력 저장 | `make run` |
| `npu/`의 입력과 정답 다시 만들기 | `make npu_files` |
| 가중치 바꾸기 | `python tools/gen_model.py <압축 푼 폴더> model/nanodet.bin` |
| 다른 골든모델의 층별 `.bin`과 비교 | `python tools/compare.py golden <폴더>` |

| 파일 | 내용 |
|---|---|
| `src/ops.c` | 연산 구현 (CONV, DWCONV, MAXPOOL, CONCAT_SHUFFLE, ADD, requant) |
| `src/nn.c`, `src/nn.h` | 층 정보와 층 실행 |
| `src/main.c` | 파일 읽기와 저장 |
| `tests/test_ops.c` | 함수별 테스트 |
| `model/nanodet.bin` | 층 설정 97개와 가중치 |
| `input/random.bin` | 무작위 입력 한 장 |

## 5. 확인한 것과 남은 것

- [x] 팀의 Python 골든모델(`golden.py`, `quant_utils.py`)과 97층 출력이 모두 같음 (같은 입력, 같은 가중치)
- [ ] 카메라 직접 입력용 가중치로 바꾸기. `golden.py`는 입력을 p - 128, conv1 패딩을 -128로 계산한다.
      바꿀 때 `tools/make_input.py`의 `// 2`를 `- 128`로 고친다.
- [ ] 실제 NPU 시뮬레이션 출력으로 검사해 보기
