"""C에 넣을 입력 만들기: [352][480][3] (HWC) 순서, 값 0~127

  python tools/make_input.py random input/random.bin
  python tools/make_input.py 사진.jpg input/photo.bin      (Pillow 필요)

RGB 순서는 공통조건서 v1.1 2장에서 확정.
지금 가중치(이전 버전)는 0~127을 받으므로 임시로 값 // 2 를 쓴다.
카메라 직접 입력용 가중치로 바꾸면 값 - 128 로 고친다 (golden.py 기준).
"""
import sys
import numpy as np

if len(sys.argv) != 3:
    sys.exit(__doc__)
src, dst = sys.argv[1:]
if src == "random":
    x = np.random.default_rng(0).integers(0, 128, (352, 480, 3))
else:
    from PIL import Image
    x = np.asarray(Image.open(src).convert("RGB").resize((480, 352))) // 2
x.astype(np.int8).tofile(dst)
print(dst, x.shape, "최소", x.min(), "최대", x.max())
