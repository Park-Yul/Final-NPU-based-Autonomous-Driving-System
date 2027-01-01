"""두 폴더의 층별 .bin을 비교해 처음 틀린 층과 위치를 알려준다.

  python tools/compare.py golden expected
  (expected = 모델 담당의 Python 출력. 파일 이름과 HWC 순서가 같아야 한다)
"""
import os, struct, sys
import numpy as np

if len(sys.argv) != 3:
    sys.exit(__doc__)
a_dir, b_dir = sys.argv[1:]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(root, "model", "nanodet.bin"), "rb") as f:
    n = struct.unpack("<4x3I", f.read(16))[0]
    layers = [struct.unpack("<26i24s", f.read(128)) for _ in range(n)]

same = bad = missing = 0
for l in layers:
    name = "%02d_%s.bin" % (l[0], l[26].rstrip(b"\0").decode())
    pa, pb = os.path.join(a_dir, name), os.path.join(b_dir, name)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        missing += 1
        continue
    a, b = np.fromfile(pa, np.int8), np.fromfile(pb, np.int8)
    c, h, w = l[17:20]
    if a.size != b.size or a.size != c * h * w:
        print(f"{name}: 크기가 다름 {a.size} / {b.size}"); bad += 1
        continue
    if (a == b).all():
        same += 1
        continue
    bad += 1
    i = int(np.argmax(a != b))
    gap = np.abs(a.astype(int) - b).max()
    if bad <= 5:
        print(f"{name}: {np.mean(a != b):.2%} 다름, 최대 차이 {gap}, "
              f"첫 위치 세로 {i // (w * c)} 가로 {i // c % w} 채널 {i % c} ({a[i]} / {b[i]})")
print(f"같음 {same}, 다름 {bad}, 파일 없음 {missing}")
sys.exit(bad > 0 or same == 0)
