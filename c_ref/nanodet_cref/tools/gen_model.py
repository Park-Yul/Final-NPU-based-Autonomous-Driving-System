"""모델 담당이 준 파일 -> C가 읽는 model/nanodet.bin

사용법: python tools/gen_model.py <압축 푼 폴더> model/nanodet.bin
파인튜닝이 끝나면 새 파일로 이 명령만 다시 실행하면 된다. (numpy 필요)
"""
import csv, glob, json, os, re, struct, sys
import numpy as np

OPS = dict(CONV=0, DWCONV=1, MAXPOOL=2, CONCAT_SHUFFLE=3, ADD=4)
ACTS = {None: 0, "none": 0, "LeakyReLU": 1}
RESIZE = {None: 0, "nearest_2x_up": 1, "nearest_2x_down_2y_2x": 2}


def main(src, dst):
    w_dir = os.path.join(src, "02_weights_int8")
    with open(glob.glob(os.path.join(w_dir, "nanodet*manifest.json"))[0], encoding="utf-8") as f:
        man = json.load(f)["layers"]
    with open(glob.glob(os.path.join(src, "*.csv"))[0], encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["model"].startswith("NanoDet")]
    assert len(man) == len(rows), "CSV와 manifest의 층 수가 다름"

    index, chans = {}, {}

    def source(text):
        """'stage2.0.out[뒤 24ch]' -> (층 번호, 시작 채널, 채널 수)"""
        text = text.strip()
        m = re.fullmatch(r"(?:2배 확대|1/2 축소)\((.+)\)", text)
        text = m.group(1) if m else text
        m = re.fullmatch(r"(.+)\[(앞|뒤) (\d+)ch\]", text)
        if m:
            i, n = index[m.group(1)], int(m.group(3))
            return i, (0 if m.group(2) == "앞" else chans[i] - n), n
        return index[text], 0, chans[index[text]]

    descs, bias, m0, shift, weight = [], [], [], [], []
    w_off = q_off = 0
    for i, (r, l) in enumerate(zip(rows, man)):
        assert r["name"] == l["name"] and int(r["idx"]) == l["idx"] == i, r["name"]
        g = lambda k: int(r[k])
        op = r["op"]
        parts = r["input_from"].split(" + ")
        if i == 0:                      # 첫 층은 영상을 받는다
            in0, in1 = (-1, 0, g("in_c")), (0, 0, 0)
        else:
            in0 = source(parts[0])
            in1 = source(parts[1]) if len(parts) > 1 else (0, 0, 0)
        if op == "CONCAT_SHUFFLE":
            assert in0[2] == in1[2] and in0[2] + in1[2] == g("out_c"), r["name"]
        else:
            assert in0[2] == g("in_c"), r["name"]

        d = [i, OPS[op], ACTS[l.get("act")], *in0, *in1, RESIZE[l.get("in2_resize")],
             g("kernel"), g("stride"), g("pad"), l.get("pad_val", 0),
             g("in_c"), g("in_h"), g("in_w"), g("out_c"), g("out_h"), g("out_w"), w_off, q_off,
             l.get("M1", 0), l.get("S1", 0), l.get("M2", 0), l.get("S2", 0)]
        if "weight_hex" in l:
            with open(os.path.join(w_dir, l["weight_hex"])) as f:
                w = np.array([int(x, 16) for x in f.read().split()], np.uint8)
            assert w.size == g("weight_bytes") == np.prod(l["shape_oihw"]), r["name"]
            assert len(l["bias_eff_i32"]) == len(l["m0_u16"]) == len(l["shift_u8"]) == g("out_c")
            weight.append(w)
            bias += l["bias_eff_i32"]; m0 += l["m0_u16"]; shift += l["shift_u8"]
            w_off += w.size; q_off += g("out_c")
        name = l["name"].encode()
        assert len(name) < 24
        descs.append(struct.pack("<26i24s", *d, name))
        index[l["name"]], chans[i] = i, g("out_c")

    with open(dst, "wb") as f:
        f.write(b"NDM1" + struct.pack("<3I", len(descs), q_off, w_off))
        f.write(b"".join(descs))
        f.write(np.array(bias, "<i4").tobytes() + np.array(m0, "<u2").tobytes())
        f.write(np.array(shift, "u1").tobytes() + np.concatenate(weight).tobytes())
    print(f"{dst}: {len(descs)}개 층, 가중치 {w_off} 바이트")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
