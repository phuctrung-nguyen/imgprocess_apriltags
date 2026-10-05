"""Bước 11 — Đánh giá & so sánh các phương pháp trên ảnh thật có nhãn.

Chạy:  python3 -m src.evaluation.evaluate                         # bộ data/raw/tags
       python3 -m src.evaluation.evaluate --data data/raw/test_new

Phương pháp so sánh:
  official   thư viện AprilTag chính thức (pupil-apriltags) — mốc
  single     1 model YOLO11n-pose 238 lớp (họ+ID), góc lấy thẳng từ keypoint
  hamming    2 giai đoạn: YOLO 6 họ -> tinh chỉnh góc -> bảng mã Hamming
  cnn        2 giai đoạn: YOLO 6 họ -> tinh chỉnh góc -> CNN đọc ID

Chỉ số (một tag được tính là "đúng" khi đúng họ + ID và tứ giác trùng nhãn, lệch < 30% cạnh):
  recall         tỉ lệ tag có nhãn được nhận đúng
  wrong / extra  kết quả sai họ/ID tại chỗ có tag  /  kết quả ở chỗ không có tag
  corner err     max lệch 4 góc so với nhãn (px), đúng thứ tự góc
  pose           khoảng cách / hướng từ PnP so với PnP trên góc nhãn
  ms/ảnh         thời gian xử lý trung bình
Tách theo gần (< 50 cm) / xa (>= 50 cm).

Lưu ý: nhãn ảnh thật do thư viện chính thức tạo -> 'official' được lợi thế khi so góc (nhãn = chính nó).
Kết quả lưu ở experiments/eval_<tên bộ>.md và .csv
"""

import argparse
import csv
import glob
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from src.calibration.calibrate import load_calibration
from src.core.camera import ROOT, load_config
from src.core.dictionaries import FAMILY_NAMES
from src.core.pose import estimate_pose, tag_size

OUT = ROOT / "experiments"


# --- các phương pháp: mỗi cái trả list dict(family, id, corners) --------------------------------
def method_official():
    from src.detection.official_detector import OfficialDetector
    det = OfficialDetector()
    return lambda img: det.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def method_single(path=ROOT / "runs" / "tag_pose" / "weights" / "best.pt", conf=0.05):
    import yaml
    from ultralytics import YOLO
    model = YOLO(str(path))
    names = yaml.safe_load((ROOT / "data" / "generated" / "synth" / "dataset.yaml").read_text())["names"]

    def run(img):
        r = model.predict(img, imgsz=960, conf=conf, verbose=False)[0]
        out = []
        for c, k in zip(r.boxes.cls.cpu().numpy(), r.keypoints.xy.cpu().numpy()):
            fam, tid = names[int(c)].split(":")
            out.append({"family": fam, "id": int(tid), "corners": k.astype(np.float64)})
        return out
    return run


def method_pipeline(reader):
    from src.detection.pipeline import TagPipeline
    pipe = TagPipeline(id_reader=reader)
    return lambda img: pipe.detect(img)


METHODS = {"official": method_official, "single": method_single,
           "hamming": lambda: method_pipeline("hamming"), "cnn": lambda: method_pipeline("cnn")}


# --- chấm điểm ------------------------------------------------------------------------------
def rot_angle_deg(R1, R2):
    return math.degrees(math.acos(np.clip((np.trace(R1 @ R2.T) - 1) / 2, -1, 1)))


def evaluate(method_name, run, items, K, dist, sizes):
    rows, extra, wrong, times = [], 0, 0, []
    run(cv2.imread(items[0][0]))          # chạy khởi động (nạp model lên GPU) — không tính giờ
    for img_path, gts in items:
        img = cv2.imread(img_path)
        t0 = time.time()
        preds = run(img)
        times.append(time.time() - t0)
        used = set()
        for g in gts:
            gp, side = g["corners"], np.linalg.norm(g["corners"][1] - g["corners"][0])
            # dự đoán trùng vị trí (bỏ qua thứ tự góc)
            near = [j for j, p in enumerate(preds) if j not in used and
                    min(np.abs(np.roll(p["corners"], s, axis=0) - gp).max() for s in range(4)) < 0.3 * side]
            ok = [j for j in near if (preds[j]["family"], preds[j]["id"]) == (g["family"], g["id"])]
            row = {"method": method_name, "image": Path(img_path).name, "family": g["family"], "id": g["id"],
                   "distance_label": g["distance"], "correct": bool(ok)}
            if ok:
                j = ok[0]
                used.add(j)
                pc = np.asarray(preds[j]["corners"], np.float64)
                row["corner_err"] = float(np.abs(pc - gp).max())
                size = tag_size(sizes, g["family"], g["id"])
                pp, pg = estimate_pose(pc, size, K, dist), estimate_pose(gp, size, K, dist)
                if pp and pg:
                    row["dist_err_mm"] = abs(pp["distance"] - pg["distance"]) * 1000
                    row["rot_err_deg"] = rot_angle_deg(pp["R"], pg["R"])
            elif near:
                used.add(near[0])
                wrong += 1
            rows.append(row)
        extra += len(preds) - len(used)
    return rows, wrong, extra, float(np.mean(times) * 1000)


def summarize(rows, wrong, extra, ms):
    def stats(sub):
        c = [r for r in sub if r["correct"]]
        ce = [r["corner_err"] for r in c]
        de = [r["dist_err_mm"] for r in c if "dist_err_mm" in r]
        re = [r["rot_err_deg"] for r in c if "rot_err_deg" in r]
        med = lambda v: float(np.median(v)) if v else float("nan")
        return {"n": len(sub), "recall": len(c) / max(len(sub), 1), "corner_med": med(ce),
                "corner_p90": float(np.percentile(ce, 90)) if ce else float("nan"),
                "dist_med": med(de), "rot_med": med(re)}
    near = [r for r in rows if r["distance_label"] < 0.5]
    far = [r for r in rows if r["distance_label"] >= 0.5]
    return {"all": stats(rows), "near": stats(near), "far": stats(far), "wrong": wrong, "extra": extra, "ms": ms}


def load_items(data_dir):
    items = []
    for f in sorted(glob.glob(str(Path(data_dir) / "*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if d.get("corner_convention") != "opencv":
            raise SystemExit(f"{f}: nhãn chưa theo quy ước OpenCV (thiếu corner_convention)")
        gts = [{"family": t["family"], "id": t["id"], "corners": np.array(t["corners"], np.float64),
                "distance": t["distance_m"]} for t in d["tags"]]
        items.append((str(Path(f).with_name(d["image"])), gts))
    return items


def main():
    ap = argparse.ArgumentParser(description="So sánh các phương pháp trên ảnh thật")
    ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "tags"))
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    args = ap.parse_args()

    items = load_items(args.data)
    K, dist, _ = load_calibration()
    sizes = load_config()["tag_size"]
    n_tags = sum(len(g) for _, g in items)
    print(f"Bộ {args.data}: {len(items)} ảnh, {n_tags} tag")

    all_rows, table, keep_alive = [], [], []
    for name in args.methods:
        run = METHODS[name]()
        keep_alive.append(run)   # giữ mọi phương pháp tới cuối: huỷ detector pupil-apriltags giữa chừng -> segfault
        rows, wrong, extra, ms = evaluate(name, run, items, K, dist, sizes)
        s = summarize(rows, wrong, extra, ms)
        all_rows += rows
        a = s["all"]
        line = (f"| {name} | {a['recall']:.1%} | {s['near']['recall']:.1%} | {s['far']['recall']:.1%} | {wrong} | {extra} | "
                f"{a['corner_med']:.2f} / {a['corner_p90']:.2f} | {a['dist_med']:.1f} | {a['rot_med']:.2f} | {ms:.0f} |")
        table.append(line)
        print(line)

    header = ("| Phương pháp | Đúng họ+ID | Gần <50cm | Xa ≥50cm | Sai ID | Thừa | Góc trung vị / 90% (px) "
              "| Lệch khoảng cách (mm) | Lệch hướng (°) | ms/ảnh |\n|---|---|---|---|---|---|---|---|---|---|")
    tag = Path(args.data).name
    OUT.mkdir(exist_ok=True)
    (OUT / f"eval_{tag}.md").write_text(
        f"# Đánh giá trên {args.data} ({len(items)} ảnh, {n_tags} tag)\n\n{header}\n" + "\n".join(table) +
        "\n\nNhãn do thư viện chính thức tạo -> cột góc/khoảng cách/hướng của 'official' gần như bằng 0 theo định nghĩa.\n",
        encoding="utf-8")
    keys = ["method", "image", "family", "id", "distance_label", "correct", "corner_err", "dist_err_mm", "rot_err_deg"]
    with open(OUT / f"eval_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nĐã lưu experiments/eval_{tag}.md và .csv")
    # Thư viện C (pupil-apriltags, CUDA) có thể segfault khi Python dọn dẹp lúc thoát -> thoát thẳng
    # (mọi file đã được ghi xong ở trên).
    import os, sys
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
