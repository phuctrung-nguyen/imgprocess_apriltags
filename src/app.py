"""Bước 9 — Chạy nhận dạng AprilTag + tư thế real-time từ camera (hoặc ảnh / video).

Chạy:  python3 -m src.app                                  # camera D435i, đọc ID bằng Hamming
       python3 -m src.app --reader cnn                     # đọc ID bằng CNN
       python3 -m src.app --input data/raw/tags/img_x.png  # 1 ảnh (hoặc thư mục ảnh / file video)
       python3 -m src.app --log experiments/run.csv        # ghi kết quả từng khung ra CSV

Hiển thị mỗi tag: khung, họ#ID, trục toạ độ 3D (đỏ x, xanh lá y, xanh dương z = đi vào mặt tag),
X Y Z (cm, hệ camera) và roll / pitch / yaw (độ) — quy ước xem src/pose.py.
"~" sau khoảng cách = nghiệm PnP nhập nhằng (tag nhỏ / xa / gần như nhìn thẳng).

Phím: r đổi cách đọc ID (Hamming <-> CNN), s lưu ảnh đang hiển thị, space tạm dừng, q thoát.

TODO:
  [x] Nạp config.yaml và configs/calib.yaml
  [x] Vòng lặp camera: detector -> pose -> vẽ kết quả
  [x] Vẽ: khung tag, họ + ID, trục toạ độ 3D, X Y Z và góc
  [x] Hiển thị FPS; phím lưu ảnh / thoát
  [x] Ghi kết quả ra CSV (phục vụ đánh giá)
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.calibration.calibrate import load_calibration
from src.core.camera import ROOT, FPSMeter, load_config, open_camera_from_config
from src.detection.pipeline import TagPipeline
from src.core.pose import PoseFilter, estimate_pose, tag_size

SHORT = {"tag36h11": "36h11", "tagCircle21h7": "Circ21h7", "tagCircle49h12": "Circ49h12",
         "tagCustom48h12": "Cust48h12", "tagStandard41h12": "Std41h12", "tagStandard52h13": "Std52h13"}
SAVE_DIR = ROOT / "experiments" / "snapshots"
LOG_HEADER = ["time", "frame", "reader", "family", "id", "x_m", "y_m", "z_m", "distance_m",
              "roll_deg", "pitch_deg", "yaw_deg", "reproj_px", "ambiguous"]


def frames_from_input(path):
    """Sinh (tên, ảnh) từ 1 ảnh, 1 thư mục ảnh, hoặc 1 file video."""
    p = Path(path)
    if p.is_dir():
        for f in sorted(p.glob("*")):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg"):
                yield f.name, cv2.imread(str(f))
    elif p.suffix.lower() in (".png", ".jpg", ".jpeg"):
        yield p.name, cv2.imread(str(p))
    else:
        cap = cv2.VideoCapture(str(p))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield f"{p.stem}_{i:05d}", frame
            i += 1


def log_row(name, reader, tag):
    """1 dòng CSV (theo LOG_HEADER) cho 1 tag đã có tư thế."""
    q = tag["pose"]
    return [f"{time.time():.3f}", name, reader, tag["family"], tag["id"], f"{q['x']:.4f}", f"{q['y']:.4f}",
            f"{q['z']:.4f}", f"{q['distance']:.4f}", f"{q['roll']:.2f}",
            f"{q['pitch']:.2f}", f"{q['yaw']:.2f}", f"{q['reproj_err']:.3f}", int(q["ambiguous"])]


def draw_tags(view, tags, K, dist):
    """Vẽ khung, họ#ID, trục 3D và tư thế của từng tag lên view (dùng chung với gui.py)."""
    for t in tags:
        c = t["corners"]
        ci = c.astype(np.int32)
        cv2.polylines(view, [ci], True, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(view, tuple(ci[0]), 5, (0, 0, 255), -1)
        p = t.get("pose")
        lines = [f"{SHORT[t['family']]}#{t['id']}"]
        if p:
            size = t["size"]
            cv2.drawFrameAxes(view, K, dist, p["rvec"], p["t"], size * 0.75, 2)
            lines.append(f"X{p['x'] * 100:+.1f} Y{p['y'] * 100:+.1f} Z{p['z'] * 100:.1f}cm" + ("~" if p["ambiguous"] else ""))
            lines.append(f"r{p['roll']:+.0f} p{p['pitch']:+.0f} y{p['yaw']:+.0f}")
        x, y = int(ci[:, 0].min()), int(ci[:, 1].max() + 0.5 * np.linalg.norm(c[1] - c[0]) + 18)
        for i, text in enumerate(lines):
            org = (x, min(y + 20 * i, view.shape[0] - 45))
            cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return view


def draw(view, tags, K, dist, reader, fps):
    draw_tags(view, tags, K, dist)
    h = view.shape[0]
    cv2.rectangle(view, (0, h - 30), (view.shape[1], h), (0, 0, 0), -1)
    cv2.putText(view, f"{len(tags)} tag | doc ID: {reader.upper()} (r doi) | FPS {fps:.1f} | s luu, space dung, q thoat",
                (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def main():
    ap = argparse.ArgumentParser(description="Nhận dạng AprilTag + tư thế real-time")
    ap.add_argument("--reader", choices=["hamming", "cnn"], default="hamming")
    ap.add_argument("--input", help="ảnh / thư mục ảnh / video thay cho camera")
    ap.add_argument("--log", help="file CSV ghi kết quả từng khung")
    ap.add_argument("--no-filter", action="store_true", help="tắt làm mượt tư thế theo thời gian")
    args = ap.parse_args()

    cfg = load_config()
    K, dist, _ = load_calibration()
    sizes = cfg["tag_size"]
    pipes = {args.reader: TagPipeline(id_reader=args.reader, cfg=cfg)}
    reader = args.reader
    filt = PoseFilter()

    if args.input:
        source = frames_from_input(args.input)
        cap = None
    else:
        cap, _ = open_camera_from_config(cfg)
        source = None

    log_f = log_w = None
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        log_f = open(args.log, "w", newline="", encoding="utf-8")
        log_w = csv.writer(log_f)
        log_w.writerow(LOG_HEADER)

    cv2.namedWindow("apriltag", cv2.WINDOW_NORMAL)
    fps, frame_i, paused, view = FPSMeter(), 0, False, None
    try:
        while True:
            if not paused:
                if cap is not None:
                    ok, frame = cap.read()
                    name = f"cam_{frame_i:06d}"
                else:
                    nxt = next(source, None)
                    ok = nxt is not None
                    if ok:
                        name, frame = nxt
                if not ok:
                    if cap is None and view is not None:   # hết ảnh/video: giữ khung cuối đến khi bấm q
                        paused = True
                        continue
                    break
                tags = pipes[reader].detect(frame)
                for t in tags:
                    key = (t["family"], t["id"])
                    t["size"] = tag_size(sizes, *key)
                    p = estimate_pose(t["corners"], t["size"], K, dist, prev_R=filt.prev_R(key))
                    t["pose"] = p if (p is None or args.no_filter or cap is None) else filt.update(key, p)
                    if log_w and p:
                        log_w.writerow(log_row(name, reader, t))
                filt.next_frame()
                frame_i += 1
                view = draw(frame.copy(), tags, K, dist, reader, fps.tick())
            cv2.imshow("apriltag", view)
            key = cv2.waitKey(1 if (cap is not None and not paused) else 30) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("r"):
                reader = "cnn" if reader == "hamming" else "hamming"
                if reader not in pipes:
                    pipes[reader] = TagPipeline(id_reader=reader, cfg=cfg)
                print("Đọc ID bằng", reader)
            elif key == ord("s") and view is not None:
                SAVE_DIR.mkdir(parents=True, exist_ok=True)
                path = SAVE_DIR / f"app_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), view)
                print("Đã lưu", path.relative_to(ROOT))
    finally:
        if cap is not None:
            cap.release()
        if log_f:
            log_f.close()
        cv2.destroyAllWindows()
        sys.stdout.flush()
        os._exit(0)   # tránh lỗi dọn dẹp của thư viện C khi thoát (file đã ghi xong)


if __name__ == "__main__":
    main()
