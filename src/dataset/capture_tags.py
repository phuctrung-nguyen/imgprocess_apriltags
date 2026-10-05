"""Bước 4 — Chụp ảnh thật có tag, tự gán nhãn bằng thư viện AprilTag chính thức.

Chạy:  python3 -m src.dataset.capture_tags              # lưu vào data/raw/tags/
       python3 -m src.dataset.capture_tags --out hard   # ảnh khó (xa, nhoè, tối) -> data/raw/hard/

Mỗi lần bấm s: lưu ảnh gốc .png + nhãn .json cùng tên:
  {"image": ..., "width", "height", "tags": [{"family", "id", "corners" [[x,y] x4], "hamming",
   "margin", "distance_m", "rotation_deg", "tilt_deg"}]}
corners theo thứ tự trái-dưới, phải-dưới, phải-trên, trái-trên (xem src/official_detector.py).

Màn hình: khung xanh = tag nhận được (họ#ID, chấm đỏ = góc 0), khung đỏ = trùng họ+ID trong ảnh.
Bảng bên phải đếm số lần mỗi họ / hướng xoay / khoảng cách đã có trong các ảnh đã chụp.
Phím: s lưu, u bỏ ảnh vừa lưu, q thoát.
"""

import argparse
import json
import math
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

from src.calibration.calibrate import load_calibration
from src.core.camera import RAW_DIR, ROOT, FPSMeter, load_config, open_camera_from_config
from src.core.dictionaries import FAMILY_NAMES
from src.detection.official_detector import OfficialDetector

PANEL_W = 430
TARGET_PER_FAMILY = 10          # mục tiêu số lần xuất hiện của mỗi họ trong bộ ảnh
ROT_BINS = ["0", "90", "180", "270"]
# Ảnh thật chỉ để CHẤM ĐIỂM model (xoay/nghiêng/khoảng cách đa dạng đã có ở dữ liệu tổng hợp)
# -> chỉ cần đủ họ và 2 mức khoảng cách để so sánh gần/xa.
DIST_BINS = [("gan<50cm", 0.0, 0.5), ("xa>=50cm", 0.5, 99)]
TILT_BINS = [("thang<20", 0, 20), ("20-40", 20, 40), (">40", 40, 91)]
BIN_TARGET = 15                  # mỗi mức khoảng cách cần ít nhất 15 lần
LIVE_DECIMATE = 2.0              # xem trực tiếp: phát hiện trên ảnh thu nhỏ 1/2 cho mượt
MOVE_PX = 2.0                    # góc tag dịch > 2 px giữa 2 khung -> đang rung

GREEN, RED, YELLOW, WHITE, GRAY = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255), (140, 140, 140)
SHORT = {"tag36h11": "36h11", "tagCircle21h7": "Circ21h7",
         "tagCircle49h12": "Circ49h12", "tagCustom48h12": "Cust48h12", "tagStandard41h12": "Std41h12",
         "tagStandard52h13": "Std52h13"}


def tag_object_points(size):
    """Toạ độ 3D 4 góc (hệ toạ độ tag, x phải, y xuống, z = 0), cùng thứ tự với corners."""
    s = size / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)


def tag_size(sizes, family, tag_id):
    return sizes.get(f"{family}:{tag_id}", sizes.get(family, sizes["default"]))


def annotate(tags, K, dist, sizes):
    """Thêm distance_m (PnP), rotation_deg, tilt_deg.

    rotation_deg: xoay trong mặt phẳng ảnh theo chiều kim đồng hồ, 0 = tag đứng thẳng
                  (90 = hướng "lên" của tag chỉ sang PHẢI, 180 = chỉ XUỐNG, 270 = chỉ sang TRÁI).
    tilt_deg    : góc giữa pháp tuyến mặt tag và trục camera (0 = tag nhìn thẳng vào camera).
    """
    for t in tags:
        c = t["corners"]
        ok, rvec, tvec = cv2.solvePnP(tag_object_points(tag_size(sizes, t["family"], t["id"])), c, K, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        t["distance_m"] = float(np.linalg.norm(tvec)) if ok else None
        t["tilt_deg"] = float(math.degrees(math.acos(min(1.0, abs(cv2.Rodrigues(rvec)[0][2, 2]))))) if ok else None
        dx, dy = c[1] - c[0]   # cạnh dưới của tag, trái -> phải
        t["rotation_deg"] = (math.degrees(math.atan2(dy, dx))) % 360
    return tags


def rot_bin(deg):
    return ROT_BINS[int(((deg + 45) % 360) // 90)]


def dist_bin(d):
    if d is None:
        return None
    return next(name for name, lo, hi in DIST_BINS if lo <= d < hi)


def tilt_bin(d):
    if d is None:
        return None
    return next(name for name, lo, hi in TILT_BINS if lo <= d < hi)


def to_json(tags, image_name, size):
    return {
        "image": image_name, "width": size[0], "height": size[1], "corner_convention": "opencv",
        "tags": [{
            "family": t["family"], "id": t["id"],
            "corners": np.round(t["corners"], 3).tolist(),
            "hamming": t["hamming"], "margin": round(t["margin"], 2),
            "distance_m": None if t["distance_m"] is None else round(t["distance_m"], 4),
            "rotation_deg": round(t["rotation_deg"], 1),
            "tilt_deg": None if t["tilt_deg"] is None else round(t["tilt_deg"], 1),
        } for t in tags],
    }


class Stats:
    """Thống kê độ phủ của các ảnh đã lưu."""

    def __init__(self):
        self.images = []   # (đường dẫn ảnh, đường dẫn json, tags)

    def add(self, img_path, json_path, tags):
        self.images.append((img_path, json_path, tags))

    def undo(self):
        return self.images.pop() if self.images else None

    def counts(self):
        fam, rot, dist, tilt = Counter(), Counter(), Counter(), Counter()
        ids = {n: set() for n in FAMILY_NAMES}
        for _, _, tags in self.images:
            for t in tags:
                fam[t["family"]] += 1
                rot[rot_bin(t["rotation_deg"])] += 1
                dist[dist_bin(t["distance_m"])] += 1
                tilt[tilt_bin(t.get("tilt_deg"))] += 1
                ids[t["family"]].add(t["id"])
        return fam, rot, dist, tilt, ids


def load_existing(out_dir, stats):
    for jp in sorted(out_dir.glob("*.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        tags = [dict(t, corners=np.array(t["corners"])) for t in d["tags"]]
        stats.add(out_dir / d["image"], jp, tags)


def _bins_line(put, y, title, names, counts):
    """Một dòng các ô: xanh = đủ, vàng = còn thiếu. Trả về y tiếp theo."""
    put(title, y, GRAY)
    x = 12
    for name in names:
        k = counts[name]
        color = GREEN if k >= BIN_TARGET else YELLOW
        text = f"{name}:{k}"
        put(text, y + 24, color, 0.55, 2 if k < BIN_TARGET else 1, x)
        x += 14 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0]
    return y + 56


def draw(frame, tags, dup_keys, moving, stats, fps, msg, msg_color, out_name):
    h, w = frame.shape[:2]
    view = frame.copy()
    fam, rot, dist, tilt, ids = stats.counts()

    for t in tags:
        key = (t["family"], t["id"])
        color = RED if key in dup_keys else GREEN
        c = t["corners"]
        ci = c.astype(np.int32)
        cv2.polylines(view, [ci], True, color, 2, cv2.LINE_AA)
        cv2.circle(view, tuple(ci[0]), 6, RED, -1)
        # Mũi tên vàng: từ tâm tag chỉ về cạnh TRÊN của tag = hướng "lên" của tag
        center = c.mean(axis=0)
        top = (c[2] + c[3]) / 2
        tip = center + 1.8 * (top - center)
        cv2.arrowedLine(view, tuple(center.astype(int)), tuple(tip.astype(int)), YELLOW, 3, cv2.LINE_AA, tipLength=0.3)

        need = dist[dist_bin(t["distance_m"])] < BIN_TARGET
        line1 = f"{SHORT[t['family']]}#{t['id']}" + ("" if t["distance_m"] is None else f" {t['distance_m'] * 100:.0f}cm")
        line2 = f"xoay {round(t['rotation_deg']) % 360}d" + ("" if t["tilt_deg"] is None else f"  nghieng {t['tilt_deg']:.0f}d")
        # Nhãn đặt DƯỚI tag để không đè lên mũi tên (mũi tên thường chỉ lên)
        # (+ nửa cạnh tag: chừa chỗ cho phần bit nằm ngoài khung đen của họ AprilTag 3)
        side = np.linalg.norm(c[1] - c[0])
        x, y = int(ci[:, 0].min()), int(min(ci[:, 1].max() + 0.5 * side + 18, h - 60))
        for i, (text, col) in enumerate(((line1, color), (line2, YELLOW if need else color))):
            cv2.putText(view, text, (x, y + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(view, text, (x, y + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

    status = f"{len(tags)} tag  FPS {fps:.0f}"
    if moving:
        status += "  DANG RUNG - giu yen"
    if dup_keys:
        status += "  TRUNG ho+ID!"
    cv2.rectangle(view, (0, h - 34), (w, h), (0, 0, 0), -1)
    cv2.putText(view, status, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                RED if (moving or dup_keys) else WHITE, 2, cv2.LINE_AA)

    panel = np.full((h, PANEL_W, 3), 30, np.uint8)

    def put(text, y, color=WHITE, s=0.55, th=1, x=12):
        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, color, th, cv2.LINE_AA)

    put(f"Da luu: {len(stats.images)} anh -> {out_name}", 26, WHITE, 0.6, 2)
    put(f"HO TAG (muc tieu {TARGET_PER_FAMILY} lan/ho)   so ID", 54, GRAY)
    y = 78
    for n in FAMILY_NAMES:
        k = fam[n]
        color = GREEN if k >= TARGET_PER_FAMILY else (YELLOW if k else GRAY)
        bar = int(150 * min(k / TARGET_PER_FAMILY, 1))
        cv2.rectangle(panel, (130, y - 12), (130 + bar, y), color, -1)
        cv2.rectangle(panel, (130, y - 12), (280, y), GRAY, 1)
        put(f"{SHORT[n]:<10}", y, color)
        put(f"{k:3d}  {len(ids[n]):2d} ID", y, color, 0.5, 1, 290)
        y += 25
    y += 10
    y = _bins_line(put, y, f"KHOANG CACH (muc tieu {BIN_TARGET} lan moi muc)", [n for n, _, _ in DIST_BINS], dist)

    missing = ([SHORT[n] for n in FAMILY_NAMES if fam[n] < TARGET_PER_FAMILY]
               + [n for n, _, _ in DIST_BINS if dist[n] < BIN_TARGET])
    put("CON THIEU (vang):" if missing else "DU ANH! bam q de thoat", y, YELLOW if missing else GREEN, 0.55, 2)
    for i in range(0, min(len(missing), 9), 3):
        put(", ".join(missing[i:i + 3]), y + 22 + 20 * (i // 3), YELLOW, 0.5)
    put("Xoay / nghieng: tuy y (khong bat buoc)", y + 90, GRAY, 0.5)
    put("s luu | u bo anh vua luu | q thoat", h - 46, GRAY, 0.5)
    if msg:
        put(msg, h - 16, msg_color, 0.6, 2)
    return np.hstack([view, panel])


def main():
    ap = argparse.ArgumentParser(description="Chụp ảnh có tag + tự gán nhãn")
    ap.add_argument("--out", default="tags", help="thư mục con trong data/raw/ (vd: tags, hard, dist_50cm)")
    args = ap.parse_args()
    out_dir = RAW_DIR / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    K, dist, calib_size = load_calibration()
    cap, (w, h) = open_camera_from_config(cfg)
    if (w, h) != tuple(calib_size):
        print(f"[cảnh báo] camera {w}x{h} khác kích thước lúc hiệu chuẩn {calib_size} -> khoảng cách sẽ sai")
    detector = OfficialDetector(cfg=cfg)   # 1 bộ duy nhất: thu nhỏ khi xem trực tiếp, đầy đủ khi lưu nhãn
    sizes = cfg["tag_size"]

    stats = Stats()
    load_existing(out_dir, stats)
    print(f"Lưu vào {out_dir.relative_to(ROOT)}/ (đã có {len(stats.images)} ảnh). s lưu, u bỏ ảnh vừa lưu, q thoát")

    cv2.namedWindow("capture_tags", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("capture_tags", (w + PANEL_W) * 3 // 4, h * 3 // 4)
    fps = FPSMeter()
    prev = {}
    msg, msg_color, msg_frames = "", WHITE, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            tags = annotate(detector.detect(gray, quad_decimate=LIVE_DECIMATE), K, dist, sizes)

            keys = Counter((t["family"], t["id"]) for t in tags)
            dup_keys = {k for k, v in keys.items() if v > 1}
            cur = {(t["family"], t["id"]): t["corners"] for t in tags}
            moving = any(k in prev and np.abs(cur[k] - prev[k]).max() > MOVE_PX for k in cur)
            prev = cur

            msg_frames -= 1
            view = draw(frame, tags, dup_keys, moving, stats, fps.tick(), msg if msg_frames > 0 else "",
                        msg_color, args.out)
            cv2.imshow("capture_tags", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                # Nhãn lưu xuống lấy từ lần phát hiện ở độ phân giải đầy đủ (góc chính xác hơn)
                full = annotate(detector.detect(gray, quad_decimate=1.0), K, dist, sizes)
                full_keys = Counter((t["family"], t["id"]) for t in full)
                if dup_keys or any(v > 1 for v in full_keys.values()):
                    msg, msg_color = "Khong luu: trung ho+ID trong anh", RED
                else:
                    tags = full
                    stem = f"img_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
                    img_path, json_path = out_dir / f"{stem}.png", out_dir / f"{stem}.json"
                    cv2.imwrite(str(img_path), frame)
                    json_path.write_text(json.dumps(to_json(tags, img_path.name, (w, h)), indent=1), encoding="utf-8")
                    stats.add(img_path, json_path, tags)
                    names = ", ".join(f"{SHORT[t['family']]}#{t['id']}" for t in tags) or "không có tag"
                    print(f"  [{len(stats.images)}] {img_path.name}: {names}" + ("  (đang rung!)" if moving else ""))
                    msg, msg_color = (f"Da luu #{len(stats.images)}" + (" (dang rung!)" if moving else ""),
                                      YELLOW if moving else GREEN)
                msg_frames = 30
            elif key == ord("u"):
                last = stats.undo()
                if last:
                    for p in last[:2]:
                        p.unlink(missing_ok=True)
                    print(f"  bỏ {last[0].name}")
                    msg, msg_color, msg_frames = "Da bo anh vua luu", YELLOW, 30
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    # Thư viện C (pupil-apriltags, CUDA) có thể segfault khi Python dọn dẹp lúc thoát -> thoát thẳng
    # (mọi file đã được ghi xong ở trên).
    import os, sys
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
