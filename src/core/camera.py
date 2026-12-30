"""Bước 1 — Mở camera, đo FPS, chụp ảnh.

Chạy:  python3 -m src.core.camera                    # lưu vào data/raw/
       python3 -m src.core.camera --out backgrounds   # lưu vào data/raw/backgrounds/

TODO:
  [x] Mở camera bằng cv2.VideoCapture, yêu cầu độ phân giải (vd 1280x720)
  [x] Đọc lại độ phân giải THẬT từ khung hình đầu tiên và in ra
  [x] Vòng lặp: đọc khung hình, hiển thị, đo FPS
  [x] Phím 's': lưu ảnh vào data/raw/ (tên file theo thời gian)
  [x] Phím 'q': thoát, giải phóng camera
  [x] (sau) tách phần mở camera thành hàm để calibrate.py và app.py dùng lại
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Qt trong opencv-python không kèm font -> trỏ sang font hệ thống để khỏi cảnh báo QFontDatabase
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
RAW_DIR = ROOT / "data" / "raw"


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def open_camera(index=0, width=1280, height=720):
    """Mở camera, yêu cầu độ phân giải. Trả về (cap, (w, h) thật)."""
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)  # thử backend mặc định
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được camera index={index} (chưa cắm, hoặc chương trình khác đang dùng)")

    # MJPG thường cho FPS cao hơn YUYV ở độ phân giải lớn
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Camera có thể không hỗ trợ độ phân giải yêu cầu -> đọc lại từ khung hình thật
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Mở được camera nhưng không đọc được khung hình")
    h, w = frame.shape[:2]
    return cap, (w, h)


class RealSenseCapture:
    """Luồng màu của Intel RealSense (D435i), cùng giao diện read()/release() với cv2.VideoCapture."""

    def __init__(self, width=1280, height=720, fps=30):
        try:
            import pyrealsense2 as rs  # chỉ cần khi dùng RealSense
        except ImportError:
            raise SystemExit(
                f"Không có pyrealsense2 trong Python đang chạy ({sys.executable}).\n"
                "Có thể bạn chưa bật conda env -> chạy:  conda activate imgprocess"
            ) from None

        devices = rs.context().query_devices()
        if len(devices) == 0:
            raise RuntimeError("Không tìm thấy thiết bị RealSense (kiểm tra cáp USB 3)")
        dev = devices[0]
        usb = dev.get_info(rs.camera_info.usb_type_descriptor)

        # Các fps màu mà camera hỗ trợ ở độ phân giải này (USB 2 bị giới hạn hơn USB 3)
        supported = sorted({
            p.fps()
            for s in dev.query_sensors() for p in s.get_stream_profiles()
            if p.stream_type() == rs.stream.color and p.format() == rs.format.bgr8
            and p.as_video_stream_profile().width() == width
            and p.as_video_stream_profile().height() == height
        })
        if not supported:
            raise RuntimeError(f"RealSense (USB {usb}) không hỗ trợ màu {width}x{height}")
        if fps not in supported:
            lower = [f for f in supported if f <= fps]
            new_fps = lower[-1] if lower else supported[0]
            print(f"[cảnh báo] {width}x{height}@{fps} không hỗ trợ trên USB {usb}, dùng {new_fps} fps"
                  + (" — cắm cổng + cáp USB 3 để có 30 fps" if usb.startswith("2") else ""))
            fps = new_fps
        self.fps = fps

        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = self.pipeline.start(config)

        # Thông số nội do nhà máy hiệu chuẩn — để so sánh với kết quả calibrate.py
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.factory_K = [[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]]
        self.factory_dist = list(intr.coeffs)

        # Bỏ vài khung đầu để auto-exposure ổn định
        for _ in range(10):
            self.pipeline.wait_for_frames()

    def read(self):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=2000)
        except RuntimeError:
            return False, None
        color = frames.get_color_frame()
        if not color:
            return False, None
        return True, np.asanyarray(color.get_data()).copy()

    def release(self):
        self.pipeline.stop()


def open_camera_from_config(cfg=None):
    """Mở camera theo config.yaml. Trả về (cap, (w, h) thật)."""
    cfg = cfg or load_config()
    cam = cfg["camera"]
    if cam.get("source", "webcam") == "realsense":
        cap = RealSenseCapture(cam["width"], cam["height"], cam.get("fps", 30))
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError("Mở được RealSense nhưng không đọc được khung hình")
        h, w = frame.shape[:2]
        return cap, (w, h)
    return open_camera(cam["index"], cam["width"], cam["height"])


class FPSMeter:
    """Đo FPS bằng trung bình trượt hàm mũ để số hiển thị bớt nhảy."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.fps = 0.0
        self.last = None

    def tick(self):
        now = time.perf_counter()
        if self.last is not None:
            inst = 1.0 / max(now - self.last, 1e-6)
            self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self.last = now
        return self.fps


def save_frame(frame, out_dir=RAW_DIR, prefix="img"):
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.png"
    path = out_dir / name
    cv2.imwrite(str(path), frame)
    return path


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Mở camera, đo FPS, chụp ảnh")
    ap.add_argument("--out", default="", help="thư mục con trong data/raw/ để lưu ảnh, vd: backgrounds, tags")
    args = ap.parse_args()
    out_dir = RAW_DIR / args.out

    cfg = load_config()
    cam = cfg["camera"]
    cap, (w, h) = open_camera_from_config(cfg)
    print(f"Nguồn: {cam.get('source', 'webcam')} — yêu cầu {cam['width']}x{cam['height']}, thực tế {w}x{h}")
    if hasattr(cap, "factory_K"):
        print("K nhà máy:", np.round(cap.factory_K, 2).tolist())
        print("dist nhà máy:", np.round(cap.factory_dist, 5).tolist())
    print(f"Phím: s = lưu ảnh vào {out_dir.relative_to(ROOT)}/, q = thoát")

    fps = FPSMeter()
    n_saved = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Mất khung hình, dừng.")
                break
            f = fps.tick()

            view = frame.copy()  # chỉ vẽ lên bản sao, ảnh lưu là ảnh gốc
            cv2.putText(view, f"{w}x{h}  FPS {f:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("camera", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                n_saved += 1
                print(f"[{n_saved}] Đã lưu", save_frame(frame, out_dir).relative_to(ROOT))
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
