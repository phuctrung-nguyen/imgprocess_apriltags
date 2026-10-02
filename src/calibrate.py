"""Bước 2 — Hiệu chuẩn camera bằng bàn cờ (phương pháp Zhang).

Chạy:  python3 -m src.calibrate            # chụp trực tiếp từ camera
       python3 -m src.calibrate --images   # chỉ hiệu chuẩn từ ảnh có sẵn trong calib/images/

Đầu vào : ảnh bàn cờ trong calib/images/ (hoặc chụp trực tiếp từ camera)
Đầu ra  : calib/calib.yaml chứa K (ma trận nội), dist (hệ số méo), kích thước ảnh, sai số RMS

Phím khi chụp: SPACE = chụp (chỉ khi thấy đủ góc), c = hiệu chuẩn, q = thoát

TODO:
  [x] Chụp / đọc >= 15 ảnh bàn cờ ở nhiều góc nghiêng, vị trí khác nhau
  [x] Tìm góc bàn cờ, tinh chỉnh subpixel
  [x] Tạo toạ độ 3D các góc theo kích thước ô thật (mét)
  [x] Gọi hàm hiệu chuẩn, in K, dist, sai số chiếu lại RMS
  [x] Lưu calib/calib.yaml
"""

import argparse
from datetime import datetime

import cv2
import numpy as np
import yaml

from src.camera import ROOT, load_config, open_camera_from_config

IMG_DIR = ROOT / "calib" / "images"
MIN_IMAGES = 15
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def board_points(cols, rows, square):
    """Toạ độ 3D các góc trong, gắn với mặt phẳng bàn cờ (Z = 0), đơn vị mét."""
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return obj


def find_corners(gray, pattern, fast=False):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags |= cv2.CALIB_CB_FAST_CHECK  # bỏ nhanh khung không có bàn cờ -> preview mượt
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not found:
        return None
    corners = corners.reshape(-1, 1, 2)  # OpenCV 5 trả (N, 2), OpenCV 4 trả (N, 1, 2) -> thống nhất
    if not fast:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
    return corners


def calibrate(images, pattern, square):
    """images: danh sách (tên, ảnh BGR). Trả về dict kết quả."""
    obj = board_points(*pattern, square)
    obj_pts, img_pts, names = [], [], []
    size = None
    for name, img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            print(f"  bỏ {name}: kích thước {gray.shape[::-1]} khác {size}")
            continue
        corners = find_corners(gray, pattern)
        if corners is None:
            print(f"  bỏ {name}: không tìm thấy đủ góc")
            continue
        obj_pts.append(obj)
        img_pts.append(corners)
        names.append(name)

    if len(obj_pts) < 3:
        raise RuntimeError(f"Chỉ có {len(obj_pts)} ảnh hợp lệ, cần ít nhất 3 (nên >= {MIN_IMAGES})")

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)

    # Sai số chiếu lại từng ảnh -> tìm ảnh xấu để chụp lại
    per_view = []
    for o, i, r, t in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        d = proj.reshape(-1, 2) - i.reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))))

    return {"rms": float(rms), "K": K, "dist": dist.ravel(), "size": size,
            "names": names, "per_view": per_view}


def save_result(res, path, pattern, square, factory=None):
    data = {
        "image_width": int(res["size"][0]),
        "image_height": int(res["size"][1]),
        "K": np.round(res["K"], 6).tolist(),
        "dist": np.round(res["dist"], 8).tolist(),
        "rms": round(res["rms"], 4),
        "n_images": len(res["names"]),
        "checkerboard": {"cols": pattern[0], "rows": pattern[1], "square_size": square},
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    if factory is not None:
        data["factory_K"] = np.round(factory[0], 4).tolist()
        data["factory_dist"] = np.round(factory[1], 6).tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_calibration(path=None):
    """Đọc calib.yaml -> (K, dist, (w, h)). Dùng cho pose.py và app.py."""
    path = path or ROOT / load_config()["calibration_file"]
    with open(path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return np.array(d["K"], np.float64), np.array(d["dist"], np.float64), (d["image_width"], d["image_height"])


def print_result(res, factory=None):
    K = res["K"]
    print(f"\nSố ảnh dùng: {len(res['names'])}   RMS chiếu lại: {res['rms']:.4f} px")
    print("K =\n", np.array2string(K, precision=2, suppress_small=True))
    print("dist (k1 k2 p1 p2 k3) =", np.round(res["dist"], 5).tolist())
    worst = sorted(zip(res["per_view"], res["names"]), reverse=True)[:3]
    print("Ảnh sai số lớn nhất:", ", ".join(f"{n} ({e:.3f})" for e, n in worst))
    if factory is not None:
        Kf = np.array(factory[0])
        print("\nSo với K nhà máy:")
        for name, (a, b) in {"fx": (0, 0), "fy": (1, 1), "cx": (0, 2), "cy": (1, 2)}.items():
            print(f"  {name}: tự hiệu chuẩn {K[a, b]:8.2f}   nhà máy {Kf[a, b]:8.2f}   lệch {K[a, b] - Kf[a, b]:+.2f}")


def load_images():
    paths = sorted(p for p in IMG_DIR.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    return [(p.name, cv2.imread(str(p))) for p in paths]


def capture_loop(cfg, pattern):
    """Chụp ảnh bàn cờ vào calib/images/. Trả về (có muốn hiệu chuẩn không, K/dist nhà máy)."""
    cap, (w, h) = open_camera_from_config(cfg)
    factory = (cap.factory_K, cap.factory_dist) if hasattr(cap, "factory_K") else None
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    count = len(load_images())
    print(f"Camera {w}x{h}. Đã có {count} ảnh trong {IMG_DIR.relative_to(ROOT)}")
    print("SPACE = chụp, c = hiệu chuẩn, q = thoát")

    do_calib = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = find_corners(gray, pattern, fast=True)

            view = frame.copy()
            if corners is not None:
                cv2.drawChessboardCorners(view, pattern, corners, True)
            color = (0, 255, 0) if corners is not None else (0, 0, 255)
            msg = f"anh: {count}/{MIN_IMAGES}   " + ("THAY BAN CO - SPACE de chup" if corners is not None else "khong thay ban co")
            cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("calibrate", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and corners is not None:
                name = f"chess_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.png"
                cv2.imwrite(str(IMG_DIR / name), frame)
                count += 1
                print(f"  [{count}] {name}")
            elif key == ord("c"):
                do_calib = True
                break
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return do_calib, factory


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", action="store_true", help="không mở camera, chỉ hiệu chuẩn từ calib/images/")
    args = ap.parse_args()

    cfg = load_config()
    cb = cfg["checkerboard"]
    pattern = (cb["cols"], cb["rows"])
    square = cb["square_size"]
    out = ROOT / cfg["calibration_file"]

    factory = None
    if not args.images:
        do_calib, factory = capture_loop(cfg, pattern)
        if not do_calib:
            return

    images = load_images()
    if len(images) < MIN_IMAGES:
        print(f"[cảnh báo] mới có {len(images)} ảnh, nên chụp >= {MIN_IMAGES}")
    print(f"Hiệu chuẩn với {len(images)} ảnh, bàn cờ {pattern[0]}x{pattern[1]} góc, ô {square * 1000:.1f} mm ...")
    res = calibrate(images, pattern, square)
    print_result(res, factory)
    save_result(res, out, pattern, square, factory)
    print(f"\nĐã lưu {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
