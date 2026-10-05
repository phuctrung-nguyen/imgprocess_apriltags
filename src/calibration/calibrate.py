"""Bước 2 — Hiệu chuẩn camera bằng bàn cờ (phương pháp Zhang).

Chạy:  python3 -m src.calibration.calibrate            # chụp trực tiếp từ camera
       python3 -m src.calibration.calibrate --images   # chỉ hiệu chuẩn từ ảnh có sẵn trong data/calib/images/
       python3 -m src.calibration.calibrate --images --prune   # như trên + tự bỏ ảnh xấu sang data/calib/rejected/

Đầu vào : ảnh bàn cờ trong data/calib/images/ (hoặc chụp trực tiếp từ camera)
Đầu ra  : configs/calib.yaml chứa K (ma trận nội), dist (hệ số méo), kích thước ảnh, sai số RMS

Khi chụp: màn hình có danh sách tư thế cần chụp (src/calib_guide.py). Giữ yên bàn cờ ở tư thế
còn thiếu (dòng vàng) thì tự chụp. Phím: SPACE chụp tay, u bỏ ảnh vừa chụp, a bật/tắt tự chụp,
c hiệu chuẩn, q thoát

TODO:
  [x] Chụp / đọc >= 15 ảnh bàn cờ ở nhiều góc nghiêng, vị trí khác nhau
  [x] Tìm góc bàn cờ, tinh chỉnh subpixel
  [x] Tạo toạ độ 3D các góc theo kích thước ô thật (mét)
  [x] Gọi hàm hiệu chuẩn, in K, dist, sai số chiếu lại RMS
  [x] Lưu configs/calib.yaml
"""

import argparse
import shutil
import time
from datetime import datetime

import cv2
import numpy as np
import yaml

from src.calibration.calib_guide import PANEL_W, TARGETS, CaptureGuide, approx_K
from src.core.camera import ROOT, load_config, open_camera_from_config

IMG_DIR = ROOT / "data" / "calib" / "images"
REJECT_DIR = ROOT / "data" / "calib" / "rejected"
MIN_IMAGES = 15
PRUNE_FACTOR = 2.0   # ảnh có sai số > 2 x trung vị bị coi là xấu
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


def prune(images, pattern, square):
    """Hiệu chuẩn lặp: mỗi vòng bỏ ảnh tệ nhất nếu sai số > PRUNE_FACTOR x trung vị.

    Ảnh không tìm thấy bàn cờ cũng bị bỏ. Không bỏ quá mức còn ít hơn MIN_IMAGES ảnh.
    Trả về (kết quả cuối, danh sách (tên, lý do) bị bỏ).
    """
    by_name = dict(images)
    removed = []
    while True:
        res = calibrate(list(by_name.items()), pattern, square)
        for name in set(by_name) - set(res["names"]):
            removed.append((name, "không tìm thấy bàn cờ"))
            del by_name[name]
        err, name = max(zip(res["per_view"], res["names"]))
        limit = PRUNE_FACTOR * float(np.median(res["per_view"]))
        if err <= limit or len(by_name) - 1 < MIN_IMAGES:
            return res, removed
        removed.append((name, f"sai số {err:.3f} px > {limit:.3f} px"))
        del by_name[name]


def move_rejected(names):
    REJECT_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.move(str(IMG_DIR / name), str(REJECT_DIR / name))


def load_factory(path):
    """K/dist nhà máy đã lưu trong calib.yaml lần trước (khi chạy --images không mở camera)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        return (d["factory_K"], d["factory_dist"]) if "factory_K" in d else None
    except (OSError, TypeError, yaml.YAMLError):
        return None


def load_images():
    paths = sorted(p for p in IMG_DIR.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    return [(p.name, cv2.imread(str(p))) for p in paths]


def capture_loop(cfg, pattern, square):
    """Chụp ảnh bàn cờ có hướng dẫn vào data/calib/images/. Trả về (có muốn hiệu chuẩn không, K/dist nhà máy)."""
    cap, (w, h) = open_camera_from_config(cfg)
    factory = (cap.factory_K, cap.factory_dist) if hasattr(cap, "factory_K") else None
    # K chỉ dùng để đo độ nghiêng bàn cờ khi chụp -> K nhà máy hoặc K gần đúng là đủ
    K = np.array(factory[0], np.float64) if factory else approx_K((w, h))
    guide = CaptureGuide(pattern, (w, h), K, board_points(*pattern, square))

    # Ảnh đã chụp từ lần trước vẫn được tính vào danh sách tư thế
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for name, img in load_images():
        if img is None or img.shape[:2] != (h, w):
            continue
        corners = find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pattern)
        if corners is not None:
            guide.add(IMG_DIR / name, guide.analyze(corners))
    print(f"Camera {w}x{h}. Đã có {len(guide.shots)} ảnh hợp lệ, đạt {guide.n_done()}/{len(TARGETS)} tư thế")
    print("Giữ yên bàn cờ ở tư thế còn thiếu (dòng vàng) -> tự chụp. SPACE chụp tay, u bỏ ảnh vừa chụp, "
          "a bật/tắt tự chụp, c hiệu chuẩn, q thoát")

    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("calibrate", (w + PANEL_W) * 3 // 4, h * 3 // 4)
    auto, do_calib = True, False
    msg, msg_color, msg_until = "", (255, 255, 255), 0.0

    def flash(text, color, sec=2.0):
        nonlocal msg, msg_color, msg_until
        msg, msg_color, msg_until = text, color, time.time() + sec

    def capture(frame, a):
        path = IMG_DIR / f"chess_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.png"
        cv2.imwrite(str(path), frame)
        hits = guide.add(path, a)
        labels = [label for key, label, *_ in TARGETS if key in hits]
        print(f"  [{len(guide.shots)}] {path.name}: " + (", ".join(labels) or "ảnh thêm"))
        flash(f"Da chup #{len(guide.shots)}", (0, 200, 0))
        if guide.complete() and len(guide.shots) >= MIN_IMAGES:
            print("  -> Đủ tư thế! Chụp thêm vài ảnh tuỳ ý rồi bấm c để hiệu chuẩn.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            corners = find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pattern, fast=True)
            guide.update_motion(corners)
            a = guide.analyze(corners) if corners is not None else None

            # Tự chụp: đứng yên + đạt ít nhất một tư thế còn thiếu
            if auto and a is not None and guide.is_still() and guide.new_targets(a):
                capture(frame, a)

            if time.time() > msg_until:
                msg = ""
            cv2.imshow("calibrate", guide.draw(frame, corners, a, auto, msg, msg_color, MIN_IMAGES))

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                if a is None:
                    flash("Khong thay ban co", (0, 0, 255))
                elif not guide.is_still(3):
                    flash("Dang rung - giu yen roi chup", (0, 0, 255))
                else:
                    capture(frame, a)
            elif key == ord("u"):
                path = guide.undo()
                if path is not None:
                    path.unlink(missing_ok=True)
                    print(f"  bỏ {path.name}")
                    flash("Da bo anh vua chup", (0, 220, 255))
            elif key == ord("a"):
                auto = not auto
            elif key == ord("c"):
                do_calib = True
                break
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    missing = [label for key, label, *_ in TARGETS if guide.done[key] == 0]
    if do_calib and missing:
        print("[cảnh báo] còn thiếu tư thế: " + "; ".join(missing))
    return do_calib, factory


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", action="store_true", help="không mở camera, chỉ hiệu chuẩn từ data/calib/images/")
    ap.add_argument("--prune", action="store_true",
                    help=f"tự bỏ ảnh xấu (sai số > {PRUNE_FACTOR:g} x trung vị) sang data/calib/rejected/")
    args = ap.parse_args()

    cfg = load_config()
    cb = cfg["checkerboard"]
    pattern = (cb["cols"], cb["rows"])
    square = cb["square_size"]
    out = ROOT / cfg["calibration_file"]

    factory = load_factory(out)
    if not args.images:
        do_calib, factory_cam = capture_loop(cfg, pattern, square)
        factory = factory_cam or factory
        if not do_calib:
            return

    images = load_images()
    if len(images) < MIN_IMAGES:
        print(f"[cảnh báo] mới có {len(images)} ảnh, nên chụp >= {MIN_IMAGES}")
    print(f"Hiệu chuẩn với {len(images)} ảnh, bàn cờ {pattern[0]}x{pattern[1]} góc, ô {square * 1000:.1f} mm ...")
    if args.prune:
        res, removed = prune(images, pattern, square)
        if removed:
            move_rejected(name for name, _ in removed)
            print(f"Đã chuyển {len(removed)} ảnh xấu sang {REJECT_DIR.relative_to(ROOT)}/:")
            for name, why in removed:
                print(f"  {name}: {why}")
        else:
            print("Không có ảnh xấu.")
    else:
        res = calibrate(images, pattern, square)
    print_result(res, factory)
    save_result(res, out, pattern, square, factory)
    print(f"\nĐã lưu {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
