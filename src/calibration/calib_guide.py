"""Hướng dẫn chụp ảnh hiệu chuẩn (dùng trong calibrate.py).

Mỗi khung hình: đo vị trí, kích thước, độ nghiêng, góc xoay của bàn cờ -> so với danh sách
tư thế cần chụp (TARGETS). Khi bàn cờ đứng yên ở một tư thế còn thiếu thì tự chụp.

Chữ vẽ lên ảnh không dấu vì font Hershey của OpenCV không có tiếng Việt.
"""

import math

import cv2
import numpy as np

STILL_PX = 1.5      # dịch chuyển trung bình của các góc giữa 2 khung (px) để coi là đứng yên
STILL_FRAMES = 8    # số khung đứng yên liên tiếp trước khi tự chụp (~0.5 s ở 15 fps)
TILT_DEG = 25       # nghiêng ít nhất bao nhiêu độ thì tính là "nghiêng"
FLAT_DEG = 15       # nghiêng ít hơn bao nhiêu độ thì tính là "thẳng mặt"
NEAR_AREA = 0.10    # bàn cờ chiếm >= 10% diện tích ảnh -> gần (bàn cờ 8x5 ô 20mm: ~30 cm)
FAR_AREA = 0.03     # bàn cờ chiếm <= 3% diện tích ảnh -> xa (~60 cm)
PANEL_W = 420

GREEN, GRAY, YELLOW, RED, WHITE = (0, 200, 0), (140, 140, 140), (0, 220, 255), (0, 0, 255), (255, 255, 255)


def _cell(a):
    """Ô (cột, hàng) trong lưới 3x3 chứa tâm bàn cờ."""
    return min(int(a["cx"] * 3), 2), min(int(a["cy"] * 3), 2)


def _flat(a):
    return abs(a["tilt_lr"]) < FLAT_DEG and abs(a["tilt_ud"]) < FLAT_DEG


# (khoá, nhãn hiển thị, điều kiện, ô 3x3 cần đưa bàn cờ tới hoặc None)
TARGETS = [
    ("center", "Giua anh, thang mat", lambda a: _cell(a) == (1, 1) and _flat(a), (1, 1)),
    ("near", "Gan camera (chiem >10% anh)", lambda a: a["area"] >= NEAR_AREA, None),
    ("far", "Xa camera (chiem <3% anh)", lambda a: a["area"] <= FAR_AREA, None),
    ("tl", "Goc TREN-TRAI anh", lambda a: _cell(a) == (0, 0), (0, 0)),
    ("tr", "Goc TREN-PHAI anh", lambda a: _cell(a) == (2, 0), (2, 0)),
    ("bl", "Goc DUOI-TRAI anh", lambda a: _cell(a) == (0, 2), (0, 2)),
    ("br", "Goc DUOI-PHAI anh", lambda a: _cell(a) == (2, 2), (2, 2)),
    ("top", "Mep TREN anh", lambda a: _cell(a) == (1, 0), (1, 0)),
    ("bottom", "Mep DUOI anh", lambda a: _cell(a) == (1, 2), (1, 2)),
    ("left", "Mep TRAI anh", lambda a: _cell(a) == (0, 1), (0, 1)),
    ("right", "Mep PHAI anh", lambda a: _cell(a) == (2, 1), (2, 1)),
    ("tilt_r", f"Nghieng: canh PHAI xa hon >{TILT_DEG}d", lambda a: a["tilt_lr"] >= TILT_DEG, None),
    ("tilt_l", f"Nghieng: canh TRAI xa hon >{TILT_DEG}d", lambda a: a["tilt_lr"] <= -TILT_DEG, None),
    ("tilt_d", f"Nghieng: canh DUOI xa hon >{TILT_DEG}d", lambda a: a["tilt_ud"] >= TILT_DEG, None),
    ("tilt_u", f"Nghieng: canh TREN xa hon >{TILT_DEG}d", lambda a: a["tilt_ud"] <= -TILT_DEG, None),
    ("roll", "Xoay cheo ~45d trong mat phang", lambda a: 30 <= abs(a["roll"]) <= 60, None),
]


def approx_K(size):
    """K gần đúng khi chưa có K nhà máy (chỉ để đo độ nghiêng, không cần chính xác)."""
    w, h = size
    return np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], np.float64)


def analyze(corners, pattern, size, K, obj):
    """Đo tư thế bàn cờ từ các góc tìm được.

    tilt_lr > 0: cạnh phải của bàn cờ xa camera hơn cạnh trái; tilt_ud > 0: cạnh dưới xa hơn.
    roll: góc của hàng góc đầu tiên so với phương ngang, trong (-90, 90].
    """
    pts = corners.reshape(-1, 2).astype(np.float32)
    w, h = size
    hull = cv2.convexHull(pts)
    cx, cy = pts.mean(axis=0)

    _, rvec, _ = cv2.solvePnP(obj, pts, K, None)
    R, _ = cv2.Rodrigues(rvec)
    n = R[:, 2]          # pháp tuyến mặt bàn cờ trong hệ camera
    if n[2] > 0:         # cho pháp tuyến luôn hướng về camera
        n = -n
    row = pts[pattern[0] - 1] - pts[0]
    roll = (math.degrees(math.atan2(row[1], row[0])) + 90) % 180 - 90

    return {
        "cx": cx / w, "cy": cy / h,
        "area": cv2.contourArea(hull) / (w * h),
        "tilt_lr": math.degrees(math.atan2(n[0], -n[2])),
        "tilt_ud": math.degrees(math.atan2(n[1], -n[2])),
        "roll": roll,
        "hull": hull.astype(np.int32),
    }


class CaptureGuide:
    def __init__(self, pattern, size, K, obj):
        self.pattern, self.size, self.K, self.obj = pattern, size, K, obj
        self.done = {key: 0 for key, *_ in TARGETS}
        self.shots = []          # (đường dẫn, analysis, các mục tiêu đạt được)
        self.coverage = np.zeros(size[::-1], np.uint8)
        self.prev = None
        self.still = 0

    # --- trạng thái ---------------------------------------------------------
    def analyze(self, corners):
        return analyze(corners, self.pattern, self.size, self.K, self.obj)

    def update_motion(self, corners):
        """Đếm số khung liên tiếp bàn cờ đứng yên."""
        if corners is None or self.prev is None or len(corners) != len(self.prev):
            self.still = 0
        elif np.mean(np.linalg.norm(corners.reshape(-1, 2) - self.prev.reshape(-1, 2), axis=1)) < STILL_PX:
            self.still += 1
        else:
            self.still = 0
        self.prev = corners

    def is_still(self, frames=STILL_FRAMES):
        return self.still >= frames

    def satisfied(self, a):
        return [key for key, _, cond, _ in TARGETS if cond(a)]

    def new_targets(self, a):
        """Các mục tiêu CÒN THIẾU mà tư thế hiện tại đạt được."""
        return [k for k in self.satisfied(a) if self.done[k] == 0]

    def next_target(self):
        return next((t for t in TARGETS if self.done[t[0]] == 0), None)

    def n_done(self):
        return sum(v > 0 for v in self.done.values())

    def complete(self):
        return self.n_done() == len(TARGETS)

    # --- thêm / bớt ảnh -----------------------------------------------------
    def add(self, path, a):
        hits = self.satisfied(a)
        for k in hits:
            self.done[k] += 1
        self.shots.append((path, a, hits))
        cv2.fillConvexPoly(self.coverage, a["hull"], 255)
        self.still = 0
        return hits

    def undo(self):
        """Bỏ ảnh vừa chụp. Trả về đường dẫn ảnh (để xoá file) hoặc None."""
        if not self.shots:
            return None
        path, _, hits = self.shots.pop()
        for k in hits:
            self.done[k] -= 1
        self.coverage[:] = 0
        for _, a, _ in self.shots:
            cv2.fillConvexPoly(self.coverage, a["hull"], 255)
        return path

    # --- vẽ -----------------------------------------------------------------
    def draw(self, frame, corners, a, auto, msg="", msg_color=WHITE, min_images=15):
        h, w = frame.shape[:2]
        view = frame.copy()

        # Vùng đã phủ bởi các ảnh đã chụp (tô xanh mờ) -> thấy chỗ nào trong ảnh còn trống
        if self.shots:
            tint = view.copy()
            tint[self.coverage > 0] = (0.5 * tint[self.coverage > 0] + (0, 120, 0)).astype(np.uint8)
            view = tint

        # Lưới 3x3 + ô cần đưa bàn cờ tới
        for i in (1, 2):
            cv2.line(view, (w * i // 3, 0), (w * i // 3, h), (90, 90, 90), 1)
            cv2.line(view, (0, h * i // 3), (w, h * i // 3), (90, 90, 90), 1)
        nxt = self.next_target()
        if nxt is not None and nxt[3] is not None:
            c, r = nxt[3]
            cv2.rectangle(view, (w * c // 3 + 4, h * r // 3 + 4), (w * (c + 1) // 3 - 4, h * (r + 1) // 3 - 4), YELLOW, 3)

        if corners is not None:
            cv2.drawChessboardCorners(view, self.pattern, corners, True)
            # Thanh "giữ yên": đầy thì tự chụp
            p = min(self.still / STILL_FRAMES, 1.0)
            x, y = int(a["cx"] * w) - 60, int(a["cy"] * h) - 10
            cv2.rectangle(view, (x, y), (x + 120, y + 20), WHITE, 1)
            cv2.rectangle(view, (x, y), (x + int(120 * p), y + 20), GREEN if p >= 1 else YELLOW, -1)

        # Dòng số đo hiện tại
        if a is not None:
            info = (f"vi tri ({a['cx']:.2f},{a['cy']:.2f})  kich thuoc {a['area'] * 100:.0f}%  "
                    f"nghieng P/T {a['tilt_lr']:+.0f}d  D/T {a['tilt_ud']:+.0f}d  xoay {a['roll']:+.0f}d")
        else:
            info = "KHONG THAY BAN CO - dua ca ban co vao khung, du sang, khong loa"
        cv2.rectangle(view, (0, h - 34), (w, h), (0, 0, 0), -1)
        cv2.putText(view, info, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE if a is not None else RED, 1, cv2.LINE_AA)

        return np.hstack([view, self._panel(h, a, auto, msg, msg_color, min_images)])

    def _panel(self, h, a, auto, msg, msg_color, min_images):
        panel = np.full((h, PANEL_W, 3), 30, np.uint8)
        put = lambda text, y, color=WHITE, s=0.55, t=1: cv2.putText(
            panel, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, s, color, t, cv2.LINE_AA)

        n_img = len(self.shots)
        put(f"CAN CHUP: {self.n_done()}/{len(TARGETS)} tu the", 30, WHITE, 0.7, 2)
        put(f"So anh: {n_img}  (nen >= {max(min_images, len(TARGETS))})", 56, GRAY)

        current = set(self.satisfied(a)) if a is not None else set()
        nxt = self.next_target()
        y = 90
        for key, label, _, _ in TARGETS:
            if self.done[key]:
                put(f"[x] {label}", y, GREEN)
            elif nxt is not None and key == nxt[0]:
                put(f"> {label}", y, YELLOW, 0.55, 2)
            elif key in current:
                put(f"[~] {label}", y, YELLOW)   # đang đạt, giữ yên để chụp
            else:
                put(f"[ ] {label}", y, GRAY)
            y += 26

        y += 8
        if self.complete():
            put("DU TU THE! Chup them vai anh", y, GREEN, 0.6, 2)
            put("(SPACE) hoac bam c de hieu chuan", y + 24, GREEN, 0.55)
        else:
            put("Giu yen o tu the con thieu", y, WHITE)
            put("-> thanh vang day thi tu chup", y + 24, WHITE)
        y += 60
        put(f"Tu chup: {'BAT' if auto else 'TAT'} (a)", y, GREEN if auto else GRAY)
        put("SPACE chup | u bo anh vua chup", y + 24, GRAY)
        put("c hieu chuan | q thoat", y + 48, GRAY)
        if msg:
            put(msg, h - 16, msg_color, 0.55, 2)
        return panel
