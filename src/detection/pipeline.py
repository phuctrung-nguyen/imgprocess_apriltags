"""Hệ 2 giai đoạn: tìm tag bằng CNN, đọc ID + tinh chỉnh góc bằng xử lý ảnh (hoặc CNN).

  Giai đoạn 1  YOLO11n-pose (6 lớp = 6 họ)        -> họ, 4 góc thô (sai ~3 px)
  Tinh chỉnh   khớp cạnh viền chuẩn trên ảnh      -> 4 góc dưới pixel
  Giai đoạn 2  nắn thẳng (homography) + đọc ID:
                 "hamming": lấy mẫu từng ô bit, so khớp bảng mã (src/dictionaries.py)
                 "cnn"    : CNN phân loại ảnh tag đã nắn thẳng (src/id_cnn.py)
               -> ID, số bit sai, hướng xoay đúng (sắp lại thứ tự 4 góc)

Thứ tự 4 góc trả về: trái-dưới, phải-dưới, phải-trên, trái-trên của tag (như official_detector.py),
toạ độ theo quy ước OpenCV.

Chạy thử:  python3 -m src.detection.pipeline data/raw/tags/img_xxx.png
"""

import argparse

import cv2
import numpy as np
from ultralytics import YOLO

from src.core.camera import ROOT
from src.core.dictionaries import FAMILY_NAMES, load_families
from src.detection.official_detector import allowed_ids

MODEL = ROOT / "runs" / "fam_pose" / "weights" / "best.pt"
IMGSZ = 960
CONF = 0.25


# --- tinh chỉnh góc ------------------------------------------------------------------------
def _sample(gray, pts):
    """Cường độ nội suy song tuyến tại các điểm (N, 2)."""
    m = pts.astype(np.float32).reshape(-1, 1, 2)
    return cv2.remap(gray, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def blur_for_refine(gray):
    return cv2.GaussianBlur(gray, (0, 0), 0.6).astype(np.float32)


def refine_corners(gray, corners, fam, n_samples=24, blurred=None):
    """Tinh chỉnh 4 góc: mỗi cạnh dò vị trí biên đen/trắng mạnh nhất dọc pháp tuyến, khớp đường
    thẳng, góc = giao 2 cạnh kề. Chỉ dò trong ±0.45 ô để không bắt nhầm cạnh trong khung đen.

    Chiều biên đã biết: cổ điển đi từ ngoài vào là trắng -> đen, đảo viền là đen -> trắng.
    Trả về (4 góc mới, True) hoặc (góc cũ, False) nếu không khớp được.
    blurred: ảnh đã làm mờ bằng blur_for_refine (tính 1 lần cho cả khung hình để chạy nhanh).
    """
    c = np.asarray(corners, np.float64)
    center = c.mean(axis=0)
    side = np.mean([np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)])
    cell = side / fam.width_at_border
    reach = max(1.0, 0.45 * cell)
    steps = np.linspace(-reach, reach, max(9, int(reach * 8) | 1))
    sign = -1.0 if not fam.reversed_border else 1.0      # đạo hàm mong đợi khi đi vào trong
    g = blur_for_refine(gray) if blurred is None else blurred
    ts = np.linspace(0.12, 0.88, n_samples)

    lines = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        if np.linalg.norm(b - a) < 1e-6:
            return c, False
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        if np.dot(center - (a + b) / 2, n) < 0:       # pháp tuyến hướng vào trong tag
            n = -n
        # dò cả n_samples điểm trên cạnh cùng lúc: prof[j] = cường độ dọc pháp tuyến tại điểm j
        p = a + ts[:, None] * (b - a)
        prof = _sample(g, (p[:, None] + steps[None, :, None] * n).reshape(-1, 2)).reshape(n_samples, -1)
        der = sign * np.gradient(prof, axis=1)
        k = np.argmax(der, axis=1)
        j = np.flatnonzero((der[np.arange(n_samples), k] > 0) & (k > 0) & (k < len(steps) - 1))
        k = k[j]
        # đỉnh dưới pixel: parabol qua 3 điểm
        y0, y1, y2 = der[j, k - 1], der[j, k], der[j, k + 1]
        den = y0 - 2 * y1 + y2
        off = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1), 0.0)
        found = p[j] + (steps[k] + off * (steps[1] - steps[0]))[:, None] * n
        if len(found) < n_samples // 3:
            return c, False
        vx, vy, x0, y0 = cv2.fitLine(np.array(found, np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))

    new = []
    for i in range(4):   # góc i = giao cạnh (i-1, i) và cạnh (i, i+1)
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return c, False
        t = np.linalg.solve(A, p2 - p1)
        new.append(p1 + t[0] * d1)
    new = np.array(new)
    if np.abs(new - c).max() > 2 * reach + 1:          # dịch quá xa -> nghi ngờ, giữ góc cũ
        return c, False
    return new, True


# --- đọc ID bằng bảng mã Hamming ------------------------------------------------------------
def grid_homography(fam, corners):
    """Homography từ toạ độ lưới (đơn vị ô, gốc ở góc trên-trái lưới total_width) sang ảnh."""
    b, w = fam.border_start, fam.width_at_border
    src = np.array([[b, b + w], [b + w, b + w], [b + w, b], [b, b]], np.float32)   # trái-dưới, ...
    return cv2.getPerspectiveTransform(src, np.asarray(corners, np.float32))


def sample_grid(gray, fam, corners, sub=3):
    """Cường độ trung bình từng ô của lưới total_width x total_width (lấy sub x sub điểm trong ô)."""
    n = fam.total_width
    o = (np.arange(sub) + 0.5) / sub * 0.6 + 0.2                         # 60% giữa ô, tránh biên
    ys, xs = np.mgrid[0:n, 0:n]
    pts = np.stack([(xs[..., None, None] + o[None, :]).repeat(sub, -2),
                    (ys[..., None, None] + o[:, None]).repeat(sub, -1)], -1).reshape(-1, 2)
    img_pts = cv2.perspectiveTransform(pts[None].astype(np.float32), grid_homography(fam, corners))[0]
    return _sample(gray.astype(np.float32, copy=False), img_pts).reshape(n, n, sub * sub).mean(-1)


def decode_hamming(gray, fam, corners, allowed):
    """Đọc ID. Trả về dict (id, hamming, rotation, contrast) hoặc None."""
    vals = sample_grid(gray, fam, corners)
    lay = fam.layout()
    black, white = vals[lay == 0], vals[lay == 1]
    contrast = float(np.median(white) - np.median(black))
    if contrast < 15:
        return None
    grid = vals > (np.median(white) + np.median(black)) / 2
    m = fam.match(grid)
    if m.hamming > fam.max_errors or m.id not in allowed:
        return None
    return {"id": m.id, "hamming": m.hamming, "rotation": m.rotation, "contrast": contrast}


def rescale_quad(fam, corners, k):
    """Nở (k > 0) / co (k < 0) tứ giác k ô mỗi phía, giữ đúng phối cảnh (qua homography lưới)."""
    b, w = fam.border_start, fam.width_at_border
    sq = np.array([[[b - k, b + w + k], [b + w + k, b + w + k], [b + w + k, b - k], [b - k, b - k]]], np.float32)
    return cv2.perspectiveTransform(sq, grid_homography(fam, corners))[0].astype(np.float64)


# YOLO đôi khi đặt góc lệch 1-3 ô (vd mép giấy / mép ngoài khung đen) trên ảnh thật -> thử các cỡ này
SCALE_STEPS = [0, -0.5, 0.5, -1, 1, -1.5, 1.5, -2, 2, -2.5, 2.5, -3, 3]


def roi_quads(gray, box, expected_side, max_quads=6):
    """Tìm tứ giác lồi trong vùng YOLO báo bằng xử lý ảnh cổ điển (dùng khi góc YOLO bị xoay lệch).

    Khối: lọc nhiễu -> ngưỡng thích nghi (cả 2 chiều: tứ giác tối và tứ giác sáng) -> contour
    -> xấp xỉ đa giác 4 đỉnh, lồi -> giữ cạnh gần expected_side. Trả về list tứ giác (4x2, toạ độ ảnh),
    thứ tự đỉnh cùng chiều với quy ước (trái-dưới, phải-dưới, phải-trên, trái-trên), điểm bắt đầu tuỳ ý.
    """
    h, w = gray.shape
    x0, y0, x1, y1 = box
    pad = 0.3 * max(x1 - x0, y1 - y0)
    x0, y0 = int(max(x0 - pad, 0)), int(max(y0 - pad, 0))
    x1, y1 = int(min(x1 + pad, w)), int(min(y1 + pad, h))
    roi = cv2.GaussianBlur(gray[y0:y1, x0:x1], (3, 3), 0)
    if roi.size == 0:
        return []
    block = max(3, int(expected_side * 0.6) | 1)
    quads = []
    for inv in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        bw = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C, inv, block, 5)
        contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            if peri < 2.0 * expected_side or peri > 8.0 * expected_side:
                continue
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            q = approx.reshape(4, 2).astype(np.float64) + [x0, y0]
            sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
            if sides.min() < 0.5 * sides.max():
                continue
            # cùng chiều với quy ước: diện tích có dấu âm (trái-dưới -> phải-dưới -> phải-trên trên ảnh y xuống)
            area2 = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
            if area2 > 0:
                q = q[::-1]
            quads.append((abs(np.mean(sides) - expected_side), q))
    quads.sort(key=lambda t: t[0])
    return [q for _, q in quads[:max_quads]]


def reorder(corners, rotation):
    """Sắp lại 4 góc theo hướng xoay tìm được khi giải mã (np.rot90(grid, rotation))."""
    return np.roll(np.asarray(corners), rotation, axis=0)


# --- toàn bộ hệ thống -----------------------------------------------------------------------
class TagPipeline:
    def __init__(self, model=MODEL, id_reader="hamming", cfg=None):
        self.yolo = YOLO(str(model))
        self.families = load_families()
        self.allowed = allowed_ids(cfg)
        self.id_reader = id_reader
        if id_reader == "cnn":
            from src.training.id_cnn import IdReader
            self.cnn = IdReader()

    def _read_id(self, gray, fam, corners):
        if self.id_reader == "cnn":
            return self.cnn.read(gray, fam, corners, self.allowed[fam.name])
        return decode_hamming(self._gray_f, fam, corners, self.allowed[fam.name])

    def detect(self, image, conf=CONF, refine=True):
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        r = self.yolo.predict(image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
                              imgsz=IMGSZ, conf=conf, verbose=False)[0]
        self._blurred, self._gray_f = blur_for_refine(gray), gray.astype(np.float32)   # dùng chung cho mọi tag
        out = []
        for cls, score, kp, box in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                       np.ascontiguousarray(r.keypoints.xy.cpu().numpy()), r.boxes.xyxy.cpu().numpy()):
            yolo_family = FAMILY_NAMES[int(cls)]
            found = self._decode_one(gray, kp, yolo_family, refine)
            if found is None:   # góc YOLO lệch (thường bị xoay) -> tìm tứ giác bằng xử lý ảnh trong vùng YOLO
                side = np.mean(np.linalg.norm(kp - np.roll(kp, -1, axis=0), axis=1))
                for q in roi_quads(gray, box, side):
                    found = self._decode_one(gray, q, yolo_family, refine, scales=False)
                    if found is not None:
                        found["quad_source"] = "contour"
                        break
            if found is not None:
                found.update(score=float(score), yolo_family=yolo_family, raw_corners=kp)
                out.append(found)
        return out

    def _decode_one(self, gray, kp, yolo_family, refine, scales=True):
        """Thử họ YOLO đoán trước (đúng ~98%), các họ khác sau; mỗi họ thử nhiều cỡ tứ giác."""
        for name in [yolo_family] + [f for f in FAMILY_NAMES if f != yolo_family]:
            fam = self.families[name]
            for k in SCALE_STEPS if (scales and name == yolo_family) else [0]:
                start = rescale_quad(fam, kp, k) if k else kp.astype(np.float64)
                corners, refined = refine_corners(gray, start, fam, blurred=self._blurred) if refine else (start, False)
                res = self._read_id(gray, fam, corners)
                if res is None and refined:        # tinh chỉnh hỏng -> thử lại với góc chưa tinh chỉnh
                    corners, refined = start, False
                    res = self._read_id(gray, fam, corners)
                if res is not None:
                    return {"family": name, "id": res["id"], "corners": reorder(corners, res["rotation"]),
                            "hamming": res["hamming"], "refined": refined, "scale_step": k, "quad_source": "yolo"}
        return None


def main():
    ap = argparse.ArgumentParser(description="Chạy thử hệ 2 giai đoạn trên 1 ảnh")
    ap.add_argument("image")
    ap.add_argument("--reader", choices=["hamming", "cnn"], default="hamming", help="cách đọc ID")
    args = ap.parse_args()
    img = cv2.imread(args.image)
    for t in TagPipeline(id_reader=args.reader).detect(img):
        print(f"{t['family']}#{t['id']}  bit sai {t['hamming']}  tinh chỉnh {t['refined']}  "
              f"góc {np.round(t['corners'], 1).tolist()}")


if __name__ == "__main__":
    main()
