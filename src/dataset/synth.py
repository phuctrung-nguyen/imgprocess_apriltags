"""Bước 6 — Sinh dữ liệu train tổng hợp cho YOLO-pose.

Chạy:  python3 -m src.dataset.synth --preview            # 20 ảnh mẫu -> data/generated/synth/preview.jpg (xem trước)
       python3 -m src.dataset.synth --n 20000 --val 1000 # sinh hàng loạt -> data/generated/synth/

Mỗi ảnh: nền ngẫu nhiên (ảnh nền D435i của bạn / COCO / hoa văn tự sinh) + 1-6 tag thật (6 họ,
ID theo config.yaml tag_ids) dán trên "tấm bìa" + vài tag GIẢ (lưới bit ngẫu nhiên, không có nhãn)
để model học phân biệt + nhoè, nhiễu, đổi sáng, bóng, chói, che khuất.

Tag được đặt trong không gian 3D rồi chiếu bằng K đã hiệu chuẩn, kích thước thật lấy từ
config.yaml tag_size -> kích thước và phối cảnh giống ảnh D435i thật.

Nhãn YOLO-pose (1 dòng / tag):  lớp  cx cy w h  x0 y0 2  x1 y1 2  x2 y2 2  x3 y3 2   (chuẩn hoá 0-1)
  lớp = (họ, ID); 4 điểm = 4 góc viền chuẩn theo thứ tự trái-dưới, phải-dưới, phải-trên, trái-trên
  (giống src/official_detector.py). Không lật ngang ảnh khi train (tag lật gương không phải tag).
"""

import argparse
import math
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.calibration.calibrate import load_calibration
from src.core.camera import RAW_DIR, ROOT, load_config
from src.core.dictionaries import FAMILY_NAMES, load_families
from src.detection.official_detector import allowed_ids

OUT_DIR = ROOT / "data" / "generated" / "synth"
COCO_DIR = ROOT / "data" / "external" / "coco_val2017"
W, H = 1280, 720

BG_WEIGHTS = {"own": 0.4, "coco": 0.4, "pattern": 0.2}
N_TAGS = (1, 6)            # số tag thật mỗi ảnh
N_FAKES = (0, 3)           # số tag giả mỗi ảnh
DIST_M = (0.2, 1.4)        # khoảng cách camera -> tag
MAX_TILT_DEG = 70
MIN_CELL_PX = 1.5          # ô bit nhỏ hơn thế này trên ảnh -> bỏ (không thể đọc được)


# --- lớp -----------------------------------------------------------------------------------
def class_list(cfg=None):
    """[(họ, ID), ...] theo thứ tự cố định -> chỉ số lớp của model."""
    allowed = allowed_ids(cfg)
    return [(f, i) for f in FAMILY_NAMES for i in sorted(allowed[f])]


# --- nền -----------------------------------------------------------------------------------
def list_backgrounds():
    own = sorted((RAW_DIR / "backgrounds").glob("*.png"))
    coco = sorted(COCO_DIR.glob("*.jpg"))
    return [str(p) for p in own], [str(p) for p in coco]


def random_crop(img, rng):
    """Cắt/phóng ngẫu nhiên về W x H."""
    h, w = img.shape[:2]
    s = max(W / w, H / h) * rng.uniform(1.0, 1.6)
    img = cv2.resize(img, (int(w * s) + 1, int(h * s) + 1))
    y = rng.integers(0, img.shape[0] - H + 1)
    x = rng.integers(0, img.shape[1] - W + 1)
    return img[y:y + H, x:x + W]


def pattern_background(rng):
    """Hoa văn dễ gây nhầm: ô kẻ, sọc, khối đen trắng, chữ, nhiễu."""
    img = np.full((H, W, 3), rng.integers(40, 220, 3), np.uint8)
    for _ in range(rng.integers(3, 9)):
        kind = rng.integers(0, 4)
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        if kind == 0:     # ô kẻ / bàn cờ
            step = int(rng.integers(8, 80))
            x0, y0 = rng.integers(0, W), rng.integers(0, H)
            for yy in range(0, int(rng.integers(100, 500)), step):
                for xx in range(0, int(rng.integers(100, 600)), step):
                    if (xx // step + yy // step) % 2:
                        cv2.rectangle(img, (x0 + xx, y0 + yy), (x0 + xx + step, y0 + yy + step), color, -1)
        elif kind == 1:   # sọc
            step, thick = int(rng.integers(6, 40)), int(rng.integers(1, 12))
            for k in range(-H, W, step):
                cv2.line(img, (k, 0), (k + H, H), color, thick)
        elif kind == 2:   # khối chữ nhật
            for _ in range(rng.integers(5, 30)):
                x, y = rng.integers(0, W), rng.integers(0, H)
                cv2.rectangle(img, (x, y), (x + int(rng.integers(5, 120)), y + int(rng.integers(5, 120))),
                              (0, 0, 0) if rng.random() < 0.5 else (255, 255, 255), -1)
        else:             # chữ
            for _ in range(rng.integers(3, 15)):
                text = "".join(chr(int(c)) for c in rng.integers(48, 91, rng.integers(3, 12)))
                cv2.putText(img, text, (int(rng.integers(0, W)), int(rng.integers(0, H))),
                            cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.5, 3), color, int(rng.integers(1, 5)))
    noise = rng.normal(0, rng.uniform(0, 25), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def background(own, coco, rng):
    kind = rng.choice(list(BG_WEIGHTS), p=list(BG_WEIGHTS.values()))
    if kind == "own" and own:
        img = cv2.imread(own[rng.integers(len(own))])
    elif kind in ("own", "coco") and coco:
        img = cv2.imread(coco[rng.integers(len(coco))])
    else:
        return pattern_background(rng)
    return random_crop(img, rng)


# --- tấm bìa có tag --------------------------------------------------------------------------
def card_image(grid, cell_px, rng):
    """Ảnh 'tấm bìa': lưới tag (True = trắng) + lề giấy trắng + (có thể) viền bìa nâu.

    Trả về (ảnh BGR, toạ độ pixel 4 góc lưới tag trong ảnh bìa, lề tính bằng ô).
    """
    n = grid.shape[0]
    paper = np.array([rng.integers(200, 256)] * 3) - rng.integers(0, 15, 3)
    ink = rng.integers(0, 60)
    tag = np.where(grid[..., None], paper, ink).astype(np.uint8)
    tag = cv2.resize(tag, (n * cell_px, n * cell_px), interpolation=cv2.INTER_NEAREST)

    margin = int(cell_px * rng.uniform(0.3, 1.5))
    card = cv2.copyMakeBorder(tag, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=paper.tolist())
    if rng.random() < 0.5:   # viền bìa các-tông như tag người dùng dán
        brown = [int(rng.integers(50, 110)), int(rng.integers(110, 160)), int(rng.integers(150, 210))]
        b = int(cell_px * rng.uniform(0.5, 3))
        card = cv2.copyMakeBorder(card, b, b + int(cell_px * rng.uniform(0, 2)), b, b, cv2.BORDER_CONSTANT, value=brown)
        margin += b
    return card, margin


def fake_grid(rng):
    """Lưới bit ngẫu nhiên có khung, trông giống tag nhưng không phải mã hợp lệ."""
    n = int(rng.integers(7, 12))
    g = rng.random((n, n)) < 0.5
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = True          # viền trắng
    g[1, 1:-1] = g[-2, 1:-1] = g[1:-1, 1] = g[1:-1, -2] = False   # khung đen
    return g, n - 2   # viền chuẩn = khung đen


# --- hình học ------------------------------------------------------------------------------
def random_pose(K, rng):
    """R, t của tag trong hệ camera: khoảng cách, vị trí trên ảnh, xoay, nghiêng ngẫu nhiên."""
    z = math.exp(rng.uniform(math.log(DIST_M[0]), math.log(DIST_M[1])))
    u, v = rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.95) * H
    t = np.linalg.inv(K) @ np.array([u, v, 1.0]) * z
    roll = cv2.Rodrigues(np.array([0, 0, rng.uniform(0, 2 * math.pi)]))[0]
    tilt_angle = min(abs(rng.normal(0, math.radians(30))), math.radians(MAX_TILT_DEG))
    axis = rng.uniform(0, 2 * math.pi)
    tilt = cv2.Rodrigues(np.array([math.cos(axis), math.sin(axis), 0]) * tilt_angle)[0]
    return tilt @ roll, t


def place(img, mask, card, ref_px, side_m, K, rng, min_side_px=0.0):
    """Chiếu tấm bìa vào ảnh. ref_px: (x0, x1) chỉ số pixel bắt đầu/kết thúc viền chuẩn trong ảnh bìa.
    Viền chuẩn nhỏ hơn min_side_px trên ảnh -> không đặt.

    Trả về 4 góc viền chuẩn trên ảnh (trái-dưới, phải-dưới, phải-trên, trái-trên) hoặc None.
    """
    R, t = random_pose(K, rng)
    # Quy ước OpenCV: tâm pixel ở toạ độ nguyên -> mép giữa pixel i-1 và i nằm ở i - 0.5
    x0, x1 = ref_px[0] - 0.5, ref_px[1] - 0.5
    m_per_px = side_m / (x1 - x0)
    c = (x0 + x1) / 2
    A = np.array([[m_per_px, 0, -c * m_per_px], [0, m_per_px, -c * m_per_px], [0, 0, 1]])
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A

    ref = np.array([[x0, x1], [x1, x1], [x1, x0], [x0, x0]], np.float64)
    ch, cw = card.shape[:2]
    outline = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float64)
    pts = cv2.perspectiveTransform(ref[None], Hm)[0]
    out = cv2.perspectiveTransform(outline[None], Hm)[0]
    if not np.all((pts > 2) & (pts < [W - 2, H - 2])):
        return None
    if np.linalg.norm(pts[1] - pts[0]) < min_side_px:
        return None
    # chồng lên tag đã đặt -> bỏ
    poly = np.zeros_like(mask)
    cv2.fillConvexPoly(poly, out.astype(np.int32), 1)
    if (poly & mask).any():
        return None

    warped = cv2.warpPerspective(card, Hm, (W, H), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpPerspective(np.ones((ch, cw), np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    img[:] = (img * (1 - alpha) + warped * alpha).astype(np.uint8)
    mask |= poly
    return pts


# --- hiệu ứng ảnh ---------------------------------------------------------------------------
def occlude(img, pts, rng):
    """Che một góc/cạnh tag (tối đa ~20% diện tích)."""
    side = np.linalg.norm(pts[1] - pts[0])
    p = pts[rng.integers(4)] + rng.normal(0, side * 0.15, 2)
    r = side * rng.uniform(0.1, 0.25)
    color = tuple(int(c) for c in rng.integers(0, 256, 3))
    cv2.circle(img, tuple(p.astype(int)), int(r), color, -1)


def photometric(img, rng):
    f = img.astype(np.float32)
    # ánh sáng không đều (gradient) + độ sáng / tương phản / gamma
    gx, gy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    a = rng.uniform(0, 2 * math.pi)
    f *= (1 + rng.uniform(0, 0.5) * (gx * math.cos(a) + gy * math.sin(a)))[..., None]
    f = f * rng.uniform(0.6, 1.3) + rng.uniform(-40, 30)
    f = 255 * (np.clip(f, 0, 255) / 255) ** rng.uniform(0.7, 1.5)
    # bóng đổ
    if rng.random() < 0.3:
        shadow = np.zeros((H, W), np.float32)
        poly = rng.integers([0, 0], [W, H], (int(rng.integers(3, 7)), 2)).astype(np.int32)
        cv2.fillPoly(shadow, [poly], 1.0)
        shadow = cv2.GaussianBlur(shadow, (0, 0), rng.uniform(5, 40))
        f *= (1 - rng.uniform(0.3, 0.6) * shadow)[..., None]
    # chói
    if rng.random() < 0.2:
        glare = np.zeros((H, W), np.float32)
        cv2.circle(glare, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(20, 150)), 1.0, -1)
        f += 255 * rng.uniform(0.3, 0.9) * cv2.GaussianBlur(glare, (0, 0), rng.uniform(10, 40))[..., None]
    img = np.clip(f, 0, 255).astype(np.uint8)
    # nhoè: gauss hoặc chuyển động
    r = rng.random()
    if r < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.6))
    elif r < 0.55:
        k = int(rng.integers(3, 10))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2] = 1 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        img = cv2.filter2D(img, -1, cv2.warpAffine(kernel, rot, (k, k)))
    # nhiễu cảm biến
    noise = rng.normal(0, rng.uniform(0, 8), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


# --- sinh 1 ảnh -----------------------------------------------------------------------------
_CTX = {}


def _init(seed):
    cfg = load_config()
    K, _, _ = load_calibration()
    own, coco = list_backgrounds()
    classes = class_list(cfg)
    _CTX.update(cfg=cfg, K=K, own=own, coco=coco, families=load_families(),
                classes=classes, class_idx={c: i for i, c in enumerate(classes)},
                sizes=cfg["tag_size"], seed=seed)


def make_sample(index):
    """Trả về (ảnh BGR, list (lớp, 4 góc))."""
    c = _CTX
    rng = np.random.default_rng([c["seed"], index])
    K, fams, sizes = c["K"], c["families"], c["sizes"]
    img = background(c["own"], c["coco"], rng)
    mask = np.zeros((H, W), np.uint8)
    labels = []

    for _ in range(int(rng.integers(N_TAGS[0], N_TAGS[1] + 1)) * 3):   # thử nhiều lần nếu bị chồng
        if len(labels) >= N_TAGS[1]:
            break
        fam_name, tag_id = c["classes"][rng.integers(len(c["classes"]))]
        fam = fams[fam_name]
        side_m = sizes.get(f"{fam_name}:{tag_id}", sizes.get(fam_name, sizes["default"]))
        # độ phân giải render ~2x kích thước ô dự kiến trên ảnh (chống răng cưa)
        cell_m = side_m / fam.width_at_border
        cell_px = int(np.clip(round(2 * K[0, 0] * cell_m / DIST_M[0]), 4, 24))
        card, margin = card_image(fam.to_grid(tag_id), cell_px, rng)
        x0 = margin + fam.border_start * cell_px
        x1 = x0 + fam.width_at_border * cell_px
        pts = place(img, mask, card, (x0, x1), side_m, K, rng, MIN_CELL_PX * fam.width_at_border)
        if pts is None:
            continue
        if rng.random() < 0.15:
            occlude(img, pts, rng)
        labels.append((c["class_idx"][(fam_name, tag_id)], pts))

    for _ in range(int(rng.integers(N_FAKES[0], N_FAKES[1] + 1))):
        g, wab = fake_grid(rng)
        if rng.random() < 0.5:     # cả kiểu "đảo viền": ô trắng trong khung đen
            g = ~g
        card, margin = card_image(g, 12, rng)
        x0 = margin + 1 * 12
        place(img, mask, card, (x0, x0 + wab * 12), rng.uniform(0.02, 0.05), K, rng)

    return photometric(img, rng), labels


def yolo_line(cls, pts):
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    pad = 0.15 * max(x1 - x0, y1 - y0)   # hộp bao rộng hơn viền chuẩn một chút (gồm cả phần bit ngoài)
    x0, y0 = max(x0 - pad, 0), max(y0 - pad, 0)
    x1, y1 = min(x1 + pad, W), min(y1 + pad, H)
    vals = [(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]
    for x, y in pts:
        vals += [x / W, y / H, 2]
    return f"{cls} " + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals)


def _write(args):
    index, split = args
    img, labels = make_sample(index)
    name = f"{split}_{index:06d}"
    rng = np.random.default_rng([_CTX["seed"], index, 7])
    cv2.imwrite(str(OUT_DIR / "images" / split / f"{name}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))])
    (OUT_DIR / "labels" / split / f"{name}.txt").write_text(
        "\n".join(yolo_line(c, p) for c, p in labels) + ("\n" if labels else ""))
    return len(labels)


def draw_labels(img, labels, classes):
    out = img.copy()
    for cls, pts in labels:
        p = pts.astype(np.int32)
        cv2.polylines(out, [p], True, (0, 255, 0), 2)
        cv2.circle(out, tuple(p[0]), 5, (0, 0, 255), -1)
        fam, tid = classes[cls]
        cv2.putText(out, f"{fam.replace('tag', '')}#{tid}", (int(p[3][0]), int(p[3][1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out


def write_dataset_yaml(classes):
    data = {
        "path": str(OUT_DIR), "train": "images/train", "val": "images/val",
        "kpt_shape": [4, 3], "flip_idx": [0, 1, 2, 3],
        "names": {i: f"{f}:{t}" for i, (f, t) in enumerate(classes)},
    }
    (OUT_DIR / "dataset.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def main():
    ap = argparse.ArgumentParser(description="Sinh dữ liệu tổng hợp YOLO-pose")
    ap.add_argument("--preview", action="store_true", help="chỉ sinh 20 ảnh mẫu có vẽ nhãn để xem")
    ap.add_argument("--n", type=int, default=20000, help="số ảnh train")
    ap.add_argument("--val", type=int, default=1000, help="số ảnh val")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    _init(args.seed)
    own, coco = _CTX["own"], _CTX["coco"]
    print(f"Nền: {len(own)} ảnh của bạn, {len(coco)} ảnh COCO, + hoa văn tự sinh. "
          f"{len(_CTX['classes'])} lớp ({len(FAMILY_NAMES)} họ).")

    if args.preview:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tiles = []
        for i in range(20):
            img, labels = make_sample(10_000_000 + i)
            tiles.append(cv2.resize(draw_labels(img, labels, _CTX["classes"]), (640, 360)))
        grid = np.vstack([np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(5)])
        path = OUT_DIR / "preview.jpg"
        cv2.imwrite(str(path), grid)
        print("Đã lưu", path.relative_to(ROOT))
        return

    for split in ("train", "val"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    jobs = [(i, "train") for i in range(args.n)] + [(args.n + i, "val") for i in range(args.val)]
    total = 0
    with Pool(args.workers, initializer=_init, initargs=(args.seed,)) as pool, \
            tqdm(total=len(jobs), unit="ảnh", desc="Sinh dữ liệu") as bar:
        for n in pool.imap_unordered(_write, jobs, chunksize=32):
            total += n
            bar.update(1)
            bar.set_postfix(tag=total)
    write_dataset_yaml(_CTX["classes"])
    print("Đã lưu", (OUT_DIR / "dataset.yaml").relative_to(ROOT))


if __name__ == "__main__":
    main()
