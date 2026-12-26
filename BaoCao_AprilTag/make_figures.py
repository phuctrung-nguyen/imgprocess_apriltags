"""Tạo hình & biểu đồ cho báo cáo -> report/figures/

Chạy (từ thư mục gốc dự án):  python3 report/make_figures.py
Số liệu lấy từ: runs/*/results.csv, experiments/eval_tags.md, configs/calib.yaml, mô phỏng PnP,
và chạy lại một phần hệ thống trên ảnh thật data/raw/tags/.
"""

import csv
import math
import os
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "report" / "figures"
SCRATCH = Path(os.environ.get("SCRATCH", "/nonexistent"))

# Màu (bảng màu tham chiếu, chế độ sáng): 3 ô đầu đạt kiểm tra mọi cặp màu
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e5e5e3", "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "savefig.dpi": 200,
    "savefig.bbox": "tight", "figure.facecolor": SURF, "axes.facecolor": SURF, "legend.frameon": False,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  ", name)


def box(ax, x, y, w, h, text, fc="#f3f6fb", ec=BLUE, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.3))


# --- 1. Sơ đồ hệ thống ---------------------------------------------------------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10.5, 2.9))
    ax.set_xlim(0, 10.5); ax.set_ylim(0.35, 3.1); ax.axis("off")
    steps = [
        ("Camera\nD435i\n1280×720", "#f4f4f2", INK2, None),
        ("Giai đoạn 1 (CNN)\nYOLO11n-pose\nhọ + 4 góc thô", "#eaf2fc", BLUE, "YC2: vị trí trên ảnh"),
        ("Xử lý ảnh\ncontour trong vùng\nYOLO + tinh chỉnh\ngóc dưới pixel", "#e8f7f1", AQUA, None),
        ("Giai đoạn 2\nnắn thẳng tag\nđọc ID bằng\nbảng mã Hamming", "#fdeee6", ORANGE, "YC1: họ + ID"),
        ("PnP (IPPE)\nX, Y, Z\nroll, pitch, yaw", "#f4f4f2", INK2, "YC3: toạ độ, hướng"),
    ]
    w, h, gap, y = 1.8, 1.6, 0.3, 0.9
    for i, (t, fc, ec, req) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, y, w, h, t, fc, ec, fs=8.5)
        if req:
            ax.text(x + w / 2, y + h + 0.2, req, ha="center", fontsize=8.5, color=INK2, style="italic")
        if i:
            arrow(ax, x - gap + 0.03, y + h / 2, x - 0.03, y + h / 2)
    ax.text(0.1 + 3 * (w + gap) + w / 2, y - 0.3, "(so sánh: CNN đọc ID)", ha="center", fontsize=8, color=INK2)
    save(fig, "f01_pipeline.png")


# --- 2. Camera pinhole + méo ống kính -------------------------------------------------------
def fig_pinhole():
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), gridspec_kw={"width_ratios": [1.8, 1, 1]})
    ax = axs[0]; ax.axis("off"); ax.set_xlim(-0.3, 4.2); ax.set_ylim(-1.35, 1.3); ax.set_aspect("equal")
    ax.plot([0, 4], [0, 0], color=INK2, lw=0.8, ls="--")
    ax.plot([1.0, 1.0], [-0.9, 0.9], color=BLUE, lw=2)
    P = np.array([3.6, 0.95]); p = P * (1.0 / P[0])
    ax.plot([0, P[0]], [0, P[1]], color=ORANGE, lw=1.3)
    ax.plot(0, 0, "o", color=INK, ms=6); ax.text(-0.08, -0.22, "tâm camera C", ha="left", fontsize=8.5)
    ax.plot(*P, "o", color=ORANGE, ms=6); ax.text(P[0], P[1] + 0.15, "P (X, Y, Z)", ha="center", fontsize=9)
    ax.plot(*p, "o", color=BLUE, ms=6); ax.text(p[0] + 0.08, p[1] + 0.12, "p (u, v)", fontsize=9, color=BLUE)
    ax.annotate("", xy=(1.0, -1.1), xytext=(0, -1.1), arrowprops=dict(arrowstyle="<->", color=INK2))
    ax.text(0.5, -1.3, "f (tiêu cự)", ha="center", fontsize=8.5, color=INK2)
    ax.text(1.06, 0.95, "mặt phẳng ảnh", fontsize=8, color=BLUE)
    ax.text(3.95, -0.17, "trục quang học Z", fontsize=8, color=INK2, ha="right")
    ax.set_title("Mô hình pinhole: u = fx·X/Z + cx ,  v = fy·Y/Z + cy", fontsize=9.5)
    g = np.linspace(-1, 1, 9); t = np.linspace(-1, 1, 100)
    for ax, k, title in [(axs[1], -0.12, "Méo thùng (barrel)"), (axs[2], 0.12, "Méo gối (pincushion)")]:
        ax.set_aspect("equal"); ax.axis("off")
        for v in g:
            for x, y in [(t, np.full_like(t, v)), (np.full_like(t, v), t)]:
                r2 = x ** 2 + y ** 2
                ax.plot(x * (1 + k * r2), y * (1 + k * r2), color=BLUE, lw=0.9)
        ax.set_title(title, fontsize=9.5)
    save(fig, "f02_pinhole.png")


# --- 3. Các họ tag + viền chuẩn ---------------------------------------------------------------
def fig_families():
    from src.core.dictionaries import FAMILY_NAMES, load_families
    fams = load_families()
    fig, axs = plt.subplots(1, 6, figsize=(10.5, 2.3))
    for ax, name in zip(axs, FAMILY_NAMES):
        f = fams[name]
        ax.imshow(f.render(3, 1), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        b, w = f.border_start, f.width_at_border
        ax.add_patch(Rectangle((b - 0.5, b - 0.5), w, w, fill=False, ec=ORANGE, lw=2))
        ax.set_title(f"{name}\n{len(f.codes)} mã, h={f.h}", fontsize=8)
        ax.axis("off")
    save(fig, "f03_families.png")


# --- 4. Giao diện chụp hiệu chuẩn có hướng dẫn (dựng lại trên ảnh tổng hợp) -------------------
def fig_calib_guide():
    from src.calibration.calib_guide import CaptureGuide
    from src.calibration.calibrate import board_points, find_corners
    from src.core.camera import load_config
    cfg = load_config(); cb = cfg["checkerboard"]; pat = (cb["cols"], cb["rows"]); sq = cb["square_size"]
    K = np.array([[910.9, 0, 640], [0, 910.9, 360], [0, 0, 1]])
    s = 40; board = np.full(((pat[1] + 3) * s, (pat[0] + 3) * s), 255, np.uint8)
    for r in range(pat[1] + 1):
        for c in range(pat[0] + 1):
            if (r + c) % 2 == 0:
                board[s + r * s:s + (r + 1) * s, s + c * s:s + (c + 1) * s] = 0
    guide = CaptureGuide(pat, (1280, 720), K, board_points(*pat, sq))

    def render(R, center, z):
        mid = np.array([(pat[0] - 1) / 2 * sq, (pat[1] - 1) / 2 * sq, 0])
        t = np.linalg.inv(K) @ [center[0], center[1], 1] * z - R @ mid
        A = np.array([[sq / s, 0, -2 * sq], [0, sq / s, -2 * sq], [0, 0, 1]])
        return cv2.warpPerspective(board, K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A, (1280, 720), borderValue=150)
    rot = lambda ax_, d: cv2.Rodrigues(np.array(ax_, float) * math.radians(d))[0]
    last = None
    for R, c, z in [(np.eye(3), (640, 360), 0.9), (np.eye(3), (200, 120), 0.45), (rot([0, 1, 0], 35), (640, 360), 0.4),
                    (rot([1, 0, 0], 35), (640, 360), 0.4), (np.eye(3), (1080, 600), 0.45), (rot([0, 0, 1], 45), (900, 330), 0.4)]:
        img = render(R, c, z); cor = find_corners(img, pat)
        if cor is not None:
            guide.add(None, guide.analyze(cor)); last = (img, cor)
    img, cor = last
    view = guide.draw(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), cor, guide.analyze(cor), True, "Da chup #6", (0, 200, 0))
    cv2.imwrite(str(FIG / "f04_calib_guide.png"), view); print("   f04_calib_guide.png")


# --- 5. Kiểm tra chéo hiệu chuẩn ---------------------------------------------------------------
def fig_calib_cv():
    names = ["Tự hiệu chuẩn\n5 hệ số", "k₃ = 0", "k₃ = 0\np₁ = p₂ = 0", "Chỉ k₁", "K nhà máy\ndist = 0"]
    mean = [0.550, 0.616, 0.608, 0.710, 0.715]; std = [0.080, 0.079, 0.076, 0.088, 0.059]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    colors = [BLUE] + ["#9cbfe9"] * 3 + [ORANGE]
    ax.bar(names, mean, yerr=std, color=colors, width=0.55, capsize=4, error_kw=dict(ecolor=INK2, lw=1))
    for i, m in enumerate(mean):
        ax.text(i, m + std[i] + 0.015, f"{m:.3f}", ha="center", fontsize=9, color=INK)
    ax.set_ylabel("RMS chiếu lại trên ảnh chưa thấy (px)"); ax.set_ylim(0, 0.9); ax.grid(axis="x", visible=False)
    ax.set_title("Kiểm tra chéo hiệu chuẩn (10 lần chia đôi, 29 ảnh)", fontsize=10)
    save(fig, "f05_calib_cv.png")


# --- 8. Đường cong train ---------------------------------------------------------------------
def read_results(name):
    rows = list(csv.DictReader(open(ROOT / "runs" / name / "results.csv")))
    return [{k.strip(): float(v) for k, v in r.items()} for r in rows]


def fig_train_curves():
    a, b = read_results("tag_pose"), read_results("fam_pose")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, key, title in [(axs[0], "metrics/mAP50(B)", "mAP50 khung bao (val tổng hợp)"),
                           (axs[1], "train/cls_loss", "Hàm mất mát phân lớp (train)")]:
        ax.plot([r["epoch"] for r in a], [r[key] for r in a], color=ORANGE, label="1 model, 238 lớp (họ+ID)")
        ax.plot([r["epoch"] + 30 for r in b], [r[key] for r in b], color=BLUE, label="6 lớp (họ), train tiếp")
        ax.axvline(30.5, color=INK2, lw=0.8, ls=":")
        ax.set_xlabel("epoch"); ax.set_title(title, fontsize=10)
    axs[0].set_ylim(0, 1.02); axs[0].legend(loc="center right", fontsize=8.5)
    a_last, b_last = a[-1]["metrics/mAP50(B)"], b[-1]["metrics/mAP50(B)"]
    axs[0].annotate(f"{a_last:.3f}", (30, a_last), xytext=(18, 0.32), fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK2))
    axs[0].annotate(f"{b_last:.3f}", (45, b_last), xytext=(36, 0.75), fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK2))
    save(fig, "f08_train_curves.png")


# --- 10. Tinh chỉnh góc trên ảnh thật --------------------------------------------------------
def fig_refine():
    import json
    from src.detection.pipeline import TagPipeline
    pipe = TagPipeline()
    f = ROOT / "data" / "raw" / "tags" / "img_20261003_045643_710.png"
    img = cv2.imread(str(f)); res = pipe.detect(img)
    tiles = []
    for t in res[:3]:
        c = t["corners"]; ctr = c.mean(0); side = np.linalg.norm(c[1] - c[0]); r = int(side * 0.9)
        x0, y0 = int(ctr[0] - r), int(ctr[1] - r)
        crop = img[y0:y0 + 2 * r, x0:x0 + 2 * r]; S = 6
        big = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
        for pts, col in [(t["raw_corners"], (40, 80, 230)), (c, (60, 200, 60))]:
            q = ((np.asarray(pts) - [x0, y0] + 0.5) * S).astype(np.int32)
            cv2.polylines(big, [q], True, col, 3, cv2.LINE_AA)
        tiles.append(cv2.resize(big, (420, 420), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(FIG / "f10_refine.png"), np.hstack(tiles)); print("   f10_refine.png")
    return pipe


# --- 11. Kiến trúc CNN đọc ID -----------------------------------------------------------------
def fig_cnn():
    fig, ax = plt.subplots(figsize=(10.5, 2.9))
    ax.set_xlim(0, 11.6); ax.set_ylim(0, 2.9); ax.axis("off")
    layers = [("Ảnh nắn\nthẳng\n64×64×1", 1.0), ("Khối 1\n2×[conv3×3\n–BN–ReLU]\n+ maxpool\n32×32×32", 1.9),
              ("Khối 2\n(như khối 1)\n16×16×64", 1.6), ("Khối 3\n(như khối 1)\n8×8×128", 1.35),
              ("Flatten 8192\nDropout 0.3\nFC 256", 1.15)]
    x, w, gap = 0.1, 1.45, 0.35
    for i, (t, hgt) in enumerate(layers):
        box(ax, x, 1.5 - hgt / 2, w, hgt, t, "#eaf2fc", BLUE, fs=8)
        if i:
            arrow(ax, x - gap + 0.03, 1.5, x - 0.03, 1.5)
        x += w + gap
    bw = 2.0
    box(ax, x, 1.85, bw, 0.8, "Lớp: 238 (họ:ID)\n+ 1 'không phải tag'", "#fdeee6", ORANGE, fs=8)
    box(ax, x, 0.35, bw, 0.8, "Hướng xoay: 4\n(0/90/180/270°)", "#e8f7f1", AQUA, fs=8)
    arrow(ax, x - gap + 0.03, 1.5, x - 0.03, 2.2); arrow(ax, x - gap + 0.03, 1.5, x - 0.03, 0.8)
    ax.text(5.8, 0.02, "~2.4 triệu tham số · không global pooling (ID phụ thuộc vị trí từng bit) · chuẩn hoá độ sáng trong mạng",
            ha="center", fontsize=8, color=INK2)
    save(fig, "f11_cnn.png")


# --- 13. Mô phỏng PnP ----------------------------------------------------------------------
def fig_pnp():
    from src.calibration.calibrate import load_calibration
    from src.core.pose import estimate_pose, tag_object_points
    K, dist, _ = load_calibration(); rng = np.random.default_rng(0)
    zs = [0.3, 0.45, 0.6, 0.8, 1.0]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, size in zip(axs, (0.040, 0.020)):
        for sig, col in [(0.4, BLUE), (1.0, AQUA), (3.0, ORANGE)]:
            med = []
            for z in zs:
                e = []
                for _ in range(300):
                    rv = rng.normal(0, 1, 3); rv = rv / np.linalg.norm(rv) * math.radians(rng.uniform(0, 50))
                    R = cv2.Rodrigues(rv)[0]; u, v = rng.uniform(300, 980), rng.uniform(150, 570)
                    t = np.linalg.inv(K) @ [u, v, 1] * z
                    img, _ = cv2.projectPoints(tag_object_points(size), cv2.Rodrigues(R)[0], t, K, dist)
                    p = estimate_pose(img.reshape(-1, 2) + rng.normal(0, sig, (4, 2)), size, K, dist)
                    e.append(np.linalg.norm(p["t"] - t) * 1000)
                med.append(np.median(e))
            ax.plot([z * 100 for z in zs], med, "o-", color=col, ms=5, label=f"nhiễu góc {sig} px")
            ax.text(zs[-1] * 100 + 2, med[-1], f"{sig} px", fontsize=8.5, color=INK2, va="center")
        ax.set_yscale("log"); ax.set_xlabel("khoảng cách (cm)"); ax.set_xlim(25, 112)
        ax.set_title(f"Tag cạnh {size * 1000:.0f} mm", fontsize=10)
    axs[0].set_ylabel("sai số vị trí, trung vị (mm, thang log)"); axs[0].legend(fontsize=8.5, loc="upper left")
    save(fig, "f13_pnp_sim.png")


# --- 14. So sánh phương pháp -----------------------------------------------------------------
def fig_compare():
    names = ["1 model\n238 lớp", "2 giai đoạn\n+ CNN đọc ID", "2 giai đoạn\n+ Hamming", "Thư viện\nchính thức*"]
    acc = [6.7, 95.0, 100.0, 100.0]; ms = [9, 47, 73, 18]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    bars = ax.barh(names, acc, color=[ORANGE, AQUA, BLUE, "#b9b8b2"], height=0.55)
    for b_, a_, m_ in zip(bars, acc, ms):
        ax.text(a_ + 1.5, b_.get_y() + b_.get_height() / 2, f"{a_:.1f}%  ·  {m_} ms/ảnh", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 135); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xlabel("tỉ lệ nhận đúng họ + ID trên 60 tag thật (%)"); ax.grid(axis="y", visible=False)
    ax.set_title("So sánh phương pháp (* nhãn do chính thư viện chính thức tạo)", fontsize=9.5)
    save(fig, "f14_compare.png")


# --- 15. Giao diện app ----------------------------------------------------------------------
def fig_app(pipe):
    from src.app import draw
    from src.calibration.calibrate import load_calibration
    from src.core.camera import load_config
    from src.core.pose import estimate_pose, tag_size
    K, dist, _ = load_calibration(); sizes = load_config()["tag_size"]
    img = cv2.imread(str(ROOT / "data" / "raw" / "tags" / "img_20261003_045643_710.png"))
    tags = pipe.detect(img)
    for t in tags:
        t["size"] = tag_size(sizes, t["family"], t["id"]); t["pose"] = estimate_pose(t["corners"], t["size"], K, dist)
    cv2.imwrite(str(FIG / "f15_app.png"), draw(img.copy(), tags, K, dist, "hamming", 13.0)); print("   f15_app.png")


def copy_existing():
    """Ảnh đã tạo trong quá trình làm (giao diện chụp, tứ giác YOLO lệch, mẫu CNN, dữ liệu tổng hợp)."""
    pairs = {"capture_view2.png": "f06_capture_tool.png", "missed.jpg": "f09_yolo_rotated.jpg", "crops.jpg": "f12_cnn_crops.jpg"}
    for src, dst in pairs.items():
        if (SCRATCH / src).exists():
            shutil.copy(SCRATCH / src, FIG / dst); print("  ", dst)
        else:
            print("   (thiếu)", dst)
    prev = cv2.imread(str(ROOT / "data" / "generated" / "synth" / "preview.jpg"))
    if prev is not None:
        cv2.imwrite(str(FIG / "f07_synth.jpg"), prev[: prev.shape[0] * 2 // 5], [cv2.IMWRITE_JPEG_QUALITY, 88]); print("   f07_synth.jpg")
    calib_imgs = sorted((ROOT / "data" / "calib" / "images").glob("*.png"))
    if calib_imgs:
        tiles = [cv2.resize(cv2.imread(str(p)), (320, 180)) for p in calib_imgs[:: max(1, len(calib_imgs) // 8)][:8]]
        cv2.imwrite(str(FIG / "f16_calib_images.jpg"), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])); print("   f16_calib_images.jpg")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    print("Tạo hình vào", FIG.relative_to(ROOT))
    only = set(sys.argv[1:])     # vd: python3 report/make_figures.py fig_pipeline fig_cnn
    simple = [fig_pipeline, fig_pinhole, fig_families, fig_calib_guide, fig_calib_cv, fig_train_curves, fig_cnn, fig_pnp,
              fig_compare, copy_existing]
    for f in simple:
        if not only or f.__name__ in only:
            f()
    if not only or {"fig_refine", "fig_app"} & only:
        pipe = fig_refine(); fig_app(pipe)
    sys.stdout.flush(); os._exit(0)
