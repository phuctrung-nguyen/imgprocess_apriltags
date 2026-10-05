"""Bước 3 — Sinh ảnh tag để in vào thư mục tags/.

Chạy:  python3 -m src.dataset.make_tags                                  # mọi họ, ID 0-11, cỡ theo config.yaml
       python3 -m src.dataset.make_tags --family tag36h11 --ids 0-5 --size 60

--size là cạnh "viền chuẩn" (mm) — đúng con số ghi vào config.yaml tag_size và đo bằng thước:
cổ điển = cạnh ngoài khung đen, đảo viền = cạnh trong khung đen.

In: chọn "Actual size / 100%", KHÔNG chọn "Fit to page", rồi đo lại bằng thước.

TODO:
  [x] Chọn họ + danh sách ID + kích thước in (mm)
  [x] Sinh ảnh tag (viền trắng + viền đen + lưới bit), phóng to bằng nội suy nearest
  [x] Ghép lên trang A4 ở 300 dpi, ghi chú họ / ID / kích thước dưới mỗi tag
  [x] Lưu vào tags/
"""

import argparse

import cv2
import numpy as np
from PIL import Image

from src.core.camera import ROOT, load_config
from src.core.dictionaries import FAMILY_NAMES, load_families

DPI = 300
A4_MM = (210, 297)
MARGIN_MM = 12
GAP_MM = 8          # khoảng trống giữa các tag (đủ rộng để detector không gộp 2 tag)
LABEL_MM = 6        # chiều cao dòng chữ dưới tag
OUT_DIR = ROOT / "assets" / "printables"


def mm2px(mm):
    return int(round(mm / 25.4 * DPI))


def parse_ids(text):
    """'0-5,8,10-11' -> [0, 1, 2, 3, 4, 5, 8, 10, 11]"""
    ids = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        ids += list(range(int(a), int(b or a) + 1))
    return ids


def tag_image(fam, tag_id, size_mm):
    """Ảnh tag (cả phần ngoài viền chuẩn) sao cho viền chuẩn rộng đúng size_mm."""
    cell_mm = size_mm / fam.width_at_border
    side = mm2px(cell_mm * fam.total_width)
    return cv2.resize(fam.render(tag_id), (side, side), interpolation=cv2.INTER_NEAREST), cell_mm


def make_pages(fam, ids, size_mm):
    page_w, page_h = mm2px(A4_MM[0]), mm2px(A4_MM[1])
    margin, gap, label_h = mm2px(MARGIN_MM), mm2px(GAP_MM), mm2px(LABEL_MM)
    first, cell_mm = tag_image(fam, ids[0], size_mm)
    side = first.shape[0]
    cols = max(1, (page_w - 2 * margin + gap) // (side + gap))
    rows = max(1, (page_h - 2 * margin - label_h + gap) // (side + label_h + gap))
    if side > page_w - 2 * margin:
        raise SystemExit(f"Tag {cell_mm * fam.total_width:.0f} mm không vừa trang A4")

    pages = []
    per_page = cols * rows
    for start in range(0, len(ids), per_page):
        page = np.full((page_h, page_w), 255, np.uint8)
        for k, tag_id in enumerate(ids[start:start + per_page]):
            r, c = divmod(k, cols)
            x = margin + c * (side + gap)
            y = margin + r * (side + label_h + gap)
            page[y:y + side, x:x + side] = tag_image(fam, tag_id, size_mm)[0]
            label = f"{fam.name} #{tag_id}  {size_mm:g}mm"
            cv2.putText(page, label, (x, y + side + label_h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9 * label_h / 60, 0, 2, cv2.LINE_AA)
        cv2.putText(page, f"{fam.name}: canh vien chuan = {size_mm:g} mm "
                          f"({'canh TRONG khung den' if fam.reversed_border else 'canh NGOAI khung den'}). "
                          "In 100%, khong 'Fit to page'.",
                    (margin, page_h - margin // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
        pages.append(page)
    return pages


def save(pages, stem):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pngs = []
    for i, page in enumerate(pages):
        path = OUT_DIR / f"{stem}_p{i + 1}.png"
        cv2.imwrite(str(path), page)
        pngs.append(path)
    pdf = OUT_DIR / f"{stem}.pdf"
    imgs = [Image.fromarray(p) for p in pages]
    imgs[0].save(pdf, save_all=True, append_images=imgs[1:], resolution=DPI)
    return pngs, pdf


def main():
    ap = argparse.ArgumentParser(description="Sinh trang tag A4 để in")
    ap.add_argument("--family", nargs="+", default=FAMILY_NAMES, choices=FAMILY_NAMES)
    ap.add_argument("--ids", default="0-11", help="vd 0-11 hoặc 0,3,5-7")
    ap.add_argument("--size", type=float, help="cạnh viền chuẩn (mm); mặc định lấy từ config.yaml tag_size")
    args = ap.parse_args()

    sizes = load_config()["tag_size"]
    families = load_families()
    for name in args.family:
        fam = families[name]
        ids = [i for i in parse_ids(args.ids) if i < len(fam.codes)]
        size_mm = args.size or 1000 * sizes.get(name, sizes["default"])
        pngs, pdf = save(make_pages(fam, ids, size_mm), f"{name}_{args.ids.replace(',', '_')}_{size_mm:g}mm")
        print(f"{name}: {len(ids)} tag, {len(pngs)} trang -> {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
