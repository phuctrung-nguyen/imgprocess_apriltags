"""Bước 3 — Bảng mã các họ AprilTag và so khớp Hamming.

Các họ hỗ trợ (đúng các họ đã in, xem config.yaml):
  cổ điển    : tag36h11
  AprilTag 3 : tagCircle21h7, tagCircle49h12, tagCustom48h12, tagStandard41h12, tagStandard52h13

Bảng mã lấy từ mã nguồn gốc AprilRobotics/apriltag (BSD 2-Clause, xem assets/codebooks/LICENSE_apriltag.md),
đã chuyển sẵn vào assets/codebooks/apriltag_families.npz. Tạo lại file đó:
    python3 -m src.core.dictionaries --build

Quy ước lưới (giống apriltag_to_image trong thư viện gốc):
  - Tag là lưới total_width x total_width ô, grid[y, x], True = trắng.
  - "Viền chuẩn" là hình vuông width_at_border ô ở giữa, bắt đầu từ ô border_start.
    Cổ điển  : cạnh ngoài của khung đen  (ô border_start là khung đen).
    Đảo viền : cạnh trong của khung đen  (ô border_start là vòng trắng, khung đen ở ngay ngoài).
  - Bit i (i = 0 là bit cao nhất của mã) nằm ở ô (border_start + bit_y[i], border_start + bit_x[i]).

TODO:
  [x] Với mỗi họ: nạp danh sách mã, chuyển mỗi mã thành ma trận bit n x n
  [x] Hàm đếm số bit khác nhau (khoảng cách Hamming) giữa 2 mã
  [x] Hàm so khớp: nhận ma trận bit đọc được -> thử 4 góc xoay -> (họ, ID, số bit sai, góc xoay)
  [x] Giới hạn số bit sai cho phép theo từng họ
  [x] Hàm sinh ảnh tag từ ID (make_tags.py dùng lại)
"""

import argparse
import re
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from src.core.camera import ROOT

DATA_DIR = ROOT / "assets" / "codebooks"
DATA_FILE = DATA_DIR / "apriltag_families.npz"
SOURCE_URL = "https://raw.githubusercontent.com/AprilRobotics/apriltag/master/{}"

FAMILY_NAMES = [
    "tag36h11",
    "tagCircle21h7", "tagCircle49h12", "tagCustom48h12", "tagStandard41h12", "tagStandard52h13",
]

# Số bit sai tối đa được sửa khi giải mã. Phải < h/2 để không nhầm giữa 2 mã.
# Circle21h7 có h nhỏ (7) dễ "giải mã nhầm" một vùng bất kỳ thành tag -> cho phép ít bit sai hơn.
MAX_ERRORS = {
    "tag36h11": 2,
    "tagCircle21h7": 1, "tagCircle49h12": 2, "tagCustom48h12": 2,
    "tagStandard41h12": 2, "tagStandard52h13": 2,
}


class Match(NamedTuple):
    family: str
    id: int
    hamming: int      # số bit sai
    rotation: int     # số lần xoay grid 90° ngược chiều kim đồng hồ (np.rot90) để về đúng chiều
    margin: int       # khoảng cách Hamming tới mã gần thứ hai trừ đi hamming (càng lớn càng chắc chắn)


@dataclass(frozen=True)
class TagFamily:
    name: str
    nbits: int
    h: int                   # khoảng cách Hamming nhỏ nhất giữa 2 mã bất kỳ (kể cả xoay)
    width_at_border: int
    total_width: int
    reversed_border: bool
    bit_x: np.ndarray
    bit_y: np.ndarray
    codes: np.ndarray        # uint64, codes[id]

    @property
    def border_start(self):
        return (self.total_width - self.width_at_border) // 2

    @property
    def max_errors(self):
        return MAX_ERRORS.get(self.name, min(2, (self.h - 1) // 2))

    @property
    def geometry(self):
        """Các họ cùng geometry thì lấy mẫu giống nhau -> detector chỉ cần lấy mẫu 1 lần cho cả nhóm."""
        return self.width_at_border, self.total_width, self.reversed_border

    # --- mã <-> lưới bit --------------------------------------------------------
    @property
    def bit_cells(self):
        """(ys, xs): ô của từng bit trong lưới total_width, theo thứ tự bit 0..nbits-1."""
        b = self.border_start
        return self.bit_y + b, self.bit_x + b

    def code_to_bits(self, code):
        shifts = np.arange(self.nbits - 1, -1, -1, dtype=np.uint64)
        return ((np.uint64(code) >> shifts) & np.uint64(1)).astype(bool)

    def bits_to_code(self, bits):
        code = 0
        for b in bits:
            code = (code << 1) | int(b)
        return code

    def read_code(self, grid):
        ys, xs = self.bit_cells
        return self.bits_to_code(grid[ys, xs])

    def layout(self):
        """Lưới total_width x total_width: 0 = ô đen cố định, 1 = ô trắng cố định, 2 = ô bit, 3 = không dùng."""
        n, b, w = self.total_width, self.border_start, self.width_at_border
        lay = np.full((n, n), 3, np.uint8)

        def ring(i0, size, value):
            lay[i0, i0:i0 + size] = value
            lay[i0 + size - 1, i0:i0 + size] = value
            lay[i0:i0 + size, i0] = value
            lay[i0:i0 + size, i0 + size - 1] = value

        if self.reversed_border:
            ring(b - 1, w + 2, 0)   # khung đen ngay ngoài viền chuẩn
            ring(b, w, 1)           # vòng trắng ngay trong viền chuẩn
        else:
            ring(0, n, 1)           # viền trắng ngoài cùng
            ring(b, w, 0)           # khung đen
        ys, xs = self.bit_cells
        lay[ys, xs] = 2
        return lay

    def to_grid(self, tag_id):
        """Lưới bool của tag (True = trắng). Ô không dùng coi là trắng (giấy)."""
        lay = self.layout()
        grid = lay != 0
        ys, xs = self.bit_cells
        grid[ys, xs] = self.code_to_bits(self.codes[tag_id])
        return grid

    def render(self, tag_id, cell_px=1):
        """Ảnh tag uint8 (0 đen / 255 trắng), mỗi ô cell_px x cell_px (nội suy nearest)."""
        img = self.to_grid(tag_id).astype(np.uint8) * 255
        return np.kron(img, np.ones((cell_px, cell_px), np.uint8)) if cell_px > 1 else img

    # --- so khớp ----------------------------------------------------------------
    def match(self, grid):
        """Thử 4 góc xoay, trả Match tốt nhất (có thể vượt max_errors — người gọi tự lọc)."""
        best = None
        for rot in range(4):
            code = np.uint64(self.read_code(np.rot90(grid, rot)))
            dist = hamming(self.codes, code)
            i = int(np.argmin(dist))
            d = int(dist[i])
            if best is None or d < best.hamming:
                second = int(np.partition(dist, 1)[1]) if len(dist) > 1 else self.nbits
                best = Match(self.name, i, d, rot, second - d)
        return best


def hamming(a, b):
    """Số bit khác nhau giữa 2 mã (hoặc mảng mã) uint64."""
    return np.bitwise_count(np.bitwise_xor(a, b))


@lru_cache(maxsize=None)
def load_families(names=None):
    """dict tên -> TagFamily, đọc từ assets/codebooks/apriltag_families.npz."""
    if not DATA_FILE.exists():
        raise SystemExit(f"Chưa có {DATA_FILE.relative_to(ROOT)} -> chạy: python3 -m src.core.dictionaries --build")
    data = np.load(DATA_FILE)
    out = {}
    for name in names or FAMILY_NAMES:
        nbits, h, wab, tw, rev = (int(v) for v in data[f"{name}/meta"])
        out[name] = TagFamily(name, nbits, h, wab, tw, bool(rev),
                              data[f"{name}/bit_x"], data[f"{name}/bit_y"], data[f"{name}/codes"])
    return out


def groups_by_geometry(families):
    """{(width_at_border, total_width, reversed): [TagFamily, ...]}"""
    groups = {}
    for fam in families.values():
        groups.setdefault(fam.geometry, []).append(fam)
    return groups


def match_any(grid, families):
    """Nhận dạng họ + ID từ lưới bit đã lấy mẫu.

    families: danh sách TagFamily CÙNG geometry với grid (cùng total_width, cùng kiểu viền).
    Họ được chọn là họ có ít bit sai nhất (trong giới hạn max_errors); hoà thì chọn họ có h lớn hơn
    vì khả năng khớp nhầm ngẫu nhiên thấp hơn. Trả về Match hoặc None.
    """
    found = [m for m in (fam.match(grid) for fam in families) if m.hamming <= MAX_ERRORS[m.family]]
    if not found:
        return None
    h_of = {fam.name: fam.h for fam in families}
    return min(found, key=lambda m: (m.hamming, -h_of[m.family]))


# --- tạo file dữ liệu từ mã nguồn C ---------------------------------------------
def parse_c_source(text):
    def field(key):
        return re.search(rf"tf->{key}\s*=\s*([^;]+);", text).group(1).strip()

    name = field("name").split('"')[1]
    nbits, h = int(field("nbits")), int(field("h"))
    codes = [int(c, 16) for c in re.findall(r"0x([0-9a-fA-F]+)UL", text)]
    assert len(codes) == int(field("ncodes")), name
    bit_x = np.zeros(nbits, np.int32)
    bit_y = np.zeros(nbits, np.int32)
    for axis, arr in (("x", bit_x), ("y", bit_y)):
        for i, v in re.findall(rf"tf->bit_{axis}\[(\d+)\]\s*=\s*(-?\d+);", text):
            arr[int(i)] = int(v)
    meta = np.array([nbits, h, int(field("width_at_border")), int(field("total_width")),
                     field("reversed_border") == "true"], np.int64)
    return name, meta, bit_x, bit_y, np.array(codes, np.uint64)


def build():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name in FAMILY_NAMES:
        url = SOURCE_URL.format(f"{name}.c")
        print("tải", url)
        text = urllib.request.urlopen(url, timeout=60).read().decode()
        parsed, meta, bit_x, bit_y, codes = parse_c_source(text)
        assert parsed == name
        arrays.update({f"{name}/meta": meta, f"{name}/bit_x": bit_x, f"{name}/bit_y": bit_y, f"{name}/codes": codes})
        print(f"  {name}: {len(codes)} mã, {meta[0]} bit, h={meta[1]}, viền {meta[2]}/{meta[3]} ô"
              + (", đảo viền" if meta[4] else ""))
    license_text = urllib.request.urlopen(SOURCE_URL.format("LICENSE.md"), timeout=60).read().decode()
    (DATA_DIR / "LICENSE_apriltag.md").write_text(
        "Bảng mã trong apriltag_families.npz trích từ https://github.com/AprilRobotics/apriltag\n\n" + license_text,
        encoding="utf-8")
    np.savez_compressed(DATA_FILE, **arrays)
    print("Đã lưu", DATA_FILE.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser(description="Bảng mã AprilTag")
    ap.add_argument("--build", action="store_true", help="tải mã nguồn AprilRobotics và tạo lại file .npz")
    args = ap.parse_args()
    if args.build:
        build()
        load_families.cache_clear()
    for fam in load_families().values():
        print(f"{fam.name:17s} {len(fam.codes):6d} mã  {fam.nbits:2d} bit  h={fam.h:2d}  "
              f"lưới {fam.total_width}x{fam.total_width}  viền chuẩn {fam.width_at_border} ô  "
              f"{'đảo viền' if fam.reversed_border else 'cổ điển '}  sửa tối đa {fam.max_errors} bit")


if __name__ == "__main__":
    main()
