"""Bộ phát hiện AprilTag chính thức (pupil-apriltags) — dùng để GÁN NHÃN ảnh thật và làm mốc so sánh.

Chỉ nạp các ID dự án dùng (config.yaml tag_ids, 0-39), không nạp cả họ hàng chục nghìn mã:
mỗi họ được cắt còn N mã đầu (ncodes = N) trước khi đưa vào detector -> bảng tra nhỏ, ít nhận nhầm.

Lớp Python của pupil-apriltags chỉ nhận MỘT họ mỗi Detector (if/elif) nên ở đây gọi thẳng thư viện C
để đưa cả 6 họ vào MỘT detector.

Thư viện C còn lỗi bộ nhớ khi Python dọn dẹp lúc thoát (huỷ họ trước khi huỷ detector)
-> lúc thoát gọi os._exit(0) để bỏ qua bước đó (mọi file đã được ghi trước khi thoát).

Toạ độ góc theo quy ước OpenCV (tâm pixel ở số nguyên), đã trừ 0.5 so với pupil-apriltags.
Thứ tự 4 góc trả về (corners): góc trái-dưới, phải-dưới, phải-trên, trái-trên của tag khi tag
đứng thẳng (ngược chiều kim đồng hồ trên ảnh), nằm trên viền chuẩn (cổ điển: cạnh ngoài khung đen,
đảo viền: cạnh trong khung đen). Đây cũng là thứ tự nhãn 4 keypoint cho model.
"""

import atexit
import ctypes
import os
import sys

import numpy as np
from pupil_apriltags import Detector
from pupil_apriltags.bindings import _ApriltagFamily

from src.core.camera import load_config
from src.core.dictionaries import FAMILY_NAMES, MAX_ERRORS, load_families

BASE_FAMILY = "tag36h11"   # họ dùng để tạo Detector ban đầu (pupil bắt buộc có 1 họ)
# Độ tin cậy giải mã tối thiểu. Ảnh thật (2026-10-03): tag thật 41-66, nhận nhầm trên màn hình 1.1.
MIN_MARGIN = 20.0


def parse_ids(text):
    """'0-5,8,10-11' -> [0, 1, 2, 3, 4, 5, 8, 10, 11]"""
    ids = []
    for part in str(text).split(","):
        a, _, b = part.partition("-")
        ids += list(range(int(a), int(b or a) + 1))
    return ids


def allowed_ids(cfg=None):
    """{họ: set ID dùng} theo config.yaml tag_ids, cắt theo số mã thật của từng họ."""
    cfg = cfg or load_config()
    ids = parse_ids(cfg.get("tag_ids", "0-39"))
    return {name: {i for i in ids if i < len(fam.codes)} for name, fam in load_families().items()}


def _hard_exit():
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _multi_family_detector(families, n_ids, nthreads, quad_decimate):
    """Detector của pupil-apriltags chứa nhiều họ, mỗi họ chỉ n_ids[họ] mã đầu tiên."""
    det = Detector(families=BASE_FAMILY, nthreads=nthreads, quad_decimate=quad_decimate)
    lib, td = det.libc, det.tag_detector_ptr
    lib.apriltag_detector_clear_families(td)   # bỏ họ gốc, thêm lại theo đúng danh sách
    for name in families:
        if name in det.tag_families:
            fam = det.tag_families[name]
        else:
            create = getattr(lib, f"{name}_create")
            create.restype = ctypes.POINTER(_ApriltagFamily)
            fam = create()
            det.tag_families[name] = fam       # để __del__ của pupil huỷ đúng họ
        fam.contents.ncodes = min(fam.contents.ncodes, n_ids[name])   # chỉ giữ ID 0..n-1
        lib.apriltag_detector_add_family_bits(td, fam, MAX_ERRORS[name])
    return det


class OfficialDetector:
    def __init__(self, families=FAMILY_NAMES, nthreads=4, quad_decimate=1.0, cfg=None):
        self.allowed = allowed_ids(cfg)
        n_ids = {name: max(ids) + 1 for name, ids in self.allowed.items()}
        self.det = _multi_family_detector(list(families), n_ids, nthreads, quad_decimate)
        atexit.register(_hard_exit)   # đăng ký sớm -> chạy SAU cùng trong các hàm atexit

    def detect(self, gray, quad_decimate=None, keep_unknown=False):
        """Trả list dict: family, id, corners (4x2), center, hamming, margin, known (ID trong danh sách).

        quad_decimate: tìm tứ giác trên ảnh thu nhỏ (2.0 = nhanh, để xem trực tiếp);
                       None = giữ giá trị lúc tạo. Giải mã bit luôn dùng ảnh đầy đủ.
        """
        if quad_decimate is not None:
            self.det.tag_detector_ptr.contents.quad_decimate = float(quad_decimate)
        out = []
        for d in self.det.detect(np.ascontiguousarray(gray)):
            name = d.tag_family.decode() if isinstance(d.tag_family, bytes) else d.tag_family
            if name not in MAX_ERRORS or d.hamming > MAX_ERRORS[name] or d.decision_margin < MIN_MARGIN:
                continue
            known = d.tag_id in self.allowed.get(name, ())
            if known or keep_unknown:
                out.append({
                    "family": name, "id": int(d.tag_id),
                    # AprilTag đặt tâm pixel ở +0.5, OpenCV (K, PnP, nhãn tổng hợp) ở số nguyên
                    # -> trừ 0.5 cho cùng quy ước (đo trên ảnh tổng hợp: lệch đúng +0.50, +0.52 px)
                    "corners": np.asarray(d.corners, np.float64) - 0.5,
                    "center": np.asarray(d.center, np.float64) - 0.5,
                    "hamming": int(d.hamming), "margin": float(d.decision_margin), "known": known,
                })
        return _dedupe(out)


def _dedupe(tags):
    """Hai họ cùng cấu trúc lõi có thể cùng giải mã một tag (vd lõi Circle49h12#0 = Circle21h7#16).
    Cùng vị trí (4 góc lệch < 3 px) -> giữ họ có h lớn hơn (khó trùng ngẫu nhiên hơn), rồi ít bit sai hơn."""
    fams = load_families()
    tags = sorted(tags, key=lambda t: (-fams[t["family"]].h, t["hamming"]))
    kept = []
    for t in tags:
        if all(np.abs(t["corners"] - k["corners"]).max() >= 3 for k in kept):
            kept.append(t)
    return kept
