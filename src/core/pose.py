"""Bước 8 — Ước lượng vị trí và hướng của tag trong không gian (PnP).

Đầu vào : 4 góc tag trên ảnh (trái-dưới, phải-dưới, phải-trên, trái-trên — quy ước OpenCV),
          K, dist (configs/calib.yaml), kích thước thật của tag (config.yaml tag_size)
Đầu ra  : R, t (tag -> camera), X Y Z (mét, hệ camera), roll/pitch/yaw (độ), sai số chiếu lại

Hệ toạ độ:
  - Camera (OpenCV): X sang phải, Y xuống dưới, Z hướng ra phía trước (theo hướng nhìn).
  - Tag: gốc ở tâm tag, x sang phải, y xuống dưới, z đi VÀO mặt tag (cùng chiều với AprilTag).
    Tag đứng thẳng, nhìn thẳng vào camera -> R = I, roll = pitch = yaw = 0.
  - Góc Euler: R = Rz(roll) · Ry(yaw) · Rx(pitch)
      roll  : xoay quanh trục quang học (tag xoay trong mặt phẳng ảnh)
      pitch : nghiêng quanh trục ngang (cạnh trên tag ngả ra xa / lại gần)
      yaw   : nghiêng quanh trục dọc (cạnh phải tag ngả ra xa / lại gần)

Nhập nhằng tư thế (vật phẳng): IPPE trả về 2 nghiệm. Chọn nghiệm sai số chiếu lại nhỏ hơn; nếu
tỉ số sai số 2 nghiệm < AMBIGUITY_RATIO thì đánh dấu "ambiguous" (thường gặp khi tag nhỏ / xa /
gần như nhìn thẳng). Khi chạy real-time, nghiệm nhập nhằng được chọn theo nghiệm gần khung trước.

TODO:
  [x] Toạ độ 3D 4 góc tag (hệ toạ độ gắn với tag)
  [x] Giải PnP -> rvec, tvec; đổi sang R và góc Euler
  [x] Tính sai số chiếu lại
  [x] Xử lý nhập nhằng tư thế (planar ambiguity): 2 nghiệm, chọn nghiệm hợp lý
  [x] Lọc theo thời gian (trung bình trượt hàm mũ) để toạ độ bớt rung khi chạy real-time
"""

import math

import cv2
import numpy as np

AMBIGUITY_RATIO = 1.5


def tag_object_points(size):
    """Toạ độ 3D 4 góc viền chuẩn trong hệ tag, cùng thứ tự với corners."""
    s = size / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)


def tag_size(sizes, family, tag_id):
    """Kích thước (m) từ config.yaml tag_size: ưu tiên 'họ:ID', rồi 'họ', rồi 'default'."""
    return sizes.get(f"{family}:{tag_id}", sizes.get(family, sizes["default"]))


def euler_deg(R):
    """roll, pitch, yaw (độ) với R = Rz(roll) · Ry(yaw) · Rx(pitch)."""
    yaw = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    pitch = math.atan2(R[2, 1], R[2, 2])
    roll = math.atan2(R[1, 0], R[0, 0])
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def reprojection_error(obj, img, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))


def estimate_pose(corners, size, K, dist, prev_R=None):
    """Giải PnP cho 1 tag. Trả về dict hoặc None.

    prev_R: hướng ở khung trước (nếu có) -> dùng để chọn nghiệm khi nhập nhằng.
    """
    obj = tag_object_points(size)
    img = np.asarray(corners, np.float64).reshape(-1, 1, 2)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if n == 0:
        return None
    sols = sorted(((float(np.ravel(e)[0]) if e is not None else reprojection_error(obj, img, r, t, K, dist), r, t)
                   for e, r, t in zip(errs if errs is not None else [None] * n, rvecs, tvecs)), key=lambda s: s[0])
    ambiguous = len(sols) > 1 and sols[1][0] < AMBIGUITY_RATIO * max(sols[0][0], 1e-6)
    chosen = sols[0]
    if ambiguous and prev_R is not None:   # chọn nghiệm có hướng gần khung trước nhất
        chosen = min(sols, key=lambda s: np.linalg.norm(cv2.Rodrigues(s[1])[0] - prev_R))
    err, rvec, tvec = chosen
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()
    roll, pitch, yaw = euler_deg(R)
    return {
        "R": R, "t": t, "rvec": rvec.ravel(), "x": float(t[0]), "y": float(t[1]), "z": float(t[2]),
        "distance": float(np.linalg.norm(t)), "roll": roll, "pitch": pitch, "yaw": yaw,
        "reproj_err": err, "ambiguous": bool(ambiguous),
        "alt_err": sols[1][0] if len(sols) > 1 else None,
    }


class PoseFilter:
    """Làm mượt tư thế theo thời gian cho từng tag (họ, ID): trung bình trượt hàm mũ.

    alpha: trọng số khung mới (nhỏ = mượt hơn nhưng trễ hơn). Tag mất dấu > max_gap khung thì reset.
    Hướng được làm mượt trên ma trận quay rồi chiếu lại về ma trận quay hợp lệ (SVD).
    """

    def __init__(self, alpha=0.4, max_gap=10):
        self.alpha, self.max_gap = alpha, max_gap
        self.state = {}   # key -> (t, R, khung cuối)
        self.frame = 0

    def prev_R(self, key):
        s = self.state.get(key)
        return s[1] if s and self.frame - s[2] <= self.max_gap else None

    def update(self, key, pose):
        s = self.state.get(key)
        if s is None or self.frame - s[2] > self.max_gap:
            t, R = pose["t"], pose["R"]
        else:
            a = self.alpha
            t = a * pose["t"] + (1 - a) * s[0]
            U, _, Vt = np.linalg.svd(a * pose["R"] + (1 - a) * s[1])
            R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        self.state[key] = (t, R, self.frame)
        roll, pitch, yaw = euler_deg(R)
        return dict(pose, t=t, R=R, x=float(t[0]), y=float(t[1]), z=float(t[2]),
                    distance=float(np.linalg.norm(t)), roll=roll, pitch=pitch, yaw=yaw)

    def next_frame(self):
        self.frame += 1
