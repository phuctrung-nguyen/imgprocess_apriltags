"""Bước 5 — Ước lượng vị trí và hướng của tag trong không gian.

Đầu vào : 4 góc tag trên ảnh, K, dist, kích thước thật của tag (config.yaml)
Đầu ra  : R, t (tag -> camera), toạ độ X Y Z, góc roll/pitch/yaw, sai số chiếu lại

TODO:
  [ ] Toạ độ 3D 4 góc tag (hệ toạ độ gắn với tag)
  [ ] Giải PnP -> rvec, tvec; đổi sang R và góc Euler
  [ ] Tính sai số chiếu lại
  [ ] Xử lý nhập nhằng tư thế (planar ambiguity): 2 nghiệm, chọn nghiệm hợp lý
  [ ] Lọc theo thời gian (vd trung bình trượt) để toạ độ bớt rung khi chạy real-time
"""
