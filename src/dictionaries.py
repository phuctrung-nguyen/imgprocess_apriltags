"""Bước 3 — Bảng mã các họ AprilTag và so khớp Hamming.

Các họ hỗ trợ: tag16h5, tag25h9, tag36h10, tag36h11 (bảng mã lấy từ cv2.aruco).

TODO:
  [ ] Với mỗi họ: nạp danh sách mã, chuyển mỗi mã thành ma trận bit n x n
  [ ] Hàm đếm số bit khác nhau (khoảng cách Hamming) giữa 2 mã
  [ ] Hàm so khớp: nhận ma trận bit đọc được -> thử 4 góc xoay -> (họ, ID, số bit sai, góc xoay)
  [ ] Giới hạn số bit sai cho phép theo từng họ
  [ ] Hàm sinh ảnh tag từ ID (make_tags.py dùng lại)
"""
