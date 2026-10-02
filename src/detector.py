"""Bước 4 — Bộ phát hiện AprilTag tự cài đặt.

Khối 1. Tiền xử lý        : ảnh xám, lọc nhiễu
Khối 2. Nhị phân hoá      : ngưỡng thích nghi
Khối 3. Contour           : tìm biên các vùng tối
Khối 4. Lọc tứ giác       : xấp xỉ đa giác, giữ tứ giác lồi hợp lệ, tinh chỉnh góc
Khối 5. Homography + lưới : nắn thẳng tag, lấy mẫu cường độ từng ô
Khối 6. Nhận họ + giải mã : xác định kích thước lưới -> họ tag, so khớp mã -> ID, hướng

TODO:
  [ ] Viết và kiểm tra từng khối riêng, lưu ảnh đầu ra mỗi khối (dùng cho báo cáo)
  [ ] Định nghĩa cấu trúc kết quả: họ, ID, 4 góc (theo thứ tự của tag), số bit sai
"""
