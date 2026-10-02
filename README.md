# Nhận dạng AprilTag và xác định tư thế trong không gian

An image processing project focused on recognizing the families, orientations, and spatial positions of AprilTags.

Bài tập lớn môn Xử lý ảnh: phát hiện AprilTag (tự nhận dạng họ tag và ID), xác định toạ độ và hướng của tag so với camera.

## Cấu trúc

```
calib/        ảnh bàn cờ, calib.yaml (K, dist)
tags/         ảnh tag để in
data/         ảnh / video chụp từ camera thật
src/
  camera.py       Bước 1: mở camera, đo FPS, chụp ảnh
  calibrate.py    Bước 2: hiệu chuẩn camera
  dictionaries.py Bước 3: bảng mã, so khớp Hamming
  make_tags.py    Bước 3: sinh tag để in
  detector.py     Bước 4: pipeline phát hiện (khối 1–6)
  pose.py         Bước 5: PnP, nhập nhằng tư thế, lọc
  app.py          Bước 6: chạy real-time
experiments/  đánh giá, train model (Bước 7)
report/       báo cáo
config.yaml   cấu hình camera, kích thước tag
```

## Chạy

Luôn chạy từ thư mục gốc dự án:

```bash
pip install -r requirements.txt
python3 -m src.camera
```
