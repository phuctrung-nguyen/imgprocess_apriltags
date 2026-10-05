# Nhận dạng AprilTag và xác định tư thế trong không gian

An image processing project focused on recognizing the families, orientations, and spatial positions of AprilTags.

Bài tập lớn môn Xử lý ảnh: phát hiện AprilTag (tự nhận dạng họ tag và ID), xác định toạ độ và hướng của tag so với camera.

## Cấu trúc

```
imgprocess/
├── configs/
│   ├── config.yaml          # camera, bàn cờ, kích thước tag, ID dùng
│   └── calib.yaml           # kết quả hiệu chuẩn: K, dist, RMS
├── assets/
│   ├── codebooks/           # bảng mã 6 họ AprilTag (.npz) + giấy phép
│   └── printables/          # trang tag A4 sinh ra để in
├── src/
│   ├── core/                # dùng chung
│   │   ├── camera.py        #   Bước 1: mở camera D435i / webcam, đọc config
│   │   ├── dictionaries.py  #   Bước 3: bảng mã, so khớp Hamming
│   │   └── pose.py          #   Bước 8: PnP, nhập nhằng tư thế, lọc
│   ├── calibration/         # Bước 2: hiệu chuẩn camera
│   │   ├── calibrate.py
│   │   └── calib_guide.py
│   ├── dataset/             # Bước 3–6: tạo dữ liệu
│   │   ├── make_tags.py     #   sinh tag để in
│   │   ├── capture_tags.py  #   chụp ảnh thật + tự gán nhãn
│   │   └── synth.py         #   sinh dữ liệu tổng hợp
│   ├── detection/           # các bộ phát hiện
│   │   ├── detector.py      #   Bước 10: xử lý ảnh cổ điển (khối 1–6)
│   │   ├── official_detector.py  # thư viện AprilTag chính thức (gán nhãn, mốc so sánh)
│   │   └── pipeline.py      #   YOLO-pose + đọc ID
│   ├── training/            # Bước 7: train model
│   │   ├── train.py         #   YOLO-pose
│   │   └── id_cnn.py        #   CNN đọc ID
│   ├── evaluation/
│   │   └── evaluate.py      # Bước 11: so sánh các phương pháp trên ảnh thật
│   └── app.py               # Bước 9: chạy real-time
├── data/                    # (không đưa lên git)
│   ├── raw/                 #   ảnh thật: tags/, hard/, backgrounds/
│   ├── calib/               #   ảnh bàn cờ: images/, rejected/
│   ├── external/            #   COCO val2017 (nền cho dữ liệu tổng hợp)
│   └── generated/           #   synth/, synth_family/, id_crops/
├── weights/                 # trọng số pretrained (yolo11n-pose.pt, ...)
├── runs/                    # kết quả train (best.pt, đường cong, ma trận nhầm lẫn)
├── experiments/             # bảng số liệu đánh giá, ảnh chụp từ app
└── requirements.txt
```

## Chạy

Luôn chạy từ thư mục gốc dự án, dạng `python3 -m src.<thư mục>.<file>`:

```bash
pip install -r requirements.txt
python3 -m src.core.camera                 # Bước 1: thử camera
python3 -m src.calibration.calibrate       # Bước 2: hiệu chuẩn
python3 -m src.dataset.make_tags           # sinh tag để in
python3 -m src.dataset.capture_tags        # chụp ảnh thật có nhãn
python3 -m src.dataset.synth --preview     # xem trước dữ liệu tổng hợp
python3 -m src.training.train              # train YOLO-pose
python3 -m src.evaluation.evaluate         # đánh giá
python3 -m src.app                         # chạy real-time
```
