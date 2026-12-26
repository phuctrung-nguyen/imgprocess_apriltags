# Dàn ý báo cáo — Nhận dạng AprilTag và xác định tư thế trong không gian

> Dàn ý + số liệu thật đã đo trong dự án. Bạn viết lại thành văn của mình.
> `[TODO]` = phần chưa có kết quả (giai đoạn 2, PnP, real-time, đánh giá cuối).
> Cập nhật lần cuối: 2026-10-03.

---

## Chương 1. Giới thiệu

**1.1 Đặt vấn đề** — fiducial marker (AprilTag) dùng trong robot, AR, định vị; cần biết *tag nào* và *ở đâu, hướng nào* so với camera.

**1.2 Yêu cầu đề bài** (3 yêu cầu → ánh xạ sang hệ thống):

| Yêu cầu | Trong dự án |
|---|---|
| Nhận dạng đối tượng | Họ tag + ID (6 họ, ID 0–39) |
| Phát hiện vị trí trên ảnh | Khung bao + 4 góc tag |
| Toạ độ, hướng trong không gian | X, Y, Z và roll/pitch/yaw so với camera (PnP) |

**1.3 Phạm vi**
- 6 họ: `tag36h11` (cổ điển) và 5 họ AprilTag 3: `tagCircle21h7`, `tagCircle49h12`, `tagCustom48h12`, `tagStandard41h12`, `tagStandard52h13`. (Ban đầu có `tag16h5`, `tag25h9` — đã bỏ khỏi phạm vi.)
- ID 0–39 mỗi họ (họ ít mã hơn lấy hết: Circle21h7 chỉ có 38 mã) → 238 lớp.
- Camera Intel RealSense D435i, luồng màu 1280×720.

**1.4 Đóng góp chính** (gợi ý viết):
- Hệ 2 giai đoạn: CNN (YOLO11-pose) tìm tag + họ; xử lý ảnh tinh chỉnh góc dưới pixel; đọc ID bằng bảng mã Hamming *và* bằng CNN → so sánh.
- Dữ liệu train tổng hợp có nhãn tự động (domain randomization), không gán nhãn tay.
- Công cụ chụp có hướng dẫn cho hiệu chuẩn và cho thu dữ liệu thật.

---

## Chương 2. Cơ sở lý thuyết

**2.1 Mô hình camera pinhole** — ma trận nội K (fx, fy, cx, cy), méo ống kính Brown–Conrady (k1, k2, p1, p2, k3).

**2.2 Hiệu chuẩn camera (Zhang, 2000)** — bàn cờ phẳng, homography mỗi ảnh → K, dist; sai số chiếu lại RMS.

**2.3 AprilTag**
- Cấu trúc: lưới bit trong khung đen; mã chọn sao cho khoảng cách Hamming nhỏ nhất `h` lớn (kể cả xoay 90°) → sửa được ⌊(h−1)/2⌋ bit.
- Họ cổ điển (36h11) vs họ AprilTag 3 "đảo viền" (reversed border): có bit nằm **ngoài** khung đen; cạnh chuẩn là cạnh **trong** khung đen (Krogius et al., 2019).
- Bảng tóm tắt 6 họ: xem 4.3.

**2.4 Homography** — ánh xạ mặt phẳng tag ↔ ảnh, dùng để nắn thẳng tag và lấy mẫu bit.

**2.5 Bài toán PnP** — từ 4 điểm 2D–3D + K → R, t; IPPE cho mục tiêu phẳng hình vuông (Collins & Bartoli, 2014); nhập nhằng tư thế (2 nghiệm) với vật phẳng.

**2.6 CNN phát hiện đối tượng & keypoint — YOLO11-pose**
- Backbone (C3k2, SPPF, C2PSA) → Neck (FPN + PAN) → Head anchor-free: lớp, khung bao, keypoint.
- Bản nano: ~2.9 triệu tham số.

**2.7 Dữ liệu tổng hợp & domain randomization** (Tobin et al., 2017) — nền và điều kiện ngẫu nhiên để model không phụ thuộc khung cảnh.

---

## Chương 3. Thiết kế hệ thống

**3.1 Sơ đồ tổng thể** (vẽ hình):
```
Camera D435i → Ảnh 1280x720
  → [Giai đoạn 1] YOLO11n-pose (6 lớp = 6 họ) → khung + 4 góc thô
  → Tinh chỉnh 4 góc dưới pixel (khớp cạnh viền đen)
  → Nắn thẳng tag (homography)
  → [Giai đoạn 2] Đọc ID: (a) bảng mã Hamming  |  (b) CNN phân loại
  → PnP (K, kích thước tag) → X, Y, Z, roll, pitch, yaw
```

**3.2 Vì sao 2 giai đoạn** — dẫn chứng bằng thí nghiệm 1 model 238 lớp (4.6): tìm tag & nhận họ được, nhưng không đọc nổi ID, góc thiếu chính xác.

**3.3 Cấu hình mặc định (đã chốt): YOLO11n-pose + bảng mã Hamming.**
- Lý do: trên ảnh thật Hamming đúng 100% (CNN 95%), 0 nhận nhầm, và có cơ sở lý thuyết rõ (khoảng cách Hamming của bảng mã bảo đảm sửa được ⌊(h−1)/2⌋ bit, từ chối mã không hợp lệ).
- CNN đọc ID giữ làm **phương án so sánh** (nhanh hơn: 47 vs 73 ms/ảnh); chọn bằng `--reader cnn` hoặc phím `r` trong app.
- Vai trò hai CNN: YOLO = phát hiện (tag ở đâu, họ nào) — bắt buộc; CNN đọc ID = thay thế bảng mã — thí nghiệm.

**3.4 Cấu trúc mã nguồn** (`src/`, chạy bằng `python3 -m src.<thư mục>.<file>`):

| Thư mục | File | Vai trò |
|---|---|---|
| `core/` | `camera.py`, `dictionaries.py`, `pose.py` | camera D435i; bảng mã 6 họ + so khớp Hamming; PnP |
| `calibration/` | `calibrate.py`, `calib_guide.py` | hiệu chuẩn Zhang, chụp có hướng dẫn |
| `dataset/` | `make_tags.py`, `capture_tags.py`, `synth.py` | sinh tag in; chụp ảnh thật + tự gán nhãn; dữ liệu tổng hợp |
| `detection/` | `official_detector.py`, `pipeline.py`, `detector.py` | thư viện chính thức (gán nhãn, mốc); hệ 2 giai đoạn |
| `training/` | `train.py`, `id_cnn.py` | train YOLO11-pose; CNN đọc ID |
| `evaluation/` | `evaluate.py` | so sánh 4 phương pháp |
| — | `app.py` | chạy real-time |

---

## Chương 4. Thực nghiệm

### 4.1 Camera
- D435i chạy USB 2.1 → màu 1280×720 tối đa **15 fps** (USB 3 mới có 30 fps). Code tự hạ fps khi cấu hình không được hỗ trợ.
- Thông số nội nhà máy (luồng màu): fx = 910.90, fy = 910.87, cx = 635.33, cy = 368.32; **dist = 0** (nhà máy báo không méo).

### 4.2 Hiệu chuẩn camera
- Bàn cờ 9×6 ô (8×5 góc trong), ô **20 mm**.
- **Chụp có hướng dẫn**: 16 tư thế bắt buộc (giữa, gần, xa, 4 góc, 4 mép ảnh, nghiêng 4 hướng >25°, xoay chéo 45°); tự chụp khi bàn cờ đứng yên. → *Hình: giao diện chụp hướng dẫn.*
- Kết quả:

| | 29 ảnh (ban đầu) | 24 ảnh (sau lọc) |
|---|---|---|
| RMS chiếu lại | 0.542 px | **0.372 px** |
| fx / fy | 900.44 / 902.41 | 910.85 / 913.30 |
| cx / cy | 644.02 / 361.47 | 641.34 / 364.01 |
| dist (k1 k2 p1 p2 k3) | 0.205, −0.664, −0.0003, 0.0031, 0.638 | 0.215, −0.694, 0.0008, 0.0023, 0.689 |

- Lọc ảnh xấu lặp: bỏ ảnh có sai số > 2× trung vị → bỏ 5 ảnh, vẫn đủ 16/16 tư thế. **4/5 ảnh bị bỏ cùng tư thế "cạnh phải xa hơn, nghiêng >25°"** → giả thuyết: bàn cờ cong / loá khi nghiêng hướng đó.
- Độ bất định: fx ≈ ±3 px (±0.35%) → sai số Z tương ứng ~1.7 mm ở 50 cm.
- **Kiểm tra chéo** (calib trên 1/2 số ảnh, đo trên 1/2 còn lại, 10 lần chia, 29 ảnh):

| Mô hình | Sai số trên ảnh chưa thấy |
|---|---|
| Tự hiệu chuẩn, 5 hệ số | **0.550 ± 0.080 px** |
| k3 = 0 | 0.616 ± 0.079 px |
| k3 = 0, p1 = p2 = 0 | 0.608 ± 0.076 px |
| Chỉ k1 | 0.710 ± 0.088 px |
| K nhà máy, dist = 0 | 0.715 ± 0.059 px |

  → Tự hiệu chuẩn tốt hơn K nhà máy ~25%; ống kính màu D435i **có méo thật** dù nhà máy báo 0.

### 4.3 Bảng mã và tag

| Họ | Số mã | Bit | h | Lưới | Viền chuẩn | Kiểu | Sửa tối đa | In: cạnh chuẩn / ô bit |
|---|---|---|---|---|---|---|---|---|
| tag36h11 | 587 | 36 | 11 | 10×10 | 8 ô | cổ điển | 2 bit | 40 mm / 5.0 mm |
| tagCircle21h7 | 38 | 21 | 7 | 9×9 | 5 ô | đảo viền | 1 bit | 20 mm / 4.0 mm |
| tagCircle49h12 | 65535 | 49 | 12 | 11×11 | 5 ô | đảo viền | 2 bit | 20 mm / 4.0 mm |
| tagCustom48h12 | 42211 | 48 | 12 | 10×10 | 6 ô | đảo viền | 2 bit | 20 mm / 3.34 mm |
| tagStandard41h12 | 2115 | 41 | 12 | 9×9 | 5 ô | đảo viền | 2 bit | 20 mm / 4.0 mm |
| tagStandard52h13 | 48714 | 52 | 13 | 10×10 | 6 ô | đảo viền | 2 bit | 20 mm / 3.34 mm |

- Bảng mã lấy từ mã nguồn gốc AprilRobotics (BSD-2). Kiểm chứng: **khớp 100%** với tag trong PDF đã in; giải mã ngược mọi ID × 4 góc xoay: **0 lỗi**, kể cả các cặp họ cùng kích thước lưới.
- Phát hiện: `cv2.aruco` lưu AprilTag **xoay 180°** so với bản gốc (30/30 tag16h5, 587/587 tag36h11 khớp sau khi xoay 180°).
- Không nhận họ được chỉ bằng kích thước lưới (vd 41h12 và Circle21h7 đều 9×9) → phải thử mọi họ cùng cấu trúc, chọn ít bit sai nhất.

### 4.4 Dữ liệu thật & tự gán nhãn
- Gán nhãn bằng thư viện AprilTag chính thức (pupil-apriltags). Các vấn đề tìm ra & cách xử lý (đáng viết):
  - Lớp Python chỉ nhận **1 họ / detector** → gọi thẳng thư viện C, 1 detector cho 6 họ.
  - Nạp cả họ (hàng chục nghìn mã) → bảng sửa lỗi chiếm **29 GB RAM** (bị hệ điều hành tắt). Chỉ nạp ID 0–39 → **136 MB**.
  - Toạ độ góc lệch **+0.5 px** so với quy ước OpenCV → đã hiệu chỉnh.
  - Lõi `Circle49h12#0` giải mã thành `Circle21h7#16` (cùng viền chuẩn 5 ô) → giữ họ có h lớn hơn.
  - Ngưỡng độ tin cậy giải mã 20: tag thật 41–66, nhận nhầm trên màn hình 1.1.
- Bộ ảnh thật: **13 ảnh, 60 tag**, mỗi họ 10 lần, 3–4 ID/họ; 26 tag gần (<50 cm), 34 xa (≥50 cm). **30 ảnh nền** không có tag.
- Ảnh bị loại: tag bị cắt ở mép không có nhãn; ảnh nền lẫn tag thật. Ảnh có màn hình hiện tag thu nhỏ: giữ lại, đánh dấu vùng "bỏ qua" khi chấm.

### 4.5 Dữ liệu tổng hợp
- Nền: 40% ảnh nền D435i, 40% COCO val2017 (5000 ảnh), 20% hoa văn tự sinh.
- Tag đặt trong không gian 3D rồi chiếu bằng K đã hiệu chuẩn, kích thước thật: khoảng cách 0.2–1.4 m, xoay 0–360°, nghiêng tới 70°; dán trên giấy / bìa các-tông.
- 0–3 tag **giả** (lưới bit ngẫu nhiên, không nhãn) mỗi ảnh; bóng đổ, chói, nhoè, nhiễu, gradient sáng, che khuất ≤20%.
- Quy mô: **20.000 ảnh train + 1.000 val, 111.223 tag**, 238 lớp, mỗi lớp 385–529 mẫu.
- Kiểm chứng nhãn bằng thư viện chính thức: sai số góc trung vị **0.18 px**, **0** tag sai họ/ID. → *Hình: data/generated/synth/preview.jpg.*

### 4.6 Thí nghiệm 1: một model YOLO11n-pose cho cả 238 lớp
- Đo tốc độ trên RTX 500 Ada 4 GB, ảnh 960, batch 4:

| | YOLO11n-pose | YOLO11s-pose |
|---|---|---|
| Tốc độ train | 34 ảnh/s | 22 ảnh/s |
| VRAM | 3.1 GB | 2.8 GB |
| Mỗi epoch | ~10 phút | ~16 phút |
| Suy luận | 3.9 ms/ảnh | 7.5 ms/ảnh |

- Chọn n, 960, 30 epoch → **4.73 giờ**. Cuối cùng (val tổng hợp): mAP50 (khung) 0.139, mAP50-95 0.134; mAP50 (keypoint) 0.109. → *Hình: runs/tag_pose/results.png.*
- Phân tích tách từng phần (ngưỡng tin cậy 0.01):

| | Tổng hợp (300 ảnh) | Ảnh thật (13 ảnh) |
|---|---|---|
| Phát hiện | 43.2% | 45.0% |
| Đúng họ (trên tag phát hiện) | 80.5% | 85.2% |
| Đúng họ + ID | 10.5% | **3.7%** |
| Sai số 4 góc (trung vị) | 5.6 px | 6.6 px |

- Kết luận: CNN nhận **họ** tốt nhưng **không đọc nổi ID** (238 lớp chỉ khác vài bit, ô bit 3–5 px dưới độ phân giải đặc trưng của mạng); độ tin cậy bị chia cho 238 lớp; góc đoán trực tiếp ±6 px quá thô cho PnP. → Động lực chuyển sang 2 giai đoạn.

### 4.7 Thí nghiệm 2: hệ 2 giai đoạn
**Giai đoạn 1** — YOLO11n-pose 6 lớp (họ), train tiếp từ model 4.6, 15 epoch, ~1.6 giờ.

| Cuối train (val tổng hợp) | 238 lớp (4.6) | 6 họ |
|---|---|---|
| mAP50 / mAP50-95 khung | 0.139 / 0.134 | **0.972 / 0.937** |
| mAP50 / mAP50-95 keypoint | 0.109 / 0.078 | **0.884 / 0.806** |
| Precision / Recall | 0.13 / 0.26 | **0.94 / 0.94** |

Trên ảnh thật (ngưỡng 0.25): phát hiện 86.7%, đúng họ 98.1%, góc trung vị 3.1 px, 10% sai thứ tự góc, 8 phát hiện thừa.

**Phát hiện quan trọng — keypoint bị xoay lệch:** trên các tag YOLO "bỏ sót", thực ra YOLO có thấy nhưng tứ giác bị **xoay 15–45°** so với tag thật. Lý do: khung ngoài tag đối xứng 4 hướng, muốn biết góc nào là góc 0 phải đọc bit; khi không chắc, mạng hồi quy ra **trung bình các hướng** → hình vuông xoay lệch. → *Hình: so sánh tứ giác YOLO (đỏ) và thật (xanh).*

**Giai đoạn 2 (a) — xử lý ảnh + bảng mã Hamming** (`src/pipeline.py`):
1. Thử 4 góc YOLO (và các cỡ nở/co ±0.5…±3 ô).
2. Nếu không giải mã được: trong vùng YOLO, tìm tứ giác bằng **ngưỡng thích nghi → contour → xấp xỉ đa giác 4 đỉnh lồi** (cả tứ giác tối và sáng).
3. **Tinh chỉnh góc dưới pixel**: dò biên đen/trắng dọc pháp tuyến từng cạnh (±0.45 ô, đúng chiều biên theo kiểu viền), đỉnh dưới pixel bằng parabol, khớp đường thẳng (Huber), góc = giao 2 cạnh.
4. Nắn thẳng (homography), lấy mẫu từng ô, ngưỡng = trung điểm ô đen/trắng cố định, so khớp bảng mã 4 hướng → ID + hướng xoay → sắp lại thứ tự góc.

| Ảnh thật (13 ảnh, 60 tag) | Chỉ góc YOLO | + tinh chỉnh | + nở/co | **+ contour trong vùng YOLO** |
|---|---|---|---|---|
| Đúng họ + ID | 55.0% | 76.7% | 80.0% | **100%** |
| Nhận nhầm | 0 | 0 | 0 | 0 |
| Sai số góc (trung vị / 90%) | 2.68 / 5.93 px | 0.34 / 0.76 px | 0.34 / 0.79 px | **0.40 / 0.75 px** |
| Thời gian | 15 ms | 39 ms | 73 ms | 80 ms |

- ⚠ 13 ảnh này đã dùng để tìm lỗi và chỉnh phương pháp → cần **bộ ảnh thật mới** để có số khách quan `[TODO]`.
- Ảnh tổng hợp chưa dùng (300 ảnh, 1592 tag, gồm tag xa tới 1.4 m, nhoè, bị che): đúng họ+ID **84.2%**, góc trung vị 0.26 px; 1101 tứ giác từ YOLO, 240 từ contour.
- Kiểm tra riêng: đọc ID với góc đúng 2944 lượt → 0 sai; tinh chỉnh góc nhiễu 3.4 px → 0.27 px.

**Giai đoạn 2 (b) — CNN tự thiết kế đọc ID** (`src/id_cnn.py`):
- Đầu vào: ảnh tag nắn thẳng 64×64 (cùng 4 góc đã tinh chỉnh như nhánh Hamming → so sánh công bằng).
- Kiến trúc: 3 khối [conv3×3–BN–ReLU ×2 → maxpool] (32→64→128 kênh) → FC 256 → 2 đầu ra: **lớp** (238 + 1 "không phải tag") và **hướng** (4). Không dùng global pooling vì ID phụ thuộc vị trí từng bit. Chuẩn hoá độ sáng từng ảnh trong mạng. ~2.4 triệu tham số. → *vẽ sơ đồ kiến trúc*.
- Dữ liệu: cắt từ ảnh tổng hợp — mỗi tag 1 mẫu dương (thứ tự góc xoay ngẫu nhiên, góc lệch ~0.06 ô) + 1 mẫu âm (tứ giác sai cỡ 1–2 ô), + 1 tứ giác ngẫu nhiên/ảnh → **231.732 mẫu train**, 11.714 val.
- Train 12 epoch, AdamW + OneCycle, ~27 phút: val **đúng lớp 98.97%, đúng hướng 99.29%, loại đúng "không phải tag" 99.94%**.

**So sánh 4 phương pháp trên ảnh thật** (`python3 -m src.evaluation.evaluate`, 13 ảnh, 60 tag; `experiments/eval_tags.md`):

| Phương pháp | Đúng họ+ID | Gần / Xa | Sai / Thừa | Góc trung vị / 90% | Lệch khoảng cách | Lệch hướng | ms/ảnh |
|---|---|---|---|---|---|---|---|
| Thư viện chính thức (mốc, = nhãn) | 100% | 100 / 100% | 0 / 0 | — | — | — | 20 |
| 1 model 238 lớp | 6.7% | 11.5 / 2.9% | 29 / 140 | 10.4 / 30.6 px | 48 mm | 31° | 8 |
| **2 giai đoạn + Hamming** | **100%** | 100 / 100% | **0 / 0** | **0.40 / 0.75 px** | **0.9 mm** | **2.1°** | 77 |
| 2 giai đoạn + CNN | 95.0% | 96.2 / 94.1% | 1 / 2 | 0.41 / 4.8 px | 1.0 mm | 2.2° | **51** |

- Lệch khoảng cách/hướng tính so với PnP trên góc nhãn (không phải thước đo thật).
- CNN nhanh hơn (1 lần chạy mạng thay vì lấy mẫu + so khớp), nhưng 3 tag sai hướng xoay / ID trên ảnh thật dù val tổng hợp 99% → **khoảng cách tổng hợp–thật** ảnh hưởng CNN nhiều hơn bảng mã (bảng mã chỉ cần biết ô đen/trắng).
- ⚠ Cùng 13 ảnh đã dùng để chỉnh phương pháp → chạy lại trên bộ ảnh mới `[TODO]`.

### 4.8 Ước lượng tư thế (PnP) (`src/pose.py`)
- IPPE (vật phẳng hình vuông) → 2 nghiệm; chọn nghiệm sai số chiếu lại nhỏ hơn; đánh dấu nhập nhằng nếu tỉ số < 1.5; real-time: chọn nghiệm gần khung trước. Làm mượt bằng trung bình trượt hàm mũ (hướng: trung bình ma trận quay rồi chiếu về SO(3) bằng SVD).
- Quy ước: R = Rz(roll)·Ry(yaw)·Rx(pitch); kiểm tra: xoay 30° quanh từng trục → đúng góc tương ứng.
- **Mô phỏng có đáp án** (400 tư thế ngẫu nhiên mỗi ô, nghiêng ≤ 50°): sai số vị trí trung vị / sai số hướng / % nhập nhằng:

| Cạnh tag | Khoảng cách | Nhiễu góc 0.4 px | 1 px | 3 px |
|---|---|---|---|---|
| 40 mm | 30 cm | 0.7 mm / 0.8° / 4% | 1.9 mm / 1.9° / 9% | 4.9 mm / 7.3° / 23% |
| 40 mm | 60 cm | 2.7 mm / 1.6° / 9% | 7.4 mm / 5.3° / 34% | 23 mm / 19° / 66% |
| 40 mm | 100 cm | 7.2 mm / 3.8° / 36% | 20 mm / 15° / 60% | 58 mm / 29° / 92% |
| 20 mm | 30 cm | 1.4 mm / 1.6° / 13% | 3.4 mm / 5.4° / 34% | 11 mm / 20° / 64% |
| 20 mm | 60 cm | 5.1 mm / 5.3° / 46% | 13 mm / 14° / 80% | 48 mm / 34° / 92% |
| 20 mm | 100 cm | 15 mm / 11° / 86% | 38 mm / 26° / 95% | 137 mm / 43° / 98% |

  → (1) **tinh chỉnh góc dưới pixel là bắt buộc** (3 px → sai hướng 19–43°); (2) sai số tăng ~ bình phương khoảng cách và gấp đôi khi tag nhỏ đi một nửa; (3) tag nhỏ/xa → nhập nhằng tư thế chiếm đa số → giới hạn vật lý, nên ghi vào phần hạn chế.
- `[TODO]` Kiểm chứng thật: đo khoảng cách bằng thước (30/50/70/100 cm) và so Z với depth D435i.

---

## Chương 5. Đánh giá tổng hợp `[TODO]`
- Theo khoảng cách (gần/xa), ảnh khó, môi trường lạ (phòng khác).
- So với thư viện AprilTag chính thức (mốc).
- Tốc độ real-time trên laptop.

## Chương 6. Kết luận
- **Hạn chế** (đã biết): chỉ nhận ID đã train (0–39); D435i USB 2 → 15 fps; tag 20 mm khó đọc khi >1 m; nhãn ảnh thật phụ thuộc thư viện chính thức (ảnh quá khó cần gán tay).
- **Hướng phát triển**: USB 3 / độ phân giải cao hơn; dùng depth D435i để kiểm tra/kết hợp; model lớn hơn hoặc ảnh 1280.

---

## Tài liệu tham khảo (gợi ý)
1. Z. Zhang, "A flexible new technique for camera calibration," IEEE TPAMI, 2000.
2. E. Olson, "AprilTag: A robust and flexible visual fiducial system," ICRA, 2011.
3. J. Wang, E. Olson, "AprilTag 2: Efficient and robust fiducial detection," IROS, 2016.
4. M. Krogius, A. Haggenmiller, E. Olson, "Flexible Layouts for Fiducial Tags," IROS, 2019.
5. T. Collins, A. Bartoli, "Infinitesimal Plane-Based Pose Estimation," IJCV, 2014.
6. J. Tobin et al., "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World," IROS, 2017.
7. T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV, 2014.
8. G. Jocher et al., Ultralytics YOLO11, 2024. https://github.com/ultralytics/ultralytics

## Hình nên đưa vào (đã có sẵn)
- Giao diện chụp hiệu chuẩn có hướng dẫn; giao diện chụp tag (`src/capture_tags.py`).
- Trang tag in (`~/Downloads/tag*.pdf` hoặc `python3 -m src.dataset.make_tags`).
- Ảnh mẫu dữ liệu tổng hợp: `data/generated/synth/preview.jpg`.
- Đường cong train: `runs/tag_pose/results.png`, ma trận nhầm lẫn `runs/tag_pose/confusion_matrix_normalized.png`.
