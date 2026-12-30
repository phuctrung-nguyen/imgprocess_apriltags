"""Giao diện đồ hoạ (Qt) — ảnh gốc, ảnh nhận dạng, toạ độ và góc của tag theo thời gian thực.

Chạy:  python3 -m src.gui                             # camera theo config.yaml (không thấy RealSense thì dùng webcam)
       python3 -m src.gui --input data/raw/tags       # ảnh / thư mục ảnh / video

Cấu trúc:
  Worker (luồng riêng)  đọc khung -> TagPipeline.detect -> estimate_pose -> PoseFilter -> hàng đợi results
  MainWindow (luồng GUI) mỗi 30 ms lấy kết quả trong hàng đợi ra -> cập nhật ảnh, bảng, đồ thị
Nhận dạng mất vài chục ms mỗi khung, nếu chạy ngay trong luồng GUI thì cửa sổ sẽ bị đơ.

Các widget và màu sắc nằm ở gui_widgets.py. Quy ước trục và góc: xem src/core/pose.py. Màu đồ thị trùng màu trục vẽ trên tag:
đỏ = trục x (X, pitch), xanh lá = trục y (Y, yaw), xanh dương = trục z (Z, roll).
Phím: space tạm dừng, S lưu ảnh.
"""

import argparse
import csv
import ctypes
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# opencv-python trỏ Qt sang plugin Qt5 của riêng nó -> bỏ đi để PySide6 (Qt6) dùng plugin của mình
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
os.environ.pop("QT_QPA_FONTDIR", None)
# Qt6 trên Linux cần libxcb-cursor; bản cài trong conda env không nằm trên đường tìm của Qt -> nạp sẵn
_xcb_cursor = Path(sys.prefix) / "lib" / "libxcb-cursor.so.0"
if _xcb_cursor.exists():
    ctypes.CDLL(str(_xcb_cursor))

from PySide6.QtCore import QSignalBlocker, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QFileDialog, QFrame, QHBoxLayout,
                               QHeaderView, QLabel, QMainWindow, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from src.app import LOG_HEADER, SAVE_DIR, frames_from_input, log_row
from src.calibration.calibrate import load_calibration
from src.core.camera import ROOT, FPSMeter, load_config, open_camera, open_camera_from_config
from src.core.pose import PoseFilter, estimate_pose, tag_size
from src.detection.pipeline import TagPipeline
from src.gui_widgets import (ACCENT, AXIS_X, AXIS_Y, AXIS_Z, FAINT, GOOD, INK, STYLE, WINDOW_S, Card, Chart,
                             ImageView, Logo, OrientationView, Stat, TeamBadge,
                             draw_overlay, font, icon, tag_name)

TEAM = [("Nguyễn Phúc Trung", "20236341"), ("Nguyễn Hà Sơn", "20236307")]   # nhóm thực hiện
IMAGE_EXT = (".png", ".jpg", ".jpeg")
LOST_KEEP_S = 3.0    # tag mất dấu còn nằm trong bảng bao lâu
IMAGE_HOLD_S = 1.0   # thư mục ảnh: mỗi ảnh hiện bao lâu


class Worker(QThread):
    """Đọc nguồn ảnh, nhận dạng, tính tư thế. Mỗi khung là 1 dict bỏ vào self.results."""

    status = Signal(str)
    failed = Signal(str)

    def __init__(self, path, pipes, reader, smooth, log_path=None):
        super().__init__()
        self.path, self.pipes = path, pipes      # path=None: camera; pipes: {cách đọc ID: TagPipeline} đã nạp
        self.reader, self.smooth, self.paused, self.log_path = reader, smooth, False, log_path
        self.selected = None                     # tag đang chọn, để tô nổi trên ảnh
        self.results = deque(maxlen=60)          # GUI bị nghẽn thì bỏ khung cũ nhất
        is_image = path is not None and (Path(path).is_dir() or Path(path).suffix.lower() in IMAGE_EXT)
        self.live = not is_image                 # ảnh rời không liên quan nhau -> không làm mượt theo thời gian

    def run(self):
        self.cap = self.log_f = None
        self.cam_warning = ""                    # khác rỗng khi phải dùng webcam thay cho RealSense
        try:
            self._loop()
        except (Exception, SystemExit) as e:     # RealSenseCapture báo thiếu thư viện bằng SystemExit
            self.failed.emit(str(e))
        finally:
            if self.cap is not None:
                self.cap.release()
            self._set_log(None)

    def _pipe(self, reader):
        if reader not in self.pipes:
            self.status.emit(f"Đang nạp model ({reader})…")
            pipe = TagPipeline(id_reader=reader, cfg=self.cfg)
            pipe.detect(np.zeros((720, 1280, 3), np.uint8))     # lần chạy đầu của GPU rất chậm -> chạy nháp
            self.pipes[reader] = pipe
        return self.pipes[reader]

    def _set_log(self, path):
        if self.log_f:
            self.log_f.close()
        self.log_f, self.log_open = None, path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.log_f = open(path, "w", newline="", encoding="utf-8")
            csv.writer(self.log_f).writerow(LOG_HEADER)

    def _open(self):
        """Trả về (hàm đọc khung kế tiếp -> (tên, ảnh) hoặc None, khoảng cách tối thiểu giữa 2 khung)."""
        if self.path is None:
            self.status.emit("Đang mở camera…")
            cam = self.cfg["camera"]
            try:
                self.cap, _ = open_camera_from_config(self.cfg)
            except (RuntimeError, SystemExit) as e:
                if cam.get("source") != "realsense":
                    raise
                print(f"[cảnh báo] {e} -> dùng webcam")
                self.cap, _ = open_camera(cam["index"], cam["width"], cam["height"])
                self.cam_warning = "Không thấy RealSense, đang dùng webcam: toạ độ và góc chỉ gần đúng (chưa hiệu chuẩn)"
            count = iter(range(10 ** 12))

            def read():
                ok, frame = self.cap.read()
                if not ok:
                    raise RuntimeError("Mất tín hiệu camera")
                return f"cam_{next(count):06d}", frame
            return read, 0.0
        source = frames_from_input(self.path)
        interval = IMAGE_HOLD_S
        if self.live:
            probe = cv2.VideoCapture(str(self.path))
            interval = 1.0 / (probe.get(cv2.CAP_PROP_FPS) or 30.0)
            probe.release()
        return lambda: next(source, None), interval

    def _loop(self):
        self.cfg = load_config()
        K, dist, calib_size = load_calibration()
        self._set_log(self.log_path)
        self._pipe(self.reader)
        read, interval = self._open()
        self.status.emit("Đang chạy")
        filt, fps = PoseFilter(), FPSMeter()
        name = frame = done = None
        ended, last_t = False, 0.0

        while not self.isInterruptionRequested():
            if self.log_path != self.log_open:
                self._set_log(self.log_path)
            settings = reader, smooth, _ = self.reader, self.smooth, self.selected
            fresh = False
            if self.paused and self.cap is not None:
                read()                           # vẫn đọc bỏ để khi chạy tiếp không gặp khung cũ trong bộ đệm
            elif not self.paused and not ended and time.monotonic() - last_t >= interval:
                item = read()
                if item is None:
                    if frame is None:
                        raise RuntimeError(f"Không đọc được ảnh / video: {self.path}")
                    ended = True
                    self.status.emit("Đã hết ảnh / video")
                elif item[1] is not None:        # ảnh hỏng thì bỏ qua
                    name, frame = item
                    fresh, last_t = True, time.monotonic()
            if not fresh and (frame is None or settings == done):
                self.msleep(5)
                continue                         # khung đứng yên chỉ tính lại khi đổi cài đặt

            pipe = self._pipe(reader)
            t0 = time.perf_counter()
            tags = pipe.detect(frame)
            for t in tags:
                key = (t["family"], t["id"])
                t["size"] = tag_size(self.cfg["tag_size"], *key)
                p = estimate_pose(t["corners"], t["size"], K, dist, prev_R=filt.prev_R(key))
                t["pose"] = filt.update(key, p) if p and smooth and self.live else p
                if fresh and self.log_f and p:
                    csv.writer(self.log_f).writerow(log_row(name, reader, t))
            ms = (time.perf_counter() - t0) * 1000
            if fresh:
                filt.next_frame()
                fps.tick()
            size = (frame.shape[1], frame.shape[0])
            self.results.append({
                "t": last_t, "name": name, "frame": frame, "view": draw_overlay(frame.copy(), tags, K, dist, self.selected),
                "tags": tags, "fps": fps.fps, "ms": ms, "fresh": fresh,
                "warning": self.cam_warning if size == tuple(calib_size) else
                f"Ảnh {size[0]}×{size[1]} khác cỡ hiệu chuẩn {calib_size[0]}×{calib_size[1]}: toạ độ không chính xác"})
            if done and done[0] != reader:
                self.status.emit("Đã hết ảnh / video" if ended else "Đang chạy")
            done = settings


COLUMNS = ["Tag", "X", "Y", "Z", "Cách", "Roll", "Pitch", "Yaw", "Sai số", "Trạng thái"]


def button(text, icon_name=None, checkable=False, tip=""):
    b = QPushButton(text)
    if icon_name:
        b.setIcon(icon(icon_name))
    b.setCheckable(checkable)
    b.setToolTip(tip)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)     # để phím space luôn là tạm dừng
    return b


def group(*widgets):
    box = QFrame(objectName="group")
    lay = QHBoxLayout(box)
    lay.setContentsMargins(4, 4, 4, 4)
    lay.setSpacing(2)
    for w in widgets:
        lay.addWidget(w)
    return box


class MainWindow(QMainWindow):
    def __init__(self, path=None, reader="hamming"):
        super().__init__()
        self.setWindowTitle("AprilTag — nhận dạng và ước lượng tư thế")
        area = self.screen().availableGeometry()
        self.resize(min(1480, area.width() - 40), min(940, area.height() - 60))
        self.path, self.pipes, self.worker, self.last = path, {}, None, None
        self.latest = {}     # (họ, ID) -> (thời điểm thấy gần nhất, tag, khung hình lúc đó)
        self.history = {}    # (họ, ID) -> deque[(t, (x, y, z), (roll, pitch, yaw))]
        self.rows, self.selected = [], None

        # thanh trên cùng
        self.btn_camera = button("Camera", "camera", tip="Xem trực tiếp từ camera")
        self.btn_file = button("Ảnh / video", "image")
        self.btn_dir = button("Thư mục", "folder", tip="Chạy lần lượt các ảnh trong thư mục")
        self.btn_pause = button("Tạm dừng", "pause", True, "Phím space")
        self.btn_save = button("Lưu ảnh", "save", tip="Phím S")
        self.btn_log = button("Ghi CSV", "record", True)
        self.btn_smooth = button("Làm mượt", "smooth", True, "Trung bình trượt hàm mũ theo thời gian (camera / video)")
        self.btn_smooth.setChecked(True)
        self.readers = {"hamming": button("Hamming", checkable=True, tip="Đọc ID bằng so khớp bảng mã"),
                        "cnn": button("CNN", checkable=True, tip="Đọc ID bằng mạng CNN")}
        self.readers[reader].setChecked(True)
        self.reader_group = QButtonGroup(self)   # chỉ 1 nút được bật
        for b in self.readers.values():
            self.reader_group.addButton(b)

        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(QLabel("AprilTag", objectName="appTitle"))
        names.addWidget(QLabel("Nhận dạng, tư thế 3D", objectName="appSub"))
        bar = QHBoxLayout()
        bar.setSpacing(10)
        bar.addWidget(Logo())
        bar.addLayout(names)
        bar.addWidget(TeamBadge(TEAM))
        bar.addStretch(1)
        bar.addWidget(group(self.btn_camera, self.btn_file, self.btn_dir))
        bar.addWidget(group(self.btn_pause, self.btn_save, self.btn_log))
        bar.addWidget(group(*self.readers.values()))
        bar.addWidget(group(self.btn_smooth))
        self.warning = QLabel(objectName="warning")
        self.warning.hide()

        # hai khung hình
        self.raw_view, self.out_view = ImageView(), ImageView()
        self.raw_card, self.out_card = Card("Ảnh gốc", self.raw_view), Card("Sau nhận dạng", self.out_view)
        self.state_label, self.stats_label = self.raw_card.note, self.out_card.note
        self.state_label.setTextFormat(Qt.TextFormat.PlainText)
        images = QHBoxLayout()
        images.setSpacing(12)
        images.addWidget(self.raw_card, 1)
        images.addWidget(self.out_card, 1)

        # tư thế của tag đang chọn
        self.orient = OrientationView()
        self.stats = [Stat("X", "cm", "sang phải", AXIS_X), Stat("Y", "cm", "xuống dưới", AXIS_Y),
                      Stat("Z", "cm", "ra xa camera", AXIS_Z), Stat("Roll", "°", "quanh trục z", AXIS_Z),
                      Stat("Pitch", "°", "quanh trục x", AXIS_X), Stat("Yaw", "°", "quanh trục y", AXIS_Y)]
        strip = QWidget()
        row = QHBoxLayout(strip)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        row.addWidget(self.orient)
        for stat in self.stats:
            row.addWidget(stat, 1)
        self.pose_card = Card("", strip)

        # bảng và đồ thị
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setShowGrid(False)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(29)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        head.setHighlightSections(False)
        head.setMinimumSectionSize(30)
        for c, width in ((0, 104), (9, 96)):
            head.setSectionResizeMode(c, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(c, width)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.setToolTip("Bấm vào một dòng để xem tư thế và đồ thị của tag đó")
        self.table_card = Card("Các tag đang thấy", self.table)
        self.table_card.note.setText("vị trí: cm, góc: độ, sai số: px")
        solid, dashed, dotted = Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine
        self.pos_chart = Chart(" cm", [("X", AXIS_X, solid), ("Y", AXIS_Y, dashed), ("Z", AXIS_Z, dotted)], 10)
        self.ang_chart = Chart("°", [("Roll", AXIS_Z, dotted), ("Pitch", AXIS_X, solid), ("Yaw", AXIS_Y, dashed)], 20)
        self.pos_card, self.ang_card = Card("Vị trí", self.pos_chart), Card("Góc", self.ang_chart)
        self.pos_card.note.setText("cm")
        self.ang_card.note.setText("độ")
        bottom_box = QWidget()
        bottom_box.setFixedHeight(226)
        bottom = QHBoxLayout(bottom_box)
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(12)
        bottom.addWidget(self.table_card, 12)
        bottom.addWidget(self.pos_card, 6)
        bottom.addWidget(self.ang_card, 6)

        root = QWidget(objectName="root")
        lay = QVBoxLayout(root)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(12)
        lay.addLayout(bar)
        lay.addWidget(self.warning)
        lay.addLayout(images, 1)
        lay.addWidget(self.pose_card)
        lay.addWidget(bottom_box)
        self.setCentralWidget(root)

        self.btn_camera.clicked.connect(lambda: self.start(None))
        self.btn_file.clicked.connect(self.open_file)
        self.btn_dir.clicked.connect(self.open_dir)
        self.btn_pause.toggled.connect(self.set_paused)
        self.btn_save.clicked.connect(self.save)
        self.btn_log.toggled.connect(self.set_log)
        self.reader_group.buttonClicked.connect(self.apply_settings)
        self.btn_smooth.toggled.connect(self.apply_settings)
        self.table.itemSelectionChanged.connect(self.on_select)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self.btn_pause.toggle)
        QShortcut(QKeySequence("S"), self, self.save)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(30)
        self.start(path)

    # --- điều khiển ---------------------------------------------------------------------------
    def start(self, path):
        self.stop()
        self.path = path
        self.latest, self.history, self.last = {}, {}, None
        for view in (self.raw_view, self.out_view):
            view.message = "Đang chờ hình…"
            view.set_image(None)
        self.stats_label.clear()
        self.warning.hide()
        self.refresh()
        self.btn_pause.setChecked(False)
        self.btn_log.setChecked(False)           # đổi nguồn thì kết thúc file CSV đang ghi
        self.worker = Worker(path, self.pipes, self.current_reader(), self.btn_smooth.isChecked())
        self.worker.status.connect(self.state_label.setText)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def stop(self):
        if self.worker:
            self.worker.status.disconnect()
            self.worker.failed.disconnect()
            self.worker.requestInterruption()
            self.worker.wait()

    def open_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh hoặc video", str(ROOT / "data"),
                                           "Ảnh / video (*.png *.jpg *.jpeg *.mp4 *.avi *.mkv *.mov)")
        if f:
            self.start(f)

    def open_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh", str(ROOT / "data"))
        if d:
            self.start(d)

    def on_failed(self, msg):
        self.state_label.setText("Đã dừng")
        self.warning.setText(f"Lỗi: {msg}")
        self.warning.show()
        for view in (self.raw_view, self.out_view):
            view.message = "Không có hình"
            view.update()

    def current_reader(self):
        return next(name for name, b in self.readers.items() if b.isChecked())

    def apply_settings(self):
        self.worker.reader, self.worker.smooth = self.current_reader(), self.btn_smooth.isChecked()

    def set_paused(self, on):
        self.btn_pause.setText("Tiếp tục" if on else "Tạm dừng")
        self.btn_pause.setIcon(icon("play" if on else "pause"))
        self.worker.paused = on

    def set_log(self, on):
        path = ROOT / "experiments" / "outputs" / f"gui_{datetime.now():%Y%m%d_%H%M%S}.csv" if on else None
        if on:
            self.state_label.setText(f"Đang ghi {path.relative_to(ROOT)}")
        elif self.worker.log_path:
            self.state_label.setText(f"Đã ghi {self.worker.log_path.relative_to(ROOT)}")
        self.btn_log.setText("Dừng ghi" if on else "Ghi CSV")
        self.worker.log_path = path

    def save(self):
        if self.last is None:
            return
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        path = SAVE_DIR / f"gui_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
        ok = cv2.imwrite(str(path), self.last["view"])
        self.state_label.setText(f"Đã lưu {path.relative_to(ROOT)}" if ok else f"Không lưu được {path}")

    def closeEvent(self, e):
        self.timer.stop()
        self.stop()
        e.accept()

    # --- hiển thị -----------------------------------------------------------------------------
    def poll(self):
        results = self.worker.results
        if not results:
            return
        while results:
            r = self.last = results.popleft()
            seen = {(t["family"], t["id"]): t for t in r["tags"] if t["pose"]}
            keep = LOST_KEEP_S if self.worker.live and r["fresh"] else 0.0
            self.latest = {k: v for k, v in self.latest.items() if keep and r["t"] - v[0] <= keep}
            for key, t in seen.items():
                self.latest[key] = (r["t"], t, r["frame"])
                if r["fresh"]:
                    q = t["pose"]
                    self.history.setdefault(key, deque()).append(
                        (r["t"], (q["x"] * 100, q["y"] * 100, q["z"] * 100), (q["roll"], q["pitch"], q["yaw"])))
            for key in list(self.history):
                h = self.history[key]
                while h and r["t"] - h[0][0] > WINDOW_S:
                    h.popleft()
                if not h:
                    del self.history[key]
        self.raw_view.set_image(r["frame"])
        self.out_view.set_image(r["view"])
        self.stats_label.setText(f"{len(r['tags'])} tag   ·   {r['ms']:.0f} ms   ·   {r['fps']:.0f} FPS")
        self.warning.setText(r["warning"])
        self.warning.setVisible(bool(r["warning"]))
        self.refresh()

    def refresh(self):
        now = self.last["t"] if self.last else 0.0
        self.rows = sorted(self.latest)
        if self.rows and self.selected not in self.rows:
            self.selected = self.rows[0]
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(self.rows))
            for i, key in enumerate(self.rows):
                seen_t, t, _ = self.latest[key]
                q = t["pose"]
                lost = seen_t < now
                state, color = (("○ Mất dấu", FAINT) if lost else ("◐ Nhập nhằng", ACCENT) if q["ambiguous"]
                                else ("● Tốt", GOOD))
                cells = [tag_name(key), *(f"{q[a] * 100:+.1f}" for a in "xyz"), f"{q['distance'] * 100:.1f}",
                         *(f"{q[a]:+.1f}" for a in ("roll", "pitch", "yaw")), f"{q['reproj_err']:.2f}", state]
                for c, text in enumerate(cells):
                    item = self.table.item(i, c)
                    if item is None:
                        item = QTableWidgetItem()
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        self.table.setItem(i, c, item)
                    item.setText(text)
                    item.setForeground(QColor(color if c == len(cells) - 1 else FAINT if lost else INK))
            if self.selected in self.rows:
                self.table.selectRow(self.rows.index(self.selected))
        self.refresh_selected()

    def refresh_selected(self):
        """Cập nhật ô số, mô hình 3D và đồ thị của tag đang chọn."""
        now = self.last["t"] if self.last else 0.0
        if self.worker:
            self.worker.selected = self.selected
        seen_t, t, frame = self.latest.get(self.selected, (None, None, None))
        if t is None:
            self.pose_card.title.setText("Chưa thấy tag nào")
            self.pose_card.note.setText("Đưa một AprilTag vào trước camera")
            self.orient.set_tag(None, None)
            values = [None] * 6
        else:
            q = t["pose"]
            self.pose_card.title.setText(f"Tư thế của {tag_name(self.selected)}")
            self.pose_card.note.setText("Mất dấu, đang giữ giá trị cuối" if seen_t < now
                                        else f"cách camera {q['distance'] * 100:.1f} cm")
            self.orient.set_tag(frame, t)
            values = [q["x"] * 100, q["y"] * 100, q["z"] * 100, q["roll"], q["pitch"], q["yaw"]]
        for stat, v in zip(self.stats, values):
            stat.set_value(v)
        h = self.history.get(self.selected, ())
        self.pos_chart.set_data([(t, pos) for t, pos, _ in h], now)
        self.ang_chart.set_data([(t, ang) for t, _, ang in h], now)

    def on_select(self):
        i = self.table.currentRow()
        if 0 <= i < len(self.rows):
            self.selected = self.rows[i]
            self.refresh_selected()


def main():
    ap = argparse.ArgumentParser(description="Giao diện nhận dạng AprilTag + tư thế real-time")
    ap.add_argument("--reader", choices=["hamming", "cnn"], default="hamming")
    ap.add_argument("--input", help="ảnh / thư mục ảnh / video thay cho camera")
    args = ap.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setFont(font(13))
    app.setStyleSheet(STYLE)
    win = MainWindow(args.input, args.reader)
    win.show()
    app.exec()
    sys.stdout.flush()
    os._exit(0)   # tránh lỗi dọn dẹp của thư viện C khi thoát, như app.py (file đã ghi xong)


if __name__ == "__main__":
    main()
