"""Phần nhìn của giao diện: bảng màu, biểu tượng, lớp vẽ trên ảnh và các widget tự vẽ (dùng trong gui.py).

Màu: đỏ / xanh lá / xanh dương chỉ dùng cho trục x / y / z; hổ phách là màu nhấn (tag đang chọn, nút đang bật).
"""

import math
from bisect import bisect_left

import cv2
import numpy as np
from PySide6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap,
                           QPolygonF, QTransform)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from src.app import SHORT

PAGE, CARD, RAISED, LINE = "#0b0f16", "#141a24", "#1d2532", "#263041"
INK, MUTED, FAINT = "#eef2f8", "#9aa7bb", "#66738a"
ACCENT, GOOD = "#ffb52e", "#5fd39a"
AXIS_X, AXIS_Y, AXIS_Z = "#e34948", "#1baf7a", "#3987e5"
FONT = "Noto Sans"
WINDOW_S = 15.0      # đồ thị hiển thị bao nhiêu giây gần nhất
GAP_S = 0.6          # mất dấu lâu hơn thế này thì ngắt nét đồ thị

STYLE = f"""
QMainWindow, QWidget#root {{ background: {PAGE}; }}
QWidget {{ color: {INK}; }}
QToolTip {{ background: {RAISED}; color: {INK}; border: 1px solid {LINE}; padding: 4px; }}
QLabel {{ background: transparent; }}
QLabel#appTitle {{ font-size: 17px; font-weight: 700; }}
QLabel#appSub, QLabel#note {{ color: {MUTED}; font-size: 12px; }}
QLabel#cardTitle {{ font-size: 14px; font-weight: 600; }}
QLabel#warning {{ background: #33270f; color: #ffd27a; border: 1px solid #5c4515; border-radius: 8px; padding: 7px 12px; }}
QFrame#card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 12px; }}
QFrame#team {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #ffd25e, stop:1 #ff9d2e); border-radius: 10px; }}
QFrame#team QLabel {{ color: #1a1303; font-size: 14px; font-weight: 700; }}
QFrame#group {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 10px; }}
QPushButton {{ background: transparent; color: {INK}; border: none; border-radius: 7px; padding: 7px 9px; }}
QPushButton:hover {{ background: {RAISED}; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:checked {{ background: {ACCENT}; color: #1a1303; font-weight: 600; }}
QTableWidget {{ background: transparent; border: none; outline: none; }}
QTableWidget::item {{ padding: 0; border-bottom: 1px solid {RAISED}; }}
QTableWidget::item:selected {{ background: #2b2a26; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: transparent; color: {FAINT}; border: none; border-bottom: 1px solid {LINE};
                        padding: 4px 0; font-size: 12px; font-weight: 600; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
"""

ICONS = {   # nét vẽ SVG trong khung 24x24
    "camera": '<rect x="2.5" y="6" width="13" height="12" rx="2.5"/><path d="M15.5 11l6-3.5v9l-6-3.5"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="8.5" cy="9.5" r="1.6"/><path d="M3.5 17.5l5.5-5 4 3.5 3-2.5 4.5 4"/>',
    "folder": '<path d="M3 7.5a2 2 0 0 1 2-2h4l2 2.5h8a2 2 0 0 1 2 2V17a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "pause": '<path d="M8.5 5.5v13M15.5 5.5v13"/>',
    "play": '<path d="M7.5 5l11 7-11 7z"/>',
    "save": '<path d="M12 4v11M7.5 11l4.5 4.5 4.5-4.5M4.5 19.5h15"/>',
    "record": '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="3"/>',
    "smooth": '<path d="M2.5 14c3 0 3.5-6 6.5-6s3.5 8 6.5 8 3-4 6-4"/>',
}


def icon(name):
    """Biểu tượng nét mảnh; khi nút đang bật (nền hổ phách) thì đổi sang nét tối."""
    out = QIcon()
    for color, state in ((MUTED, QIcon.State.Off), ("#1a1303", QIcon.State.On)):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
               f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
        pm = QPixmap(48, 48)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        QSvgRenderer(QByteArray(svg.encode())).render(p)
        p.end()
        out.addPixmap(pm, QIcon.Mode.Normal, state)
    return out


def font(px, weight=QFont.Weight.Normal):
    f = QFont(FONT)
    f.setPixelSize(px)
    f.setWeight(weight)
    return f


def tag_name(key):
    return f"{SHORT[key[0]]} #{key[1]}"


def draw_overlay(view, tags, K, dist, selected=None):
    """Vẽ khung, trục 3D và nhãn của từng tag thẳng lên view (BGR, sửa tại chỗ)."""
    h, w = view.shape[:2]
    img = QImage(view.data, w, h, view.strides[0], QImage.Format.Format_BGR888)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    u = w / 1280                                # nét và chữ tỉ lệ theo cỡ ảnh
    cap, join = Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
    for t in tags:
        quad = QPolygonF([QPointF(*c) for c in t["corners"]])
        chosen = (t["family"], t["id"]) == selected
        fill = QColor(ACCENT)
        fill.setAlpha(45 if chosen else 0)
        for color, width in ((QColor(0, 0, 0, 150), 7), (QColor(ACCENT if chosen else "#ffffff"), 3.5)):
            p.setPen(QPen(color, width * u, Qt.PenStyle.SolidLine, cap, join))
            p.setBrush(fill if width > 5 else Qt.BrushStyle.NoBrush)
            p.drawPolygon(quad)
        pose = t.get("pose")
        if pose:
            s = t["size"] * 0.75
            pts, _ = cv2.projectPoints(np.float64([[0, 0, 0], [s, 0, 0], [0, s, 0], [0, 0, s]]),
                                       pose["rvec"] if "R" not in pose else cv2.Rodrigues(pose["R"])[0],
                                       pose["t"], K, dist)
            o, *ends = [QPointF(*q) for q in pts.reshape(-1, 2)]
            for end, color in zip(ends, (AXIS_X, AXIS_Y, AXIS_Z)):
                p.setPen(QPen(QColor(color), 5 * u, Qt.PenStyle.SolidLine, cap))
                p.drawLine(o, end)
    p.setFont(font(max(9, round(23 * u)), QFont.Weight.DemiBold))
    fm, used = QFontMetricsF(p.font()), []
    for t in tags:
        key = (t["family"], t["id"])
        text = tag_name(key) + (f"   {t['pose']['distance'] * 100:.1f} cm" if t.get("pose") else "")
        lw, lh = fm.horizontalAdvance(text) + 20 * u, fm.height() + 8 * u
        x = min(max(t["corners"][:, 0].mean() - lw / 2, 4), w - lw - 4)
        box = QRectF(x, max(t["corners"][:, 1].min() - lh - 34 * u, 4), lw, lh)
        while any(box.intersects(b) for b in used) and box.top() > lh:
            box.translate(0, -lh - 3 * u)       # nhãn đè nhau thì đẩy lên, tránh che tag
        used.append(box)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(ACCENT) if key == selected else QColor(11, 15, 22, 215))
        p.drawRoundedRect(box, lh / 2, lh / 2)
        p.setPen(QColor("#1a1303" if key == selected else INK))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
    p.end()
    return view


class Card(QFrame):
    """Khung bo góc: hàng tiêu đề (bên phải là ghi chú) và nội dung bên dưới."""

    def __init__(self, title, content):
        super().__init__(objectName="card")
        self.title = QLabel(title, objectName="cardTitle")
        self.note = QLabel(objectName="note")
        head = QHBoxLayout()
        head.setContentsMargins(4, 0, 4, 0)
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(self.note)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(8)
        lay.addLayout(head)
        lay.addWidget(content, 1)


class Logo(QWidget):
    """Biểu tượng hình tag nhỏ cạnh tên ứng dụng."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(QSize(38, 38))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(ACCENT))
        p.drawRoundedRect(self.rect(), 9, 9)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        for y, row in enumerate(("111111", "100101", "101001", "110011", "100101", "111111")):
            for x, bit in enumerate(row):
                if bit == "1":
                    p.fillRect(7 + 4 * x, 7 + 4 * y, 4, 4, QColor("#1a1303"))


class TeamBadge(QFrame):
    """Thẻ nổi bật ghi họ tên và mã số sinh viên của nhóm."""

    def __init__(self, members):
        super().__init__(objectName="team")
        lay = QGridLayout(self)
        lay.setContentsMargins(12, 4, 12, 4)
        lay.setHorizontalSpacing(12)
        lay.setVerticalSpacing(0)
        for i, (name, student_id) in enumerate(members):
            lay.addWidget(QLabel(name), i, 0)
            lay.addWidget(QLabel(student_id), i, 1)


class ImageView(QWidget):
    """Hiển thị ảnh BGR bo góc, co giãn giữ tỉ lệ."""

    def __init__(self):
        super().__init__()
        self.image, self.message = None, "Đang chờ hình…"
        self.setMinimumSize(280, 158)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, bgr):
        if bgr is None:
            self.image = None
        else:
            h, w = bgr.shape[:2]
            self.image = QImage(bgr.data, w, h, bgr.strides[0], QImage.Format.Format_BGR888).copy()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        area, path = QRectF(self.rect()), QPainterPath()
        if self.image is not None:
            s = min(self.width() / self.image.width(), self.height() / self.image.height())
            w, h = self.image.width() * s, self.image.height() * s
            area = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        path.addRoundedRect(area, 8, 8)
        p.fillPath(path, QColor(PAGE))
        if self.image is None:
            p.setPen(QColor(FAINT))
            p.setFont(font(14))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
        else:
            p.setClipPath(path)
            p.drawImage(area, self.image)


class OrientationView(QWidget):
    """Mô hình 3D nhỏ: tấm tag (lấy hình thật từ camera) xoay đúng theo ma trận R."""

    SIDE, MARGIN = 180, 45          # ảnh nắn thẳng: cạnh tag và lề mỗi phía (pixel)

    def __init__(self):
        super().__init__()
        self.R = self.texture = None
        self.setFixedSize(150, 118)

    def set_tag(self, frame, tag):
        if tag is None:
            self.R = None
        else:
            a, b, n = self.MARGIN, self.MARGIN + self.SIDE, 2 * self.MARGIN + self.SIDE
            H = cv2.getPerspectiveTransform(np.float32(tag["corners"]), np.float32([[a, b], [b, b], [b, a], [a, a]]))
            flat = cv2.warpPerspective(frame, H, (n, n), borderMode=cv2.BORDER_REPLICATE)
            self.texture = QImage(flat.data, n, n, flat.strides[0], QImage.Format.Format_BGR888).copy()
            self.R = tag["pose"]["R"]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        if self.R is None:
            p.setPen(QPen(QColor(LINE), 2, Qt.PenStyle.DashLine))
            p.drawRoundedRect(QRectF(self.width() / 2 - 38, self.height() / 2 - 38, 76, 76), 8, 8)
            return

        def project(x, y, z):
            q = self.R @ np.array([x, y, z], float)
            s = 40 * 5 / (5 + q[2])
            return QPointF(self.width() / 2 + s * q[0], self.height() / 2 + s * q[1])

        ring = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        front, back = [[project(x, y, z) for x, y in ring] for z in (0, 0.16)]
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#6d5a43"))           # bề dày tấm bìa
        for i in range(4):
            j = (i + 1) % 4
            p.drawPolygon(QPolygonF([front[i], front[j], back[j], back[i]]))
        n = self.texture.width()
        src = QPolygonF([QPointF(0, 0), QPointF(n, 0), QPointF(n, n), QPointF(0, n)])
        m = QTransform.quadToQuad(src, QPolygonF(front))
        if isinstance(m, QTransform):
            p.save()
            p.setTransform(m, True)
            p.drawImage(0, 0, self.texture)
            p.restore()
        o = project(0, 0, 0)
        for end, color in (((1.35, 0, 0), AXIS_X), ((0, 1.35, 0), AXIS_Y), ((0, 0, 1.35), AXIS_Z)):
            p.setPen(QPen(QColor(color), 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(o, project(*end))


class Stat(QWidget):
    """Ô số lớn: tên đại lượng, giá trị hiện tại, giải thích ngắn. Vạch màu bên trái là trục tương ứng."""

    def __init__(self, name, unit, hint, color):
        super().__init__()
        self.name, self.unit, self.hint, self.color, self.value = name, unit, hint, color, None
        self.setMinimumWidth(118)
        self.setFixedHeight(104)

    def set_value(self, value):
        self.value = value
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(RAISED))
        p.drawRoundedRect(self.rect(), 10, 10)
        p.setBrush(QColor(self.color))
        p.drawRoundedRect(QRectF(10, 14, 4, self.height() - 28), 2, 2)
        p.setPen(QColor(MUTED))
        p.setFont(font(13, QFont.Weight.DemiBold))
        p.drawText(QPointF(24, 27), self.name)
        p.setPen(QColor(FAINT))
        p.setFont(font(11))
        p.drawText(QPointF(24, 90), self.hint)
        p.setPen(QColor(INK if self.value is not None else FAINT))
        p.setFont(font(27, QFont.Weight.DemiBold))
        text = "—" if self.value is None else f"{self.value:+.1f}".replace("-", "−")
        p.drawText(QPointF(24, 64), text)
        if self.value is not None:
            x = 24 + p.fontMetrics().horizontalAdvance(text) + 4
            p.setPen(QColor(MUTED))
            p.setFont(font(13))
            p.drawText(QPointF(x, 64), self.unit)


class Chart(QWidget):
    """Đồ thị 3 đường theo thời gian; rê chuột để xem giá trị tại 1 thời điểm."""

    def __init__(self, unit, series, min_span):
        super().__init__()
        self.unit, self.min_span = unit, min_span
        self.series = series                     # [(tên, màu, kiểu nét)]
        self.data, self.now, self.mouse_x = [], 0.0, None    # data: [(t, (v0, v1, v2))]
        self.setMinimumSize(250, 130)
        self.setMouseTracking(True)

    def set_data(self, data, now):
        self.data, self.now = data, now
        self.update()

    def mouseMoveEvent(self, e):
        self.mouse_x = e.position().x()
        self.update()

    def leaveEvent(self, _):
        self.mouse_x = None
        self.update()

    def _y_range(self):
        vals = [v for _, vs in self.data for v in vs]
        lo, hi = min(vals), max(vals)
        span = max((hi - lo) * 1.1, self.min_span)
        mid = (lo + hi) / 2
        raw = span / 3
        mag = 10 ** math.floor(math.log10(raw))
        step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
        return math.floor((mid - span / 2) / step) * step, math.ceil((mid + span / 2) / step) * step, step

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = QRectF(38, 28, self.width() - 48, self.height() - 50)
        if self.data:
            hover = self._plot(p, plot)
        else:
            hover = None
            p.setPen(QColor(FAINT))
            p.setFont(font(13))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Đồ thị sẽ chạy khi thấy tag")
        x = 4.0
        for k, (name, color, dash) in enumerate(self.series):      # chú giải; rê chuột thì kèm giá trị
            p.setPen(QPen(QColor(color), 2.5, dash))
            p.drawLine(QPointF(x, 11), QPointF(x + 18, 11))
            text = f"{name} {hover[k]:+.1f}{self.unit}" if hover else name
            p.setPen(QColor(INK if hover else MUTED))
            p.setFont(font(12))
            p.drawText(QPointF(x + 23, 15), text)
            x += 23 + p.fontMetrics().horizontalAdvance(text) + 12

    def _plot(self, p, plot):
        lo, hi, step = self._y_range()

        def sx(t):
            return plot.right() - (self.now - t) / WINDOW_S * plot.width()

        def sy(v):
            return plot.bottom() - (v - lo) / (hi - lo) * plot.height()

        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        p.setFont(font(11))
        for i in range(round((hi - lo) / step) + 1):
            v = lo + i * step
            p.setPen(QPen(QColor(LINE), 1))
            p.drawLine(QPointF(plot.left(), sy(v)), QPointF(plot.right(), sy(v)))
            p.setPen(QColor(FAINT))
            p.drawText(QRectF(0, sy(v) - 8, 32, 16), right, f"{v:g}")
        for s in (15, 10, 5, 0):
            p.drawText(QRectF(sx(self.now - s) - 40, plot.bottom() + 5, 48, 16), right, f"-{s} s" if s else "0 s")

        for k, (_, color, dash) in enumerate(self.series):
            runs = []                            # ngắt nét khi mất dấu hoặc góc nhảy qua ±180°
            for i, (t, vs) in enumerate(self.data):
                if i == 0 or t - self.data[i - 1][0] > GAP_S or (
                        self.unit == "°" and abs(vs[k] - self.data[i - 1][1][k]) > 180):
                    runs.append([])
                runs[-1].append(QPointF(sx(t), sy(vs[k])))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(color), 2, dash))
            for run in runs:
                p.drawPolyline(QPolygonF(run))
            dots = [run[0] for run in runs if len(run) == 1] + [runs[-1][-1]]
            p.setPen(QPen(QColor(CARD), 2))
            p.setBrush(QColor(color))
            for dot in dots:
                p.drawEllipse(dot, 5, 5)

        if self.mouse_x is None or not plot.left() <= self.mouse_x <= plot.right():
            return None
        t = self.now - (plot.right() - self.mouse_x) / plot.width() * WINDOW_S
        i = bisect_left(self.data, t, key=lambda d: d[0])
        near, values = min(self.data[max(i - 1, 0):i + 1], key=lambda d: abs(d[0] - t))
        p.setPen(QPen(QColor(MUTED), 1))
        p.drawLine(QPointF(sx(near), plot.top()), QPointF(sx(near), plot.bottom()))
        return values
