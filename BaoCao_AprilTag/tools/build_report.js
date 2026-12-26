// Tạo báo cáo Word cho dự án AprilTag. Chạy: node build_report.js <thư mục dự án>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, PageBreak, Footer, PageNumber, TableOfContents, LevelFormat, BorderStyle,
  VerticalAlign, TabStopType, PositionalTab, PositionalTabAlignment, PositionalTabRelativeTo, PositionalTabLeader,
} = require("docx");

const ROOT = process.argv[2];
const FIG = path.join(ROOT, "report", "figures");
const OUT = path.join(ROOT, "report", "BaoCao_AprilTag.docx");

const FONT = "Times New Roman";
const TEXT_W = 11906 - 1701 - 1134; // A4 trừ lề trái 3 cm, phải 2 cm (DXA)
const SZ = 26;                       // 13 pt
let chapter = 0, figN = 0, tabN = 0, eqN = 0;
const body = [];
const headings = [];   // [cấp, chữ] để dựng mục lục tĩnh
const TOC_FILE = process.argv[3];   // json {chữ tiêu đề: trang} từ lượt render trước (nếu có)
const tocPages = TOC_FILE && fs.existsSync(TOC_FILE) ? JSON.parse(fs.readFileSync(TOC_FILE, "utf8")) : {};

// --- tiện ích ----------------------------------------------------------------------------
function runs(text, base = {}) {
  // **đậm**, *nghiêng*
  const out = [];
  for (const part of text.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/)) {
    if (!part) continue;
    if (part.startsWith("`")) { out.push(new TextRun({ text: part.slice(1, -1), font: "Consolas", size: (base.size || SZ) - 2, bold: base.bold })); continue; }
    if (part.startsWith("**")) out.push(new TextRun({ text: part.slice(2, -2), bold: true, font: FONT, size: base.size || SZ, ...base }));
    else if (part.startsWith("*")) out.push(new TextRun({ text: part.slice(1, -1), italics: true, font: FONT, size: base.size || SZ, ...base }));
    else out.push(new TextRun({ text: part, font: FONT, size: base.size || SZ, ...base }));
  }
  return out;
}
const P = (text, opt = {}) => body.push(new Paragraph({
  children: runs(text), alignment: opt.align || AlignmentType.JUSTIFIED,
  indent: opt.noIndent ? undefined : { firstLine: 567 }, spacing: { after: 100, line: 312 }, ...opt.para,
}));
const bullets = (items) => items.forEach((t) => body.push(new Paragraph({
  children: runs(t), numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 300 },
})));
const numbered = (items, ref) => items.forEach((t) => body.push(new Paragraph({
  children: runs(t), numbering: { reference: ref, level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 300 },
})));
function H1(title) {
  chapter += 1; figN = 0; tabN = 0; eqN = 0; tabPrefix = null;
  headings.push([1, `CHƯƠNG ${chapter}. ${title.toUpperCase()}`]);
  body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, alignment: AlignmentType.CENTER,
    spacing: { after: 240 }, children: [new TextRun({ text: `CHƯƠNG ${chapter}. ${title.toUpperCase()}`, font: FONT, bold: true, size: 32 })] }));
}
const H1plain = (title, inToc = true) => (inToc && headings.push([1, title.toUpperCase()]), body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, alignment: AlignmentType.CENTER,
  spacing: { after: 240 }, children: [new TextRun({ text: title.toUpperCase(), font: FONT, bold: true, size: 32 })] })));
const H2 = (t) => headings.push([2, t]) && body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 200, after: 120 },
  children: [new TextRun({ text: t, font: FONT, bold: true, size: 28 })] }));
const H3 = (t) => headings.push([3, t]) && body.push(new Paragraph({ heading: HeadingLevel.HEADING_3, spacing: { before: 120, after: 80 },
  children: [new TextRun({ text: t, font: FONT, bold: true, italics: true, size: SZ })] }));

function imgSize(buf) {
  if (buf[0] === 0x89) return [buf.readUInt32BE(16), buf.readUInt32BE(20)];             // PNG
  let i = 2;                                                                               // JPEG
  while (i < buf.length) {
    if (buf[i] !== 0xff) { i++; continue; }
    const m = buf[i + 1], len = buf.readUInt16BE(i + 2);
    if (m >= 0xc0 && m <= 0xc3) return [buf.readUInt16BE(i + 7), buf.readUInt16BE(i + 5)];
    i += 2 + len;
  }
  throw new Error("không đọc được kích thước ảnh");
}
function figure(file, caption, widthFrac = 1.0) {
  const buf = fs.readFileSync(path.join(FIG, file));
  const [w, h] = imgSize(buf);
  const maxW = 600 * widthFrac;
  const W = maxW, Hh = Math.round(h * maxW / w);
  figN += 1;
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
    children: [new ImageRun({ data: buf, transformation: { width: W, height: Hh }, type: file.endsWith(".png") ? "png" : "jpg" })] }));
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: runs(`**Hình ${chapter}.${figN}.** ${caption}`, { size: 24, italics: false }) }));
  return `Hình ${chapter}.${figN}`;
}
const nextFig = (k = 1) => `Hình ${chapter}.${figN + k}`;
const nextTab = (k = 1) => `Bảng ${chapter}.${tabN + k}`;

let tabPrefix = null;   // null = theo chương; "" = không đánh số; "PL" = phụ lục
function table(headers, rows, fracs, caption, opt = {}) {
  tabN += 1;
  const label = tabPrefix === "" ? "" : `**Bảng ${tabPrefix || chapter}.${tabN}.** `;
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80 },
    children: runs(`${label}${caption}`, { size: 24 }) }));
  const total = fracs.reduce((a, b) => a + b, 0);
  const widths = fracs.map((f) => Math.floor(TEXT_W * f / total));
  widths[widths.length - 1] += TEXT_W - widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "8A8A85" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cell = (t, i, head, hl) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    shading: head ? { fill: "E3ECF8", type: ShadingType.CLEAR, color: "auto" } : (hl ? { fill: "F3F7FC", type: ShadingType.CLEAR, color: "auto" } : undefined),
    children: String(t).split("\n").map((line) => new Paragraph({
      alignment: i === 0 && !opt.centerFirst ? AlignmentType.LEFT : AlignmentType.CENTER, spacing: { after: 0, line: 260 },
      children: runs(line, { size: 22, bold: head || undefined }) })),
  });
  const hlRows = opt.highlight || [];
  body.push(new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r, ri) => new TableRow({ children: r.map((c, i) => cell(c, i, false, hlRows.includes(ri))) }))],
  }));
  if (opt.note) body.push(new Paragraph({ spacing: { before: 60, after: 160 }, children: runs(opt.note, { size: 22, italics: true }) }));
  else body.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
  return `Bảng ${chapter}.${tabN}`;
}
function eq(text) {
  eqN += 1;
  body.push(new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: TEXT_W / 2 }, { type: TabStopType.RIGHT, position: TEXT_W }],
    spacing: { before: 80, after: 120 }, children: [new TextRun({ text: "\t", font: FONT }), ...runs(text, { italics: true }),
      new TextRun({ text: `\t(${chapter}.${eqN})`, font: FONT, size: SZ })] }));
  return `(${chapter}.${eqN})`;
}
function matrix(label, rows, number) {
  // ma trận 3x3 không viền, căn giữa, đánh số phương trình
  eqN += 1;
  const cw = 900, lw = 1400, nw = 900;
  const side = Math.floor((TEXT_W - lw - 3 * cw - nw) / 2);
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const nb = { top: none, bottom: none, left: none, right: none };
  const left = { style: BorderStyle.SINGLE, size: 8, color: "000000" };
  const mk = (t, w, b = nb, align = AlignmentType.CENTER) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders: b,
    verticalAlign: VerticalAlign.CENTER, children: [new Paragraph({ alignment: align, spacing: { after: 0 }, children: runs(t, { italics: true }) })] });
  const tr = rows.map((r, i) => new TableRow({ children: [
    mk("", side), mk(i === 1 ? `${label} =` : "", lw, nb, AlignmentType.RIGHT),
    mk(r[0], cw, { ...nb, left }), mk(r[1], cw), mk(r[2], cw, { ...nb, right: left }),
    mk(i === 1 ? `(${chapter}.${eqN})` : "", nw + side, nb, AlignmentType.RIGHT)] }));
  body.push(new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [side, lw, cw, cw, cw, nw + side], rows: tr }));
  body.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
  return `(${chapter}.${eqN})`;
}
const blank = () => body.push(new Paragraph({ children: [] }));
const center = (t, size = SZ, bold = false, after = 80) => body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after },
  children: [new TextRun({ text: t, font: FONT, size, bold })] }));

// =========================================================================================
// TRANG BÌA
center("[TÊN TRƯỜNG ĐẠI HỌC]", 28, true, 40);
center("[TÊN KHOA / VIỆN]", 26, true, 40);
center("──────────────", 26, false, 1400);
center("BÁO CÁO BÀI TẬP LỚN", 36, true, 120);
center("MÔN HỌC: XỬ LÝ ẢNH", 30, true, 900);
center("ĐỀ TÀI", 26, true, 120);
center("NHẬN DẠNG APRILTAG VÀ XÁC ĐỊNH VỊ TRÍ, HƯỚNG", 32, true, 60);
center("TRONG KHÔNG GIAN BẰNG CAMERA INTEL REALSENSE D435i", 32, true, 60);
center("KẾT HỢP MẠNG CNN VÀ XỬ LÝ ẢNH", 32, true, 1500);
const info = [["Giảng viên hướng dẫn", "[Học hàm, học vị, họ tên]"], ["Sinh viên thực hiện", "[Họ và tên]"], ["Mã số sinh viên", "[MSSV]"], ["Lớp", "[Lớp / mã lớp học phần]"]];
for (const [k, v] of info) body.push(new Paragraph({ indent: { left: 2400 }, spacing: { after: 80 },
  tabStops: [{ type: TabStopType.LEFT, position: 5200 }], children: [new TextRun({ text: `${k}:`, font: FONT, size: SZ, bold: true }), new TextRun({ text: `\t${v}`, font: FONT, size: SZ })] }));
body.push(new Paragraph({ spacing: { before: 1800 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "[Địa điểm], tháng 10 năm 2026", font: FONT, size: SZ, italics: true })] }));

// LỜI NÓI ĐẦU
H1plain("Lời nói đầu", false);
P("Fiducial marker (vật đánh dấu chuẩn) là những mẫu hình phẳng được thiết kế để máy dễ nhận ra và đo đạc. Trong đó AprilTag là họ marker được dùng rộng rãi trong robot, thực tế tăng cường và định vị trong nhà nhờ khả năng mã hoá ID kèm sửa lỗi và cho phép tính được vị trí, hướng của vật trong không gian chỉ từ một camera.");
P("Báo cáo này trình bày toàn bộ quá trình xây dựng một hệ thống nhận dạng AprilTag và xác định tư thế 3D dùng camera Intel RealSense D435i: từ hiệu chuẩn camera, xây dựng bảng mã, thu thập dữ liệu thật và sinh dữ liệu tổng hợp, huấn luyện mạng nơ-ron tích chập (CNN), đến kết hợp CNN với các kỹ thuật xử lý ảnh cổ điển để đạt độ chính xác dưới một điểm ảnh. Bên cạnh kết quả cuối cùng, báo cáo cũng trình bày các thí nghiệm không thành công (một mô hình duy nhất cho 238 lớp) và những phát hiện rút ra từ chúng, vì đó chính là cơ sở cho thiết kế cuối cùng.");
P("Em xin chân thành cảm ơn [giảng viên hướng dẫn] đã hướng dẫn và tạo điều kiện để em thực hiện đề tài này. Do thời gian và kiến thức còn hạn chế, báo cáo không tránh khỏi thiếu sót; em rất mong nhận được ý kiến góp ý của thầy/cô.");

// MỤC LỤC
H1plain("Mục lục", false);
const TOC_AT = body.length;   // mục lục tĩnh được chèn vào đây ở cuối

// TỪ VIẾT TẮT
H1plain("Danh mục từ viết tắt");
tabPrefix = "";
table(["Viết tắt", "Tiếng Anh", "Giải thích"], [
  ["CNN", "Convolutional Neural Network", "Mạng nơ-ron tích chập"],
  ["YOLO", "You Only Look Once", "Họ mạng phát hiện đối tượng một giai đoạn"],
  ["PnP", "Perspective-n-Point", "Bài toán tính tư thế camera từ n cặp điểm 2D–3D"],
  ["IPPE", "Infinitesimal Plane-based Pose Estimation", "Phương pháp giải PnP cho vật phẳng"],
  ["RMS", "Root Mean Square", "Căn bậc hai trung bình bình phương"],
  ["mAP", "mean Average Precision", "Độ chính xác trung bình (chỉ số phát hiện đối tượng)"],
  ["BN", "Batch Normalization", "Chuẩn hoá theo lô"],
  ["FC", "Fully Connected", "Lớp kết nối đầy đủ"],
  ["ID", "Identifier", "Mã định danh của tag trong một họ"],
  ["COCO", "Common Objects in Context", "Bộ dữ liệu ảnh công khai (dùng làm ảnh nền)"],
  ["VRAM", "Video RAM", "Bộ nhớ của card đồ hoạ (GPU)"],
  ["px", "pixel", "Điểm ảnh"],
], [1.1, 3.0, 4.2], "Các từ viết tắt dùng trong báo cáo");

// =========================================================================================
H1("Giới thiệu");
H2("1.1. Đặt vấn đề");
P("Trong nhiều ứng dụng robot và thị giác máy, ta cần biết chính xác một vật đang ở đâu và quay theo hướng nào so với camera: robot tự hành cần định vị trạm sạc, cánh tay robot cần biết vị trí chi tiết cần gắp, hệ thống thực tế tăng cường cần đặt vật thể ảo đúng chỗ. Gắn lên vật một AprilTag — một mẫu ô vuông đen trắng mã hoá một ID — biến bài toán khó \"nhận ra vật bất kỳ\" thành bài toán dễ kiểm soát hơn: tìm tag, đọc ID và tính tư thế từ 4 góc của tag.");
P("Đề tài đặt ra yêu cầu xây dựng một hệ thống hoàn chỉnh dùng camera Intel RealSense D435i, có sử dụng mô hình học máy được huấn luyện, đáp ứng ba yêu cầu của bài tập lớn.");
H2("1.2. Mục tiêu và yêu cầu");
table(["Yêu cầu của đề bài", "Cụ thể trong dự án"], [
  ["1. Nhận dạng đối tượng", "Xác định họ tag (6 họ) và ID (0–39) của từng tag trong ảnh"],
  ["2. Phát hiện vị trí của vật trên ảnh", "Khung bao và 4 góc tag, chính xác dưới một điểm ảnh"],
  ["3. Xác định toạ độ và hướng trong không gian", "X, Y, Z (so với camera) và các góc roll, pitch, yaw"],
], [3, 5], "Ánh xạ yêu cầu đề bài sang hệ thống");
H2("1.3. Phạm vi");
bullets([
  "**Họ tag:** 6 họ — `tag36h11` (họ cổ điển) và 5 họ AprilTag 3: `tagCircle21h7`, `tagCircle49h12`, `tagCustom48h12`, `tagStandard41h12`, `tagStandard52h13`. Hai họ `tag16h5` và `tag25h9` được loại khỏi phạm vi.",
  "**ID:** 40 ID đầu tiên của mỗi họ (0–39; riêng `tagCircle21h7` chỉ có 38 mã) — tổng cộng 238 lớp (họ, ID).",
  "**Tag in thực tế:** ID 0–15 (`tagCircle49h12`: 0–11), giấy Letter. Họ cổ điển có cạnh chuẩn 40 mm, các họ AprilTag 3 có cạnh chuẩn 20 mm.",
  "**Camera:** Intel RealSense D435i, luồng màu 1280×720; do kết nối USB 2.1 nên tối đa 15 khung hình/giây.",
  "**Phần cứng tính toán:** laptop có GPU NVIDIA RTX 500 Ada (4 GB VRAM).",
]);
H2("1.4. Đóng góp chính");
bullets([
  "Hệ thống **hai giai đoạn**: CNN (YOLO11n-pose) tìm tag và nhận họ; xử lý ảnh cổ điển tìm lại tứ giác và tinh chỉnh góc tới mức dưới pixel; bảng mã Hamming đọc ID và hướng; PnP tính tư thế 3D. Trên 60 tag thật: nhận đúng 100% họ + ID, sai số góc trung vị 0,40 px.",
  "Thí nghiệm so sánh **một mô hình 238 lớp** (đúng 3,7% trên ảnh thật) với hệ hai giai đoạn, và phân tích nguyên nhân thất bại — trong đó có phát hiện **keypoint bị xoay lệch** do tính đối xứng 4 hướng của khung tag.",
  "Một **CNN tự thiết kế đọc ID** từ ảnh tag đã nắn thẳng (2,45 triệu tham số), so sánh với bảng mã Hamming.",
  "**Dữ liệu huấn luyện tổng hợp có nhãn tự động** (20.000 ảnh, 111.223 tag) đặt tag trong không gian 3D bằng thông số camera đã hiệu chuẩn, kết hợp ảnh nền thật và COCO.",
  "Các **công cụ có hướng dẫn** cho hiệu chuẩn camera và cho thu thập dữ liệu thật tự gán nhãn; cùng với các lỗi và quy ước được phát hiện, kiểm chứng trong quá trình làm (lệch 0,5 px giữa hai quy ước toạ độ, `cv2.aruco` lưu tag xoay 180°…).",
]);
H2("1.5. Bố cục báo cáo");
P("Chương 2 trình bày cơ sở lý thuyết. Chương 3 mô tả thiết kế hệ thống và từng khối. Chương 4 trình bày các thí nghiệm và kết quả. Chương 5 đánh giá, thảo luận ưu điểm và hạn chế. Chương 6 kết luận và nêu hướng phát triển.");

// =========================================================================================
H1("Cơ sở lý thuyết");
H2("2.1. Mô hình camera pinhole");
P(`Mô hình pinhole (camera lỗ kim) mô tả phép chiếu một điểm 3D P = (X, Y, Z), biểu diễn trong hệ toạ độ camera (trục Z hướng theo hướng nhìn), thành điểm ảnh p = (u, v) (${nextFig()}):`);
eq("u = fx · X / Z + cx ,     v = fy · Y / Z + cy");
P("Viết gọn dưới dạng toạ độ thuần nhất, phép chiếu là [u, v, 1]ᵀ ∼ K · [X/Z, Y/Z, 1]ᵀ với **ma trận nội** K:", { noIndent: false });
matrix("K", [["fx", "0", "cx"], ["0", "fy", "cy"], ["0", "0", "1"]]);
P("Trong đó fx, fy là tiêu cự tính bằng điểm ảnh, (cx, cy) là điểm chính — giao của trục quang học với mặt phẳng ảnh. Một hệ quả trực quan: tag rộng s (mét) đặt cách camera Z sẽ rộng khoảng fx·s/Z điểm ảnh. Bài toán PnP (mục 2.6) chính là làm ngược phép chiếu này, nên độ chính xác của K quyết định độ chính xác toạ độ 3D.");
figure("f02_pinhole.png", "Mô hình camera pinhole (trái) và hai dạng méo ống kính xuyên tâm (phải)");
H2("2.2. Méo ống kính Brown–Conrady");
P("Thấu kính thật làm đường thẳng bị cong, rõ nhất ở mép ảnh. Mô hình Brown–Conrady mô tả điểm (x, y) đã chuẩn hoá bị dịch chuyển bởi méo xuyên tâm (k₁, k₂, k₃) và méo tiếp tuyến (p₁, p₂), với r² = x² + y²:");
eq("x' = x(1 + k₁r² + k₂r⁴ + k₃r⁶) + 2p₁xy + p₂(r² + 2x²)");
eq("y' = y(1 + k₁r² + k₂r⁴ + k₃r⁶) + p₁(r² + 2y²) + 2p₂xy");
P("Méo xuyên tâm tạo dạng thùng (barrel) hoặc gối (pincushion); méo tiếp tuyến do thấu kính lắp hơi lệch so với cảm biến. Năm hệ số này cùng K được xác định ở bước hiệu chuẩn.");
H2("2.3. Hiệu chuẩn camera theo phương pháp Zhang");
P("Phương pháp Zhang [1] dùng một mẫu phẳng đã biết kích thước (bàn cờ) chụp ở nhiều tư thế. Mỗi ảnh cho một homography giữa mặt phẳng bàn cờ và ảnh; từ nhiều homography giải được K, sau đó tối ưu phi tuyến (Levenberg–Marquardt) đồng thời K, hệ số méo và tư thế từng ảnh để cực tiểu sai số chiếu lại. Chất lượng được đo bằng **RMS chiếu lại** (px): căn bậc hai trung bình bình phương khoảng cách giữa góc bàn cờ phát hiện được và góc chiếu lại từ mô hình. Để các tham số xác định tốt, ảnh cần phủ khắp khung hình (méo mạnh nhất ở mép) và bàn cờ cần nghiêng nhiều hướng.");
H2("2.4. AprilTag");
H3("2.4.1. Cấu trúc và khoảng cách Hamming");
P("Mỗi AprilTag là một lưới bit đen/trắng nằm trong khung đen. Mã của một họ được chọn sao cho **khoảng cách Hamming nhỏ nhất** h giữa hai mã bất kỳ — kể cả khi xoay 90°, 180°, 270° — là lớn. Nhờ đó bộ giải mã sửa được tối đa ⌊(h−1)/2⌋ bit sai mà không nhầm sang mã khác, đồng thời từ chối những vùng ảnh ngẫu nhiên không khớp mã nào. Tên họ cho biết số bit và h, ví dụ `tag36h11` có 36 bit và h = 11 [2, 3].");
H3("2.4.2. Họ cổ điển và họ AprilTag 3 \"đảo viền\"");
P(`Ở họ cổ điển (tag36h11) toàn bộ bit nằm trong khung đen, và kích thước tag là **cạnh ngoài của khung đen**. Các họ AprilTag 3 [4] có cấu trúc "đảo viền" (reversed border): một phần bit nằm **bên ngoài** khung đen, nên mép ngoài lồi lõm; cạnh chuẩn để tính kích thước và tư thế là **cạnh trong của khung đen** (ranh giới khung đen – vòng trắng bên trong). ${nextFig()} minh hoạ sáu họ dùng trong đề tài, viền chuẩn tô màu cam.`);
figure("f03_families.png", "Sáu họ tag trong đề tài (ID 3), viền chuẩn — dùng để tính kích thước và tư thế — tô màu cam");
P("Một hệ quả quan trọng: không thể nhận họ chỉ bằng kích thước lưới, vì nhiều họ có cùng cấu trúc (tagStandard41h12 và tagCircle21h7 đều rộng 9 ô; tagCustom48h12 và tagStandard52h13 đều rộng 10 ô). Bộ giải mã phải thử mọi họ cùng cấu trúc và chọn họ khớp với ít bit sai nhất.");
H2("2.5. Homography");
P("Ảnh của một mặt phẳng qua camera pinhole liên hệ với chính mặt phẳng đó bằng một phép biến đổi xạ ảnh 3×3, gọi là homography H (8 bậc tự do), xác định được từ 4 cặp điểm tương ứng. Trong đề tài, homography từ 4 góc tag được dùng để **nắn thẳng** tag về lưới chuẩn, từ đó lấy mẫu cường độ tại tâm từng ô bit.");
H2("2.6. Bài toán PnP và ước lượng tư thế vật phẳng");
P("Cho n điểm 3D đã biết trong hệ toạ độ vật và hình chiếu 2D của chúng, bài toán Perspective-n-Point tìm phép quay R và tịnh tiến t từ hệ vật sang hệ camera. Với tag vuông cạnh s, 4 góc có toạ độ (±s/2, ±s/2, 0). Đề tài dùng **IPPE** [5] — phương pháp giải tích dành cho vật phẳng, trả về **hai nghiệm**. Hai nghiệm này phản ánh hiện tượng **nhập nhằng tư thế** của vật phẳng: khi tag nhỏ, ở xa hoặc gần như nhìn thẳng, hai tư thế đối xứng cho ảnh gần như giống nhau. Nghiệm được chọn là nghiệm có sai số chiếu lại nhỏ hơn; khi tỉ số sai số hai nghiệm dưới 1,5 thì đánh dấu là nhập nhằng.");
P("Hướng của tag được biểu diễn bằng ba góc Euler theo quy ước R = Rz(roll) · Ry(yaw) · Rx(pitch): roll là xoay quanh trục quang học (tag xoay trong mặt phẳng ảnh), pitch là nghiêng quanh trục ngang, yaw là nghiêng quanh trục dọc. Khi tag đứng thẳng và nhìn thẳng vào camera thì R = I và ba góc đều bằng 0.");
H2("2.7. Mạng nơ-ron tích chập và YOLO11-pose");
P("CNN học đặc trưng ảnh qua các lớp tích chập (conv) với bộ lọc nhỏ, chuẩn hoá theo lô (BN) [11], hàm kích hoạt phi tuyến (ReLU/SiLU) và lấy mẫu xuống (pooling/stride). Các lớp đầu học cạnh, góc; các lớp sâu học mẫu hình phức tạp hơn.");
P("YOLO11-pose [8] là mạng phát hiện một giai đoạn gồm ba phần: **backbone** (các khối C3k2, SPPF, C2PSA) trích đặc trưng ở ba tỉ lệ; **neck** (FPN + PAN) kết hợp đặc trưng các tỉ lệ; **head** không dùng anchor, với mỗi đối tượng dự đoán lớp, khung bao và toạ độ các keypoint. Trong đề tài, 4 keypoint là 4 góc viền chuẩn của tag theo thứ tự cố định (trái-dưới, phải-dưới, phải-trên, trái-trên khi tag đứng thẳng). Bản nano của mô hình đã huấn luyện có khoảng 2,66 triệu tham số.");
H2("2.8. Dữ liệu tổng hợp và ngẫu nhiên hoá miền");
P("Gán nhãn tay hàng chục nghìn tag (cả 4 góc) là không khả thi. Thay vào đó, đề tài sinh ảnh tổng hợp: ảnh tag được tạo từ bảng mã rồi chiếu vào ảnh nền nên nhãn chính xác tuyệt đối. Để mô hình huấn luyện trên ảnh tổng hợp vẫn chạy được trên ảnh thật, kỹ thuật **ngẫu nhiên hoá miền** (domain randomization) [6] cho mô hình thấy rất nhiều nền, ánh sáng, độ nhoè, nhiễu khác nhau, đến mức nó không thể dựa vào nền mà buộc phải học đặc trưng của chính tag.");

// =========================================================================================
H1("Thiết kế hệ thống");
H2("3.1. Tổng quan");
P(`${nextFig()} trình bày sơ đồ hệ thống. Ảnh từ camera đi qua **giai đoạn 1** — mạng YOLO11n-pose tìm vùng chứa tag, nhận họ và cho 4 góc thô. Khối **xử lý ảnh** tìm lại tứ giác trong vùng YOLO nếu cần và tinh chỉnh 4 góc tới mức dưới pixel. **Giai đoạn 2** nắn thẳng tag và đọc ID bằng bảng mã Hamming (thí nghiệm so sánh: đọc ID bằng CNN). Cuối cùng, **PnP** tính vị trí và hướng 3D.`);
figure("f01_pipeline.png", "Sơ đồ hệ thống hai giai đoạn và ánh xạ tới ba yêu cầu của đề bài (YC)");
P("Thiết kế hai giai đoạn được chọn sau khi thí nghiệm một mô hình duy nhất cho 238 lớp thất bại (mục 4.4): CNN làm tốt việc **tìm tag và nhận họ** — những đặc điểm nhìn thấy ở mức tổng thể — nhưng không đọc nổi từng bit để phân biệt ID, và đoán góc chỉ chính xác khoảng ±3–6 px. Các việc cần độ chính xác cao được giao cho xử lý ảnh và bảng mã.");
H2("3.2. Phần cứng và phần mềm");
table(["Thành phần", "Chi tiết"], [
  ["Camera", "Intel RealSense D435i, luồng màu 1280×720, 15 fps (USB 2.1)"],
  ["Máy tính", "Laptop, CPU 22 luồng, RAM 30 GB, GPU NVIDIA RTX 500 Ada 4 GB (chế độ PRIME on-demand)"],
  ["Ngôn ngữ, môi trường", "Python 3.10 (conda env imgprocess)"],
  ["Thư viện chính", "OpenCV 5.0, NumPy 2.2, PyTorch 2.14 (CUDA), Ultralytics 8.4, pyrealsense2 2.58, pupil-apriltags 1.0.4"],
], [2.2, 6], "Phần cứng và phần mềm sử dụng");
H2("3.3. Hiệu chuẩn camera có hướng dẫn");
P(`Bàn cờ 9×6 ô (8×5 góc trong), cạnh ô 20 mm. Để người chụp biết đã chụp đủ và đúng hay chưa, đề tài xây dựng **giao diện chụp có hướng dẫn** (${nextFig()}): chương trình đo vị trí, kích thước, độ nghiêng và góc xoay của bàn cờ theo thời gian thực, so với danh sách 16 tư thế cần chụp (giữa ảnh, gần, xa, 4 góc ảnh, 4 mép ảnh, nghiêng 4 hướng trên 25°, xoay chéo 45°) và **tự chụp** khi bàn cờ đứng yên ở một tư thế còn thiếu. Vùng ảnh đã được phủ tô màu xanh để thấy chỗ còn trống. Sau khi hiệu chuẩn, chương trình lặp loại bỏ ảnh có sai số lớn hơn 2 lần trung vị.`);
figure("f04_calib_guide.png", "Giao diện chụp hiệu chuẩn có hướng dẫn (minh hoạ trên ảnh dựng): danh sách 16 tư thế, lưới 3×3, vùng đã phủ, thanh \"giữ yên\"");
H2("3.4. Thu thập dữ liệu thật và tự gán nhãn");
P(`Tag được sinh từ bảng mã chính thức của AprilRobotics và in ra. Ảnh thật được chụp bằng công cụ \`capture_tags\` (${nextFig()}): công cụ chạy thư viện AprilTag chính thức trên từng khung hình, hiển thị tag nhận được, mũi tên hướng "lên" của tag, khoảng cách, góc xoay và độ nghiêng; khi bấm lưu, ảnh gốc và **nhãn JSON** (họ, ID, 4 góc, khoảng cách) được ghi cùng lúc — không cần gán nhãn tay.`);
figure("f06_capture_tool.png", "Công cụ chụp ảnh có tag và tự gán nhãn (minh hoạ trên ảnh tổng hợp): mũi tên vàng là hướng \"lên\" của tag, bảng bên phải đếm số tag theo họ và khoảng cách");
P("Trong quá trình tích hợp thư viện chính thức (pupil-apriltags), đề tài phát hiện và xử lý một số vấn đề — đều được kiểm chứng bằng thí nghiệm:");
bullets([
  "Lớp Python của thư viện chỉ nhận **một họ cho mỗi bộ phát hiện**, dù khai báo nhiều họ → gọi trực tiếp thư viện C để đưa cả 6 họ vào một bộ phát hiện.",
  "Thư viện dựng bảng tra sửa lỗi cho **toàn bộ** mã của họ; với các họ hàng chục nghìn mã, bộ nhớ lên tới **29 GB** và tiến trình bị hệ điều hành dừng. Giới hạn bảng mã còn đúng 40 ID dùng trong đề tài → **136 MB**.",
  "Toạ độ góc của thư viện lệch **+0,5 px** so với quy ước OpenCV (đo trên ảnh tổng hợp: +0,504 / +0,518 px) → đã hiệu chỉnh để mọi khối dùng chung một quy ước.",
  "Phần lõi của `tagCircle49h12#0` trùng mã `tagCircle21h7#16` (hai họ cùng viền chuẩn 5 ô) → khi hai họ cùng nhận một vị trí, giữ họ có h lớn hơn.",
  "Ngưỡng độ tin cậy giải mã 20 để loại nhận nhầm: tag thật đạt 41–66, trường hợp nhận nhầm trên màn hình máy tính chỉ đạt 1,1.",
]);
H2("3.5. Sinh dữ liệu tổng hợp");
P(`Mỗi ảnh tổng hợp (${nextFig()}) gồm: một ảnh nền chọn ngẫu nhiên (40% ảnh nền chụp bằng D435i, 40% ảnh COCO [7], 20% hoa văn tự sinh dễ gây nhầm như ô kẻ, sọc, chữ); 1–6 tag thật dán trên "tấm giấy/bìa" như tag in thực tế; 0–3 **tag giả** (lưới bit ngẫu nhiên, không có nhãn) để mô hình học không nhận nhầm. Tag được đặt trong không gian 3D (cách camera 0,2–1,4 m, xoay 0–360°, nghiêng tới 70°) rồi chiếu bằng **K đã hiệu chuẩn** với kích thước thật của từng họ, nên kích thước và phối cảnh giống ảnh D435i thật. Sau đó ảnh được thêm ánh sáng không đều, bóng đổ, chói, nhoè (Gauss hoặc chuyển động), nhiễu cảm biến, che khuất tới 20% và nén JPEG.`);
figure("f07_synth.jpg", "Ảnh tổng hợp mẫu với nhãn: khung xanh là viền chuẩn, chấm đỏ là góc 0; các tấm không có khung là tag giả");
H2("3.6. Giai đoạn 1: YOLO11n-pose tìm tag và nhận họ");
P("Mạng YOLO11n-pose được huấn luyện với 6 lớp (6 họ) và 4 keypoint, ảnh đầu vào thu về cạnh dài 960 px để giữ được tag nhỏ ở xa. Không lật ảnh khi tăng cường dữ liệu, vì tag bị lật gương không còn là tag hợp lệ. Đầu ra của giai đoạn này là vùng chứa tag, họ tag và 4 góc thô.");
H2("3.7. Tìm tứ giác và tinh chỉnh góc dưới pixel");
P("Góc từ YOLO được dùng làm điểm xuất phát. Khối tinh chỉnh xử lý từng cạnh của tứ giác: lấy mẫu 24 điểm dọc cạnh, tại mỗi điểm dò dọc pháp tuyến trong phạm vi ±0,45 ô bit để tìm vị trí biên đen/trắng mạnh nhất **đúng chiều** (họ cổ điển: từ ngoài vào là trắng → đen; họ đảo viền: đen → trắng), nội suy đỉnh dưới pixel bằng parabol qua ba điểm, khớp đường thẳng bằng hàm mất mát Huber, rồi lấy góc là giao của hai cạnh kề.");
P("Khi góc YOLO lệch quá xa (xem mục 4.5), hệ thống tìm lại tứ giác **bằng xử lý ảnh cổ điển ngay trong vùng YOLO**: lọc Gauss → ngưỡng thích nghi (cả tứ giác tối và tứ giác sáng, phục vụ hai kiểu viền) → tìm contour → xấp xỉ đa giác 4 đỉnh, lồi, các cạnh xấp xỉ bằng nhau và gần kích thước dự kiến.");
figure("f10_refine.png", "Tinh chỉnh góc trên ảnh thật: đỏ là 4 góc thô của YOLO, xanh là sau khi tinh chỉnh (phóng to 6 lần)");
H2("3.8. Giai đoạn 2: đọc ID");
H3("3.8.1. Bảng mã Hamming (cấu hình mặc định)");
P("Từ 4 góc, homography nắn tag về lưới total_width × total_width ô. Cường độ mỗi ô là trung bình 3×3 điểm ở 60% giữa ô (tránh biên). Ngưỡng nhị phân là trung điểm giữa cường độ các ô đen cố định (khung đen) và ô trắng cố định (viền trắng) — nhờ vậy thích nghi với ánh sáng của từng tag. Lưới bit đọc được so với bảng mã của họ ở 4 hướng xoay; nếu số bit sai không vượt giới hạn của họ và ID nằm trong danh sách dùng thì chấp nhận, đồng thời hướng xoay tìm được dùng để sắp lại thứ tự 4 góc. Hệ thống thử họ YOLO đoán trước, các họ khác sau.");
H3("3.8.2. CNN tự thiết kế đọc ID (thí nghiệm so sánh)");
P(`Mạng nhận ảnh tag đã nắn thẳng 64×64 (cùng 4 góc đã tinh chỉnh như nhánh Hamming, để so sánh công bằng) và có hai đầu ra: **lớp** (238 lớp họ:ID + 1 lớp "không phải tag", để loại tứ giác sai) và **hướng xoay** (4 lớp). Kiến trúc gồm 3 khối [conv3×3–BN–ReLU ×2 → maxpool] với 32, 64, 128 kênh, rồi lớp FC 256 (${nextFig()}). Mạng giữ đặc trưng không gian 8×8 tới lớp FC, không dùng global pooling, vì ID phụ thuộc **vị trí** của từng bit. Độ sáng và tương phản được chuẩn hoá cho từng ảnh ngay trong mạng.`);
figure("f11_cnn.png", "Kiến trúc CNN đọc ID tự thiết kế (2,45 triệu tham số)");
P(`Dữ liệu huấn luyện được cắt từ ảnh tổng hợp (${nextFig()}): mỗi tag cho một mẫu dương (thứ tự góc xoay ngẫu nhiên, góc lệch ngẫu nhiên khoảng 0,06 ô để mô phỏng sai số tinh chỉnh) và một mẫu âm (tứ giác sai cỡ 1–2 ô — đúng tình huống gặp khi tìm tứ giác); thêm một tứ giác ngẫu nhiên mỗi ảnh. Tổng cộng 231.732 mẫu huấn luyện và 11.714 mẫu kiểm tra.`);
figure("f12_cnn_crops.jpg", "Mẫu đầu vào của CNN: hàng trên là tag thật (kèm nhãn họ:ID và hướng r), hàng dưới có các mẫu \"không phải tag\"");
H2("3.9. Ước lượng tư thế và chạy thời gian thực");
P("Với mỗi tag đã có ID, kích thước thật lấy theo họ (40 mm hoặc 20 mm), PnP (IPPE) trên 4 góc đã tinh chỉnh cho R, t; từ đó tính X, Y, Z, khoảng cách và roll, pitch, yaw. Khi chạy thời gian thực, nghiệm nhập nhằng được chọn theo nghiệm gần với hướng ở khung trước, và tư thế được làm mượt bằng trung bình trượt hàm mũ (hướng được làm mượt trên ma trận quay rồi chiếu về ma trận quay hợp lệ bằng SVD).");
H2("3.10. Cấu hình mặc định và cấu trúc mã nguồn");
P("**Cấu hình mặc định: YOLO11n-pose (6 họ) + tinh chỉnh góc + bảng mã Hamming + PnP.** Bảng mã được chọn vì đạt kết quả tốt nhất trên ảnh thật (mục 4.7), không nhận nhầm, và có cơ sở lý thuyết rõ ràng. CNN đọc ID được giữ làm phương án so sánh (nhanh hơn) và có thể bật bằng tuỳ chọn `--reader cnn`.");
table(["Thư mục", "Tệp", "Vai trò"], [
  ["core/", "camera.py, dictionaries.py, pose.py", "Camera D435i; bảng mã 6 họ và so khớp Hamming; PnP"],
  ["calibration/", "calibrate.py, calib_guide.py", "Hiệu chuẩn Zhang, chụp có hướng dẫn"],
  ["dataset/", "make_tags.py, capture_tags.py, synth.py", "Sinh tag in; chụp ảnh thật tự gán nhãn; dữ liệu tổng hợp"],
  ["detection/", "official_detector.py, pipeline.py", "Thư viện chính thức (gán nhãn, mốc); hệ hai giai đoạn"],
  ["training/", "train.py, id_cnn.py", "Huấn luyện YOLO11-pose; CNN đọc ID"],
  ["evaluation/", "evaluate.py", "So sánh các phương pháp"],
  ["(gốc src/)", "app.py", "Ứng dụng thời gian thực"],
], [1.6, 3.2, 4.2], "Cấu trúc mã nguồn (thư mục src/)");

// =========================================================================================
H1("Thực nghiệm và kết quả");
H2("4.1. Hiệu chuẩn camera");
P(`Thông số nhà máy của luồng màu D435i: fx = 910,90; fy = 910,87; cx = 635,33; cy = 368,32 và **toàn bộ hệ số méo bằng 0**. Bàn cờ được chụp 29 ảnh bằng giao diện hướng dẫn (${nextFig()}); sau khi lọc ảnh xấu còn 24 ảnh mà vẫn đủ 16/16 tư thế.`);
figure("f16_calib_images.jpg", "Một số ảnh bàn cờ dùng để hiệu chuẩn");
table(["Thông số", "29 ảnh (ban đầu)", "24 ảnh (sau lọc)"], [
  ["RMS chiếu lại", "0,542 px", "**0,372 px**"],
  ["fx / fy", "900,44 / 902,41", "910,85 / 913,30"],
  ["cx / cy", "644,02 / 361,47", "641,34 / 364,01"],
  ["k₁, k₂, p₁, p₂, k₃", "0,205; −0,664; −0,0003; 0,0031; 0,638", "0,215; −0,694; 0,0008; 0,0023; 0,689"],
], [2.2, 3.5, 3.5], "Kết quả hiệu chuẩn trước và sau khi lọc ảnh xấu");
P("Bốn trong năm ảnh bị loại có cùng tư thế \"cạnh phải xa hơn, nghiêng trên 25°\" — giả thuyết là bàn cờ bị cong hoặc bị loá khi nghiêng theo hướng đó. Độ bất định của fx khoảng ±3 px (±0,35%), tương ứng sai số Z khoảng 1,7 mm ở 50 cm.");
P(`Để biết mô hình méo nào tốt nhất và so với thông số nhà máy, đề tài thực hiện **kiểm tra chéo**: hiệu chuẩn trên một nửa số ảnh, đo sai số chiếu lại trên nửa còn lại, lặp 10 lần (${nextFig()}).`);
figure("f05_calib_cv.png", "Kiểm tra chéo các mô hình hiệu chuẩn (trung bình ± độ lệch chuẩn qua 10 lần chia)", 0.8);
P("Mô hình 5 hệ số tự hiệu chuẩn cho sai số trên ảnh chưa thấy thấp nhất (0,550 px), **tốt hơn thông số nhà máy khoảng 25%** (0,715 px). Như vậy ống kính màu của D435i có méo thật, dù nhà máy báo các hệ số méo bằng 0. Các hệ số k₂, k₃ lớn và đổi dấu nhìn có vẻ đáng ngờ nhưng không phải quá khớp, vì vẫn cho sai số thấp nhất trên ảnh chưa thấy.");
H2("4.2. Kiểm chứng bảng mã và bộ gán nhãn");
bullets([
  "Bảng mã 6 họ (trích từ mã nguồn gốc AprilRobotics) **khớp 100%** với tag trong các tệp PDF đã in; giải mã ngược mọi ID ở 4 hướng xoay (hơn 47.000 lượt) không sai lần nào, kể cả giữa các họ cùng kích thước lưới.",
  "`cv2.aruco` lưu các họ AprilTag **xoay 180°** so với bản gốc (587/587 tag tag36h11 khớp sau khi xoay 180°) — cần lưu ý khi so sánh với OpenCV.",
  "Nhãn ảnh tổng hợp được đối chiếu với thư viện chính thức trên 300 ảnh: 1.387 tag khớp, **sai số góc trung vị 0,18 px**, không tag nào sai họ hoặc ID.",
]);
H2("4.3. Dữ liệu");
table(["Bộ dữ liệu", "Quy mô", "Ghi chú"], [
  ["Ảnh thật có tag", "13 ảnh, 60 tag", "Mỗi họ 10 lần, 3–4 ID/họ; 26 tag gần (< 50 cm), 34 tag xa (≥ 50 cm)"],
  ["Ảnh nền thật", "30 ảnh", "Không có tag; nhiều cảnh, nhiều mức sáng"],
  ["Ảnh nền COCO", "5.000 ảnh", "COCO val2017"],
  ["Ảnh tổng hợp", "20.000 train + 1.000 val", "111.223 tag, 238 lớp, mỗi lớp 385–529 mẫu"],
  ["Mẫu cho CNN đọc ID", "231.732 train + 11.714 val", "Cắt từ ảnh tổng hợp, gồm mẫu \"không phải tag\""],
], [2.4, 2.4, 4.4], "Các bộ dữ liệu");
H2("4.4. Thí nghiệm 1: một mô hình cho 238 lớp");
P("Thiết kế ban đầu dùng một mạng YOLO11-pose với 238 lớp (họ + ID) để trả lời đồng thời cả ba yêu cầu. Trước khi huấn luyện, tốc độ hai cỡ mô hình được đo trên GPU của máy:");
table(["", "YOLO11n-pose", "YOLO11s-pose"], [
  ["Tốc độ huấn luyện (ảnh 960, batch 4)", "34 ảnh/s", "22 ảnh/s"],
  ["VRAM", "3,1 GB", "2,8 GB"],
  ["Thời gian mỗi epoch (20.000 ảnh)", "~10 phút", "~16 phút"],
  ["Suy luận", "3,9 ms/ảnh", "7,5 ms/ảnh"],
], [3.6, 2.4, 2.4], "Đo tốc độ hai cỡ mô hình trên RTX 500 Ada 4 GB");
P(`Mô hình n được chọn và huấn luyện 30 epoch (4,73 giờ). Kết quả trên tập kiểm tra tổng hợp rất thấp: mAP50 khung bao 0,139 (${nextFig()}, nét cam). Phân tích tách riêng từng phần cho thấy rõ nguyên nhân:`);
figure("f08_train_curves.png", "Quá trình huấn luyện: mô hình 238 lớp (cam, 30 epoch) và mô hình 6 họ huấn luyện tiếp (xanh, 15 epoch)");
table(["Chỉ số (ngưỡng tin cậy 0,01)", "Ảnh tổng hợp (300 ảnh)", "Ảnh thật (13 ảnh)"], [
  ["Phát hiện được tag", "43,2%", "45,0%"],
  ["Đúng họ (trên tag phát hiện được)", "80,5%", "85,2%"],
  ["Đúng họ + ID", "10,5%", "**3,7%**"],
  ["Sai số 4 góc (trung vị)", "5,6 px", "6,6 px"],
], [3.8, 2.6, 2.6], "Phân tích mô hình 238 lớp");
P("Mô hình nhận **họ** khá tốt nhưng **không đọc nổi ID**: 238 lớp chỉ khác nhau vài bit, mỗi ô bit chỉ rộng 3–5 px trong khi đặc trưng của mạng có bước 8–32 px. Độ tin cậy bị chia cho 238 lớp nên vừa bỏ sót nhiều tag vừa nhận nhầm nhiều chỗ; và sai số góc ±6 px là quá thô cho PnP (mục 4.8). Đây là động lực chuyển sang thiết kế hai giai đoạn.");
H2("4.5. Thí nghiệm 2: hệ hai giai đoạn");
H3("4.5.1. Giai đoạn 1 — YOLO11n-pose 6 họ");
P("Nhãn 238 lớp được đổi thành 6 họ (không phải sinh lại ảnh), mô hình được huấn luyện tiếp từ trọng số của thí nghiệm 1 trong 15 epoch (1,75 giờ).");
table(["Cuối huấn luyện (val tổng hợp)", "238 lớp", "6 họ"], [
  ["mAP50 / mAP50-95 khung bao", "0,139 / 0,134", "**0,972 / 0,937**"],
  ["mAP50 / mAP50-95 keypoint", "0,109 / 0,078", "**0,884 / 0,806**"],
  ["Precision / Recall", "0,13 / 0,26", "**0,94 / 0,94**"],
], [3.8, 2.6, 2.6], "So sánh mô hình 238 lớp và 6 họ");
P("Trên ảnh thật (ngưỡng 0,25), giai đoạn 1 phát hiện 86,7% tag, đúng họ 98,1%, sai số góc trung vị 3,1 px, 8 phát hiện thừa; 10% số tag có thứ tự góc sai.");
H3("4.5.2. Phát hiện: keypoint bị xoay lệch");
P(`Khi khảo sát những tag mà hệ thống tưởng như YOLO "bỏ sót", hoá ra YOLO **có thấy** nhưng tứ giác dự đoán bị **xoay lệch 15–45°** so với tag thật (${nextFig()}). Nguyên nhân: khung ngoài của tag gần như đối xứng 4 hướng, muốn biết góc nào là "góc 0" phải đọc được bit bên trong; khi không chắc chắn, mạng hồi quy ra **trung bình của các hướng có thể**, tạo thành hình vuông xoay lệch. Đây là giới hạn của việc hồi quy keypoint có thứ tự cho vật đối xứng.`);
figure("f09_yolo_rotated.jpg", "Tứ giác YOLO dự đoán (đỏ, đánh số góc) so với góc thật (xanh) trên các tag bị sót: tứ giác bị xoay lệch");
H3("4.5.3. Giai đoạn 2 và đóng góp của từng khối");
table(["Ảnh thật (13 ảnh, 60 tag)", "Đúng họ+ID", "Nhận nhầm", "Góc trung vị / 90%", "Thời gian"], [
  ["Chỉ dùng góc YOLO", "55,0%", "0", "2,68 / 5,93 px", "15 ms"],
  ["+ tinh chỉnh góc", "76,7%", "0", "0,34 / 0,76 px", "39 ms"],
  ["+ thử nở/co tứ giác ±0,5…3 ô", "80,0%", "0", "0,34 / 0,79 px", "73 ms"],
  ["+ tìm tứ giác bằng contour trong vùng YOLO", "**100%**", "**0**", "**0,40 / 0,75 px**", "80 ms"],
], [3.6, 1.5, 1.3, 2.0, 1.2], "Đóng góp của từng khối trong giai đoạn 2 (đọc ID bằng Hamming)", { highlight: [3] });
P("Khối tìm tứ giác bằng contour giải quyết đúng vấn đề keypoint xoay lệch: YOLO chỉ cần cho biết **vùng** chứa tag và họ; hình dạng chính xác do xử lý ảnh tìm, hướng do bảng mã xác định. Trên 300 ảnh tổng hợp chưa dùng (1.592 tag, có tag xa tới 1,4 m, nhoè, bị che), hệ thống nhận đúng 84,2%, sai số góc trung vị 0,26 px; 1.101 tứ giác lấy từ YOLO và 240 từ contour.");
H2("4.6. CNN đọc ID");
P("CNN được huấn luyện 12 epoch (AdamW, lịch OneCycle, khoảng 27 phút). Trên tập kiểm tra tổng hợp: **đúng lớp 98,97%, đúng hướng 99,29%, loại đúng \"không phải tag\" 99,94%**.");
H2("4.7. So sánh tổng hợp các phương pháp");
P(`Bốn phương pháp được chạy trên cùng 60 tag thật bằng script đánh giá (\`src/evaluation/evaluate.py\`). Một tag được tính là đúng khi đúng họ + ID và tứ giác trùng nhãn. Sai số khoảng cách và hướng được tính so với PnP trên góc nhãn.`);
table(["Phương pháp", "Đúng họ+ID", "Gần / Xa", "Sai / Thừa", "Góc trung vị / 90%", "Lệch k.cách", "Lệch hướng", "ms/ảnh"], [
  ["Thư viện chính thức*", "100%", "100 / 100%", "0 / 0", "—", "—", "—", "18"],
  ["1 mô hình 238 lớp", "6,7%", "11,5 / 2,9%", "29 / 140", "10,4 / 30,6 px", "48 mm", "31°", "9"],
  ["**2 giai đoạn + Hamming**", "**100%**", "100 / 100%", "**0 / 0**", "**0,40 / 0,75 px**", "**0,9 mm**", "**2,1°**", "73"],
  ["2 giai đoạn + CNN", "95,0%", "96,2 / 94,1%", "1 / 2", "0,41 / 4,8 px", "1,0 mm", "2,2°", "**47**"],
], [2.5, 1.2, 1.4, 1.1, 1.7, 1.1, 1.0, 0.9], "So sánh các phương pháp trên 60 tag thật", {
  highlight: [2], note: "* Nhãn ảnh thật do chính thư viện chính thức tạo nên các cột sai số của nó bằng 0 theo định nghĩa." });
figure("f14_compare.png", "Tỉ lệ nhận đúng và thời gian xử lý của các phương pháp", 0.8);
P("Hệ hai giai đoạn với bảng mã Hamming đạt kết quả tốt nhất. CNN đọc ID nhanh hơn (một lần chạy mạng thay vì lấy mẫu và so khớp) nhưng sai 3 tag trên ảnh thật dù đạt 99% trên dữ liệu tổng hợp — cho thấy **khoảng cách giữa dữ liệu tổng hợp và thật** ảnh hưởng tới CNN nhiều hơn tới bảng mã (bảng mã chỉ cần phân biệt ô đen/trắng).");
H2("4.8. Độ chính xác của PnP (mô phỏng có đáp án)");
P(`Để định lượng ảnh hưởng của sai số góc tới tư thế 3D, đề tài mô phỏng 400 tư thế ngẫu nhiên (nghiêng tới 50°) cho mỗi cấu hình, chiếu 4 góc bằng K thật, cộng nhiễu Gauss vào góc rồi giải PnP (${nextTab()}, ${nextFig()}). Quy ước góc Euler cũng được kiểm tra: xoay 30° quanh từng trục cho đúng góc tương ứng.`);
table(["Cạnh tag", "Khoảng cách", "Nhiễu góc 0,4 px", "1 px", "3 px"], [
  ["40 mm", "30 cm", "0,7 mm / 0,8° / 4%", "1,9 mm / 1,9° / 9%", "4,9 mm / 7,3° / 23%"],
  ["40 mm", "60 cm", "2,7 mm / 1,6° / 9%", "7,4 mm / 5,3° / 34%", "23 mm / 19° / 66%"],
  ["40 mm", "100 cm", "7,2 mm / 3,8° / 36%", "20 mm / 15° / 60%", "58 mm / 29° / 92%"],
  ["20 mm", "30 cm", "1,4 mm / 1,6° / 13%", "3,4 mm / 5,4° / 34%", "11 mm / 20° / 64%"],
  ["20 mm", "60 cm", "5,1 mm / 5,3° / 46%", "13 mm / 14° / 80%", "48 mm / 34° / 92%"],
  ["20 mm", "100 cm", "15 mm / 11° / 86%", "38 mm / 26° / 95%", "137 mm / 43° / 98%"],
], [1.1, 1.3, 2.3, 2.3, 2.3], "Sai số vị trí (trung vị) / sai số hướng (trung vị) / tỉ lệ nhập nhằng theo cỡ tag, khoảng cách và nhiễu góc");
figure("f13_pnp_sim.png", "Sai số vị trí PnP theo khoảng cách và mức nhiễu góc (thang log)");
P("Ba kết luận: (1) **tinh chỉnh góc dưới pixel là bắt buộc** — với nhiễu 3 px (cỡ góc YOLO thô) sai số hướng lên 19–43°; (2) sai số tăng nhanh theo khoảng cách (xấp xỉ bình phương) và gấp khoảng đôi khi tag nhỏ đi một nửa; (3) với tag nhỏ ở xa, nhập nhằng tư thế chiếm đa số — đây là giới hạn vật lý của bài toán, không phải lỗi phần mềm.");
H2("4.9. Ứng dụng thời gian thực");
P(`Ứng dụng \`src/app.py\` đọc camera, chạy toàn bộ hệ thống và hiển thị cho mỗi tag: khung, họ#ID, trục toạ độ 3D, X Y Z (cm) và roll/pitch/yaw (${nextFig()}); kết quả có thể ghi ra tệp CSV. Thời gian xử lý trung bình khoảng 73 ms/ảnh (khoảng 13 khung/giây), xấp xỉ tốc độ 15 khung/giây của camera ở chế độ USB 2.`);
figure("f15_app.png", "Kết quả trên ảnh thật: các tag cách camera 24–32 cm; tag36h11 dựng nằm ngang cho roll ≈ +91°, Std52h13#2 dựng ngược cho roll ≈ −174°, tấm bìa bên trái xoay chéo cho yaw ≈ −48°");

// =========================================================================================
H1("Đánh giá và thảo luận");
H2("5.1. Ưu điểm");
bullets([
  "Đáp ứng đủ ba yêu cầu: nhận dạng họ + ID, vị trí trên ảnh (dưới pixel), toạ độ và hướng 3D.",
  "Kết hợp hợp lý giữa học sâu và xử lý ảnh: CNN làm việc nó làm tốt (tìm tag, nhận họ trong khung cảnh phức tạp), xử lý ảnh và bảng mã làm việc cần độ chính xác cao và có bảo đảm lý thuyết.",
  "Không cần gán nhãn tay: nhãn ảnh tổng hợp đúng tuyệt đối, nhãn ảnh thật được tạo tự động.",
  "Mọi lựa chọn thiết kế đều có thí nghiệm kiểm chứng (kiểm tra chéo hiệu chuẩn, thí nghiệm 238 lớp, đóng góp từng khối, mô phỏng PnP).",
]);
H2("5.2. Hạn chế");
bullets([
  "**Bộ ảnh thật nhỏ và đã được dùng để phát triển:** 13 ảnh / 60 tag đã được dùng để tìm lỗi và chỉnh phương pháp, nên kết quả 100% có thể lạc quan. Cần đánh giá lại trên một bộ ảnh độc lập (khác vị trí, góc nhìn, nguồn sáng).",
  "**Chưa kiểm chứng tư thế bằng đo đạc vật lý:** sai số khoảng cách và hướng ở mục 4.7 được tính so với PnP trên góc nhãn, chưa so với khoảng cách đo bằng thước hoặc ảnh độ sâu của D435i.",
  "**Nhãn ảnh thật phụ thuộc thư viện chính thức:** những tag thư viện không đọc được sẽ không có nhãn, nên bộ ảnh hiện tại thiên về ảnh rõ; trên bộ ảnh này thư viện chính thức (không dùng CNN) cũng đạt 100%, nên lợi ích của CNN trong điều kiện khó (xa, nhoè, tối) chưa được chứng minh.",
  "Chỉ nhận được các ID đã đưa vào hệ thống (0–39 mỗi họ).",
  "Camera chạy USB 2 nên chỉ 15 khung/giây; tag 20 mm khó đọc và PnP kém chính xác khi xa hơn khoảng 1 m.",
  "Keypoint của YOLO bị xoay lệch với vật đối xứng (mục 4.5.2) — hiện được khắc phục bằng xử lý ảnh, chưa sửa tận gốc trong mô hình.",
]);
H2("5.3. Thảo luận: khi nào CNN có giá trị?");
P("Trên ảnh rõ, gần, thư viện AprilTag chính thức — hoàn toàn dựa trên xử lý ảnh — đã đủ tốt. Giá trị của CNN trong hệ thống nằm ở chỗ: giới hạn vùng tìm kiếm trong khung cảnh nhiều vật thể giống tứ giác, và cho biết họ tag ngay ở bước phát hiện. Câu hỏi CNN có giúp đọc được những tag mà phương pháp cổ điển bỏ sót (xa, nhoè, thiếu sáng) hay không cần được trả lời bằng một bộ ảnh khó có nhãn — đây là thí nghiệm quan trọng nhất cần bổ sung.");

// =========================================================================================
H1("Kết luận và hướng phát triển");
H2("6.1. Kết luận");
P("Đề tài đã xây dựng hoàn chỉnh một hệ thống nhận dạng AprilTag và xác định tư thế 3D với camera Intel RealSense D435i, đáp ứng ba yêu cầu của bài tập lớn. Camera được hiệu chuẩn với RMS 0,37 px, tốt hơn thông số nhà máy khoảng 25%. Hệ thống hai giai đoạn — YOLO11n-pose tìm tag và nhận họ, xử lý ảnh tìm tứ giác và tinh chỉnh góc dưới pixel, bảng mã Hamming đọc ID, PnP tính tư thế — nhận đúng 60/60 tag thật với sai số góc trung vị 0,40 px, so với 3,7% của phương án một mô hình 238 lớp. Các thí nghiệm cho thấy rõ vai trò của từng khối và giới hạn của từng cách tiếp cận, trong đó nổi bật là hiện tượng keypoint xoay lệch và tầm quan trọng của độ chính xác dưới pixel đối với PnP.");
H2("6.2. Hướng phát triển");
bullets([
  "Đánh giá trên bộ ảnh độc lập và bộ ảnh khó; đo khoảng cách bằng thước ở 30/50/70/100 cm và so với độ sâu của D435i để kiểm chứng PnP.",
  "Huấn luyện lại YOLO với thứ tự keypoint theo vị trí trên ảnh (không theo hướng tag) để loại bỏ hiện tượng xoay lệch; để bảng mã xác định hướng.",
  "Kết hợp ảnh độ sâu của D435i để giải nhập nhằng tư thế và tăng độ chính xác khi tag ở xa.",
  "Kết nối USB 3 để đạt 30 khung/giây; thử ảnh đầu vào 1280 px hoặc mô hình cỡ s cho tag nhỏ ở xa.",
  "Hoàn thiện bộ phát hiện thuần xử lý ảnh tự cài đặt trên toàn ảnh làm mốc so sánh thứ hai bên cạnh thư viện chính thức.",
]);

// TÀI LIỆU THAM KHẢO
H1plain("Tài liệu tham khảo");
[
  "Z. Zhang, \"A flexible new technique for camera calibration,\" IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 22, no. 11, pp. 1330–1334, 2000.",
  "E. Olson, \"AprilTag: A robust and flexible visual fiducial system,\" in Proc. IEEE International Conference on Robotics and Automation (ICRA), 2011.",
  "J. Wang and E. Olson, \"AprilTag 2: Efficient and robust fiducial detection,\" in Proc. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2016.",
  "M. Krogius, A. Haggenmiller, and E. Olson, \"Flexible layouts for fiducial tags,\" in Proc. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2019.",
  "T. Collins and A. Bartoli, \"Infinitesimal plane-based pose estimation,\" International Journal of Computer Vision, vol. 109, no. 3, pp. 252–286, 2014.",
  "J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, and P. Abbeel, \"Domain randomization for transferring deep neural networks from simulation to the real world,\" in Proc. IEEE/RSJ IROS, 2017.",
  "T.-Y. Lin et al., \"Microsoft COCO: Common objects in context,\" in Proc. European Conference on Computer Vision (ECCV), 2014.",
  "G. Jocher, J. Qiu, Ultralytics YOLO11, 2024. https://github.com/ultralytics/ultralytics",
  "R. Hartley and A. Zisserman, Multiple View Geometry in Computer Vision, 2nd ed. Cambridge University Press, 2004.",
  "D. C. Brown, \"Decentering distortion of lenses,\" Photogrammetric Engineering, vol. 32, no. 3, pp. 444–462, 1966.",
  "S. Ioffe and C. Szegedy, \"Batch normalization: Accelerating deep network training by reducing internal covariate shift,\" in Proc. International Conference on Machine Learning (ICML), 2015.",
  "AprilRobotics, AprilTag library (mã nguồn bảng mã các họ tag). https://github.com/AprilRobotics/apriltag",
].forEach((t, i) => body.push(new Paragraph({ spacing: { after: 100, line: 300 }, indent: { left: 567, hanging: 567 },
  alignment: AlignmentType.JUSTIFIED, children: runs(`[${i + 1}]\t${t}`, { size: 24 }) })));

// PHỤ LỤC
H1plain("Phụ lục: Hướng dẫn chạy chương trình");
tabPrefix = "PL"; tabN = 0;
P("Mọi lệnh chạy từ thư mục gốc dự án, trong môi trường conda `imgprocess` (`conda activate imgprocess`):", { noIndent: true });
table(["Lệnh", "Chức năng"], [
  ["python3 -m src.core.camera", "Thử camera, đo FPS, chụp ảnh"],
  ["python3 -m src.calibration.calibrate", "Hiệu chuẩn camera (chụp có hướng dẫn)"],
  ["python3 -m src.calibration.calibrate --images --prune", "Hiệu chuẩn lại từ ảnh có sẵn, tự loại ảnh xấu"],
  ["python3 -m src.dataset.make_tags", "Sinh trang tag A4 để in"],
  ["python3 -m src.dataset.capture_tags --out <thư mục>", "Chụp ảnh thật có tag, tự gán nhãn"],
  ["python3 -m src.dataset.synth --n 20000 --val 1000", "Sinh dữ liệu tổng hợp"],
  ["python3 -m src.training.train", "Huấn luyện YOLO11n-pose (6 họ)"],
  ["python3 -m src.training.id_cnn --build --train", "Tạo dữ liệu và huấn luyện CNN đọc ID"],
  ["python3 -m src.evaluation.evaluate --data <thư mục>", "So sánh các phương pháp trên ảnh có nhãn"],
  ["python3 -m src.app [--reader cnn] [--log tệp.csv]", "Chạy thời gian thực (phím r: đổi Hamming/CNN)"],
], [4.6, 4.0], "Các lệnh chính của hệ thống");

// --- mục lục tĩnh (số trang lấy từ lượt render trước; lần đầu để "…") -------------------
// Tab căn phải + dấu chấm dẫn (tab thường thay vì PositionalTab để hiển thị đúng cả trong LibreOffice)
const tocParas = headings.map(([lvl, text]) => new Paragraph({
  indent: { left: (lvl - 1) * 400 }, spacing: { after: lvl === 1 ? 60 : 20, before: lvl === 1 ? 100 : 0, line: 276 },
  tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W, leader: "dot" }],
  children: [new TextRun({ text, font: FONT, size: lvl === 1 ? 24 : 23, bold: lvl === 1, italics: lvl === 3 }),
    new TextRun({ text: "\t" + String(tocPages[text] || "…"), font: FONT, size: 23, bold: lvl === 1 })] }));
body.splice(TOC_AT, 0, ...tocParas);
fs.writeFileSync(path.join(__dirname, "headings.json"), JSON.stringify(headings));

// =========================================================================================
const doc = new Document({
  creator: "[Họ và tên]", title: "Báo cáo bài tập lớn Xử lý ảnh — Nhận dạng AprilTag và xác định tư thế",
  styles: {
    default: { document: { run: { font: FONT, size: SZ } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 32, bold: true, color: "000000" }, paragraph: { outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true, color: "000000" }, paragraph: { outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: SZ, bold: true, italics: true, color: "000000" }, paragraph: { outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
  ] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1701, right: 1134 } }, titlePage: true },
    footers: {
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 22 })] })] }),
      first: new Footer({ children: [new Paragraph({ children: [] })] }),
    },
    children: body,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("Đã lưu", OUT, (buf.length / 1e6).toFixed(1), "MB"); });
