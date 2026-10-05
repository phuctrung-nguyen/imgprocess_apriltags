"""Giai đoạn 2 (b) — CNN đọc ID từ ảnh tag đã nắn thẳng (so sánh với bảng mã Hamming).

Đầu vào : ảnh xám 64x64 = lưới total_width x total_width của tag, nắn thẳng bằng 4 góc
          (cùng góc đã tinh chỉnh mà nhánh Hamming dùng -> so sánh công bằng).
Đầu ra  : lớp  = 238 (họ:ID) + 1 lớp "không phải tag" (tứ giác sai cỡ / tag giả / vùng nhiễu)
          hướng = 4 (số lần np.roll thứ tự góc để về đúng trái-dưới, phải-dưới, phải-trên, trái-trên)

Chạy:  python3 -m src.training.id_cnn --build     # cắt ảnh tag từ data/generated/synth -> data/generated/id_crops/{train,val}.npz
       python3 -m src.training.id_cnn --train     # train -> runs/id_cnn/best.pt

Mẫu "không phải tag" khi cắt dữ liệu:
  - đúng tag nhưng tứ giác nở/co 1-2 ô (giống khi thử nhiều cỡ / contour sai trong pipeline)
  - tứ giác ngẫu nhiên ở chỗ khác trong ảnh (nền, tag giả)
"""

import argparse
import time
import zlib
from multiprocessing import Pool

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from src.core.camera import ROOT
from src.core.dictionaries import FAMILY_NAMES, load_families

SYNTH = ROOT / "data" / "generated" / "synth"
CROPS = ROOT / "data" / "generated" / "id_crops"
RUN_DIR = ROOT / "runs" / "id_cnn"
SIZE = 64
CORNER_JITTER = 0.06      # độ lệch góc (đơn vị ô) khi cắt mẫu dương — mô phỏng sai số tinh chỉnh


# --- nắn thẳng ------------------------------------------------------------------------------
def rectify(gray, fam, corners, size=SIZE):
    """Cắt + nắn thẳng lưới total_width của tag thành ảnh size x size (corners: 4 góc viền chuẩn)."""
    b, w, n = fam.border_start, fam.width_at_border, fam.total_width
    src = np.asarray(corners, np.float32)
    dst = np.array([[b, b + w], [b + w, b + w], [b + w, b], [b, b]], np.float32) * (size / n)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(gray, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _grid_quad(fam, corners, k=0.0, jitter=0.0, rng=None):
    """Tứ giác viền chuẩn nở/co k ô, cộng nhiễu góc (đơn vị ô), giữ phối cảnh."""
    from src.detection.pipeline import grid_homography   # tránh import vòng
    b, w = fam.border_start, fam.width_at_border
    sq = np.array([[b - k, b + w + k], [b + w + k, b + w + k], [b + w + k, b - k], [b - k, b - k]], np.float64)
    if jitter and rng is not None:
        sq = sq + rng.normal(0, jitter, sq.shape)
    return cv2.perspectiveTransform(sq[None].astype(np.float32), grid_homography(fam, corners))[0]


# --- cắt dữ liệu ----------------------------------------------------------------------------
_CTX = {}


def _init():
    names = yaml.safe_load((SYNTH / "dataset.yaml").read_text())["names"]
    _CTX.update(names={int(i): n for i, n in names.items()}, families=load_families())


def _crops_from_image(path):
    """Mẫu từ 1 ảnh: mỗi tag 1 dương (xoay ngẫu nhiên) + 1 âm (sai cỡ) ; + 1 âm ngẫu nhiên / ảnh."""
    rng = np.random.default_rng(zlib.crc32(path.name.encode()))
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    xs, ys, rots = [], [], []
    lines = [l for l in (SYNTH / "labels" / path.parent.name / (path.stem + ".txt")).read_text().splitlines() if l]
    sides = []
    for line in lines:
        v = list(map(float, line.split()))
        cls = int(v[0])
        fam = _CTX["families"][_CTX["names"][cls].split(":")[0]]
        corners = np.array([[v[5 + 3 * k] * W, v[6 + 3 * k] * H] for k in range(4)])
        sides.append(np.linalg.norm(corners[1] - corners[0]))
        # dương: thứ tự góc bị xoay s bước -> nhãn hướng = (-s) % 4
        s = int(rng.integers(4))
        q = np.roll(_grid_quad(fam, corners, 0, CORNER_JITTER, rng), s, axis=0)
        xs.append(rectify(gray, fam, q)); ys.append(cls); rots.append((-s) % 4)
        # âm: cùng tag, tứ giác sai cỡ 1-2 ô (nở hoặc co)
        k = float(rng.choice([-2, -1.5, -1, 1, 1.5, 2]))
        q = np.roll(_grid_quad(fam, corners, k, CORNER_JITTER, rng), int(rng.integers(4)), axis=0)
        xs.append(rectify(gray, fam, q)); ys.append(-1); rots.append(0)
    # âm: tứ giác ngẫu nhiên (vuông, xoay, nghiêng nhẹ) ở chỗ bất kỳ
    side = float(np.median(sides)) if sides else 60.0
    fam = _CTX["families"][FAMILY_NAMES[int(rng.integers(len(FAMILY_NAMES)))]]
    c = rng.uniform([side, side], [W - side, H - side])
    a = rng.uniform(0, 2 * np.pi)
    sq = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], np.float64) * side / 2 * rng.uniform(0.6, 1.4)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = sq @ R.T + c + rng.normal(0, side * 0.05, (4, 2))
    xs.append(rectify(gray, fam, q)); ys.append(-1); rots.append(0)
    return np.array(xs, np.uint8), np.array(ys, np.int16), np.array(rots, np.int8)


def build(workers=8):
    CROPS.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        paths = sorted((SYNTH / "images" / split).glob("*.jpg"))
        X, Y, R = [], [], []
        with Pool(workers, initializer=_init) as pool:
            for x, y, r in tqdm(pool.imap(_crops_from_image, paths, chunksize=64), total=len(paths), desc=f"Cắt {split}"):
                X.append(x); Y.append(y); R.append(r)
        X, Y, R = np.concatenate(X), np.concatenate(Y), np.concatenate(R)
        np.savez(CROPS / f"{split}.npz", x=X, y=Y, rot=R)
        print(f"{split}: {len(X)} mẫu ({(Y >= 0).sum()} tag, {(Y < 0).sum()} không phải tag)")


# --- mạng -----------------------------------------------------------------------------------
class IdNet(nn.Module):
    """CNN nhỏ tự thiết kế: 3 khối [conv-BN-ReLU x2 -> maxpool] -> FC -> 2 đầu ra.

    64x64x1 -> 32x32x32 -> 16x16x64 -> 8x8x128 -> FC 256 -> lớp (n_classes + 1), hướng (4)
    Giữ đặc trưng không gian 8x8 đến lớp FC (không global pooling) vì ID phụ thuộc VỊ TRÍ từng bit.
    """

    def __init__(self, n_classes):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 8 * 8, 256), nn.ReLU(inplace=True))
        self.cls_head = nn.Linear(256, n_classes + 1)   # lớp cuối = "không phải tag"
        self.rot_head = nn.Linear(256, 4)

    def forward(self, x):
        # chuẩn hoá độ sáng / tương phản từng ảnh -> bớt phụ thuộc ánh sáng
        x = x.float()
        x = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True) + 1e-3)
        f = self.fc(self.features(x))
        return self.cls_head(f), self.rot_head(f)


def _load_split(split, n_classes):
    d = np.load(CROPS / f"{split}.npz")
    y = d["y"].astype(np.int64)
    y[y < 0] = n_classes                                   # chỉ số lớp "không phải tag"
    return torch.from_numpy(d["x"]).unsqueeze(1), torch.from_numpy(y), torch.from_numpy(d["rot"].astype(np.int64))


def _augment(x):
    """Tăng cường thêm trên GPU: tương phản/độ sáng, nhiễu, xoay ảnh 90° KHÔNG được (đổi nhãn hướng)."""
    x = x.float()
    b = x.shape[0]
    x = x * torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.6, 1.3) + torch.empty(b, 1, 1, 1, device=x.device).uniform_(-30, 30)
    x = x + torch.randn_like(x) * torch.empty(b, 1, 1, 1, device=x.device).uniform_(0, 10)
    return x.clamp(0, 255)


def train(epochs=12, batch=256, lr=2e-3):
    names = yaml.safe_load((SYNTH / "dataset.yaml").read_text())["names"]
    n_classes = len(names)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, Ytr, Rtr = _load_split("train", n_classes)
    Xva, Yva, Rva = _load_split("val", n_classes)
    print(f"train {len(Xtr)} mẫu, val {len(Xva)} mẫu, {n_classes} lớp + 1, thiết bị {dev}")

    model = IdNet(n_classes).to(dev)
    print(f"tham số: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} triệu")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(Xtr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    best, log = 0.0, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        t0, tot = time.time(), 0.0
        for i in tqdm(range(0, len(Xtr), batch), desc=f"epoch {ep}/{epochs}", leave=False):
            idx = perm[i:i + batch]
            x, y, r = _augment(Xtr[idx].to(dev)), Ytr[idx].to(dev), Rtr[idx].to(dev)
            lc, lr_ = model(x)
            pos = y < n_classes
            loss = F.cross_entropy(lc, y) + (F.cross_entropy(lr_[pos], r[pos]) if pos.any() else 0)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        m = evaluate(model, Xva, Yva, Rva, n_classes, dev)
        m.update(epoch=ep, loss=tot / len(Xtr), time=time.time() - t0)
        log.append(m)
        print(f"epoch {ep:2d}  loss {m['loss']:.3f} | val: đúng lớp (tag) {m['tag_acc']:.2%}  đúng hướng {m['rot_acc']:.2%}  "
              f"loại đúng 'không phải tag' {m['neg_acc']:.2%}  ({m['time']:.0f}s)")
        score = m["tag_acc"] + m["neg_acc"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "n_classes": n_classes, "names": names}, RUN_DIR / "best.pt")
    (RUN_DIR / "log.yaml").write_text(yaml.safe_dump(log, sort_keys=False))
    print("Đã lưu", (RUN_DIR / "best.pt").relative_to(ROOT))


@torch.no_grad()
def evaluate(model, X, Y, R, n_classes, dev, batch=1024):
    model.eval()
    pc, pr = [], []
    for i in range(0, len(X), batch):
        lc, lr_ = model(X[i:i + batch].to(dev))
        pc.append(lc.argmax(1).cpu()); pr.append(lr_.argmax(1).cpu())
    pc, pr = torch.cat(pc), torch.cat(pr)
    pos = Y < n_classes
    return {"tag_acc": float((pc[pos] == Y[pos]).float().mean()),
            "rot_acc": float((pr[pos] == R[pos]).float().mean()),
            "neg_acc": float((pc[~pos] == n_classes).float().mean())}


# --- dùng trong pipeline --------------------------------------------------------------------
class IdReader:
    """Đọc ID bằng CNN. read(...) trả dict (id, rotation, prob) hoặc None (không phải tag / không chắc)."""

    def __init__(self, path=RUN_DIR / "best.pt", min_prob=0.5, device=None):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = IdNet(ckpt["n_classes"]).to(self.dev).eval()
        self.model.load_state_dict(ckpt["model"])
        self.names = {int(i): n.split(":") for i, n in ckpt["names"].items()}
        self.n_classes = ckpt["n_classes"]
        self.min_prob = min_prob

    @torch.no_grad()
    def read(self, gray, fam, corners, allowed):
        x = torch.from_numpy(rectify(gray, fam, corners))[None, None].to(self.dev)
        lc, lr_ = self.model(x)
        p = F.softmax(lc, 1)[0]
        k = int(p.argmax())
        if k == self.n_classes or float(p[k]) < self.min_prob:
            return None
        family, tag_id = self.names[k][0], int(self.names[k][1])
        if family != fam.name or tag_id not in allowed:
            return None
        return {"id": tag_id, "rotation": int(lr_.argmax(1)), "prob": float(p[k]), "hamming": -1}


def main():
    ap = argparse.ArgumentParser(description="CNN đọc ID AprilTag")
    ap.add_argument("--build", action="store_true", help="cắt dữ liệu từ data/generated/synth")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    if args.build:
        build()
    if args.train:
        train(epochs=args.epochs)


if __name__ == "__main__":
    main()
