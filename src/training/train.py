"""Bước 7 — Train model YOLO-pose tìm tag: khung bao + 4 góc (keypoint) + lớp.

Hai cách đặt lớp (để so sánh trong báo cáo):
  --task family (mặc định, giai đoạn 1 của hệ 2 giai đoạn): 6 lớp = 6 họ. ID đọc ở giai đoạn 2
                 (bảng mã Hamming hoặc CNN, xem src/pipeline.py). Train tiếp từ model 238 lớp.
  --task id      (thí nghiệm 1 model duy nhất): 238 lớp = họ + ID. Kết quả (2026-10-03, 30 epoch,
                 ~4.7 giờ): phát hiện ~45%, đúng họ+ID ~4% trên ảnh thật -> lý do chuyển sang 2 giai đoạn.

Chạy:  python3 -m src.training.train                              # giai đoạn 1: 6 họ, 15 epoch (~2.5 giờ)
       python3 -m src.training.train --task id                    # thí nghiệm 238 lớp (đã chạy: runs/tag_pose)
       python3 -m src.training.train --resume --name fam_pose     # train tiếp nếu bị ngắt

Dữ liệu: data/generated/synth/ (tạo bởi python3 -m src.dataset.synth). Bộ nhãn 6 họ tạo tự động ở data/generated/synth_family/
(ảnh dùng chung qua hard link). Kết quả: runs/<name>/weights/best.pt

Không lật ngang/dọc ảnh khi train: tag bị lật gương không còn là tag hợp lệ (mã bit đổi).
Xoay ảnh thì được (thứ tự 4 góc vẫn đúng theo tag), nhưng dữ liệu tổng hợp đã xoay đủ góc nên tắt.
"""

import argparse
import os
import shutil

import yaml
from ultralytics import YOLO

from src.core.camera import ROOT
from src.core.dictionaries import FAMILY_NAMES

SYNTH = ROOT / "data" / "generated" / "synth"
SYNTH_FAMILY = ROOT / "data" / "generated" / "synth_family"
RUNS = ROOT / "runs"

TASKS = {
    #          dữ liệu                        model gốc                                  epoch  tên run
    "family": (SYNTH_FAMILY / "dataset.yaml", str(RUNS / "tag_pose" / "weights" / "best.pt"), 15, "fam_pose"),
    "id":     (SYNTH / "dataset.yaml",        str(ROOT / "weights" / "yolo11n-pose.pt"), 30, "tag_pose"),
}


def prepare_family_dataset():
    """data/generated/synth_family: ảnh = hard link tới data/generated/synth/images (không tốn thêm dung lượng),
    nhãn = lớp (họ+ID) -> chỉ số họ.

    Không dùng symlink: Ultralytics lần theo symlink về data/generated/synth/ rồi đọc nhầm nhãn 238 lớp.
    """
    src_yaml = yaml.safe_load((SYNTH / "dataset.yaml").read_text())
    to_family = {int(i): FAMILY_NAMES.index(name.split(":")[0]) for i, name in src_yaml["names"].items()}
    (SYNTH_FAMILY / "labels").mkdir(parents=True, exist_ok=True)
    if not (SYNTH_FAMILY / "images").exists():
        shutil.copytree(SYNTH / "images", SYNTH_FAMILY / "images", copy_function=os.link)
    for split in ("train", "val"):
        out = SYNTH_FAMILY / "labels" / split
        out.mkdir(exist_ok=True)
        for f in (SYNTH / "labels" / split).glob("*.txt"):
            lines = [l.split(" ", 1) for l in f.read_text().splitlines() if l]
            (out / f.name).write_text("".join(f"{to_family[int(c)]} {rest}\n" for c, rest in lines))
    data = dict(src_yaml, path=str(SYNTH_FAMILY), names=dict(enumerate(FAMILY_NAMES)))
    (SYNTH_FAMILY / "dataset.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


def main():
    ap = argparse.ArgumentParser(description="Train YOLO-pose cho AprilTag")
    ap.add_argument("--task", choices=TASKS, default="family")
    ap.add_argument("--model", help="model gốc (mặc định theo --task)")
    ap.add_argument("--imgsz", type=int, default=960, help="ảnh 1280x720 được thu về cạnh dài = imgsz")
    ap.add_argument("--epochs", type=int, help="mặc định theo --task")
    ap.add_argument("--batch", type=int, default=4, help="batch 8 hết VRAM ở 960 trên GPU 4 GB")
    ap.add_argument("--fraction", type=float, default=1.0, help="dùng một phần dữ liệu train (chạy thử)")
    ap.add_argument("--name", help="tên run (mặc định theo --task)")
    ap.add_argument("--resume", action="store_true", help="train tiếp từ lần dừng giữa chừng")
    args = ap.parse_args()
    data, model, epochs, name = TASKS[args.task]
    name = args.name or name

    if args.resume:
        YOLO(RUNS / name / "weights" / "last.pt").train(resume=True)
        return

    if args.task == "family":
        prepare_family_dataset()
    YOLO(args.model or model).train(
        data=str(data), imgsz=args.imgsz, epochs=args.epochs or epochs, batch=args.batch, fraction=args.fraction,
        device=0, workers=8, project=str(RUNS), name=name, exist_ok=True,
        fliplr=0.0, flipud=0.0,       # không lật: tag lật gương không hợp lệ
        degrees=0.0,                   # dữ liệu tổng hợp đã đủ góc xoay
        mosaic=1.0, close_mosaic=5, scale=0.3,
        patience=10, plots=True,
    )


if __name__ == "__main__":
    main()
