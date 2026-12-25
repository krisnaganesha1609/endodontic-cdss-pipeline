"""Latih detektor Tahap 1, satu model per modalitas.

Contoh:
  python train_yolo.py --modality periapical_2d --data processed/yolo_ready/periapical_v1/data.yaml
  python train_yolo.py --modality panoramic_2d --data processed/yolo_ready/panoramic_v3/data.yaml
Pembanding: tambahkan --model yolo26s.pt. Lipatan kalibrasi periapikal: tambahkan --folds 5.
Set test tidak pernah dipakai di skrip ini.
"""
import argparse
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

IMGSZ = {"periapical_2d": 640, "panoramic_2d": 1280}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(root: Path, rel: str):
    return sorted(p.resolve() for p in (root / rel).iterdir() if p.suffix.lower() in EXTS)


def data_root(data_yaml: Path, cfg: dict) -> Path:
    """data.yaml menyimpan path absolut komputer pembuatnya; pakai folder berkas bila path itu tidak ada."""
    p = Path(cfg.get("path") or "")
    return p if p.is_absolute() and p.exists() else data_yaml.resolve().parent


def localize(data_yaml: Path, out: Path) -> Path:
    """Tulis salinan data.yaml dengan path komputer ini; berkas asli tidak diubah."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    cfg["path"] = data_root(data_yaml, cfg).resolve().as_posix()
    out.mkdir(parents=True, exist_ok=True)
    y = out / f"{data_yaml.resolve().parent.name}_lokal.yaml"
    y.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return y


def make_folds(data_yaml: Path, k: int, out: Path):
    """Bagi train+val menjadi k lipatan dan tulis data.yaml per lipatan."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = data_root(data_yaml, cfg)
    imgs = list_images(root, cfg["train"]) + list_images(root, cfg["val"])
    random.Random(42).shuffle(imgs)
    out.mkdir(parents=True, exist_ok=True)
    yamls = []
    for i in range(k):
        parts = {"val": imgs[i::k], "train": [p for j, p in enumerate(imgs) if j % k != i]}
        for name, items in parts.items():
            (out / f"fold{i}_{name}.txt").write_text("\n".join(map(str, items)), encoding="utf-8")
        y = out / f"fold{i}.yaml"
        y.write_text(yaml.safe_dump({
            "path": str(out.resolve()), "train": f"fold{i}_train.txt",
            "val": f"fold{i}_val.txt", "names": cfg["names"]}), encoding="utf-8")
        yamls.append(y)
    return yamls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=IMGSZ)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=-1, help="-1 = otomatis menurut VRAM")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=Path("runs_tahap1"))
    a = ap.parse_args()

    tag = f"{a.modality}_{Path(a.model).stem}_m{a.mosaic:g}"
    if a.folds:
        jobs = [(y, a.seeds[0], f"{tag}_fold{i}")
                for i, y in enumerate(make_folds(a.data, a.folds, a.out / f"{a.modality}_folds"))]
    else:
        data = localize(a.data, a.out)
        jobs = [(data, s, f"{tag}_s{s}") for s in a.seeds]

    for data, seed, name in jobs:
        model = YOLO(a.model)
        model.train(
            data=str(data.resolve()), imgsz=a.imgsz or IMGSZ[a.modality], epochs=a.epochs,
            patience=30, batch=a.batch, seed=seed, deterministic=True, device=a.device,
            project=str(a.out.resolve()), name=name, exist_ok=False,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.4,       # radiograf tak berwarna; v meniru eksposur
            fliplr=0.5, flipud=0.0, degrees=5.0,   # jangan menukar rahang atas dan bawah
            mosaic=a.mosaic, close_mosaic=10,
        )
        m = model.val(data=str(data.resolve()), split="val", imgsz=a.imgsz or IMGSZ[a.modality],
                      device=a.device, project=str(a.out.resolve()), name=f"{name}_val")
        print(f"{name}: mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f} "
              f"P={m.box.mp:.3f} R={m.box.mr:.3f} -> {model.trainer.best}")


if __name__ == "__main__":
    main()
