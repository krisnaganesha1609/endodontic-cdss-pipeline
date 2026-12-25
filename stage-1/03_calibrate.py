"""Kalibrasi confidence, titik kerja, dan batas rahang untuk satu modalitas.

--pair BOBOT DATA_YAML boleh diulang (satu per lipatan). Hanya split val yang dibaca, jadi
setiap citra diprediksi oleh model yang tidak dilatih dengannya.
Contoh panoramik:
  python calibrate.py --modality panoramic_2d --method isotonic \
    --pair runs_tahap1/<nama>/weights/best.pt processed/yolo_ready/panoramic_v3/data.yaml \
    --train-labels processed/yolo_ready/panoramic_v3/labels/train --out kalibrasi_panoramik.json
"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

roi_bridge = importlib.import_module("05_roi_bridge")
train_yolo = importlib.import_module("02_train_yolo")


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def match(preds, gts, thr=0.5):
    """Pencocokan rakus menurut skor; satu anotasi hanya untuk satu prediksi."""
    used, out = set(), []
    for box, score in sorted(preds, key=lambda p: -p[1]):
        best, bi = max(((iou(box, g), i) for i, g in enumerate(gts) if i not in used), default=(0, -1))
        ok = best >= thr
        if ok:
            used.add(bi)
        out.append((score, int(ok)))
    return out


def read_labels(path: Path):
    if not path.exists():
        return []
    rows = [list(map(float, ln.split())) for ln in path.read_text().splitlines() if ln.strip()]
    return [(int(r[0]), (r[1] - r[3] / 2, r[2] - r[4] / 2, r[1] + r[3] / 2, r[2] + r[4] / 2)) for r in rows]


def val_images(data_yaml: Path):
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = train_yolo.data_root(data_yaml, cfg)
    val = root / cfg["val"]
    imgs = [Path(p) for p in val.read_text().splitlines()] if val.suffix == ".txt" else train_yolo.list_images(root, cfg["val"])
    names = cfg["names"]
    return imgs, dict(enumerate(names)) if isinstance(names, list) else names


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def d_ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def fit(scores, hits, method):
    s, y = np.asarray(scores, float), np.asarray(hits, int)
    if len(set(y.tolist())) < 2:
        raise SystemExit("Kalibrasi butuh deteksi benar dan salah; data val belum cukup.")
    if method == "platt":
        q = np.clip(s, 1e-6, 1 - 1e-6)
        m = LogisticRegression(C=1e6).fit(np.log(q / (1 - q)).reshape(-1, 1), y)
        return {"method": "platt", "a": float(m.coef_[0, 0]), "b": float(m.intercept_[0])}
    m = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(s, y)
    return {"method": "isotonic", "x": m.X_thresholds_.tolist(), "y": m.y_thresholds_.tolist()}


def operating_point(scores, hits, n_gt, n_img, max_fp):
    """Skor terendah yang deteksi palsunya masih <= max_fp per citra."""
    o = np.argsort(-np.asarray(scores), kind="stable")
    s, y = np.asarray(scores)[o], np.asarray(hits)[o]
    fp, tp = np.cumsum(1 - y) / n_img, np.cumsum(y)
    # hanya titik di akhir kelompok skor yang sama
    ends = np.r_[s[1:] != s[:-1], True]
    ok = np.where((fp <= max_fp) & ends)[0]
    if not len(ok):
        raise SystemExit("Tidak ada ambang yang memenuhi --max-fp.")
    k = ok[-1]
    return {"conf_min": float(s[k]), "val_sensitivity": float(tp[k] / max(n_gt, 1)), "val_fp_per_image": float(fp[k])}


def fit_region(label_dir: Path):
    """Batas rahang dari lembah sebaran posisi vertikal lesi pada train; None bila tidak ada lembah."""
    ys = np.array([(b[1] + b[3]) / 2 for p in sorted(label_dir.glob("*.txt")) for _, b in read_labels(p)])
    if len(ys) < 50:
        return None
    grid = np.linspace(0, 1, 501)
    bw = 0.9 * min(ys.std(), np.subtract(*np.percentile(ys, [75, 25])) / 1.34) * len(ys) ** -0.2
    d = np.exp(-0.5 * ((grid[:, None] - ys) / max(bw, 1e-3)) ** 2).mean(1)
    peaks = [i for i in range(1, 500) if d[i] > d[i - 1] and d[i] >= d[i + 1]]
    if len(peaks) < 2:
        return None
    a, b = sorted(sorted(peaks, key=lambda i: -d[i])[:2])
    v = a + int(np.argmin(d[a:b + 1]))
    cut = (d[v] + min(d[a], d[b])) / 2
    lo = hi = v
    while lo > a and d[lo - 1] <= cut:
        lo -= 1
    while hi < b and d[hi + 1] <= cut:
        hi += 1
    return {"upper_max": float(grid[lo]), "lower_min": float(grid[hi]), "n_train": int(len(ys))}


def main():
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=train_yolo.IMGSZ)
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("BOBOT", "DATA_YAML"))
    ap.add_argument("--method", choices=("platt", "isotonic"), required=True)
    ap.add_argument("--max-fp", type=float, default=1.0, help="deteksi palsu per citra; perlu disepakati dokter gigi")
    ap.add_argument("--tier-high", type=float, default=0.80)
    ap.add_argument("--tier-medium", type=float, default=0.50)
    ap.add_argument("--train-labels", type=Path)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    pool, n_gt, n_img = {}, {}, 0
    for weights, data in a.pair:
        model = YOLO(weights)
        imgs, names = val_images(Path(data))
        n_img += len(imgs)
        for img in imgs:
            r = model.predict(str(img), imgsz=a.imgsz or train_yolo.IMGSZ[a.modality], conf=0.01, device=a.device, verbose=False)[0]
            gts = read_labels(label_path(img))
            for cid, name in names.items():
                cls = roi_bridge.normalize_class_name(name)
                g = [b for c, b in gts if c == cid]
                p = [(tuple(b), float(s)) for b, s, c in
                     zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()) if int(c) == cid]
                pool.setdefault(cls, []).extend(match(p, g))
                n_gt[cls] = n_gt.get(cls, 0) + len(g)

    result = {"modality": a.modality, "imgsz": a.imgsz or train_yolo.IMGSZ[a.modality], "n_images": n_img, "classes": {}}
    for cls, rows in pool.items():
        if not rows:
            raise SystemExit(f"Tidak ada prediksi untuk kelas {cls}.")
        s, y = zip(*rows)
        op = operating_point(s, y, n_gt[cls], n_img, a.max_fp)
        # Kalibrasi hanya pada skor yang akan benar-benar ditampilkan.
        keep = [(q, h) for q, h in rows if q >= op["conf_min"]]
        s, y = zip(*keep)
        c = fit(s, y, a.method)
        c.update(op, tier_high=a.tier_high, tier_medium=a.tier_medium, n_gt=n_gt[cls], n_pred=len(s),
                 d_ece_raw=d_ece(s, y), d_ece_calibrated_in_sample=d_ece([roi_bridge.calibrate_score(q, c) for q in s], y))
        result["classes"][cls] = c
    result["region"] = fit_region(a.train_labels) if a.modality == "panoramic_2d" and a.train_labels else None
    a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2)[:3000])


if __name__ == "__main__":
    main()
