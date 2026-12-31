"""Tahap 1 ujung ke ujung: citra -> kotak beranotasi, Full JSON, Lean JSON.

  python infer.py --image x.jpg --modality panoramic_2d --weights best.pt \
    --calibration kalibrasi_panoramik.json --thresholds radiomic_thresholds.json --out hasil
"""
import argparse
import json
from pathlib import Path

import cv2

rb = importlib.import_module("05_roi_bridge")

COLORS = {"periapical_lesion": (0, 0, 255), "caries": (0, 200, 255), "restoration": (255, 160, 0)}


def draw(gray, findings):
    """Area ragu digambar tipis tanpa label tebal supaya berbeda jelas dari temuan bawaan."""
    view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for f in findings:
        x1, y1, x2, y2 = f["bbox_px_xyxy"]
        t = 2 if f["shown_by_default"] else 1
        label = f["finding_id"] + ("" if f["shown_by_default"] else " ragu")
        cv2.rectangle(view, (x1, y1), (x2, y2), COLORS[f["class"]], t)
        cv2.putText(view, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[f["class"]], t)
    return view


def run(model, image, modality, cal, thresholds, provenance=None, device=None):
    if cal["modality"] != modality:
        raise ValueError(f"Kalibrasi untuk {cal['modality']}, tetapi citra {modality}")
    gray = rb.read_gray(image)
    floor = min(c["conf_min"] for c in cal["classes"].values())
    r = model.predict(str(image), imgsz=cal["imgsz"], conf=floor, device=device, verbose=False)[0]
    dets = []
    for b, s, c in zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        name = rb.normalize_class_name(model.names[int(c)])
        if s >= cal["classes"][name]["conf_min"]:
            dets.append((name, *b, s))
    full = rb.build_full_json(gray, dets, modality, Path(image).stem, thresholds, cal, provenance)
    shown = rb.default_view(full)
    # LLM hanya menerima temuan yang tampil bawaan; area ragu tetap ada di Full JSON.
    return full, rb.to_llm_payload(shown), draw(gray, shown["findings"]), draw(gray, full["findings"])


def main():
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    for name in ("image", "modality", "weights", "calibration", "thresholds"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--out", type=Path, default=Path("hasil_tahap1"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cal = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
    prov = {k: Path(getattr(a, k)).name for k in ("weights", "calibration", "thresholds")}
    full, lean, view, view_all = run(YOLO(a.weights), a.image, a.modality, cal, rb.load_thresholds(a.thresholds), prov, a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    (a.out / f"{stem}_full.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    (a.out / f"{stem}_lean.json").write_text(json.dumps(lean, indent=2), encoding="utf-8")
    cv2.imwrite(str(a.out / f"{stem}_bbox.png"), view)
    cv2.imwrite(str(a.out / f"{stem}_bbox_semua.png"), view_all)
    print(f"{lean['total_findings']} temuan tampil, {full['hidden_findings']} area ragu tersembunyi -> {a.out}")


if __name__ == "__main__":
    main()
