"""Jembatan ROI Tahap 1: kotak YOLO -> fitur ROI -> Full JSON dan Lean JSON.

Rumus fitur, label, dan bentuk Lean JSON disalin apa adanya dari 03_radiomic_bridge.py,
sehingga ambang dan JSONL yang sudah ada tetap berlaku. test_tahap1.py memeriksa kesamaannya.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

CLASS_NORMALIZATION_MAP = {
    "lesion_periapical": "periapical_lesion",
    "periapical_lesion": "periapical_lesion",
    "restoration": "restoration",
    "caries": "caries",
}
RING_EXPAND_RATIO = 0.25
EPS = 1e-6
LESION = "periapical_lesion"
MODALITIES = ("periapical_2d", "panoramic_2d")
LIMITATION_NOTE = (
    "2D radiograph; no root canal filling, fracture, or FDI tooth numbering detector enabled."
)
FEATURE_NOTE = "Radiomic-inspired ROI proxies from rectangular bbox (non-IBSI; uncalibrated 2D)."

# ---------- Disalin apa adanya dari 03_radiomic_bridge.py ----------


def normalize_class_name(raw_name: str) -> str:
    """Seragamkan nama kelas lintas dataset ke format snake_case huruf kecil."""
    key = raw_name.strip().lower().replace(" ", "_")
    return CLASS_NORMALIZATION_MAP.get(key, key)


def sanitize_float(val: float, default: float = 0.0, ndigits: int = 4) -> float:
    if val is None or math.isnan(val) or math.isinf(val):
        return default
    return round(float(val), ndigits)


def yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h):
    """Konversi YOLO normalized xywh ke piksel (x1, y1, x2, y2) aman dari edge clipping."""
    x1 = int(round((xc - bw / 2.0) * img_w))
    y1 = int(round((yc - bh / 2.0) * img_h))
    x2 = int(round((xc + bw / 2.0) * img_w))
    y2 = int(round((yc + bh / 2.0) * img_h))

    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(x1 + 1, min(img_w, x2))
    y2 = max(y1 + 1, min(img_h, y2))
    return x1, y1, x2, y2


def extract_raw_radiomics(gray: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> dict:
    """
    Hitung 4 fitur radiomic-inspired (non-IBSI) dari ROI + perilesional ring:
    - relative_area_pct : luas pseudo-mask lesi / luas citra (%)
    - cnr_score         : kontras radiolusensi lokal vs tulang sekitar
    - edge_gradient_raw : rata-rata magnitudo gradien Sobel di tepi mask
    - circularity_score : 4*pi*area / perimeter^2 (0..1)
    """
    img_h, img_w = gray.shape
    roi_h, roi_w = y2 - y1, x2 - x1
    inner_roi = gray[y1:y2, x1:x2]

    # Jalur 1: Intensitas (blur ringan tanpa CLAHE agar gelap-terang asli terjaga)
    inner_smooth = cv2.GaussianBlur(inner_roi, (3, 3), 0)

    # Pseudo-masking area paling gelap (radiolusen) memakai Otsu terbalik
    if inner_smooth.size < 16 or np.std(inner_smooth) < 1.0:
        mask = np.ones_like(inner_smooth, dtype=np.uint8) * 255
    else:
        _, mask = cv2.threshold(
            inner_smooth, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        if cv2.countNonZero(mask) < 5:
            mask = np.ones_like(inner_smooth, dtype=np.uint8) * 255

    lesion_pixels = inner_smooth[mask > 0]
    mean_lesion = float(np.mean(lesion_pixels))
    area_px = float(cv2.countNonZero(mask))
    relative_area_pct = (area_px / float(img_w * img_h)) * 100.0

    # Cincin tulang pembanding (Perilesional Ring)
    pad_x = max(2, int(roi_w * RING_EXPAND_RATIO))
    pad_y = max(2, int(roi_h * RING_EXPAND_RATIO))
    rx1 = max(0, x1 - pad_x)
    ry1 = max(0, y1 - pad_y)
    rx2 = min(img_w, x2 + pad_x)
    ry2 = min(img_h, y2 + pad_y)

    outer_patch = cv2.GaussianBlur(gray[ry1:ry2, rx1:rx2], (3, 3), 0)
    ring_mask = np.ones_like(outer_patch, dtype=np.uint8)
    ring_mask[(y1 - ry1):(y2 - ry1), (x1 - rx1):(x2 - rx1)] = 0
    ring_pixels = outer_patch[ring_mask > 0]

    if ring_pixels.size > 0:
        mean_ring = float(np.mean(ring_pixels))
        std_ring = float(np.std(ring_pixels))
        cnr_score = (mean_ring - mean_lesion) / (std_ring + EPS)
    else:
        cnr_score = 0.0

    # Jalur 2: Ketajaman tepi (CLAHE + Sobel hanya di kontur mask)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    inner_edge_src = clahe.apply(inner_smooth)
    gx = cv2.Sobel(inner_edge_src, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(inner_edge_src, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        contour_mask = np.zeros_like(mask, dtype=np.uint8)
        cv2.drawContours(contour_mask, contours, -1, 255, 1)
        edge_pixels = grad_mag[contour_mask > 0]
        edge_gradient_raw = float(np.mean(edge_pixels)) if edge_pixels.size > 0 else 0.0

        largest = max(contours, key=cv2.contourArea)
        c_area = float(cv2.contourArea(largest))
        c_peri = float(cv2.arcLength(largest, True))
        circularity = (4.0 * math.pi * c_area / (c_peri ** 2 + EPS)) if c_peri > 0 else 0.0
        circularity = max(0.0, min(1.0, circularity))
    else:
        edge_gradient_raw = float(np.mean(grad_mag))
        circularity = 0.0

    return {
        "relative_area_pct": sanitize_float(relative_area_pct, ndigits=4),
        "cnr_score": sanitize_float(cnr_score, ndigits=4),
        "edge_gradient_raw": sanitize_float(edge_gradient_raw, ndigits=4),
        "circularity_score": sanitize_float(circularity, ndigits=4),
    }


def label_features(raw: dict, thr: dict) -> dict:
    """Terjemahkan angka mentah ke pasangan (angka ternormalisasi + label deskriptif)."""
    # 1. Size
    a = raw["relative_area_pct"]
    a_t = thr["relative_area_pct"]
    size_lbl = "small" if a < a_t["p33"] else ("medium" if a < a_t["p66"] else "large")

    # 2. Radiolucency contrast
    c = raw["cnr_score"]
    c_t = thr["cnr_score"]
    contrast_lbl = "subtle" if c < c_t["p33"] else ("moderate" if c < c_t["p66"] else "pronounced")

    # 3. Border sharpness (normalisasi ke 0.0 - 1.0 pakai p05..p95)
    e = raw["edge_gradient_raw"]
    e_t = thr["edge_gradient_raw"]
    denom = (e_t["p95"] - e_t["p05"]) if (e_t["p95"] - e_t["p05"]) > EPS else 1.0
    e_norm = max(0.0, min(1.0, (e - e_t["p05"]) / denom))
    border_lbl = (
        "ill_defined_diffuse"
        if e < e_t["p33"]
        else ("moderately_defined" if e < e_t["p66"] else "well_defined")
    )

    # 4. Shape regularity
    circ = raw["circularity_score"]
    shape_lbl = "oval_round" if circ >= thr["circularity_score"]["median"] else "irregular"

    return {
        "size": {"relative_area_pct": sanitize_float(a, ndigits=3), "label": size_lbl},
        "radiolucency_contrast": {"cnr_score": sanitize_float(c, ndigits=3), "label": contrast_lbl},
        "border_sharpness": {"norm_score": sanitize_float(e_norm, ndigits=3), "label": border_lbl},
        "shape_regularity": {"circularity_score": sanitize_float(circ, ndigits=3), "label": shape_lbl},
    }


def to_llm_payload(master_json: dict) -> dict:
    """Ubah Master JSON (untuk UI) menjadi Lean JSON (khusus input QLoRA LLM)."""
    lean_findings = []
    for f in master_json["findings"]:
        item = {
            "finding_id": f["finding_id"],
            "class": f["class"],
            "confidence_tier": f["confidence_tier"],
        }
        rf = f.get("radiomic_features")
        if rf:
            item["size"] = rf["size"]["label"]
            item["radiolucency_contrast"] = rf["radiolucency_contrast"]["label"]
            item["border_sharpness"] = rf["border_sharpness"]["label"]
            item["shape_regularity"] = rf["shape_regularity"]["label"]
        lean_findings.append(item)

    return {
        "modality": master_json["modality"],
        "total_findings": len(lean_findings),
        "findings": lean_findings,
        "model_limitation_note": master_json["model_limitation_note"],
    }


# ---------- Tambahan untuk inferensi ----------


def read_gray(path) -> np.ndarray:
    """Baca citra 8-bit dengan cara yang sama seperti skrip 03; tolak berkas rusak."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Citra tidak dapat dibaca: {path}")
    if gray.std() < 1.0:
        raise ValueError(f"Citra hampir seragam, bukan radiograf yang layak: {path}")
    return gray


def load_thresholds(path) -> dict:
    thr = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("relative_area_pct", "cnr_score", "edge_gradient_raw"):
        if not thr[key]["p05"] < thr[key]["p33"] < thr[key]["p66"] < thr[key]["p95"]:
            raise ValueError(f"Urutan persentil {key} tidak wajar di {path}")
    return thr


def calibrate_score(score: float, cal: dict) -> float:
    """Ubah skor mentah menjadi peluang deteksi benar (IoU >= 0,5)."""
    if cal["method"] == "platt":
        s = min(max(score, 1e-6), 1 - 1e-6)
        z = cal["a"] * math.log(s / (1 - s)) + cal["b"]
        return 1.0 / (1.0 + math.exp(-z))
    if cal["method"] == "isotonic":
        return float(np.interp(score, cal["x"], cal["y"]))
    raise ValueError(f"Metode kalibrasi tidak dikenal: {cal['method']}")


def confidence_tier(prob: float, cal: dict) -> str:
    if prob >= cal["tier_high"]:
        return "high"
    return "medium" if prob >= cal["tier_medium"] else "low_borderline"


# Temuan dengan peluang benar di bawah nilai ini adalah "area ragu": tersembunyi secara bawaan dan muncul
# lewat tombol. Dokter gigi memilih cara ini untuk contoh peluang sekitar 6%; 0,10 adalah batas yang kami
# tetapkan sebelum uji akhir (di bawahnya, paling banyak 1 dari 10 tanda benar). Dapat diganti lewat kunci
# "display_min_prob" pada tiap kelas di JSON kalibrasi.
DISPLAY_MIN_PROB = 0.10


def display_min(cal: dict) -> float:
    return float(cal.get("display_min_prob", DISPLAY_MIN_PROB))


def default_view(full: dict) -> dict:
    """Salinan berisi temuan yang tampil bawaan saja, siap untuk to_llm_payload. finding_id tetap F1..Fk."""
    shown = [f for f in full["findings"] if f["shown_by_default"]]
    return {**full, "total_findings": len(shown), "findings": shown}


def region_hint(modality: str, xc: float, yc: float, region: dict | None):
    """Posisi pada CITRA (bukan sisi pasien dan bukan nomor gigi). Hanya panoramik."""
    if modality != "panoramic_2d":
        return None
    side = "image_left" if xc < 0.45 else ("image_right" if xc > 0.55 else "midline")
    jaw = "uncertain"
    if region:
        if yc < region["upper_max"]:
            jaw = "upper"
        elif yc > region["lower_min"]:
            jaw = "lower"
    return {"jaw": jaw, "side": side}


def roi_quality(gray, box, others) -> list:
    """Penanda untuk dokter; tidak mengubah nilai fitur."""
    h, w = gray.shape
    x1, y1, x2, y2 = box
    px = max(2, int((x2 - x1) * RING_EXPAND_RATIO))
    py = max(2, int((y2 - y1) * RING_EXPAND_RATIO))
    X1, Y1, X2, Y2 = x1 - px, y1 - py, x2 + px, y2 + py
    flags = []
    if X1 < 0 or Y1 < 0 or X2 > w or Y2 > h:
        flags.append("ring_clipped")
    if min(x2 - x1, y2 - y1) < 16:
        flags.append("small_roi")
    if any(min(X2, b[2]) > max(X1, b[0]) and min(Y2, b[3]) > max(Y1, b[1]) for b in others):
        flags.append("ring_overlaps_other_finding")
    return flags


def build_full_json(gray, detections, modality, image_id, thresholds, cal, provenance=None) -> dict:
    """detections: daftar (nama_kelas, xc, yc, bw, bh, skor_mentah), koordinat ternormalisasi."""
    if modality not in MODALITIES:
        raise ValueError(f"Modalitas tidak dikenal: {modality}")
    h, w = gray.shape
    # Urutan tetap agar hasil identik saat diulang: yang tampil bawaan dulu, lalu skor menurun, lalu posisi.
    def hidden(d):
        c = cal["classes"][normalize_class_name(d[0])]
        return calibrate_score(d[5], c) < display_min(c)

    dets = sorted(detections, key=lambda d: (hidden(d), -d[5], d[1], d[2], d[0]))
    boxes = [yolo_to_xyxy(*d[1:5], w, h) for d in dets]
    findings = []
    for i, (d, box) in enumerate(zip(dets, boxes)):
        cls = normalize_class_name(d[0])
        c = cal["classes"][cls]
        prob = calibrate_score(d[5], c)
        item = {
            "finding_id": f"F{i + 1}",
            "class": cls,
            "confidence": round(float(d[5]), 4),
            "confidence_calibrated": round(prob, 4),
            "confidence_tier": confidence_tier(prob, c),
            "shown_by_default": prob >= display_min(c),
            "bbox_norm_xywh": [round(float(v), 4) for v in d[1:5]],
            "bbox_px_xyxy": list(box),
            "radiomic_features": None,
            "roi_quality": [],
            "region_hint": region_hint(modality, d[1], d[2], cal.get("region")),
        }
        if cls == LESION:
            raw = extract_raw_radiomics(gray, *box)
            item["radiomic_features"] = label_features(raw, thresholds)
            item["roi_quality"] = roi_quality(gray, box, boxes[:i] + boxes[i + 1:])
            if raw["cnr_score"] <= 0:
                item["roi_quality"].append("not_darker_than_ring")
        findings.append(item)
    full = {
        "modality": modality,
        "image_id": image_id,
        "image_size_px": [w, h],
        "total_findings": len(findings),
        "hidden_findings": sum(not f["shown_by_default"] for f in findings),
        "findings": findings,
        "feature_note": FEATURE_NOTE,
        "model_limitation_note": LIMITATION_NOTE,
        "provenance": provenance or {},
    }
    validate_full(full)
    return full


def validate_full(full: dict) -> None:
    """Hentikan alur bila JSON tidak konsisten; jangan meneruskan data rusak ke LLM."""
    assert full["total_findings"] == len(full["findings"]), "total_findings tidak cocok"
    for i, f in enumerate(full["findings"], 1):
        assert f["finding_id"] == f"F{i}", "finding_id tidak berurutan"
        assert f["class"] in set(CLASS_NORMALIZATION_MAP.values()), f["class"]
        assert f["confidence_tier"] in ("high", "medium", "low_borderline"), f["confidence_tier"]
        assert all(0 <= v <= 1 for v in f["bbox_norm_xywh"]), "bbox di luar [0, 1]"
        assert 0 <= f["confidence_calibrated"] <= 1
        assert (f["radiomic_features"] is not None) == (f["class"] == LESION)
    tampil = [f["shown_by_default"] for f in full["findings"]]
    assert tampil == sorted(tampil, reverse=True), "temuan tersembunyi harus di urutan akhir"
    assert full["hidden_findings"] == tampil.count(False), "hidden_findings tidak cocok"
    json.dumps(full, allow_nan=False)
