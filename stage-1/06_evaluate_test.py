"""Uji akhir Tahap 1 untuk satu modalitas. Dirancang untuk dijalankan SATU KALI pada split test.

Gladi (tidak menyentuh test):
  python evaluate_test.py --modality periapical_2d --weights best.pt --calibration periapikal.json \
    --data .../periapical_v1/data.yaml --out hasil_gladi
Uji akhir:
  tambahkan --split test --uji-akhir dan --out hasil_uji_akhir

Yang dikunci: bobot, ambang (conf_min), kalibrator, dan batas kategori dibaca apa adanya dari
berkas; skrip tidak pernah menyetelnya. Prediksi mentah disimpan lebih dulu, sehingga bila
analisis gagal, cukup ulangi perintah yang sama dengan --dari-prediksi (model tidak dijalankan lagi).
"""
import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

SINI = Path(__file__).resolve().parent
NAMA = {"periapical_2d": "periapikal", "panoramic_2d": "panoramik"}
JUMLAH_TEST = {"periapical_2d": 69, "panoramic_2d": 386}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IOU_BENAR = 0.5
CONF_LANTAI = 0.01  # sama dengan calibrate.py
KAPPA_LULUS = 0.6
PEMBANDING_BATAS = (0.05, 0.10, 0.15, 0.20)
FITUR = {  # urutan kategori dari rendah ke tinggi
    "size": ("small", "medium", "large"),
    "radiolucency_contrast": ("subtle", "moderate", "pronounced"),
    "border_sharpness": ("ill_defined_diffuse", "moderately_defined", "well_defined"),
}
# Citra test panoramik dengan dHash sama dengan citra train (audit_report.json). Belum tentu
# duplikat, jadi tetap dihitung di hasil utama; analisis tambahan melaporkan hasil tanpa citra ini.
MIRIP_TRAIN = {"panoramic_2d": {"10481", "11051", "15111", "17691", "19301", "21441", "22521",
                                "26281", "28031", "30551", "31871", "37031"}}


def cari_satu(pola: str) -> Path:
    """Satu berkas di folder skrip. Salinan yang isinya sama persis boleh ada, versi yang berbeda tidak."""
    calon = sorted(SINI.glob(pola))
    if not calon or len({sha256(c) for c in calon}) != 1:
        raise SystemExit(f"Perlu tepat satu versi {pola} di {SINI}, ditemukan: {[c.name for c in calon]}")
    return calon[0]


def muat_bridge():
    """Muat roi_bridge.py di folder ini, juga bila namanya diberi nomor (mis. 05_roi_bridge.py)."""
    spec = importlib.util.spec_from_file_location("roi_bridge", cari_satu("*roi_bridge.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["roi_bridge"] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tulis(p: Path, obj):
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")


# ---------- Data ----------


def buka_data(data_yaml: Path, split: str):
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    p = Path(cfg.get("path") or "")
    root = p if p.is_absolute() and p.exists() else data_yaml.resolve().parent
    nama = cfg["names"]
    nama = dict(enumerate(nama)) if isinstance(nama, list) else {int(k): v for k, v in nama.items()}
    folder = root / cfg[split]
    imgs = sorted(q for q in folder.iterdir() if q.suffix.lower() in EXTS)
    return cfg, root, nama, imgs


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def baca_label(p: Path):
    """[(id_kelas, xc, yc, w, h)]; berkas label wajib ada."""
    rows = [ln.split() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [(int(float(r[0])), *map(float, r[1:5])) for r in rows]


def xyxy(b):
    return b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2


# ---------- Ukuran ----------


def iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def cocokkan(pred, gt):
    """Aturan sama dengan calibrate.py: rakus menurut skor. Hasil: indeks gt per prediksi, atau -1."""
    urut = sorted(range(len(pred)), key=lambda i: -pred[i][1])
    pakai, hasil = set(), [-1] * len(pred)
    for i in urut:
        best, j = max(((iou(pred[i][0], g), j) for j, g in enumerate(gt) if j not in pakai), default=(0, -1))
        if best >= IOU_BENAR:
            pakai.add(j)
            hasil[i] = j
    return hasil


def d_ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    if not len(p):
        return None
    k = np.minimum((p * bins).astype(int), bins - 1)
    n, sp, sy = (np.bincount(k, w, bins) for w in (None, p, y))
    return float(np.abs(sp - sy).sum() / len(p))


def d_ece_wajar(p, rng, ulang=2000):
    """D-ECE yang muncul karena kebetulan bila peluangnya benar sempurna: rata-rata dan persentil 95."""
    p = np.asarray(p, float)
    if not len(p):
        return None
    v = [d_ece(p, rng.random(len(p)) < p) for _ in range(ulang)]
    return {"rata2": float(np.mean(v)), "p95": float(np.percentile(v, 95))}


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def kappa(m):
    """Kappa berbobot linear dari matriks 3x3; None bila kategorinya hanya satu."""
    m = np.asarray(m, float)
    n = m.sum()
    if n == 0:
        return None
    w = np.abs(np.subtract.outer(np.arange(3), np.arange(3))) / 2
    harap = (w * np.outer(m.sum(1), m.sum(0))).sum() / n
    return float(1 - (w * m).sum() / harap) if harap > 0 else None


def rentang(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    return [float(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) >= 100 else None


def rasio_boot(atas, bawah, idx):
    """Interval 95% dengan mengambil ulang CITRA, karena temuan dalam satu citra saling terkait."""
    a, b = np.asarray(atas, float)[idx].sum(1), np.asarray(bawah, float)[idx].sum(1)
    return rentang([x / y if y > 0 else None for x, y in zip(a, b)])


# ---------- Langkah 1: prediksi ----------


def prediksi(a, cal, imgs, nama, meta, out: Path):
    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    if {int(k): v for k, v in model.names.items()} != nama:
        raise SystemExit(f"Kelas bobot {model.names} berbeda dari data.yaml {nama}. Hentikan.")
    hasil = {}
    for i, img in enumerate(imgs, 1):
        r = model.predict(str(img), imgsz=cal["imgsz"], conf=CONF_LANTAI, device=a.device, verbose=False)[0]
        hasil[img.name] = [[int(c), *map(float, b), float(s)] for b, s, c in
                           zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        if i % 50 == 0 or i == len(imgs):
            print(f"prediksi {i}/{len(imgs)}", flush=True)
    isi = {"meta": meta, "map": None, "prediksi": hasil}
    tulis(out, isi)
    return isi


def ukur_map(a, cal, cfg, root, out: Path):
    from ultralytics import YOLO
    lokal = a.out / f"{NAMA[a.modality]}_data_lokal.yaml"
    lokal.write_text(yaml.safe_dump({**cfg, "path": root.resolve().as_posix()}, sort_keys=False), encoding="utf-8")
    m = YOLO(str(a.weights)).val(data=str(lokal.resolve()), split=a.split, imgsz=cal["imgsz"], device=a.device,
                                 plots=False, project=str(out.resolve()), name="_val", exist_ok=True)
    per = {m.names[int(c)]: {"map50": float(m.box.ap50[i]), "map50_95": float(m.box.ap[i])}
           for i, c in enumerate(m.box.ap_class_index)}
    return {"semua": {"map50": float(m.box.map50), "map50_95": float(m.box.map)}, "per_kelas": per}


# ---------- Langkah 2: analisis ----------


def analisis(rb, a, cal, thr, imgs, nama, pred, ulang, benih=42):
    rng = np.random.default_rng(benih)
    n = len(imgs)
    idx = rng.integers(0, n, (ulang, n))
    kelas = {i: rb.normalize_class_name(v) for i, v in nama.items()}
    if set(kelas.values()) != set(cal["classes"]):
        raise SystemExit(f"Kelas kalibrasi {set(cal['classes'])} berbeda dari data {set(kelas.values())}")

    batas = {c: rb.display_min(cal["classes"][c]) for c in kelas.values()}
    # tp/fp: semua area; tp_t/fp_t: hanya yang tampil bawaan
    T = {c: {k: np.zeros(n) for k in ("gt", "tp", "fp", "tp_t", "fp_t")} for c in kelas.values()}
    skor = {c: [] for c in kelas.values()}       # (skor mentah, peluang, kategori, benar)
    ukuran = {k: [0, 0] for k in FITUR["size"]}  # sensitivitas lesi menurut ukuran anotasi
    silang = {f: np.zeros((n, 3, 3)) for f in FITUR}
    bentuk = [0, 0]
    json_ok, json_galat, penanda, lebih4, kosong, sembunyi = 0, [], {}, 0, 0, 0

    for t, img in enumerate(imgs):
        gray = rb.read_gray(img)
        h, w = gray.shape
        gts = baca_label(label_path(img))
        dets = []
        for cid, cls in kelas.items():
            c = cal["classes"][cls]
            g = [b[1:] for b in gts if b[0] == cid]
            p = [d for d in pred[img.name] if d[0] == cid and d[5] >= c["conf_min"]]
            pas = cocokkan([(xyxy(d[1:5]), d[5]) for d in p], [xyxy(b) for b in g])
            tp = sum(j >= 0 for j in pas)
            T[cls]["gt"][t], T[cls]["tp"][t], T[cls]["fp"][t] = len(g), tp, len(p) - tp
            for d, j in zip(p, pas):
                q = rb.calibrate_score(d[5], c)
                # Kalibrasi monoton, jadi yang tampil selalu berskor tertinggi dan hasil pencocokannya tetap.
                if q >= batas[cls]:
                    T[cls]["tp_t" if j >= 0 else "fp_t"][t] += 1
                skor[cls].append((d[5], q, rb.confidence_tier(q, c), int(j >= 0)))
                dets.append((nama[cid], *d[1:5], d[5]))
            if cls == rb.LESION:
                fitur = lambda b: rb.label_features(
                    rb.extract_raw_radiomics(gray, *rb.yolo_to_xyxy(*b, w, h)), thr)
                fg = [fitur(b) for b in g]
                for j, f in enumerate(fg):
                    ukuran[f["size"]["label"]][1] += 1
                    ukuran[f["size"]["label"]][0] += int(j in pas)
                for d, j in zip(p, pas):
                    if j < 0:
                        continue
                    fp_ = fitur(d[1:5])
                    for k, urut in FITUR.items():
                        silang[k][t, urut.index(fg[j][k]["label"]), urut.index(fp_[k]["label"])] += 1
                    bentuk[0] += fg[j]["shape_regularity"]["label"] == fp_["shape_regularity"]["label"]
                    bentuk[1] += 1
        try:
            full = rb.build_full_json(gray, dets, a.modality, img.stem, thr, cal)
            acak = dets[:]
            random.Random(t).shuffle(acak)
            if full != rb.build_full_json(gray, acak, a.modality, img.stem, thr, cal):
                raise ValueError("keluaran berbeda saat diulang")
            lean = rb.to_llm_payload(rb.default_view(full))
            json_ok += 1
            lebih4 += lean["total_findings"] > 4
            kosong += lean["total_findings"] == 0
            sembunyi += full["hidden_findings"]
            for f in full["findings"]:
                for q in f["roi_quality"]:
                    penanda[q] = penanda.get(q, 0) + 1
        except Exception as e:  # dicatat, bukan disembunyikan
            json_galat.append(f"{img.name}: {type(e).__name__}: {e}")

    def deteksi(cls, saring=None, boot=True, akhiran=""):
        s = np.ones(n, bool) if saring is None else saring
        gt, tp, fp = (np.where(s, T[cls][k], 0) for k in ("gt", "tp" + akhiran, "fp" + akhiran))
        G, P, F, N = gt.sum(), tp.sum(), fp.sum(), s.sum()
        r = {"n_citra": int(N), "n_anotasi": int(G), "tp": int(P), "fp": int(F), "fn": int(G - P),
             "sensitivitas": float(P / G) if G else None,
             "presisi": float(P / (P + F)) if P + F else None,
             "fp_per_citra": float(F / N) if N else None}
        if boot:
            r["sensitivitas_ci95"] = rasio_boot(tp, gt, idx)
            r["presisi_ci95"] = rasio_boot(tp, tp + fp, idx)
            r["fp_per_citra_ci95"] = rasio_boot(fp, s, idx)
        return r

    hasil = {"kelas": {}}
    for cls in kelas.values():
        c, r = cal["classes"][cls], deteksi(cls)
        r["ambang_skor"] = c["conf_min"]
        r["tampilan_bawaan"] = {"batas_peluang": batas[cls], **deteksi(cls, akhiran="_t")}
        ragu = [x[3] for x in skor[cls] if x[1] < batas[cls]]
        r["area_ragu"] = {"n": len(ragu), "benar": sum(ragu), "presisi": sum(ragu) / len(ragu) if ragu else None,
                          "ci95_wilson": wilson(sum(ragu), len(ragu)), "per_citra": len(ragu) / n}
        if a.split != "test":  # pembanding batas hanya di val; di test batasnya sudah dikunci
            r["pembanding_batas"] = []
            for b in PEMBANDING_BATAS:
                v = [x[3] for x in skor[cls] if x[1] >= b]
                r["pembanding_batas"].append({"batas": b, "sensitivitas": sum(v) / r["n_anotasi"] if r["n_anotasi"] else None,
                                              "fp_per_citra": (len(v) - sum(v)) / n, "tersembunyi": len(skor[cls]) - len(v)})
        r["acuan_validasi"] = {"sensitivitas": c["val_sensitivity"], "fp_per_citra": c["val_fp_per_image"]}
        tanpa = T[cls]["gt"] == 0
        r["citra_tanpa_kelas_ini"] = {"n": int(tanpa.sum()), "fp_per_citra":
                                      float(T[cls]["fp"][tanpa].mean()) if tanpa.any() else None}
        mirip = np.array([img.stem in MIRIP_TRAIN.get(a.modality, ()) for img in imgs])
        if a.split == "test" and mirip.any():
            r["tanpa_citra_mirip_train"] = deteksi(cls, ~mirip, boot=False)
        s = skor[cls]
        mentah, q, y = [x[0] for x in s], [x[1] for x in s], [x[3] for x in s]
        r["kalibrasi"] = {
            "d_ece_mentah": d_ece(mentah, y), "d_ece_terkalibrasi": d_ece(q, y),
            "d_ece_bila_sempurna": d_ece_wajar(q, rng),
            "brier_mentah": float(np.mean(np.subtract(mentah, y) ** 2)) if s else None,
            "brier_terkalibrasi": float(np.mean(np.subtract(q, y) ** 2)) if s else None,
            "tabel": [{"peluang": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "n": len(v),
                       "rata2_peluang": float(np.mean([x[0] for x in v])), "nyata_benar": float(np.mean([x[1] for x in v]))}
                      for b in range(10) if (v := [(p, k) for p, k in zip(q, y) if min(int(p * 10), 9) == b])]}
        r["kategori"] = {}
        for tier in ("high", "medium", "low_borderline"):
            v = [x[3] for x in s if x[2] == tier]
            r["kategori"][tier] = {"n": len(v), "benar": sum(v), "presisi": sum(v) / len(v) if v else None,
                                   "ci95_wilson": wilson(sum(v), len(v))}
        hasil["kelas"][cls] = r

    roi = {"n_pasangan": bentuk[1], "fitur": {}}
    for f, m in silang.items():
        tot = m.sum(0)
        k = kappa(tot)
        roi["fitur"][f] = {"kappa": k, "kappa_ci95": rentang([kappa(m[i].sum(0)) for i in idx]),
                           "sama_persis": float(np.trace(tot) / tot.sum()) if tot.sum() else None,
                           "matriks_anotasi_x_prediksi": tot.astype(int).tolist(),
                           "lulus": None if k is None else bool(k >= KAPPA_LULUS)}
    roi["bentuk_sama_persis"] = bentuk[0] / bentuk[1] if bentuk[1] else None
    hasil["roi"] = roi
    hasil["sensitivitas_lesi_menurut_ukuran"] = {
        k: {"n": v[1], "sensitivitas": v[0] / v[1] if v[1] else None, "ci95_wilson": wilson(*v)}
        for k, v in ukuran.items()}
    hasil["json"] = {"valid": json_ok, "total": n, "galat": json_galat, "penanda_roi": penanda,
                     "citra_lebih_dari_4_temuan": int(lebih4), "citra_tanpa_temuan_tampil": int(kosong),
                     "area_ragu_total": int(sembunyi)}
    return hasil


# ---------- Langkah 3: laporan ----------


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%".replace(".", ",")


def ang(x, d=3):
    return "–" if x is None else f"{x:.{d}f}".replace(".", ",")


def rtg(ci, f=pct):
    return "–" if not ci else f"{f(ci[0])} – {f(ci[1])}"


def laporan(h, a):
    m, jenis = h["meta"], "Uji akhir (test)" if a.split == "test" else f"GLADI pada split {a.split}, bukan hasil uji akhir"
    L = [f"# {jenis}: {NAMA[a.modality]}", "",
         f"{m['n_citra']} citra, imgsz {m['imgsz']}, deteksi benar bila IoU ≥ 0,5. Dibuat {m['waktu_utc']} UTC.",
         "Interval 95% dihitung dengan mengambil ulang citra (bootstrap).", ""]
    if a.split != "test":
        L += ["> Angka di bawah hanya untuk memeriksa bahwa skrip berjalan. Citra ini ikut dipakai saat memilih model.", ""]
    L += ["## Deteksi: tampilan bawaan dan semua area", "",
          "Tampilan bawaan menyembunyikan area ragu, yaitu temuan yang peluang benarnya di bawah batas.", "",
          "| Kelas | Batas peluang | Sensitivitas bawaan (95%) | Sensitivitas semua area (95%) | Deteksi palsu per citra: bawaan / semua | Presisi bawaan (95%) |",
          "|---|---|---|---|---|---|"]
    for c, r in h["kelas"].items():
        t = r["tampilan_bawaan"]
        L.append(f"| {c} | {pct(t['batas_peluang'])} | {pct(t['sensitivitas'])} ({rtg(t['sensitivitas_ci95'])}) | {pct(r['sensitivitas'])} ({rtg(r['sensitivitas_ci95'])}) | "
                 f"{ang(t['fp_per_citra'], 2)} / {ang(r['fp_per_citra'], 2)} | {pct(t['presisi'])} ({rtg(t['presisi_ci95'])}) |")
    L += ["", "| Kelas | Area ragu | Yang ternyata benar (95%) |", "|---|---|---|"]
    L += [f"| {c} | {r['area_ragu']['n']} | {r['area_ragu']['benar']}, {pct(r['area_ragu']['presisi'])} ({rtg(r['area_ragu']['ci95_wilson'])}) |" for c, r in h["kelas"].items()]
    if a.split != "test":
        L += ["", "**Pembanding batas (hanya di data validasi)**", "", "| Kelas | Batas | Sensitivitas bawaan | Deteksi palsu per citra | Tersembunyi |", "|---|---|---|---|---|"]
        L += [f"| {c} | {pct(b['batas'])} | {pct(b['sensitivitas'])} | {ang(b['fp_per_citra'], 2)} | {b['tersembunyi']} |"
              for c, r in h["kelas"].items() for b in r["pembanding_batas"]]
    L += ["", "## Deteksi: semua area, dibandingkan dengan validasi", "", "| Kelas | Anotasi | Sensitivitas (95%) | Presisi (95%) | Deteksi palsu per citra | Acuan validasi: sensitivitas / palsu | mAP50 | mAP50-95 |",
          "|---|---|---|---|---|---|---|---|"]
    mp = {k: v for k, v in (h["map"] or {}).get("per_kelas", {}).items()}
    for c, r in h["kelas"].items():
        q = mp.get(c, {})
        v = r["acuan_validasi"]
        L.append(f"| {c} | {r['n_anotasi']} | {pct(r['sensitivitas'])} ({rtg(r['sensitivitas_ci95'])}) | {pct(r['presisi'])} ({rtg(r['presisi_ci95'])}) | "
                 f"{ang(r['fp_per_citra'], 2)} | {pct(v['sensitivitas'])} / {ang(v['fp_per_citra'], 2)} | {ang(q.get('map50'))} | {ang(q.get('map50_95'))} |")
    if h["map"]:
        L += ["", f"mAP50 semua kelas {ang(h['map']['semua']['map50'])}, mAP50-95 {ang(h['map']['semua']['map50_95'])}."]
    for c, r in h["kelas"].items():
        if "tanpa_citra_mirip_train" in r:
            q = r["tanpa_citra_mirip_train"]
            L += ["", f"Tanpa {m['n_citra'] - q['n_citra']} citra yang sidik visualnya sama dengan citra train: sensitivitas {c} "
                  f"{pct(q['sensitivitas'])}, presisi {pct(q['presisi'])}."]
    L += ["", "**Sensitivitas lesi menurut ukuran** (semua area; kelompok ukuran dari data train)", "", "| Ukuran | Lesi | Sensitivitas (95%) |", "|---|---|---|"]
    L += [f"| {k} | {v['n']} | {pct(v['sensitivitas'])} ({rtg(v['ci95_wilson'])}) |" for k, v in h["sensitivitas_lesi_menurut_ukuran"].items()]
    L += ["", "## Kalibrasi", "", "| Kelas | D-ECE mentah | D-ECE terkalibrasi | Batas wajar bila sempurna (persentil 95) | Lebih baik dari skor mentah? |", "|---|---|---|---|---|"]
    for c, r in h["kelas"].items():
        k = r["kalibrasi"]
        w = k["d_ece_bila_sempurna"]
        baik = "–" if k["d_ece_mentah"] is None else ("ya" if k["d_ece_terkalibrasi"] < k["d_ece_mentah"] else "tidak")
        L.append(f"| {c} | {ang(k['d_ece_mentah'])} | {ang(k['d_ece_terkalibrasi'])} | {ang(w and w['p95'])} | {baik} |")
    L += ["", "D-ECE terkalibrasi di atas batas wajar berarti peluangnya meleset lebih dari yang dapat dijelaskan oleh kebetulan.", "",
          "**Presisi per kategori keyakinan**", "", "| Kelas | high | medium | low_borderline |", "|---|---|---|---|"]
    for c, r in h["kelas"].items():
        L.append(f"| {c} | " + " | ".join(f"{pct(v['presisi'])} dari {v['n']} ({rtg(v['ci95_wilson'])})" for v in r["kategori"].values()) + " |")
    L += ["", "## Fitur ROI: kotak anotasi vs kotak prediksi", "", f"{h['roi']['n_pasangan']} lesi yang terdeteksi benar. Syarat: kappa berbobot linear ≥ 0,6.", "",
          "| Fitur | Kappa (95%) | Kategori sama persis | Lulus? |", "|---|---|---|---|"]
    for f, v in h["roi"]["fitur"].items():
        L.append(f"| {f} | {ang(v['kappa'], 2)} ({rtg(v['kappa_ci95'], lambda x: ang(x, 2))}) | {pct(v['sama_persis'])} | {'–' if v['lulus'] is None else 'ya' if v['lulus'] else 'tidak'} |")
    j = h["json"]
    L += ["", "## JSON", "", f"{j['valid']} dari {j['total']} citra menghasilkan JSON yang valid dan identik saat diulang. "
          f"{j['citra_lebih_dari_4_temuan']} citra memiliki lebih dari 4 temuan yang tampil, padahal data latih LLM memuat paling banyak 4.",
          f"LLM hanya menerima temuan yang tampil bawaan. {j['citra_tanpa_temuan_tampil']} citra tidak memiliki temuan yang tampil. Total area ragu: {j['area_ragu_total']}."]
    L += [f"- {g}" for g in j["galat"][:20]]
    L += ["", "## Batasan", "", "- Tidak ada citra tanpa anotasi, jadi spesifisitas pada pasien sehat tidak diukur.",
          "- Data tidak memuat ID pasien, jadi citra dari pasien yang sama mungkin ada di train dan test.",
          "- Ambang deteksi belum divalidasi dokter gigi.", "",
          "## Berkas yang dikunci (SHA-256)", ""]
    L += [f"- {k}: `{v}`" for k, v in m["sha256"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=NAMA)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--calibration", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--thresholds", type=Path, help="bawaan: *ambang_<modalitas>.json di folder skrip")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--uji-akhir", action="store_true", help="wajib untuk --split test")
    ap.add_argument("--dari-prediksi", action="store_true", help="ulangi analisis dari prediksi yang sudah tersimpan")
    ap.add_argument("--n-citra", type=int, help="jumlah citra test yang diharapkan (untuk data buatan)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.split == "test" and not a.uji_akhir:
        raise SystemExit("Split test hanya boleh dipakai sekali. Tambahkan --uji-akhir bila model dan ambang sudah dikunci.")

    # Semua yang bisa gagal diperiksa sebelum citra dibuka.
    rb = muat_bridge()
    if a.thresholds is None:
        a.thresholds = cari_satu(f"*ambang_{NAMA[a.modality]}.json")
    if not hasattr(rb, "default_view"):
        raise SystemExit("roi_bridge.py masih versi lama (belum mengenal area ragu). Ganti dengan versi terbaru.")
    thr = rb.load_thresholds(a.thresholds)
    cal = json.loads(a.calibration.read_text(encoding="utf-8"))
    if cal["modality"] != a.modality:
        raise SystemExit(f"Kalibrasi untuk {cal['modality']}, bukan {a.modality}")
    if min(c["conf_min"] for c in cal["classes"].values()) < CONF_LANTAI:
        raise SystemExit("conf_min di bawah batas prediksi 0,01")
    cfg, root, nama, imgs = buka_data(a.data, a.split)
    harap = a.n_citra or (JUMLAH_TEST[a.modality] if a.split == "test" else None)
    if not imgs or (harap and len(imgs) != harap):
        raise SystemExit(f"Jumlah citra {len(imgs)}, seharusnya {harap}. Periksa folder data.")
    hilang = [i.name for i in imgs if not label_path(i).exists()]
    if hilang:
        raise SystemExit(f"{len(hilang)} label tidak ditemukan, misalnya {hilang[:3]}")

    dasar = f"{NAMA[a.modality]}_{a.split}"
    a.out.mkdir(parents=True, exist_ok=True)
    f_pred, f_hasil = a.out / f"{dasar}_prediksi.json", a.out / f"{dasar}_hasil.json"
    kunci = {"bobot": sha256(a.weights), "kalibrasi": sha256(a.calibration), "ambang_fitur": sha256(a.thresholds)}
    batas = {c: rb.display_min(v) for c, v in cal["classes"].items()}
    if a.dari_prediksi:
        isi = json.loads(f_pred.read_text(encoding="utf-8"))
        if isi["meta"]["sha256"] != kunci or isi["meta"]["batas_tampil"] != batas or set(isi["prediksi"]) != {i.name for i in imgs}:
            raise SystemExit("Bobot, kalibrasi, ambang, batas tampil, atau citra berbeda dari saat prediksi dibuat. Hentikan.")
    else:
        if f_pred.exists() or f_hasil.exists():
            raise SystemExit(f"{dasar} sudah pernah dijalankan di {a.out}. Untuk mengulang analisis saja, pakai --dari-prediksi.")
        import ultralytics
        meta = {"modalitas": a.modality, "split": a.split, "n_citra": len(imgs), "imgsz": cal["imgsz"],
                "waktu_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "ultralytics": ultralytics.__version__, "sha256": kunci, "batas_tampil": batas}
        isi = prediksi(a, cal, imgs, nama, meta, f_pred)
    if isi["map"] is None:
        m = ukur_map(a, cal, cfg, root, a.out)
        m["per_kelas"] = {rb.normalize_class_name(k): v for k, v in m["per_kelas"].items()}
        isi["map"] = m
        tulis(f_pred, isi)

    hasil = {"meta": isi["meta"], "map": isi["map"], **analisis(rb, a, cal, thr, imgs, nama, isi["prediksi"], a.bootstrap)}
    tulis(f_hasil, hasil)
    teks = laporan(hasil, a)
    (a.out / f"{dasar}_laporan.md").write_text(teks, encoding="utf-8")
    print(teks)


if __name__ == "__main__":
    main()
