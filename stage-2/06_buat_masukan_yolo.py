"""Buat masukan LLM dari prediksi YOLO Tahap 1 yang sudah tersimpan. YOLO tidak dijalankan lagi.

  python 06_buat_masukan_yolo.py --modality periapical_2d --prediksi periapikal_val_prediksi.json \\
      --kalibrasi periapikal.json --gambar .../periapical_v1/images/val --stage1 ../stage-1 --out masukan_periapikal_val.jsonl

Fitur ROI dihitung dengan roi_bridge.py milik Tahap 1. Hanya temuan yang tampil bawaan yang masuk ke JSON.
Berkas prediksi test ditolak, kecuali memakai --uji-akhir (sekali, setelah semua pilihan dikunci).
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

AMBANG = {"periapical_2d": "ambang_periapikal.json", "panoramic_2d": "ambang_panoramik.json"}


def cari(stage1: Path, nama: str) -> Path:
    """Berkas Tahap 1, dengan atau tanpa awalan nomor. Salinan ganda hanya diterima bila isinya sama."""
    ada = sorted(stage1.glob(f"*{nama}"))
    if not ada or len({f.read_bytes() for f in ada}) != 1:
        raise SystemExit(f"Harus ada satu versi {nama} di {stage1}, ditemukan: {ada}")
    return ada[0]


def muat_bridge(stage1: Path):
    spec = importlib.util.spec_from_file_location("roi_bridge", cari(stage1, "roi_bridge.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def buat(rb, isi: dict, cal: dict, thr: dict, gambar: Path, kelas: dict) -> list:
    modalitas = isi["meta"]["modalitas"]
    baris = []
    for nama, pred in sorted(isi["prediksi"].items()):
        dets = [(kelas[int(d[0])], *d[1:]) for d in pred if d[5] >= cal["classes"][kelas[int(d[0])]]["conf_min"]]
        full = rb.build_full_json(rb.read_gray(gambar / nama), dets, modalitas, Path(nama).stem, thr, cal)
        baris.append({"image_id": full["image_id"], "area_ragu": full["hidden_findings"],
                      "masukan": rb.to_llm_payload(rb.default_view(full))})
    return baris


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=AMBANG)
    for n in ("prediksi", "kalibrasi", "gambar", "stage1", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--uji-akhir", action="store_true")
    a = ap.parse_args()
    isi = json.loads(a.prediksi.read_text(encoding="utf-8"))
    cal = json.loads(a.kalibrasi.read_text(encoding="utf-8"))
    if isi["meta"]["modalitas"] != a.modality or cal["modality"] != a.modality:
        raise SystemExit("Modalitas prediksi, kalibrasi, dan --modality tidak sama")
    if (isi["meta"]["split"] != "val") != a.uji_akhir:
        raise SystemExit(f"Prediksi ini dari split {isi['meta']['split']}. Split test hanya boleh dengan --uji-akhir.")
    if a.uji_akhir and hashlib.sha256(a.kalibrasi.read_bytes()).hexdigest() != isi["meta"]["sha256"]["kalibrasi"]:
        raise SystemExit("Kalibrasi berbeda dari yang dipakai pada uji akhir Tahap 1")
    rb = muat_bridge(a.stage1)
    harap = {"caries": 0.10, "restoration": 0.15, "periapical_lesion": 0.15}
    batas = {c: rb.display_min(v) for c, v in cal["classes"].items()}
    if any(batas[c] != harap[c] for c in batas):
        raise SystemExit(f"Batas tampil {batas} berbeda dari yang dikunci di Tahap 1")
    # Urutan kelas mengikuti data.yaml Tahap 1.
    kelas = dict(enumerate(["caries", "periapical_lesion", "restoration"] if a.modality == "periapical_2d" else ["periapical_lesion"]))
    baris = buat(rb, isi, cal, rb.load_thresholds(cari(a.stage1, AMBANG[a.modality])), a.gambar, kelas)
    if len(baris) != isi["meta"]["n_citra"]:
        raise SystemExit("Jumlah citra tidak cocok dengan berkas prediksi")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(b, ensure_ascii=False) + "\n" for b in baris), encoding="utf-8")
    n = [b["masukan"]["total_findings"] for b in baris]
    print(f"{a.modality}: {len(baris)} citra, {sum(x > 4 for x in n)} dengan lebih dari 4 temuan, paling banyak {max(n)}, "
          f"masukan unik {len({json.dumps(b['masukan'], sort_keys=True) for b in baris})}")


if __name__ == "__main__":
    main()
