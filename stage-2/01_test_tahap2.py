"""Uji cepat Tahap 2 tanpa GPU dan tanpa paket tambahan: format data dan pemeriksa fakta laporan.

  python 01_test_tahap2.py FOLDER_JSONL

FOLDER_JSONL berisi train.jsonl dan val.jsonl. Berkas uji (test.jsonl) sengaja tidak dibaca.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("cek_laporan", Path(__file__).resolve().parent / "02_cek_laporan.py")
cek = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cek)
spec = importlib.util.spec_from_file_location("templat_laporan", Path(__file__).resolve().parent / "09_templat_laporan.py")
templat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(templat)

# (nama, pola di laporan, pengganti yang salah)
KESALAHAN = [
    ("keyakinan", r"keyakinan tinggi", "keyakinan rendah"),
    ("ukuran", r"berukuran (kecil|sedang)", "berukuran besar"),
    ("kontras", r"(kontras(?: radiolusensi)?) (samar|sedang)", r"\1 tegas"),
    ("tepi", r"tepi (difus|cukup)", "tepi terdefinisi"),
    ("bentuk", r"bentuk ireguler", "bentuk oval"),
    ("temuan hilang", r"\bF1\b", "Area ini"),
    ("temuan karangan", r"\bF1\b", "F9"),
    ("modalitas", r"panoramik 2D", "intraoral periapikal 2D"),
    ("klaim terlarang", r"Nomor gigi FDI", "Tampak kista. Nomor gigi FDI"),
]

# Laporan dengan kata di luar templat. Yang diubah hanya kalimat F1; nilai benar harus lolos, nilai lain harus "salah".
LESI_F1 = {"finding_id": "F1", "class": "periapical_lesion", "confidence_tier": "low_borderline", "size": "small",
           "radiolucency_contrast": "pronounced", "border_sharpness": "well_defined", "shape_regularity": "irregular"}
KALIMAT = "F1 berupa lesi periapikal, {confidence_tier}, {size}, {radiolucency_contrast}, {border_sharpness}, {shape_regularity}."
PADANAN = {
    "confidence_tier": {"low_borderline": ["keyakinan borderline", "kepercayaan rendah (low_borderline)"],
                        "medium": ["kepercayaan sedang", "keyakinan menengah (medium)"], "high": ["tingkat kepercayaan tinggi (high)"]},
    "size": {"small": ["ukuran kecil", "ukuran *small*"], "medium": ["berukuran medium"], "large": ["ukuran lesi besar"]},
    "radiolucency_contrast": {"pronounced": ["kontras radiolusensi jelas (*pronounced*)", "kontras kuat", "radiolusensi yang lebih jelas (pronounced)"],
                              "moderate": ["kontras sedang (moderate)"], "subtle": ["kontras halus (subtle)", "kontras kurang jelas"]},
    "border_sharpness": {"well_defined": ["tepi tegas (*well-defined*)", "batas tajam"],
                         "moderately_defined": ["tepi sedang-tidak tegas (*moderately_defined*)", "batas yang sedikit tegas"],
                         "ill_defined_diffuse": ["batas yang tidak tegas", "tepi kabur (ill-defined diffuse)"]},
    "shape_regularity": {"irregular": ["bentuk iregular", "bentuk yang tidak teratur"], "oval_round": ["bentuk bulat"]},
}


def uji_padanan(asal: str) -> int:
    """asal: laporan templat untuk LESI_F1. Kembalikan jumlah kalimat yang diuji."""
    n, baku = 0, {k: v[LESI_F1[k]][0] for k, v in PADANAN.items()}
    kalimat_asal = re.search(r"F1[^.]*\.", asal).group()
    for k, daftar in PADANAN.items():
        for arti, frasa in daftar.items():
            for f in frasa:
                h = cek.periksa({"modality": "panoramic_2d", "total_findings": 1, "findings": [LESI_F1]},
                                asal.replace(kalimat_asal, KALIMAT.format(**{**baku, k: f}), 1))
                nama = "keyakinan" if k == "confidence_tier" else k
                assert h["lolos"] if arti == LESI_F1[k] else ("F1", nama) in h["salah"], f"Salah membaca: {f} -> {h}"
                n += 1
    return n


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder, semua = Path(sys.argv[1]), []
    for nama, n in (("train", 384), ("val", 48)):
        baris = [json.loads(x) for x in (folder / f"{nama}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        assert len(baris) == n, f"{nama}.jsonl berisi {len(baris)} contoh, seharusnya {n}"
        assert all([m["role"] for m in b["messages"]] == ["system", "user", "assistant"] for b in baris), "Format percakapan salah"
        semua += [(json.loads(b["messages"][1]["content"]), b["messages"][2]["content"]) for b in baris]
    assert len({p["model_limitation_note"] for p, _ in semua}) == 1
    print(f"Data: {len(semua)} contoh, format benar")

    lolos = sum(cek.periksa(p, t)["lolos"] for p, t in semua)
    assert lolos == len(semua), f"Hanya {lolos} dari {len(semua)} laporan contoh yang lolos"
    print(f"Laporan contoh lolos: {lolos} dari {len(semua)}")

    for nama, pola, ganti in KESALAHAN:
        # Kesalahan disisipkan di blok draf, tempat fakta tiap temuan ditulis.
        rusak = []
        for p, t in semua:
            draf, pisah, checklist = t.partition(cek.JUDUL_CEK)
            if p["findings"] and re.search(pola, draf):
                rusak.append((p, re.sub(pola, ganti, draf, count=1) + pisah + checklist))
        assert rusak, f"Tidak ada contoh untuk {nama}"
        tertangkap = sum(not cek.periksa(p, t)["lolos"] for p, t in rusak)
        assert tertangkap == len(rusak), f"{nama}: hanya {tertangkap} dari {len(rusak)} yang tertangkap"
        print(f"Kesalahan {nama}: {tertangkap} dari {len(rusak)} tertangkap")

    # JSON-nya yang diubah satu nilai, laporannya tetap: harus tercatat "salah", untuk setiap temuan dan setiap fitur.
    pilihan = {k: list(v) for k, v in PADANAN.items()}
    n = 0
    for p, t in semua:
        for i, f in enumerate(p["findings"]):
            for k in pilihan:
                for lain in [v for v in pilihan[k] if k in f and v != f[k]]:
                    ubah = {**p, "findings": [{**g, k: lain} if j == i else g for j, g in enumerate(p["findings"])]}
                    h = cek.periksa(ubah, t)
                    assert (f["finding_id"], "keyakinan" if k == "confidence_tier" else k) in h["salah"], (f, k, lain, h)
                    n += 1
    print(f"Nilai JSON yang ditukar: {n} dari {n} tertangkap")
    asal = templat.laporan_templat({"modality": "panoramic_2d", "total_findings": 1, "findings": [LESI_F1]})
    print(f"Padanan kata dan istilah Inggris: {uji_padanan(asal)} kalimat terbaca benar")
    print("SEMUA UJI LOLOS")


if __name__ == "__main__":
    main()
