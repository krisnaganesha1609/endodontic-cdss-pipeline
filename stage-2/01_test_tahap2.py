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
    print("SEMUA UJI LOLOS")


if __name__ == "__main__":
    main()
