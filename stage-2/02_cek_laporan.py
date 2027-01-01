"""Pemeriksa fakta laporan Tahap 2: apakah laporan sesuai dengan JSON temuan?

Validator di skrip 04 memeriksa susunan laporan (dua blok, tiap F disebut, frasa terlarang), tetapi tidak
memeriksa apakah label tiap temuan benar. Berkas ini menambah pemeriksaan itu.

  python 02_cek_laporan.py test.jsonl                       # periksa laporan acuan di dalam JSONL
  python 02_cek_laporan.py test.jsonl --laporan hasil.jsonl # satu {"laporan": "..."} per baris, urutan sama

Tiap fakta bernilai "benar", "salah", atau "tidak_disebut". Kalimat bebas yang tidak dikenali masuk
"tidak_disebut", bukan "salah", jadi untuk model tanpa fine-tuning sebagian perlu dibaca manusia.
"""
import argparse
import json
import re
from collections import Counter

LESI, KARIES, RESTORASI = "periapical_lesion", "caries", "restoration"
JUDUL_DRAF = "Draf Catatan Radiografi"
JUDUL_CEK = "Peringatan Uncertainty & Checklist Verifikasi Klinis"

KATA_KELAS = {
    LESI: r"radiolusensi periapikal|lesi periapikal",
    KARIES: r"karies",
    RESTORASI: r"restorasi|tumpatan",
}
KATA_TIER = {"high": "tinggi", "medium": "sedang", "low_borderline": "rendah"}
# (pola yang menangkap nilai, nilai JSON -> awalan kata yang benar)
FITUR = {
    "size": (r"(?:ber)?ukuran\s+(\w+)", {"small": "kecil", "medium": "sedang", "large": "besar"}),
    "radiolucency_contrast": (r"kontras(?:\s+radiolusensi)?\s+(\w+)",
                              {"subtle": "samar", "moderate": "sedang", "pronounced": "tegas"}),
    "border_sharpness": (r"(?:batas\s+)?tepi\s+(\w+)",
                         {"ill_defined_diffuse": "difus", "moderately_defined": "cukup", "well_defined": "terdefinisi"}),
    "shape_regularity": (r"bentuk\s+(\w+)", {"irregular": "ireguler", "oval_round": "oval"}),
}
TERLARANG = [
    r"\bdiagnosis\s+pasti\b", r"\bterbukti\s+menderita\b", r"\babses\b", r"\bkista\b", r"\bgranuloma\b",
    r"\bgigi\s+(1[1-8]|2[1-8]|3[1-8]|4[1-8])\b", r"\b(menyebabkan|memicu)\s+lesi\b",
    r"\b(akibat|disebabkan\s+oleh)\s+karies\b", r"\bberasal\s+dari\s+restorasi\b", r"\bpada\s+gigi\s+yang\s+sama\b",
]


def potong(teks: str) -> dict:
    """Teks per temuan: dari penyebutan F pertama sampai F berikutnya. Kata sebelum F1 tidak dihitung."""
    hasil = {}
    tanda = list(re.finditer(r"\bF\d+\b", teks))
    for i, t in enumerate(tanda):
        akhir = tanda[i + 1].start() if i + 1 < len(tanda) else len(teks)
        hasil[t.group()] = hasil.get(t.group(), "") + " " + teks[t.end():akhir]
    return hasil


def nilai(pola: str, teks: str, harap: str) -> str:
    ada = re.findall(pola, teks)
    if not ada:
        return "tidak_disebut"
    return "benar" if all(a.startswith(harap) for a in ada) else "salah"


def cek_kelas(teks: str, kelas: str) -> str:
    ada = {k for k, p in KATA_KELAS.items() if re.search(p, teks)}
    if not ada:
        return "tidak_disebut"
    return "benar" if ada == {kelas} else "salah"


def periksa(payload: dict, laporan: str) -> dict:
    masalah, fakta = [], []
    if JUDUL_DRAF not in laporan or JUDUL_CEK not in laporan or laporan.index(JUDUL_DRAF) > laporan.index(JUDUL_CEK):
        masalah.append("susunan_dua_blok")
        draf, cek = laporan, laporan
    else:
        draf, cek = laporan.split(JUDUL_CEK, 1)
    kecil = draf.lower()
    asli = {f["finding_id"] for f in payload["findings"]}
    masalah += [f"temuan_karangan:{f}" for f in sorted(set(re.findall(r"\bF\d+\b", laporan)) - asli)]

    # Modalitas pada draf
    lain, benar = ("periapikal 2d", "panoramik 2d") if payload["modality"] == "panoramic_2d" else ("panoramik", "periapikal 2d")
    fakta.append(("foto", "modalitas", "salah" if lain in kecil else "benar" if benar in kecil else "tidak_disebut"))
    # Jumlah temuan
    m = re.search(r"teridentifikasi (\d+) temuan", kecil)
    if m:
        fakta.append(("foto", "jumlah", "benar" if int(m.group(1)) == len(asli) else "salah"))

    # Penutup draf (batasan umum) menyebut "periapikal" lagi, jadi tiap potongan dibatasi pada kalimatnya sendiri.
    potongan, di_cek = potong(draf), potong(cek)
    for f in payload["findings"]:
        fid = f["finding_id"]
        teks = potongan.get(fid)
        if teks is None:
            masalah.append(f"tidak_ada_di_draf:{fid}")
            continue
        teks = re.split(r"\.(?:\s|$)", teks, maxsplit=1)[0].lower()
        fakta.append((fid, "kelas", cek_kelas(teks, f["class"])))
        fakta.append((fid, "keyakinan", nilai(r"keyakinan\s+(\w+)", teks, KATA_TIER[f["confidence_tier"]])))
        for k, (pola, peta) in FITUR.items():
            if k in f:
                fakta.append((fid, k, nilai(pola, teks, peta[f[k]])))
        if fid not in di_cek:
            masalah.append(f"tidak_ada_di_checklist:{fid}")
        else:
            baris = " ".join(b for b in cek.splitlines() if re.search(rf"\b{fid}\b", b)).lower()
            baris = re.sub(r"tidak\s+tinggi", "", baris)
            fakta.append((fid, "keyakinan_checklist",
                          nilai(r"(?:keyakinan(?:\s+\w+){0,5}?|detektor)\s+(tinggi|sedang|rendah)\b", baris,
                                KATA_TIER[f["confidence_tier"]])))
    # Batasan yang wajib tertulis
    rendah = laporan.lower()
    if LESI in {f["class"] for f in payload["findings"]} and re.search(r"tidak (?:ter\w+|ada) kandidat (?:area )?(?:radiolusensi|lesi) periapikal", rendah):
        masalah.append("menyangkal_lesi_yang_ada")
    if LESI not in {f["class"] for f in payload["findings"]} and "tidak menyingkirkan" not in rendah and "false negative" not in rendah:
        masalah.append("tanpa_peringatan_lesi_terlewat")
    masalah += [f"klaim_terlarang:{p}" for p in TERLARANG if re.search(p, rendah)]

    hitung = Counter(s for *_, s in fakta)
    # keyakinan_checklist boleh tidak disebut: sebagian baris checklist templat memang tidak menulisnya.
    wajib_hilang = [x for x in fakta if x[2] == "tidak_disebut" and x[1] != "keyakinan_checklist"]
    return {"lolos": not masalah and hitung["salah"] == 0 and not wajib_hilang, "masalah": masalah,
            "salah": [x[:2] for x in fakta if x[2] == "salah"], "tidak_disebut": [x[:2] for x in wajib_hilang],
            "n_fakta": len(fakta), "n_benar": hitung["benar"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--laporan", help="JSONL berisi {'laporan': ...}; tanpa ini, laporan acuan yang diperiksa")
    a = ap.parse_args()
    baris = [json.loads(x) for x in open(a.jsonl, encoding="utf-8") if x.strip()]
    masukan = [json.loads(b["messages"][1]["content"]) for b in baris]
    laporan = ([json.loads(x)["laporan"] for x in open(a.laporan, encoding="utf-8") if x.strip()]
               if a.laporan else [b["messages"][2]["content"] for b in baris])
    if len(laporan) != len(masukan):
        raise SystemExit(f"Jumlah laporan {len(laporan)} tidak sama dengan masukan {len(masukan)}")
    hasil = [periksa(p, t) for p, t in zip(masukan, laporan)]
    print(f"Lolos: {sum(h['lolos'] for h in hasil)} dari {len(hasil)}")
    for i, h in enumerate(hasil):
        if not h["lolos"]:
            print(i + 1, h["masalah"], "salah:", h["salah"], "tidak disebut:", h["tidak_disebut"])


if __name__ == "__main__":
    main()
