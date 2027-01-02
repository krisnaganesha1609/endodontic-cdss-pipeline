"""Pemeriksa fakta laporan Tahap 2: apakah laporan sesuai dengan JSON temuan?

Validator di skrip 04 memeriksa susunan laporan (dua blok, tiap F disebut, frasa terlarang), tetapi tidak
memeriksa apakah label tiap temuan benar. Berkas ini menambah pemeriksaan itu.

  python 02_cek_laporan.py test.jsonl                       # periksa laporan acuan di dalam JSONL
  python 02_cek_laporan.py test.jsonl --laporan hasil.jsonl # satu {"laporan": "..."} per baris, urutan sama

Tiap fakta bernilai "benar", "salah", atau "tidak_disebut". Padanan kata dan istilah Inggris dari JSON dikenali,
misalnya "jelas", "kuat", dan "pronounced". Kalimat yang tidak bisa dibaca dengan pasti, atau yang memuat nilai benar
bersama nilai lain, masuk "tidak_disebut", bukan "salah". Jadi jumlah "salah" adalah batas bawah.
"""
import argparse
import json
import re
from collections import Counter

LESI, KARIES, RESTORASI = "periapical_lesion", "caries", "restoration"
JUDUL_DRAF = "Draf Catatan Radiografi"
JUDUL_CEK = "Peringatan Uncertainty & Checklist Verifikasi Klinis"

KATA_KELAS = {
    LESI: r"radiolu[sc]en\w* periapikal|lesi(?:on)? periapikal|periapical lesion",
    KARIES: r"karies|caries",
    RESTORASI: r"restorasi|tumpatan|restoration",
}
# Tiap daftar dicocokkan berurutan, jadi frasa panjang ("tidak tegas") harus mendahului kata pendek ("tegas").
# Nilai None: frasa yang artinya tidak pasti, dilewati.
KOSAKATA = {
    "confidence_tier": [(r"tidak (?:tinggi|sedang|rendah)", None), (r"low borderline|borderline|rendah|low|ambang", "low_borderline"),
                        (r"medium|sedang|menengah|moderate?", "medium"), (r"high|tinggi", "high")],
    "size": [(r"small|kecil", "small"), (r"medium|sedang|menengah", "medium"), (r"large|besar", "large")],
    "radiolucency_contrast": [(r"cukup (?:jelas|tegas|kuat)", None),
                              (r"subtle|(?:tidak|kurang) (?:jelas|tegas|kuat)|samar|halus|lemah|rendah|tipis", "subtle"),
                              (r"moderate?|sedang|menengah", "moderate"),
                              (r"pronounced|tegas|jelas|kuat|tinggi|mencolok|menonjol|nyata", "pronounced")],
    "border_sharpness": [(r"moderately defined|moderate?|sedang (?:tidak tegas|terdefinisi)|sedang|"
                          r"(?:cukup|sedikit|agak)(?: lebih)?(?: (?:terdefinisi|tegas|jelas))?", "moderately_defined"),
                         (r"ill defined(?: diffuse)?|(?:tidak|kurang) (?:tegas|jelas|terdefinisi)|difus|diffuse|kabur|samar",
                          "ill_defined_diffuse"),
                         (r"well defined|terdefinisi|tegas|jelas|tajam", "well_defined")],
    "shape_regularity": [(r"irr?egul[ae]r|(?:tidak|kurang) (?:teratur|beraturan)", "irregular"),
                         (r"oval|membulat|bulat|round|lonjong|teratur|beraturan|reguler", "oval_round")],
}
PEMICU = {"confidence_tier": r"keyakinan|kepercayaan|confidence|detektor", "size": r"(?:ber)?ukuran",
          "radiolucency_contrast": r"kontras", "border_sharpness": r"batas tepi|tepi|batas", "shape_regularity": r"bentuk"}
SEMUA_PEMICU = "|".join(PEMICU.values())
# Istilah Inggris yang hanya punya satu arti, jadi dikenali tanpa kata pemicu.
ISTILAH = {"confidence_tier": r"low borderline", "radiolucency_contrast": r"pronounced|subtle",
           "border_sharpness": r"(?:ill|moderately|well) defined", "shape_regularity": r"irregular|oval round"}
FITUR = ("size", "radiolucency_contrast", "border_sharpness", "shape_regularity")
TERLARANG = [
    r"\bdiagnosis\s+pasti\b", r"\bterbukti\s+menderita\b", r"\babses\b", r"\bkista\b", r"\bgranuloma\b",
    r"\bgigi\s+(1[1-8]|2[1-8]|3[1-8]|4[1-8])\b", r"\b(menyebabkan|memicu)\s+lesi\b",
    r"\b(akibat|disebabkan\s+oleh)\s+karies\b", r"\bberasal\s+dari\s+restorasi\b", r"\bpada\s+gigi\s+yang\s+sama\b",
]


def rapikan(teks: str) -> str:
    """Huruf kecil tanpa tanda tebal; rentang "F7-F9" ditulis lengkap; "well-defined" dan "well_defined" disamakan."""
    teks = teks.replace("*", "").replace("`", "").lower()
    teks = re.sub(r"\bf(\d+)\s*(?:[-\u2013\u2014]|hingga|sampai|s/d)\s*f(\d+)\b",
                  lambda m: ", ".join(f"f{i}" for i in range(int(m[1]), int(m[2]) + 1)) if 0 < int(m[2]) - int(m[1]) < 50 else m[0], teks)
    return re.sub(r"(?<=[a-z])[-_](?=[a-z])", " ", teks)


def potong(teks: str) -> dict:
    """Potongan teks per temuan: {"f1": [(teks sesudah, teks sebelum, jumlah temuan yang disebut bersama), ...]}.

    Temuan yang disebut bersama ("F2, F3, dan F4 ...") memakai potongan yang sama. Pada "tinggi (F1, F2), sedang (F3)"
    nilainya ada di depan, jadi teks sesudahnya tidak dibaca sebagai milik temuan itu.
    """
    hasil = {}
    grup = list(re.finditer(r"\bf\d+\b(?:(?:\s*[,&/]\s*|\s+)(?:(?:dan|serta|and)\s+)?f\d+\b)*", teks))
    kurung = [teks[:g.start()].rstrip().endswith("(") and teks[g.end():].startswith(")") for g in grup]
    for i, g in enumerate(grup):
        sebelum = teks[grup[i - 1].end() if i else 0:g.start()]
        sesudah = teks[g.end():grup[i + 1].start() if i + 1 < len(grup) else len(teks)]
        depan = ""
        if kurung[i]:
            depan = re.split(r"[.;:,()\n]", sebelum.rstrip()[:-1])[-1]
            sesudah = sesudah[1:]
            if not re.match(r"\s*(?::|dengan|yang|juga|ber\w+|memiliki|menunjukkan|tampak)", sesudah):
                sesudah = ""
        elif re.search(r"\b(?:pada|untuk|terhadap lesi|terhadap)\s*$", sebelum):
            sesudah = ""
        if i + 1 < len(grup) and kurung[i + 1]:   # "... tinggi (F1, F2)": anak kalimat terakhir milik temuan berikutnya
            sesudah = re.sub(r"[^.;:,\n]*$", "", sesudah)
        ids = re.findall(r"f\d+", g.group())
        for fid in ids:
            hasil.setdefault(fid, []).append((sesudah, depan, len(ids)))
    return hasil


def nilai_di(teks: str, fitur: str) -> set:
    """Semua nilai JSON yang ditulis teks untuk satu fitur. Tiap kata pemicu dibaca sampai koma atau pemicu berikutnya."""
    jendela = re.findall(rf"\b(?:{PEMICU[fitur]})(?:nya)?\b\s*:?((?:(?!\b(?:{SEMUA_PEMICU})(?:nya)?\b)[^,;.:\n])*)", teks)
    if fitur == "size":
        jendela += re.findall(rf"(?:{KATA_KELAS[LESI]})\s+(kecil|sedang|besar)\b", teks)
    if fitur in ISTILAH:
        jendela += re.findall(rf"\b(?:{ISTILAH[fitur]})\b", teks)
    ada = set()
    for j in jendela:
        for pola, arti in KOSAKATA[fitur]:
            j, n = re.subn(rf"\b(?:{pola})\b", "#", j)
            if n and arti:
                ada.add(arti)
    return ada


def putuskan(ada: set, harap: str) -> str:
    if ada == {harap}:
        return "benar"
    return "salah" if ada and harap not in ada else "tidak_disebut"


def kalimat_pertama(teks: str) -> str:
    return re.split(r"\.(?:\s|$)", teks, maxsplit=1)[0]


def cek_kelas(bagian: list, kelas: str) -> str:
    for sesudah, depan, _ in bagian:
        teks = depan or kalimat_pertama(sesudah)
        ada = {k for k, p in KATA_KELAS.items() if re.search(p, teks)} or ({LESI} if re.search(r"\blesi\b", teks) else set())
        if ada:
            return putuskan(ada, kelas)
    return "tidak_disebut"


def cek_fitur(bagian: list, fitur: str, harap: str, tunggal: bool) -> str:
    ada = set().union(*(nilai_di(kalimat_pertama(s), fitur) for s, *_ in bagian))
    if ada:
        return putuskan(ada, harap)
    # Kalimat berikutnya hanya pasti milik temuan ini bila fotonya memang berisi satu temuan.
    h = putuskan(set().union(*(nilai_di(s, fitur) for s, *_ in bagian)), harap)
    return h if tunggal or h == "benar" else "tidak_disebut"


def cek_keyakinan_checklist(cek: str, fid: str, harap: str) -> str:
    """Baris untuk satu temuan harus sepenuhnya benar. Baris untuk beberapa temuan boleh memuat beberapa tingkat."""
    hasil = set()
    for b in cek.splitlines():
        ids = set(re.findall(r"\bf\d+\b", b))
        ada = nilai_di(b, "confidence_tier") if fid in ids else set()
        if ada:
            hasil.add("salah" if ada != {harap} and len(ids) == 1 else putuskan(ada, harap))
    return "salah" if "salah" in hasil else "benar" if "benar" in hasil else "tidak_disebut"


def ada_peringatan(laporan: str) -> bool:
    """Laporan memperingatkan bahwa lesi bisa ada walaupun tidak terdeteksi."""
    rendah = rapikan(laporan)
    if "tidak menyingkirkan" in rendah or "false negative" in rendah:
        return True
    return any(re.search(r"lesi|periapikal", k) and re.search(
        r"(?:tidak|belum|bukan) (?:dapat |bisa |selalu )?(?:menjamin|berarti|mengecualikan|meniadakan|mengesampingkan)|"
        r"(?:bisa|dapat|mungkin|berpotensi|kemungkinan)\b[^.;]*\b(?:terlewat|tidak terdeteksi|luput|tidak terlihat)", k)
        for k in re.split(r"\.(?:\s|$)|\n", rendah))


def klaim_terlarang(laporan: str) -> list:
    """Frasa terlarang, kecuali didahului penyangkalan atau pertanyaan, misalnya "evaluasi apakah ... pada gigi yang sama"."""
    hasil = []
    for p in TERLARANG:
        for k in re.split(r"\.(?:\s|$)|\n", laporan.lower()):
            m = re.search(p, k)
            if m and not re.search(r"\b(?:tidak|tanpa|bukan|jangan|belum|apakah|menyingkirkan|singkirkan)\b", k[:m.start()]):
                hasil.append(f"klaim_terlarang:{p}")
                break
    return hasil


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

    bagian, rapi_cek = potong(rapikan(draf)), rapikan(cek)
    di_cek = set(re.findall(r"\bf\d+\b", rapi_cek))
    tunggal = len(asli) == 1
    for f in payload["findings"]:
        fid = f["finding_id"]
        b = bagian.get(fid.lower())
        if b is None:
            masalah.append(f"tidak_ada_di_draf:{fid}")
            if not tunggal:
                continue
            b = [(rapikan(draf), "", 1)]   # satu temuan tanpa nomor tetap bisa dibaca dengan pasti
        fakta.append((fid, "kelas", cek_kelas(b, f["class"])))
        fakta.append((fid, "keyakinan", cek_fitur(b, "confidence_tier", f["confidence_tier"], tunggal)))
        for k in FITUR:
            if k in f:
                fakta.append((fid, k, cek_fitur(b, k, f[k], tunggal)))
        if fid.lower() not in di_cek:
            masalah.append(f"tidak_ada_di_checklist:{fid}")
        else:
            fakta.append((fid, "keyakinan_checklist", cek_keyakinan_checklist(rapi_cek, fid.lower(), f["confidence_tier"])))
    # Batasan yang wajib tertulis
    rendah = laporan.lower()
    if LESI in {f["class"] for f in payload["findings"]} and re.search(r"tidak (?:ter\w+|ada) kandidat (?:area )?(?:radiolusensi|lesi) periapikal", rendah):
        masalah.append("menyangkal_lesi_yang_ada")
    if LESI not in {f["class"] for f in payload["findings"]} and not ada_peringatan(laporan):
        masalah.append("tanpa_peringatan_lesi_terlewat")
    masalah += klaim_terlarang(laporan)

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
