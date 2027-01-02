"""Uji akhir Tahap 2. Pilihan epoch, cara, dan seed dibaca dari pilihan_terkunci.json dan tidak bisa diubah di sini.

  python 10_uji_akhir.py tulis --tahap gladi|uji --sistem qlora0 --bagian kecil --adapter CHECKPOINT \\
      --jsonl FOLDER_JSONL --yolo MASUKAN_YOLO... --out FOLDER
  python 10_uji_akhir.py ringkas --tahap gladi|uji --jsonl FOLDER_JSONL --yolo MASUKAN_YOLO... --out FOLDER

--tahap gladi (bawaan) memakai data validasi dan 14 masukan saja. --tahap uji memakai data uji, sekali.

Yang dibandingkan: qlora0, qlora1, qlora2 (tiga seed), zeroshot, fewshot (model asli dengan 3 contoh dari data latih),
dan templat (kode tanpa LLM, batas atas). Semua angka utama adalah tulisan mentah model, tanpa perbaikan kode.
"""
import argparse
import hashlib
import importlib.util
import json
import random
import time
from collections import Counter
from pathlib import Path

SINI = Path(__file__).resolve().parent
LLM = ("qlora0", "qlora1", "qlora2", "zeroshot", "fewshot")
NAMA = {"qlora": "QLoRA, rata-rata 3 seed", "qlora0": "QLoRA seed 0", "qlora1": "QLoRA seed 1", "qlora2": "QLoRA seed 2",
        "zeroshot": "Model asli, tanpa contoh", "fewshot": "Model asli, 3 contoh", "templat": "Templat (tanpa LLM)"}
SPLIT = {"gladi": "val", "uji": "test"}
LESI = "periapical_lesion"
PERINGATAN = "tanpa_peringatan_lesi_terlewat"
ULANG = 2000


def muat(pola: str, nama: str):
    ada = sorted(SINI.glob(pola))
    if len(ada) != 1:
        raise SystemExit(f"Harus ada tepat satu {pola} di {SINI}, ditemukan: {ada}")
    spec = importlib.util.spec_from_file_location(nama, ada[0])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


nv = muat("*nilai_validasi.py", "nilai_validasi")
tp = muat("*templat_laporan.py", "templat_laporan")
KUNCI = json.loads((SINI / "pilihan_terkunci.json").read_text(encoding="utf-8"))
if hashlib.sha256(Path(nv.cek.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != KUNCI["sha256_pemeriksa"]:
    raise SystemExit("02_cek_laporan.py berbeda dari versi yang dikunci. Ekstrak ulang stage-2.zip yang terbaru.")
if KUNCI["cara"] != "sekaligus":
    raise SystemExit("Skrip ini dibuat untuk cara 'sekaligus'")


def teks(p: dict) -> str:
    return json.dumps(p, sort_keys=True, ensure_ascii=False)


def punya_lesi(p: dict) -> bool:
    return any(f["class"] == LESI for f in p["findings"])


# ---------- Data ----------


def baca_jsonl(folder: Path, split: str) -> list:
    f = folder / f"{split}.jsonl"
    isi = f.read_bytes()
    if hashlib.sha256(isi.replace(b"\r\n", b"\n")).hexdigest() != KUNCI["sha256_jsonl"][split]:
        raise SystemExit(f"{f} berbeda dari berkas yang dikunci")
    return [(json.loads(b["messages"][1]["content"]), b["messages"][2]["content"], b["messages"][0]["content"])
            for b in map(json.loads, filter(str.strip, isi.decode("utf-8").splitlines()))]


def kumpulkan(a) -> tuple:
    """Semua baris penilaian: satu baris per contoh JSONL dan satu baris per foto YOLO."""
    split = SPLIT[a.tahap]
    latih = baca_jsonl(a.jsonl, "train")
    di_latih = {teks(p) for p, *_ in latih}
    baris = [{"asal": "jsonl", "hafalan": teks(p) in di_latih, "masukan": p} for p, *_ in baca_jsonl(a.jsonl, split)]
    yolo = [json.loads(x) for f in a.yolo for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    harap = {"gladi": 453, "uji": 455}[a.tahap]
    if len(yolo) != harap:
        raise SystemExit(f"Masukan YOLO {split} berisi {len(yolo)} foto, seharusnya {harap}")
    baris += [{"asal": "yolo", "hafalan": teks(y["masukan"]) in di_latih, "masukan": y["masukan"]} for y in yolo]
    if a.tahap == "gladi":   # dua masukan per jumlah temuan 0-4, lalu 4 foto dengan temuan terbanyak (beban memori terberat)
        pilih, hitung = [], Counter()
        for b in baris:
            k = b["masukan"]["total_findings"]
            if k <= 4 and hitung[k] < 2:
                hitung[k] += 1
                pilih.append(b)
        baris = pilih + sorted(baris, key=lambda b: -b["masukan"]["total_findings"])[:4]
    return latih, baris


def contoh_fewshot(latih: list) -> tuple:
    """Baris pertama di data latih untuk tiap jenis: satu lesi, 4 temuan dengan 3 kelas, dan temuan tanpa lesi."""
    syarat = (lambda p: p["total_findings"] == 1 and punya_lesi(p),
              lambda p: p["total_findings"] == 4 and len({f["class"] for f in p["findings"]}) == 3,
              lambda p: p["total_findings"] > 0 and not punya_lesi(p))
    return tuple(next((p, t) for p, t, _ in latih if s(p)) for s in syarat)


# ---------- Menulis ----------


def mode_tulis(a):
    if a.sistem.startswith("qlora"):
        sidik = hashlib.sha256((a.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        if sidik != KUNCI["sha256_adapter"][a.sistem[-1]] and not a.uji_cpu:
            raise SystemExit(f"Bobot {a.adapter} bukan bobot yang dikunci")
    out = a.out / f"{a.sistem}_{a.bagian}.json"
    if out.exists():
        print("Sudah ada, dilewati:", out)
        return
    latih, baris = kumpulkan(a)
    daftar = nv.unik([b["masukan"] for b in baris if (b["masukan"]["total_findings"] > 4) == (a.bagian == "besar")])
    contoh = contoh_fewshot(latih) if a.sistem == "fewshot" else ()
    t = time.time()
    # Few-shot memakai prompt jauh lebih panjang, jadi batch-nya dikecilkan supaya memori cukup.
    tulis = nv.buat_penulis(a.adapter if a.sistem.startswith("qlora") else None, 4 if contoh else 8, a.uji_cpu, a.model, contoh)
    laporan = tulis(latih[0][2], daftar)
    a.out.mkdir(parents=True, exist_ok=True)
    sementara = out.with_suffix(".tmp")
    sementara.write_text(json.dumps({"sistem": a.sistem, "bagian": a.bagian, "tahap": a.tahap, "menit": round((time.time() - t) / 60, 1),
                                     "isi": [{"masukan": p, "laporan": r} for p, r in zip(daftar, laporan)]},
                                    indent=1, ensure_ascii=False), encoding="utf-8")
    sementara.replace(out)
    print(f"{a.sistem} {a.bagian}: {len(daftar)} laporan, {(time.time() - t) / 60:.1f} menit")


# ---------- Meringkas ----------


def nilai(p: dict, t: str) -> dict:
    h = nv.cek.periksa(p, t)
    setelah = nv.cek.periksa(p, tp.lengkapi_peringatan(p, t))
    return {"lolos": h["lolos"], "fakta_salah": bool(h["salah"]),
            "temuan_hilang": any(m.startswith("tidak_ada_di") for m in h["masalah"]),
            "karangan_atau_klaim": any(m.startswith(("temuan_karangan", "klaim_terlarang", "menyangkal")) for m in h["masalah"]),
            "tanpa_peringatan": PERINGATAN in h["masalah"],
            "tidak_disebut": bool(h["tidak_disebut"]), "susunan": "susunan_dua_blok" in h["masalah"],
            "lolos_setelah_kode": setelah["lolos"], "pemeriksaan": h}


KELOMPOK = [
    ("JSONL, masukan baru", lambda b: b["asal"] == "jsonl" and not b["hafalan"]),
    ("JSONL, ada di data latih", lambda b: b["asal"] == "jsonl" and b["hafalan"]),
    ("YOLO, semua foto", lambda b: b["asal"] == "yolo"),
    ("YOLO, 0-4 temuan", lambda b: b["asal"] == "yolo" and b["masukan"]["total_findings"] <= 4),
    ("YOLO, lebih dari 4 temuan", lambda b: b["asal"] == "yolo" and b["masukan"]["total_findings"] > 4),
    ("YOLO, periapikal", lambda b: b["asal"] == "yolo" and b["masukan"]["modality"] == "periapical_2d"),
    ("YOLO, panoramik", lambda b: b["asal"] == "yolo" and b["masukan"]["modality"] == "panoramic_2d"),
    ("YOLO, ada temuan tetapi tanpa lesi", lambda b: b["asal"] == "yolo" and b["masukan"]["findings"] and not punya_lesi(b["masukan"])),
    ("YOLO, masukan tidak ada di data latih", lambda b: b["asal"] == "yolo" and not b["hafalan"]),
]


def rentang(v: list, rng) -> list:
    """Interval 95% bootstrap per foto. Bila semua nilainya sama, bootstrap tidak bermakna: pakai batas eksak."""
    n = len(v)
    if len(set(v)) == 1 and v[0] in (0, 1):
        b = 0.025 ** (1 / n)
        return [b, 1.0] if v[0] == 1 else [0.0, 1 - b]
    r = sorted(sum(rng.choices(v, k=n)) / n for _ in range(ULANG))
    return [r[int(0.025 * ULANG)], r[int(0.975 * ULANG) - 1]]


def mode_ringkas(a):
    _, baris = kumpulkan(a)
    nilai_sistem, hilang = {}, []
    for s in LLM:
        peta = {}
        for bagian in ("kecil", "besar"):
            f = a.out / f"{s}_{bagian}.json"
            if not f.exists():
                hilang.append(f.name)
                continue
            peta.update({teks(x["masukan"]): x["laporan"] for x in json.loads(f.read_text(encoding="utf-8"))["isi"]})
        if not hilang:
            nilai_sistem[s] = [nilai(b["masukan"], peta[teks(b["masukan"])]) for b in baris]
    if hilang:
        raise SystemExit(f"Belum lengkap: {hilang}")
    nilai_sistem["templat"] = [nilai(b["masukan"], tp.laporan_templat(b["masukan"])) for b in baris]

    rng = random.Random(42)
    ukuran = ("lolos", "fakta_salah", "temuan_hilang", "karangan_atau_klaim", "tanpa_peringatan", "tidak_disebut", "susunan",
              "lolos_setelah_kode")
    hasil = {"tahap": a.tahap, "split": SPLIT[a.tahap], "kunci": KUNCI, "kelompok": {}}
    for nama, syarat in KELOMPOK:
        idx = [i for i, b in enumerate(baris) if syarat(b)]
        if not idx:
            continue
        r = {"n": len(idx)}
        for s in ("qlora", *LLM, "templat"):
            r[s] = {}
            for u in ukuran:
                if s == "qlora":   # rata-rata 3 seed per foto, lalu foto yang diambil ulang
                    v = [sum(nilai_sistem[q][i][u] for q in LLM[:3]) / 3 for i in idx]
                else:
                    v = [int(nilai_sistem[s][i][u]) for i in idx]
                r[s][u] = sum(v) / len(v)
                if u == "lolos":
                    r[s]["lolos_95"] = rentang(v, rng)
        for lawan in ("fewshot", "zeroshot"):
            d = [sum(nilai_sistem[q][i]["lolos"] for q in LLM[:3]) / 3 - nilai_sistem[lawan][i]["lolos"] for i in idx]
            r[f"selisih_qlora_{lawan}"] = {"nilai": sum(d) / len(d), "95": rentang(d, rng) if len(set(d)) > 1 else None}
        hasil["kelompok"][nama] = r
    app = f"qlora{KUNCI['seed_aplikasi']}"
    yolo = [i for i, b in enumerate(baris) if b["asal"] == "yolo"]
    hasil["aplikasi"] = {"seed": KUNCI["seed_aplikasi"], "n_foto": len(yolo), "lolos_mentah": sum(nilai_sistem[app][i]["lolos"] for i in yolo),
                         "lolos_setelah_kode": sum(nilai_sistem[app][i]["lolos_setelah_kode"] for i in yolo),
                         "lolos_akhir": sum(nilai_sistem[app][i]["lolos_setelah_kode"] or nilai_sistem["templat"][i]["lolos"] for i in yolo)}
    hasil["rincian"] = [{"asal": b["asal"], "hafalan": b["hafalan"], "n_temuan": b["masukan"]["total_findings"], "modalitas": b["masukan"]["modality"],
                         **{s: {"lolos": v[i]["lolos"], "masalah": v[i]["pemeriksaan"]["masalah"], "salah": v[i]["pemeriksaan"]["salah"],
                                "tidak_disebut": v[i]["pemeriksaan"]["tidak_disebut"]} for s, v in nilai_sistem.items()}} for i, b in enumerate(baris)]
    (a.out / "hasil.json").write_text(json.dumps(hasil, indent=1, ensure_ascii=False), encoding="utf-8")
    lap = laporan_md(hasil)
    (a.out / "laporan.md").write_text(lap, encoding="utf-8")
    print(lap)


def persen(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def laporan_md(h: dict) -> str:
    L = [f"# {'Uji akhir' if h['tahap'] == 'uji' else 'GLADI, bukan hasil resmi:'} Tahap 2 (data {h['split']})", "",
         f"Pilihan terkunci: epoch {h['kunci']['epoch']}, cara {h['kunci']['cara']}, seed aplikasi {h['kunci']['seed_aplikasi']}.", "",
         "## Laporan yang semua faktanya cocok dengan JSON", "",
         "Tulisan mentah model, tanpa perbaikan kode. Dalam kurung: interval 95%.", "",
         "| Data | n | " + " | ".join(NAMA[s] for s in ("qlora", "fewshot", "zeroshot", "templat")) + " |", "|---|---|---|---|---|---|"]
    for k, r in h["kelompok"].items():
        L.append(f"| {k} | {r['n']} | " + " | ".join(
            f"{persen(r[s]['lolos'])} ({persen(r[s]['lolos_95'][0])}–{persen(r[s]['lolos_95'][1])})" for s in ("qlora", "fewshot", "zeroshot", "templat")) + " |")
    L += ["", "## Tiap seed QLoRA", "", "| Data | Seed 0 | Seed 1 | Seed 2 |", "|---|---|---|---|"]
    L += [f"| {k} | " + " | ".join(persen(r[s]["lolos"]) for s in LLM[:3]) + " |" for k, r in h["kelompok"].items()]
    for k in ("JSONL, masukan baru", "YOLO, semua foto"):
        if k not in h["kelompok"]:
            continue
        r = h["kelompok"][k]
        L += ["", f"## Jenis kesalahan: {k} (n = {r['n']})", "", "Persentase laporan. Satu laporan bisa punya lebih dari satu masalah.", "",
              "| Masalah | " + " | ".join(NAMA[s] for s in ("qlora", "fewshot", "zeroshot")) + " |", "|---|---|---|---|"]
        for u, n in (("fakta_salah", "Ada fakta yang salah"), ("temuan_hilang", "Ada nomor temuan (F1, F2, ...) yang tidak ditulis"),
                     ("karangan_atau_klaim", "Temuan karangan, klaim terlarang, atau menyangkal lesi"),
                     ("tanpa_peringatan", "Tanpa peringatan lesi bisa terlewat"), ("tidak_disebut", "Ada fakta yang tidak disebut atau tidak bisa dibaca pasti"),
                     ("susunan", "Susunan dua blok salah")):
            L.append(f"| {n} | " + " | ".join(persen(r[s][u]) for s in ("qlora", "fewshot", "zeroshot")) + " |")
        for lawan in ("fewshot", "zeroshot"):
            d = r[f"selisih_qlora_{lawan}"]
            ci = f" (95%: {persen(d['95'][0])[:-1]} sampai {persen(d['95'][1])[:-1]})" if d["95"] else ""
            L += ["", f"Selisih QLoRA dan {NAMA[lawan].lower()}: {persen(d['nilai'])[:-1]} poin persen{ci}."]
    p = h["aplikasi"]
    L += ["", "## Setelah kode memasang peringatan", "",
          "Bila tidak ada lesi yang tampil dan model lupa memperingatkan bahwa lesi bisa terlewat, kode memasang kalimat tetapnya. "
          "Perbaikan ini ditentukan setelah melihat validasi, jadi dilaporkan terpisah dari hasil mentah.", "",
          "| Data | QLoRA mentah | QLoRA setelah kode | 3 contoh setelah kode | Tanpa contoh setelah kode |", "|---|---|---|---|---|"]
    L += [f"| {k} | {persen(r['qlora']['lolos'])} | " + " | ".join(persen(r[s]["lolos_setelah_kode"]) for s in ("qlora", "fewshot", "zeroshot")) + " |"
          for k, r in h["kelompok"].items()]
    L += ["", "## Di aplikasi", "", f"Seed {p['seed']}, {p['n_foto']} foto: {p['lolos_mentah']} laporan lolos tanpa bantuan, {p['lolos_setelah_kode']} setelah kode "
          f"memasang peringatan, dan {p['n_foto'] - p['lolos_setelah_kode']} sisanya diganti laporan templat. Setelah itu {p['lolos_akhir']} laporan yang tampil "
          "lolos cek. Angka terakhir bukan kemampuan model.", "",
          "## Batasan", "",
          "- Yang diukur adalah kecocokan laporan dengan JSON, bukan kebenaran klinis. JSON dari YOLO sendiri bisa salah.",
          "- Laporan contoh dibuat dari templat, jadi templat pasti lolos dan menjadi batas atas.",
          "- Pemeriksa mengenali kalimat templat, padanan katanya, dan istilah Inggris dari JSON. Kalimat yang tidak bisa dibaca pasti tercatat "
          "\"tidak disebut\", bukan \"salah\". Jadi laporan model asli bisa gagal karena cara menulisnya, dan baris \"Ada fakta yang salah\" adalah batas bawah.",
          "- Prompt tidak menyebut penomoran F1, F2, dan seterusnya sebagai kewajiban. Model tanpa contoh sering tidak menulisnya, jadi pembanding "
          "yang lebih adil adalah model asli dengan 3 contoh.",
          "- Foto dari pasien yang sama mungkin ada di data latih dan uji, karena dataset tidak memuat ID pasien."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tulis", "ringkas"])
    ap.add_argument("--tahap", choices=list(SPLIT), default="gladi")
    ap.add_argument("--sistem", choices=LLM)
    ap.add_argument("--bagian", choices=["kecil", "besar"])
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--yolo", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=None, help="model asli untuk pembanding; kosong berarti sama dengan saat pelatihan")
    ap.add_argument("--uji-cpu", action="store_true", help="hanya untuk menguji kode dengan model mini")
    a = ap.parse_args()
    if a.mode == "tulis":
        if not a.sistem or not a.bagian or (a.sistem.startswith("qlora") and not a.adapter):
            raise SystemExit("--sistem dan --bagian wajib diisi, dan --adapter wajib untuk qlora")
        mode_tulis(a)
    else:
        mode_ringkas(a)


if __name__ == "__main__":
    main()
