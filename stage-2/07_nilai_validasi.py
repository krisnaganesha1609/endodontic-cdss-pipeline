"""Pilih epoch dan cara menangani lebih dari 4 temuan, hanya dengan data validasi.

  # Langkah A: nilai satu checkpoint (ulangi untuk tiap seed dan epoch)
  python 07_nilai_validasi.py tulis --adapter runs_tahap2/seed0/checkpoint/checkpoint-48 --tugas epoch \\
      --masukan MASUKAN_JSONL... --jsonl FOLDER_JSONL --out runs_tahap2/validasi/seed0_ep1_epoch.json
  # Langkah B: pada epoch terpilih, bandingkan "sekaligus" dan "bagi"
  python 07_nilai_validasi.py tulis --adapter ... --tugas sekaligus|bagi --masukan ... --out ...
  python 07_nilai_validasi.py ringkas --out runs_tahap2/validasi

Aturan, ditetapkan sebelum hasilnya ada:
  1. Epoch: rata-rata 3 seed dari persentase laporan yang lolos cek fakta. Tertinggi menang; seri: epoch lebih sedikit.
  2. Lebih dari 4 temuan: cara dengan rata-rata lolos tertinggi. Seri: "sekaligus", karena lebih sederhana.
  3. Seed untuk aplikasi: laporan lolos terbanyak pada kedua tugas validasi. Seri: nomor seed terkecil.
Uji akhir tetap melaporkan ketiga seed.
"""
import argparse
import importlib.util
import json
import random
import re
import shutil
import time
from pathlib import Path

SINI = Path(__file__).resolve().parent
N_YOLO = 60          # masukan YOLO unik (0-4 temuan) untuk memilih epoch
LESI = "periapical_lesion"


def muat(pola: str, nama: str):
    ada = sorted(SINI.glob(pola))
    if len(ada) != 1:
        raise SystemExit(f"Harus ada tepat satu {pola} di {SINI}, ditemukan: {ada}")
    spec = importlib.util.spec_from_file_location(nama, ada[0])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cek = muat("*cek_laporan.py", "cek_laporan")


# ---------- Bagi per 4, lalu gabung ----------


def bagi(payload: dict, maks: int = 4) -> list:
    """Kelompok seimbang (5 -> 3+2, bukan 4+1). Tiap kelompok dinomori ulang F1..Fk seperti data latih."""
    f = payload["findings"]
    k = -(-len(f) // maks)
    dasar, sisa = divmod(len(f), k)
    hasil, awal = [], 0
    for i in range(k):
        n = dasar + (i < sisa)
        isi = [{**x, "finding_id": f"F{j}"} for j, x in enumerate(f[awal:awal + n], 1)]
        hasil.append((awal, {**payload, "total_findings": n, "findings": isi}))
        awal += n
    return hasil


def gabung(payload: dict, bagian: list) -> str | None:
    """Satukan laporan kelompok. None bila ada kelompok yang gagal cek, karena susunannya tidak bisa dipercaya."""
    if not all(cek.periksa(p, t)["lolos"] for (_, p), t in bagian):
        return None
    pecah = []
    for (awal, p), t in bagian:
        t = re.sub(r"\bF(\d+)\b", lambda m: f"F{int(m.group(1)) + awal}", t)
        draf, cl = t.split(cek.JUDUL_CEK, 1)
        kalimat = [m.group() for m in re.finditer(r"\bF\d+\b.*?\.(?=\s|$)", draf)]
        if len(kalimat) != len(p["findings"]):
            return None
        pecah.append((p, draf, kalimat, [b for b in cl.splitlines()[1:] if b.strip().startswith("*")], cl.splitlines()[0]))
    ada_lesi = any(f["class"] == LESI for f in payload["findings"])
    # Pembuka dan penutup diambil dari kelompok yang memuat lesi, supaya laporan tidak menyangkal lesi di kelompok lain.
    utama = next((x for x in pecah if any(f["class"] == LESI for f in x[0]["findings"])), pecah[0])
    a = utama[1].index(utama[2][0])
    b = utama[1].index(utama[2][-1]) + len(utama[2][-1])
    pembuka = re.sub(r"teridentifikasi \d+ temuan", f"teridentifikasi {len(payload['findings'])} temuan", utama[1][:a])
    draf = pembuka + " ".join(k for x in pecah for k in x[2]) + utama[1][b:]
    khusus = [c for x in pecah for c in x[3] if re.search(r"\bF\d+\b", c)]
    umum = []
    for x in [utama] + [y for y in pecah if y is not utama]:
        for c in x[3]:
            if re.search(r"\bF\d+\b", c) or c in umum or (ada_lesi and "tidak ada kandidat lesi" in c.lower()):
                continue
            umum.append(c)
    return draf + cek.JUDUL_CEK + utama[4] + "\n" + "\n".join(khusus + umum)


# ---------- Data validasi ----------


def baca_yolo(berkas: list) -> list:
    baris = [json.loads(x) for f in berkas for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(baris) != 453:
        raise SystemExit(f"Masukan YOLO validasi berisi {len(baris)} citra, seharusnya 453 (67 periapikal, 386 panoramik)")
    return baris


def unik(daftar: list) -> list:
    return list({json.dumps(p, ensure_ascii=False): p for p in daftar}.values())


def soal(a) -> list:
    yolo = [b["masukan"] for b in baca_yolo(a.masukan)]
    if a.tugas != "epoch":
        return [("yolo", p) for p in unik([p for p in yolo if p["total_findings"] > 4])]
    baca = lambda s: [json.loads(json.loads(x)["messages"][1]["content"]) for x in
                      (a.jsonl / f"{s}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    latih = {json.dumps(p, sort_keys=True) for p in baca("train")}
    baru = [p for p in unik(baca("val")) if json.dumps(p, sort_keys=True) not in latih]
    kecil = [p for p in unik([p for p in yolo if p["total_findings"] <= 4]) if json.dumps(p, sort_keys=True) not in latih]
    ambil = random.Random(0).sample(kecil, min(N_YOLO, len(kecil)))
    return [("jsonl_baru", p) for p in baru] + [("yolo", p) for p in ambil]


# ---------- Menulis laporan ----------


def buat_penulis(adapter: Path | None, ukuran_batch: int, uji_cpu: bool, model_asli: str | None = None, contoh: tuple = ()):
    """adapter None: model asli sebagai pembanding. contoh: pasangan (JSON, laporan) untuk few-shot."""
    lat = muat("*latih_qlora.py", "latih_qlora")
    import torch
    if adapter and not (adapter / "tokenizer_config.json").exists():   # checkpoint per epoch tidak menyimpan tokenizer
        for f in (adapter.parent.parent / "adapter").iterdir():
            if not f.name.startswith("adapter_") and f.name != "README.md":
                shutil.copy(f, adapter / f.name)
    model, proc = lat.FastVisionModel.from_pretrained(str(adapter or model_asli or lat.MODEL), max_seq_length=8192 if contoh else 4096, load_in_4bit=not uji_cpu)
    tok = lat.ambil_tokenizer(proc)
    if any("lora_" in n for n, _ in model.named_parameters()) != bool(adapter):
        raise SystemExit("Adapter tidak ikut termuat" if adapter else "Model pembanding ternyata memuat adapter")
    tengah = [m for p, t in contoh for m in ({"role": "user", "content": json.dumps(p, ensure_ascii=False)},
                                             {"role": "assistant", "content": t})]
    lat.FastVisionModel.for_inference(model)
    tok.padding_side = "left"   # jawaban harus langsung menyambung prompt
    berhenti = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]

    def tulis(sistem: str, daftar: list) -> list:
        """Laporan untuk tiap masukan. Panjang yang mirip dikumpulkan dalam satu batch."""
        urut = sorted(range(len(daftar)), key=lambda i: daftar[i]["total_findings"])
        hasil = [None] * len(daftar)
        i = 0
        while i < len(urut):
            n_besar = daftar[urut[min(i + ukuran_batch, len(urut)) - 1]]["total_findings"]
            grup = urut[i:i + (ukuran_batch if n_besar <= 4 else max(1, ukuran_batch // 2))]
            teks = [tok.apply_chat_template([{"role": "system", "content": sistem}, *tengah,
                                             {"role": "user", "content": json.dumps(daftar[j], ensure_ascii=False)}],
                                            tokenize=False, add_generation_prompt=True) for j in grup]
            x = tok(teks, add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
            # Laporan contoh: paling panjang 282 token (0 temuan), sekitar 160 token tambahan per temuan.
            batas = 8 if uji_cpu else 500 + 220 * max(daftar[j]["total_findings"] for j in grup)
            t = time.time()
            with torch.inference_mode():
                y = model.generate(**x, max_new_tokens=batas, do_sample=False, temperature=None, top_p=None, top_k=None,
                                   use_cache=True, eos_token_id=berhenti, pad_token_id=tok.pad_token_id)
            for j, z in zip(grup, y[:, x["input_ids"].shape[1]:]):
                hasil[j] = tok.decode(z, skip_special_tokens=True).strip()
            i += len(grup)
            print(f"{i}/{len(urut)} laporan, {time.time() - t:.0f} detik untuk {len(grup)} laporan terakhir", flush=True)
        return hasil

    return tulis


def nilai(tugas: str, daftar: list, sistem: str, tulis) -> list:
    if tugas != "bagi":
        laporan = tulis(sistem, [p for _, p in daftar])
    else:
        kelompok = [bagi(p) for _, p in daftar]
        rata = tulis(sistem, [q for k in kelompok for _, q in k])
        laporan, i = [], 0
        for (_, p), k in zip(daftar, kelompok):
            teks = rata[i:i + len(k)]
            i += len(k)
            laporan.append(gabung(p, list(zip(k, teks))) or "GAGAL DIGABUNG\n" + "\n---\n".join(teks))
    baris = []
    for (asal, p), t in zip(daftar, laporan):
        h = cek.periksa(p, t)
        baris.append({"asal": asal, "n_temuan": p["total_findings"], "modalitas": p["modality"], "lolos": h["lolos"],
                      "pemeriksaan": h, "masukan": p, "laporan": t})
    return baris


def mode_tulis(a):
    if a.out.exists():
        print("Sudah ada, dilewati:", a.out)
        return
    sistem = json.loads((a.jsonl / "val.jsonl").read_text(encoding="utf-8").splitlines()[0])["messages"][0]["content"]
    daftar = soal(a)
    t = time.time()
    baris = nilai(a.tugas, daftar, sistem, buat_penulis(a.adapter, a.batch, a.uji_cpu))
    isi = {"seed": a.seed, "epoch": a.epoch, "tugas": a.tugas, "n": len(baris), "lolos": sum(b["lolos"] for b in baris),
           "menit": round((time.time() - t) / 60, 1), "contoh": baris}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sementara = a.out.with_suffix(".tmp")
    sementara.write_text(json.dumps(isi, indent=1, ensure_ascii=False), encoding="utf-8")
    sementara.replace(a.out)
    print(f"seed {a.seed} epoch {a.epoch} {a.tugas}: lolos {isi['lolos']} dari {isi['n']}, {isi['menit']} menit")


# ---------- Memilih ----------


def pilih(hasil: list) -> dict:
    """hasil: daftar isi berkas mode tulis. Mengembalikan pilihan yang sudah bisa ditentukan."""
    def rata(kunci: str, tugas: str, epoch=None) -> dict:
        d = {}
        for h in hasil:
            if (h["tugas"] in ("sekaligus", "bagi") if tugas == "banyak" else h["tugas"] == tugas) and epoch in (None, h["epoch"]):
                d.setdefault(h[kunci], {})[h["seed"]] = h["lolos"] / h["n"]
        kurang = {k: sorted(v) for k, v in d.items() if len(v) != 3}
        return {} if kurang or not d else {k: sum(v.values()) / 3 for k, v in d.items()}

    r = {"rata_epoch": rata("epoch", "epoch")}
    if set(r["rata_epoch"]) != {1, 2, 3}:
        return {**r, "epoch": None}
    r["epoch"] = min(r["rata_epoch"], key=lambda e: (-round(r["rata_epoch"][e], 9), e))
    r["rata_cara"] = rata("tugas", "banyak", r["epoch"])
    if set(r["rata_cara"]) != {"sekaligus", "bagi"}:
        return {**r, "cara": None}
    r["cara"] = "bagi" if round(r["rata_cara"]["bagi"], 9) > round(r["rata_cara"]["sekaligus"], 9) else "sekaligus"
    r["lolos_per_seed"] = {s: sum(h["lolos"] for h in hasil if h["seed"] == s and h["epoch"] == r["epoch"]
                                  and h["tugas"] in ("epoch", r["cara"])) for s in (0, 1, 2)}
    r["seed_aplikasi"] = min(r["lolos_per_seed"], key=lambda s: (-r["lolos_per_seed"][s], s))
    return r


def mode_ringkas(a):
    hasil = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(a.out.glob("seed*.json"))]
    for h in hasil:
        print(f"seed {h['seed']} epoch {h['epoch']} {h['tugas']:<9} lolos {h['lolos']:>3} dari {h['n']}")
    r = pilih(hasil)
    (a.out / "pilihan.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(r, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tulis", "ringkas"])
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--tugas", choices=["epoch", "sekaligus", "bagi"])
    ap.add_argument("--masukan", type=Path, nargs="+")
    ap.add_argument("--jsonl", type=Path, help="folder berisi train.jsonl dan val.jsonl")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epoch", type=int)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uji-cpu", action="store_true", help="hanya untuk menguji kode dengan model mini")
    a = ap.parse_args()
    if a.mode == "tulis":
        kurang = [k for k in ("adapter", "tugas", "masukan", "jsonl", "seed", "epoch") if getattr(a, k) is None]
        if kurang:
            raise SystemExit(f"Argumen belum diisi: {kurang}")
        mode_tulis(a)
    else:
        mode_ringkas(a)


if __name__ == "__main__":
    main()
