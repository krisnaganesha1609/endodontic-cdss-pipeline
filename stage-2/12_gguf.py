"""Ubah model Tahap 2 ke GGUF supaya bisa jalan lokal, lalu periksa apakah laporannya tetap baik.

  python 12_gguf.py gabung --dasar FOLDER_MODEL_ASLI --adapter CHECKPOINT --out FOLDER_GABUNGAN
  python 12_gguf.py nilai  --server llama-server --gguf MODEL.gguf --acuan seed0_ep3_epoch.json seed0_ep3_sekaligus.json \\
      --tokenizer FOLDER_TOKENIZER --jsonl FOLDER_JSONL --gpu 0 --bagian 0/2 --out nilai_Q4_K_M_0.json
  python 12_gguf.py ringkas --nama Q4_K_M --acuan ... --hasil nilai_Q4_K_M_0.json nilai_Q4_K_M_1.json --out hasil_Q4_K_M.json

Pemeriksaannya hanya memakai data validasi, yaitu masukan yang sama dengan notebook 08. Data uji tidak dibuka lagi.

Aturan menerima, ditetapkan sebelum hasilnya ada: persentase laporan yang lolos setelah kode memasang peringatan paling
banyak turun 5 poin dari model 4-bit yang diuji. Alasannya, laporan yang gagal selalu diganti templat, jadi penurunan kecil
hanya membuat templat lebih sering dipakai. Kalau gagal, ukuran yang lebih besar dicoba: Q4_K_M, Q5_K_M, lalu Q8_0.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

SINI = Path(__file__).resolve().parent
TOLERANSI = 0.05


def muat(pola: str, nama: str):
    ada = sorted(SINI.glob(pola))
    if len(ada) != 1:
        raise SystemExit(f"Harus ada tepat satu {pola} di {SINI}, ditemukan: {ada}")
    spec = importlib.util.spec_from_file_location(nama, ada[0])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


KUNCI = json.loads((SINI / "pilihan_terkunci.json").read_text(encoding="utf-8"))


# ---------- Menggabungkan QLoRA ke model asli ----------


def mode_gabung(a):
    """W baru = W + B x A x (alpha / r), per berkas bobot, jadi RAM yang dipakai hanya sebesar satu berkas."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    berkas = a.adapter / "adapter_model.safetensors"
    if hashlib.sha256(berkas.read_bytes()).hexdigest() != KUNCI["sha256_adapter"][str(KUNCI["seed_aplikasi"])] and not a.uji_cpu:
        raise SystemExit(f"{berkas} bukan bobot yang dikunci")
    kfg = json.loads((a.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if kfg.get("use_dora") or kfg.get("use_rslora") or kfg["bias"] != "none" or kfg.get("modules_to_save") or kfg.get("rank_pattern") or kfg.get("alpha_pattern"):
        raise SystemExit("Jenis adapter ini tidak didukung oleh penggabungan sederhana")
    skala = kfg["lora_alpha"] / kfg["r"]
    lora = {}
    for k, v in load_file(berkas).items():
        m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.(?:default\.)?weight", k)
        if not m:
            raise SystemExit(f"Nama bobot adapter tidak dikenal: {k}")
        lora.setdefault(m[1] + ".weight", {})[m[2]] = v.float()
    bobot, ada = sorted(a.dasar.glob("*.safetensors")), set()
    for f in bobot:
        with safe_open(f, "pt") as s:
            ada |= set(s.keys())
    if not set(lora) <= ada:
        raise SystemExit(f"Bobot adapter tanpa pasangan di model asli: {sorted(set(lora) - ada)[:5]}")
    a.out.mkdir(parents=True, exist_ok=True)
    dipakai = set()
    for f in bobot:
        isi = {}
        with safe_open(f, "pt") as s:
            for k in s.keys():
                w = s.get_tensor(k)
                if k in lora:
                    w = (w.float() + lora[k]["B"] @ lora[k]["A"] * skala).to(w.dtype)
                    if not torch.isfinite(w).all():
                        raise SystemExit(f"Hasil gabungan {k} tidak terhingga")
                    dipakai.add(k)
                isi[k] = w
        save_file(isi, a.out / f.name, metadata={"format": "pt"})
        del isi
        if a.hapus_dasar:
            f.unlink()
        print("Selesai", f.name, flush=True)
    for f in a.dasar.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy(f, a.out / f.name)
    print(f"Tergabung: {len(dipakai)} lapisan, skala {skala}")


# ---------- Menulis laporan dengan llama.cpp ----------


def minta(port: int, jalur: str, isi: dict | None = None, batas: int = 1800) -> dict:
    data = None if isi is None else json.dumps(isi).encode()
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{jalur}", data, {"Content-Type": "application/json"}), timeout=batas) as r:
        return json.loads(r.read())


def jalankan_server(a, port: int):
    log = open(a.out.with_suffix(".log"), "w")
    lapis = "0" if a.gpu is None else "99"
    p = subprocess.Popen([str(a.server), "-m", str(a.gguf), "-c", "8192", "-np", "1", "-ngl", lapis, "--host", "127.0.0.1", "--port", str(port), "--jinja"],
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": "" if a.gpu is None else str(a.gpu)}, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        if p.poll() is not None:
            break
        try:
            if minta(port, "/health", batas=5).get("status") == "ok":
                return p
        except OSError:
            pass
        time.sleep(1)
    p.kill()
    raise SystemExit("llama-server gagal menyala:\n" + a.out.with_suffix(".log").read_text(errors="replace")[-2000:])


def memori_gpu(gpu: int) -> float | None:
    try:
        r = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        return round(float(r.stdout.strip()) / 1024, 2)
    except (OSError, ValueError):
        return None


def baca_acuan(berkas: list) -> list:
    return [b for f in berkas for b in json.loads(f.read_text(encoding="utf-8"))["contoh"]]


def mode_nilai(a):
    if a.out.exists():
        print("Sudah ada, dilewati:", a.out)
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.tokenizer))
    sistem = json.loads((a.jsonl / "val.jsonl").read_text(encoding="utf-8").splitlines()[0])["messages"][0]["content"]
    i, n = map(int, a.bagian.split("/"))
    daftar = list(enumerate(baca_acuan(a.acuan)))[i::n][:a.maks]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    port = 8090 + i + (0 if a.gpu is not None else 50)
    p = jalankan_server(a, port)
    hasil, token_sama, templat_sama = [], True, True
    try:
        for j, (idx, b) in enumerate(daftar, 1):
            pesan = [{"role": "system", "content": sistem}, {"role": "user", "content": json.dumps(b["masukan"], ensure_ascii=False)}]
            teks = tok.apply_chat_template(pesan, tokenize=False, add_generation_prompt=True)
            ids = tok(teks, add_special_tokens=False)["input_ids"]
            # Aplikasi nanti mengirim teks, jadi tokenizer dan templat percakapan di GGUF harus sama dengan saat pelatihan.
            token_sama &= minta(port, "/tokenize", {"content": teks, "add_special": False, "parse_special": True})["tokens"] == ids
            templat_sama &= minta(port, "/apply-template", {"messages": pesan})["prompt"] == teks
            batas = 8 if a.uji_cpu else 500 + 220 * b["masukan"]["total_findings"]   # batas yang sama dengan skrip 07
            t = time.time()
            r = minta(port, "/completion", {"prompt": ids, "n_predict": batas, "temperature": 0, "cache_prompt": False})
            hasil.append({"no": idx, "laporan": r["content"].strip(), "detik": round(time.time() - t, 1), "token": r["tokens_predicted"],
                          "token_per_detik": round(r["timings"]["predicted_per_second"], 1), "terpotong": r["tokens_predicted"] >= batas})
            if j % 5 == 0 or j == len(daftar):
                print(f"{j}/{len(daftar)} laporan, {hasil[-1]['detik']} detik untuk yang terakhir", flush=True)
        memori = None if a.gpu is None else memori_gpu(a.gpu)
    finally:
        p.terminate()
        p.wait(60)
    sementara = a.out.with_suffix(".tmp")
    sementara.write_text(json.dumps({"gguf": a.gguf.name, "gpu": a.gpu, "memori_gb": memori, "token_sama": token_sama, "templat_sama": templat_sama,
                                     "isi": hasil}, indent=1, ensure_ascii=False), encoding="utf-8")
    sementara.replace(a.out)
    print(f"{a.gguf.name} bagian {a.bagian}: {len(hasil)} laporan, rata-rata {sum(h['detik'] for h in hasil) / len(hasil):.0f} detik")


# ---------- Membandingkan ----------


def mode_ringkas(a):
    cek, tp = muat("*cek_laporan.py", "cek_laporan"), muat("*templat_laporan.py", "templat_laporan")
    acuan = baca_acuan(a.acuan)
    bagian = [json.loads(f.read_text(encoding="utf-8")) for f in a.hasil]
    baru = {h["no"]: h for b in bagian for h in b["isi"]}
    if set(baru) != set(range(len(acuan))):
        raise SystemExit(f"Baru {len(baru)} dari {len(acuan)} laporan yang ada")

    def hitung(laporan: list) -> dict:
        h = [(cek.periksa(b["masukan"], t), cek.periksa(b["masukan"], tp.lengkapi_peringatan(b["masukan"], t))["lolos"]) for b, t in zip(acuan, laporan)]
        pecah = lambda syarat: f"{sum(x[1] for x, b in zip(h, acuan) if syarat(b))} dari {sum(map(syarat, acuan))}"
        return {"lolos_mentah": sum(x["lolos"] for x, _ in h), "lolos_setelah_kode": sum(y for _, y in h), "fakta_salah": sum(bool(x["salah"]) for x, _ in h),
                "setelah_kode_0_4_temuan": pecah(lambda b: b["n_temuan"] <= 4), "setelah_kode_lebih_4_temuan": pecah(lambda b: b["n_temuan"] > 4)}

    lama, kini = hitung([b["laporan"] for b in acuan]), hitung([baru[i]["laporan"] for i in range(len(acuan))])
    turun = (lama["lolos_setelah_kode"] - kini["lolos_setelah_kode"]) / len(acuan)
    detik = sorted(h["detik"] for h in baru.values())
    r = {"nama": a.nama, "n": len(acuan), "model_4bit_yang_diuji": lama, "gguf": kini, "turun_poin_persen": round(100 * turun, 1),
         "teks_sama_persis": sum(baru[i]["laporan"] == b["laporan"] for i, b in enumerate(acuan)),
         "terpotong": sum(h["terpotong"] for h in baru.values()), "token_sama": all(b["token_sama"] for b in bagian),
         "templat_sama": all(b["templat_sama"] for b in bagian), "memori_gpu_gb": max((b["memori_gb"] or 0 for b in bagian)),
         "detik_per_laporan": {"median": detik[len(detik) // 2], "terlama": detik[-1]}}
    r["diterima"] = turun <= TOLERANSI + 1e-9 and r["token_sama"]
    a.out.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(r, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gabung", "nilai", "ringkas"])
    for n in ("dasar", "adapter", "server", "gguf", "tokenizer", "jsonl"):
        ap.add_argument(f"--{n}", type=Path)
    ap.add_argument("--acuan", type=Path, nargs="+")
    ap.add_argument("--hasil", type=Path, nargs="+")
    ap.add_argument("--nama")
    ap.add_argument("--gpu", type=int, help="nomor GPU; tanpa ini berjalan di CPU")
    ap.add_argument("--bagian", default="0/1")
    ap.add_argument("--maks", type=int, help="hanya sekian laporan pertama")
    ap.add_argument("--hapus-dasar", action="store_true", help="hapus tiap berkas model asli setelah digabung, untuk menghemat disk")
    ap.add_argument("--uji-cpu", action="store_true", help="hanya untuk menguji kode dengan model mini")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    wajib = {"gabung": ("dasar", "adapter"), "nilai": ("server", "gguf", "acuan", "tokenizer", "jsonl"), "ringkas": ("acuan", "hasil", "nama")}[a.mode]
    kurang = [k for k in wajib if getattr(a, k) is None]
    if kurang:
        raise SystemExit(f"Argumen belum diisi: {kurang}")
    {"gabung": mode_gabung, "nilai": mode_nilai, "ringkas": mode_ringkas}[a.mode](a)


if __name__ == "__main__":
    main()
