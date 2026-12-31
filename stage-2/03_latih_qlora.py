"""Tahap 2: latih QLoRA Qwen3-VL-8B-Instruct dari JSONL, lalu tulis dan periksa laporan.

Dua mode, dijalankan sebagai dua proses supaya adapter yang tersimpan terbukti bisa dimuat ulang:

  python 03_latih_qlora.py latih   --data FOLDER_JSONL --out FOLDER_HASIL --maks-langkah 10
  python 03_latih_qlora.py laporan --data FOLDER_JSONL --out FOLDER_HASIL --n-laporan 5

Tanpa --maks-langkah, mode "latih" memakai --epoch (bawaan 3). Contoh laporan diambil dari val.jsonl.
Berkas uji (test.jsonl) sengaja tidak dibaca di sini.
"""
import unsloth  # noqa: F401  (harus diimpor sebelum transformers)

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from unsloth import FastVisionModel, is_bfloat16_supported

MODEL = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
JUMLAH = {"train": 384, "val": 48}
MAKS_TOKEN = 2048       # contoh terpanjang 1.342 token isi, jadi tidak ada yang terpotong
MAKS_LAPORAN = 1200     # laporan contoh terpanjang 917 token


def muat_pemeriksa():
    """cek_laporan.py di folder yang sama; nama berawalan nomor (mis. 02_cek_laporan.py) juga dikenali."""
    ada = sorted(Path(__file__).resolve().parent.glob("*cek_laporan.py"))
    if len(ada) != 1:
        raise SystemExit(f"Harus ada tepat satu cek_laporan.py di folder skrip, ditemukan: {ada}")
    spec = importlib.util.spec_from_file_location("cek_laporan", ada[0])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def baca(folder: Path, split: str) -> list:
    f = folder / f"{split}.jsonl"
    baris = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(baris) != JUMLAH[split]:
        raise SystemExit(f"{f} berisi {len(baris)} contoh, seharusnya {JUMLAH[split]}")
    return [b["messages"] for b in baris]


def sidik(folder: Path) -> dict:
    return {s: hashlib.sha256((folder / f"{s}.jsonl").read_bytes()).hexdigest() for s in JUMLAH}


def ambil_tokenizer(proc):
    """Unsloth mengembalikan processor (foto + teks). Data kita hanya teks, jadi cukup tokenizernya."""
    return getattr(proc, "tokenizer", proc)


def siapkan(tok, pesan: list) -> dict:
    """Token satu contoh. Label -100 berarti tidak dinilai: hanya jawaban laporan yang dipelajari."""
    awal = tok.apply_chat_template(pesan[:-1], tokenize=False, add_generation_prompt=True)
    penuh = tok.apply_chat_template(pesan, tokenize=False)
    if not penuh.startswith(awal):
        raise SystemExit("Templat percakapan berubah: prompt bukan awalan dari contoh penuh")
    a = tok(awal, add_special_tokens=False)["input_ids"]
    b = tok(penuh[len(awal):], add_special_tokens=False)["input_ids"]
    if len(a) + len(b) > MAKS_TOKEN:
        raise SystemExit(f"Contoh {len(a) + len(b)} token melebihi batas {MAKS_TOKEN}")
    return {"input_ids": a + b, "labels": [-100] * len(a) + b}


def susun_batch(pad: int):
    def f(contoh):
        n = max(len(c["input_ids"]) for c in contoh)
        isi = {"input_ids": [], "labels": [], "attention_mask": []}
        for c in contoh:
            k = n - len(c["input_ids"])
            isi["input_ids"].append(c["input_ids"] + [pad] * k)
            isi["labels"].append(c["labels"] + [-100] * k)
            isi["attention_mask"].append([1] * len(c["input_ids"]) + [0] * k)
        return {k: torch.tensor(v) for k, v in isi.items()}
    return f


def memori_gb() -> float | None:
    return round(torch.cuda.max_memory_reserved() / 1024**3, 2) if torch.cuda.is_available() else None


def versi() -> dict:
    v = {"python": platform.python_version(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    for p in ("unsloth", "transformers", "peft", "trl", "torch", "bitsandbytes", "accelerate"):
        try:
            v[p] = version(p)
        except PackageNotFoundError:
            v[p] = None
    return v


class CatatWaktu(TrainerCallback):
    """Lama tiap langkah. Langkah pertama lebih lambat (pemanasan), jadi dipisahkan saat dirata-rata."""

    def __init__(self):
        self.waktu, self._t = [], None

    def on_step_begin(self, args, state, control, **kw):
        self._t = time.time()

    def on_step_end(self, args, state, control, **kw):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.waktu.append(time.time() - self._t)


def latih(a):
    data = {s: baca(a.data, s) for s in JUMLAH}
    model, proc = FastVisionModel.from_pretrained(
        a.model, max_seq_length=MAKS_TOKEN, load_in_4bit=not a.uji_cpu, use_gradient_checkpointing="unsloth")
    tok = ambil_tokenizer(proc)
    model = FastVisionModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none", random_state=a.seed,
        finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True)
    dilatih = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    if not dilatih or any("visual" in n for n in dilatih):
        raise SystemExit("LoRA salah tempat: harus ada di bagian bahasa dan tidak di bagian foto")
    print(f"Parameter yang dilatih: {sum(dilatih.values()):,}, semuanya di bagian bahasa", flush=True)

    siap = {s: [siapkan(tok, p) for p in v] for s, v in data.items()}
    print("Token terpanjang:", {s: max(len(x["input_ids"]) for x in v) for s, v in siap.items()}, flush=True)

    set_seed(a.seed)
    FastVisionModel.for_training(model)
    uji = a.maks_langkah > 0
    bf16 = (not a.uji_cpu) and is_bfloat16_supported()
    arg = TrainingArguments(
        output_dir=str(a.out / "checkpoint"), seed=a.seed, data_seed=a.seed,
        per_device_train_batch_size=2, gradient_accumulation_steps=4, per_device_eval_batch_size=2,
        num_train_epochs=a.epoch, max_steps=a.maks_langkah if uji else -1,
        learning_rate=a.lr, lr_scheduler_type="linear", warmup_steps=2 if uji else 5, weight_decay=0.001,
        optim="adamw_torch" if a.uji_cpu else "adamw_8bit", bf16=bf16, fp16=(not a.uji_cpu) and not bf16,
        logging_steps=1, eval_strategy="no" if uji else "epoch", save_strategy="no" if uji else "epoch",
        save_only_model=True, prediction_loss_only=True, remove_unused_columns=False, report_to="none", disable_tqdm=True,
        use_cpu=a.uji_cpu, dataloader_pin_memory=not a.uji_cpu)
    jam = CatatWaktu()
    pelatih = Trainer(model=model, args=arg, train_dataset=siap["train"], eval_dataset=siap["val"],
                      data_collator=susun_batch(tok.pad_token_id), callbacks=[jam])
    pelatih.train()
    t = time.time()
    akhir = pelatih.evaluate()
    lama_val = time.time() - t

    riwayat = [{"langkah": x["step"], "loss": x["loss"]} for x in pelatih.state.log_history if "loss" in x]
    val = [{"langkah": x["step"], "loss": x["eval_loss"]} for x in pelatih.state.log_history if "eval_loss" in x]
    if not all(math.isfinite(x["loss"]) for x in riwayat + val):
        raise SystemExit("Loss menjadi NaN atau tak hingga. Hentikan, kirim log-nya.")
    folder = a.out / "adapter"
    model.save_pretrained(str(folder))
    proc.save_pretrained(str(folder))

    per_langkah = sum(jam.waktu[1:]) / max(1, len(jam.waktu) - 1)
    per_epoch = math.ceil(len(siap["train"]) / 8)
    hasil = {
        "versi": versi(), "sha256_data": sidik(a.data), "model": a.model, "seed": a.seed, "rank": a.rank, "lr": a.lr,
        "presisi": "bf16" if bf16 else "fp32" if a.uji_cpu else "fp16", "langkah": len(jam.waktu),
        "memori_puncak_gb": memori_gb(), "detik_langkah_pertama": round(jam.waktu[0], 1),
        "detik_per_langkah": round(per_langkah, 2), "detik_validasi": round(lama_val, 1),
        "perkiraan_menit_3_epoch": round((per_langkah * per_epoch * 3 + lama_val * 3) / 60, 1),
        "loss_latih": riwayat, "loss_val": val, "loss_val_akhir": akhir["eval_loss"],
    }
    (a.out / "hasil_latih.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in hasil.items() if k not in ("loss_latih", "sha256_data")}, indent=2, ensure_ascii=False))


def pilih_contoh(pesan: list, n: int) -> list:
    """Satu masukan per jumlah temuan (0, 1, 2, 3, 4, lalu ulang), selalu sama setiap dijalankan."""
    kelompok = {}
    for i, p in enumerate(pesan):
        kelompok.setdefault(json.loads(p[1]["content"])["total_findings"], []).append(i)
    urut = [k[j] for j in range(max(map(len, kelompok.values()))) for _, k in sorted(kelompok.items()) if j < len(k)]
    return urut[:n]


def laporan(a):
    cek = muat_pemeriksa()
    pesan = baca(a.data, "val")
    sumber = a.model if a.tanpa_adapter else str(a.out / "adapter")
    model, proc = FastVisionModel.from_pretrained(sumber, max_seq_length=4096, load_in_4bit=not a.uji_cpu)
    tok = ambil_tokenizer(proc)
    if not a.tanpa_adapter and not any("lora_" in n for n, _ in model.named_parameters()):
        raise SystemExit("Adapter tidak ikut termuat")
    FastVisionModel.for_inference(model)
    berhenti = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    baris = []
    for i in pilih_contoh(pesan, a.n_laporan):
        p = pesan[i]
        teks = tok.apply_chat_template(p[:-1], tokenize=False, add_generation_prompt=True)
        x = tok(teks, add_special_tokens=False, return_tensors="pt").to(model.device)
        t = time.time()
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=a.maks_token_laporan, do_sample=False, temperature=None, top_p=None,
                               top_k=None, use_cache=True, eos_token_id=berhenti, pad_token_id=tok.pad_token_id)
        lama = time.time() - t
        baru = y[0, x["input_ids"].shape[1]:]
        tulisan = tok.decode(baru, skip_special_tokens=True).strip()
        masukan = json.loads(p[1]["content"])
        h = cek.periksa(masukan, tulisan)
        baris.append({"baris_val": i + 1, "n_temuan": masukan["total_findings"], "detik": round(lama, 1),
                      "token": len(baru), "selesai": int(baru[-1]) in berhenti, "pemeriksaan": h,
                      "laporan": tulisan, "acuan": p[2]["content"]})
        print(f"\n===== val baris {i + 1}, {masukan['total_findings']} temuan, {lama:.0f} detik, "
              f"lolos: {h['lolos']} =====\n{tulisan}", flush=True)
    detik, token = sum(b["detik"] for b in baris), sum(b["token"] for b in baris)
    ringkas = {"versi": versi(), "sumber": sumber, "n_laporan": len(baris), "lolos": sum(b["pemeriksaan"]["lolos"] for b in baris),
               "terpotong": sum(not b["selesai"] for b in baris), "memori_puncak_gb": memori_gb(),
               "detik_per_laporan": round(detik / len(baris), 1), "token_per_detik": round(token / max(detik, 1e-6), 1)}
    nama = "laporan_model_asli.json" if a.tanpa_adapter else "hasil_laporan.json"
    (a.out / nama).write_text(json.dumps({**ringkas, "contoh": baris}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + json.dumps(ringkas, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["latih", "laporan"])
    ap.add_argument("--data", type=Path, required=True, help="folder berisi train.jsonl dan val.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epoch", type=float, default=3)
    ap.add_argument("--maks-langkah", type=int, default=0, help="uji singkat; 0 berarti pelatihan penuh")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n-laporan", type=int, default=5)
    ap.add_argument("--maks-token-laporan", type=int, default=MAKS_LAPORAN)
    ap.add_argument("--tanpa-adapter", action="store_true", help="tulis laporan dengan model asli (pembanding)")
    ap.add_argument("--uji-cpu", action="store_true", help="hanya untuk menguji kode dengan model mini")
    a = ap.parse_args()
    if not a.uji_cpu and not torch.cuda.is_available():
        raise SystemExit("GPU tidak ditemukan. Nyalakan GPU T4 di pengaturan notebook Kaggle.")
    a.out.mkdir(parents=True, exist_ok=True)
    {"latih": latih, "laporan": laporan}[a.mode](a)


if __name__ == "__main__":
    main()
