# Tahap 2: dari JSON temuan ke laporan

Melatih Qwen3-VL-8B-Instruct (QLoRA 4-bit, Unsloth) untuk mengubah JSON temuan Tahap 1 menjadi laporan dua blok bagi dokter gigi: draf catatan radiografi, lalu peringatan dan checklist. LLM hanya membaca JSON, bukan foto.

| Berkas | Isi |
| --- | --- |
| `01_test_tahap2.py` | Uji cepat data dan pemeriksa fakta. Tidak perlu GPU |
| `02_cek_laporan.py` | Mencocokkan tiap fakta di laporan dengan JSON temuan |
| `03_latih_qlora.py` | Melatih model, lalu menulis dan memeriksa laporan contoh |
| `04_kaggle_uji_singkat.ipynb` | Notebook Kaggle: 10 langkah latihan dan 5 laporan |

## Data

Tiga berkas dari skrip `04_build_and_validate_jsonl.py`: `train.jsonl` (384 contoh), `val.jsonl` (48), dan `test.jsonl` (48). Datanya disimpan di `endodontic-cdss-data/processed/jsonl` dan tidak ikut di folder ini. Di Kaggle, unggah sebagai Kaggle Dataset.

## Menjalankan

Jalankan dari folder `stage-2`.

    # 1. Periksa data dan kode (komputer biasa, tanpa memasang paket)
    python 01_test_tahap2.py ../../endodontic-cdss-data/processed/jsonl

    # 2. Pasang paket (butuh GPU NVIDIA dan PyTorch versi CUDA; di Kaggle PyTorch sudah ada)
    pip install -r requirements.txt

    # 3. Uji singkat: ukur memori dan waktu
    python 03_latih_qlora.py latih --data <folder_jsonl> --out runs_tahap2/uji_singkat --maks-langkah 10
    python 03_latih_qlora.py laporan --data <folder_jsonl> --out runs_tahap2/uji_singkat --n-laporan 5

    # 4. Latih penuh (ulangi dengan --seed 1 dan 2)
    python 03_latih_qlora.py latih --data <folder_jsonl> --out runs_tahap2/seed0 --seed 0

    # Periksa laporan contoh dalam sebuah JSONL
    python 02_cek_laporan.py <folder_jsonl>/val.jsonl

Di Kaggle, impor `04_kaggle_uji_singkat.ipynb` lewat File > Import Notebook. Pilih GPU T4 x2, nyalakan Internet, tambahkan dataset JSONL, dan centang secret `HF_TOKEN`. Ganti URL repo di sel pertama.

## Hasil yang tersimpan

- `hasil_latih.json`: loss, memori puncak, waktu per langkah, versi paket, dan sidik jari data
- `hasil_laporan.json`: laporan yang ditulis model, laporan acuan, dan hasil pemeriksaannya
- `adapter/`: hasil QLoRA, dipakai bersama model dasarnya
- `checkpoint/`: adapter tiap epoch, hanya pada latihan penuh

## Catatan

- `03_latih_qlora.py` tidak membaca `test.jsonl`. Data uji hanya dipakai sekali, setelah semua pengaturan dikunci.
- `03_latih_qlora.py` mencari `*cek_laporan.py` di folder yang sama. Nama bernomor boleh, asalkan hanya ada satu.
- Laporan contoh dibuat dari templat skrip 04, bukan ditulis dokter gigi. Yang dinilai adalah kesetiaan laporan pada JSON.
- 31 dari 48 input uji juga ada di data latih, jadi hasil untuk 17 input baru dilaporkan terpisah.
- Di blok draf, semua fakta diperiksa. Di blok checklist, yang diperiksa hanya nomor temuan dan tingkat keyakinan.
- Pemeriksa fakta mengenali pola kalimat templat. Kalimat bebas bisa tercatat "tidak disebut" dan perlu dibaca manusia.
- Kode pelatihan sudah diuji di CPU dengan model mini. Pelatihan dengan Unsloth dan model 8B di GPU belum terbukti sampai uji singkat selesai.

## Pekerjaan lanjutan

Perbandingan "JSON polos dan JSON dengan fitur ROI" (T2-09) membutuhkan data latih baru, jadi tidak dikerjakan di versi ini.
