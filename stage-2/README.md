# Tahap 2: dari JSON temuan ke laporan

Melatih Qwen3-VL-8B-Instruct (QLoRA 4-bit, Unsloth) untuk mengubah JSON temuan Tahap 1 menjadi laporan dua blok bagi dokter gigi: draf catatan radiografi, lalu peringatan dan checklist. LLM hanya membaca JSON, bukan foto.

| Berkas | Isi |
| --- | --- |
| `01_test_tahap2.py` | Uji cepat data dan pemeriksa fakta. Tidak perlu GPU |
| `02_cek_laporan.py` | Mencocokkan tiap fakta di laporan dengan JSON temuan |
| `03_latih_qlora.py` | Melatih model, lalu menulis dan memeriksa laporan contoh |
| `04_kaggle_uji_singkat.ipynb` | Notebook Kaggle: 10 langkah latihan dan 5 laporan |
| `05_kaggle_latih_penuh.ipynb` | Notebook Kaggle: latihan penuh 3 seed, bobot tiap epoch diunggah ke Hugging Face |
| `06_buat_masukan_yolo.py` | Membuat JSON masukan LLM dari prediksi YOLO yang tersimpan |
| `07_nilai_validasi.py` | Menulis laporan validasi, memeriksanya, dan memilih epoch serta cara |
| `08_kaggle_pilih_epoch.ipynb` | Notebook Kaggle: menjalankan 06 dan 07 untuk ketiga seed |
| `09_templat_laporan.py` | Laporan templat (cadangan dan pembanding), dan kode yang memasang peringatan "lesi bisa terlewat" |
| `10_uji_akhir.py` | Uji akhir: menulis laporan dengan semua sistem, lalu menghitung hasilnya |
| `11_kaggle_uji_akhir.ipynb` | Notebook Kaggle: gladi di data validasi, lalu uji akhir satu kali |
| `12_gguf.py` | Menggabungkan QLoRA ke model asli, lalu menilai versi GGUF di data validasi |
| `13_kaggle_gguf.ipynb` | Notebook Kaggle: membuat dan memeriksa GGUF |
| `pilihan_terkunci.json` | Pilihan yang dikunci sebelum data uji dibuka, beserta sidik jari bobot dan data |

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

Di Kaggle, impor `04_kaggle_uji_singkat.ipynb` lewat File > Import Notebook. Pilih GPU T4 x2, nyalakan Internet, tambahkan dataset JSONL, dan centang secret `HF_TOKEN`. Ganti URL repo di sel pertama. Untuk latihan penuh, impor `05_kaggle_latih_penuh.ipynb` dan jalankan lewat Save & Run All (Commit). Kalau sesi putus, jalankan ulang: seed yang sudah selesai dilewati.

## Memilih epoch dan cara di data validasi

Jalankan `08_kaggle_pilih_epoch.ipynb` setelah ketiga seed selesai. Notebook ini butuh dataset JSONL, dataset foto (`yolo_ready`), dan folder `stage-1` di repo. Aturannya ditetapkan sebelum hasilnya ada:

1. **Epoch:** rata-rata 3 seed dari persentase laporan yang lolos cek fakta. Kalau seri, dipilih epoch yang lebih sedikit. Soalnya hanya masukan yang tidak ada di data latih: masukan baru dari `val.jsonl` dan 60 masukan dari YOLO.
2. **Foto dengan lebih dari 4 temuan:** semua dikirim sekaligus, atau dibagi menjadi kelompok berisi paling banyak 4 lalu digabung kode. Yang lolos lebih banyak dipakai. Kalau seri, dipilih sekaligus.
3. **Seed untuk aplikasi:** laporan lolos terbanyak. Uji akhir tetap melaporkan ketiga seed.

### Hasil validasi dan pilihan yang dikunci (2 Januari 2027)

| Yang dipilih | Laporan lolos cek, rata-rata 3 seed | Pilihan |
| --- | --- | --- |
| Epoch 1 / 2 / 3 | 86,1% / 93,5% / 96,1% | Epoch 3 |
| Lebih dari 4 temuan: sekaligus / dibagi | 82,7% / 78,0% | Sekaligus |
| Seed 0 / 1 / 2 (jumlah laporan lolos) | 145 / 143 / 145 | Seed 0 |

**Peringatan dipasang kode.** Pada foto tanpa lesi yang tampil, model sering lupa memperingatkan bahwa lesi bisa terlewat (30 laporan pada epoch 3 dengan cara sekaligus). Di laporan-laporan itu model menulis "belum memadai untuk menetapkan jenis patosis periapikal spesifik", kalimat templat untuk foto yang ada lesinya. Kode menggantinya dengan kalimat peringatan dari templat yang sama. Di validasi, laporan yang lolos naik dari 222 menjadi 229 dari 231 (sampai 4 temuan) dan dari 211 menjadi 234 dari 255 (lebih dari 4 temuan).

**Catatan jujur.** Kalau peringatan itu dianggap selalu dipasang kode, cara dibagi sedikit unggul (94,5% dibanding 91,8%). Cara sekaligus tetap dipakai karena aturannya ditetapkan sebelum hasilnya ada.

### Perubahan sebelum uji akhir: pemeriksa fakta (2 Januari 2027)

Gladi memperlihatkan bahwa pemeriksa hanya mengenal kata templat. Model asli menulis "kontras jelas (pronounced)" atau "tepi tegas (well-defined)", dan itu dihitung salah walaupun benar. Angka itu menguntungkan QLoRA secara tidak adil, jadi `02_cek_laporan.py` diperbaiki sebelum data uji dibuka:

- Padanan kata, istilah Inggris dari JSON, rentang seperti "F7-F9", dan temuan yang disebut bersama sekarang dikenali.
- Kalimat yang tidak bisa dibaca pasti masuk "tidak disebut", bukan "salah".
- Frasa terlarang di dalam penyangkalan atau pertanyaan tidak lagi dihitung sebagai klaim.

Di validasi, hasil epoch 2 dan 3 serta perbandingan sekaligus dan dibagi tidak berubah sama sekali. Epoch 1 naik dari 86,1% menjadi 87,0%. Semua pilihan tetap sama. Di gladi, model asli dengan 3 contoh naik dari 0 menjadi 9 dari 10 pada masukan sampai 4 temuan, sama dengan QLoRA (9 dari 10). Kosakatanya ditambah setelah membaca keluaran gladi, jadi susunan kata lain di data uji masih bisa tercatat "tidak disebut".

`10_uji_akhir.py` menolak berjalan kalau isi `02_cek_laporan.py` berbeda dari versi yang dikunci.

## Uji akhir

Jalankan `11_kaggle_uji_akhir.ipynb` dua kali: dengan `GLADI = True` (14 masukan dari data validasi), lalu, setelah hasil gladi diperiksa, dengan `GLADI = False` satu kali saja. Notebook menolak uji resmi kalau gladi belum selesai atau hasil resmi sudah ada. Kalau sesi putus, jalankan ulang dengan nilai yang sama.

- **Yang dibandingkan:** QLoRA 3 seed, model asli tanpa contoh, model asli dengan 3 contoh dari data latih, dan templat.
- **Datanya:** `test.jsonl` (17 masukan baru dan 31 yang ada di data latih, terpisah) dan keluaran YOLO di 455 foto uji.
- **Hasil utama:** persentase tulisan mentah model yang semua faktanya cocok dengan JSON, rata-rata 3 seed. Hasil setelah kode memasang peringatan dan hasil akhir aplikasi dilaporkan terpisah.
- **Interval 95%:** bootstrap per foto, 2.000 kali. Kalau semua laporan lolos atau semua gagal, dipakai batas binomial eksak.

### Hasil uji akhir (2 Januari 2027)

Persentase laporan yang semua faktanya cocok dengan JSON, tulisan asli model:

| Data | QLoRA, rata-rata 3 seed | Model asli, 3 contoh | Model asli, tanpa contoh |
| --- | --- | --- | --- |
| 17 masukan baru | 94,1% | 70,6% | 0% |
| 455 foto, JSON dari YOLO | 96,3% | 47,9% | 0,2% |

Setelah kode memasang peringatan, QLoRA menjadi 98,9% di 455 foto. Dari 237 laporan model asli dengan 3 contoh yang gagal, 156 gagal hanya karena kalimatnya tidak bisa dibaca pasti oleh pemeriksa. Kalau semuanya dianggap benar, angkanya 82,2%. Analisis itu ditambahkan setelah hasilnya terlihat. Uji akhir tidak diulang.

## GGUF untuk jalan lokal

Jalankan `13_kaggle_gguf.ipynb` (GPU T4 x2, Internet, dataset JSONL, `HF_TOKEN`; dataset foto tidak perlu). Hasilnya masuk ke `runs_tahap2/gguf` di Hugging Face.

- **Isi:** QLoRA seed 0 digabung ke Qwen3-VL-8B-Instruct, lalu dikecilkan. Bagian penglihatan tidak ikut, karena LLM hanya membaca JSON.
- **Pemeriksaan:** 162 masukan validasi yang sama dengan notebook 08, dibandingkan dengan model 4-bit yang diuji. Data uji tidak dibuka lagi.
- **Syarat, ditetapkan sebelum hasilnya ada:** laporan yang lolos setelah kode memasang peringatan paling banyak turun 5 poin. Laporan yang gagal tetap diganti templat, jadi penurunan kecil hanya membuat templat lebih sering dipakai. Urutan yang dicoba: Q4_K_M, Q5_K_M, Q8_0.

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
- Pemeriksa fakta mengenali kalimat templat, padanan katanya, dan istilah Inggris dari JSON. Kalimat lain bisa tercatat "tidak disebut" dan perlu dibaca manusia.
- Uji singkat di Kaggle T4 (10 langkah): memori puncak 13,4 dari 14,56 GB, 18,6 detik per langkah, 13 detik per laporan. Sebagian memori itu dipakai Unsloth untuk mempercepat latihan. Notebook 05 membatasinya, dan mengulang seed dalam mode hemat kalau memori habis.

## Pekerjaan lanjutan

Perbandingan "JSON polos dan JSON dengan fitur ROI" (T2-09) membutuhkan data latih baru, jadi tidak dikerjakan di versi ini.
