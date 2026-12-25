# Tahap 1: deteksi visual sampai JSON bukti

Pasang: `pip install -r requirements.txt` (pasang PyTorch versi CUDA lebih dulu). Jalankan semua perintah dari folder ini (`stage-1`).
Kode, `.venv`, log, bobot, dan hasil disimpan di sini. `../../endodontic-cdss-data` khusus dataset dan hanya dibaca (Ultralytics menulis `labels/*.cache` di sana; hapus setelah selesai). Setelah pelatihan, ganti `<...>` dengan nama run terbaik pada validasi.

    # 0. Periksa kode
    python test_tahap1.py ../../endodontic-cdss-data/scripts/03_radiomic_bridge.py

    # 1. Latih (ulangi dengan --model yolo26s.pt sebagai pembanding)
    python train_yolo.py --modality periapical_2d --data ../../endodontic-cdss-data/processed/yolo_ready/periapical_v1/data.yaml
    python train_yolo.py --modality panoramic_2d --data ../../endodontic-cdss-data/processed/yolo_ready/panoramic_v3/data.yaml

    # 2. Lipatan kalibrasi periapikal (val hanya 47 lesi)
    python train_yolo.py --modality periapical_2d --data ../../endodontic-cdss-data/processed/yolo_ready/periapical_v1/data.yaml --folds 5

    # 3. Kalibrasi (periapikal: ulangi --pair untuk fold0 sampai fold4)
    python calibrate.py --modality panoramic_2d --method isotonic --pair runs_tahap1/<...>/weights/best.pt ../../endodontic-cdss-data/processed/yolo_ready/panoramic_v3/data.yaml --train-labels ../../endodontic-cdss-data/processed/yolo_ready/panoramic_v3/labels/train --out kalibrasi_panoramik.json
    python calibrate.py --modality periapical_2d --method platt --pair runs_tahap1/<fold0>/weights/best.pt runs_tahap1/periapical_2d_folds/fold0.yaml ... --out kalibrasi_periapikal.json

    # 4. Inferensi
    python infer.py --image x.jpg --modality panoramic_2d --weights runs_tahap1/<...>/weights/best.pt --calibration kalibrasi_panoramik.json --thresholds radiomic_thresholds.json

Catatan:
- Set test belum dibaca oleh skrip mana pun di sini.
- `d_ece_calibrated_in_sample` dihitung pada data yang sama dengan kalibrator, jadi terlalu optimistis. Nilai akhirnya diukur pada test.
- Pembagian lipatan belum mengelompokkan citra hampir sama (12 grup pHash pada periapikal).
- Ambang: `radiomic_thresholds.json` = panoramik, `radiomic_thresholds 2.json` = periapikal (dikonfirmasi Nesh).
