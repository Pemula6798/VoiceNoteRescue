# VoiceNote Rescue

Speech enhancement untuk voice note berbahasa Indonesia yang bising dan sudah terkompresi codec Opus (seperti voice note di aplikasi chat).
Proyek Final Deep Learning (COMP6826001), Kelompok 18.

## Ringkasan

- **Masalah:** voice note sering direkam di tempat bising lalu dikompresi aplikasi chat, sehingga sulit dipahami.
- **Model yang dibandingkan:** Wiener Filter (pembanding non-deep learning), Wave-U-Net (waveform), CRN (magnitudo spektrum), dan DCCRN (spektrum kompleks).
- **Skenario training:** random-mixed (semua kondisi diacak) vs NCCL (Noise-Codec Curriculum Learning, dari kondisi mudah ke sulit).
- **Data:** INDspeech TELDIALOG SVCSR (ucapan bersih), DEMAND (noise, 17 lingkungan), FLEURS id_id (uji luar).
  Kondisi: SNR 15/10/5/0 dB × Opus tanpa kompresi/32/24/16/12 kbps.

## Hasil (INDspeech test, 2.000 file)

| Sistem | PESQ-WB | STOI | SI-SDR (dB) | Parameter |
|---|---|---|---|---|
| Input (tanpa proses) | 1,723 | 0,912 | 2,85 | – |
| Wiener Filter | 1,980 | 0,911 | 4,85 | – |
| DCCRN random | 2,037 | 0,915 | 0,94 | 2,7 juta |
| DCCRN NCCL | 2,075 | 0,916 | 3,94 | 2,7 juta |
| CRN random | 2,047 | 0,920 | 7,64 | 17,6 juta |
| CRN NCCL | **2,136** | 0,921 | **7,89** | 17,6 juta |
| Wave-U-Net random | 1,977 | **0,923** | 5,49 | 6,2 juta |
| Wave-U-Net NCCL | 2,121 | 0,922 | 4,16 | 6,2 juta |

Semua model dilatih 20 epoch dengan learning rate dan batch size hasil grid search.
Di FLEURS (uji luar), semua sistem justru menurunkan skor dibanding input, sehingga generalisasi ke data di luar INDspeech masih menjadi keterbatasan utama.
Hasil lengkap ada di folder `results/`.

## Isi repo

```
notebooks/   notebook Kaggle (dengan output): persiapan data, grid search, 6 run training, evaluasi
results/     hasil evaluasi per file (val, test, fleurs), summary.json, kurva training, history per run
web/         aplikasi web lokal (server Python + HTML/JS)
```

Urutan notebook: `01_preparation` → `02–04` grid search → `05–10` training (Baseline, E1–E5) → `11_eval_all_models`.
Notebook dijalankan di Kaggle (GPU T4) dengan output notebook sebelumnya dipasang lewat *Add Input*.

## Menjalankan web

```
pip install -r requirements.txt
python web/server.py
```

Buka http://127.0.0.1:8000. Tanpa checkpoint, web memakai Wiener Filter.
Untuk memakai model deep learning, taruh checkpoint hasil training di `checkpoints/<arch>_<scenario>/best.pt`
(contoh: `checkpoints/crn_nccl/best.pt`). Checkpoint tidak disertakan di repo ini.

## Penggunaan AI

Sebagian besar kode dibuat dengan bantuan Claude (Anthropic), lalu dijalankan, diperiksa, dan disesuaikan oleh kelompok.
Rincian ada di AI Usage Log pada laporan.
