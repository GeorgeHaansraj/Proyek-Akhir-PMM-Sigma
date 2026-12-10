# Proyek Akhir Multimodal: Kelompok NN

Cross-modal retrieval pada data budaya Indonesia (SEA-VL Indonesian subset).
Mata kuliah IF25-40304 Pembelajaran Mesin Multimodal, ITERA.

## Anggota dan peran

| Nama | NIM | Peran |
| :--- | :--- | :--- |
| Willy Syifa Luthfia | 123140071 | 1. Data dan Etika Data |
| George Hansraj | 123140001 | 2. Baseline dan Pipeline |
| Mario Fransiskus Sitepu | 123140023 | 3. Eksperimen Penyejajaran/Fusi |
| Louis Hutabarat | 123140052 | 4. Evaluasi dan Uji Kasus Sulit |
| Annisa Salsabila | 123140070 | 5. Integrasi dan Koordinasi |

## Persiapan

Python 3.10 atau lebih baru. Tidak membutuhkan GPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy torch transformers sentence-transformers pillow pandas
```

Letakkan bundel dari LMS (`images/`, `train.csv`, `val.csv`, `ATTRIBUTION.md`) di `⟦lokasi⟧`.
Test set tidak disertakan dan tidak dipakai untuk penyetelan.

## Menjalankan ulang

Seed ditetapkan di `⟦berkas / variabel⟧` (`SEED = ⟦nilai⟧`).

```bash
⟦perintah 1: baseline (M1)⟧
⟦perintah 2: varian dan ablation (M2)⟧
⟦perintah 3: uji kasus sulit (M3)⟧
⟦perintah 4: protokol evaluasi dan prediksi test (M4)⟧
```

Perangkat uji: ⟦CPU / RAM⟧. Waktu jalan dari cache kosong: ⟦menit⟧.

## Berkas

| Berkas | Isi |
| :--- | :--- |
| ⟦berkas⟧ | ⟦isi⟧ |

Angka mentah yang dipakai di laporan berada di `⟦folder hasil⟧`.

## Atribusi

Data: SEA-VL Indonesian subset (`KORIKA-AI/sea-vl_crowdsourcing_id`), lisensi CC BY-SA 4.0.
Cahyawijaya et al. (2025), *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural
Vision-Language Dataset for Southeast Asia*, ACL.