# Proyek Akhir Multimodal: Kelompok 01 — SIGMA

Cross-modal retrieval pada data budaya Indonesia (SEA-VL Indonesian subset).  
Mata kuliah IF25-40304 Pembelajaran Mesin Multimodal, ITERA — Ganjil 2026/2027.

## Anggota dan peran

| Nama | NIM | Peran |
| :--- | :--- | :--- |
| Willy Syifa Luthfia | 123140071 | 1. Data dan Etika Data |
| George Hansraj | 123140001 | 2. Baseline dan Pipeline |
| Mario Fransiskus Sitepu | 123140023 | 3. Eksperimen Penyejajaran/Fusi |
| Louis Hutabarat | 123140052 | 4. Evaluasi dan Uji Kasus Sulit |
| Annisa Salsabila | 123140070 | 5. Integrasi dan Koordinasi |

## Ringkasan sistem

Sistem melakukan retrieval gambar–teks dua arah pada SEA-VL Indonesian subset. Model akhir menggunakan checkpoint `laion/CLIP-ViT-B-32-xlm-roberta-base-laion5B-s13B-b90k`. Encoder dibekukan (0 parameter dilatih), embedding dinormalisasi L2, lalu ranking dihitung menggunakan cosine similarity. Evaluasi validation mencakup Gambar→Teks ID/EN dan Teks ID/EN→Gambar.

## Struktur repository

| Berkas/folder | Isi |
| :--- | :--- |
| `pipeline-tugas-akhir-pmm.ipynb` | Notebook integrasi end-to-end M1 baseline, M2 model comparison, M3 hard cases, audit, dan M4 inference. |
| `hasil_test_kelompok_01.csv` | Submission final M4 untuk test privat (181 query, 1.810 baris). |
| `data/` | `train_clean.csv` dan `val_clean.csv`; gambar yang dirujuk CSV tidak disimpan di repository. |
| `M0/` | Proposal, pernyataan integritas, dan notebook bundle data. |
| `M1/` | Notebook eksplorasi/audit, notebook baseline, README, dan laporan M1. |
| `M2/` | Notebook eksperimen perbandingan model, README, dan laporan M2. |
| `M3/` | Notebook uji kasus sulit dan analisis limitasi M3. |
| `M4/` | Notebook evaluasi kategori kelas jarang, protokol, dan uji data test. |

Untuk data, repository hanya menyertakan CSV train/validation; gambar yang dirujuk CSV dan bundle test privat tidak disimpan di GitHub. Data lengkap untuk menjalankan pipeline tersedia sebagai input Kaggle. Folder M0–M4 berisi dokumen dan notebook progres; pipeline final serta salinan submission berada di root repository. Jangan publikasikan bundle test privat.

## Menyiapkan Kaggle

- Gunakan runtime **CPU**; GPU tidak diperlukan.
- Buka atau unggah `pipeline-tugas-akhir-pmm.ipynb` dari repository sebagai Kaggle Notebook.
- Tambahkan dataset lengkap sebagai input Kaggle. Untuk M1/M2 dan audit, input harus memuat `train_clean.csv`, `val_clean.csv`, gambar sesuai path pada kolom `file`, serta atribusi data.
- Tambahkan bundle test privat sebagai input Kaggle untuk menjalankan M4. Bundle harus memuat `galeri-test.csv`, `kueri-test.csv`, folder gambar, dan `ATTRIBUTION.md`.
- Aktifkan akses internet Kaggle jika bobot model pretrained belum tersedia di cache.
- Notebook mendeteksi dataset dan bundle test secara otomatis. Jika ada lebih dari satu kandidat atau deteksi gagal, isi `PATH_DATASET_ROOT` dan/atau `M4_BUNDLE_PATH` pada sel konfigurasi dengan path Kaggle yang sesuai.

Salinan CSV di folder `data/` repo bukan pengganti dataset lengkap: gambar dan bundle test tidak ada di sana.

### Menjalankan pipeline

1. Pastikan dataset lengkap dan bundle test privat sudah ditambahkan pada bagian **Input** di Kaggle.
2. Pilih runtime CPU.
3. Jalankan notebook dari atas ke bawah dengan **Run All**. Pipeline integrasi menetapkan `SEED = 0`.
4. Hasil lengkap, termasuk artefak antara, disimpan di `/kaggle/working/Output/`.
5. Submission M4 dibuat di `/kaggle/working/Output/M4_Test_Output/hasil_test_kelompok_01.csv`. Berkas `hasil_test_kelompok_01.csv` di root repository adalah salinan submission final yang disimpan untuk pengumpulan.

Notebook dapat dijalankan di luar Kaggle, tetapi pengguna perlu menyiapkan struktur dataset dan bundle test yang sama serta mengatur path konfigurasi yang sesuai.

### Dependensi untuk eksekusi lokal (opsional)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install numpy pandas pillow matplotlib scikit-learn torch open_clip_torch sentence-transformers transformers sentencepiece protobuf ipython jupyter
```

Model pretrained diunduh saat pertama kali dijalankan, sehingga koneksi internet diperlukan pada proses awal. Setelah bobot tersedia di cache lokal, eksekusi berikutnya dapat memakai cache tersebut.

Untuk menjalankan notebook secara lokal:

```bash
jupyter lab pipeline-tugas-akhir-pmm.ipynb
```

### Notebook milestone terpisah

Notebook pada folder `M1/`–`M4/` merupakan catatan pengerjaan milestone. Notebook audit M1 memakai `SEED = 42`; pipeline integrasi akhir menetapkan `SEED = 0`. Angka pada laporan harus dibaca bersama seed dan tahap eksekusinya, bukan dianggap berasal dari satu run yang sama.

## Konfigurasi dan metrik

- Baseline M1: CLIP ViT-B/32 untuk gambar dan teks Inggris, serta CLIP multilingual untuk teks Indonesia.
- M2: baseline dibandingkan dengan LAION-5B, SigLIP 2, dan NLLB-CLIP. Model terpilih adalah LAION-5B.
- M3: lima pasangan query sulit; kandidat dinilai dengan softmax dua kandidat.
- M4: checkpoint LAION yang sama digunakan untuk membuat ranking Top-10 pada 181 query privat (1.810 baris).
- Metrik retrieval: Recall@1/5/10 dan mAP@1/5/10. Metrik test privat tidak dihitung karena ground truth dipegang dosen.

## Hasil penting yang dapat ditelusuri

- M1 validation, 275 pasangan: G→T ID R@1 0,215; G→T EN 0,440; T ID→G 0,196; T EN→G 0,382.
- M2 LAION-5B: ID→G R@1 0,4255 dan G→ID R@1 0,4873; language gap G→T R@1 −0,0036.
- M3: 5/5 kasus lolos, tetapi probabilitas kandidat benar hanya 50,06%–51,48%, sehingga margin prediksi tipis.
- M4: 416 gambar galeri, 181 query, Top-10 per query, 1.810 baris submission. Inferensi tercatat 81,41 detik pada CPU.
- M4 tidak melakukan perbandingan random split vs grouped split karena pendekatan final memakai encoder pretrained frozen tanpa pelatihan ulang.

## Berkas keluaran

| Berkas/folder | Isi |
| :--- | :--- |
| `Output/M1_Baseline/` | Metrik baseline empat arah dan ranking Top-10. |
| `Output/LAION_Only_Experiment_Results/` | Hasil evaluasi M2 dan biaya komputasi varian. |
| `Output/M3_Hard_Cases/` | Hasil softmax dan rincian lima kasus sulit. |
| `Output/M4_Test_Output/hasil_test_kelompok_01.csv` | Submission Top-10 untuk test privat, dibuat saat notebook dijalankan di Kaggle. |
| `Output/M4_Test_Output/diagnostics/` | Artefak diagnostik internal dari eksekusi; jangan dikirim kecuali diminta dosen. |
| `hasil_test_kelompok_01.csv` | Salinan submission final yang tersedia di root repository. |

Format CSV submission: `arah,query_id,rank,hasil_id`. Setiap query memiliki 10 baris ranking. Ikuti format final yang diumumkan dosen/LMS bila terdapat pembaruan.

## Atribusi

Data: SEA-VL Indonesian subset (`KORIKA-AI/sea-vl_crowdsourcing_id`), diturunkan dari `SEACrowd/sea-vlcrowdsourcing`, lisensi **CC BY-SA 4.0**. Hasil turunan yang dibagikan mengikuti lisensi yang sama.

Cahyawijaya, S., et al. (2025). *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*. ACL.
