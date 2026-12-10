# Proyek Akhir Multimodal: Kelompok 01 — SIGMA

Cross-modal retrieval pada data budaya Indonesia (SEA-VL Indonesian subset).  
Mata kuliah IF25-40304 Pembelajaran Mesin Multimodal, ITERA — Ganjil 2026/2027.

## Anggota dan peran

| Nama | NIM | Peran |
| :--- | :--- | :--- |
| Willy Syifa Luthfia | 123140071* | 1. Data dan Etika Data |
| George Hansraj | 123140001 | 2. Baseline dan Pipeline |
| Mario Fransiskus Sitepu | 123140023 | 3. Eksperimen Penyejajaran/Fusi |
| Louis Hutabarat | 123140052 | 4. Evaluasi dan Uji Kasus Sulit |
| Annisa Salsabila | 123140070 | 5. Integrasi dan Koordinasi |

\*NIM Willy tertulis 123140070 pada laporan M1, tetapi 123140071 pada dokumen M0, M3, dan M4. README ini memakai 123140071 karena konsisten pada tiga dokumen; mohon konfirmasi sebelum publikasi.

## Ringkasan sistem

Sistem melakukan retrieval gambar–teks dua arah pada SEA-VL Indonesian subset. Model akhir menggunakan checkpoint `laion/CLIP-ViT-B-32-xlm-roberta-base-laion5B-s13B-b90k`. Encoder dibekukan (0 parameter dilatih), embedding dinormalisasi L2, lalu ranking dihitung menggunakan cosine similarity. Evaluasi validation mencakup Gambar→Teks ID/EN dan Teks ID/EN→Gambar.

## Struktur berkas yang diberikan

| Berkas | Isi |
| :--- | :--- |
| `pipeline-tugas-akhir-pmm.ipynb` | Notebook integrasi end-to-end M1 baseline, M2 model comparison, M3 hard cases, audit, M4 inference. |
| `M0_T01.zip` | Proposal M0 dan pernyataan integritas. |
| `M1_T01.zip` | Notebook eksplorasi/audit data, notebook baseline, `val_clean.csv`, hasil evaluasi, dan laporan M1. |
| `M2_T01.zip` | Notebook dan laporan eksperimen M2. |
| `M3_T01.zip` | Notebook uji kasus sulit dan pernyataan etika/limitasi M3. |
| `M4_T01.zip` | Protokol M4 dan CSV prediksi test privat. |
| `final.zip` | Template laporan ringkasan, instruksi dosen, template README, dan template CSV. |

## Persiapan

- Python 3.10 atau lebih baru.
- Runtime CPU; GPU tidak diperlukan.
- Dataset SEA-VL Indonesian subset dari LMS, termasuk `train_clean.csv`, `val_clean.csv`, folder `images/`, serta berkas atribusi.
- Notebook akhir mencari folder dataset secara otomatis. Jika lebih dari satu folder ditemukan atau lokasi khusus digunakan, isi variabel `PATH_DATASET_ROOT` pada sel konfigurasi notebook.

Buat virtual environment dan pasang dependensi:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install numpy pandas pillow matplotlib torch open_clip_torch sentence-transformers transformers ipython jupyter
```

Model pretrained diunduh saat pertama kali dijalankan, sehingga koneksi internet diperlukan pada proses awal. Setelah bobot tersedia di cache lokal, eksekusi berikutnya dapat memakai cache tersebut.

## Menjalankan ulang

### Cara utama — notebook integrasi

1. Ekstrak `M0_T01.zip` sampai `M4_T01.zip` untuk mengakses laporan/notebook milestone dan artefak pendukung.
2. Siapkan bundel data dari LMS. Pastikan satu folder dataset memuat `train_clean.csv`, `val_clean.csv`, dan gambar sesuai path pada kolom `file`.
3. Buka `pipeline-tugas-akhir-pmm.ipynb` melalui Jupyter Lab, Kaggle Notebook, atau Google Colab.
4. Pilih runtime CPU.
5. Pada sel konfigurasi, biarkan `PATH_DATASET_ROOT` kosong untuk deteksi otomatis. Jika deteksi tidak menemukan satu lokasi yang unik, isi path folder dataset secara eksplisit.
6. Jalankan seluruh sel dari atas ke bawah (*Run All*). Notebook menetapkan `SEED = 0` untuk pipeline integrasi akhir.
7. Hasil disimpan di folder `Output/` (atau lokasi output platform notebook), termasuk artefak baseline, eksperimen LAION, laporan hard cases, audit, dan keluaran M4.

Contoh membuka notebook secara lokal:

```bash
jupyter lab pipeline-tugas-akhir-pmm.ipynb
```

### Notebook milestone terpisah

Notebook pada arsip M1–M4 merupakan catatan pengerjaan milestone. Notebook audit M1 memakai `SEED = 42`; pipeline integrasi akhir menetapkan `SEED = 0`. Angka pada laporan harus dibaca bersama seed dan tahap eksekusinya, bukan dianggap berasal dari satu run yang sama.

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
| `Output/M4_Test_Output/hasil_test_kelompok_01.csv` | Prediksi Top-10 untuk test privat. |
| `Output/M4_Test_Output/diagnostics/` | Artefak diagnostik internal; jangan dikirim kecuali diminta dosen. |

Format CSV submission: `arah,query_id,rank,hasil_id`. Setiap query memiliki 10 baris ranking. Ikuti format final yang diumumkan dosen/LMS bila terdapat pembaruan.

## Atribusi

Data: SEA-VL Indonesian subset (`KORIKA-AI/sea-vl_crowdsourcing_id`), diturunkan dari `SEACrowd/sea-vlcrowdsourcing`, lisensi **CC BY-SA 4.0**. Hasil turunan yang dibagikan mengikuti lisensi yang sama.

Cahyawijaya, S., et al. (2025). *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*. ACL.

## Informasi yang wajib dilengkapi sebelum publikasi/pengumpulan

- Tambahkan tautan repository/folder proyek yang dapat diakses oleh Dosen Pengampu (`wayan.wisesa@if.itera.ac.id`).
- Tambahkan hash commit/tag versi final dan catat perangkat CPU/RAM serta waktu eksekusi ulang dari cache kosong jika diminta.
- Konfirmasi perbedaan NIM Willy Syifa Luthfia (123140070 pada laporan M1; 123140071 pada M0, M3, M4).
- Pastikan bundel data dan izin akses source code tersedia bagi dosen. Jangan memasukkan test set privat ke repository publik.
