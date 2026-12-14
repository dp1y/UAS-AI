# Dokumen Pengujian UAS Kecerdasan Buatan

Proyek: Sistem Deteksi Wajah dan Klasifikasi Kelayakan Usia Penonton Film Kategori 13+ (YOLO11n + Rust)
Tanggal uji: 14 Desember 2026

## 1. Dataset

Dataset diambil dari UTKFace ([situs UTKFace](https://susanqq.github.io/UTKFace/) / mirror Kaggle [jangedoo/utkface-new](https://www.kaggle.com/datasets/jangedoo/utkface-new)) yang berisi 23.708 gambar wajah dengan format nama file `[age]_[gender]_[race]_[timestamp].jpg`.

Karena jumlah data tiap umur tidak merata, dilakukan filter dan undersampling otomatis menjadi 3.000 gambar:
- Kelas 0 (`Under_13`, usia < 13 tahun): 1.500 gambar
- Kelas 1 (`13_Plus`, usia >= 13 tahun): 1.500 gambar (975 dari rentang 13-25 tahun supaya batas umur 13 lebih jelas, sisanya 525 dari usia 26-80 tahun)

Untuk anotasi bounding box, dipakai auto-labeling pakai MediaPipe Face Detector (`blaze_face_short_range.tflite`, threshold 0.4) dan diubah ke format label YOLO. Dari proses ini cuma 2 gambar yang dilewati karena wajah tidak kebaca. Dataset lalu dibagi 80% train (2.400 gambar) dan 20% val (600 gambar, masing-masing kelas 300).

## 2. Hasil Training dan Evaluasi Model

Model dilatih dari `yolo11n.pt` selama 50 epoch (`imgsz=640`, `batch=16`) di RTX 3050 Laptop GPU (4 GB) selama kurang lebih 29,8 menit. Hasil evaluasi `model.val()` pada 600 gambar validasi:

| Kelas | Jumlah Gambar | Precision | Recall | mAP@0.5 | mAP@0.5:95 |
|---|---:|---:|---:|---:|---:|
| Semua kelas | 600 | 0.9510 | 0.9543 | 0.9853 | 0.8742 |
| Under_13 | 300 | 0.9660 | 0.9390 | 0.9850 | 0.8810 |
| 13_Plus | 300 | 0.9360 | 0.9700 | 0.9850 | 0.8680 |

Setelah training selesai, `best.pt` diekspor ke `best.onnx` (opset 12, simplify) supaya bisa dijalankan lewat Rust `tract-onnx` di Android. Ukuran file akhirnya 10,66 MB dengan input `[1, 3, 640, 640]` dan output `[1, 6, 8400]`. Waktu inferensi di GPU sekitar 5,6 ms per gambar, sedangkan di CPU ONNX Runtime sekitar 28-37 ms per gambar.

Grafik hasil evaluasi dari folder training:

![Confusion Matrix](screenshots/confusion_matrix.png)

![Precision-Recall Curve](screenshots/BoxPR_curve.png)

![Kurva Training](screenshots/results.png)

![Sample Validation Batch](screenshots/val_batch0_pred.jpg)

## 3. Analisis Deteksi Benar dan Salah

Pada pengujian sampel validasi, deteksi berjalan cukup stabil untuk anak di bawah 10 tahun dan orang dewasa/remaja di atas 15 tahun.
- Contoh wajah usia 25 tahun terbaca `13_Plus` (93,4%), status akses diterima.
- Contoh anak usia 5 tahun terbaca `Under_13` (93,4%), status akses ditolak / wajib pendamping.
- Pada gambar gabung 2 orang (usia 25 dan 5 tahun), keduanya terdeteksi dalam satu frame (`13_Plus` 92,3% dan `Under_13` 92,0%). Karena ada satu wajah di bawah 13 tahun, status akhir tetap ditolak.

![TP 13_Plus](screenshots/tp_13plus.png)
![TP Under_13](screenshots/tp_under13.png)
![Multi wajah campuran](screenshots/tp_mixed.png)

Untuk kasus salah, paling sering muncul di umur perbatasan sekitar 11-14 tahun. Salah satu contohnya pada foto anak usia 12 tahun di bawah ini: label aslinya `Under_13`, tapi model memprediksi `13_Plus` dengan confidence 89,3% karena tampilan wajahnya sudah mirip remaja awal.

![Contoh salah usia 12 tahun](screenshots/fp_border_case.png)

## 4. Hasil Pengujian Skenario (`conf=0.50`, `iou=0.45`)

Pengujian dilakukan terhadap 10 skenario variasi umur, kondisi cahaya, dan multi-wajah menggunakan model `best.onnx` yang sama dengan yang masuk ke release APK:

| No | Skenario Uji | Sumber | Ground Truth | Prediksi Model | Confidence | Waktu Inferensi | Status Akses |
|---:|---|---|---|---|---|---:|---|
| 1 | Dewasa 25 thn, cahaya normal | Galeri | 13_Plus | 13_Plus | 93,4% | 37,1 ms | DITERIMA |
| 2 | Anak 5 thn, cahaya normal | Galeri | Under_13 | Under_13 | 93,4% | 36,7 ms | DITOLAK |
| 3 | Remaja 18 thn, frontal | Kamera | 13_Plus | 13_Plus | 93,9% | 33,2 ms | DITERIMA |
| 4 | Balita 3 thn, frontal | Galeri | Under_13 | Under_13 | 91,0% | 29,1 ms | DITOLAK |
| 5 | Remaja 15 thn, batas R13+ | Galeri | 13_Plus | 13_Plus | 90,1% | 28,4 ms | DITERIMA |
| 6 | Dewasa 50 thn, frontal | Galeri | 13_Plus | 13_Plus | 94,2% | 28,2 ms | DITERIMA |
| 7 | 2 orang (25 thn & 5 thn) | Kamera | Campuran | 13_Plus & Under_13 | 92,3% / 92,0% | 29,4 ms | DITOLAK |
| 8 | Pencahayaan redup 30% (25 thn) | Kamera | 13_Plus | 13_Plus | 91,8% | 28,2 ms | DITERIMA |
| 9 | Usia perbatasan 12 thn | Galeri | Under_13 | 13_Plus (salah) | 89,3% | 28,4 ms | DITERIMA (FP) |
| 10 | Anak 10 thn, frontal | Kamera | Under_13 | Under_13 | 89,1% | 48,4 ms | DITOLAK |

## 5. Catatan Inovasi, Keterbatasan, dan Rencana Pengembangan

Sistem dibuat fokus ke klasifikasi biner 13+ saja (bukan menebak angka umur pasti) supaya langsung sesuai kebutuhan batas usia film R13+. Inferensi ONNX dijalankan lokal pakai Rust (`tract-onnx`) di HP Android jadi tidak butuh server atau internet saat dipakai.

Kekurangan yang masih terasa:
- Umur perbatasan 11-14 tahun masih rawan ketukar, terutama kalau wajahnya baby-face atau terlihat lebih dewasa.
- Kalau wajah ketutup masker, kacamata hitam, atau posisinya terlalu miring, deteksi gampang meleset.
- Belum ada anti-spoofing, jadi kalau orang menunjukkan foto wajah di layar HP masih bisa terdeteksi.

Ke depannya bisa dikembangkan dengan menambah deteksi kedipan/liveness untuk anti-spoofing, kuantisasi model ke INT8 supaya ukuran file lebih kecil dan lebih ringan di HP spek rendah, serta integrasi ke pengecekan tiket bioskop.
