# UAS-AI

Aplikasi Android buat deteksi wajah dan klasifikasi kelayakan usia penonton film kategori 13+ (Under_13 vs 13_Plus) pakai YOLO11n dan Rust.

## Gambaran Sistem

- Model: Ultralytics YOLO11n dilatih di UTKFace (3.000 gambar seimbang, auto-label MediaPipe, split 80/20) lalu diekspor ke ONNX opset 12 (`best.onnx`, 10.66 MB).
- Inference engine: ditulis di Rust (`tract-onnx` + `image`) dan disambung ke Flutter pakai `flutter_rust_bridge`, jalan offline di HP tanpa server.
- UI Android (Flutter): 2 halaman saja, halaman scanner (live camera / pilih galeri, bounding box, banner status akses, tombol freeze/capture, switch kamera) dan halaman pengaturan + log (slider confidence/IoU dan riwayat deteksi).
- Aturan akses: kalau ada minimal 1 wajah `Under_13` di frame, status langsung `AKSES DITOLAK / WAJIB PENDAMPING` + getar.

## Struktur Folder

```text
UAS-AI/
├── README.md
├── notebooks/
│   └── train_age_yolo.ipynb         # script training UTKFace -> YOLO11n -> best.onnx
├── docs/
│   ├── DOKUMEN_PENGUJIAN.md         # laporan pengujian (markdown)
│   ├── DOKUMEN_PENGUJIAN_UAS_AI.docx
│   └── screenshots/                 # confusion matrix, PR curve, contoh hasil deteksi
└── mobile_app/
    ├── pubspec.yaml
    ├── assets/models/best.onnx
    ├── lib/
    │   ├── main.dart
    │   ├── models/detection_state.dart
    │   ├── screens/
    │   │   ├── scanner_screen.dart
    │   │   └── history_settings_screen.dart
    │   └── widgets/
    │       ├── bbox_painter.dart
    │       └── status_banner.dart
    └── rust/
        ├── Cargo.toml
        └── src/api/yolo.rs
```

## Dataset

UTKFace ([situs UTKFace](https://susanqq.github.io/UTKFace/) / Kaggle [jangedoo/utkface-new](https://www.kaggle.com/datasets/jangedoo/utkface-new)).
Hasil validasi 50 epoch (600 gambar val): `mAP@0.5 = 0.9853`, `Precision = 0.9510`, `Recall = 0.9543`. Detail pengujian ada di [docs/DOKUMEN_PENGUJIAN.md](docs/DOKUMEN_PENGUJIAN.md).

## Cara Build APK

Prasyarat: Flutter SDK, Android SDK + NDK, Rust (`rustup`), dan `flutter_rust_bridge_codegen`.

```bash
rustup target add aarch64-linux-android armv7-linux-androideabi
cd mobile_app
flutter pub get
flutter_rust_bridge_codegen generate
flutter build apk --release --split-per-abi --target-platform android-arm64,android-arm
```

File APK jadi juga sudah tersedia di menu Releases (pilih `app-arm64-v8a-release.apk` untuk kebanyakan HP Android modern).
