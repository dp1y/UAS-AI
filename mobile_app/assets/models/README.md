# Model Directory (`assets/models/`)

Folder ini berisi 2 model ONNX (`opset=12`, `simplify=True`) yang dijalankan oleh Rust `tract-onnx` (`rust/src/api/yolo.rs`):
- `face_det.onnx`: YOLO11n-face (`[1, 3, 480, 480]` -> `[1, 5, 4725]`) untuk deteksi wajah multi-skala di segala jarak.
- `age_cls.onnx`: YOLO11n-cls (`[1, 3, 224, 224]` -> `[1, 2]`, `0: Under_13`, `1: 13_Plus`) yang dilatih di UTKFace untuk klasifikasi usia biner 13+.
