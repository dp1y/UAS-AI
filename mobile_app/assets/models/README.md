# Model Directory (`assets/models/`)

Salin file model hasil export Google Colab (`notebooks/train_age_yolo.ipynb`) ke folder ini dengan nama persis:

```text
mobile_app/assets/models/best.onnx
```

Spesifikasi model yang diharapkan oleh Rust inference engine (`rust/src/api/yolo.rs`):
- Format: ONNX (`opset=12`, `simplify=True`)
- Input tensor: `[1, 3, 640, 640]` (`float32`, RGB ternormalisasi `[0.0, 1.0]`, letterbox padding `114`)
- Output tensor: `[1, 6, 8400]` (`cx, cy, w, h, score_Under_13, score_13_Plus`)
- Kelas: `0 = Under_13`, `1 = 13_Plus`
