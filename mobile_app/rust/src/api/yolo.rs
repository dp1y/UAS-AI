use std::io::Cursor;
use std::sync::OnceLock;

use image::imageops::FilterType;
use image::{Rgb, RgbImage};
use tract_onnx::prelude::*;

const INPUT_SIZE: u32 = 640;
const PAD_VALUE: f32 = 114.0 / 255.0;
const NUM_CLASSES: usize = 2; // 0: Under_13, 1: 13_Plus

static MODEL: OnceLock<SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct DetectionBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub class_id: u32,
    pub confidence: f32,
}

#[flutter_rust_bridge::frb(init)]
pub fn init_app() {
    flutter_rust_bridge::setup_default_user_utils();
}

/// Memuat model YOLO ONNX (`best.onnx`) ke `tract-onnx`, mengoptimalkan graf komputasi,
/// dan menyimpannya di `OnceLock` untuk inferensi berulang.
pub fn init_model(model_bytes: Vec<u8>) -> Result<(), String> {
    if MODEL.get().is_some() {
        return Ok(());
    }
    if model_bytes.is_empty() {
        return Err("File model ONNX kosong. Jalankan Colab notebook dan salin best.onnx ke assets/models/best.onnx.".into());
    }

    let mut cursor = Cursor::new(model_bytes);
    let model = tract_onnx::onnx()
        .model_for_read(&mut cursor)
        .map_err(|e| format!("Gagal membaca ONNX: {e}"))?
        .with_input_fact(
            0,
            InferenceFact::dt_shape(
                f32::datum_type(),
                tvec!(1, 3, INPUT_SIZE as usize, INPUT_SIZE as usize),
            ),
        )
        .map_err(|e| format!("Gagal menyetel input tensor [1, 3, 640, 640]: {e}"))?
        .into_optimized()
        .map_err(|e| format!("Gagal optimasi graf ONNX: {e}"))?
        .into_runnable()
        .map_err(|e| format!("Gagal menyiapkan runnable model: {e}"))?;

    // ponytail: OnceLock holds one loaded model for app lifetime; swap to RwLock if hot-reloading models is needed.
    let _ = MODEL.set(model);
    Ok(())
}

#[flutter_rust_bridge::frb(sync)]
pub fn is_model_loaded() -> bool {
    MODEL.get().is_some()
}

/// Deteksi wajah & klasifikasi usia 13+ dari byte gambar terkompresi (JPEG/PNG/WebP).
pub fn detect_image(
    image_bytes: Vec<u8>,
    conf_thresh: f32,
    iou_thresh: f32,
) -> Result<Vec<DetectionBox>, String> {
    let rgb = image::load_from_memory(&image_bytes)
        .map_err(|e| format!("Gagal decode gambar: {e}"))?
        .to_rgb8();
    run_inference(&rgb, conf_thresh, iou_thresh)
}

/// Deteksi real-time langsung dari frame kamera Android YUV420 tanpa overhead encode JPEG di Dart.
#[allow(clippy::too_many_arguments)]
pub fn detect_yuv420(
    y_plane: Vec<u8>,
    u_plane: Vec<u8>,
    v_plane: Vec<u8>,
    width: u32,
    height: u32,
    y_row_stride: u32,
    uv_row_stride: u32,
    uv_pixel_stride: u32,
    rotation_degrees: i32,
    mirror_x: bool,
    conf_thresh: f32,
    iou_thresh: f32,
) -> Result<Vec<DetectionBox>, String> {
    let rgb = yuv420_to_rgb(
        &y_plane,
        &u_plane,
        &v_plane,
        width,
        height,
        y_row_stride,
        uv_row_stride,
        uv_pixel_stride,
        rotation_degrees,
        mirror_x,
    )?;
    run_inference(&rgb, conf_thresh, iou_thresh)
}

struct LetterboxMeta {
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    orig_w: f32,
    orig_h: f32,
}

fn letterbox_to_tensor(rgb: &RgbImage) -> (Tensor, LetterboxMeta) {
    let (orig_w, orig_h) = (rgb.width() as f32, rgb.height() as f32);
    let size = INPUT_SIZE as f32;
    let scale = (size / orig_w).min(size / orig_h);
    let new_w = (orig_w * scale).round().clamp(1.0, size) as u32;
    let new_h = (orig_h * scale).round().clamp(1.0, size) as u32;
    let pad_x = (INPUT_SIZE - new_w) / 2;
    let pad_y = (INPUT_SIZE - new_h) / 2;

    let resized = image::imageops::resize(rgb, new_w, new_h, FilterType::Triangle);

    let s = INPUT_SIZE as usize;
    let plane_len = s * s;
    let mut data = vec![PAD_VALUE; 3 * plane_len];

    for y in 0..new_h {
        let dst_y = (pad_y + y) as usize;
        for x in 0..new_w {
            let dst_x = (pad_x + x) as usize;
            let idx = dst_y * s + dst_x;
            let Rgb([r, g, b]) = *resized.get_pixel(x, y);
            data[idx] = r as f32 / 255.0;
            data[plane_len + idx] = g as f32 / 255.0;
            data[2 * plane_len + idx] = b as f32 / 255.0;
        }
    }

    let tensor = Tensor::from_shape(&[1, 3, s, s], &data)
        .expect("tensor shape [1, 3, 640, 640] matches data length");

    let meta = LetterboxMeta {
        scale,
        pad_x: pad_x as f32,
        pad_y: pad_y as f32,
        orig_w,
        orig_h,
    };
    (tensor, meta)
}

fn run_inference(
    rgb: &RgbImage,
    conf_thresh: f32,
    iou_thresh: f32,
) -> Result<Vec<DetectionBox>, String> {
    let model = MODEL
        .get()
        .ok_or_else(|| "Model belum dimuat. Panggil init_model() terlebih dahulu.".to_string())?;

    let (input_tensor, meta) = letterbox_to_tensor(rgb);
    let outputs = model
        .run(tvec!(input_tensor.into()))
        .map_err(|e| format!("Inferensi ONNX gagal: {e}"))?;

    let view = outputs[0]
        .to_array_view::<f32>()
        .map_err(|e| format!("Output tensor bukan f32: {e}"))?;

    let shape = view.shape();
    let slice = view
        .as_slice()
        .ok_or_else(|| "Output tensor tidak contiguous di memori".to_string())?;

    let candidates = decode_yolo_output(slice, shape, &meta, conf_thresh)?;
    Ok(nms(candidates, iou_thresh))
}

/// Parse output YOLO11/YOLOv8 berdimensi `[1, 6, 8400]` (atau `[1, 8400, 6]`),
/// filter berdasarkan `conf_thresh`, dan un-letterbox ke koordinat ternormalisasi `[0.0, 1.0]`.
fn decode_yolo_output(
    data: &[f32],
    shape: &[usize],
    meta: &LetterboxMeta,
    conf_thresh: f32,
) -> Result<Vec<DetectionBox>, String> {
    if shape.len() != 3 || shape[0] != 1 {
        return Err(format!("Bentuk output YOLO tidak didukung: {shape:?}"));
    }

    let expected_attrs = 4 + NUM_CLASSES;
    let (channels_first, num_anchors) = if shape[1] == expected_attrs {
        (true, shape[2])
    } else if shape[2] == expected_attrs {
        (false, shape[1])
    } else {
        return Err(format!(
            "Output model harus memiliki {expected_attrs} kanal (4 bbox + 2 kelas), ditemukan: {shape:?}"
        ));
    };

    let read = |attr: usize, anchor: usize| -> f32 {
        if channels_first {
            data[attr * num_anchors + anchor]
        } else {
            data[anchor * expected_attrs + attr]
        }
    };

    let mut boxes = Vec::new();
    for i in 0..num_anchors {
        let score_0 = read(4, i);
        let score_1 = read(5, i);
        let (class_id, confidence) = if score_0 >= score_1 {
            (0u32, score_0)
        } else {
            (1u32, score_1)
        };

        if confidence < conf_thresh {
            continue;
        }

        let cx = read(0, i);
        let cy = read(1, i);
        let w = read(2, i);
        let h = read(3, i);

        let lx1 = cx - w * 0.5;
        let ly1 = cy - h * 0.5;
        let lx2 = cx + w * 0.5;
        let ly2 = cy + h * 0.5;

        let x1 = ((lx1 - meta.pad_x) / meta.scale / meta.orig_w).clamp(0.0, 1.0);
        let y1 = ((ly1 - meta.pad_y) / meta.scale / meta.orig_h).clamp(0.0, 1.0);
        let x2 = ((lx2 - meta.pad_x) / meta.scale / meta.orig_w).clamp(0.0, 1.0);
        let y2 = ((ly2 - meta.pad_y) / meta.scale / meta.orig_h).clamp(0.0, 1.0);

        if x2 > x1 && y2 > y1 {
            boxes.push(DetectionBox {
                x1,
                y1,
                x2,
                y2,
                class_id,
                confidence,
            });
        }
    }

    Ok(boxes)
}

fn iou(a: &DetectionBox, b: &DetectionBox) -> f32 {
    let inter_x1 = a.x1.max(b.x1);
    let inter_y1 = a.y1.max(b.y1);
    let inter_x2 = a.x2.min(b.x2);
    let inter_y2 = a.y2.min(b.y2);

    let inter_w = (inter_x2 - inter_x1).max(0.0);
    let inter_h = (inter_y2 - inter_y1).max(0.0);
    let inter_area = inter_w * inter_h;

    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter_area;
    if union <= 1e-6 {
        0.0
    } else {
        inter_area / union
    }
}

/// Class-agnostic NMS: satu wajah tidak boleh memiliki dua label usia bertentangan sekaligus.
fn nms(mut candidates: Vec<DetectionBox>, iou_thresh: f32) -> Vec<DetectionBox> {
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<DetectionBox> = Vec::new();

    for cand in candidates {
        if kept.iter().all(|k| iou(k, &cand) <= iou_thresh) {
            kept.push(cand);
        }
    }
    kept
}

#[allow(clippy::too_many_arguments)]
fn yuv420_to_rgb(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: u32,
    height: u32,
    y_row_stride: u32,
    uv_row_stride: u32,
    uv_pixel_stride: u32,
    rotation_degrees: i32,
    mirror_x: bool,
) -> Result<RgbImage, String> {
    if width == 0 || height == 0 {
        return Err("Dimensi frame kamera tidak valid".into());
    }

    let rot = rotation_degrees.rem_euclid(360);
    let (out_w, out_h) = if rot == 90 || rot == 270 {
        (height, width)
    } else {
        (width, height)
    };

    let mut out = RgbImage::new(out_w, out_h);

    for sy in 0..height {
        let y_row = (sy * y_row_stride) as usize;
        let uv_row = ((sy / 2) * uv_row_stride) as usize;
        for sx in 0..width {
            let y_idx = y_row + sx as usize;
            let uv_idx = uv_row + ((sx / 2) * uv_pixel_stride) as usize;

            let y_val = *y_plane.get(y_idx).unwrap_or(&0) as f32;
            let u_val = *u_plane.get(uv_idx).unwrap_or(&128) as f32 - 128.0;
            let v_val = *v_plane.get(uv_idx).unwrap_or(&128) as f32 - 128.0;

            let r = (y_val + 1.402 * v_val).clamp(0.0, 255.0) as u8;
            let g = (y_val - 0.344136 * u_val - 0.714136 * v_val).clamp(0.0, 255.0) as u8;
            let b = (y_val + 1.772 * u_val).clamp(0.0, 255.0) as u8;

            let (mut dx, dy) = match rot {
                90 => (height - 1 - sy, sx),
                180 => (width - 1 - sx, height - 1 - sy),
                270 => (sy, width - 1 - sx),
                _ => (sx, sy),
            };
            if mirror_x {
                dx = out_w - 1 - dx;
            }
            out.put_pixel(dx, dy, Rgb([r, g, b]));
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_and_unletterbox_roundtrip_landscape() {
        let img = RgbImage::from_pixel(1280, 640, Rgb([255, 0, 0]));
        let (tensor, meta) = letterbox_to_tensor(&img);
        assert_eq!(tensor.shape(), &[1, 3, 640, 640]);
        assert!((meta.scale - 0.5).abs() < 1e-5);
        assert!((meta.pad_x - 0.0).abs() < 1e-5);
        assert!((meta.pad_y - 160.0).abs() < 1e-5);

        // Top padding row must equal RGB 114/255
        let arr = tensor.to_array_view::<f32>().unwrap();
        assert!((arr[[0, 0, 0, 0]] - PAD_VALUE).abs() < 1e-5);
        // Content row at y=160 must be red (1.0, 0.0, 0.0)
        assert!((arr[[0, 0, 160, 0]] - 1.0).abs() < 1e-5);
        assert!((arr[[0, 1, 160, 0]] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn decode_and_nms_keeps_distinct_faces_and_suppresses_overlap() {
        let meta = LetterboxMeta {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            orig_w: 640.0,
            orig_h: 640.0,
        };
        // Shape [1, 6, 3]: 2 overlapping predictions on face A (class 1 wins over class 0) + 1 face B
        let anchors = 3;
        let mut data = vec![0.0f32; 6 * anchors];
        let set = |buf: &mut [f32], a: usize, cx: f32, cy: f32, w: f32, h: f32, s0: f32, s1: f32| {
            buf[0 * anchors + a] = cx;
            buf[1 * anchors + a] = cy;
            buf[2 * anchors + a] = w;
            buf[3 * anchors + a] = h;
            buf[4 * anchors + a] = s0;
            buf[5 * anchors + a] = s1;
        };
        set(&mut data, 0, 160.0, 160.0, 100.0, 100.0, 0.10, 0.90); // Face A: 13_Plus (0.90)
        set(&mut data, 1, 165.0, 162.0, 100.0, 100.0, 0.65, 0.20); // Overlap on Face A: Under_13 (0.65) -> suppressed
        set(&mut data, 2, 480.0, 480.0, 120.0, 120.0, 0.85, 0.05); // Face B: Under_13 (0.85) -> kept

        let decoded = decode_yolo_output(&data, &[1, 6, anchors], &meta, 0.50).unwrap();
        assert_eq!(decoded.len(), 3);

        let kept = nms(decoded, 0.45);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].class_id, 1);
        assert!((kept[0].confidence - 0.90).abs() < 1e-5);
        assert_eq!(kept[1].class_id, 0);
        assert!((kept[1].confidence - 0.85).abs() < 1e-5);
    }

    #[test]
    fn yuv420_rotation_90_swaps_dimensions() {
        let y = vec![200u8; 4 * 2];
        let u = vec![128u8; 2 * 1];
        let v = vec![128u8; 2 * 1];
        let rgb = yuv420_to_rgb(&y, &u, &v, 4, 2, 4, 2, 1, 90, false).unwrap();
        assert_eq!((rgb.width(), rgb.height()), (2, 4));
    }
}
