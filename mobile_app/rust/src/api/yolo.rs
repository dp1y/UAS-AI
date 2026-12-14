use std::io::Cursor;
use std::sync::{Arc, OnceLock};

use image::imageops::FilterType;
use image::{Rgb, RgbImage};
use tract_onnx::prelude::*;

const DET_INPUT_SIZE: u32 = 480;
const CLS_INPUT_SIZE: u32 = 224;
const PAD_VALUE: f32 = 114.0 / 255.0;

struct Models {
    face_det: Arc<TypedRunnableModel>,
    age_cls: Arc<TypedRunnableModel>,
}

static MODELS: OnceLock<Models> = OnceLock::new();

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

fn load_onnx_model(bytes: Vec<u8>, input_size: usize) -> Result<Arc<TypedRunnableModel>, String> {
    if bytes.is_empty() {
        return Err("File model ONNX kosong.".into());
    }
    let mut cursor = Cursor::new(bytes);
    tract_onnx::onnx()
        .model_for_read(&mut cursor)
        .map_err(|e| format!("Gagal membaca ONNX: {e}"))?
        .with_input_fact(
            0,
            InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, input_size, input_size)),
        )
        .map_err(|e| format!("Gagal menyetel input tensor [1, 3, {input_size}, {input_size}]: {e}"))?
        .into_optimized()
        .map_err(|e| format!("Gagal optimasi graf ONNX: {e}"))?
        .into_runnable()
        .map_err(|e| format!("Gagal menyiapkan runnable model: {e}"))
}

/// Memuat 2 model YOLO11n ONNX: detektor wajah multi-skala (`face_det.onnx`)
/// dan klasifier usia biner 13+ (`age_cls.onnx`) ke `tract-onnx`.
pub fn init_models(face_model_bytes: Vec<u8>, age_model_bytes: Vec<u8>) -> Result<(), String> {
    if MODELS.get().is_some() {
        return Ok(());
    }
    let face_det = load_onnx_model(face_model_bytes, DET_INPUT_SIZE as usize)?;
    let age_cls = load_onnx_model(age_model_bytes, CLS_INPUT_SIZE as usize)?;
    // ponytail: OnceLock holds models for app lifetime; swap to RwLock if hot-swapping models is needed.
    let _ = MODELS.set(Models { face_det, age_cls });
    Ok(())
}

#[flutter_rust_bridge::frb(sync)]
pub fn is_model_loaded() -> bool {
    MODELS.get().is_some()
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

fn letterbox_to_tensor(rgb: &RgbImage, target_size: u32) -> (Tensor, LetterboxMeta) {
    let (orig_w, orig_h) = (rgb.width() as f32, rgb.height() as f32);
    let size = target_size as f32;
    let scale = (size / orig_w).min(size / orig_h);
    let new_w = (orig_w * scale).round().clamp(1.0, size) as u32;
    let new_h = (orig_h * scale).round().clamp(1.0, size) as u32;
    let pad_x = (target_size - new_w) / 2;
    let pad_y = (target_size - new_h) / 2;

    let resized = image::imageops::resize(rgb, new_w, new_h, FilterType::Triangle);

    let s = target_size as usize;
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
        .expect("tensor shape matches data length");

    let meta = LetterboxMeta {
        scale,
        pad_x: pad_x as f32,
        pad_y: pad_y as f32,
        orig_w,
        orig_h,
    };
    (tensor, meta)
}

fn crop_face_to_cls_tensor(rgb: &RgbImage, box_norm: &DetectionBox) -> Tensor {
    let w = rgb.width() as f32;
    let h = rgb.height() as f32;
    let bx1 = box_norm.x1 * w;
    let by1 = box_norm.y1 * h;
    let bx2 = box_norm.x2 * w;
    let by2 = box_norm.y2 * h;

    let bw = (bx2 - bx1).max(1.0);
    let bh = (by2 - by1).max(1.0);
    let side = bw.max(bh) * 1.24;
    let cx = (bx1 + bx2) * 0.5;
    let cy = (by1 + by2) * 0.5;

    let x1 = (cx - side * 0.5).floor().clamp(0.0, w - 1.0) as u32;
    let y1 = (cy - side * 0.5).floor().clamp(0.0, h - 1.0) as u32;
    let x2 = (cx + side * 0.5).ceil().clamp((x1 + 1) as f32, w) as u32;
    let y2 = (cy + side * 0.5).ceil().clamp((y1 + 1) as f32, h) as u32;

    let cropped = image::imageops::crop_imm(rgb, x1, y1, (x2 - x1).max(1), (y2 - y1).max(1)).to_image();
    let resized = image::imageops::resize(
        &cropped,
        CLS_INPUT_SIZE,
        CLS_INPUT_SIZE,
        FilterType::Triangle,
    );

    let s = CLS_INPUT_SIZE as usize;
    let plane_len = s * s;
    let mut data = vec![0.0f32; 3 * plane_len];
    for y in 0..CLS_INPUT_SIZE {
        for x in 0..CLS_INPUT_SIZE {
            let idx = y as usize * s + x as usize;
            let Rgb([r, g, b]) = *resized.get_pixel(x, y);
            data[idx] = r as f32 / 255.0;
            data[plane_len + idx] = g as f32 / 255.0;
            data[2 * plane_len + idx] = b as f32 / 255.0;
        }
    }

    Tensor::from_shape(&[1, 3, s, s], &data).expect("cls tensor shape [1, 3, 224, 224]")
}

fn classify_age(model: &Arc<TypedRunnableModel>, rgb: &RgbImage, face: &DetectionBox) -> Result<(u32, f32), String> {
    let input = crop_face_to_cls_tensor(rgb, face);
    let outputs = model
        .run(tvec!(input.into()))
        .map_err(|e| format!("Inferensi klasifikasi usia gagal: {e}"))?;
    let view = outputs[0]
        .to_plain_array_view::<f32>()
        .map_err(|e| format!("Output klasifikasi bukan f32: {e}"))?;
    let slice = view
        .as_slice()
        .ok_or_else(|| "Output klasifikasi tidak contiguous".to_string())?;
    if slice.len() < 2 {
        return Err(format!("Output klasifikasi tidak valid: len={}", slice.len()));
    }

    let (p0, p1) = if slice[0] >= 0.0 && slice[1] >= 0.0 && ((slice[0] + slice[1]) - 1.0).abs() < 0.05 {
        (slice[0], slice[1])
    } else {
        let m = slice[0].max(slice[1]);
        let e0 = (slice[0] - m).exp();
        let e1 = (slice[1] - m).exp();
        (e0 / (e0 + e1), e1 / (e0 + e1))
    };

    // Folder kelas: 0_Under_13 (index 0), 1_13_Plus (index 1)
    if p0 >= p1 {
        Ok((0, p0))
    } else {
        Ok((1, p1))
    }
}

fn run_inference(
    rgb: &RgbImage,
    conf_thresh: f32,
    iou_thresh: f32,
) -> Result<Vec<DetectionBox>, String> {
    let models = MODELS
        .get()
        .ok_or_else(|| "Model belum dimuat. Panggil init_models() terlebih dahulu.".to_string())?;

    // Tahap 1: Deteksi wajah multi-skala (yolov11n-face)
    let (input_tensor, meta) = letterbox_to_tensor(rgb, DET_INPUT_SIZE);
    let outputs = models
        .face_det
        .run(tvec!(input_tensor.into()))
        .map_err(|e| format!("Inferensi deteksi wajah gagal: {e}"))?;

    let view = outputs[0]
        .to_plain_array_view::<f32>()
        .map_err(|e| format!("Output tensor bukan f32: {e}"))?;
    let shape = view.shape();
    let slice = view
        .as_slice()
        .ok_or_else(|| "Output tensor tidak contiguous di memori".to_string())?;

    let face_cands = decode_face_output(slice, shape, &meta, conf_thresh)?;
    let faces = nms(face_cands, iou_thresh);

    // Tahap 2: Klasifikasi usia biner 13+ (yolo11n-cls) pada tiap wajah terdeteksi
    let mut results = Vec::with_capacity(faces.len());
    for mut face in faces {
        let (class_id, age_conf) = classify_age(&models.age_cls, rgb, &face)?;
        face.class_id = class_id;
        face.confidence = age_conf;
        results.push(face);
    }

    Ok(results)
}

/// Parse output `yolov11n-face` berdimensi `[1, 5, N]` (atau `[1, N, 5]`: cx, cy, w, h, conf).
fn decode_face_output(
    data: &[f32],
    shape: &[usize],
    meta: &LetterboxMeta,
    conf_thresh: f32,
) -> Result<Vec<DetectionBox>, String> {
    if shape.len() != 3 || shape[0] != 1 {
        return Err(format!("Bentuk output deteksi wajah tidak didukung: {shape:?}"));
    }

    let (channels_first, num_anchors, stride_attrs) = if shape[1] >= 5 && shape[1] < shape[2] {
        (true, shape[2], shape[1])
    } else if shape[2] >= 5 {
        (false, shape[1], shape[2])
    } else {
        return Err(format!("Output model wajah tidak valid: {shape:?}"));
    };

    let read = |attr: usize, anchor: usize| -> f32 {
        if channels_first {
            data[attr * num_anchors + anchor]
        } else {
            data[anchor * stride_attrs + attr]
        }
    };

    let mut boxes = Vec::new();
    for i in 0..num_anchors {
        let conf = read(4, i);
        if conf < conf_thresh {
            continue;
        }

        let cx = read(0, i);
        let cy = read(1, i);
        let w = read(2, i);
        let h = read(3, i);

        let x1 = ((cx - w * 0.5 - meta.pad_x) / meta.scale / meta.orig_w).clamp(0.0, 1.0);
        let y1 = ((cy - h * 0.5 - meta.pad_y) / meta.scale / meta.orig_h).clamp(0.0, 1.0);
        let x2 = ((cx + w * 0.5 - meta.pad_x) / meta.scale / meta.orig_w).clamp(0.0, 1.0);
        let y2 = ((cy + h * 0.5 - meta.pad_y) / meta.scale / meta.orig_h).clamp(0.0, 1.0);

        if x2 > x1 && y2 > y1 {
            boxes.push(DetectionBox {
                x1,
                y1,
                x2,
                y2,
                class_id: 1,
                confidence: conf,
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
    fn letterbox_480_landscape_roundtrip() {
        let img = RgbImage::from_pixel(960, 480, Rgb([255, 0, 0]));
        let (tensor, meta) = letterbox_to_tensor(&img, DET_INPUT_SIZE);
        assert_eq!(tensor.shape(), &[1, 3, 480, 480]);
        assert!((meta.scale - 0.5).abs() < 1e-5);
        assert!((meta.pad_y - 120.0).abs() < 1e-5);

        let arr = tensor.to_plain_array_view::<f32>().unwrap();
        assert!((arr[[0, 0, 0, 0]] - PAD_VALUE).abs() < 1e-5);
        assert!((arr[[0, 0, 120, 0]] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn decode_face_and_nms_keeps_distinct_faces() {
        let meta = LetterboxMeta {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            orig_w: 480.0,
            orig_h: 480.0,
        };
        let anchors = 3;
        let mut data = vec![0.0f32; 5 * anchors];
        let set = |buf: &mut [f32], a: usize, cx: f32, cy: f32, w: f32, h: f32, conf: f32| {
            buf[0 * anchors + a] = cx;
            buf[1 * anchors + a] = cy;
            buf[2 * anchors + a] = w;
            buf[3 * anchors + a] = h;
            buf[4 * anchors + a] = conf;
        };
        set(&mut data, 0, 120.0, 120.0, 80.0, 80.0, 0.91);
        set(&mut data, 1, 124.0, 122.0, 80.0, 80.0, 0.72); // overlap -> suppressed
        set(&mut data, 2, 360.0, 360.0, 90.0, 90.0, 0.88); // distinct face -> kept

        let decoded = decode_face_output(&data, &[1, 5, anchors], &meta, 0.50).unwrap();
        let kept = nms(decoded, 0.45);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].confidence - 0.91).abs() < 1e-5);
        assert!((kept[1].confidence - 0.88).abs() < 1e-5);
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
