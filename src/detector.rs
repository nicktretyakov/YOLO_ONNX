use image::{imageops::FilterType, Rgb, RgbImage};
use tract_onnx::prelude::*;
use crate::config::{InferenceResolution, SharedConfig};

pub type TractRunnable = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

#[derive(Clone)]
pub struct RawDetection {
    pub bbox: [f32; 4], // [x1, y1, x2, y2]
    pub score: f32,
    pub class_id: usize,
}

pub struct LetterboxInfo {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

/// Загрузка модели YOLOv8 ONNX с заданным динамическим разрешением (320, 416 или 640)
pub fn load_tract_model(onnx_path: &str, res: InferenceResolution) -> TractResult<TractRunnable> {
    let dim = res.as_usize();
    let model = tract_onnx::onnx()
        .model_for_path(onnx_path)?
        .with_input_fact(
            0,
            InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, dim, dim)),
        )?
        .into_optimized()?
        .into_runnable()?;
    Ok(model)
}

/// Масштабирование RGB-изображения с сохранением пропорций и серыми полями RGB(114, 114, 114)
pub fn letterbox_rgb(frame: &RgbImage, target_size: u32) -> (RgbImage, LetterboxInfo) {
    let src_w = frame.width() as f32;
    let src_h = frame.height() as f32;
    let target = target_size as f32;

    let scale = (target / src_w).min(target / src_h);
    let new_w = (src_w * scale).round().max(1.0) as u32;
    let new_h = (src_h * scale).round().max(1.0) as u32;

    let resized = image::imageops::resize(frame, new_w, new_h, FilterType::Triangle);

    let pad_x = (target_size - new_w) / 2;
    let pad_y = (target_size - new_h) / 2;

    let mut canvas = RgbImage::from_pixel(target_size, target_size, Rgb([114, 114, 114]));
    image::imageops::replace(&mut canvas, &resized, pad_x as i64, pad_y as i64);

    (
        canvas,
        LetterboxInfo {
            scale,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
        },
    )
}

/// Конвертация RgbImage (dim x dim) в тензор NCHW f32 [0.0..1.0] для tract-onnx
pub fn rgb_to_nchw_tensor(img: &RgbImage, dim: usize) -> Tensor {
    let bytes = img.as_raw();
    let hw = dim * dim;
    let mut nchw = vec![0.0_f32; 3 * hw];
    let (r_plane, gb_planes) = nchw.split_at_mut(hw);
    let (g_plane, b_plane) = gb_planes.split_at_mut(hw);

    let inv_255 = 1.0_f32 / 255.0;
    for i in 0..hw {
        let base = i * 3;
        r_plane[i] = bytes[base] as f32 * inv_255;
        g_plane[i] = bytes[base + 1] as f32 * inv_255;
        b_plane[i] = bytes[base + 2] as f32 * inv_255;
    }

    tract_ndarray::Array4::from_shape_vec((1, 3, dim, dim), nchw)
        .expect("Неверная форма входного тензора")
        .into_tensor()
}

/// Расчёт метрики IoU (Intersection over Union) для двух рамок [x1, y1, x2, y2]
pub fn iou_box(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let inter_x1 = a[0].max(b[0]);
    let inter_y1 = a[1].max(b[1]);
    let inter_x2 = a[2].min(b[2]);
    let inter_y2 = a[3].min(b[3]);

    let inter_w = (inter_x2 - inter_x1).max(0.0);
    let inter_h = (inter_y2 - inter_y1).max(0.0);
    let inter_area = inter_w * inter_h;

    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter_area;

    if union > 1e-6 {
        inter_area / union
    } else {
        0.0
    }
}

/// Подавление немаксимумов (Class-Aware NMS) на чистом Rust
pub fn non_max_suppression(mut dets: Vec<RawDetection>, iou_thresh: f32) -> Vec<RawDetection> {
    dets.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept: Vec<RawDetection> = Vec::with_capacity(dets.len());
    for det in dets {
        let suppressed = kept
            .iter()
            .any(|k| k.class_id == det.class_id && iou_box(&k.bbox, &det.bbox) > iou_thresh);
        if !suppressed {
            kept.push(det);
        }
    }
    kept
}

/// Полный цикл детекции: предобработка -> прогон модели -> фильтрация по классам и ROI -> NMS
pub fn detect_objects(
    model: &TractRunnable,
    frame: &RgbImage,
    cfg: &SharedConfig,
) -> Vec<RawDetection> {
    let dim_u32 = cfg.resolution.as_u32();
    let dim_usize = cfg.resolution.as_usize();
    let orig_w = frame.width() as f32;
    let orig_h = frame.height() as f32;

    let (letterboxed, lb) = letterbox_rgb(frame, dim_u32);
    let input_tensor = rgb_to_nchw_tensor(&letterboxed, dim_usize);

    let mut candidates = Vec::new();
    if let Ok(outputs) = model.run(tvec!(input_tensor.into())) {
        if let Ok(out_view) = outputs[0].to_array_view::<f32>() {
            let shape = out_view.shape();
            // Ожидаемая форма выхода YOLOv8: [1, 84, num_boxes]
            if shape.len() == 3 && shape[1] > 4 {
                let channels = shape[1];
                let num_boxes = shape[2];

                for i in 0..num_boxes {
                    let mut best_score = 0.0_f32;
                    let mut best_class = 0_usize;

                    for c in 4..channels {
                        let score = out_view[[0, c, i]];
                        if score > best_score {
                            best_score = score;
                            best_class = c - 4;
                        }
                    }

                    if cfg.filter_classes_enabled
                        && !cfg.enabled_classes.get(best_class).copied().unwrap_or(false)
                    {
                        continue;
                    }

                    if best_score >= cfg.low_conf_threshold {
                        let cx_lb = out_view[[0, 0, i]];
                        let cy_lb = out_view[[0, 1, i]];
                        let w_lb = out_view[[0, 2, i]];
                        let h_lb = out_view[[0, 3, i]];

                        let cx = (cx_lb - lb.pad_x) / lb.scale;
                        let cy = (cy_lb - lb.pad_y) / lb.scale;
                        let w = w_lb / lb.scale;
                        let h = h_lb / lb.scale;

                        if !cfg.roi.contains_center(cx, cy, orig_w, orig_h) {
                            continue;
                        }

                        let x1 = (cx - w * 0.5).clamp(0.0, orig_w - 1.0);
                        let y1 = (cy - h * 0.5).clamp(0.0, orig_h - 1.0);
                        let x2 = (cx + w * 0.5).clamp(0.0, orig_w - 1.0);
                        let y2 = (cy + h * 0.5).clamp(0.0, orig_h - 1.0);

                        candidates.push(RawDetection {
                            bbox: [x1, y1, x2, y2],
                            score: best_score,
                            class_id: best_class,
                        });
                    }
                }
            }
        }
    }

    non_max_suppression(candidates, cfg.nms_threshold)
}
