use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, SyncSender},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use ab_glyph::{FontVec, PxScale};
use image::{Rgb, RgbImage};
use imageproc::{
    drawing::{
        draw_filled_circle_mut, draw_filled_rect_mut, draw_hollow_rect_mut,
        draw_line_segment_mut, draw_text_mut, text_size,
    },
    filter::gaussian_blur_f32,
    rect::Rect,
};

use crate::{
    audio::{AlertTone, SoundPlayer},
    config::{SharedConfig, SharedTelemetry, WorkerCommand, COCO_CLASSES},
    detector::{detect_objects, load_tract_model},
    logger::DetectionLogEntry,
    tracker::ByteTracker,
    video_writer::Mp4PipeWriter,
};

fn load_system_font() -> Option<FontVec> {
    let candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ];

    for path in candidates {
        if Path::new(path).exists() {
            if let Ok(bytes) = std::fs::read(path) {
                if let Ok(font) = FontVec::try_from_vec(bytes) {
                    return Some(font);
                }
            }
        }
    }
    None
}

fn color_for_id(id: u64) -> Rgb<u8> {
    let r = ((id.wrapping_mul(67) + 80) % 200 + 55) as u8;
    let g = ((id.wrapping_mul(131) + 50) % 200 + 55) as u8;
    let b = ((id.wrapping_mul(197) + 110) % 200 + 55) as u8;
    Rgb([r, g, b])
}

fn draw_thick_rect(img: &mut RgbImage, rect: Rect, color: Rgb<u8>, thickness: i32) {
    for t in 0..thickness {
        let x = (rect.left() - t).max(0);
        let y = (rect.top() - t).max(0);
        let w = rect.width() + (t * 2) as u32;
        let h = rect.height() + (t * 2) as u32;
        if x + w as i32 <= img.width() as i32 && y + h as i32 <= img.height() as i32 {
            draw_hollow_rect_mut(img, Rect::at(x, y).of_size(w, h), color);
        }
    }
}

fn draw_thick_line(
    img: &mut RgbImage,
    p1: (f32, f32),
    p2: (f32, f32),
    color: Rgb<u8>,
    thickness: i32,
) {
    let half = thickness / 2;
    for dy in -half..=half {
        for dx in -half..=half {
            draw_line_segment_mut(
                img,
                (p1.0 + dx as f32, p1.1 + dy as f32),
                (p2.0 + dx as f32, p2.1 + dy as f32),
                color,
            );
        }
    }
}

pub struct InferenceWorker {
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl InferenceWorker {
    pub fn start(
        initial_model_path: String,
        raw_rx: Receiver<RgbImage>,
        rendered_tx: SyncSender<RgbImage>,
        cmd_rx: Receiver<WorkerCommand>,
        shared_cfg: Arc<Mutex<SharedConfig>>,
        shared_telemetry: Arc<Mutex<SharedTelemetry>>,
        sound_player: SoundPlayer,
    ) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);

        let handle = thread::spawn(move || {
            let font_opt = load_system_font();
            let mut current_model_path = initial_model_path;
            let mut current_res = shared_cfg.lock().unwrap().resolution;

            let mut model_opt = match load_tract_model(&current_model_path, current_res) {
                Ok(m) => {
                    if let Ok(mut tel) = shared_telemetry.lock() {
                        tel.model_status = format!(
                            "tract-onnx: {} ({})",
                            current_model_path,
                            current_res.label()
                        );
                    }
                    Some(m)
                }
                Err(e) => {
                    if let Ok(mut tel) = shared_telemetry.lock() {
                        tel.model_status = format!("Ошибка модели {}: {}", current_model_path, e);
                    }
                    None
                }
            };

            let mut tracker = ByteTracker::new(30, 0.30);
            let mut frame_counter: u64 = 0;
            let mut alert_flash_until: Option<Instant> = None;
            let mut mp4_writer: Option<Mp4PipeWriter> = None;
            let mut last_tick = Instant::now();
            let mut fps_ema = 0.0_f32;
            let mut last_frame_dims = (640_u32, 480_u32);

            while !stop_clone.load(Ordering::Relaxed) {
                while let Ok(cmd) = cmd_rx.try_recv() {
                    match cmd {
                        WorkerCommand::LoadModel(path) => {
                            current_model_path = path;
                            match load_tract_model(&current_model_path, current_res) {
                                Ok(m) => {
                                    model_opt = Some(m);
                                    tracker.reset();
                                    if let Ok(mut tel) = shared_telemetry.lock() {
                                        tel.model_status = format!(
                                            "tract-onnx: {} ({})",
                                            current_model_path,
                                            current_res.label()
                                        );
                                    }
                                }
                                Err(e) => {
                                    if let Ok(mut tel) = shared_telemetry.lock() {
                                        tel.model_status = format!("Ошибка модели: {}", e);
                                    }
                                }
                            }
                        }
                        WorkerCommand::RebuildResolution(new_res) => {
                            if new_res != current_res {
                                current_res = new_res;
                                match load_tract_model(&current_model_path, current_res) {
                                    Ok(m) => {
                                        model_opt = Some(m);
                                        if let Ok(mut tel) = shared_telemetry.lock() {
                                            tel.model_status = format!(
                                                "tract-onnx: {} ({})",
                                                current_model_path,
                                                current_res.label()
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        if let Ok(mut tel) = shared_telemetry.lock() {
                                            tel.model_status = format!(
                                                "Модель не поддерживает {}: {}",
                                                current_res.label(),
                                                e
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        WorkerCommand::ResetTracker => {
                            tracker.reset();
                            if let Ok(mut tel) = shared_telemetry.lock() {
                                tel.total_in = 0;
                                tel.total_out = 0;
                                tel.total_roi_entries = 0;
                                tel.next_track_id = 1;
                                tel.alert_history.clear();
                                tel.last_alert_message.clear();
                            }
                        }
                        WorkerCommand::ClearLogs => {
                            if let Ok(mut tel) = shared_telemetry.lock() {
                                tel.detection_logs.clear();
                            }
                        }
                        WorkerCommand::StartRecording => {
                            if mp4_writer.is_none() {
                                let ts = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .map(|d| d.as_secs())
                                    .unwrap_or(0);
                                let filename = format!("output_{}.mp4", ts);
                                let fps = if fps_ema > 5.0 { fps_ema } else { 25.0 };
                                if let Ok(w) = Mp4PipeWriter::start(
                                    &filename,
                                    last_frame_dims.0,
                                    last_frame_dims.1,
                                    fps,
                                ) {
                                    mp4_writer = Some(w);
                                    if let Ok(mut tel) = shared_telemetry.lock() {
                                        tel.is_recording = true;
                                        tel.recording_path = Some(filename);
                                        tel.recorded_frames = 0;
                                    }
                                }
                            }
                        }
                        WorkerCommand::StopRecording => {
                            if let Some(w) = mp4_writer.take() {
                                w.stop();
                            }
                            if let Ok(mut tel) = shared_telemetry.lock() {
                                tel.is_recording = false;
                                tel.recording_path = None;
tel.recorded_frames = 0;
}
}
}
}
let Ok(raw_frame) = raw_rx.recv_timeout(Duration::from_millis(15)) else {
continue;
};
let cfg = shared_cfg.lock().unwrap().clone();
let infer_start = Instant::now();
let mut working_frame = if cfg.use_cpu_blur {
gaussian_blur_f32(&raw_frame, 1.2)
} else {
raw_frame
};
let img_w = working_frame.width();
let img_h = working_frame.height();
last_frame_dims = (img_w, img_h);
let orig_w = img_w as f32;
let orig_h = img_h as f32;
frame_counter += 1;
let is_flashing = alert_flash_until
.map(|until| Instant::now() < until)
.unwrap_or(false);
// Отрисовка зоны ROI
if cfg.roi.enabled {
let roi_rect = cfg.roi.to_imageproc_rect(img_w, img_h);
let roi_color = if is_flashing {
Rgb([255, 40, 40])
} else {
Rgb([0, 200, 255])
};
draw_thick_rect(&mut working_frame, roi_rect, roi_color, 2);
if let Some(font) = &font_opt {
draw_text_mut(
&mut working_frame,
roi_color,
roi_rect.left() + 6,
roi_rect.top() + 6,
PxScale::from(18.0),
font,
"ROI ZONE",
);
}
}
// Отрисовка виртуальной линии
if cfg.counting_line.enabled {
let (p1, p2) = cfg.counting_line.to_pixels(img_w, img_h);
let line_color = if is_flashing {
Rgb([255, 60, 40])
} else {
Rgb([255, 215, 0])
};
draw_thick_line(&mut working_frame, p1, p2, line_color, 3);
draw_filled_circle_mut(
&mut working_frame,
(p1.0 as i32, p1.1 as i32),
6,
Rgb([0, 255, 80]),
);
draw_filled_circle_mut(
&mut working_frame,
(p2.0 as i32, p2.1 as i32),
6,
Rgb([255, 80, 40]),
);
let mx = (p1.0 + p2.0) * 0.5;
let my = (p1.1 + p2.1) * 0.5;
let dx = p2.0 - p1.0;
let dy = p2.1 - p1.1;
let len = (dx * dx + dy * dy).sqrt().max(1.0);
let nx = dy / len;
let ny = -dx / len;
let tip = (mx + nx * 26.0, my + ny * 26.0);
draw_thick_line(&mut working_frame, (mx, my), tip, Rgb([0, 255, 120]), 2);
if let Some(font) = &font_opt {
draw_text_mut(
&mut working_frame,
Rgb([0, 255, 120]),
tip.0 as i32 + 4,
tip.1 as i32 - 8,
PxScale::from(16.0),
font,
"IN",
);
}
}
// Инференс YOLOv8 и трекинг ByteTrack
let dets = if let Some(model) = &model_opt {
detect_objects(model, &working_frame, &cfg)
} else {
Vec::new()
};
let mut active_tracks = tracker.update(&dets, cfg.conf_threshold);
let mut class_counts = BTreeMap::new();
let mut new_logs = Vec::with_capacity(active_tracks.len());
let mut new_alerts: Vec<String> = Vec::new();
let now_ms = SystemTime::now()
.duration_since(UNIX_EPOCH)
.map(|d| d.as_millis())
.unwrap_or(0);
for trk in &mut active_tracks {
let (rx, ry, rw, rh) = trk.as_rect_tuple();
let class_name = COCO_CLASSES.get(trk.class_id).copied().unwrap_or("unknown");
let mut color = color_for_id(trk.id);
let mut event_tag = String::new();
if cfg.roi.enabled && tracker.alerted_roi_ids.insert(trk.id) {
tracker.total_roi_entries += 1;
event_tag = "ROI_ENTER".to_string();
color = Rgb([255, 40, 40]);
new_alerts.push(format!("ROI: {} #{}", class_name, trk.id));
if cfg.visual_alerts_enabled {
alert_flash_until = Some(Instant::now() + Duration::from_millis(900));
}
if cfg.sound_alerts_enabled {
sound_player.play(AlertTone::RoiEnter);
}
}
if let Some(prev_c) = trk.prev_center {
if let Some(is_in) =
cfg.counting_line
.check_crossing(prev_c, trk.curr_center, orig_w, orig_h)
{
if is_in {
if tracker.counted_in_ids.insert(trk.id) {
tracker.total_in += 1;
event_tag = "LINE_IN".to_string();
color = Rgb([0, 255, 80]);
new_alerts.push(format!("LINE IN: {} #{}", class_name, trk.id));
if cfg.visual_alerts_enabled {
alert_flash_until =
Some(Instant::now() + Duration::from_millis(900));
}
if cfg.sound_alerts_enabled {
sound_player.play(AlertTone::LineCrossing);
}
}
} else if tracker.counted_out_ids.insert(trk.id) {
tracker.total_out += 1;
event_tag = "LINE_OUT".to_string();
color = Rgb([255, 60, 60]);
new_alerts.push(format!("LINE OUT: {} #{}", class_name, trk.id));
if cfg.visual_alerts_enabled {
alert_flash_until =
Some(Instant::now() + Duration::from_millis(900));
}
if cfg.sound_alerts_enabled {
sound_player.play(AlertTone::LineCrossing);
}
}
}
}
*class_counts.entry(class_name.to_string()).or_insert(0) += 1;
if cfg.is_logging_active {
new_logs.push(DetectionLogEntry {
frame_idx: frame_counter,
timestamp_ms: now_ms,
track_id: trk.id,
class_id: trk.class_id,
class_name: class_name.to_string(),
confidence: trk.score,
x: rx,
y: ry,
width: rw as i32,
height: rh as i32,
event: event_tag,
});
}
if cfg.draw_trails && trk.history.len() > 1 {
for pair in trk.history.make_contiguous().windows(2) {
draw_thick_line(&mut working_frame, pair[0], pair[1], color, 2);
}
}
let bbox_rect = Rect::at(rx, ry).of_size(rw, rh);
draw_thick_rect(&mut working_frame, bbox_rect, color, 2);
if let Some(font) = &font_opt {
let label = format!("ID:{} {} {:.0}%", trk.id, class_name, trk.score * 100.0);
let scale = PxScale::from(17.0);
let (tw, th) = text_size(scale, font, &label);
let label_y = (ry - th as i32 - 4).max(0);
let bg_w = (tw + 8).min(img_w.saturating_sub(rx.max(0) as u32));
let bg_h = (th + 4).min(img_h.saturating_sub(label_y as u32));
if bg_w > 0 && bg_h > 0 {
draw_filled_rect_mut(
&mut working_frame,
Rect::at(rx.max(0), label_y).of_size(bg_w, bg_h),
color,
);
draw_text_mut(
&mut working_frame,
Rgb([0, 0, 0]),
rx.max(0) + 4,
label_y + 1,
scale,
font,
&label,
);
}
}
}
// Оверлей статистики
if cfg.draw_stats_overlay {
if let Some(font) = &font_opt {
let total: usize = class_counts.values().sum();
let mut lines = vec![format!("Tracked: {}", total)];
if cfg.counting_line.enabled {
lines.push(format!(
"Line IN: {} | OUT: {}",
tracker.total_in, tracker.total_out
));
}
if cfg.roi.enabled {
lines.push(format!("ROI Entries: {}", tracker.total_roi_entries));
}
for (name, count) in &class_counts {
lines.push(format!("{}: {}", name, count));
}
let line_h = 20_u32;
let box_h = (lines.len() as u32 * line_h + 10).min(img_h);
let box_w = 225_u32.min(img_w);
draw_filled_rect_mut(
&mut working_frame,
Rect::at(8, 8).of_size(box_w, box_h),
Rgb([20, 20, 20]),
);
let scale = PxScale::from(16.0);
for (i, line) in lines.iter().enumerate() {
draw_text_mut(
&mut working_frame,
Rgb([0, 255, 180]),
14,
12 + (i as i32) * line_h as i32,
scale,
font,
line,
);
}
}
}
let mut rec_frames_inc = 0;
if let Some(w) = &mut mp4_writer {
if w.write_frame(&working_frame).is_ok() {
rec_frames_inc = 1;
}
}
let infer_ms = infer_start.elapsed().as_secs_f32() * 1000.0;
let now = Instant::now();
let dt = now.duration_since(last_tick).as_secs_f32();
last_tick = now;
if dt > 0.0 {
let inst_fps = 1.0 / dt;
fps_ema = if fps_ema == 0.0 {
inst_fps
} else {
fps_ema * 0.85 + inst_fps * 0.15
};
}
if let Ok(mut tel) = shared_telemetry.lock() {
tel.inference_fps = fps_ema;
tel.inference_ms = infer_ms;
tel.class_counts = class_counts;
tel.total_in = tracker.total_in;
tel.total_out = tracker.total_out;
tel.total_roi_entries = tracker.total_roi_entries;
tel.next_track_id = tracker.next_id;
tel.recorded_frames += rec_frames_inc;
if !new_logs.is_empty() {
tel.detection_logs.extend(new_logs);
}
for alert in new_alerts {
tel.last_alert_message = alert.clone();
if tel.alert_history.len() >= 10 {
tel.alert_history.pop_front();
}
tel.alert_history.push_back(alert);
}
if cfg.visual_alerts_enabled
&& alert_flash_until
.map(|until| Instant::now() < until)
.unwrap_or(false)
{
draw_thick_rect(
&mut working_frame,
Rect::at(4, 4).of_size(img_w.saturating_sub(8), img_h.saturating_sub(8)),
Rgb([255, 30, 30]),
4,
);
if let Some(font) = &font_opt {
let alert_text = format!("ALERT: {}", tel.last_alert_message);
let scale = PxScale::from(19.0);
let (tw, th) = text_size(scale, font, &alert_text);
let bx = (img_w as i32 - tw as i32 - 20).max(10);
let bw = (tw + 12).min(img_w.saturating_sub(bx as u32));
let bh = (th + 10).min(img_h);
if bw > 0 && bh > 0 {
draw_filled_rect_mut(
&mut working_frame,
Rect::at(bx, 10).of_size(bw, bh),
Rgb([220, 20, 20]),
);
draw_text_mut(
&mut working_frame,
Rgb([255, 255, 255]),
bx + 6,
13,
scale,
font,
&alert_text,
);
}
}
}
}
let _ = rendered_tx.try_send(working_frame);
}
if let Some(w) = mp4_writer.take() {
w.stop();
}
});
Self {
stop_flag,
handle: Some(handle),
}
}
pub fn stop(&mut self) {
self.stop_flag.store(true, Ordering::Relaxed);
if let Some(h) = self.handle.take() {
let _ = h.join();
}
}
}
impl Drop for InferenceWorker {
fn drop(&mut self) {
self.stop();
}
}
