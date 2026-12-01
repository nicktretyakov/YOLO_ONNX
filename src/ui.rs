use std::sync::{
    mpsc::{self, Receiver, Sender, SyncSender},
    Arc, Mutex,
};

use eframe::egui;
use image::RgbImage;

use crate::{
    audio::SoundPlayer,
    capture::{CaptureWorker, VideoSource},
    config::{InferenceResolution, SharedConfig, SharedTelemetry, WorkerCommand, COCO_CLASSES},
    logger::{save_logs_csv, save_logs_json},
    worker::InferenceWorker,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum DragHandle {
    LineA,
    LineB,
    RoiTopLeft,
    RoiBottomRight,
}

pub struct App {
    capture_worker: CaptureWorker,
    inference_worker: InferenceWorker,
    raw_frame_tx: SyncSender<RgbImage>,
    rendered_rx: Receiver<RgbImage>,
    cmd_tx: Sender<WorkerCommand>,

    shared_cfg: Arc<Mutex<SharedConfig>>,
    shared_telemetry: Arc<Mutex<SharedTelemetry>>,

    cfg: SharedConfig,
    texture: Option<egui::TextureHandle>,
    class_search_query: String,
    active_drag: Option<DragHandle>,

    camera_idx: u32,
    uri_input: String,
    active_source_label: String,
    active_model_path: String,
    export_status: String,
}

impl App {
    pub fn new(onnx_model_path: &str) -> Self {
        let initial_cfg = SharedConfig::default();
        let shared_cfg = Arc::new(Mutex::new(initial_cfg.clone()));
        let shared_telemetry = Arc::new(Mutex::new(SharedTelemetry::default()));

        let (raw_tx, raw_rx) = mpsc::sync_channel::<RgbImage>(1);
        let (rendered_tx, rendered_rx) = mpsc::sync_channel::<RgbImage>(1);
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();

        let capture_worker = CaptureWorker::start(VideoSource::Camera(0), raw_tx.clone());
        let inference_worker = InferenceWorker::start(
            onnx_model_path.to_string(),
            raw_rx,
            rendered_tx,
            cmd_rx,
            Arc::clone(&shared_cfg),
            Arc::clone(&shared_telemetry),
            SoundPlayer::new(),
        );

        Self {
            capture_worker,
            inference_worker,
            raw_frame_tx: raw_tx,
            rendered_rx,
            cmd_tx,
            shared_cfg,
            shared_telemetry,
            cfg: initial_cfg,
            texture: None,
            class_search_query: String::new(),
            active_drag: None,
            camera_idx: 0,
            uri_input: String::from("rtsp://127.0.0.1:8554/stream"),
            active_source_label: String::from("Camera 0"),
            active_model_path: onnx_model_path.to_string(),
            export_status: String::new(),
        }
    }

    fn sync_config_to_worker(&self) {
        if let Ok(mut shared) = self.shared_cfg.lock() {
            *shared = self.cfg.clone();
        }
    }

    fn switch_source(&mut self, source: VideoSource, label: String) {
        let _ = self.cmd_tx.send(WorkerCommand::StopRecording);
        self.capture_worker.stop();
        self.capture_worker = CaptureWorker::start(source, self.raw_frame_tx.clone());
        let _ = self.cmd_tx.send(WorkerCommand::ResetTracker);
        self.active_source_label = label;
        self.texture = None;
    }

    fn export_csv(&mut self) {
        let logs = self.shared_telemetry.lock().unwrap().detection_logs.clone();
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("detections_log.csv")
            .add_filter("CSV", &["csv"])
            .save_file()
        {
            self.export_status = match save_logs_csv(&path, &logs) {
                Ok(msg) | Err(msg) => msg,
            };
        }
    }

    fn export_json(&mut self) {
        let logs = self.shared_telemetry.lock().unwrap().detection_logs.clone();
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("detections_log.json")
            .add_filter("JSON", &["json"])
            .save_file()
        {
            self.export_status = match save_logs_json(&path, &logs) {
                Ok(msg) | Err(msg) => msg,
            };
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Ok(rgb_img) = self.rendered_rx.try_recv() {
            let image = egui::ColorImage::from_rgb(
                [rgb_img.width() as usize, rgb_img.height() as usize],
                rgb_img.as_raw(),
            );
            match &mut self.texture {
                Some(tex) => tex.set(image, egui::TextureOptions::LINEAR),
                None => {
                    self.texture =
                        Some(ctx.load_texture("video_feed", image, egui::TextureOptions::LINEAR));
                }
            }
        }

        let tel = self.shared_telemetry.lock().unwrap().clone();
        let mut cfg_changed = false;

        // Верхняя панель управления
        egui::TopBottomPanel::top("controls").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Камера:");
                ui.add(egui::DragValue::new(&mut self.camera_idx).range(0..=10));
                if ui.button("Подключить").clicked() {
                    let idx = self.camera_idx;
                    self.switch_source(VideoSource::Camera(idx), format!("Camera {}", idx));
                }

                ui.separator();

                if ui.button("Видеофайл...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Video", &["mp4", "avi", "mkv", "mov", "webm"])
                        .pick_file()
                    {
                        let path_str = path.to_string_lossy().to_string();
                        self.uri_input = path_str.clone();
                        self.switch_source(VideoSource::Uri(path_str.clone()), path_str);
                    }
                }

                ui.add(
                    egui::TextEdit::singleline(&mut self.uri_input)
                        .desired_width(170.0)
                        .hint_text("Файл или rtsp://..."),
                );
                if ui.button("Открыть URI").clicked() && !self.uri_input.trim().is_empty() {
                    let uri = self.uri_input.trim().to_string();
                    self.switch_source(VideoSource::Uri(uri.clone()), uri);
                }

                ui.separator();

                if ui.button("Модель .onnx...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("ONNX Model", &["onnx"])
                        .pick_file()
                    {
                        let p = path.to_string_lossy().to_string();
                        self.active_model_path = p.clone();
                        let _ = self.cmd_tx.send(WorkerCommand::LoadModel(p));
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.strong(format!(
                        "AI: {:.1} FPS ({:.0} ms)",
                        tel.inference_fps, tel.inference_ms
                    ));
                });
            });

            ui.separator();

            ui.horizontal(|ui| {
                ui.label("Вход YOLO:");
                for res in [
                    InferenceResolution::Res320,
                    InferenceResolution::Res416,
                    InferenceResolution::Res640,
                ] {
                    if ui
                        .selectable_label(self.cfg.resolution == res, res.label())
                        .clicked()
                    {
                        self.cfg.resolution = res;
                        cfg_changed = true;
                        let _ = self.cmd_tx.send(WorkerCommand::RebuildResolution(res));
                    }
                }

                ui.separator();

                cfg_changed |= ui.checkbox(&mut self.cfg.use_cpu_blur, "CPU Blur").changed();
                cfg_changed |= ui.checkbox(&mut self.cfg.draw_trails, "Траектории").changed();
                cfg_changed |= ui
                    .checkbox(&mut self.cfg.draw_stats_overlay, "Оверлей")
                    .changed();
                cfg_changed |= ui
                    .add(egui::Slider::new(&mut self.cfg.conf_threshold, 0.2..=0.95).text("Conf"))
                    .changed();
                cfg_changed |= ui
                    .add(egui::Slider::new(&mut self.cfg.nms_threshold, 0.1..=0.95).text("NMS"))
                    .changed();

                ui.separator();

                if !tel.is_recording {
                    if ui.button("⏺ Запись MP4").clicked() {
                        let _ = self.cmd_tx.send(WorkerCommand::StartRecording);
                    }
                } else {
                    if ui.button("⏹ Стоп MP4").clicked() {
                        let _ = self.cmd_tx.send(WorkerCommand::StopRecording);
                    }
                    if let Some(path) = &tel.recording_path {
                        ui.colored_label(
                            egui::Color32::LIGHT_RED,
                            format!("REC: {} ({})", path, tel.recorded_frames),
                        );
                    }
                }
            });
            ui.add_space(4.0);
        });

        // Правая боковая панель
        egui::SidePanel::right("stats_panel")
            .resizable(true)
            .default_width(290.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(6.0);

                    ui.heading("Оповещения (Алерты)");
                    ui.horizontal(|ui| {
                        cfg_changed |= ui
                            .checkbox(&mut self.cfg.sound_alerts_enabled, "Звук")
                            .changed();
                        cfg_changed |= ui
                            .checkbox(&mut self.cfg.visual_alerts_enabled, "Визуальная вспышка")
                            .changed();
                    });
if !tel.last_alert_message.is_empty() {
ui.colored_label(
egui::Color32::LIGHT_RED,
format!("Последнее: {}", tel.last_alert_message),
);
}
ui.separator();
ui.heading("Фильтр по классам");
cfg_changed |= ui
.checkbox(
&mut self.cfg.filter_classes_enabled,
"Считать только выбранные классы",
)
.changed();
if self.cfg.filter_classes_enabled {
ui.horizontal(|ui| {
if ui.button("Только люди").clicked() {
self.cfg.enabled_classes = [false; 80];
self.cfg.enabled_classes[0] = true;
cfg_changed = true;
}
if ui.button("Транспорт").clicked() {
self.cfg.enabled_classes = [false; 80];
for idx in [1, 2, 3, 5, 7] {
self.cfg.enabled_classes[idx] = true;
}
cfg_changed = true;
}
if ui.button("Все").clicked() {
self.cfg.enabled_classes = [true; 80];
cfg_changed = true;
}
});
ui.add(
egui::TextEdit::singleline(&mut self.class_search_query)
.hint_text("Поиск класса (person, car...)"),
);
let query = self.class_search_query.trim().to_lowercase();
egui::Frame::group(ui.style()).show(ui, |ui| {
egui::ScrollArea::vertical()
.id_salt("classes_scroll")
.max_height(120.0)
.show(ui, |ui| {
for (idx, &name) in COCO_CLASSES.iter().enumerate() {
if query.is_empty() || name.contains(&query) {
cfg_changed |= ui
.checkbox(
&mut self.cfg.enabled_classes[idx],
format!("{}: {}", idx, name),
)
.changed();
}
}
});
});
}
ui.separator();
ui.heading("Линия пересечения");
cfg_changed |= ui
.checkbox(&mut self.cfg.counting_line.enabled, "Включить линию подсчёта")
.changed();
if self.cfg.counting_line.enabled {
ui.horizontal(|ui| {
ui.colored_label(
egui::Color32::LIGHT_GREEN,
format!("Вошло (IN): {}", tel.total_in),
);
ui.separator();
ui.colored_label(
egui::Color32::LIGHT_RED,
format!("Вышло (OUT): {}", tel.total_out),
);
});
ui.horizontal(|ui| {
ui.label("A:");
cfg_changed |= ui
.add(
egui::DragValue::new(&mut self.cfg.counting_line.ax)
.speed(0.01)
.range(0.0..=1.0),
)
.changed();
cfg_changed |= ui
.add(
egui::DragValue::new(&mut self.cfg.counting_line.ay)
.speed(0.01)
.range(0.0..=1.0),
)
.changed();
ui.label("B:");
cfg_changed |= ui
.add(
egui::DragValue::new(&mut self.cfg.counting_line.bx)
.speed(0.01)
.range(0.0..=1.0),
)
.changed();
cfg_changed |= ui
.add(
egui::DragValue::new(&mut self.cfg.counting_line.by)
.speed(0.01)
.range(0.0..=1.0),
)
.changed();
});
}
ui.separator();
ui.heading("Зона контроля (ROI)");
cfg_changed |= ui
.checkbox(&mut self.cfg.roi.enabled, "Фильтровать по зоне ROI")
.changed();
if self.cfg.roi.enabled {
ui.label(format!("Входов в зону ROI: {}", tel.total_roi_entries));
ui.horizontal(|ui| {
ui.label("X1/Y1:");
cfg_changed |= ui
.add(
egui::DragValue::new(&mut self.cfg.roi.x1)
.speed(0.01)
.range(0.0..=1.0),
)
.changed();
cfg_changed |= ui
.add(
egui::DragValue::new(&mut self.cfg.roi.y1)
.speed(0.01)
.range(0.0..=1.0),
)
.changed();
});
ui.horizontal(|ui| {
ui.label("X2/Y2:");
cfg_changed |= ui
.add(
egui::DragValue::new(&mut self.cfg.roi.x2)
.speed(0.01)
.range(0.0..=1.0),
)
.changed();
cfg_changed |= ui
.add(
egui::DragValue::new(&mut self.cfg.roi.y2)
.speed(0.01)
.range(0.0..=1.0),
)
.changed();
});
}
ui.separator();
ui.heading("ByteTrack и экспорт");
let total: usize = tel.class_counts.values().sum();
ui.strong(format!("Активных треков: {}", total));
ui.label(format!("Всего выдано ID: {}", tel.next_track_id - 1));
if ui.button("Сбросить трекер и счётчики").clicked() {
let _ = self.cmd_tx.send(WorkerCommand::ResetTracker);
}
cfg_changed |= ui
.checkbox(&mut self.cfg.is_logging_active, "Писать лог в память")
.changed();
ui.label(format!("Записей в буфере: {}", tel.detection_logs.len()));
ui.horizontal(|ui| {
if ui.button("Экспорт CSV").clicked() {
self.export_csv();
}
if ui.button("Экспорт JSON").clicked() {
self.export_json();
}
if ui.button("Очистить").clicked() {
let _ = self.cmd_tx.send(WorkerCommand::ClearLogs);
self.export_status.clear();
}
});
if !self.export_status.is_empty() {
ui.small(&self.export_status);
}
ui.separator();
ui.heading("Классы на кадре");
if tel.class_counts.is_empty() {
ui.label("Объекты не обнаружены");
} else {
for (class_name, count) in &tel.class_counts {
ui.horizontal(|ui| {
ui.label(class_name);
ui.with_layout(
egui::Layout::right_to_left(egui::Align::Center),
|ui| {
ui.strong(count.to_string());
},
);
});
}
}
if !tel.alert_history.is_empty() {
ui.separator();
ui.heading("Журнал алертов");
for item in tel.alert_history.iter().rev() {
ui.small(format!("• {}", item));
}
}
ui.separator();
ui.small(&tel.model_status);
ui.small(format!("Источник: {}", self.active_source_label));
});
});
// Центральная область: видеопоток + перетаскивание линий и ROI мышью
egui::CentralPanel::default().show(ctx, |ui| {
if let Some(tex) = &self.texture {
let avail = ui.available_size();
let tex_size = tex.size_vec2();
let scale = (avail.x / tex_size.x).min(avail.y / tex_size.y).min(1.0);
let display_size = tex_size * scale;
ui.centered_and_justified(|ui| {
let response = ui.add(
egui::Image::new((tex.id(), display_size))
.sense(egui::Sense::click_and_drag()),
);
let rect = response.rect;
if let Some(pointer_pos) = response.interact_pointer_pos() {
let nx = ((pointer_pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
let ny = ((pointer_pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0);
if response.drag_started() {
let mut best_handle = None;
let mut best_dist = 0.06_f32;
if self.cfg.counting_line.enabled {
let da = ((nx - self.cfg.counting_line.ax).powi(2)
+ (ny - self.cfg.counting_line.ay).powi(2))
.sqrt();
if da < best_dist {
best_dist = da;
best_handle = Some(DragHandle::LineA);
}
let db = ((nx - self.cfg.counting_line.bx).powi(2)
+ (ny - self.cfg.counting_line.by).powi(2))
.sqrt();
if db < best_dist {
best_dist = db;
best_handle = Some(DragHandle::LineB);
}
}
if self.cfg.roi.enabled {
let d_tl = ((nx - self.cfg.roi.x1).powi(2)
+ (ny - self.cfg.roi.y1).powi(2))
.sqrt();
if d_tl < best_dist {
best_dist = d_tl;
best_handle = Some(DragHandle::RoiTopLeft);
}
let d_br = ((nx - self.cfg.roi.x2).powi(2)
+ (ny - self.cfg.roi.y2).powi(2))
.sqrt();
if d_br < best_dist {
best_handle = Some(DragHandle::RoiBottomRight);
}
}
self.active_drag = best_handle;
}
if response.dragged() {
match self.active_drag {
Some(DragHandle::LineA) => {
self.cfg.counting_line.ax = nx;
self.cfg.counting_line.ay = ny;
cfg_changed = true;
}
Some(DragHandle::LineB) => {
self.cfg.counting_line.bx = nx;
self.cfg.counting_line.by = ny;
cfg_changed = true;
}
Some(DragHandle::RoiTopLeft) => {
self.cfg.roi.x1 = nx;
self.cfg.roi.y1 = ny;
cfg_changed = true;
}
Some(DragHandle::RoiBottomRight) => {
self.cfg.roi.x2 = nx;
self.cfg.roi.y2 = ny;
cfg_changed = true;
}
None => {}
}
}
}
if response.drag_stopped() {
self.active_drag = None;
}
});
} else {
ui.centered_and_justified(|ui| {
ui.label("Ожидание кадров от источника...");
});
}
});
if cfg_changed {
self.sync_config_to_worker();
}
ctx.request_repaint();
}
}
impl Drop for App {
fn drop(&mut self) {
self.capture_worker.stop();
self.inference_worker.stop();
}
}
