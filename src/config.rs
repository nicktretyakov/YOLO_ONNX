use std::collections::{BTreeMap, VecDeque};
use imageproc::rect::Rect;
use crate::logger::DetectionLogEntry;

pub const COCO_CLASSES: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum InferenceResolution {
    Res320 = 320,
    Res416 = 416,
    Res640 = 640,
}

impl InferenceResolution {
    pub fn as_usize(self) -> usize {
        self as usize
    }

    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Res320 => "320×320 (Быстро)",
            Self::Res416 => "416×416 (Баланс)",
            Self::Res640 => "640×640 (Точно)",
        }
    }
}

#[derive(Clone, Copy)]
pub struct NormRoi {
    pub enabled: bool,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl NormRoi {
    pub fn default_box() -> Self {
        Self {
            enabled: false,
            x1: 0.12,
            y1: 0.12,
            x2: 0.88,
            y2: 0.88,
        }
    }

    pub fn normalized(&self) -> (f32, f32, f32, f32) {
        (
            self.x1.min(self.x2).clamp(0.0, 1.0),
            self.y1.min(self.y2).clamp(0.0, 1.0),
            self.x1.max(self.x2).clamp(0.0, 1.0),
            self.y1.max(self.y2).clamp(0.0, 1.0),
        )
    }

    pub fn to_imageproc_rect(&self, w: u32, h: u32) -> Rect {
        let (nx1, ny1, nx2, ny2) = self.normalized();
        let px1 = (nx1 * w as f32).round() as i32;
        let py1 = (ny1 * h as f32).round() as i32;
        let px2 = (nx2 * w as f32).round() as i32;
        let py2 = (ny2 * h as f32).round() as i32;
        Rect::at(px1, py1).of_size((px2 - px1).max(1) as u32, (py2 - py1).max(1) as u32)
    }

    pub fn contains_center(&self, cx: f32, cy: f32, w: f32, h: f32) -> bool {
        if !self.enabled {
            return true;
        }
        let (nx1, ny1, nx2, ny2) = self.normalized();
        let nx = cx / w.max(1.0);
        let ny = cy / h.max(1.0);
        nx >= nx1 && nx <= nx2 && ny >= ny1 && ny <= ny2
    }
}

#[derive(Clone, Copy)]
pub struct CountingLine {
    pub enabled: bool,
    pub ax: f32,
    pub ay: f32,
    pub bx: f32,
    pub by: f32,
}

impl CountingLine {
    pub fn default_horizontal() -> Self {
        Self {
            enabled: true,
            ax: 0.15,
            ay: 0.55,
            bx: 0.85,
            by: 0.55,
        }
    }

    pub fn to_pixels(&self, w: u32, h: u32) -> ((f32, f32), (f32, f32)) {
        let p1 = (
            self.ax.clamp(0.0, 1.0) * w as f32,
            self.ay.clamp(0.0, 1.0) * h as f32,
        );
        let p2 = (
            self.bx.clamp(0.0, 1.0) * w as f32,
            self.by.clamp(0.0, 1.0) * h as f32,
        );
        (p1, p2)
    }

    pub fn check_crossing(
        &self,
        prev_px: (f32, f32),
        curr_px: (f32, f32),
        frame_w: f32,
        frame_h: f32,
    ) -> Option<bool> {
        if !self.enabled {
            return None;
        }

        let ax = self.ax * frame_w;
        let ay = self.ay * frame_h;
        let bx = self.bx * frame_w;
        let by = self.by * frame_h;

        let (x1, y1) = prev_px;
        let (x2, y2) = curr_px;

        let abx = bx - ax;
        let aby = by - ay;

        let cross1 = abx * (y1 - ay) - aby * (x1 - ax);
        let cross2 = abx * (y2 - ay) - aby * (x2 - ax);

        if (cross1 > 0.0 && cross2 > 0.0)
            || (cross1 < 0.0 && cross2 < 0.0)
            || (cross1 == 0.0 && cross2 == 0.0)
        {
            return None;
        }

        let dx = x2 - x1;
        let dy = y2 - y1;
        let denom = abx * dy - aby * dx;
        if denom.abs() < 1e-6 {
            return None;
        }

        let t = ((x1 - ax) * dy - (y1 - ay) * dx) / denom;
        if !(0.0..=1.0).contains(&t) {
            return None;
        }

        Some(cross1 > 0.0 && cross2 <= 0.0)
    }
}

#[derive(Clone)]
pub struct SharedConfig {
    pub resolution: InferenceResolution,
    pub conf_threshold: f32,
    pub low_conf_threshold: f32,
    pub nms_threshold: f32,
    pub use_cpu_blur: bool,
    pub draw_stats_overlay: bool,
    pub draw_trails: bool,
    pub filter_classes_enabled: bool,
    pub enabled_classes: [bool; 80],
    pub roi: NormRoi,
    pub counting_line: CountingLine,
    pub sound_alerts_enabled: bool,
    pub visual_alerts_enabled: bool,
    pub is_logging_active: bool,
}

impl Default for SharedConfig {
    fn default() -> Self {
        let mut enabled_classes = [false; 80];
        // По умолчанию включены популярные классы: person (0), bicycle (1), car (2), motorcycle (3), bus (5), truck (7)
        for idx in [0, 1, 2, 3, 5, 7] {
            enabled_classes[idx] = true;
        }

        Self {
            resolution: InferenceResolution::Res416,
            conf_threshold: 0.45,
            low_conf_threshold: 0.15,
            nms_threshold: 0.50,
            use_cpu_blur: false,
            draw_stats_overlay: true,
            draw_trails: true,
            filter_classes_enabled: false,
            enabled_classes,
            roi: NormRoi::default_box(),
            counting_line: CountingLine::default_horizontal(),
            sound_alerts_enabled: true,
            visual_alerts_enabled: true,
            is_logging_active: true,
        }
    }
}

#[derive(Clone)]
pub struct SharedTelemetry {
    pub inference_fps: f32,
    pub inference_ms: f32,
    pub class_counts: BTreeMap<String, usize>,
    pub total_in: usize,
    pub total_out: usize,
    pub total_roi_entries: usize,
    pub next_track_id: u64,
    pub last_alert_message: String,
    pub alert_history: VecDeque<String>,
    pub detection_logs: Vec<DetectionLogEntry>,
    pub is_recording: bool,
    pub recording_path: Option<String>,
    pub recorded_frames: u64,
    pub model_status: String,
}

impl Default for SharedTelemetry {
    fn default() -> Self {
        Self {
            inference_fps: 0.0,
            inference_ms: 0.0,
            class_counts: BTreeMap::new(),
            total_in: 0,
            total_out: 0,
            total_roi_entries: 0,
            next_track_id: 1,
            last_alert_message: String::new(),
            alert_history: VecDeque::with_capacity(12),
            detection_logs: Vec::with_capacity(10_000),
            is_recording: false,
            recording_path: None,
            recorded_frames: 0,
            model_status: String::new(),
        }
    }
}

pub enum WorkerCommand {
    LoadModel(String),
    RebuildResolution(InferenceResolution),
    ResetTracker,
    ClearLogs,
    StartRecording,
    StopRecording,
}
