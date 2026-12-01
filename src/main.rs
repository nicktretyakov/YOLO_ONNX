mod audio;
mod capture;
mod config;
mod detector;
mod logger;
mod tracker;
mod ui;
mod video_writer;
mod worker;

use eframe::egui;
use ui::App;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1360.0, 840.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Pure Rust Vision (tract-onnx + nokhwa + imageproc + egui)",
        options,
        Box::new(|_cc| Ok(Box::new(App::new("yolov8n.onnx")))),
    )
}
