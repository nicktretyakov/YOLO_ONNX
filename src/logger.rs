use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};
use serde::Serialize;

#[derive(Clone, Serialize)]
pub struct DetectionLogEntry {
    pub frame_idx: u64,
    pub timestamp_ms: u128,
    pub track_id: u64,
    pub class_id: usize,
    pub class_name: String,
    pub confidence: f32,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub event: String,
}

pub fn save_logs_csv(path: &Path, logs: &[DetectionLogEntry]) -> Result<String, String> {
    let file = File::create(path).map_err(|e| format!("Ошибка записи CSV: {}", e))?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "frame_idx,timestamp_ms,track_id,class_id,class_name,confidence,x,y,width,height,event"
    )
    .map_err(|e| format!("Ошибка записи заголовка CSV: {}", e))?;

    for e in logs {
        writeln!(
            w,
            "{},{},{},{},{},{:.4},{},{},{},{},{}",
            e.frame_idx,
            e.timestamp_ms,
            e.track_id,
            e.class_id,
            e.class_name,
            e.confidence,
            e.x,
            e.y,
            e.width,
            e.height,
            e.event
        )
        .map_err(|e| format!("Ошибка записи строки CSV: {}", e))?;
    }

    w.flush()
        .map_err(|e| format!("Ошибка сохранения файла CSV: {}", e))?;

    Ok(format!("CSV сохранён ({} строк): {}", logs.len(), path.display()))
}

pub fn save_logs_json(path: &Path, logs: &[DetectionLogEntry]) -> Result<String, String> {
    let file = File::create(path).map_err(|e| format!("Ошибка создания JSON: {}", e))?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, logs)
        .map_err(|e| format!("Ошибка сериализации JSON: {}", e))?;
    writer
        .flush()
        .map_err(|e| format!("Ошибка сохранения файла JSON: {}", e))?;

    Ok(format!("JSON сохранён ({} записей): {}", logs.len(), path.display()))
}
