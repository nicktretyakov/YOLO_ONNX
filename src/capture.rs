use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::SyncSender,
        Arc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use ffmpeg_sidecar::{command::FfmpegCommand, event::FfmpegEvent};
use image::RgbImage;
use nokhwa::{
    pixel_format::RgbFormat,
    utils::{CameraIndex, RequestedFormat, RequestedFormatType},
    Camera,
};

#[derive(Clone, Debug)]
pub enum VideoSource {
    Camera(u32),
    Uri(String),
}

pub struct CaptureWorker {
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl CaptureWorker {
    pub fn start(source: VideoSource, frame_tx: SyncSender<RgbImage>) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);

        let handle = thread::spawn(move || match source {
            VideoSource::Camera(idx) => {
                let index = CameraIndex::Index(idx);
                let requested = RequestedFormat::new::<RgbFormat>(
                    RequestedFormatType::AbsoluteHighestFrameRate,
                );
                let Ok(mut camera) = Camera::new(index, requested) else {
                    eprintln!("nokhwa: не удалось открыть камеру {}", idx);
                    return;
                };
                if camera.open_stream().is_err() {
                    eprintln!("nokhwa: не удалось запустить видеопоток камеры {}", idx);
                    return;
                }

                while !stop_clone.load(Ordering::Relaxed) {
                    if let Ok(buffer) = camera.frame() {
                        if let Ok(decoded) = buffer.decode_image::<RgbFormat>() {
                            let _ = frame_tx.try_send(decoded);
                        }
                    } else {
                        thread::sleep(Duration::from_millis(5));
                    }
                }
                let _ = camera.stop_stream();
            }
            VideoSource::Uri(uri) => {
                let _ = ffmpeg_sidecar::download::auto_download();
                let is_file = !uri.starts_with("rtsp://") && !uri.starts_with("http://");

                while !stop_clone.load(Ordering::Relaxed) {
                    let mut cmd = FfmpegCommand::new();
                    if is_file {
                        cmd.arg("-re");
                    } else {
                        cmd.args(["-rtsp_transport", "tcp"]);
                    }
                    cmd.input(&uri).rawvideo();

                    let Ok(mut child) = cmd.spawn() else {
                        eprintln!("ffmpeg-sidecar: не удалось открыть {}", uri);
                        thread::sleep(Duration::from_millis(500));
                        continue;
                    };

                    if let Ok(iter) = child.iter() {
                        for event in iter {
                            if stop_clone.load(Ordering::Relaxed) {
                                break;
                            }
                            if let FfmpegEvent::OutputFrame(frame) = event {
                                if let Some(img) =
                                    RgbImage::from_raw(frame.width, frame.height, frame.data)
                                {
                                    let _ = frame_tx.try_send(img);
                                }
                            }
                        }
                    }
                    let _ = child.kill();

                    if !is_file {
                        thread::sleep(Duration::from_millis(300));
                    }
                }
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

impl Drop for CaptureWorker {
    fn drop(&mut self) {
        self.stop();
    }
}
