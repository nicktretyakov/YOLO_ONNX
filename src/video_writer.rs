use std::{
    io::Write,
    process::{Child, Command, Stdio},
};
use image::{imageops::FilterType, RgbImage};

pub struct Mp4PipeWriter {
    child: Child,
    width: u32,
    height: u32,
}

impl Mp4PipeWriter {
    pub fn start(filename: &str, width: u32, height: u32, fps: f32) -> std::io::Result<Self> {
        let even_w = width - (width % 2);
        let even_h = height - (height % 2);
        let size_arg = format!("{}x{}", even_w, even_h);
        let fps_arg = format!("{:.2}", fps.clamp(5.0, 60.0));

        let child = Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                &size_arg,
                "-r",
                &fps_arg,
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                filename,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;

        Ok(Self {
            child,
            width: even_w,
            height: even_h,
        })
    }

    pub fn write_frame(&mut self, img: &RgbImage) -> std::io::Result<()> {
        let Some(stdin) = self.child.stdin.as_mut() else {
            return Ok(());
        };
        if img.width() == self.width && img.height() == self.height {
            stdin.write_all(img.as_raw())
        } else {
            let resized =
                image::imageops::resize(img, self.width, self.height, FilterType::Nearest);
            stdin.write_all(resized.as_raw())
        }
    }

    pub fn stop(mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}
