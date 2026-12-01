use std::{
    sync::mpsc::{self, SyncSender},
    thread,
    time::Duration,
};
use rodio::{source::SineWave, OutputStream, Sink, Source};

#[derive(Clone, Copy)]
pub enum AlertTone {
    RoiEnter,
    LineCrossing,
}

pub struct SoundPlayer {
    tx: SyncSender<AlertTone>,
}

impl SoundPlayer {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::sync_channel::<AlertTone>(4);
        thread::spawn(move || {
            let Ok((_stream, stream_handle)) = OutputStream::try_default() else {
                eprintln!("Аудиоустройство недоступно: звуковые алерты отключены");
                return;
            };

            while let Ok(tone) = rx.recv() {
                if let Ok(sink) = Sink::try_new(&stream_handle) {
                    match tone {
                        AlertTone::RoiEnter => {
                            let s1 = SineWave::new(880.0)
                                .take_duration(Duration::from_millis(110))
                                .amplify(0.20);
                            let s2 = SineWave::new(1174.66)
                                .take_duration(Duration::from_millis(140))
                                .amplify(0.20);
                            sink.append(s1);
                            sink.append(s2);
                        }
                        AlertTone::LineCrossing => {
                            let s1 = SineWave::new(660.0)
                                .take_duration(Duration::from_millis(120))
                                .amplify(0.18);
                            sink.append(s1);
                        }
                    }
                    sink.sleep_until_end();
                }
            }
        });
        Self { tx }
    }

    pub fn play(&self, tone: AlertTone) {
        let _ = self.tx.try_send(tone);
    }
}
