use std::collections::{HashSet, VecDeque};
use crate::detector::{iou_box, RawDetection};

#[derive(Clone)]
pub struct Track {
    pub id: u64,
    pub class_id: usize,
    pub bbox: [f32; 4], // [x1, y1, x2, y2]
    pub vel: [f32; 4],
    pub score: f32,
    pub hits: u32,
    pub time_since_update: u32,
    pub prev_center: Option<(f32, f32)>,
    pub curr_center: (f32, f32),
    pub history: VecDeque<(f32, f32)>,
}

impl Track {
    pub fn center_f32(b: &[f32; 4]) -> (f32, f32) {
        ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)
    }

    pub fn new(id: u64, det: &RawDetection) -> Self {
        let c = Self::center_f32(&det.bbox);
        let mut history = VecDeque::with_capacity(32);
        history.push_back(c);
        Self {
            id,
            class_id: det.class_id,
            bbox: det.bbox,
            vel: [0.0; 4],
            score: det.score,
            hits: 1,
            time_since_update: 0,
            prev_center: None,
            curr_center: c,
            history,
        }
    }

    pub fn predict(&mut self) {
        for k in 0..4 {
            self.bbox[k] += self.vel[k];
        }
        self.time_since_update += 1;
    }

    pub fn update(&mut self, det: &RawDetection) {
        let alpha_pos = 0.7;
        let alpha_vel = 0.3;

        self.prev_center = Some(self.curr_center);

        for k in 0..4 {
            let new_vel = det.bbox[k] - self.bbox[k];
            self.vel[k] = self.vel[k] * (1.0 - alpha_vel) + new_vel * alpha_vel;
            self.bbox[k] = self.bbox[k] * (1.0 - alpha_pos) + det.bbox[k] * alpha_pos;
        }

        self.curr_center = Self::center_f32(&self.bbox);
        self.score = det.score;
        self.class_id = det.class_id;
        self.hits += 1;
        self.time_since_update = 0;

        if self.history.len() >= 30 {
            self.history.pop_front();
        }
        self.history.push_back(self.curr_center);
    }

    pub fn as_rect_tuple(&self) -> (i32, i32, u32, u32) {
        let x1 = self.bbox[0].max(0.0) as i32;
        let y1 = self.bbox[1].max(0.0) as i32;
        let w = (self.bbox[2] - self.bbox[0]).max(1.0) as u32;
        let h = (self.bbox[3] - self.bbox[1]).max(1.0) as u32;
        (x1, y1, w, h)
    }
}

pub struct ByteTracker {
    pub tracks: Vec<Track>,
    pub next_id: u64,
    pub max_age: u32,
    pub iou_threshold: f32,
    pub counted_in_ids: HashSet<u64>,
    pub counted_out_ids: HashSet<u64>,
    pub alerted_roi_ids: HashSet<u64>,
    pub total_in: usize,
    pub total_out: usize,
    pub total_roi_entries: usize,
}

impl ByteTracker {
    pub fn new(max_age: u32, iou_threshold: f32) -> Self {
        Self {
            tracks: Vec::new(),
            next_id: 1,
            max_age,
            iou_threshold,
            counted_in_ids: HashSet::new(),
            counted_out_ids: HashSet::new(),
            alerted_roi_ids: HashSet::new(),
            total_in: 0,
            total_out: 0,
            total_roi_entries: 0,
        }
    }

    pub fn reset(&mut self) {
        self.tracks.clear();
        self.next_id = 1;
        self.counted_in_ids.clear();
        self.counted_out_ids.clear();
        self.alerted_roi_ids.clear();
        self.total_in = 0;
        self.total_out = 0;
        self.total_roi_entries = 0;
    }

    fn associate(
        tracks: &[Track],
        track_indices: &[usize],
        dets: &[RawDetection],
        det_indices: &[usize],
        iou_thresh: f32,
    ) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
        let mut pairs = Vec::new();
        for &ti in track_indices {
            for &di in det_indices {
                if tracks[ti].class_id == dets[di].class_id {
                    let score = iou_box(&tracks[ti].bbox, &dets[di].bbox);
                    if score >= iou_thresh {
                        pairs.push((score, ti, di));
                    }
                }
            }
        }

        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut matched = Vec::new();
        let mut used_tracks = vec![false; tracks.len()];
        let mut used_dets = vec![false; dets.len()];

        for (_score, ti, di) in pairs {
            if !used_tracks[ti] && !used_dets[di] {
                used_tracks[ti] = true;
                used_dets[di] = true;
                matched.push((ti, di));
            }
        }

        let unmatched_tracks = track_indices
            .iter()
            .copied()
            .filter(|&ti| !used_tracks[ti])
            .collect();
        let unmatched_dets = det_indices
            .iter()
            .copied()
            .filter(|&di| !used_dets[di])
            .collect();

        (matched, unmatched_tracks, unmatched_dets)
    }

    pub fn update(&mut self, detections: &[RawDetection], high_thresh: f32) -> Vec<Track> {
        for trk in &mut self.tracks {
            trk.predict();
        }

        let mut high_dets = Vec::new();
        let mut low_dets = Vec::new();
        for (i, d) in detections.iter().enumerate() {
            if d.score >= high_thresh {
                high_dets.push(i);
            } else {
                low_dets.push(i);
            }
        }

        let all_track_indices: Vec<usize> = (0..self.tracks.len()).collect();

        let (matched_1, unmatched_tracks_1, unmatched_high_dets) = Self::associate(
            &self.tracks,
            &all_track_indices,
            detections,
            &high_dets,
            self.iou_threshold,
        );

        for (ti, di) in matched_1 {
            self.tracks[ti].update(&detections[di]);
        }

        let (matched_2, _unmatched_tracks_2, _unmatched_low_dets) = Self::associate(
            &self.tracks,
            &unmatched_tracks_1,
            detections,
            &low_dets,
            0.35,
        );

        for (ti, di) in matched_2 {
            self.tracks[ti].update(&detections[di]);
        }

        for di in unmatched_high_dets {
            let trk = Track::new(self.next_id, &detections[di]);
            self.next_id += 1;
            self.tracks.push(trk);
        }

        let max_age = self.max_age;
        self.tracks.retain(|t| t.time_since_update <= max_age);

        self.tracks
            .iter()
            .filter(|t| t.time_since_update == 0)
            .cloned()
            .collect()
    }
}
