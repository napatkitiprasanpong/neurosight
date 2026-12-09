//! The near / far view.
//!
//! Collection works in one of two modes, chosen from how far away the person is:
//!
//! * **Near** (person closer than about 1.5 m): the face is big enough to read, so Collection
//!   also measures the face expression, and Analysis checks head gestures and the handshake offer.
//! * **Far**: only the person's place is measured (angle from the camera axis and distance), and
//!   only for people who are looking at the user.
//!
//! This file holds the geometry (angle, distance, "is this person looking at me") and the
//! switch between the two modes. It contains no camera or model code, so it is fully testable.
//!
//! Distance comes from the shoulder width with a pinhole-camera model. It is a rough estimate
//! (about +-25%): shoulders differ between people and shrink when the body is turned.

use neurosight_common::{kp, GrayFrame, Pose, RgbFrame, Subject, ViewMode};

/// Tunable numbers for the view. The defaults suit a typical webcam.
#[derive(Clone, Debug)]
pub struct ViewConfig {
    /// A keypoint counts as "seen" if its confidence is at least this.
    pub min_score: f32,
    /// Horizontal field of view of the camera, in degrees (most webcams: 60 to 78).
    pub hfov_deg: f32,
    /// Assumed real shoulder width, in metres.
    pub shoulder_width_m: f32,
    /// Far -> Near when the person is closer than this (metres).
    pub near_enter_m: f32,
    /// Near -> Far when the person is farther than this (metres). Larger than `near_enter_m`
    /// so the mode does not flicker at the border.
    pub near_exit_m: f32,
    /// A mode change must be wanted for this long (seconds) before it happens.
    pub dwell_s: f64,
    /// ...and this long when nobody is seen at all (so a dropped frame does not switch modes).
    pub lost_dwell_s: f64,
    /// Looking at the camera: how far the nose may sit from the middle of the eyes, as a
    /// fraction of the eye distance. About 0 for a frontal face; it grows as the head turns away.
    pub frontal_max_offset: f32,
}

impl Default for ViewConfig {
    fn default() -> Self {
        Self {
            min_score: 0.3,
            hfov_deg: 65.0,
            shoulder_width_m: 0.40,
            near_enter_m: 1.5,
            near_exit_m: 1.9,
            dwell_s: 0.5,
            lost_dwell_s: 1.5,
            frontal_max_offset: 0.35,
        }
    }
}

fn half_tan(cfg: &ViewConfig) -> f32 {
    (cfg.hfov_deg.to_radians() / 2.0).tan()
}

/// Distance in metres from the shoulder width as a fraction of the image width.
pub fn distance_from_span(span: f32, cfg: &ViewConfig) -> f32 {
    cfg.shoulder_width_m / (span.max(1e-3) * 2.0 * half_tan(cfg))
}

/// Angle from the camera axis in degrees for a horizontal image position (0.0 left .. 1.0 right).
/// Negative = left of the image, positive = right.
pub fn bearing_from_x(x: f32, cfg: &ViewConfig) -> f32 {
    ((x - 0.5) * 2.0 * half_tan(cfg)).atan().to_degrees()
}

/// Is this person looking toward the camera? The nose and both eyes must be seen, and the nose
/// must sit roughly between the eyes (a head turned to the side pushes the nose toward one eye).
pub fn is_facing(pose: &Pose, cfg: &ViewConfig) -> bool {
    let nose = pose.keypoints[kp::NOSE];
    let le = pose.keypoints[kp::LEFT_EYE];
    let re = pose.keypoints[kp::RIGHT_EYE];
    if nose.score < cfg.min_score || le.score < cfg.min_score || re.score < cfg.min_score {
        return false;
    }
    let eye_dx = (le.x - re.x).abs();
    if eye_dx < 1e-4 {
        return false;
    }
    let offset = (nose.x - (le.x + re.x) / 2.0).abs() / eye_dx;
    offset <= cfg.frontal_max_offset
}

/// Measure the person in a pose. `None` if the shoulders are not both seen.
pub fn subject_from_pose(pose: &Pose, cfg: &ViewConfig) -> Option<Subject> {
    let ls = pose.keypoints[kp::LEFT_SHOULDER];
    let rs = pose.keypoints[kp::RIGHT_SHOULDER];
    if ls.score < cfg.min_score || rs.score < cfg.min_score {
        return None;
    }
    let span = (ls.x - rs.x).abs();
    if span < 0.02 {
        return None;
    }
    let mid_x = (ls.x + rs.x) / 2.0;
    Some(Subject {
        mid_x,
        mid_y: (ls.y + rs.y) / 2.0,
        span,
        facing: is_facing(pose, cfg),
        bearing_deg: bearing_from_x(mid_x, cfg),
        distance_m: distance_from_span(span, cfg),
    })
}

/// Cut the face out of a color picture and shrink it to `out` x `out` grayscale for the
/// expression model. The box is placed from the eyes (the face is about 2.8 eye distances wide).
/// Returns `None` if the eyes are not seen, the face is too small to read (under 10 pixels
/// between the eyes), or the box would stick out of the picture.
pub fn crop_face_gray(frame: &RgbFrame, pose: &Pose, out: usize, min_score: f32) -> Option<GrayFrame> {
    let le = pose.keypoints[kp::LEFT_EYE];
    let re = pose.keypoints[kp::RIGHT_EYE];
    if le.score < min_score || re.score < min_score || out == 0 {
        return None;
    }
    let w = frame.width as f32;
    let h = frame.height as f32;
    let dx = (le.x - re.x) * w;
    let dy = (le.y - re.y) * h;
    let d = (dx * dx + dy * dy).sqrt();
    if d < 10.0 {
        return None;
    }
    let side = d * 2.8;
    let cx = (le.x + re.x) / 2.0 * w;
    let cy = (le.y + re.y) / 2.0 * h + 0.4 * d;
    let x0 = cx - side / 2.0;
    let y0 = cy - side / 2.0;
    if x0 < 0.0 || y0 < 0.0 || x0 + side > w || y0 + side > h {
        return None;
    }

    let step = side / out as f32;
    let mut data = Vec::with_capacity(out * out);
    for oy in 0..out {
        let sy0 = (y0 + oy as f32 * step) as usize;
        let sy1 = (((y0 + (oy + 1) as f32 * step) as usize).max(sy0 + 1)).min(frame.height);
        for ox in 0..out {
            let sx0 = (x0 + ox as f32 * step) as usize;
            let sx1 = (((x0 + (ox + 1) as f32 * step) as usize).max(sx0 + 1)).min(frame.width);
            let mut sum: u32 = 0;
            let mut count: u32 = 0;
            for y in sy0..sy1 {
                for x in sx0..sx1 {
                    let i = (y * frame.width + x) * 3;
                    let r = frame.data[i] as u32;
                    let g = frame.data[i + 1] as u32;
                    let b = frame.data[i + 2] as u32;
                    sum += (299 * r + 587 * g + 114 * b) / 1000;
                    count += 1;
                }
            }
            data.push((sum / count.max(1)) as u8);
        }
    }
    Some(GrayFrame::new(out, out, data))
}

/// Chooses between Near and Far from the person's distance, with a gap between the two
/// thresholds and a waiting time, so the mode does not flicker.
pub struct ModeSwitcher {
    cfg: ViewConfig,
    current: ViewMode,
    pending: Option<(ViewMode, f64)>,
    forced: Option<ViewMode>,
}

impl ModeSwitcher {
    pub fn new(cfg: ViewConfig) -> Self {
        Self {
            cfg,
            current: ViewMode::Far,
            pending: None,
            forced: None,
        }
    }

    pub fn view(&self) -> ViewMode {
        self.current
    }

    /// Lock the mode to Near or Far (for testing without walking back and forth), or `None`
    /// to go back to choosing it automatically.
    pub fn force(&mut self, mode: Option<ViewMode>) {
        self.forced = mode;
        if let Some(m) = mode {
            self.current = m;
        }
        self.pending = None;
    }

    pub fn forced(&self) -> Option<ViewMode> {
        self.forced
    }

    /// Back to Far with nothing pending (the forced mode, if any, stays).
    pub fn reset(&mut self) {
        self.current = self.forced.unwrap_or(ViewMode::Far);
        self.pending = None;
    }

    /// Feed the person seen in this frame (or nobody) and get the mode to use for this frame.
    pub fn update(&mut self, subject: Option<&Subject>, t: f64) -> ViewMode {
        if let Some(f) = self.forced {
            self.current = f;
            return f;
        }
        let desired = match (subject, self.current) {
            (Some(s), ViewMode::Far) if s.distance_m <= self.cfg.near_enter_m => ViewMode::Near,
            (Some(s), ViewMode::Near) if s.distance_m >= self.cfg.near_exit_m => ViewMode::Far,
            (Some(_), current) => current,
            // Nobody seen: wide view.
            (None, _) => ViewMode::Far,
        };
        if desired == self.current {
            self.pending = None;
            return self.current;
        }
        let needed = if subject.is_some() {
            self.cfg.dwell_s
        } else {
            self.cfg.lost_dwell_s
        };
        match self.pending {
            Some((mode, since)) if mode == desired => {
                if t - since >= needed {
                    self.current = desired;
                    self.pending = None;
                }
            }
            _ => self.pending = Some((desired, t)),
        }
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurosight_common::Keypoint;

    fn kpt(x: f32, y: f32, score: f32) -> Keypoint {
        Keypoint { x, y, score }
    }

    /// A person facing the camera, shoulders `span` wide, centered at `mid_x`.
    fn person(mid_x: f32, span: f32) -> Pose {
        let mut k = [kpt(0.5, 0.5, 0.0); 17];
        k[kp::NOSE] = kpt(mid_x, 0.25, 0.9);
        k[kp::LEFT_EYE] = kpt(mid_x + 0.03, 0.22, 0.9);
        k[kp::RIGHT_EYE] = kpt(mid_x - 0.03, 0.22, 0.9);
        k[kp::LEFT_SHOULDER] = kpt(mid_x + span / 2.0, 0.4, 0.9);
        k[kp::RIGHT_SHOULDER] = kpt(mid_x - span / 2.0, 0.4, 0.9);
        Pose::new(k)
    }

    fn subj(distance_m: f32) -> Subject {
        Subject {
            mid_x: 0.5,
            mid_y: 0.4,
            span: 0.2,
            facing: true,
            bearing_deg: 0.0,
            distance_m,
        }
    }

    #[test]
    fn distance_shrinks_as_the_shoulders_get_wider() {
        let cfg = ViewConfig::default();
        let d_wide = distance_from_span(0.2, &cfg);
        let d_narrow = distance_from_span(0.1, &cfg);
        assert!((d_wide - 1.57).abs() < 0.05, "{}", d_wide);
        assert!((d_narrow - 3.14).abs() < 0.1, "{}", d_narrow);
        assert!(d_narrow > d_wide);
    }

    #[test]
    fn bearing_is_zero_in_the_middle_and_half_the_fov_at_the_edge() {
        let cfg = ViewConfig::default();
        assert!(bearing_from_x(0.5, &cfg).abs() < 1e-4);
        assert!((bearing_from_x(1.0, &cfg) - 32.5).abs() < 0.1);
        assert!((bearing_from_x(0.0, &cfg) + 32.5).abs() < 0.1);
        assert!(bearing_from_x(0.75, &cfg) > 0.0);
    }

    #[test]
    fn subject_has_angle_distance_and_facing() {
        let cfg = ViewConfig::default();
        let s = subject_from_pose(&person(0.7, 0.1), &cfg).unwrap();
        assert!(s.facing);
        assert!(s.bearing_deg > 10.0);
        assert!(s.distance_m > 2.5);
    }

    #[test]
    fn no_shoulders_means_no_subject() {
        let cfg = ViewConfig::default();
        let mut p = person(0.5, 0.2);
        p.keypoints[kp::LEFT_SHOULDER].score = 0.1;
        assert!(subject_from_pose(&p, &cfg).is_none());
    }

    #[test]
    fn hidden_face_or_turned_head_is_not_facing() {
        let cfg = ViewConfig::default();
        let mut p = person(0.5, 0.2);
        p.keypoints[kp::NOSE].score = 0.1;
        assert!(!is_facing(&p, &cfg));

        // Head turned: the nose sits next to one eye instead of between them.
        let mut p = person(0.5, 0.2);
        p.keypoints[kp::NOSE].x = 0.5 + 0.03;
        assert!(!is_facing(&p, &cfg));

        // A small turn is still "looking at me".
        let mut p = person(0.5, 0.2);
        p.keypoints[kp::NOSE].x = 0.5 + 0.01;
        assert!(is_facing(&p, &cfg));
    }

    #[test]
    fn face_crop_has_the_requested_size_and_gray_value() {
        let frame = RgbFrame::new(640, 480, vec![100u8; 640 * 480 * 3]);
        let mut p = person(0.5, 0.3);
        p.keypoints[kp::LEFT_EYE] = kpt(0.55, 0.4, 0.9);
        p.keypoints[kp::RIGHT_EYE] = kpt(0.45, 0.4, 0.9);
        let face = crop_face_gray(&frame, &p, 64, 0.3).expect("face");
        assert_eq!((face.width, face.height), (64, 64));
        assert!(face.data.iter().all(|&v| v == 100));
    }

    #[test]
    fn face_crop_refuses_tiny_or_cut_off_faces() {
        let frame = RgbFrame::new(640, 480, vec![100u8; 640 * 480 * 3]);
        // Eyes 1 pixel apart: too small to read.
        let mut p = person(0.5, 0.3);
        p.keypoints[kp::LEFT_EYE] = kpt(0.5008, 0.4, 0.9);
        p.keypoints[kp::RIGHT_EYE] = kpt(0.4992, 0.4, 0.9);
        assert!(crop_face_gray(&frame, &p, 64, 0.3).is_none());
        // Face at the left edge: the box would stick out of the picture.
        let mut p = person(0.5, 0.3);
        p.keypoints[kp::LEFT_EYE] = kpt(0.15, 0.4, 0.9);
        p.keypoints[kp::RIGHT_EYE] = kpt(0.05, 0.4, 0.9);
        assert!(crop_face_gray(&frame, &p, 64, 0.3).is_none());
        // Eyes not seen.
        let mut p = person(0.5, 0.3);
        p.keypoints[kp::LEFT_EYE].score = 0.0;
        assert!(crop_face_gray(&frame, &p, 64, 0.3).is_none());
    }

    #[test]
    fn switches_to_near_only_after_the_dwell_time() {
        let mut s = ModeSwitcher::new(ViewConfig::default());
        assert_eq!(s.view(), ViewMode::Far);
        assert_eq!(s.update(Some(&subj(1.0)), 0.0), ViewMode::Far);
        assert_eq!(s.update(Some(&subj(1.0)), 0.3), ViewMode::Far);
        assert_eq!(s.update(Some(&subj(1.0)), 0.6), ViewMode::Near);
    }

    #[test]
    fn there_is_a_gap_between_the_near_and_far_limits() {
        let mut s = ModeSwitcher::new(ViewConfig::default());
        for i in 0..30 {
            s.update(Some(&subj(1.0)), i as f64 * 0.05);
        }
        assert_eq!(s.view(), ViewMode::Near);
        // 1.7 m is between the limits (1.5 and 1.9): stay Near, however long.
        for i in 30..100 {
            s.update(Some(&subj(1.7)), i as f64 * 0.05);
        }
        assert_eq!(s.view(), ViewMode::Near);
        // 2.5 m for a while: Far.
        for i in 100..130 {
            s.update(Some(&subj(2.5)), i as f64 * 0.05);
        }
        assert_eq!(s.view(), ViewMode::Far);
    }

    #[test]
    fn a_brief_gap_in_detection_does_not_change_the_mode() {
        let mut s = ModeSwitcher::new(ViewConfig::default());
        for i in 0..30 {
            s.update(Some(&subj(1.0)), i as f64 * 0.05);
        }
        assert_eq!(s.view(), ViewMode::Near);
        // Nobody seen for 1 s: still Near. Nobody for 2 s: Far.
        for i in 30..50 {
            s.update(None, i as f64 * 0.05);
        }
        assert_eq!(s.view(), ViewMode::Near);
        for i in 50..80 {
            s.update(None, i as f64 * 0.05);
        }
        assert_eq!(s.view(), ViewMode::Far);
    }

    #[test]
    fn a_forced_mode_wins_until_released() {
        let mut s = ModeSwitcher::new(ViewConfig::default());
        s.force(Some(ViewMode::Near));
        assert_eq!(s.update(None, 0.0), ViewMode::Near);
        assert_eq!(s.update(Some(&subj(5.0)), 10.0), ViewMode::Near);
        s.force(None);
        assert_eq!(s.forced(), None);
        s.update(Some(&subj(5.0)), 11.0);
        s.update(Some(&subj(5.0)), 11.6);
        assert_eq!(s.view(), ViewMode::Far);
    }
}
