//! The one entry point of Part 2: `Observation` in, `Event`s out.
//!
//! What is checked depends on the view that Collection chose:
//!
//! | | Near view | Far view |
//! |---|---|---|
//! | who counts | the followed person | only a person looking at the user |
//! | appeared / left | yes | yes |
//! | waving | yes | yes |
//! | nodding, shaking, looking around, handshake offer | yes | no |
//! | face expression (neutral + 7 emotions) | yes | no |
//! | where (angle) and how far (metres) | attached to every event | attached to every event, plus a `Located` event when the person moves |
//!
//! In far view a person who is not looking at the user is treated as not there at all (no events;
//! if they were being followed, "left" comes after a second).
//!
//! In motion-only mode (the observation has no pose) the `MotionAnalyzer` is used instead.

use neurosight_common::{Action, Distance, Event, Expression, Observation, Subject, ViewMode, Zone};

use crate::face::{ExpressionAnalyzer, FaceConfig};
use crate::pose::{PoseAnalyzer, PoseConfig, PoseDebug};
use crate::{Config, FrameStats, MotionAnalyzer};

/// All the tunable numbers of Analysis in one place.
#[derive(Clone, Debug)]
pub struct AnalyzerConfig {
    pub pose: PoseConfig,
    pub motion: Config,
    pub face: FaceConfig,
    /// Closer than this (metres) an event is tagged `Distance::Near`...
    pub near_m: f32,
    /// ...and farther than this `Distance::Far`.
    pub far_m: f32,
    /// Smoothing of angle and distance (weight of the newest measurement, 0 to 1).
    pub place_alpha: f32,
    /// Far view: report `Located` when the angle changed by at least this many degrees...
    pub located_bearing_deg: f32,
    /// ...or the distance changed by at least this many metres and this fraction of the distance.
    pub located_dist_m: f32,
    pub located_dist_frac: f32,
    /// At least this long between two `Located` events.
    pub located_min_gap_s: f64,
}

impl Default for AnalyzerConfig {
    fn default() -> Self {
        Self {
            pose: PoseConfig::default(),
            motion: Config::default(),
            face: FaceConfig::default(),
            near_m: 1.5,
            far_m: 3.5,
            place_alpha: 0.3,
            located_bearing_deg: 10.0,
            located_dist_m: 0.75,
            located_dist_frac: 0.25,
            located_min_gap_s: 1.0,
        }
    }
}

pub struct Analyzer {
    cfg: AnalyzerConfig,
    motion: MotionAnalyzer,
    pose: PoseAnalyzer,
    face: ExpressionAnalyzer,
    last_view: ViewMode,
    /// Smoothed (angle, distance) of the followed person.
    smoothed: Option<(f32, f32)>,
    /// (angle, distance, time) when a place was last reported in far view.
    last_placed: Option<(f32, f32, f64)>,
}

impl Analyzer {
    pub fn new(cfg: AnalyzerConfig) -> Self {
        Self {
            motion: MotionAnalyzer::new(cfg.motion.clone()),
            pose: PoseAnalyzer::new(cfg.pose.clone()),
            face: ExpressionAnalyzer::new(cfg.face.clone()),
            last_view: ViewMode::Far,
            smoothed: None,
            last_placed: None,
            cfg,
        }
    }

    /// Forget everything seen so far (mode change, camera back on).
    pub fn reset(&mut self) {
        *self = Analyzer::new(self.cfg.clone());
    }

    /// Numbers from the pose analyzer, for tuning.
    pub fn pose_debug(&self) -> PoseDebug {
        self.pose.debug()
    }

    /// State of the motion-only analyzer (still / moving / waving).
    pub fn motion_state(&self) -> Action {
        self.motion.state()
    }

    pub fn motion_stats(&self) -> FrameStats {
        self.motion.stats()
    }

    /// The face expression currently reported, if any.
    pub fn expression(&self) -> Option<Expression> {
        self.face.current()
    }

    /// Smoothed (angle in degrees, distance in metres) of the followed person.
    pub fn place(&self) -> Option<(f32, f32)> {
        self.smoothed
    }

    fn bucket(&self, metres: f32) -> Distance {
        if metres < self.cfg.near_m {
            Distance::Near
        } else if metres > self.cfg.far_m {
            Distance::Far
        } else {
            Distance::Medium
        }
    }

    /// Tag an event with the view and, if a person is followed, where they are.
    fn decorate(&self, event: &mut Event, view: ViewMode) {
        event.view = view;
        if event.action == Action::Left {
            return;
        }
        if let Some((bearing, metres)) = self.smoothed {
            event.bearing_deg = Some(bearing);
            event.distance_m = Some(metres);
            event.distance = Some(self.bucket(metres));
        }
    }

    fn smooth_place(&mut self, subject: Option<&Subject>) {
        if let Some(s) = subject {
            let a = self.cfg.place_alpha;
            self.smoothed = Some(match self.smoothed {
                None => (s.bearing_deg, s.distance_m),
                Some((b, d)) => (b + a * (s.bearing_deg - b), d + a * (s.distance_m - d)),
            });
        }
    }

    fn new_event(&self, t: f64, action: Action, confidence: f32, subject: Option<&Subject>, view: ViewMode) -> Event {
        let mut event = Event {
            time_s: t,
            action,
            zone: subject.map(|s| Zone::from_x(s.mid_x)),
            distance: None,
            facing_camera: true,
            confidence,
            bearing_deg: None,
            distance_m: None,
            view,
        };
        self.decorate(&mut event, view);
        event
    }

    /// Analyze one observation. Usually returns nothing; returns an event when something worth
    /// announcing happens.
    pub fn process(&mut self, obs: &Observation) -> Vec<Event> {
        let t = obs.time_s;
        let view = obs.view;
        let mut events: Vec<Event> = Vec::new();

        // Motion-only mode: no pose, so no people, views or expressions.
        let pose = match obs.pose.as_ref() {
            Some(p) => p,
            None => {
                if let Some(mut e) = self.motion.process(&obs.gray, t) {
                    e.view = view;
                    events.push(e);
                }
                return events;
            }
        };

        self.pose.set_aspect(obs.aspect);
        self.pose.set_view(view);
        if view != self.last_view {
            self.last_view = view;
            self.face.reset();
            self.last_placed = None;
        }

        // Far view: only a person looking at the user counts.
        let looking = match (view, obs.subject.as_ref()) {
            (ViewMode::Far, Some(s)) => s.facing,
            _ => true,
        };
        self.smooth_place(if looking { obs.subject.as_ref() } else { None });

        if let Some(mut e) = self.pose.process(if looking { Some(pose) } else { None }, t) {
            self.decorate(&mut e, view);
            events.push(e);
        }

        if !self.pose.is_present() {
            self.smoothed = None;
            self.last_placed = None;
        }

        // Near view: face expression of the person who is there.
        if view == ViewMode::Near && self.pose.is_present() {
            if let Some((expr, confidence)) = self.face.process(obs.expression.as_ref(), t) {
                let action = expr.action();
                events.push(self.new_event(t, action, confidence, obs.subject.as_ref(), view));
            }
        } else {
            self.face.reset();
        }

        // Far view: say where the person is when it changes.
        if view == ViewMode::Far {
            if events.iter().any(|e| e.bearing_deg.is_some()) {
                // Another event already carries the place.
                if let Some((b, d)) = self.smoothed {
                    self.last_placed = Some((b, d, t));
                }
            } else if self.pose.is_present() && looking {
                if let Some((b, d)) = self.smoothed {
                    let report = match self.last_placed {
                        None => true,
                        Some((lb, ld, lt)) => {
                            let moved = (b - lb).abs() >= self.cfg.located_bearing_deg
                                || (d - ld).abs()
                                    >= self.cfg.located_dist_m.max(self.cfg.located_dist_frac * ld);
                            moved && t - lt >= self.cfg.located_min_gap_s
                        }
                    };
                    if report {
                        self.last_placed = Some((b, d, t));
                        events.push(self.new_event(t, Action::Located, 0.9, obs.subject.as_ref(), view));
                    }
                }
            }
        } else {
            self.last_placed = None;
        }

        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurosight_common::{kp, ExpressionReading, GrayFrame, Keypoint, Pose};
    use std::f64::consts::PI;

    const FPS: f64 = 30.0;

    fn kpt(x: f32, y: f32, score: f32) -> Keypoint {
        Keypoint { x, y, score }
    }

    /// A person facing the camera, arms down, in the middle of the image.
    fn base_keypoints() -> [Keypoint; 17] {
        let mut k = [kpt(0.5, 0.5, 0.0); 17];
        k[kp::NOSE] = kpt(0.5, 0.25, 0.9);
        k[kp::LEFT_EYE] = kpt(0.53, 0.22, 0.9);
        k[kp::RIGHT_EYE] = kpt(0.47, 0.22, 0.9);
        k[kp::LEFT_EAR] = kpt(0.56, 0.24, 0.9);
        k[kp::RIGHT_EAR] = kpt(0.44, 0.24, 0.9);
        k[kp::LEFT_SHOULDER] = kpt(0.6, 0.4, 0.9);
        k[kp::RIGHT_SHOULDER] = kpt(0.4, 0.4, 0.9);
        k[kp::LEFT_ELBOW] = kpt(0.65, 0.55, 0.9);
        k[kp::RIGHT_ELBOW] = kpt(0.35, 0.55, 0.9);
        k[kp::LEFT_WRIST] = kpt(0.65, 0.70, 0.9);
        k[kp::RIGHT_WRIST] = kpt(0.35, 0.70, 0.9);
        k[kp::LEFT_HIP] = kpt(0.57, 0.8, 0.9);
        k[kp::RIGHT_HIP] = kpt(0.43, 0.8, 0.9);
        k
    }

    /// Left hand raised and swinging sideways at 2.5 Hz.
    fn wave_keypoints(t: f64) -> [Keypoint; 17] {
        let mut k = base_keypoints();
        k[kp::LEFT_ELBOW] = kpt(0.65, 0.50, 0.9);
        let x = 0.65 + 0.12 * (2.0 * PI * 2.5 * t).sin();
        k[kp::LEFT_WRIST] = kpt(x as f32, 0.35, 0.9);
        k
    }

    /// Nose placed for the given head yaw / pitch in degrees.
    fn head_keypoints(yaw_deg: f64, pitch_deg: f64) -> [Keypoint; 17] {
        let (hx, hy) = crate::head::tests::nose_offset(yaw_deg, pitch_deg);
        let mut k = base_keypoints();
        let span = 0.2_f32;
        let shoulder_w = span * 4.0 / 3.0;
        k[kp::NOSE] = kpt(0.5 + hx * span, 0.4 + hy * shoulder_w, 0.9);
        k
    }

    fn subject(bearing_deg: f32, distance_m: f32, facing: bool) -> Subject {
        Subject {
            mid_x: 0.5,
            mid_y: 0.4,
            span: 0.2,
            facing,
            bearing_deg,
            distance_m,
        }
    }

    type Frame = ([Keypoint; 17], Option<Subject>, Option<ExpressionReading>);

    fn run<F: Fn(usize) -> Frame>(view: ViewMode, frames: usize, f: F) -> Vec<Event> {
        let mut analyzer = Analyzer::new(AnalyzerConfig::default());
        let mut out = Vec::new();
        for i in 0..frames {
            let (k, s, x) = f(i);
            let mut o = Observation::bare(i as f64 / FPS, 4.0 / 3.0, GrayFrame::filled(1, 1, 0));
            o.view = view;
            o.pose = Some(Pose::new(k));
            o.subject = s;
            o.expression = x;
            out.extend(analyzer.process(&o));
        }
        out
    }

    fn actions(events: &[Event]) -> Vec<Action> {
        events.iter().map(|e| e.action).collect()
    }

    fn smiling() -> ExpressionReading {
        ExpressionReading::peak(Expression::Happiness, 0.9)
    }

    #[test]
    fn far_view_reports_angle_and_distance_of_a_person_looking_at_you() {
        let events = run(ViewMode::Far, 150, |_| {
            (base_keypoints(), Some(subject(20.0, 3.0, true)), None)
        });
        // Appeared once, then nothing: a person standing still is not "located" again and again.
        assert_eq!(actions(&events), vec![Action::Appeared], "{:?}", events);
        let e = &events[0];
        assert_eq!(e.view, ViewMode::Far);
        assert!((e.bearing_deg.unwrap() - 20.0).abs() < 0.5);
        assert!((e.distance_m.unwrap() - 3.0).abs() < 0.1);
        assert_eq!(e.distance, Some(Distance::Medium));
        assert!(e.to_text().contains("20 degrees to the right"), "{}", e.to_text());
    }

    #[test]
    fn far_view_ignores_people_who_are_not_looking_at_you() {
        let events = run(ViewMode::Far, 150, |_| {
            (base_keypoints(), Some(subject(20.0, 3.0, false)), None)
        });
        assert!(events.is_empty(), "{:?}", events);
    }

    #[test]
    fn far_view_treats_a_person_who_turns_away_as_gone() {
        let events = run(ViewMode::Far, 100, |i| {
            (base_keypoints(), Some(subject(0.0, 3.0, i < 30)), None)
        });
        assert_eq!(actions(&events), vec![Action::Appeared, Action::Left]);
    }

    #[test]
    fn far_view_reports_when_the_person_moves() {
        let events = run(ViewMode::Far, 180, |i| {
            let bearing = if i < 30 { 0.0 } else { 25.0 };
            (base_keypoints(), Some(subject(bearing, 3.0, true)), None)
        });
        assert_eq!(events[0].action, Action::Appeared);
        let located: Vec<&Event> = events.iter().skip(1).collect();
        assert!(!located.is_empty() && located.len() <= 3, "{:?}", events);
        assert!(located.iter().all(|e| e.action == Action::Located));
        assert!(located.last().unwrap().bearing_deg.unwrap() >= 10.0);
        // Never more often than once a second.
        for pair in located.windows(2) {
            assert!(pair[1].time_s - pair[0].time_s >= 1.0);
        }
    }

    #[test]
    fn head_gestures_are_checked_in_near_view_only() {
        let frame = |i: usize| -> Frame {
            let k = if i < 30 {
                head_keypoints(0.0, 0.0)
            } else {
                let t = (i - 30) as f64 / FPS;
                head_keypoints(30.0 * (2.0 * PI * 2.0 * t).sin(), 0.0)
            };
            (k, Some(subject(0.0, 1.0, true)), None)
        };
        let near = run(ViewMode::Near, 150, frame);
        assert_eq!(actions(&near), vec![Action::Appeared, Action::ShakingHead], "{:?}", near);
        let far = run(ViewMode::Far, 150, frame);
        assert_eq!(actions(&far), vec![Action::Appeared], "{:?}", far);
    }

    #[test]
    fn waving_is_detected_in_both_views() {
        for view in [ViewMode::Near, ViewMode::Far] {
            let events = run(view, 120, |i| {
                (wave_keypoints(i as f64 / FPS), Some(subject(-10.0, 2.0, true)), None)
            });
            let wave = events.iter().find(|e| e.action == Action::Waving);
            let wave = wave.unwrap_or_else(|| panic!("no wave in {:?}: {:?}", view, events));
            assert_eq!(wave.view, view);
            assert!(wave.facing_camera);
            assert!(wave.bearing_deg.is_some());
        }
    }

    #[test]
    fn a_wave_from_someone_not_looking_is_ignored_in_far_view() {
        let events = run(ViewMode::Far, 120, |i| {
            (wave_keypoints(i as f64 / FPS), Some(subject(0.0, 4.0, false)), None)
        });
        assert!(events.is_empty(), "{:?}", events);
    }

    #[test]
    fn expressions_are_reported_in_near_view_only() {
        let frame = |_: usize| -> Frame {
            (base_keypoints(), Some(subject(0.0, 1.0, true)), Some(smiling()))
        };
        let near = run(ViewMode::Near, 90, frame);
        assert_eq!(actions(&near), vec![Action::Appeared, Action::Happy], "{:?}", near);
        assert_eq!(near[1].view, ViewMode::Near);
        let far = run(ViewMode::Far, 90, frame);
        assert_eq!(actions(&far), vec![Action::Appeared], "{:?}", far);
    }

    #[test]
    fn near_view_reports_happy_then_sad_then_neutral() {
        let happy = ExpressionReading::peak(Expression::Happiness, 0.9);
        let sad = ExpressionReading::peak(Expression::Sadness, 0.9);
        let neutral = ExpressionReading::peak(Expression::Neutral, 0.9);
        let events = run(ViewMode::Near, 240, |i| {
            let r = match i / 60 {
                0 => happy,
                1 => sad,
                2 => neutral,
                _ => happy,
            };
            (base_keypoints(), Some(subject(0.0, 1.0, true)), Some(r))
        });
        assert_eq!(
            actions(&events),
            vec![
                Action::Appeared,
                Action::Happy,
                Action::Sad,
                Action::NeutralFace,
                Action::Happy
            ],
            "{:?}",
            events
        );
    }

    #[test]
    fn near_view_reports_all_seven_emotions_as_their_own_event() {
        let order = [
            (Expression::Happiness, Action::Happy),
            (Expression::Sadness, Action::Sad),
            (Expression::Anger, Action::Angry),
            (Expression::Fear, Action::Afraid),
            (Expression::Surprise, Action::Surprised),
            (Expression::Disgust, Action::Disgusted),
            (Expression::Contempt, Action::Contemptuous),
        ];
        let events = run(ViewMode::Near, 60 * order.len(), |i| {
            let (e, _) = order[i / 60];
            (
                base_keypoints(),
                Some(subject(0.0, 1.0, true)),
                Some(ExpressionReading::peak(e, 0.85)),
            )
        });
        let mut want = vec![Action::Appeared];
        want.extend(order.iter().map(|(_, a)| *a));
        assert_eq!(actions(&events), want, "{:?}", events);
    }

    #[test]
    fn switching_between_views_keeps_the_person() {
        // Same person, view changes from near to far: no "left", no second "appeared".
        let mut analyzer = Analyzer::new(AnalyzerConfig::default());
        let mut all = Vec::new();
        for i in 0..90 {
            let mut o = Observation::bare(i as f64 / FPS, 4.0 / 3.0, GrayFrame::filled(1, 1, 0));
            o.view = if i < 45 { ViewMode::Near } else { ViewMode::Far };
            o.pose = Some(Pose::new(base_keypoints()));
            o.subject = Some(subject(0.0, 2.0, true));
            all.extend(analyzer.process(&o));
        }
        assert_eq!(actions(&all), vec![Action::Appeared, Action::Located], "{:?}", all);
        assert_eq!(all[1].view, ViewMode::Far);
    }

    #[test]
    fn nobody_in_view_gives_no_events_in_either_view() {
        for view in [ViewMode::Near, ViewMode::Far] {
            let events = run(view, 60, |_| ([kpt(0.5, 0.5, 0.0); 17], None, None));
            assert!(events.is_empty());
        }
    }

    #[test]
    fn motion_only_observations_use_the_motion_analyzer() {
        let mut analyzer = Analyzer::new(AnalyzerConfig::default());
        for i in 0..10 {
            let o = Observation::bare(i as f64 / FPS, 4.0 / 3.0, GrayFrame::filled(8, 6, 50));
            assert!(analyzer.process(&o).is_empty());
        }
        assert_eq!(analyzer.motion_state(), Action::Still);
    }
}
