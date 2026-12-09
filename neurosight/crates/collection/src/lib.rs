//! Part 1, Collection: everything that looks at the world and measures it.
//!
//! ```text
//! camera frame --> body pose (MoveNet) --> who is there, where, how far, looking at me?
//!                                           |
//!                       near / far switch --+--> near: also read the face expression (FER+)
//!                                           |
//!                                           +--> Observation  (the only thing Analysis reads)
//! ```
//!
//! * [`camera`]     - webcam frames.
//! * [`pose_model`] - body keypoints with MoveNet.
//! * [`expression`] - smile / frown / neutral from a face crop (near mode only, optional model).
//! * [`view`]       - angle, distance, "looking at me", and the near / far switch.
//! * [`models`]     - finding the `.onnx` files.
//!
//! Collection decides nothing about gestures. It only measures. Deciding what the measurements
//! mean (nodding, waving, smiling ...) is the job of Part 2, Analysis.

pub mod camera;
pub mod expression;
pub mod models;
pub mod pose_model;
pub mod view;

pub use camera::{CaptureError, Captured, WebcamSource};
pub use expression::{ExpressionEstimator, FACE_INPUT_SIZE};
pub use pose_model::{PoseEstimator, LIGHTNING_INPUT_SIZE};
pub use view::{ModeSwitcher, ViewConfig};

use neurosight_common::{Observation, ViewMode};

/// Owns the models and the near / far switch, and turns each camera frame into an `Observation`.
pub struct Collector {
    pose: Option<PoseEstimator>,
    expression: Option<ExpressionEstimator>,
    expression_problem: Option<String>,
    switcher: ModeSwitcher,
    cfg: ViewConfig,
}

impl Collector {
    pub fn new(cfg: ViewConfig) -> Self {
        Self {
            pose: None,
            expression: None,
            expression_problem: None,
            switcher: ModeSwitcher::new(cfg.clone()),
            cfg,
        }
    }

    /// Load the pose model if that has not happened yet. On success returns a description
    /// (file and input format); on failure the reason.
    pub fn load_pose(&mut self, model_arg: &Option<String>) -> Result<String, String> {
        if let Some(p) = &self.pose {
            return Ok(format!("already loaded (input {})", p.input_description()));
        }
        let path = models::find_pose_model(model_arg)?;
        let estimator = PoseEstimator::load(&path, LIGHTNING_INPUT_SIZE).map_err(|e| {
            format!("the model {} could not be loaded: {}", models::show(&path), e)
        })?;
        let description = format!(
            "{} (input {})",
            models::show(&path),
            estimator.input_description()
        );
        self.pose = Some(estimator);
        Ok(description)
    }

    /// Load the face-expression model if that has not happened yet. Optional: without it, near
    /// mode still checks head gestures, just not smile / frown / neutral.
    pub fn load_expression(&mut self, model_arg: &Option<String>) -> Result<String, String> {
        if self.expression.is_some() {
            return Ok("already loaded".to_string());
        }
        let path = models::find_expression_model(model_arg)?;
        let estimator = ExpressionEstimator::load(&path).map_err(|e| {
            format!("the model {} could not be loaded: {}", models::show(&path), e)
        })?;
        self.expression = Some(estimator);
        self.expression_problem = None;
        Ok(models::show(&path))
    }

    pub fn has_pose(&self) -> bool {
        self.pose.is_some()
    }

    pub fn has_expression(&self) -> bool {
        self.expression.is_some()
    }

    /// The current mode.
    pub fn view(&self) -> ViewMode {
        self.switcher.view()
    }

    /// Lock the mode to Near or Far, or `None` to choose automatically.
    pub fn force_view(&mut self, mode: Option<ViewMode>) {
        self.switcher.force(mode);
    }

    pub fn forced_view(&self) -> Option<ViewMode> {
        self.switcher.forced()
    }

    /// Forget the mode state (after the camera was off or the analysis mode changed).
    pub fn reset(&mut self) {
        self.switcher.reset();
    }

    /// If the expression model failed while running (and was switched off), the reason, once.
    pub fn take_expression_problem(&mut self) -> Option<String> {
        self.expression_problem.take()
    }

    /// Measure one camera frame.
    ///
    /// With `use_pose` false (motion-only mode), or without a pose model, the observation only
    /// carries the small grayscale picture. Otherwise it carries the pose and the person's place
    /// and, in near mode with the expression model loaded, the face expression.
    /// An error means the pose model failed on this frame.
    pub fn collect(&mut self, cap: &Captured, t: f64, use_pose: bool) -> Result<Observation, String> {
        let mut obs = Observation::bare(t, cap.aspect, cap.gray.clone());
        obs.view = self.switcher.view();
        if !use_pose {
            return Ok(obs);
        }
        let estimator = match self.pose.as_mut() {
            Some(e) => e,
            None => return Ok(obs),
        };
        let pose = estimator.estimate(&cap.rgb).map_err(|e| e.to_string())?;

        let subject = view::subject_from_pose(&pose, &self.cfg);
        let mode = self.switcher.update(subject.as_ref(), t);

        // Near mode only: read the face expression of a person who is looking at us.
        let mut expression = None;
        let mut failed: Option<String> = None;
        if mode == ViewMode::Near && subject.map_or(false, |s| s.facing) {
            if let Some(est) = self.expression.as_mut() {
                if let Some(face) =
                    view::crop_face_gray(&cap.preview, &pose, FACE_INPUT_SIZE, self.cfg.min_score)
                {
                    match est.estimate(&face) {
                        Ok(r) => expression = Some(r),
                        Err(e) => failed = Some(e.to_string()),
                    }
                }
            }
        }
        if let Some(why) = failed {
            self.expression = None;
            self.expression_problem = Some(format!(
                "{}. Face expressions are switched off; everything else keeps working.",
                why
            ));
        }

        obs.view = mode;
        obs.pose = Some(pose);
        obs.subject = subject;
        obs.expression = expression;
        Ok(obs)
    }
}
