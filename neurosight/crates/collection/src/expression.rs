//! Face expression (neutral + seven emotions) with the FER+ emotion model through ONNX Runtime.
//!
//! Model: "Emotion FER+" (emotion-ferplus-8.onnx) from the ONNX Model Zoo. See `models/README.md`.
//!   input : [1, 1, 64, 64] float32, a grayscale face, values 0-255
//!   output: [1, 8] scores for: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt
//!
//! The eight raw scores are turned into probabilities (softmax) and handed on as they are, one
//! score per expression, in the model's own order. Nothing is merged any more: happiness,
//! sadness, anger, fear, surprise, disgust and contempt each get their own score and, further
//! on, their own vibration signal.
//!
//! The model is optional. Without it everything else in near mode still works.

use std::fmt;
use std::path::Path;

use neurosight_common::{ExpressionReading, GrayFrame, EXPRESSION_COUNT};
use ort::session::Session;
use ort::value::Tensor;

/// Side of the square face picture the model expects.
pub const FACE_INPUT_SIZE: usize = 64;
/// Number of emotion scores the model returns (must equal the number of expressions).
const CLASSES: usize = EXPRESSION_COUNT;

#[derive(Debug)]
pub struct ExpressionError(pub String);

impl fmt::Display for ExpressionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "expression model error: {}", self.0)
    }
}

impl std::error::Error for ExpressionError {}

fn err<E: fmt::Display>(e: E) -> ExpressionError {
    ExpressionError(e.to_string())
}

pub struct ExpressionEstimator {
    session: Session,
}

impl ExpressionEstimator {
    /// Load the FER+ ONNX model and check it with a blank test face.
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self, ExpressionError> {
        let mut session = Session::builder()
            .map_err(err)?
            .commit_from_file(model_path.as_ref())
            .map_err(err)?;
        let blank = GrayFrame::filled(FACE_INPUT_SIZE, FACE_INPUT_SIZE, 128);
        run_logits(&mut session, &blank)?;
        Ok(Self { session })
    }

    /// Read the expression of one face (a `FACE_INPUT_SIZE` square grayscale picture).
    pub fn estimate(&mut self, face: &GrayFrame) -> Result<ExpressionReading, ExpressionError> {
        let logits = run_logits(&mut self.session, face)?;
        reading_from_logits(&logits)
            .ok_or_else(|| ExpressionError(format!("model output too short: {} numbers", logits.len())))
    }
}

fn run_logits(session: &mut Session, face: &GrayFrame) -> Result<Vec<f32>, ExpressionError> {
    if face.width != FACE_INPUT_SIZE || face.height != FACE_INPUT_SIZE {
        return Err(ExpressionError(format!(
            "face is {}x{} but the model needs {}x{}",
            face.width, face.height, FACE_INPUT_SIZE, FACE_INPUT_SIZE
        )));
    }
    let data: Vec<f32> = face.data.iter().map(|&v| v as f32).collect();
    let shape = [1usize, 1, FACE_INPUT_SIZE, FACE_INPUT_SIZE];
    let tensor = Tensor::from_array((shape, data)).map_err(err)?;
    let outputs = session.run(ort::inputs![tensor]).map_err(err)?;
    let (_shape, out) = outputs[0].try_extract_tensor::<f32>().map_err(err)?;
    let out = out.to_vec();
    if out.len() < CLASSES {
        return Err(ExpressionError(format!(
            "the model returned {} numbers, expected {} emotion scores (is this the FER+ model?)",
            out.len(),
            CLASSES
        )));
    }
    Ok(out)
}

/// Turn the model's eight raw scores into one probability per expression.
/// FER+ output order: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt.
/// This is the same order as `Expression::ALL`, so the scores can be copied straight across.
pub fn reading_from_logits(logits: &[f32]) -> Option<ExpressionReading> {
    if logits.len() < CLASSES {
        return None;
    }
    let max = logits[..CLASSES]
        .iter()
        .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exps: Vec<f32> = logits[..CLASSES].iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut scores = [0.0f32; CLASSES];
    for (s, e) in scores.iter_mut().zip(exps.iter()) {
        *s = e / sum;
    }
    Some(ExpressionReading { scores })
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurosight_common::Expression;

    fn one_hot(idx: usize) -> [f32; 8] {
        let mut logits = [0.0f32; 8];
        logits[idx] = 6.0;
        logits
    }

    #[test]
    fn every_class_lands_on_its_own_expression() {
        // FER+ order: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt.
        let expected = [
            Expression::Neutral,
            Expression::Happiness,
            Expression::Surprise,
            Expression::Sadness,
            Expression::Anger,
            Expression::Disgust,
            Expression::Fear,
            Expression::Contempt,
        ];
        for (idx, e) in expected.iter().enumerate() {
            let r = reading_from_logits(&one_hot(idx)).unwrap();
            assert!(r.get(*e) > 0.9, "class {} should be {:?}", idx, e);
            for other in Expression::ALL {
                if other != *e {
                    assert!(r.get(other) < 0.05, "class {} leaked into {:?}", idx, other);
                }
            }
        }
    }

    #[test]
    fn the_scores_are_probabilities() {
        let r = reading_from_logits(&[0.3, -1.2, 2.0, 0.0, 0.7, -0.4, 1.1, 0.2]).unwrap();
        let sum: f32 = r.scores.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(r.scores.iter().all(|&p| (0.0..=1.0).contains(&p)));
    }

    #[test]
    fn too_few_scores_give_nothing() {
        assert!(reading_from_logits(&[1.0, 2.0, 3.0]).is_none());
    }
}
