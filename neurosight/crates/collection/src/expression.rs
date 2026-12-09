//! Face expression (smile / frown / neutral) with the FER+ emotion model through ONNX Runtime.
//!
//! Model: "Emotion FER+" (emotion-ferplus-8.onnx) from the ONNX Model Zoo. See `models/README.md`.
//!   input : [1, 1, 64, 64] float32, a grayscale face, values 0-255
//!   output: [1, 8] scores for: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt
//!
//! The eight scores are turned into probabilities and then into the three readings NeuroSight
//! uses: smile = happiness, frown = sadness + anger + disgust, neutral = neutral. Surprise, fear
//! and contempt are left out, so the three numbers can add up to less than 1.
//!
//! The model is optional. Without it everything else in near mode still works.

use std::fmt;
use std::path::Path;

use neurosight_common::{ExpressionReading, GrayFrame};
use ort::session::Session;
use ort::value::Tensor;

/// Side of the square face picture the model expects.
pub const FACE_INPUT_SIZE: usize = 64;
/// Number of emotion scores the model returns.
const CLASSES: usize = 8;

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

/// Turn the model's eight raw scores into smile / frown / neutral.
pub fn reading_from_logits(logits: &[f32]) -> Option<ExpressionReading> {
    if logits.len() < CLASSES {
        return None;
    }
    let max = logits[..CLASSES]
        .iter()
        .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exps: Vec<f32> = logits[..CLASSES].iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let p: Vec<f32> = exps.iter().map(|e| e / sum).collect();
    // Order: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt
    Some(ExpressionReading {
        neutral: p[0],
        smile: p[1],
        frown: p[3] + p[4] + p[5],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn happiness_is_a_smile() {
        let r = reading_from_logits(&[0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(r.smile > 0.9);
        assert!(r.frown < 0.05 && r.neutral < 0.05);
    }

    #[test]
    fn sadness_anger_and_disgust_all_count_as_a_frown() {
        for idx in [3usize, 4, 5] {
            let mut logits = [0.0f32; 8];
            logits[idx] = 6.0;
            let r = reading_from_logits(&logits).unwrap();
            assert!(r.frown > 0.9, "class {}", idx);
        }
    }

    #[test]
    fn neutral_is_neutral_and_the_rest_is_left_out() {
        let r = reading_from_logits(&[6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(r.neutral > 0.9);
        // Surprise alone gives none of the three a high score.
        let r = reading_from_logits(&[0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(r.smile < 0.1 && r.frown < 0.1 && r.neutral < 0.1);
    }

    #[test]
    fn too_few_scores_give_nothing() {
        assert!(reading_from_logits(&[1.0, 2.0, 3.0]).is_none());
    }
}
