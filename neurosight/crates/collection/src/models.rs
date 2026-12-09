//! Finding the ONNX model files on disk.

use std::path::{Path, PathBuf};

/// Print a path in full when possible (for messages).
pub fn show(path: &Path) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

/// The project folder (two levels above this crate), so models are found even when the
/// program is started from another folder.
pub fn project_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn model_dirs() -> [PathBuf; 2] {
    [PathBuf::from("models"), project_dir().join("models")]
}

fn is_expression_model(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_lowercase();
    name.contains("emotion") || name.contains("ferplus") || name.contains("expression")
}

fn explicit(given: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(given);
    if path.exists() {
        return Ok(path);
    }
    let in_project = project_dir().join(given);
    if in_project.exists() {
        return Ok(in_project);
    }
    Err(format!("the file '{}' does not exist", given))
}

/// Find the MoveNet pose model. Without an explicit path, look in `models/` (current folder and
/// project folder) for the usual names, then for any `.onnx` file that is not the expression model.
pub fn find_pose_model(arg: &Option<String>) -> Result<PathBuf, String> {
    if let Some(given) = arg {
        return explicit(given);
    }
    let dirs = model_dirs();
    let names = ["movenet_lightning.onnx", "model.onnx", "movenet.onnx"];
    for dir in &dirs {
        for name in names {
            let candidate = dir.join(name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }
    for dir in &dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("onnx")
                    && !is_expression_model(&path)
                {
                    return Ok(path);
                }
            }
        }
    }
    Err(format!(
        "no pose model (.onnx file) found. Looked in: {} and {}",
        show(&dirs[0]),
        show(&dirs[1])
    ))
}

/// Find the FER+ expression model (`emotion_ferplus.onnx`, or the zoo name `emotion-ferplus-8.onnx`).
pub fn find_expression_model(arg: &Option<String>) -> Result<PathBuf, String> {
    if let Some(given) = arg {
        return explicit(given);
    }
    let dirs = model_dirs();
    let names = [
        "emotion_ferplus.onnx",
        "emotion-ferplus-8.onnx",
        "emotion-ferplus.onnx",
        "ferplus.onnx",
    ];
    for dir in &dirs {
        for name in names {
            let candidate = dir.join(name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "no expression model found (looked for emotion_ferplus.onnx in {} and {})",
        show(&dirs[0]),
        show(&dirs[1])
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expression_model_names_are_recognised() {
        assert!(is_expression_model(Path::new("models/emotion-ferplus-8.onnx")));
        assert!(is_expression_model(Path::new("models/Emotion_FERPlus.onnx")));
        assert!(!is_expression_model(Path::new("models/movenet_lightning.onnx")));
        assert!(!is_expression_model(Path::new("models/model.onnx")));
    }

    #[test]
    fn a_missing_explicit_model_is_reported() {
        let err = find_pose_model(&Some("definitely/not/here.onnx".to_string())).unwrap_err();
        assert!(err.contains("does not exist"));
        let err = find_expression_model(&Some("definitely/not/here.onnx".to_string())).unwrap_err();
        assert!(err.contains("does not exist"));
    }
}
