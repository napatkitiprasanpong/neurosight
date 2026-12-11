# Models

NeuroSight's pose mode uses **MoveNet SinglePose Lightning** (Google, Apache-2.0 licence)
in ONNX format. The file is not included. Put it here as:

```
models/movenet_lightning.onnx
```

## Get the model (one time, needs Python)

TensorFlow Hub models have been moving to Kaggle Models. If a link below fails, search
for "MoveNet SinglePose Lightning" on https://www.kaggle.com/models/google/movenet and
download the TensorFlow 2 (saved model) version.

```
pip install tensorflow tf2onnx
curl -L -o movenet.tar.gz "https://tfhub.dev/google/movenet/singlepose/lightning/4?tf-hub-format=compressed"
mkdir movenet && tar -xzf movenet.tar.gz -C movenet
python -m tf2onnx.convert --saved-model movenet --output movenet_lightning.onnx
```

Then move `movenet_lightning.onnx` into this folder. If the conversion complains about the
opset, add `--opset 13`.

## What the program expects

- Input: `[1, 192, 192, 3]` RGB, values 0-255 (int32; float32 is also tried automatically)
- Output: `[1, 1, 17, 3]` = 17 keypoints, each `[y, x, confidence]` between 0 and 1

To use MoveNet Thunder (256x256, slower, more accurate) the input size constant in
`crates/perception` and the app must be changed to 256.

## Face expression model (optional, for neutral + 7 emotions)

Near view can read the face expression with **FER+** (Emotion FER+, ONNX Model Zoo, MIT licence).
Without this file everything else still works; the program prints that expressions are off.

Download `emotion-ferplus-8.onnx` from the ONNX Model Zoo (folder `validated/vision/body_analysis/emotion_ferplus/model`
in https://github.com/onnx/models; the repository has moved before, so search for "emotion-ferplus-8.onnx" if the link is gone)
and save it as:

```
models/emotion_ferplus.onnx
```

(`emotion-ferplus-8.onnx` as downloaded is found too.) Or pass `--expression-model PATH`.

- Input: `[1, 1, 64, 64]` float32, a grayscale face crop, values 0-255.
- Output: `[1, 8]` scores for neutral, happiness, surprise, sadness, anger, disgust, fear, contempt.
- NeuroSight reports all eight classes separately: **neutral, happiness, surprise, sadness, anger,
  disgust, fear, contempt**. Each emotion has its own vibration signal (see `docs/FPGA_SPEC.md` and
  `crates/response/src/encoder.rs`). Nothing is merged or ignored any more.
- FER+ is weakest on contempt, disgust and fear (they are rare in its training data and look
  alike on a 64 x 64 face). If one of them fires too easily or never fires, tune `enter_score`
  in `FaceConfig` (`crates/analysis/src/face.rs`, default 0.40).

The pose model search skips files with "emotion", "ferplus" or "expression" in the name, so both
models can sit in the same folder.
