# 🕵️ Blink Deepfake Detector

**Spot deepfake videos by looking where generators often slip: the eyes.** A two-stream depthwise separable CNN reads both eye regions, an Eye Aspect Ratio (EAR) branch tracks blinking, and a Streamlit app and CLI turn it into a per-frame and per-video verdict.

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-dlib-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![tests](https://github.com/DevSurafel/blink-deepfake-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/DevSurafel/blink-deepfake-detector/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

Early face-swap deepfakes were trained mostly on photos of people with their eyes open, so the fakes blinked rarely or unnaturally, and the eye region often carries blending artifacts. This project builds on that idea:

1. Detect the face and its 68 landmarks in each frame with dlib.
2. Crop both eyes and compute blink features from the landmarks.
3. Feed both eye crops plus the EAR features to a lightweight CNN trained on [FaceForensics++](https://github.com/ondyari/FaceForensics).
4. Combine per-frame scores into a video verdict, alongside blink statistics you can inspect.

It started as a research project on eye-blink based deepfake detection and is packaged here as a reproducible training script, a web app and a command-line tool.

## Features

- **Streamlit web app**: upload `.mp4`, `.avi` or `.mov`, get a verdict, a per-frame score chart, a blink analysis tab and a CSV export.
- **Adjustable analysis**: sidebar controls for frames to analyse, frame skipping, fake-score threshold and blink EAR threshold.
- **Blink analysis**: blink count, blinks per minute, mean EAR and EAR curves for each eye.
- **Command-line tool**: analyse one or many videos, human-readable or `--json` output.
- **Training pipeline** for FaceForensics++ with parallel feature extraction, feature caching and configurable manipulation type (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`) and compression (`raw`, `c23`, `c40`).
- **One shared preprocessing path** for training, app and CLI, so the model sees the same inputs at inference time as during training.
- **Unit tests + CI** for the feature math (EAR, eye cropping, blink detection, score aggregation).

## How it works

```mermaid
flowchart LR
    V[Video] --> F[Sample frames<br/>resize 640x480]
    F --> D[dlib face detector<br/>+ 68 landmarks]
    D --> E[Padded eye crops<br/>48x48x3]
    D --> R[EAR features<br/>avg, left, right, ratio]
    E --> L[Left eye stream<br/>depthwise separable CNN]
    E --> Rt[Right eye stream<br/>depthwise separable CNN]
    R --> M[EAR MLP]
    L --> C[Concatenate + Dense]
    Rt --> C
    M --> C
    C --> S[Per-frame fake score]
    S --> A[Aggregate: mean score,<br/>fake-frame ratio, verdict]
    R --> B[Blink detection<br/>blinks per minute]
```

**Eye Aspect Ratio.** For the six landmarks of an eye (p1 to p6):

```
EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)
```

EAR stays roughly constant while the eye is open and drops toward zero during a blink. A blink is counted when EAR stays below a threshold (default `0.21`) for at least 2 consecutive frames.

**Model.** Each eye goes through `Conv2D(16)` followed by two depthwise separable blocks (`DepthwiseConv2D` + pointwise `Conv2D`, 32 then 64 filters, stride 2) and global average pooling. The 4 EAR features go through a small MLP. All three branches are concatenated and passed through `Dense(64) -> Dense(32) -> Dense(1, sigmoid)` with dropout. Training uses Adam, binary cross-entropy, early stopping and learning-rate reduction.

## Tech stack

| Area | Tools |
| --- | --- |
| Deep learning | TensorFlow / Keras |
| Vision | OpenCV, dlib (HOG face detector, 68-point shape predictor) |
| App | Streamlit, pandas |
| Data | FaceForensics++, scikit-learn (stratified split), tqdm |
| Testing | pytest, GitHub Actions |

## Setup

```bash
git clone https://github.com/DevSurafel/blink-deepfake-detector.git
cd blink-deepfake-detector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`dlib` needs CMake and a C++ compiler to build from source. If that is a problem, `pip install dlib-bin` provides prebuilt wheels for many platforms.

### Required files (not stored in the repo)

| File | How to get it |
| --- | --- |
| `shape_predictor_68_face_landmarks.dat` | Download `shape_predictor_68_face_landmarks.dat.bz2` from [dlib.net/files](http://dlib.net/files/) and extract it into the project folder. |
| `best_faceforensics_model.keras` | Train it yourself with `deepfake_detector.py` (see below). |

### Environment variables (optional)

| Variable | Default | Used by |
| --- | --- | --- |
| `MODEL_PATH` | `best_faceforensics_model.keras` | app, CLI |
| `LANDMARKS_PATH` | `shape_predictor_68_face_landmarks.dat` | app, CLI, training |
| `FACEFORENSICS_PATH` | `/Faceforensics/data` | training |

## Usage

### Web app

```bash
streamlit run app.py
```

Open the URL Streamlit prints, upload a video and explore the **Final prediction**, **Per-frame scores**, **Blink analysis** and **Download** tabs. Keep "Use every Nth frame" at 1 for reliable blink counts.

### Command line

```bash
# single video
python predict_cli.py clip.mp4

# several videos, stricter threshold, JSON output
python predict_cli.py a.mp4 b.mp4 --threshold 0.6 --max-frames 200 --json
```

Text output looks like this (values depend on your model and video):

```
clip.mp4
  Prediction:        Real (..% confidence)
  Mean fake score:   ... (threshold 0.5)
  Fake frames:       ..% of 100
  Blinks:            .. in 4.0s (../min, mean EAR ...)
```

Options: `--model`, `--landmarks`, `--max-frames`, `--frame-skip`, `--threshold`, `--json`. The exit code is non-zero if a file is missing or unreadable.

### Training on FaceForensics++

Request access and download the dataset with the official script from the [FaceForensics++ repository](https://github.com/ondyari/FaceForensics). The expected layout is:

```
<data-path>/original_sequences/youtube/c23/videos/*.mp4
<data-path>/manipulated_sequences/Deepfakes/c23/videos/*.mp4
```

Then:

```bash
python deepfake_detector.py --data-path ~/Faceforensics/data \
    --manipulation Deepfakes --compression c23 \
    --max-videos 500 --frames-per-video 30 --frame-skip 8 --epochs 50
```

Extracted features are cached in `faceforensics_processed_data.pkl` (use `--no-cache` to rebuild). The best model is written to `best_faceforensics_model.keras` (`--model-out` to change it). Run `python deepfake_detector.py --help` for all options.

## Project structure

```
.
├── app.py                 # Streamlit web app
├── predict_cli.py         # command-line detector
├── deepfake_detector.py   # data pipeline, model, training, inference (analyze_video)
├── features.py            # NumPy-only EAR, eye cropping, blink and score helpers
├── tests/
│   ├── test_features.py   # unit tests for features.py
│   └── test_model.py      # model/data-split tests (skipped without TensorFlow)
├── requirements.txt
├── requirements-dev.txt
└── .github/workflows/tests.yml
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

With only the dev requirements installed, the model tests skip themselves. Install `requirements.txt` as well to run them.

## Limitations

- Results depend entirely on the model you train. Scores are model estimates, not proof that a video is fake.
- The model is trained on one FaceForensics++ manipulation type at a time and may not generalise to newer generators, which often blink naturally.
- Only the first detected face per frame is analysed. Profile views, glasses, low light and heavy compression reduce landmark quality.
- Blink rate needs several seconds of consecutive frames to mean anything.

## Roadmap

- Sequence model (LSTM or temporal convolution) over EAR and eye embeddings instead of per-frame scoring
- Training on all FaceForensics++ manipulation types with per-type evaluation reports
- Face tracking for multi-person videos
- Docker image for the web app

## What changed in this version

- Fixed a train/serve mismatch: the app passed EAR features in a different order (`left, right, avg, |diff|`) from the one used in training (`avg, left, right, left/right`), and cropped eyes without the training padding or frame resize. All entry points now share one preprocessing path.
- Fixed `predict_cli.py`, which imported a function (`predict_video`) that did not exist.
- dlib models are loaded lazily with a clear error if the landmark file is missing, instead of crashing at import.
- Added blink detection and blink-rate statistics, adjustable thresholds in the app, multi-video and JSON support in the CLI, command-line options for training, unit tests and CI.

## Acknowledgements

- Eye Aspect Ratio: T. Soukupová and J. Čech, *Real-Time Eye Blink Detection using Facial Landmarks*, CVWW 2016.
- Blink-based deepfake cue: Y. Li, M.-C. Chang and S. Lyu, *In Ictu Oculi: Exposing AI Generated Fake Face Videos by Detecting Eye Blinking*, 2018.
- Dataset: A. Rössler et al., [FaceForensics++](https://github.com/ondyari/FaceForensics), ICCV 2019. Use of the data is subject to its terms of use.
- Facial landmarks: [dlib](http://dlib.net/) by Davis King. The 68-point model was trained on the iBUG 300-W dataset, whose licence excludes commercial use.
- Depthwise separable convolutions: A. G. Howard et al., *MobileNets*, 2017.

## License

[MIT](LICENSE) © Surafel Diriba. Datasets and pretrained third-party models keep their own licences.

## Author

**Surafel Diriba**
[GitHub](https://github.com/DevSurafel) · [Portfolio](https://devsurafel.github.io/?utm_source=blink-deepfake-detector)
