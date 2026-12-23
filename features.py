"""Pure feature-engineering helpers shared by training, the CLI and the web app.

Everything here depends only on NumPy (OpenCV is imported lazily inside the
one function that resizes images), so the logic can be unit tested without
TensorFlow, dlib or a GPU.

The 68-point dlib landmark layout is assumed: points 36-41 are the left eye
and points 42-47 are the right eye, each ordered p1..p6 as in
Soukupova & Cech, "Real-Time Eye Blink Detection using Facial Landmarks" (2016).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

LEFT_EYE = slice(36, 42)
RIGHT_EYE = slice(42, 48)

# Order of the 4 EAR features fed to the model. This MUST match the order used
# when the model was trained (see OptimizedDataProcessor in deepfake_detector.py).
EAR_FEATURE_NAMES = ("avg_ear", "left_ear", "right_ear", "ear_ratio")

DEFAULT_BLINK_THRESHOLD = 0.21
DEFAULT_MIN_BLINK_FRAMES = 2


def eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """Return the Eye Aspect Ratio for 6 eye landmarks.

    EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)

    Returns 0.0 when the horizontal eye width is zero (degenerate landmarks)
    instead of raising or returning inf/nan.
    """
    pts = np.asarray(eye_points, dtype=np.float64)
    if pts.shape != (6, 2):
        raise ValueError(f"expected 6 (x, y) eye points, got shape {pts.shape}")
    a = np.linalg.norm(pts[1] - pts[5])
    b = np.linalg.norm(pts[2] - pts[4])
    c = np.linalg.norm(pts[0] - pts[3])
    if c <= 0:
        return 0.0
    return float((a + b) / (2.0 * c))


def ear_features(landmarks: np.ndarray) -> np.ndarray:
    """Build the 4-value EAR feature vector [avg, left, right, left/right]."""
    lm = np.asarray(landmarks)
    if lm.ndim != 2 or lm.shape[0] < 48 or lm.shape[1] != 2:
        raise ValueError(f"expected at least 48 (x, y) landmarks, got shape {lm.shape}")
    left = eye_aspect_ratio(lm[LEFT_EYE])
    right = eye_aspect_ratio(lm[RIGHT_EYE])
    ratio = left / right if right > 0 else 1.0
    avg = (left + right) / 2.0
    return np.array([avg, left, right, ratio], dtype=np.float32)


def eye_bbox(
    eye_points: np.ndarray, frame_shape: Sequence[int], padding: int = 5
) -> Optional[Tuple[int, int, int, int]]:
    """Return a padded (x1, y1, x2, y2) box around the eye, clipped to the frame.

    Returns None if the clipped box is empty.
    """
    pts = np.asarray(eye_points)
    h, w = int(frame_shape[0]), int(frame_shape[1])
    x1 = max(0, int(np.min(pts[:, 0])) - padding)
    y1 = max(0, int(np.min(pts[:, 1])) - padding)
    x2 = min(w, int(np.max(pts[:, 0])) + padding)
    y2 = min(h, int(np.max(pts[:, 1])) + padding)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop_eyes(
    frame: np.ndarray, landmarks: np.ndarray, padding: int = 5
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Crop the left and right eye regions. Returns (None, None) on failure."""
    lm = np.asarray(landmarks)
    left_box = eye_bbox(lm[LEFT_EYE], frame.shape, padding)
    right_box = eye_bbox(lm[RIGHT_EYE], frame.shape, padding)
    if left_box is None or right_box is None:
        return None, None
    lx1, ly1, lx2, ly2 = left_box
    rx1, ry1, rx2, ry2 = right_box
    return frame[ly1:ly2, lx1:lx2], frame[ry1:ry2, rx1:rx2]


def prepare_eye(eye_img: np.ndarray, target_size: Tuple[int, int] = (48, 48)) -> np.ndarray:
    """Resize an eye crop to the model input size and scale it to [0, 1]."""
    import cv2  # lazy: keeps the rest of this module NumPy-only

    return cv2.resize(eye_img, target_size).astype("float32") / 255.0


def detect_blinks(
    ear_series: Sequence[float],
    threshold: float = DEFAULT_BLINK_THRESHOLD,
    min_frames: int = DEFAULT_MIN_BLINK_FRAMES,
) -> List[Tuple[int, int]]:
    """Find blinks in a per-frame EAR series.

    A blink is a run of at least ``min_frames`` consecutive values below
    ``threshold``. Returns a list of (start_index, end_index) pairs, inclusive.
    """
    if min_frames < 1:
        raise ValueError("min_frames must be >= 1")
    blinks: List[Tuple[int, int]] = []
    start = None
    values = list(ear_series)
    for i, ear in enumerate(values):
        if ear < threshold:
            if start is None:
                start = i
        elif start is not None:
            if i - start >= min_frames:
                blinks.append((start, i - 1))
            start = None
    if start is not None and len(values) - start >= min_frames:
        blinks.append((start, len(values) - 1))
    return blinks


def blink_stats(
    ear_series: Sequence[float],
    fps: float,
    threshold: float = DEFAULT_BLINK_THRESHOLD,
    min_frames: int = DEFAULT_MIN_BLINK_FRAMES,
) -> dict:
    """Summarise blinking behaviour for a sequence of consecutive frames.

    ``fps`` is the effective rate of the series (video fps / frame_skip).
    Adults typically blink roughly 15-20 times per minute at rest; a very low
    rate over a long clip was one of the early cues used against deepfakes.
    This is a heuristic signal, not a verdict on its own.
    """
    values = np.asarray(list(ear_series), dtype=np.float64)
    n = int(values.size)
    blinks = detect_blinks(values, threshold, min_frames)
    duration_s = n / fps if fps and fps > 0 else 0.0
    rate = len(blinks) / (duration_s / 60.0) if duration_s > 0 else 0.0
    return {
        "frames": n,
        "duration_s": round(duration_s, 2),
        "blinks": len(blinks),
        "blinks_per_minute": round(rate, 2),
        "mean_ear": round(float(values.mean()), 4) if n else 0.0,
        "min_ear": round(float(values.min()), 4) if n else 0.0,
    }


def aggregate_predictions(scores: Sequence[float], threshold: float = 0.5) -> dict:
    """Combine per-frame fake probabilities into a video-level verdict."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.size == 0:
        raise ValueError("no frame scores to aggregate")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    mean = float(s.mean())
    fake = mean > threshold
    return {
        "verdict": "Fake" if fake else "Real",
        "mean_score": mean,
        "median_score": float(np.median(s)),
        "fake_frame_ratio": float(np.mean(s > threshold)),
        "frames": int(s.size),
        "confidence": mean if fake else 1.0 - mean,
        "threshold": threshold,
    }
