import numpy as np
import pytest

from features import (EAR_FEATURE_NAMES, aggregate_predictions, blink_stats, crop_eyes,
                      detect_blinks, ear_features, eye_aspect_ratio, eye_bbox)


def make_eye(width=30.0, height=10.0, x0=0.0, y0=0.0):
    """6 landmarks p1..p6 of an eye with the given open height."""
    h = height / 2
    return np.array([
        [x0, y0],                  # p1 outer corner
        [x0 + width / 3, y0 - h],  # p2 upper
        [x0 + 2 * width / 3, y0 - h],  # p3 upper
        [x0 + width, y0],          # p4 inner corner
        [x0 + 2 * width / 3, y0 + h],  # p5 lower
        [x0 + width / 3, y0 + h],  # p6 lower
    ])


def make_landmarks(left_h=10.0, right_h=10.0):
    lm = np.zeros((68, 2))
    lm[36:42] = make_eye(height=left_h, x0=100, y0=100)
    lm[42:48] = make_eye(height=right_h, x0=160, y0=100)
    return lm


def test_ear_open_eye():
    # (|p2-p6| + |p3-p5|) / (2|p1-p4|) = (10 + 10) / 60
    assert eye_aspect_ratio(make_eye(30, 10)) == pytest.approx(1 / 3)


def test_ear_closed_eye_is_zero():
    assert eye_aspect_ratio(make_eye(30, 0)) == pytest.approx(0.0)


def test_ear_degenerate_width_returns_zero():
    assert eye_aspect_ratio(np.zeros((6, 2))) == 0.0


def test_ear_is_scale_and_translation_invariant():
    eye = make_eye(30, 9)
    assert eye_aspect_ratio(eye * 3 + 50) == pytest.approx(eye_aspect_ratio(eye))


def test_ear_rejects_bad_shape():
    with pytest.raises(ValueError):
        eye_aspect_ratio(np.zeros((5, 2)))


def test_ear_features_order_matches_training():
    feats = ear_features(make_landmarks(left_h=12, right_h=6))
    left, right = 12 / 30, 6 / 30
    assert EAR_FEATURE_NAMES == ("avg_ear", "left_ear", "right_ear", "ear_ratio")
    np.testing.assert_allclose(feats, [(left + right) / 2, left, right, left / right], rtol=1e-6)
    assert feats.dtype == np.float32


def test_ear_features_ratio_when_right_eye_closed():
    feats = ear_features(make_landmarks(left_h=10, right_h=0))
    assert feats[3] == 1.0


def test_eye_bbox_clips_to_frame():
    pts = np.array([[1, 1], [5, 0], [8, 0], [12, 1], [8, 3], [5, 3]])
    assert eye_bbox(pts, (100, 100, 3), padding=5) == (0, 0, 17, 8)
    assert eye_bbox(pts + 200, (100, 100, 3)) is None


def test_crop_eyes_shapes():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    left, right = crop_eyes(frame, make_landmarks(), padding=5)
    assert left.shape == (20, 40, 3)
    assert right.shape == (20, 40, 3)


def test_crop_eyes_outside_frame():
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    assert crop_eyes(frame, make_landmarks()) == (None, None)


def test_detect_blinks():
    series = [0.3, 0.3, 0.1, 0.1, 0.3, 0.15, 0.3, 0.1, 0.1, 0.1]
    # single-frame dip at index 5 is ignored; trailing run is counted
    assert detect_blinks(series, threshold=0.2, min_frames=2) == [(2, 3), (7, 9)]
    assert detect_blinks(series, threshold=0.2, min_frames=1) == [(2, 3), (5, 5), (7, 9)]
    assert detect_blinks([], 0.2) == []
    with pytest.raises(ValueError):
        detect_blinks(series, min_frames=0)


def test_blink_stats_rate():
    # 3 blinks in 300 frames at 30 fps = 10 s -> 18 blinks/min
    series = np.full(300, 0.3)
    for start in (50, 150, 250):
        series[start:start + 3] = 0.1
    stats = blink_stats(series, fps=30)
    assert stats["blinks"] == 3
    assert stats["duration_s"] == 10.0
    assert stats["blinks_per_minute"] == pytest.approx(18.0)


def test_blink_stats_empty_and_zero_fps():
    assert blink_stats([], fps=30)["blinks"] == 0
    assert blink_stats([0.3, 0.1, 0.1], fps=0)["blinks_per_minute"] == 0.0


def test_aggregate_predictions():
    r = aggregate_predictions(np.array([[0.9], [0.8], [0.2], [0.7]]))
    assert r["verdict"] == "Fake"
    assert r["mean_score"] == pytest.approx(0.65)
    assert r["fake_frame_ratio"] == pytest.approx(0.75)
    assert r["confidence"] == pytest.approx(0.65)
    real = aggregate_predictions([0.1, 0.2], threshold=0.5)
    assert real["verdict"] == "Real" and real["confidence"] == pytest.approx(0.85)
    assert aggregate_predictions([0.65], threshold=0.7)["verdict"] == "Real"


def test_aggregate_predictions_validation():
    with pytest.raises(ValueError):
        aggregate_predictions([])
    with pytest.raises(ValueError):
        aggregate_predictions([0.5], threshold=1.5)
