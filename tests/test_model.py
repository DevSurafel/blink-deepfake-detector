"""Model-level checks. Skipped automatically when TensorFlow is not installed."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
pytest.importorskip("cv2")
pytest.importorskip("sklearn")
pytest.importorskip("tqdm")

import deepfake_detector as dd  # noqa: E402


def test_model_inputs_and_output():
    model = dd.create_efficient_model()
    assert [tuple(i.shape[1:]) for i in model.inputs] == [(48, 48, 3), (48, 48, 3), (4,)]
    out = model.predict([np.zeros((2, 48, 48, 3)), np.zeros((2, 48, 48, 3)), np.zeros((2, 4))],
                        verbose=0)
    assert out.shape == (2, 1)
    assert np.all((out >= 0) & (out <= 1))


def test_prepare_data_split_is_stratified_and_scaled():
    n = 20
    left = np.full((n, 48, 48, 3), 255, dtype=np.uint8)
    y = np.array([0, 1] * (n // 2))
    train, val = dd.prepare_data_split(left, left.copy(), np.ones((n, 4)), y, 0.2)
    assert len(train[0]) == 16 and len(val[0]) == 4
    assert train[0].max() == 1.0
    assert val[3].sum() == 2


def test_parse_args_defaults():
    args = dd.parse_args(["--data-path", "/data", "--epochs", "3"])
    assert args.data_path == "/data" and args.epochs == 3 and args.compression == "c23"


def test_missing_landmarks_file_raises(tmp_path):
    pytest.importorskip("dlib")
    with pytest.raises(FileNotFoundError):
        dd.get_dlib_models(str(tmp_path / "missing.dat"))
