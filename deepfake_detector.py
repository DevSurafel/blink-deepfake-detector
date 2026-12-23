"""Eye-blink based deepfake detector: data pipeline, model, training and inference.

Train:
    python deepfake_detector.py --data-path /path/to/FaceForensics/data

The trained model is saved to best_faceforensics_model.keras by default and
is used by app.py (Streamlit UI) and predict_cli.py (command line).
"""

import argparse
import gc
import multiprocessing as mp
import os
import pickle
import random
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (BatchNormalization, Conv2D, Dense, DepthwiseConv2D,
                                     Dropout, GlobalAveragePooling2D, Input, concatenate)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tqdm import tqdm

from features import aggregate_predictions, blink_stats, crop_eyes, ear_features, eye_aspect_ratio

DEFAULT_MODEL_PATH = "best_faceforensics_model.keras"
DEFAULT_LANDMARKS_PATH = os.environ.get(
    "LANDMARKS_PATH", "shape_predictor_68_face_landmarks.dat"
)
FRAME_SIZE = (640, 480)  # frames are resized to this before face detection

# Configure GPU memory growth if a GPU is present
for _gpu in tf.config.experimental.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError as e:
        print(e)

# dlib models are loaded lazily (once per process) so this module can be
# imported without the 100 MB landmark file present.
_DLIB_CACHE = {}


def get_dlib_models(landmarks_path=DEFAULT_LANDMARKS_PATH):
    """Return (face_detector, landmark_predictor), loading them on first use."""
    if landmarks_path not in _DLIB_CACHE:
        import dlib

        if not os.path.exists(landmarks_path):
            raise FileNotFoundError(
                f"Landmark model not found: {landmarks_path}. Download "
                "shape_predictor_68_face_landmarks.dat (see README)."
            )
        _DLIB_CACHE[landmarks_path] = (
            dlib.get_frontal_face_detector(),
            dlib.shape_predictor(landmarks_path),
        )
    return _DLIB_CACHE[landmarks_path]


class OptimizedDataProcessor:
    """Turns video frames into (left eye, right eye, EAR features) samples.

    The same processor is used for training and inference so that the model
    always sees identically prepared inputs.
    """

    def __init__(self, target_size=(48, 48), landmarks_path=DEFAULT_LANDMARKS_PATH,
                 padding=5):
        self.target_size = target_size
        self.landmarks_path = landmarks_path
        self.padding = padding

    def extract_eyes(self, frame, landmarks):
        """Crop both eye regions (with padding). Returns (None, None) on failure."""
        return crop_eyes(frame, landmarks, self.padding)

    def calculate_ear(self, eye_points):
        """Eye Aspect Ratio of 6 eye landmarks (0 for degenerate input)."""
        return eye_aspect_ratio(eye_points)

    def process_frame(self, frame):
        """Process one BGR frame. Returns (left_img, right_img, ear_vec) or None.

        Only the first detected face is used.
        """
        detector, predictor = get_dlib_models(self.landmarks_path)
        frame = cv2.resize(frame, FRAME_SIZE)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for face in detector(gray):
            shape = predictor(gray, face)
            landmarks = np.array([[p.x, p.y] for p in shape.parts()])
            left_img, right_img = self.extract_eyes(frame, landmarks)
            if left_img is None or right_img is None:
                continue
            left_img = cv2.resize(left_img, self.target_size)
            right_img = cv2.resize(right_img, self.target_size)
            # Feature order: [avg_ear, left_ear, right_ear, left/right ratio]
            return left_img, right_img, ear_features(landmarks)
        return None

    def process_single_video(self, video_info):
        """Process a single video.

        video_info is (video_path, label, max_frames, frame_skip[, shuffle]).
        Returns lists (left_imgs, right_imgs, ears, labels); images are uint8.
        """
        video_path, label, max_frames, frame_skip = video_info[:4]
        shuffle = video_info[4] if len(video_info) > 4 else True

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], [], [], []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = list(range(0, min(total_frames, max_frames * frame_skip), frame_skip))
        if shuffle:
            random.shuffle(frame_indices)  # random order for training diversity
        frame_indices = frame_indices[:max_frames]

        left_imgs, right_imgs, ears, labels = [], [], [], []
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            sample = self.process_frame(frame)
            if sample is None:
                continue
            left_img, right_img, ear_vec = sample
            left_imgs.append(left_img)
            right_imgs.append(right_img)
            ears.append(ear_vec)
            labels.append(label)

        cap.release()
        return left_imgs, right_imgs, ears, labels

    def iter_video(self, video_path, max_frames=100, frame_skip=1):
        """Read a video sequentially and yield (frame_index, sample) for frames
        where a face was found. Used for inference, where consecutive frames
        are needed for blink analysis."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video: {video_path}")
        try:
            idx = used = 0
            while used < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % frame_skip == 0:
                    used += 1
                    sample = self.process_frame(frame)
                    if sample is not None:
                        yield idx, sample
                idx += 1
        finally:
            cap.release()


def video_fps(video_path, default=25.0):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    cap.release()
    return fps if fps and fps > 0 else default


def load_faceforensics_dataset(base_path, max_videos_per_class=500,
                               max_frames_per_video=50, frame_skip=5, num_workers=None,
                               landmarks_path=DEFAULT_LANDMARKS_PATH,
                               compression="c23", manipulation="Deepfakes"):
    """Load FaceForensics++ original (label 0) and manipulated (label 1) videos."""

    if num_workers is None:
        num_workers = min(mp.cpu_count(), 8)
    num_workers = max(1, num_workers)

    processor = OptimizedDataProcessor(landmarks_path=landmarks_path)
    # Fail fast in the parent process if the landmark file is missing
    get_dlib_models(landmarks_path)

    original_path = os.path.join(base_path, "original_sequences", "youtube", compression, "videos")
    fake_path = os.path.join(base_path, "manipulated_sequences", manipulation, compression, "videos")

    print(f"Looking for original videos in: {original_path}")
    print(f"Looking for {manipulation} videos in: {fake_path}")

    exts = (".mp4", ".avi", ".mov")
    video_list = []

    if os.path.exists(original_path):
        real_videos = sorted(f for f in os.listdir(original_path) if f.endswith(exts))
        real_videos = real_videos[:max_videos_per_class]
        print(f"Found {len(real_videos)} original videos")
        for video in real_videos:
            video_list.append((os.path.join(original_path, video), 0,
                               max_frames_per_video, frame_skip))
    else:
        print(f"Warning: original path not found: {original_path}")
        print("Download the original videos with the official FaceForensics++ script, e.g.:")
        print("python3 faceforensics_download_v4.py <output_path> -d original -c c23 -t videos")

    if not os.path.exists(fake_path):
        print(f"Error: manipulated path not found: {fake_path}")
        return None, None, None, None

    fake_videos = sorted(f for f in os.listdir(fake_path) if f.endswith(exts))
    fake_videos = fake_videos[:max_videos_per_class]
    print(f"Found {len(fake_videos)} {manipulation} videos")
    for video in fake_videos:
        video_list.append((os.path.join(fake_path, video), 1, max_frames_per_video, frame_skip))

    if len(set(label for _, label, _, _ in video_list)) < 2:
        raise ValueError("Both real and fake videos are required to train the classifier.")

    print(f"Processing {len(video_list)} videos with {num_workers} workers...")
    all_left, all_right, all_ears, all_labels = [], [], [], []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(executor.map(processor.process_single_video, video_list),
                            total=len(video_list), desc="Processing videos"))

    for left_imgs, right_imgs, ears, labels in results:
        all_left.extend(left_imgs)
        all_right.extend(right_imgs)
        all_ears.extend(ears)
        all_labels.extend(labels)

    if len(all_left) == 0:
        raise ValueError("No valid data found!")

    return (np.array(all_left), np.array(all_right),
            np.array(all_ears), np.array(all_labels))


def create_efficient_model(input_shape=(48, 48, 3), num_ear_features=4):
    """Two-stream depthwise-separable CNN (one stream per eye) plus an EAR MLP."""

    def depthwise_conv_block(x, filters, kernel_size=3, strides=1):
        x = DepthwiseConv2D(kernel_size, strides=strides, padding="same", use_bias=False)(x)
        x = BatchNormalization()(x)
        x = tf.keras.activations.relu(x)
        x = Conv2D(filters, 1, padding="same", use_bias=False)(x)
        x = BatchNormalization()(x)
        return tf.keras.activations.relu(x)

    def eye_stream(inp):
        x = Conv2D(16, (3, 3), activation="relu", padding="same")(inp)
        x = BatchNormalization()(x)
        x = depthwise_conv_block(x, 32, strides=2)
        x = depthwise_conv_block(x, 64, strides=2)
        return GlobalAveragePooling2D()(x)

    input_left = Input(shape=input_shape)
    input_right = Input(shape=input_shape)
    x1 = eye_stream(input_left)
    x2 = eye_stream(input_right)

    input_ear = Input(shape=(num_ear_features,))
    x3 = Dense(32, activation="relu")(input_ear)
    x3 = Dropout(0.3)(x3)
    x3 = Dense(16, activation="relu")(x3)

    combined = concatenate([x1, x2, x3])
    z = Dense(64, activation="relu")(combined)
    z = Dropout(0.5)(z)
    z = Dense(32, activation="relu")(z)
    z = Dropout(0.3)(z)
    z = Dense(1, activation="sigmoid")(z)

    model = Model(inputs=[input_left, input_right, input_ear], outputs=z)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model


def prepare_data_split(X_left, X_right, X_ear, y, validation_split=0.2, seed=42):
    """Scale images to [0, 1] and make a stratified train/validation split."""
    X_left = X_left.astype("float32") / 255.0
    X_right = X_right.astype("float32") / 255.0
    X_ear = X_ear.astype("float32")
    y = y.astype("float32")

    (X_left_train, X_left_val, X_right_train, X_right_val,
     X_ear_train, X_ear_val, y_train, y_val) = train_test_split(
        X_left, X_right, X_ear, y, test_size=validation_split, random_state=seed, stratify=y
    )
    return ((X_left_train, X_right_train, X_ear_train, y_train),
            (X_left_val, X_right_val, X_ear_val, y_val))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the eye-blink deepfake detector on FaceForensics++.")
    p.add_argument("--data-path", default=os.environ.get("FACEFORENSICS_PATH", "/Faceforensics/data"),
                   help="FaceForensics++ root folder (default: $FACEFORENSICS_PATH or /Faceforensics/data)")
    p.add_argument("--manipulation", default="Deepfakes",
                   help="manipulated_sequences subfolder, e.g. Deepfakes, Face2Face, FaceSwap, NeuralTextures")
    p.add_argument("--compression", default="c23", choices=["raw", "c23", "c40"])
    p.add_argument("--landmarks", default=DEFAULT_LANDMARKS_PATH, help="dlib 68-point landmark model")
    p.add_argument("--max-videos", type=int, default=500, help="max videos per class")
    p.add_argument("--frames-per-video", type=int, default=30)
    p.add_argument("--frame-skip", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() // 2))
    p.add_argument("--cache", default="faceforensics_processed_data.pkl",
                   help="where to cache extracted features")
    p.add_argument("--no-cache", action="store_true", help="ignore and do not write the feature cache")
    p.add_argument("--model-out", default=DEFAULT_MODEL_PATH)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    data = None
    if not args.no_cache and os.path.exists(args.cache):
        # Only load caches you created yourself: pickle can execute code.
        with open(args.cache, "rb") as f:
            data = pickle.load(f)
        print(f"Loaded cached features from {args.cache}")

    if data is None:
        print("Processing FaceForensics++ videos...")
        data = load_faceforensics_dataset(
            args.data_path, args.max_videos, args.frames_per_video, args.frame_skip,
            args.workers, landmarks_path=args.landmarks,
            compression=args.compression, manipulation=args.manipulation,
        )
        if data[0] is None:
            print("Failed to load dataset. Please check your paths and download the required data.")
            return 1
        if not args.no_cache:
            with open(args.cache, "wb") as f:
                pickle.dump(data, f)
            print(f"Features cached to {args.cache}")

    X_left, X_right, X_ear, y = data
    print(f"Dataset size: {len(X_left)} samples")
    print(f"Class distribution: Real: {np.sum(y == 0)}, Fake: {np.sum(y == 1)}")

    train, val = prepare_data_split(X_left, X_right, X_ear, y, 0.2, args.seed)
    del X_left, X_right, X_ear, y, data
    print(f"Training samples: {len(train[0])}")
    print(f"Validation samples: {len(val[0])}")

    model = create_efficient_model()
    print(f"Model parameters: {model.count_params():,}")

    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True, monitor="val_loss"),
        ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-7, monitor="val_loss"),
        ModelCheckpoint(args.model_out, save_best_only=True, monitor="val_accuracy"),
    ]

    print("Training...")
    model.fit(
        list(train[:3]), train[3],
        validation_data=(list(val[:3]), val[3]),
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    del train, val
    gc.collect()
    print("Training completed!")
    print(f"Model saved as '{args.model_out}'")
    return 0


def analyze_video(video_path, model, max_frames=100, frame_skip=1, threshold=0.5,
                  landmarks_path=DEFAULT_LANDMARKS_PATH, blink_threshold=0.21):
    """Run the detector on a video and return a result dict.

    ``model`` may be a loaded Keras model or a path to a .keras file.
    Returns None if no face was found in the sampled frames.
    """
    if isinstance(model, (str, os.PathLike)):
        model = tf.keras.models.load_model(model)
    processor = OptimizedDataProcessor(landmarks_path=landmarks_path)

    frame_ids, left_imgs, right_imgs, ears = [], [], [], []
    for idx, (left, right, ear_vec) in processor.iter_video(video_path, max_frames, frame_skip):
        frame_ids.append(idx)
        left_imgs.append(left)
        right_imgs.append(right)
        ears.append(ear_vec)

    if not frame_ids:
        return None

    left_arr = np.array(left_imgs).astype("float32") / 255.0
    right_arr = np.array(right_imgs).astype("float32") / 255.0
    ear_arr = np.array(ears).astype("float32")
    scores = model.predict([left_arr, right_arr, ear_arr], verbose=0).ravel()

    result = aggregate_predictions(scores, threshold)
    result["blink"] = blink_stats(ear_arr[:, 0], video_fps(video_path) / frame_skip,
                                  threshold=blink_threshold)
    result["frame_ids"] = frame_ids
    result["scores"] = scores.tolist()
    result["ears"] = ear_arr.tolist()
    return result


def predict_video_optimized(video_path, model_path=DEFAULT_MODEL_PATH):
    """Backward-compatible helper returning (label, mean_score)."""
    result = analyze_video(video_path, model_path, max_frames=50, frame_skip=5)
    if result is None:
        return "No faces detected", 0.0
    return result["verdict"], result["mean_score"]


# Alias kept for older scripts that imported predict_video
def predict_video(video_path, model):
    return predict_video_optimized(video_path, model)


if __name__ == "__main__":
    raise SystemExit(main())
