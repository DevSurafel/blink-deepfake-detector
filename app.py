"""Streamlit web UI for the eye-blink deepfake detector.

Run with:  streamlit run app.py
"""

import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

from features import EAR_FEATURE_NAMES, aggregate_predictions, blink_stats

MODEL_PATH = os.environ.get("MODEL_PATH", "best_faceforensics_model.keras")
LANDMARKS_PATH = os.environ.get("LANDMARKS_PATH", "shape_predictor_68_face_landmarks.dat")

st.set_page_config(page_title="Deepfake Detector", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_resources(model_path, landmarks_path):
    from tensorflow.keras.models import load_model

    from deepfake_detector import OptimizedDataProcessor, get_dlib_models

    get_dlib_models(landmarks_path)  # load once, raises if missing
    return load_model(model_path), OptimizedDataProcessor(landmarks_path=landmarks_path)


def process_uploaded_video(processor, video_path, max_frames, frame_skip):
    """Return (left, right, ears, frame_ids) arrays, or None if no face found.

    Uses the same preprocessing as training (frame resize, padded eye crops,
    EAR feature order) via OptimizedDataProcessor.
    """
    frame_ids, lefts, rights, ears = [], [], [], []
    for idx, (left, right, ear_vec) in processor.iter_video(video_path, max_frames, frame_skip):
        frame_ids.append(idx)
        lefts.append(left)
        rights.append(right)
        ears.append(ear_vec)
    if not frame_ids:
        return None
    return (np.array(lefts).astype("float32") / 255.0,
            np.array(rights).astype("float32") / 255.0,
            np.array(ears, dtype="float32"),
            frame_ids)


st.title("🕵️ Deepfake Video Detector")
st.markdown("Upload a video to analyse eye regions and blinking patterns frame by frame "
            "and estimate whether it is **Real or Fake**.")

with st.sidebar:
    st.header("Settings")
    max_frames = st.slider("Frames to analyse", 20, 600, 150, step=10)
    frame_skip = st.slider("Use every Nth frame", 1, 10, 1,
                           help="Keep at 1 for reliable blink counting.")
    threshold = st.slider("Fake threshold", 0.05, 0.95, 0.5, step=0.05)
    blink_threshold = st.slider("Blink EAR threshold", 0.10, 0.35, 0.21, step=0.01,
                                help="An eye is treated as closed when EAR drops below this.")

missing = [p for p in (MODEL_PATH, LANDMARKS_PATH) if not os.path.exists(p)]
if missing:
    st.error("Missing required file(s): " + ", ".join(f"`{m}`" for m in missing)
             + ". See the README for how to get them.")
    st.stop()

model, processor = load_resources(MODEL_PATH, LANDMARKS_PATH)

uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    st.video(uploaded_file)
    suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_video:
        temp_video.write(uploaded_file.getvalue())
        temp_path = temp_video.name

    try:
        with st.spinner("Detecting faces and extracting eye regions..."):
            from deepfake_detector import video_fps

            data = process_uploaded_video(processor, temp_path, max_frames, frame_skip)
            fps = video_fps(temp_path)
    except IOError as e:
        data = None
        st.error(str(e))
    finally:
        os.remove(temp_path)

    if data is None:
        st.error("No faces detected in the video. Try another one.")
        st.stop()

    left, right, ears, frame_ids = data
    with st.spinner("Running prediction..."):
        preds = model.predict([left, right, ears], verbose=0).ravel()
    summary = aggregate_predictions(preds, threshold)
    blinks = blink_stats(ears[:, 0], fps / frame_skip, threshold=blink_threshold)

    st.success(f"Analysed {summary['frames']} frames with a detected face.")

    st.subheader("Detection summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames analysed", summary["frames"])
    c2.metric("Avg fake score", f"{summary['mean_score'] * 100:.1f}%")
    c3.metric("Fake frames", f"{summary['fake_frame_ratio'] * 100:.1f}%")
    c4.metric("Final verdict", summary["verdict"])

    result_df = pd.DataFrame({"Frame": frame_ids, "Score": preds})
    for i, name in enumerate(EAR_FEATURE_NAMES):
        result_df[name] = ears[:, i]
    result_df["Label"] = np.where(preds > threshold, "Fake", "Real")

    tabs = st.tabs(["Final prediction", "Per-frame scores", "Blink analysis", "Download"])

    with tabs[0]:
        if summary["verdict"] == "Fake":
            st.error(f"FAKE video ({summary['confidence'] * 100:.1f}% confidence).")
        else:
            st.success(f"REAL video ({summary['confidence'] * 100:.1f}% confidence).")
        st.caption("Confidence is the mean per-frame score relative to the threshold. "
                   "Treat it as a model estimate, not proof.")

    with tabs[1]:
        st.line_chart(result_df.set_index("Frame")[["Score"]], height=400)
        st.caption(f"Scores above {threshold:.2f} indicate **Fake** frames.")

    with tabs[2]:
        b1, b2, b3 = st.columns(3)
        b1.metric("Blinks detected", blinks["blinks"])
        b2.metric("Blinks per minute", blinks["blinks_per_minute"])
        b3.metric("Mean EAR", blinks["mean_ear"])
        st.line_chart(result_df.set_index("Frame")[["avg_ear", "left_ear", "right_ear"]], height=300)
        st.caption(f"Analysed span: {blinks['duration_s']} s. People typically blink about "
                   "15-20 times per minute; unusually low rates over a long clip can be a "
                   "deepfake cue. Short clips or frame skipping make this less reliable.")

    with tabs[3]:
        csv = result_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download per-frame CSV", data=csv,
                           file_name="prediction_results.csv", mime="text/csv")
        st.dataframe(result_df, use_container_width=True)
