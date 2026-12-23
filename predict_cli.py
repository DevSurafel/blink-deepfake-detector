"""Command-line deepfake check for one or more videos.

Examples:
    python predict_cli.py clip.mp4
    python predict_cli.py a.mp4 b.mp4 --threshold 0.6 --json
"""

import argparse
import json
import os
import sys

from deepfake_detector import DEFAULT_LANDMARKS_PATH, DEFAULT_MODEL_PATH


def build_parser():
    p = argparse.ArgumentParser(description="Detect deepfake videos from eye regions and blink patterns.")
    p.add_argument("videos", nargs="*", help="video file(s) to analyse (prompted if omitted)")
    p.add_argument("--model", default=os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    p.add_argument("--landmarks", default=DEFAULT_LANDMARKS_PATH)
    p.add_argument("--max-frames", type=int, default=100, help="frames to sample per video")
    p.add_argument("--frame-skip", type=int, default=1, help="use every Nth frame")
    p.add_argument("--threshold", type=float, default=0.5, help="fake-score threshold (0-1)")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    videos = args.videos or [input("Enter path to video: ").strip()]

    if not 0 < args.threshold < 1:
        sys.exit("--threshold must be between 0 and 1")
    if args.max_frames < 1 or args.frame_skip < 1:
        sys.exit("--max-frames and --frame-skip must be >= 1")
    for path in (args.model, args.landmarks):
        if not os.path.exists(path):
            sys.exit(f"Required file not found: {path} (see README for download instructions)")

    from tensorflow.keras.models import load_model

    from deepfake_detector import analyze_video

    model = load_model(args.model)
    report, exit_code = [], 0
    for video in videos:
        if not os.path.isfile(video):
            report.append({"video": video, "error": "file not found"})
            exit_code = 1
            continue
        try:
            res = analyze_video(video, model, args.max_frames, args.frame_skip,
                                args.threshold, args.landmarks)
        except IOError as e:
            report.append({"video": video, "error": str(e)})
            exit_code = 1
            continue
        if res is None:
            report.append({"video": video, "error": "no face detected"})
            continue
        summary = {k: v for k, v in res.items() if k not in ("scores", "ears", "frame_ids")}
        report.append({"video": video, **summary})

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for r in report:
            print(f"\n{r['video']}")
            if "error" in r:
                print(f"  Error: {r['error']}")
                continue
            print(f"  Prediction:        {r['verdict']} ({r['confidence'] * 100:.1f}% confidence)")
            print(f"  Mean fake score:   {r['mean_score']:.3f} (threshold {r['threshold']})")
            print(f"  Fake frames:       {r['fake_frame_ratio'] * 100:.1f}% of {r['frames']}")
            b = r["blink"]
            print(f"  Blinks:            {b['blinks']} in {b['duration_s']}s "
                  f"({b['blinks_per_minute']}/min, mean EAR {b['mean_ear']})")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
