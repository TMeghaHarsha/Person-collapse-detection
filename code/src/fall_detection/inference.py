import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from fall_detection.models.gru import GRUClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(path, project_root=PROJECT_ROOT):
    """Resolve an argument path from the project root unless it is absolute."""
    candidate = Path(path).expanduser()
    return (candidate if candidate.is_absolute() else project_root / candidate).resolve()


def make_posture_features(person):
    bbox = person["bbox_xyxy"]
    x1, y1, x2, y2 = map(float, bbox)

    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)

    features = []
    keypoints = person["keypoints_xyc"]

    if len(keypoints) != 17:
        return None

    for x, y, confidence in keypoints:
        features.extend([
            (float(x) - x1) / width,
            (float(y) - y1) / height,
            float(confidence),
        ])

    features.append(width / height)
    return np.asarray(features, dtype=np.float32)


def load_classifier(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = GRUClassifier(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"],
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    mean = np.asarray(checkpoint["mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(checkpoint["std"], dtype=np.float32).reshape(-1)
    if int(checkpoint["input_size"]) != 156:
        raise ValueError(
            f"Expected a 156-feature motion checkpoint, got {checkpoint['input_size']}."
        )
    if mean.shape != (156,) or std.shape != (156,):
        raise ValueError(
            "Checkpoint normalization mean/std must each contain 156 values."
        )
    std = np.where(std < 1e-6, 1.0, std)

    return model, mean, std


def resolve_device(requested):
    requested = str(requested).strip().lower()
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if requested == "cpu":
        return torch.device("cpu")

    if requested == "cuda":
        requested = "cuda:0"

    if not requested.startswith("cuda:"):
        raise ValueError("--device must be auto, cpu, cuda, or cuda:N.")

    device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested {requested}, but CUDA is unavailable. "
            "Use --device cpu or submit the job to a GPU node."
        )
    if device.type == "cuda":
        count = torch.cuda.device_count()
        index = device.index if device.index is not None else 0
        if index < 0 or index >= count:
            raise RuntimeError(
                f"Requested {requested}, but only {count} CUDA device(s) are available."
            )

    return device


def extract_people(result):
    people = []

    if result.boxes is None or result.keypoints is None:
        return people

    if result.boxes.id is None:
        return people

    boxes = result.boxes.xyxy.cpu().numpy()
    track_ids = result.boxes.id.int().cpu().tolist()
    keypoints = result.keypoints.data.cpu().numpy()

    for bbox, track_id, keypoint_data in zip(
        boxes, track_ids, keypoints
    ):
        if keypoint_data.shape != (17, 3):
            continue

        people.append({
            "track_id": int(track_id),
            "bbox_xyxy": bbox.tolist(),
            "keypoints_xyc": keypoint_data.tolist(),
        })

    return people


def run_inference(
    source, config_path, output_dir, requested_device, no_display=True
):
    started = time.time()
    source = resolve_project_path(source)
    config_path = resolve_project_path(config_path)
    output_dir = resolve_project_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_id = source.stem
    predictions_path = output_dir / "predictions.jsonl"
    alarms_path = output_dir / "alarms.jsonl"
    summary_path = output_dir / "run_summary.json"

    summary = {
        "source_id": source_id,
        "status": "failed",
        "frames_read": 0,
        "frames_processed": 0,
        "frames_skipped": 0,
        "runtime_seconds": 0.0,
        "device": None,
        "errors": [],
        "display": "disabled",
    }

    # Ensure all required result files exist even when setup fails.
    predictions_path.write_text("", encoding="utf-8")
    alarms_path.write_text("", encoding="utf-8")

    capture = None

    try:
        import yaml

        with config_path.open(encoding="utf-8") as f:
            config = yaml.safe_load(f)

        project_root = PROJECT_ROOT

        # Deployment weights are frozen and must always come from models/.
        pose_path = project_root / "models" / "yolo11n-pose.pt"
        classifier_path = project_root / "models" / "gru_motion_best.pt"

        expected_model_paths = {
            "pose_weights": "models/yolo11n-pose.pt",
            "classifier_checkpoint": "models/gru_motion_best.pt",
        }
        for key, expected in expected_model_paths.items():
            if config["model"].get(key) != expected:
                raise ValueError(
                    f"config model.{key} must remain {expected!r}."
                )

        for path in (pose_path, classifier_path, source):
            if not path.is_file():
                raise FileNotFoundError(f"File not found: {path}")

        device = resolve_device(requested_device)
        summary["device"] = str(device)

        window_size = int(config["inference"]["window_size"])
        frame_stride = int(config["inference"]["frame_stride"])

        if window_size != 30:
            raise ValueError(
                "This checkpoint was trained with 30-frame windows."
            )
        if frame_stride != 1:
            raise ValueError(
                "frame_stride must be 1 to preserve training-time "
                "consecutive-frame motion features."
            )

        pose_confidence = float(config["pose"]["confidence"])
        tracker = config["pose"]["tracker"]

        temporal = config["temporal"]
        threshold = float(temporal["probability_threshold"])
        consecutive_required = int(temporal["consecutive_positive"])
        rearm_required = int(temporal["rearm_negative"])
        cooldown_frames = int(temporal["cooldown_frames"])

        fixed_values = {
            "pose.confidence": (pose_confidence, 0.25),
            "pose.tracker": (tracker, "bytetrack.yaml"),
            "inference.window_size": (window_size, 30),
            "inference.frame_stride": (frame_stride, 1),
            "temporal.probability_threshold": (threshold, 0.55),
            "temporal.consecutive_positive": (consecutive_required, 3),
            "temporal.rearm_negative": (rearm_required, 5),
            "temporal.cooldown_frames": (cooldown_frames, 30),
        }
        for key, (actual, expected) in fixed_values.items():
            if actual != expected:
                raise ValueError(
                    f"{key} is frozen at {expected!r}; got {actual!r}."
                )

        classifier, mean, std = load_classifier(
            classifier_path, device
        )

        pose_model = YOLO(str(pose_path))

        # Each tracked person has independent temporal state.
        states = {}
        event_counts = {}

        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {source}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0

        summary["fps"] = fps
        summary["window_size"] = window_size
        summary["alarm_threshold"] = threshold

        yolo_device = (
            str(device.index if device.index is not None else 0)
            if device.type == "cuda"
            else "cpu"
        )

        # This runtime is intentionally headless. No OpenCV display or input
        # functions are called, whether or not --no-display was supplied.
        if no_display is False:
            summary["display"] = "disabled (headless runtime)"

        with (
            predictions_path.open("w") as predictions_file,
            alarms_path.open("w") as alarms_file,
        ):
            frame_index = 0

            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                summary["frames_read"] += 1

                if frame_index % frame_stride != 0:
                    summary["frames_skipped"] += 1
                    frame_index += 1
                    continue

                results = pose_model.track(
                    frame,
                    persist=True,
                    tracker=tracker,
                    conf=pose_confidence,
                    device=yolo_device,
                    verbose=False,
                )

                result = results[0]
                people = extract_people(result)
                frame_predictions = []

                # Training splits tracks whenever even one frame is missing.
                # Restart sequence features on a gap, but retain the alarm
                # latch/cooldown for a returning tracker ID to avoid repeats.
                for person in people:
                    track_id = person["track_id"]

                    state = states.get(track_id)

                    if state is None:
                        state = {
                            "window": deque(maxlen=window_size),
                            "previous_base": None,
                            "previous_velocity": None,
                            "last_seen": frame_index,
                            "positive_count": 0,
                            "negative_count": 0,
                            "latched": False,
                            "last_alarm_frame": -cooldown_frames - 1,
                            "recent_positive_probs": deque(
                                maxlen=consecutive_required
                            ),
                        }
                        states[track_id] = state
                    elif frame_index - state["last_seen"] != 1:
                        # Never bridge a missing pose in the GRU feature
                        # window, but keep alarm history for this tracker ID.
                        state["window"] = deque(maxlen=window_size)
                        state["previous_base"] = None
                        state["previous_velocity"] = None
                        state["positive_count"] = 0
                        state["negative_count"] = 0
                        state["recent_positive_probs"].clear()

                    state["last_seen"] = frame_index

                    base = make_posture_features(person)
                    if base is None:
                        continue

                    if state["previous_base"] is None:
                        velocity = np.zeros_like(base)
                        acceleration = np.zeros_like(base)
                    else:
                        velocity = base - state["previous_base"]
                        acceleration = (
                            velocity - state["previous_velocity"]
                        )

                    motion_features = np.concatenate(
                        [base, velocity, acceleration]
                    ).astype(np.float32)

                    state["previous_base"] = base
                    state["previous_velocity"] = velocity
                    state["window"].append(motion_features)

                    if len(state["window"]) < window_size:
                        continue

                    sequence = np.stack(state["window"])[None, :, :]
                    sequence = (sequence - mean) / std

                    tensor = torch.from_numpy(
                        sequence.astype(np.float32)
                    ).to(device)

                    with torch.no_grad():
                        logits = classifier(tensor)
                        probability = torch.softmax(
                            logits, dim=1
                        )[0, 1].item()

                    is_positive = probability >= threshold

                    if is_positive:
                        state["positive_count"] += 1
                        state["negative_count"] = 0
                        state["recent_positive_probs"].append(probability)
                    else:
                        state["negative_count"] += 1
                        state["positive_count"] = 0
                        state["recent_positive_probs"].clear()

                    if is_positive:
                        frame_predictions.append({
                            "label": "person_collapse",
                            "confidence": round(float(probability), 6),
                        })

                    if (
                        state["negative_count"] >= rearm_required
                        and state["latched"]
                    ):
                        state["latched"] = False

                    should_alarm = (
                        state["positive_count"] >= consecutive_required
                        and not state["latched"]
                        and frame_index - state["last_alarm_frame"]
                        >= cooldown_frames
                    )

                    if should_alarm:
                        event_counts[track_id] = (
                            event_counts.get(track_id, 0) + 1
                        )
                        event_id = (
                            f"{source.stem}-track{track_id}-"
                            f"{event_counts[track_id]:03d}"
                        )

                        alarm = {
                            "source_id": source_id,
                            "event_id": event_id,
                            "label": "person_collapse",
                            "decision_timestamp_s": round(
                                frame_index / fps, 4
                            ),
                            "confidence": round(
                                float(np.mean(
                                    state["recent_positive_probs"]
                                )),
                                6,
                            ),
                        }

                        alarms_file.write(
                            json.dumps(alarm) + "\n"
                        )
                        alarms_file.flush()

                        state["latched"] = True
                        state["last_alarm_frame"] = frame_index

                frame_record = {
                    "source_id": source_id,
                    "frame_index": frame_index,
                    "timestamp_s": round(frame_index / fps, 4),
                    "predictions": frame_predictions,
                }

                predictions_file.write(
                    json.dumps(frame_record) + "\n"
                )

                summary["frames_processed"] += 1
                frame_index += 1

        summary["status"] = "completed"

    except Exception as exc:
        summary["errors"].append(
            f"{type(exc).__name__}: {str(exc)}"
        )

    finally:
        if capture is not None:
            capture.release()

        summary["runtime_seconds"] = round(
            time.time() - started, 3
        )
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n"
        )

    print(json.dumps(summary, indent=2))

    if summary["status"] != "completed":
        raise RuntimeError("Inference failed. See run_summary.json")

    return summary
