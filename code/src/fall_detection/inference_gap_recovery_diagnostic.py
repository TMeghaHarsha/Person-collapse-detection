import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from fall_detection.models.gru import GRUClassifier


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

    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)
    std = np.where(std < 1e-6, 1.0, std)

    return model, mean, std


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested {requested}, but CUDA is unavailable. "
            "Use --device cpu or submit the job to a GPU node."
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


def bbox_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def normalized_center_distance(box_a, box_b):
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    center_a = np.array([(ax1 + ax2) / 2, (ay1 + ay2) / 2])
    center_b = np.array([(bx1 + bx2) / 2, (by1 + by2) / 2])

    diagonal_a = np.hypot(ax2 - ax1, ay2 - ay1)
    diagonal_b = np.hypot(bx2 - bx1, by2 - by1)

    scale = max(diagonal_a, diagonal_b, 1.0)
    return float(np.linalg.norm(center_a - center_b) / scale)


def run_inference(source, config_path, output_dir, requested_device):
    started = time.time()
    source = Path(source).expanduser().resolve()
    config_path = Path(config_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_id = source.name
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
        "errors": [],
        "track_recoveries": [],
    }

    capture = None

    try:
        import yaml

        with config_path.open() as f:
            config = yaml.safe_load(f)

        project_root = config_path.parent

        pose_path = project_root / config["model"]["pose_weights"]
        classifier_path = (
            project_root / config["model"]["classifier_checkpoint"]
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

                present_track_ids = {p["track_id"] for p in people}

                # Reconnect newly assigned YOLO IDs to recently missing tracks.
                matched_old_ids = set()

                for person in people:
                    new_track_id = person["track_id"]

                    if new_track_id in states:
                        continue

                    candidates = []

                    for old_track_id, old_state in states.items():
                        gap = frame_index - old_state["last_seen"]

                        if (
                            old_track_id in present_track_ids
                            or old_track_id in matched_old_ids
                            or gap < 3
                            or gap > 10
                            or "bbox_xyxy" not in old_state
                        ):
                            continue

                        iou = bbox_iou(
                            old_state["bbox_xyxy"],
                            person["bbox_xyxy"],
                        )
                        distance = normalized_center_distance(
                            old_state["bbox_xyxy"],
                            person["bbox_xyxy"],
                        )

                        if iou >= 0.20 and distance <= 0.75:
                            score = iou - 0.25 * distance
                            candidates.append(
                                (score, old_track_id, old_state)
                            )

                    if candidates:
                        candidates.sort(reverse=True, key=lambda item: item[0])
                        score, old_track_id, recovered_state = candidates[0]

                        old_bbox = recovered_state["bbox_xyxy"]
                        recovery_gap = frame_index - recovered_state["last_seen"]
                        recovery_iou = bbox_iou(old_bbox, person["bbox_xyxy"])
                        recovery_distance = normalized_center_distance(
                            old_bbox, person["bbox_xyxy"]
                        )

                        summary["track_recoveries"].append({
                            "frame_index": frame_index,
                            "old_track_id": old_track_id,
                            "new_track_id": new_track_id,
                            "gap_frames": recovery_gap,
                            "iou": round(recovery_iou, 4),
                            "normalized_center_distance": round(
                                recovery_distance, 4
                            ),
                            "match_score": round(score, 4),
                        })

                        states.pop(old_track_id)
                        matched_old_ids.add(old_track_id)

                        # Keep identity/alarm history, but restart GRU features.
                        recovered_state["window"] = deque(
                            maxlen=window_size
                        )
                        recovered_state["previous_base"] = None
                        recovered_state["previous_velocity"] = None
                        recovered_state["positive_count"] = 0
                        recovered_state["negative_count"] = 0
                        recovered_state["recent_positive_probs"].clear()
                        recovered_state["last_seen"] = frame_index
                        recovered_state["bbox_xyxy"] = person["bbox_xyxy"]

                        states[new_track_id] = recovered_state

                # Retain temporarily missing tracks for possible recovery.
                for stale_track_id in list(states):
                    if stale_track_id in present_track_ids:
                        continue

                    gap = frame_index - states[stale_track_id]["last_seen"]
                    if gap > 10:
                        del states[stale_track_id]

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
                            "logical_id": track_id,
                            "bbox_xyxy": person["bbox_xyxy"],
                        }
                        states[track_id] = state

                    elif frame_index - state["last_seen"] != 1:
                        # Same YOLO ID returned after a gap: reset only GRU state.
                        state["window"] = deque(maxlen=window_size)
                        state["previous_base"] = None
                        state["previous_velocity"] = None
                        state["positive_count"] = 0
                        state["negative_count"] = 0
                        state["recent_positive_probs"].clear()

                    state["last_seen"] = frame_index
                    state["bbox_xyxy"] = person["bbox_xyxy"]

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

                    label = (
                        "person_collapse" if is_positive else "ADL"
                    )

                    frame_predictions.append({
                        "track_id": track_id,
                        "label": label,
                        "confidence": round(
                            probability if is_positive else 1.0 - probability,
                            6,
                        ),
                        "fall_probability": round(float(probability), 6),
                        "positive_count": state["positive_count"],
                        "bbox_xyxy": person["bbox_xyxy"],
                        "keypoints_xyc": person["keypoints_xyc"],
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
                        logical_id = state["logical_id"]
                        event_counts[logical_id] = (
                            event_counts.get(logical_id, 0) + 1
                        )
                        event_id = (
                            f"{source.stem}-track{logical_id}-"
                            f"{event_counts[logical_id]:03d}"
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
