"""Shared video readers and YOLO pose extraction utilities."""

import struct
from pathlib import Path

import numpy as np
from PIL import Image


def avi_metadata(data):
    """Read dimensions and FPS from an uncompressed DIB AVI."""
    strh = data.find(b"strh")
    strf = data.find(b"strf")

    if strh < 0 or strf < 0:
        raise RuntimeError("AVI stream headers not found")

    scale, rate = struct.unpack_from("<II", data, strh + 8 + 20)
    fps = rate / scale if scale else 25.0

    bitmap = strf + 8
    width = struct.unpack_from("<i", data, bitmap + 4)[0]
    signed_height = struct.unpack_from("<i", data, bitmap + 8)[0]
    bits = struct.unpack_from("<H", data, bitmap + 14)[0]
    compression = struct.unpack_from("<I", data, bitmap + 16)[0]

    if bits != 24 or compression != 0:
        raise RuntimeError(
            f"Unsupported AVI format: {bits} bpp, compression={compression}"
        )

    return width, abs(signed_height), signed_height, fps


def iter_avi_chunks(data, start, end):
    """Iterate AVI chunks, including nested LIST records."""
    pos = start

    while pos + 8 <= end:
        chunk_id = data[pos:pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        payload = pos + 8
        chunk_end = payload + size

        if chunk_end > end or chunk_end > len(data):
            break

        if chunk_id == b"LIST" and size >= 4:
            yield from iter_avi_chunks(data, payload + 4, chunk_end)
        else:
            yield chunk_id, payload, size

        pos = chunk_end + (size % 2)


def iter_le2i_avi(path):
    """Yield (frame_index_zero_based, BGR_frame, fps) from Le2i DIB AVI."""
    path = Path(path)
    data = path.read_bytes()

    movi = data.find(b"movi")
    if movi < 8:
        raise RuntimeError(f"AVI movi section not found: {path}")

    list_start = movi - 8
    list_size = struct.unpack_from("<I", data, movi - 4)[0]
    list_end = min(list_start + 8 + list_size, len(data))

    width, height, signed_height, fps = avi_metadata(data)
    row_size = ((width * 3 + 3) // 4) * 4
    expected_size = row_size * height

    count = 0

    for chunk_id, payload, size in iter_avi_chunks(
        data, movi + 4, list_end
    ):
        if chunk_id != b"00db":
            continue

        if size != expected_size:
            raise RuntimeError(
                f"Unexpected frame size in {path}: {size}, expected {expected_size}"
            )

        raw = data[payload:payload + size]

        image = Image.frombytes(
            "RGB",
            (width, height),
            raw,
            "raw",
            "BGR",
            row_size,
            1,
        )

        if signed_height > 0:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        frame = np.asarray(image)[:, :, ::-1].copy()
        yield count, frame, fps
        count += 1


def iter_mpfdd_video(path):
    """Yield frames from an MPFDD MP4 using OpenCV."""
    import cv2

    path = Path(path)
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open MP4: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    try:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            yield index, frame, fps
            index += 1
    finally:
        cap.release()


def iter_urfd_sequence(folder):
    """Yield frames from a URFD PNG sequence in numeric filename order."""
    folder = Path(folder)

    paths = sorted(
        folder.glob("*.png"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )

    for index, path in enumerate(paths):
        with Image.open(path) as image:
            frame = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()

        # URFD sequences do not provide a reliable per-frame FPS here.
        yield index, frame, 30.0


def extract_frame_pose(model, frame):
    """Run YOLO pose/tracking on one BGR frame."""
    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.25,
        device=0,
        verbose=False,
    )[0]

    people = []

    if result.boxes is None or len(result.boxes) == 0:
        return people

    boxes = result.boxes.xyxy.cpu().tolist()

    ids = (
        result.boxes.id.int().cpu().tolist()
        if result.boxes.id is not None
        else [None] * len(boxes)
    )

    keypoints = (
        result.keypoints.data.cpu().tolist()
        if result.keypoints is not None
        else []
    )

    for index, (box, track_id) in enumerate(zip(boxes, ids)):
        pose = keypoints[index] if index < len(keypoints) else []

        people.append({
            "track_id": track_id,
            "bbox_xyxy": box,
            "keypoints_xyc": pose,
        })

    return people


def reset_tracker(model):
    """Reset ByteTrack state before starting a different video."""
    predictor = getattr(model, "predictor", None)
    trackers = getattr(predictor, "trackers", None)

    if trackers:
        for tracker in trackers:
            tracker.reset()
