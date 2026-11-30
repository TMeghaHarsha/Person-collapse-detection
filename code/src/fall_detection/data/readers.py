"""Portable, lightweight readers for the dataset's existing metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct
from typing import Iterator, Optional


MPFDD_FILENAME_RE = re.compile(
    r"^S(?P<scene>\d+)-P(?P<people>\d+)-F(?P<falling_people>\d+)"
    r"-(?P<activity>ADL|FALL)-(?P<clip>\d+)\.mp4$",
    re.IGNORECASE,
)
URFD_FRAME_RE = re.compile(r"-(?P<frame>\d+)\.png$", re.IGNORECASE)


@dataclass(frozen=True)
class Le2iAnnotation:
    """Parsed values without assigning undocumented meanings to row fields."""

    start_frame: Optional[int]
    end_frame: Optional[int]
    rows: tuple[tuple[int, ...], ...]
    malformed_rows: tuple[str, ...]
    standalone_integer_lines: tuple[tuple[int, int], ...]
    header_errors: tuple[str, ...]
    interval_source: str


@dataclass(frozen=True)
class VideoMetadata:
    """Container-level video metadata; values may be unavailable."""

    container: str
    duration_seconds: Optional[float]
    width: Optional[int]
    height: Optional[int]
    fps: Optional[float]
    frame_count: Optional[int]
    metadata_source: str


def parse_mpfdd_filename(name: str) -> Optional[dict[str, object]]:
    """Parse the documented MPFDD filename tokens, or return ``None``.

    This extracts scene/person counts and activity category from the filename.
    It does not identify which individual people fall.
    """
    match = MPFDD_FILENAME_RE.fullmatch(name)
    if not match:
        return None
    result: dict[str, object] = match.groupdict()
    for key in ("scene", "people", "falling_people", "clip"):
        result[key] = int(result[key])
    result["activity"] = str(result["activity"]).upper()
    return result


def iter_urfd_frames(sequence_dir: Path) -> Iterator[Path]:
    """Yield PNG frames in numeric frame order, never lexical order."""
    numbered: list[tuple[int, str, Path]] = []
    for path in sequence_dir.iterdir():
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        match = URFD_FRAME_RE.search(path.name)
        if not match:
            raise ValueError(f"PNG filename has no numeric frame suffix: {path}")
        numbered.append((int(match.group("frame")), path.name.casefold(), path))
    numbered.sort(key=lambda item: (item[0], item[1]))
    for _, _, path in numbered:
        yield path


def parse_le2i_annotation(path: Path) -> Le2iAnnotation:
    """Parse Le2i intervals and six-integer frame records.

    Recover embedded intervals only when the complete frame sequence
    is contiguous and all structural validation checks pass.
    """
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header_errors: list[str] = []
    header_values: list[Optional[int]] = []

    for index, label in ((0, "start_frame"), (1, "end_frame")):
        if index >= len(lines) or not lines[index].strip():
            header_values.append(None)
            header_errors.append(f"missing_{label}")
            continue
        try:
            header_values.append(int(lines[index].strip()))
        except ValueError:
            header_values.append(None)
            header_errors.append(f"invalid_{label}")

    has_interval_header = (
        len(header_values) == 2
        and all(value is not None for value in header_values)
    )
    data_lines = lines[2:] if has_interval_header else lines

    rows: list[tuple[int, ...]] = []
    malformed_rows: list[str] = []
    standalone_integer_lines: list[tuple[int, int]] = []

    for line_number, line in enumerate(
        data_lines, start=3 if has_interval_header else 1
    ):
        if not line.strip():
            continue

        fields = [field.strip() for field in line.split(",")]

        if len(fields) == 1:
            try:
                standalone_integer_lines.append((line_number, int(fields[0])))
                continue
            except ValueError:
                pass

        try:
            values = tuple(int(field) for field in fields)
        except ValueError:
            malformed_rows.append(f"line_{line_number}:non_integer")
            continue

        if len(values) != 6:
            malformed_rows.append(
                f"line_{line_number}:expected_6_fields_found_{len(values)}"
            )
            continue

        rows.append(values)

    start_frame = header_values[0] if header_values else None
    end_frame = header_values[1] if len(header_values) > 1 else None
    interval_source = "header" if has_interval_header else "missing"

    if start_frame is not None and end_frame is not None:
        if start_frame > end_frame:
            header_errors.append("start_after_end")

    if not has_interval_header:
        frame_numbers = [row[0] for row in rows]
        embedded_values = [value for _, value in standalone_integer_lines]

        valid_structure = (
            len(embedded_values) == 2
            and not malformed_rows
            and bool(rows)
            and frame_numbers == list(range(1, len(rows) + 1))
        )

        if valid_structure:
            candidate_start, candidate_end = embedded_values
            if 1 <= candidate_start <= candidate_end <= len(rows):
                start_frame = candidate_start
                end_frame = candidate_end
                interval_source = "embedded_lines"
                header_errors.clear()

    return Le2iAnnotation(
        start_frame,
        end_frame,
        tuple(rows),
        tuple(malformed_rows),
        tuple(standalone_integer_lines),
        tuple(header_errors),
        interval_source,
    )


def _read_exact(handle, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("unexpected end of file while reading media header")
    return data


def _avi_metadata(path: Path) -> VideoMetadata:
    """Read standard AVI main-header fields without decoding video frames."""
    with path.open("rb") as handle:
        header = _read_exact(handle, 12)
        if header[:4] != b"RIFF" or header[8:12] != b"AVI ":
            raise ValueError("invalid RIFF/AVI signature")
        riff_end = min(path.stat().st_size, 8 + struct.unpack_from("<I", header, 4)[0])
        avih = None
        pos = 12
        while pos + 8 <= riff_end:
            handle.seek(pos)
            chunk_id = _read_exact(handle, 4)
            chunk_size = struct.unpack("<I", _read_exact(handle, 4))[0]
            data_start = pos + 8
            data_end = data_start + chunk_size
            if data_end > riff_end:
                raise ValueError(f"AVI chunk {chunk_id!r} exceeds RIFF bounds")
            if chunk_id == b"LIST":
                list_type = _read_exact(handle, 4)
                if list_type in (b"hdrl", b"strl", b"odml"):
                    # Walk standard header lists only; skip nested media data.
                    nested = data_start + 4
                    while nested + 8 <= data_end:
                        handle.seek(nested)
                        nested_id = _read_exact(handle, 4)
                        nested_size = struct.unpack("<I", _read_exact(handle, 4))[0]
                        nested_start = nested + 8
                        nested_end = nested_start + nested_size
                        if nested_end > data_end:
                            raise ValueError("nested AVI header chunk exceeds LIST bounds")
                        if nested_id == b"avih":
                            handle.seek(nested_start)
                            avih = _read_exact(handle, min(nested_size, 56))
                            break
                        if nested_id == b"LIST":
                            # The stream list can contain strh/strf but avih is
                            # in hdrl. Nested lists are not needed for avih.
                            pass
                        nested = nested_end + (nested_size & 1)
                if avih is not None:
                    break
            pos = data_end + (chunk_size & 1)
        if avih is None or len(avih) < 40:
            raise ValueError("AVI main header (avih) is missing or truncated")
        microseconds, _max_bytes, _padding, _flags, frames = struct.unpack_from("<IIIII", avih, 0)
        width, height = struct.unpack_from("<II", avih, 32)
        fps = 1_000_000.0 / microseconds if microseconds else None
        duration = frames / fps if frames and fps else None
        return VideoMetadata("AVI", duration, width or None, height or None, fps,
                             frames or None, "RIFF avih main header")


def _mp4_boxes(handle, start: int, end: int) -> list[tuple[bytes, int, int]]:
    """Return (type, payload_start, box_end) tuples within an MP4 region."""
    boxes: list[tuple[bytes, int, int]] = []
    pos = start
    while pos + 8 <= end:
        handle.seek(pos)
        size32 = struct.unpack(">I", _read_exact(handle, 4))[0]
        box_type = _read_exact(handle, 4)
        header_size = 8
        if size32 == 1:
            size = struct.unpack(">Q", _read_exact(handle, 8))[0]
            header_size = 16
        elif size32 == 0:
            size = end - pos
        else:
            size = size32
        if box_type == b"uuid":
            header_size += 16
        if size < header_size or pos + size > end:
            raise ValueError(f"invalid MP4 {box_type!r} atom size")
        boxes.append((box_type, pos + header_size, pos + size))
        pos += size
    if pos != end and end - pos >= 8:
        raise ValueError("unparsed bytes in MP4 atom region")
    return boxes


def _mp4_child(boxes, name: bytes):
    return next((box for box in boxes if box[0] == name), None)


def _mp4_read(handle, box, max_bytes: int = 1024 * 1024) -> bytes:
    if box is None:
        return b""
    _, start, end = box
    size = end - start
    if size > max_bytes:
        raise ValueError("unexpectedly large MP4 metadata atom")
    handle.seek(start)
    return _read_exact(handle, size)


def _mp4_metadata(path: Path) -> VideoMetadata:
    """Read MP4 movie/video-track timing, dimensions, and sample count."""
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        top = _mp4_boxes(handle, 0, file_size)
        ftyp = _mp4_child(top, b"ftyp")
        moov = _mp4_child(top, b"moov")
        if ftyp is None or moov is None:
            raise ValueError("MP4 ftyp or moov atom is missing")
        movie_boxes = _mp4_boxes(handle, moov[1], moov[2])
        tracks = [box for box in movie_boxes if box[0] == b"trak"]
        candidates = []
        for trak in tracks:
            track_boxes = _mp4_boxes(handle, trak[1], trak[2])
            tkhd = _mp4_read(handle, _mp4_child(track_boxes, b"tkhd"))
            mdia_box = _mp4_child(track_boxes, b"mdia")
            if not tkhd or mdia_box is None:
                continue
            mdia = _mp4_boxes(handle, mdia_box[1], mdia_box[2])
            hdlr = _mp4_read(handle, _mp4_child(mdia, b"hdlr"))
            if len(hdlr) < 12 or hdlr[8:12] != b"vide":
                continue
            version = tkhd[0]
            width_offset = 76 if version == 0 else 88
            width = struct.unpack_from(">I", tkhd, width_offset)[0] >> 16
            height = struct.unpack_from(">I", tkhd, width_offset + 4)[0] >> 16
            mdhd = _mp4_read(handle, _mp4_child(mdia, b"mdhd"))
            if not mdhd:
                continue
            mdhd_version = mdhd[0]
            if mdhd_version == 0 and len(mdhd) >= 24:
                timescale, duration_ticks = struct.unpack_from(">II", mdhd, 12)
            elif mdhd_version == 1 and len(mdhd) >= 32:
                timescale = struct.unpack_from(">I", mdhd, 20)[0]
                duration_ticks = struct.unpack_from(">Q", mdhd, 24)[0]
            else:
                continue
            minf_box = _mp4_child(mdia, b"minf")
            stts_box = None
            if minf_box is not None:
                minf = _mp4_boxes(handle, minf_box[1], minf_box[2])
                stbl_box = _mp4_child(minf, b"stbl")
                if stbl_box is not None:
                    stbl = _mp4_boxes(handle, stbl_box[1], stbl_box[2])
                    stts_box = _mp4_child(stbl, b"stts")
            samples = 0
            ticks = 0
            if stts_box is not None:
                stts = _mp4_read(handle, stts_box)
                if len(stts) < 8:
                    raise ValueError("truncated MP4 stts atom")
                entries = struct.unpack_from(">I", stts, 4)[0]
                if len(stts) < 8 + entries * 8:
                    raise ValueError("truncated MP4 stts table")
                for i in range(entries):
                    count, delta = struct.unpack_from(">II", stts, 8 + i * 8)
                    samples += count
                    ticks += count * delta
            duration = duration_ticks / timescale if timescale and duration_ticks else None
            fps = samples * timescale / ticks if samples and timescale and ticks else None
            candidates.append(VideoMetadata("MP4", duration, width or None, height or None,
                                            fps, samples or None,
                                            "MP4 video track (tkhd/mdhd/stts)"))
        if not candidates:
            raise ValueError("MP4 contains no readable video track metadata")
        return candidates[0]


def read_video_metadata(path: Path) -> VideoMetadata:
    """Read AVI/MP4 container metadata without decoding image frames."""
    suffix = path.suffix.lower()
    if suffix == ".avi":
        return _avi_metadata(path)
    if suffix == ".mp4":
        return _mp4_metadata(path)
    raise ValueError(f"unsupported video container: {path.suffix}")
