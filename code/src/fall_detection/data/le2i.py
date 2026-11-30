"""Helpers for locating Le2i files without losing subset context."""

from pathlib import Path


LE2I_SUBSETS = (
    "Coffee_room_01",
    "Coffee_room_02",
    "Home_01",
    "Home_02",
    "Lecture_room",
    "Office",
)


def find_annotation_directory(subset_dir: Path) -> Path | None:
    """Return the one supported annotation directory, if present."""
    matches = [
        subset_dir / name
        for name in ("Annotation_files", "Annotations_files")
        if (subset_dir / name).is_dir()
    ]
    if len(matches) > 1:
        raise ValueError(f"multiple annotation directories in {subset_dir}")
    return matches[0] if matches else None


def video_annotation_map(subset_dir: Path) -> dict[str, Path]:
    """Map annotation stems within one subset; filenames are not global IDs."""
    annotation_dir = find_annotation_directory(subset_dir)
    if annotation_dir is None:
        return {}
    result: dict[str, Path] = {}
    for annotation in sorted(annotation_dir.glob("*.txt")):
        if annotation.stem in result:
            raise ValueError(f"duplicate annotation stem in {annotation_dir}: {annotation.stem}")
        result[annotation.stem] = annotation
    return result
