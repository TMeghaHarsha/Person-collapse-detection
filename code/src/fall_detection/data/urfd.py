"""URFD sequence discovery and frame ordering."""

from pathlib import Path

from .readers import iter_urfd_frames


def list_sequences(root: Path) -> list[Path]:
    """Return ADL/Fall sequence directories in stable lexical order."""
    return sorted(
        (path for path in root.iterdir() if path.is_dir()),
        key=lambda item: item.name.casefold(),
    )


def sequence_frame_paths(sequence_dir: Path) -> list[Path]:
    """Return numerically ordered frame paths for one sequence."""
    return list(iter_urfd_frames(sequence_dir))
