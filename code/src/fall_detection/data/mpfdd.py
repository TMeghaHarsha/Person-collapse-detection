"""MPFDD filename handling; individual identities are not inferred."""

from pathlib import Path

from .readers import parse_mpfdd_filename


def list_scene_videos(scene_dir: Path) -> list[tuple[Path, dict[str, object] | None]]:
    """List a scene's MP4 files with parsed filename metadata."""
    return [
        (path, parse_mpfdd_filename(path.name))
        for path in sorted(scene_dir.glob("*.mp4"), key=lambda item: item.name.casefold())
    ]
