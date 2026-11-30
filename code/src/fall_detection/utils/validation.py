"""Small validation helpers shared by dataset readers and audit scripts."""

from pathlib import Path


def require_directory(path: Path, description: str) -> Path:
    """Validate a data-root directory and return its resolved path."""
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"{description} directory not found: {resolved}")
    return resolved


def relative_posix(path: Path, root: Path) -> str:
    """Return a stable, portable path relative to a root."""
    return path.resolve().relative_to(root.resolve()).as_posix()
