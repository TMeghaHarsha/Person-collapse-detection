"""Read the project's deliberately small YAML scalar configuration."""

from pathlib import Path


def load_path_config(config_path: Path) -> dict[str, Path]:
    """Load ``data_root`` and ``output_dir`` from a scalar YAML mapping.

    The shipped files intentionally use a two-key scalar subset of YAML, so
    the audit command needs no general-purpose YAML dependency.
    """
    config_path = config_path.expanduser().resolve()
    project_root = config_path.parent.parent
    values: dict[str, str] = {}
    for line_no, raw in enumerate(config_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"invalid config line {line_no} in {config_path}")
        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key not in {"data_root", "output_dir"} or not value:
            raise ValueError(f"unsupported or empty config key on line {line_no}: {key}")
        values[key] = value
    if "data_root" not in values:
        raise ValueError(f"data_root is missing from {config_path}")
    output = values.get("output_dir", "outputs/dataset_audit")

    def resolve(value: str) -> Path:
        candidate = Path(value).expanduser()
        return (candidate if candidate.is_absolute() else project_root / candidate).resolve()

    return {"data_root": resolve(values["data_root"]), "output_dir": resolve(output)}
