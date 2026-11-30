import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fall_detection.inference import run_inference


def main():
    parser = argparse.ArgumentParser(
        description="Person collapse detection from video."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="YAML config path (relative paths resolve from the project root).",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Output directory (relative paths resolve from the project root).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda, or cuda:N (for example cuda:0).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headlessly (the runtime never opens a GUI).",
    )

    args = parser.parse_args()

    run_inference(
        source=args.source,
        config_path=args.config,
        output_dir=args.output_dir,
        requested_device=args.device,
        no_display=args.no_display,
    )


if __name__ == "__main__":
    main()
