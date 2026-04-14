from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from telugu_mlm.config import load_config
from telugu_mlm.sagemaker_remote import launch_remote_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch remote Telugu MLM training on SageMaker.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    result = launch_remote_training(config)
    print(result)


if __name__ == "__main__":
    main()
