"""Training entry point.

Training data format and validation will be introduced alongside self-play.
This placeholder intentionally refuses to train on nonexistent or unvalidated
data rather than producing a misleading random checkpoint.
"""
from pathlib import Path


def main() -> None:
    data_dir = Path("data")
    files = list(data_dir.glob("*.npz"))
    if not files:
        print("No training data found. Generate and validate self-play data first.")
        return
    print(f"Found {len(files)} data archive(s). Training pipeline is the next milestone.")


if __name__ == "__main__":
    main()
