"""Q24/Q30: train the Sentinel model. Usage: python scripts/train.py --data fixture|real [--mode both]"""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fixture", "real"], default="fixture")
    parser.add_argument("--mode", choices=["rules", "ml", "both"], default="both")
    args = parser.parse_args()
    print(f"not built yet: train --data {args.data} --mode {args.mode}")  # noqa: T201


if __name__ == "__main__":
    main()
