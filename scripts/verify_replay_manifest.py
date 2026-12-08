"""Verify private AXOLOTL bundle dependencies without running their producers."""

import argparse
import json
from pathlib import Path

from axolotl.replay import verify_bundles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("bundle")
    args = parser.parse_args()
    catalog = Path(__file__).resolve().parents[1] / "replay/bundles.json"
    for name, count in verify_bundles(
        json.loads(catalog.read_text()), args.results, args.bundle
    ).items():
        print(f"{name}: {count} files verified")


if __name__ == "__main__":
    main()
