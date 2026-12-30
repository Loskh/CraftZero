"""Regenerate the V2 lock without loading a model or collecting trajectories."""

import argparse
from pathlib import Path

from craftzero.pipeline.artifacts import digest
from craftzero.v4.freeze import materialize

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = materialize(None, freeze_to=args.out)
    print(result["sizes"], digest(result))
