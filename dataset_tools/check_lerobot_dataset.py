#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simple checker for a local LeRobot dataset directory.
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    print("Dataset root:", root)

    required = [
        "data",
        "meta",
    ]

    for name in required:
        p = root / name
        print(f"{name:>10}:", "OK" if p.exists() else "MISSING", p)

    for p in [
        root / "meta" / "info.json",
        root / "meta" / "tasks.parquet",
        root / "meta" / "episodes.parquet",
        root / "meta" / "stats.safetensors",
    ]:
        print(p.relative_to(root), "OK" if p.exists() else "MISSING")


if __name__ == "__main__":
    main()
