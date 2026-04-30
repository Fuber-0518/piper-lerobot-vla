#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Template: convert Piper HDF5 demonstrations to a LeRobot dataset.

This script is intentionally conservative because HDF5 structures differ across
collection pipelines. It supports common ALOHA/RM-like keys and can be adapted.

Common expected keys:
- /observations/qpos
- /action
- /observations/images/cam_high
- /observations/images/cam_left_wrist
- /observations/images/cam_right_wrist

Example:

python dataset_tools/convert_piper_hdf5_to_lerobot_v21.py \
  --raw-dir /home/agilex/data/raw/diyao \
  --repo-id diyao \
  --output-root /home/agilex/data/lerobot_datasets/diyao \
  --task "diyao" \
  --fps 50
"""

import argparse
from pathlib import Path

import h5py
import numpy as np


CAMERA_KEYS = {
    "cam_high": "observation.images.front",
    "cam_left_wrist": "observation.images.left_wrist",
    "cam_right_wrist": "observation.images.right_wrist",
}


def find_first_key(h5, candidates):
    for k in candidates:
        if k in h5:
            return k
    return None


def read_episode(h5_path: Path):
    with h5py.File(h5_path, "r") as f:
        qpos_key = find_first_key(
            f,
            [
                "observations/qpos",
                "/observations/qpos",
                "qpos",
                "/qpos",
            ],
        )
        action_key = find_first_key(
            f,
            [
                "action",
                "/action",
                "actions",
                "/actions",
            ],
        )

        if qpos_key is None:
            raise KeyError(f"Cannot find qpos key in {h5_path}")
        if action_key is None:
            raise KeyError(f"Cannot find action key in {h5_path}")

        qpos = np.asarray(f[qpos_key], dtype=np.float32)
        action = np.asarray(f[action_key], dtype=np.float32)

        images = {}
        for raw_name, lerobot_name in CAMERA_KEYS.items():
            candidates = [
                f"observations/images/{raw_name}",
                f"/observations/images/{raw_name}",
                f"images/{raw_name}",
                f"/images/{raw_name}",
            ]
            img_key = find_first_key(f, candidates)
            if img_key is None:
                print(f"[警告] {h5_path.name} 缺少相机: {raw_name}")
                continue
            images[lerobot_name] = np.asarray(f[img_key])

    return qpos, action, images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    h5_files = sorted(raw_dir.glob("*.hdf5")) + sorted(raw_dir.glob("*.h5"))

    if not h5_files:
        raise FileNotFoundError(f"No hdf5/h5 files found in {raw_dir}")

    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except Exception:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except Exception as exc:
            raise RuntimeError(
                "Cannot import LeRobotDataset. Please activate your LeRobot environment "
                "and run this script from the matching installed version."
            ) from exc

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (14,),
            "names": ["state"],
        },
        "action": {
            "dtype": "float32",
            "shape": (14,),
            "names": ["action"],
        },
        "observation.images.front": {
            "dtype": "image",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.left_wrist": {
            "dtype": "image",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.right_wrist": {
            "dtype": "image",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channel"],
        },
    }

    print("=" * 80)
    print("raw_dir:", raw_dir)
    print("repo_id:", args.repo_id)
    print("output_root:", args.output_root)
    print("task:", args.task)
    print("fps:", args.fps)
    print("episodes:", len(h5_files))
    print("=" * 80)

    # LeRobot APIs differ across versions. This form works for many v2.x versions,
    # but you may need to adjust arguments according to your installed LeRobot.
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        root=args.output_root,
        features=features,
        use_videos=True,
        image_writer_processes=4,
        image_writer_threads=4,
    )

    for ep_idx, h5_path in enumerate(h5_files):
        print(f"[episode {ep_idx}] {h5_path}")
        qpos, action, images = read_episode(h5_path)

        n = min(len(qpos), len(action))
        for i in range(n):
            frame = {
                "observation.state": qpos[i].astype(np.float32),
                "action": action[i].astype(np.float32),
                "task": args.task,
            }

            for k in CAMERA_KEYS.values():
                if k in images:
                    frame[k] = images[k][i]

            dataset.add_frame(frame)

        dataset.save_episode(task=args.task)

    if args.push_to_hub:
        dataset.push_to_hub()

    print("[完成] 转换完成")


if __name__ == "__main__":
    main()
