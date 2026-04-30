#!/usr/bin/env bash
set -e

cd /home/agilex/Lerobot_0427

lerobot-train \
  --policy.type=act \
  --policy.repo_id=diyao_act \
  --policy.push_to_hub=false \
  --dataset.repo_id=diyao \
  --dataset.root=/home/agilex/data/lerobot_datasets/diyao \
  --dataset.streaming=false \
  --dataset.video_backend=pyav \
  --output_dir=/home/agilex/Lerobot_0427/model_output/act_diyao_60000 \
  --job_name=act_diyao_60000 \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=60000 \
  --save_freq=10000 \
  --wandb.enable=false
