#!/usr/bin/env bash
set -e

# Example:
# bash train_commands/train_smolvla.sh

cd /home/agilex/Lerobot_0427

lerobot-train \
  --policy.type=smolvla \
  --policy.pretrained_path=/home/agilex/models/smolvla_base \
  --policy.repo_id=diyao_smolvla \
  --policy.push_to_hub=false \
  --dataset.repo_id=diyao \
  --dataset.root=/home/agilex/data/lerobot_datasets/diyao \
  --dataset.streaming=false \
  --dataset.video_backend=pyav \
  --output_dir=/home/agilex/Lerobot_0427/model_output/smolvla_diyao_60000 \
  --job_name=smolvla_diyao_60000 \
  --policy.device=cuda \
  --batch_size=2 \
  --steps=60000 \
  --save_freq=10000 \
  --wandb.enable=false
