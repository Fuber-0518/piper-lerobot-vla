#!/usr/bin/env bash
set -e

cd /home/agilex/Lerobot_0427

lerobot-train \
  --policy.type=pi0_fast \
  --policy.pretrained_path=/home/agilex/models/pi0fast_base \
  --policy.repo_id=diyao_pi0fast \
  --policy.push_to_hub=false \
  --dataset.repo_id=diyao \
  --dataset.root=/home/agilex/data/lerobot_datasets/diyao \
  --dataset.streaming=false \
  --dataset.video_backend=pyav \
  --output_dir=/home/agilex/Lerobot_0427/model_output/pi0fast_diyao_60000 \
  --job_name=pi0fast_diyao_60000 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.chunk_size=10 \
  --policy.n_action_steps=10 \
  --policy.max_action_tokens=256 \
  --batch_size=2 \
  --steps=60000 \
  --save_freq=10000 \
  --wandb.enable=false
