# Real Robot Inference

## Safe test

Start the server:

```bash
python piper_scripts/lerobot_policy_server.py \
  --policy_path /path/to/pretrained_model \
  --host 127.0.0.1 \
  --port 5555 \
  --device cuda \
  --task_instruction diyao \
  --allow_dummy_policy
```

Start the bridge without publishing:

```bash
python piper_scripts/ros_piper_bridge.py \
  --host 127.0.0.1 \
  --port 5555 \
  --task_instruction diyao \
  --publish_rate 10 \
  --run_once
```

## Real publishing

Only use after safe testing:

```bash
python piper_scripts/ros_piper_bridge.py \
  --host 127.0.0.1 \
  --port 5555 \
  --task_instruction diyao \
  --enable_publish \
  --publish_rate 10 \
  --max_publish_step 50
```

## Safety checklist

Before enabling publishing:

- robot emergency stop is available
- workspace is clear
- no human is in the robot motion range
- safe mode output looks reasonable
- action dimension is 14
- gripper values are within expected range
