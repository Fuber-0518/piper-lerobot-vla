# Troubleshooting

## 1. roscore already running

If you see:

```text
RLException: roscore cannot run as another roscore/master is already running.
```

Check:

```bash
echo $ROS_MASTER_URI
ps aux | grep roscore
```

## 2. cv_bridge / numpy error

This project avoids `cv_bridge` in `ros_piper_bridge.py` and directly converts ROS Image messages to NumPy arrays.

## 3. policy server cannot load model

Use communication test mode first:

```bash
python piper_scripts/lerobot_policy_server.py \
  --policy_path /path/to/model \
  --allow_dummy_policy
```

Then run:

```bash
python piper_scripts/test_inference_once.py
```

If TCP works, then the remaining issue is policy loading or observation key mapping.

## 4. action is printed but robot does not move

By default, bridge is in safe mode.

To publish action, add:

```bash
--enable_publish
```

Also check whether your real robot action topics match:

```bash
rostopic list | grep action
```

You may need to change:

```bash
--left_action_topic
--right_action_topic
```
