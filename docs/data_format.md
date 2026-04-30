# Data Format

## Observation

The bridge sends an observation dictionary:

```python
{
    "task_instruction": "diyao",
    "state": np.ndarray shape [14],
    "images": {
        "front": np.ndarray shape [H, W, 3],
        "left_wrist": np.ndarray shape [H, W, 3],
        "right_wrist": np.ndarray shape [H, W, 3],
    }
}
```

## Robot state

The default robot state is 14-D:

```text
left arm 7-D + right arm 7-D
```

## Action

The default action is also 14-D:

```text
left arm 7-D + right arm 7-D
```

## Camera topics

Default ROS topics:

```text
/camera_f/color/image_raw
/camera_l/color/image_raw
/camera_r/color/image_raw
```

## Joint topics

Default ROS topics:

```text
/puppet/joint_left
/puppet/joint_right
```
