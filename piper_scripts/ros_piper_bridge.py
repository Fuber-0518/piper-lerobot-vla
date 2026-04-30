#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ROS bridge for dual-arm Piper robot.

Functions:
1. Subscribe to robot joint states and camera images.
2. Build a LeRobot-style observation dictionary.
3. Send the observation to a TCP policy server.
4. Receive 14-D action.
5. Optionally publish the action to robot control topics.

Default mode is safe mode:
- model action is printed
- action is NOT published unless --enable_publish is set
"""

import argparse
import time
import socket
from typing import Dict, Optional

import numpy as np

try:
    import rospy
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Float64MultiArray
except Exception as exc:
    raise RuntimeError(
        "ROS import failed. Please run: source /opt/ros/noetic/setup.bash"
    ) from exc

from common_tcp import send_obj, recv_obj, connect_with_retry


def image_msg_to_numpy(msg: Image) -> np.ndarray:
    """
    Convert ROS sensor_msgs/Image to numpy without cv_bridge.

    Supported encodings:
    - rgb8
    - bgr8
    - rgba8
    - bgra8
    - mono8

    Output:
    - RGB uint8 image, shape [H, W, 3]
    """
    h, w = msg.height, msg.width
    enc = msg.encoding.lower()
    data = np.frombuffer(msg.data, dtype=np.uint8)

    if enc in ("rgb8", "bgr8"):
        img = data.reshape(h, w, 3)
        if enc == "bgr8":
            img = img[:, :, ::-1]
        return img.copy()

    if enc in ("rgba8", "bgra8"):
        img = data.reshape(h, w, 4)
        if enc == "bgra8":
            img = img[:, :, [2, 1, 0, 3]]
        return img[:, :, :3].copy()

    if enc == "mono8":
        img = data.reshape(h, w)
        return np.repeat(img[:, :, None], 3, axis=2).copy()

    raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def extract_joint_7d(msg) -> np.ndarray:
    """
    Extract 7-D joint position from common ROS messages.

    Supported:
    - sensor_msgs/JointState
    - std_msgs/Float64MultiArray-like messages
    """
    if hasattr(msg, "position") and len(msg.position) > 0:
        arr = np.array(msg.position, dtype=np.float32)
    elif hasattr(msg, "data") and len(msg.data) > 0:
        arr = np.array(msg.data, dtype=np.float32)
    else:
        raise ValueError("joint message has no position/data")

    if arr.shape[0] < 7:
        raise ValueError(f"joint dimension < 7: {arr.shape}")

    return arr[:7].astype(np.float32)


class PiperRosBridge:
    def __init__(self, args):
        self.args = args

        self.front_img: Optional[np.ndarray] = None
        self.left_img: Optional[np.ndarray] = None
        self.right_img: Optional[np.ndarray] = None
        self.left_qpos: Optional[np.ndarray] = None
        self.right_qpos: Optional[np.ndarray] = None

        rospy.init_node("piper_lerobot_tcp_bridge", anonymous=True)

        rospy.Subscriber(args.front_camera_topic, Image, self._front_cb, queue_size=1)
        rospy.Subscriber(args.left_camera_topic, Image, self._left_img_cb, queue_size=1)
        rospy.Subscriber(args.right_camera_topic, Image, self._right_img_cb, queue_size=1)

        # JointState is the expected type. If your topic uses Float64MultiArray,
        # change this type here or remap the topic.
        rospy.Subscriber(args.left_joint_topic, JointState, self._left_joint_cb, queue_size=1)
        rospy.Subscriber(args.right_joint_topic, JointState, self._right_joint_cb, queue_size=1)

        self.left_action_pub = rospy.Publisher(
            args.left_action_topic, Float64MultiArray, queue_size=1
        )
        self.right_action_pub = rospy.Publisher(
            args.right_action_topic, Float64MultiArray, queue_size=1
        )

    def _front_cb(self, msg: Image):
        self.front_img = image_msg_to_numpy(msg)

    def _left_img_cb(self, msg: Image):
        self.left_img = image_msg_to_numpy(msg)

    def _right_img_cb(self, msg: Image):
        self.right_img = image_msg_to_numpy(msg)

    def _left_joint_cb(self, msg):
        self.left_qpos = extract_joint_7d(msg)

    def _right_joint_cb(self, msg):
        self.right_qpos = extract_joint_7d(msg)

    def ready(self) -> bool:
        return (
            self.front_img is not None
            and self.left_img is not None
            and self.right_img is not None
            and self.left_qpos is not None
            and self.right_qpos is not None
        )

    def wait_until_ready(self):
        print("[等待] 等待相机和机械臂状态 topic 数据...")
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and not self.ready():
            rate.sleep()
        print("[OK] 已收到真实机械臂数据")

    def build_observation(self) -> Dict:
        state = np.concatenate([self.left_qpos, self.right_qpos], axis=0).astype(np.float32)

        obs = {
            "task_instruction": self.args.task_instruction,
            "state": state,

            # Common names used by this project
            "images": {
                "front": self.front_img,
                "left_wrist": self.left_img,
                "right_wrist": self.right_img,
            },

            # Extra flattened keys for easier policy-server adaptation
            "observation.state": state,
            "observation.images.front": self.front_img,
            "observation.images.left_wrist": self.left_img,
            "observation.images.right_wrist": self.right_img,
        }
        return obs

    def publish_action(self, action: np.ndarray):
        if action.shape[0] < 14:
            raise ValueError(f"action dim must be >=14, got {action.shape}")

        left = action[:7].astype(float).tolist()
        right = action[7:14].astype(float).tolist()

        self.left_action_pub.publish(Float64MultiArray(data=left))
        self.right_action_pub.publish(Float64MultiArray(data=right))

    def run(self):
        print("=" * 80)
        print("[ROS-TCP Bridge] 双臂 Piper 真机推理桥接")
        print(f"[任务名] {self.args.task_instruction}")
        print(f"[服务器] {self.args.host}:{self.args.port}")
        print(f"[安全发布] {'开启，会发布到机械臂' if self.args.enable_publish else '关闭，只打印动作'}")
        print("=" * 80)

        self.wait_until_ready()

        sock = connect_with_retry(self.args.host, self.args.port, self.args.request_timeout_s)
        print("[OK] 已连接策略服务器")

        rate = rospy.Rate(self.args.publish_rate)
        step = 0

        while not rospy.is_shutdown():
            obs = self.build_observation()

            if step == 0:
                print("=" * 80)
                print("[当前真实输入]")
                print("front image shape:", obs["images"]["front"].shape)
                print("left image shape:", obs["images"]["left_wrist"].shape)
                print("right image shape:", obs["images"]["right_wrist"].shape)
                print("state shape:", obs["state"].shape)
                print("state:", np.round(obs["state"], 4).tolist())
                print("=" * 80)

            request = {
                "type": "inference",
                "step": step,
                "observation": obs,
            }

            send_obj(sock, request)
            response = recv_obj(sock)

            if not response.get("ok", False):
                print("[错误] 策略服务器返回失败:", response)
                break

            action = np.asarray(response["action"], dtype=np.float32).reshape(-1)
            print(f"[step {step:04d}] action dim={action.shape[0]}, action={np.round(action, 4).tolist()}")

            should_publish = self.args.enable_publish
            if self.args.max_publish_step > 0 and step >= self.args.max_publish_step:
                should_publish = False

            if should_publish:
                self.publish_action(action)
                print("[发布] 已发布 action 到机械臂控制话题")
            else:
                print("[安全模式] 已收到 action，但未发布到机械臂控制话题")

            step += 1

            if self.args.run_once:
                print("[完成] run_once=True，只运行一轮")
                break

            rate.sleep()

        try:
            send_obj(sock, {"type": "close"})
            sock.close()
        except Exception:
            pass


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--request_timeout_s", type=float, default=10.0)

    parser.add_argument("--task_instruction", default="diyao")
    parser.add_argument("--publish_rate", type=float, default=10.0)
    parser.add_argument("--max_publish_step", type=int, default=0)
    parser.add_argument("--enable_publish", action="store_true")
    parser.add_argument("--run_once", action="store_true")

    parser.add_argument("--front_camera_topic", default="/camera_f/color/image_raw")
    parser.add_argument("--left_camera_topic", default="/camera_l/color/image_raw")
    parser.add_argument("--right_camera_topic", default="/camera_r/color/image_raw")

    parser.add_argument("--left_joint_topic", default="/puppet/joint_left")
    parser.add_argument("--right_joint_topic", default="/puppet/joint_right")

    parser.add_argument("--left_action_topic", default="/puppet/action_left")
    parser.add_argument("--right_action_topic", default="/puppet/action_right")

    return parser.parse_args()


if __name__ == "__main__":
    PiperRosBridge(get_args()).run()
