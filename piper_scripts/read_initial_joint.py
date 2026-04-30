#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Read current dual-arm joint state once and print 14-D qpos.
"""

import argparse
import numpy as np

import rospy
from sensor_msgs.msg import JointState


def extract_7d(msg):
    arr = np.asarray(msg.position, dtype=np.float32)
    if arr.shape[0] < 7:
        raise ValueError(f"joint dim < 7: {arr.shape}")
    return arr[:7]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left_joint_topic", default="/puppet/joint_left")
    parser.add_argument("--right_joint_topic", default="/puppet/joint_right")
    args = parser.parse_args()

    rospy.init_node("read_piper_initial_joint", anonymous=True)

    print("[等待] left:", args.left_joint_topic)
    left_msg = rospy.wait_for_message(args.left_joint_topic, JointState, timeout=10.0)

    print("[等待] right:", args.right_joint_topic)
    right_msg = rospy.wait_for_message(args.right_joint_topic, JointState, timeout=10.0)

    left = extract_7d(left_msg)
    right = extract_7d(right_msg)
    qpos = np.concatenate([left, right], axis=0)

    print("left_action =", np.round(left, 4).tolist())
    print("right_action =", np.round(right, 4).tolist())
    print("qpos_14d =", np.round(qpos, 4).tolist())


if __name__ == "__main__":
    main()
