#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Send one dummy observation to policy server.
Useful for testing TCP communication before starting ROS.
"""

import argparse
import numpy as np

from common_tcp import connect_with_retry, send_obj, recv_obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--task_instruction", default="diyao")
    args = parser.parse_args()

    obs = {
        "task_instruction": args.task_instruction,
        "state": np.zeros((14,), dtype=np.float32),
        "images": {
            "front": np.zeros((480, 640, 3), dtype=np.uint8),
            "left_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
            "right_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
        },
    }

    sock = connect_with_retry(args.host, args.port, timeout_s=10.0)
    send_obj(sock, {"type": "inference", "step": 0, "observation": obs})
    resp = recv_obj(sock)
    print(resp)
    send_obj(sock, {"type": "close"})
    sock.close()


if __name__ == "__main__":
    main()
