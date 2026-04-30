#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TCP policy server for LeRobot-style policies.

The server receives observation dictionaries from ros_piper_bridge.py and returns
a 14-D action.

Because different LeRobot versions use slightly different APIs, this file tries
several loading/inference patterns. If loading fails and --allow_dummy_policy is
set, it returns zero actions for safe pipeline testing.
"""

import argparse
import socket
import traceback
from typing import Any, Dict, Optional

import numpy as np

from common_tcp import send_obj, recv_obj


class DummyPolicy:
    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def select_action(self, observation: Dict[str, Any]) -> np.ndarray:
        return np.zeros((self.action_dim,), dtype=np.float32)


def try_import_torch():
    try:
        import torch
        return torch
    except Exception:
        return None


def numpy_to_torch_observation(obs: Dict[str, Any], device: str) -> Dict[str, Any]:
    """
    Convert bridge observation to a torch dictionary.

    You may need to rename keys according to your trained policy's dataset features.
    This default mapping is intentionally explicit and easy to modify.
    """
    torch = try_import_torch()
    if torch is None:
        return obs

    out = {}

    state = obs.get("state", obs.get("observation.state"))
    if state is not None:
        out["observation.state"] = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

    images = obs.get("images", {})
    key_map = {
        "front": "observation.images.front",
        "left_wrist": "observation.images.left_wrist",
        "right_wrist": "observation.images.right_wrist",
    }

    for short_key, lerobot_key in key_map.items():
        img = images.get(short_key, obs.get(lerobot_key))
        if img is None:
            continue

        arr = np.asarray(img)
        # HWC uint8 -> BCHW float [0,1]
        tensor = torch.as_tensor(arr, dtype=torch.float32, device=device)
        if tensor.ndim == 3:
            tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = tensor / 255.0
        out[lerobot_key] = tensor

    task = obs.get("task_instruction", "")
    if task:
        # Some VLA policies expect a language/task field.
        out["task"] = [task]
        out["task_instruction"] = [task]

    return out


def load_lerobot_policy(policy_path: str, device: str):
    """
    Try several LeRobot policy loading APIs.

    If your local LeRobot version has a different API, modify this function only.
    """
    errors = []

    # Pattern 1: PreTrainedPolicy.from_pretrained
    try:
        from lerobot.common.policies.pretrained import PreTrainedPolicy
        policy = PreTrainedPolicy.from_pretrained(policy_path)
        if hasattr(policy, "to"):
            policy.to(device)
        if hasattr(policy, "eval"):
            policy.eval()
        return policy
    except Exception as exc:
        errors.append(("lerobot.common.policies.pretrained.PreTrainedPolicy", repr(exc)))

    # Pattern 2: AutoPolicy
    try:
        from lerobot.policies.factory import make_policy
        policy = make_policy(policy_path)
        if hasattr(policy, "to"):
            policy.to(device)
        if hasattr(policy, "eval"):
            policy.eval()
        return policy
    except Exception as exc:
        errors.append(("lerobot.policies.factory.make_policy", repr(exc)))

    # Pattern 3: torch.load fallback
    try:
        import torch
        policy = torch.load(policy_path, map_location=device)
        if hasattr(policy, "to"):
            policy.to(device)
        if hasattr(policy, "eval"):
            policy.eval()
        return policy
    except Exception as exc:
        errors.append(("torch.load", repr(exc)))

    msg = "\n".join([f"- {name}: {err}" for name, err in errors])
    raise RuntimeError(f"Failed to load policy from {policy_path}\n{msg}")


def infer_action(policy, raw_obs: Dict[str, Any], device: str, action_dim: int) -> np.ndarray:
    torch = try_import_torch()
    model_obs = numpy_to_torch_observation(raw_obs, device)

    if torch is not None:
        with torch.no_grad():
            if hasattr(policy, "select_action"):
                action = policy.select_action(model_obs)
            elif hasattr(policy, "predict_action"):
                action = policy.predict_action(model_obs)
            elif callable(policy):
                action = policy(model_obs)
            else:
                raise RuntimeError("Policy has no select_action / predict_action / __call__")
    else:
        action = policy.select_action(model_obs)

    if isinstance(action, dict):
        for k in ["action", "actions", "pred_action"]:
            if k in action:
                action = action[k]
                break

    if torch is not None and hasattr(action, "detach"):
        action = action.detach().cpu().numpy()

    action = np.asarray(action, dtype=np.float32)

    # Remove batch/action-step dimensions conservatively.
    while action.ndim > 1:
        action = action[0]

    action = action.reshape(-1)

    if action.shape[0] < action_dim:
        padded = np.zeros((action_dim,), dtype=np.float32)
        padded[: action.shape[0]] = action
        action = padded
    elif action.shape[0] > action_dim:
        action = action[:action_dim]

    return action.astype(np.float32)


def run_server(args):
    print("=" * 80)
    print("[策略服务器] LeRobot TCP Policy Server")
    print(f"[模型路径] {args.policy_path}")
    print(f"[设备] {args.device}")
    print(f"[监听] {args.host}:{args.port}")
    print(f"[任务名] {args.task_instruction}")
    print("=" * 80)

    try:
        policy = load_lerobot_policy(args.policy_path, args.device)
        print("[策略服务器] 已加载 LeRobot 策略模型")
    except Exception:
        print("[策略服务器] 模型加载失败")
        traceback.print_exc()
        if args.allow_dummy_policy:
            print("[策略服务器] 使用 DummyPolicy 返回零动作，用于测试通信链路")
            policy = DummyPolicy(args.action_dim)
        else:
            raise

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(1)

    print("[策略服务器] 等待 ROS bridge 连接...")

    while True:
        conn, addr = server.accept()
        print(f"[策略服务器] 已连接: {addr}")

        try:
            while True:
                req = recv_obj(conn)

                if req.get("type") == "close":
                    print("[策略服务器] 客户端关闭连接")
                    break

                obs = req.get("observation", {})
                if args.task_instruction:
                    obs["task_instruction"] = args.task_instruction

                action = infer_action(policy, obs, args.device, args.action_dim)

                resp = {
                    "ok": True,
                    "action": action,
                    "action_dim": int(action.shape[0]),
                }
                send_obj(conn, resp)

        except Exception as exc:
            print("[策略服务器] 推理或通信错误:", repr(exc))
            traceback.print_exc()
            try:
                send_obj(conn, {"ok": False, "error": repr(exc)})
            except Exception:
                pass
        finally:
            conn.close()
            print("[策略服务器] 连接已关闭，继续等待下一次连接")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_path", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task_instruction", default="")
    parser.add_argument("--action_dim", type=int, default=14)
    parser.add_argument("--allow_dummy_policy", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_server(get_args())
