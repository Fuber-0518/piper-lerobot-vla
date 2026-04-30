#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Length-prefixed TCP helpers.

This module uses pickle for local trusted communication between:
- ros_piper_bridge.py
- lerobot_policy_server.py

Do not expose this TCP server to the public internet.
"""

import pickle
import socket
import struct
from typing import Any


_HEADER_STRUCT = struct.Struct("!Q")  # unsigned long long, network byte order


def send_obj(sock: socket.socket, obj: Any) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(_HEADER_STRUCT.pack(len(data)))
    sock.sendall(data)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed while receiving data")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_obj(sock: socket.socket) -> Any:
    header = recv_exact(sock, _HEADER_STRUCT.size)
    (size,) = _HEADER_STRUCT.unpack(header)
    data = recv_exact(sock, size)
    return pickle.loads(data)


def connect_with_retry(host: str, port: int, timeout_s: float = 5.0) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    sock.connect((host, port))
    return sock
