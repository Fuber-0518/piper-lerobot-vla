# System Architecture

## Goal

The goal is to build a reusable real-robot inference system for a dual-arm Piper robot.

The main design choice is to separate robot I/O and policy inference.

## Components

### 1. ROS bridge

`piper_scripts/ros_piper_bridge.py`

Responsibilities:

- subscribe to camera topics
- subscribe to left/right robot joint topics
- build an observation dictionary
- send observation to the policy server
- receive model action
- optionally publish action to robot topics

### 2. Policy server

`piper_scripts/lerobot_policy_server.py`

Responsibilities:

- load a trained LeRobot policy
- receive observations through TCP
- run model inference
- return 14-D action

### 3. Dataset tools

`dataset_tools/`

Responsibilities:

- convert HDF5 demonstration data to LeRobot dataset format
- check whether dataset metadata files exist

## Why TCP separation?

Different policies may use different Python environments, CUDA versions, and LeRobot versions.

TCP separation allows:

- ROS bridge runs in a ROS-compatible environment
- policy server runs in a model-compatible environment
- robot I/O code can be reused for different policies
