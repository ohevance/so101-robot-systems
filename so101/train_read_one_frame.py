"""Runs on the training server after the dataset was uploaded: loads it with LeRobot and decodes frames.

Reads the first and the last frame, so that the first and the last video file are both decoded once. A failure
here (a missing file, a video the server cannot decode) would otherwise stop the training at its first step.
"""

import sys
import time

from lerobot.datasets.lerobot_dataset import LeRobotDataset

started = time.monotonic()
dataset = LeRobotDataset(sys.argv[1], root=sys.argv[2])
first_frame = dataset[0]
last_frame = dataset[len(dataset) - 1]
image_shapes = {
    name: tuple(value.shape) for name, value in first_frame.items() if "images" in name and hasattr(value, "shape")
}
print(
    "RESULT read_one_frame ok",
    "frames",
    dataset.num_frames,
    "episodes",
    dataset.num_episodes,
    "fps",
    dataset.fps,
    "images",
    image_shapes,
    "state",
    tuple(first_frame["observation.state"].shape),
    "action",
    tuple(last_frame["action"].shape),
    "seconds",
    round(time.monotonic() - started, 1),
)
