"""Video/GIF export and episode outcome helpers for LunarLander-v3."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import imageio.v2 as imageio
import numpy as np


OBSERVATION_LABELS = [
    ("x_pos", "left / right of the pad"),
    ("y_pos", "height above the pad"),
    ("x_vel", "sideways speed"),
    ("y_vel", "up / down speed"),
    ("angle", "tilt (in radians)"),
    ("ang_vel", "how fast it is spinning"),
    ("left_leg", "left leg on the ground"),
    ("right_leg", "right leg on the ground"),
]


def classify_outcome(
    terminated: bool,
    truncated: bool,
    last_raw_reward: float,
) -> str:
    """Classify a LunarLander-v3 episode outcome from terminal flags and reward."""
    if truncated and not terminated:
        return "hovered"
    if terminated and last_raw_reward >= 99.0:
        return "landed"
    return "crashed"


def save_clip(
    frames: Iterable[np.ndarray],
    stem_path: str | Path,
    fps: int = 50,
    gif_stride: int = 2,
) -> tuple[Path, Path]:
    """Save RGB frames to both MP4 and GIF files."""
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("Cannot save an empty frame sequence.")

    stem = Path(stem_path)
    stem.parent.mkdir(parents=True, exist_ok=True)
    mp4_path = stem.with_suffix(".mp4")
    gif_path = stem.with_suffix(".gif")

    imageio.mimsave(mp4_path, frame_list, fps=fps)
    gif_frames = frame_list[::gif_stride] if gif_stride > 1 else frame_list
    gif_fps = max(1, fps // gif_stride)
    imageio.mimsave(gif_path, gif_frames, fps=gif_fps, loop=0)
    return mp4_path, gif_path
