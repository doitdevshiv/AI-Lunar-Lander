"""Watch a random LunarLander-v3 agent fail, inspect observations, and record a clip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from video_utils import OBSERVATION_LABELS, classify_outcome, save_clip


def print_observation_table(obs: np.ndarray, title: str) -> None:
    """Print the 8 observation values alongside their physical meanings."""
    print(f"\n=== {title} ===")
    print(f"{'#':<3} {'Field':<10} {'Meaning':<28} {'Value':>10}")
    print("-" * 56)
    for idx, ((field, meaning), val) in enumerate(zip(OBSERVATION_LABELS, obs), start=1):
        print(f"{idx:<3} {field:<10} {meaning:<28} {float(val):>10.4f}")


def run_random_baseline(
    episodes: int = 10,
    seed: int = 42,
    show_window: bool = False,
    clip_stem: Path = Path("clips/01_random_crash"),
) -> dict:
    """Evaluate a random policy and record the first episode as MP4 + GIF."""
    render_mode = "human" if show_window else "rgb_array"
    env = gym.make("LunarLander-v3", render_mode=render_mode)

    scores: list[float] = []
    lengths: list[int] = []
    outcomes: list[str] = []
    recorded_frames: list[np.ndarray] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        if ep == 0:
            print_observation_table(obs, "Episode 1 - Initial Observation (Frame 0)")

        ep_reward = 0.0
        steps = 0
        terminated = False
        truncated = False
        last_reward = 0.0
        mid_printed = False

        while not (terminated or truncated):
            if ep == 0 and not show_window:
                frame = env.render()
                if frame is not None:
                    recorded_frames.append(frame)

            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            last_reward = float(reward)
            ep_reward += last_reward
            steps += 1

            if ep == 0 and steps == 25 and not mid_printed:
                print_observation_table(obs, "Episode 1 - Mid-flight Observation (Frame 25)")
                mid_printed = True

        if ep == 0:
            if not show_window:
                frame = env.render()
                if frame is not None:
                    recorded_frames.append(frame)
            print_observation_table(obs, f"Episode 1 - Terminal Observation (Frame {steps})")

        outcome = classify_outcome(terminated, truncated, last_reward)
        scores.append(ep_reward)
        lengths.append(steps)
        outcomes.append(outcome)
        print(
            f"Random Episode {ep + 1:2d}/{episodes}: "
            f"score={ep_reward:8.2f}, steps={steps:4d}, outcome={outcome}"
        )

    env.close()

    if recorded_frames:
        mp4_path, gif_path = save_clip(recorded_frames, clip_stem, fps=50)
        print(f"\nSaved random crash clips: {mp4_path} and {gif_path}")

    summary = {
        "mode": "random",
        "episodes": episodes,
        "mean_raw_reward": float(np.mean(scores)),
        "std_raw_reward": float(np.std(scores)),
        "min_raw_reward": float(np.min(scores)),
        "max_raw_reward": float(np.max(scores)),
        "mean_length": float(np.mean(lengths)),
        "solved_rate": float(np.mean([s >= 200.0 for s in scores])),
        "outcomes": {
            "landed": outcomes.count("landed"),
            "crashed": outcomes.count("crashed"),
            "hovered": outcomes.count("hovered"),
        },
        "scores": [round(s, 3) for s in scores],
    }

    Path("outputs").mkdir(parents=True, exist_ok=True)
    Path("outputs/eval_random.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nRandom Summary ({episodes} episodes): "
        f"mean={summary['mean_raw_reward']:.2f} +/- {summary['std_raw_reward']:.2f}, "
        f"outcomes={summary['outcomes']}"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run random LunarLander-v3 agent.")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-window", action="store_true")
    args = parser.parse_args()
    run_random_baseline(episodes=args.episodes, seed=args.seed, show_window=args.show_window)
