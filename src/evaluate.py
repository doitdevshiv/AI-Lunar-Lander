"""Evaluate a trained PPO model on unwrapped LunarLander-v3 and record clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from video_utils import classify_outcome, save_clip
from wrappers import make_lunar_lander_env


def evaluate_model(
    mode: str,
    model_path: Path | None = None,
    episodes: int = 20,
    seed: int = 1000,
    record_clip_stem: Path | None = None,
    show_wrapped: bool = False,
    show_window: bool = False,
) -> dict:
    """Evaluate a saved PPO model with the reward wrapper OFF (and optionally ON)."""
    resolved_model = model_path or Path("models") / f"ppo_{mode}.zip"
    model = PPO.load(resolved_model, device="cpu")

    if show_window:
        render_mode = "human"
    elif record_clip_stem is not None:
        render_mode = "rgb_array"
    else:
        render_mode = None
    env = gym.make("LunarLander-v3", render_mode=render_mode)

    scores: list[float] = []
    lengths: list[int] = []
    outcomes: list[str] = []
    episode_frames: list[list[np.ndarray]] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        terminated = False
        truncated = False
        ep_reward = 0.0
        steps = 0
        last_reward = 0.0
        frames: list[np.ndarray] = []

        while not (terminated or truncated):
            if record_clip_stem is not None and not show_window:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            last_reward = float(reward)
            ep_reward += last_reward
            steps += 1

        if record_clip_stem is not None and not show_window:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            episode_frames.append(frames)

        outcome = classify_outcome(terminated, truncated, last_reward)
        scores.append(ep_reward)
        lengths.append(steps)
        outcomes.append(outcome)

    env.close()

    clip_files: dict[str, str] = {}
    if record_clip_stem is not None and episode_frames:
        # Pick representative episode: for hover_hack prefer a hovered episode,
        # otherwise pick the episode closest to the median score.
        if mode == "hover_hack" and "hovered" in outcomes:
            chosen_idx = outcomes.index("hovered")
        else:
            median_score = float(np.median(scores))
            chosen_idx = int(np.argmin([abs(s - median_score) for s in scores]))

        mp4_path, gif_path = save_clip(episode_frames[chosen_idx], record_clip_stem, fps=50)
        clip_files = {
            "mp4": str(mp4_path).replace("\\", "/"),
            "gif": str(gif_path).replace("\\", "/"),
            "recorded_episode_index": chosen_idx,
            "recorded_episode_score": round(scores[chosen_idx], 2),
            "recorded_episode_length": lengths[chosen_idx],
            "recorded_episode_outcome": outcomes[chosen_idx],
        }
        print(
            f"Recorded clip for {mode} (ep {chosen_idx + 1}, "
            f"score={scores[chosen_idx]:.2f}, outcome={outcomes[chosen_idx]}): "
            f"{mp4_path} & {gif_path}"
        )

    wrapped_mean: float | None = None
    if show_wrapped and mode != "baseline":
        w_env = make_lunar_lander_env(mode=mode, render_mode=None, seed=seed + 500)
        w_scores: list[float] = []
        for ep in range(min(10, episodes)):
            obs, _ = w_env.reset(seed=seed + 500 + ep)
            done = False
            total = 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, rew, term, trunc, _ = w_env.step(int(action))
                total += float(rew)
                done = term or trunc
            w_scores.append(total)
        w_env.close()
        wrapped_mean = float(np.mean(w_scores))

    summary = {
        "mode": mode,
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
        "mean_wrapped_reward": wrapped_mean,
        "scores": [round(s, 3) for s in scores],
        "clip": clip_files,
    }

    if not show_window:
        Path("outputs").mkdir(parents=True, exist_ok=True)
        out_path = Path("outputs") / f"eval_{mode}.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\nEvaluation [{mode}] (wrapper OFF, {episodes} episodes): "
        f"mean={summary['mean_raw_reward']:.2f} +/- {summary['std_raw_reward']:.2f} | "
        f"solved(>=200)={summary['solved_rate'] * 100:.0f}% | "
        f"mean_len={summary['mean_length']:.1f} | "
        f"outcomes={summary['outcomes']}"
    )
    if wrapped_mean is not None:
        print(f"  -> With training wrapper ON (10 eps): mean_wrapped_reward={wrapped_mean:.2f}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PPO on unwrapped LunarLander-v3.")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["baseline", "time_penalty", "hover_hack", "fixed_shaping"],
    )
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--clip-stem", type=Path, default=None)
    parser.add_argument("--show-wrapped", action="store_true")
    parser.add_argument("--show-window", action="store_true")
    args = parser.parse_args()
    evaluate_model(
        mode=args.mode,
        model_path=args.model_path,
        episodes=args.episodes,
        seed=args.seed,
        record_clip_stem=args.clip_stem,
        show_wrapped=args.show_wrapped,
        show_window=args.show_window,
    )
