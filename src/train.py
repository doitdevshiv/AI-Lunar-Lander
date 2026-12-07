"""Train PPO on LunarLander-v3 under baseline or custom reward-shaping modes."""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from wrappers import make_lunar_lander_env


class RewardHistoryCallback(BaseCallback):
    """Logs shaped and raw (unwrapped) episode returns throughout training."""

    def __init__(self, log_interval_steps: int = 20_000, verbose: int = 1) -> None:
        super().__init__(verbose=verbose)
        self.log_interval_steps = log_interval_steps
        self._last_logged_step = 0
        self._shaped_window: deque[float] = deque(maxlen=100)
        self._raw_window: deque[float] = deque(maxlen=100)
        self._len_window: deque[int] = deque(maxlen=100)
        self.history: list[dict[str, float | int]] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ep_info = info.get("episode")
            if ep_info is not None:
                shaped = float(ep_info["r"])
                length = int(ep_info["l"])
                raw = float(info.get("episode_raw_reward", shaped))
                self._shaped_window.append(shaped)
                self._raw_window.append(raw)
                self._len_window.append(length)

        if (
            self.num_timesteps - self._last_logged_step >= self.log_interval_steps
            and len(self._shaped_window) > 0
        ):
            self._last_logged_step = self.num_timesteps
            entry = {
                "timesteps": int(self.num_timesteps),
                "shaped_rew_mean": float(np.mean(self._shaped_window)),
                "raw_rew_mean": float(np.mean(self._raw_window)),
                "ep_len_mean": float(np.mean(self._len_window)),
            }
            self.history.append(entry)
            if self.verbose:
                print(
                    f"[step {entry['timesteps']:7d}] "
                    f"shaped_ep_rew_mean={entry['shaped_rew_mean']:7.2f} | "
                    f"raw_ep_rew_mean={entry['raw_rew_mean']:7.2f} | "
                    f"ep_len_mean={entry['ep_len_mean']:6.1f}",
                    flush=True,
                )
        return True


def train_ppo(
    mode: str = "baseline",
    timesteps: int = 400_000,
    n_envs: int = 8,
    seed: int = 42,
    verbose: int = 0,
    num_threads: int = 1,
    resume: bool = False,
) -> Path:
    """Train a PPO MlpPolicy agent for the given reward mode and save model + logs."""
    torch.set_num_threads(num_threads)
    models_dir = Path("models")
    outputs_dir = Path("outputs")
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"ppo_{mode}.zip"
    history_path = outputs_dir / f"history_{mode}.json"

    print(
        f"\n=== Training PPO (mode={mode}, timesteps={timesteps}, seed={seed}, "
        f"threads={num_threads}, resume={resume}) ===",
        flush=True,
    )

    def make_env_fn(rank: int):
        def _init():
            env = make_lunar_lander_env(mode=mode, render_mode=None, seed=seed + rank)
            return Monitor(env)

        return _init

    vec_env = DummyVecEnv([make_env_fn(i) for i in range(n_envs)])

    prior_history: list[dict[str, float | int]] = []
    prior_elapsed = 0.0
    prior_timesteps = 0
    if resume and model_path.exists():
        model = PPO.load(model_path, env=vec_env, device="cpu")
        if history_path.exists():
            prev = json.loads(history_path.read_text(encoding="utf-8"))
            prior_history = prev.get("history", [])
            prior_elapsed = float(prev.get("elapsed_seconds", 0.0))
            prior_timesteps = int(prev.get("timesteps", 0))
    else:
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=64,
            n_epochs=4,
            gamma=0.999,
            gae_lambda=0.98,
            ent_coef=0.01,
            seed=seed,
            device="cpu",
            verbose=verbose,
        )

    callback = RewardHistoryCallback(log_interval_steps=20_000, verbose=1)
    if prior_history:
        callback._last_logged_step = int(prior_history[-1]["timesteps"])
    start = time.perf_counter()
    model.learn(
        total_timesteps=timesteps,
        callback=callback,
        reset_num_timesteps=not (resume and model_path.exists()),
    )
    elapsed = time.perf_counter() - start

    model.save(model_path)
    vec_env.close()

    history_payload = {
        "mode": mode,
        "timesteps": prior_timesteps + timesteps if resume else timesteps,
        "seed": seed,
        "n_envs": n_envs,
        "elapsed_seconds": round(prior_elapsed + elapsed, 2),
        "history": prior_history + callback.history,
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    print(
        f"Finished mode={mode} in {elapsed:.1f}s -> saved {model_path} and {history_path}",
        flush=True,
    )
    return model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander-v3.")
    parser.add_argument(
        "--mode",
        type=str,
        default="baseline",
        choices=["baseline", "time_penalty", "hover_hack", "fixed_shaping"],
    )
    parser.add_argument("--timesteps", type=int, default=400_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_ppo(
        mode=args.mode,
        timesteps=args.timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        verbose=args.verbose,
        num_threads=args.threads,
        resume=args.resume,
    )
