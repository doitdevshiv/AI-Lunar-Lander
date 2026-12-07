"""Custom Gymnasium reward-shaping wrappers for LunarLander-v3."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np


class RawRewardTrackerWrapper(gym.Wrapper):
    """Records per-episode raw (unwrapped) reward and step count in info.

    Place this wrapper *below* any custom reward-shaping wrappers so that
    `info["episode_raw_reward"]` reflects the true built-in LunarLander-v3 score.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._raw_return = 0.0
        self._steps = 0

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        self._raw_return = 0.0
        self._steps = 0
        return self.env.reset(**kwargs)

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(reward)
        self._raw_return += raw_reward
        self._steps += 1
        info = dict(info)
        info["raw_reward"] = raw_reward
        if terminated or truncated:
            info["episode_raw_reward"] = self._raw_return
            info["episode_steps"] = self._steps
        return obs, raw_reward, terminated, truncated, info


class TimePenaltyWrapper(gym.Wrapper):
    """Adds a small per-frame time fee to discourage lingering."""

    def __init__(self, env: gym.Env, penalty_per_step: float = 0.05) -> None:
        super().__init__(env)
        self.penalty_per_step = penalty_per_step

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        shaped_reward = float(reward) - self.penalty_per_step
        return obs, shaped_reward, terminated, truncated, info


class HoverHackWrapper(gym.Wrapper):
    """Deliberately flawed reward rule that induces hover reward-hacking.

    Grants +bonus_per_step (default +1.0) on every frame where the lander is
    upright (|angle| < max_tilt) and slow (speed < max_speed). Because landing
    terminates the episode and stops the stream of bonuses, an agent can earn
    up to ~1,000 points simply by hovering in mid-air until truncation.
    """

    def __init__(
        self,
        env: gym.Env,
        bonus_per_step: float = 1.0,
        max_tilt: float = 0.25,
        max_speed: float = 0.45,
    ) -> None:
        super().__init__(env)
        self.bonus_per_step = bonus_per_step
        self.max_tilt = max_tilt
        self.max_speed = max_speed

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        shaped_reward = float(reward)
        speed = math.hypot(float(obs[2]), float(obs[3]))
        tilt = abs(float(obs[4]))
        if not terminated and tilt < self.max_tilt and speed < self.max_speed:
            shaped_reward += self.bonus_per_step
        return obs, shaped_reward, terminated, truncated, info


class FixedShapingWrapper(gym.Wrapper):
    """Fixes the hover-hack using delta-potential shaping plus a time fee.

    Instead of paying +1 every frame for *being* upright and slow, this wrapper
    pays only for *improvement* in a bounded upright-and-slow potential
    Phi(s') - Phi(s), and deducts a small per-frame time fee. Hovering in place
    yields zero net shaping bonus while steadily paying the time and fuel fees.
    """

    def __init__(
        self,
        env: gym.Env,
        potential_scale: float = 15.0,
        time_penalty: float = 0.05,
        max_tilt: float = 0.25,
        max_speed: float = 0.45,
    ) -> None:
        super().__init__(env)
        self.potential_scale = potential_scale
        self.time_penalty = time_penalty
        self.max_tilt = max_tilt
        self.max_speed = max_speed
        self._prev_phi: float | None = None

    def _potential(self, obs: np.ndarray) -> float:
        tilt = abs(float(obs[4]))
        speed = math.hypot(float(obs[2]), float(obs[3]))
        upright_score = max(0.0, 1.0 - tilt / self.max_tilt)
        slow_score = max(0.0, 1.0 - speed / self.max_speed)
        return self.potential_scale * (upright_score * slow_score)

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._prev_phi = self._potential(obs)
        return obs, info

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        phi = self._potential(obs)
        delta_phi = 0.0 if self._prev_phi is None else (phi - self._prev_phi)
        self._prev_phi = phi
        shaped_reward = float(reward) + delta_phi - self.time_penalty
        return obs, shaped_reward, terminated, truncated, info


def make_lunar_lander_env(
    mode: str = "baseline",
    render_mode: str | None = None,
    seed: int | None = None,
) -> gym.Env:
    """Create a LunarLander-v3 environment with the requested reward wrapper."""
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    if seed is not None:
        env.reset(seed=seed)

    env = RawRewardTrackerWrapper(env)
    if mode == "baseline":
        return env
    if mode == "time_penalty":
        return TimePenaltyWrapper(env, penalty_per_step=0.05)
    if mode == "hover_hack":
        return HoverHackWrapper(env, bonus_per_step=1.0, max_tilt=0.25, max_speed=0.45)
    if mode == "fixed_shaping":
        return FixedShapingWrapper(env, potential_scale=15.0, time_penalty=0.05)
    raise ValueError(
        f"Unknown mode {mode!r}. Expected one of: "
        "'baseline', 'time_penalty', 'hover_hack', 'fixed_shaping'."
    )
