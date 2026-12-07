"""Generate training-curve and evaluation comparison charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODE_LABELS = {
    "random": "Random Policy",
    "baseline": "PPO Baseline",
    "time_penalty": "PPO + Time Penalty (-0.05/step)",
    "hover_hack": "PPO + Hover Hack (+1/step upright & slow)",
    "fixed_shaping": "PPO + Fixed Shaping (Delta Phi - 0.05/step)",
}


def plot_training_curves(outputs_dir: Path = Path("outputs")) -> Path | None:
    """Plot shaped vs unwrapped rolling episode rewards over training steps."""
    modes = ["baseline", "time_penalty", "hover_hack", "fixed_shaping"]
    histories = {}
    for mode in modes:
        path = outputs_dir / f"history_{mode}.json"
        if path.exists():
            histories[mode] = json.loads(path.read_text(encoding="utf-8"))

    if not histories:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)

    for mode, data in histories.items():
        pts = data["history"]
        steps = [p["timesteps"] / 1000.0 for p in pts]
        shaped = [p["shaped_rew_mean"] for p in pts]
        raw = [p["raw_rew_mean"] for p in pts]
        label = MODE_LABELS.get(mode, mode)
        axes[0].plot(steps, shaped, marker="o", markersize=3, linewidth=2, label=label)
        axes[1].plot(steps, raw, marker="o", markersize=3, linewidth=2, label=label)

    for ax, title in [
        (axes[0], "Training Return (Shaped Reward Seen by PPO)"),
        (axes[1], "True LunarLander-v3 Return (Unwrapped Score)"),
    ]:
        ax.axhline(200.0, color="green", linestyle="--", linewidth=1.3, label="Solved threshold (200)")
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Timesteps (thousands)")
        ax.set_ylabel("Mean Episode Return (rolling 100)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    fig.tight_layout()
    out_path = outputs_dir / "training_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def plot_eval_comparison(outputs_dir: Path = Path("outputs")) -> Path | None:
    """Plot unwrapped evaluation scores and episode outcomes across all agents."""
    modes = ["random", "baseline", "time_penalty", "hover_hack", "fixed_shaping"]
    evals = []
    for mode in modes:
        path = outputs_dir / f"eval_{mode}.json"
        if path.exists():
            evals.append(json.loads(path.read_text(encoding="utf-8")))

    if not evals:
        return None

    labels = [MODE_LABELS.get(e["mode"], e["mode"]) for e in evals]
    means = [e["mean_raw_reward"] for e in evals]
    stds = [e["std_raw_reward"] for e in evals]
    landed = [e["outcomes"]["landed"] / e["episodes"] * 100 for e in evals]
    hovered = [e["outcomes"]["hovered"] / e["episodes"] * 100 for e in evals]
    crashed = [e["outcomes"]["crashed"] / e["episodes"] * 100 for e in evals]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)
    x = np.arange(len(labels))

    colors = ["#7f8c8d", "#2980b9", "#16a085", "#e67e22", "#27ae60"][: len(labels)]
    bars = axes[0].bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.9)
    axes[0].axhline(200.0, color="green", linestyle="--", linewidth=1.3, label="Solved (200)")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Unwrapped Mean Episode Score")
    axes[0].set_title("Evaluation with Reward Wrapper OFF", fontsize=11, fontweight="bold")
    axes[0].set_ylim(-380, 355)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper left")
    for bar, mean, std in zip(bars, means, stds):
        y_pos = mean + std + 10 if mean >= 0 else mean - std - 10
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{mean:.1f}",
            ha="center",
            va="bottom" if mean >= 0 else "top",
            fontsize=8.5,
            fontweight="bold",
        )

    axes[1].bar(x, landed, color="#27ae60", label="Landed safely")
    axes[1].bar(x, hovered, bottom=landed, color="#f39c12", label="Hovered (1000-step cutoff)")
    bottom_crash = [l + h for l, h in zip(landed, hovered)]
    axes[1].bar(x, crashed, bottom=bottom_crash, color="#c0392b", label="Crashed")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Percentage of Episodes (%)")
    axes[1].set_ylim(0, 128)
    axes[1].set_title("Episode Outcome Breakdown", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8, loc="upper center", ncol=3)

    fig.tight_layout()
    out_path = outputs_dir / "eval_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


if __name__ == "__main__":
    plot_training_curves()
    plot_eval_comparison()
