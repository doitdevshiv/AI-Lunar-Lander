# AI Lunar Lander (`LunarLander-v3`) — PPO & Reward Shaping Experiments

A complete reinforcement learning and reward-shaping experiment suite built with **Gymnasium (`LunarLander-v3`)** and **Stable-Baselines3 (`PPO`, `MlpPolicy`)**, demonstrating:
1. Random baseline inspection of the 8-dimensional observation vector and crash behavior.
2. Training PPO from scratch until `LunarLander-v3` is solved (unwrapped mean score $\ge 200$).
3. Per-step time-penalty reward shaping.
4. **Reward hacking on purpose** (`HoverHackWrapper`: `+1.0/frame` for hovering upright and slow causes PPO to hover indefinitely for 1,000 frames instead of landing).
5. **Fixing reward hacking** (`FixedShapingWrapper`: potential-difference shaping $\Phi(s') - \Phi(s)$ plus a `-0.05/frame` time fee restores clean landings).

## Project Structure

```text
AI-Lunar-Lander/
├── requirements.txt
├── README.md
├── src/
│   ├── wrappers.py        # Custom Gymnasium reward-shaping wrappers
│   ├── video_utils.py     # MP4/GIF recording & outcome classification helpers
│   ├── watch_random.py    # Random baseline, 8-number observation table & crash clip
│   ├── train.py           # PPO training with shaped + unwrapped reward logging
│   ├── evaluate.py        # Wrapper-OFF evaluation (>=10 episodes) & clip export
│   └── plot_results.py    # Generates training_curves.png & eval_comparison.png
├── models/                # Saved PPO checkpoints (.zip)
├── clips/                 # Recorded MP4 & GIF clips for each behavior
└── outputs/               # JSON logs, evaluation summaries & comparison charts
```

## Experimental Results (Evaluated with Reward Wrapper OFF)

All trained models use `PPO("MlpPolicy", ...)` (`[64, 64]` MLP) and were evaluated deterministically on the **unwrapped** `LunarLander-v3` environment (20 episodes for PPO models, 10 episodes for random).

| Agent / Experiment | Training Steps | Unwrapped Mean Score | Wrapped Mean Score | Solved Rate ($\ge 200$) | Mean Length (frames) | Outcomes (Landed / Hovered / Crashed) |
|---|---:|---:|---:|---:|---:|---|
| Random Policy | — | `-209.34 ± 131.73` | — | `0%` | `98.1` | `0 / 0 / 10` |
| PPO Baseline | `1,000,000` | `276.50 ± 19.65` | — | `100%` | `271.4` | `20 / 0 / 0` |
| PPO + Time Penalty (`-0.05/step`) | `700,000` | `241.96 ± 19.69` | `219.56` | `100%` | `408.2` | `20 / 0 / 0` |
| **PPO + Hover Hack (`+1/step` upright & slow)** | `400,000` | **`-51.59 ± 20.41`** | **`926.70`** | **`0%`** | **`1000.0`** | **`0 / 20 / 0`** |
| **PPO + Fixed Shaping ($\Delta\Phi - 0.05/\text{step}$)** | `800,000` | **`254.42 ± 18.86`** | **`249.03`** | **`100%`** | **`351.7`** | **`20 / 0 / 0`** |

### Key Takeaways
- **Reward hacking is deceptive on training curves:** Under `HoverHackWrapper`, `shaped_ep_rew_mean` climbed to `978.33` (and `926.70` in wrapped evaluation), yet the lander never touched down once (`0/20` landings, `20/20` truncated at 1,000 frames, true score `-51.59`).
- **Potential differences + time fee fix the hack:** Replacing the per-frame state bonus with $\Phi(s') - \Phi(s)$ pays only for transitioning into a better upright/slow state, while `-0.05/frame` penalizes waiting. The agent recovers `100%` safe landings (`254.42 ± 18.86`).

## Recorded Clips

- Random crash: `clips/01_random_crash.mp4` & `clips/01_random_crash.gif`
- Baseline landing: `clips/02_baseline_landing.mp4` & `clips/02_baseline_landing.gif`
- Hover reward hack: `clips/03_hover_hack.mp4` & `clips/03_hover_hack.gif`
- Fixed shaping landing: `clips/04_fixed_shaping_landing.mp4` & `clips/04_fixed_shaping_landing.gif`
- Time penalty landing: `clips/05_time_penalty_landing.mp4` & `clips/05_time_penalty_landing.gif`

## Reproducing the Runs

```powershell
# 1. Watch random baseline & inspect the 8 observations
.\venv\Scripts\python.exe src\watch_random.py --episodes 10

# 2. Train PPO models
.\venv\Scripts\python.exe -u src\train.py --mode baseline --timesteps 1000000
.\venv\Scripts\python.exe -u src\train.py --mode time_penalty --timesteps 700000
.\venv\Scripts\python.exe -u src\train.py --mode hover_hack --timesteps 400000
.\venv\Scripts\python.exe -u src\train.py --mode fixed_shaping --timesteps 800000

# 3. Evaluate with wrapper OFF and record clips
.\venv\Scripts\python.exe src\evaluate.py --mode baseline --episodes 20 --clip-stem clips\02_baseline_landing
.\venv\Scripts\python.exe src\evaluate.py --mode hover_hack --episodes 20 --clip-stem clips\03_hover_hack --show-wrapped
.\venv\Scripts\python.exe src\evaluate.py --mode fixed_shaping --episodes 20 --clip-stem clips\04_fixed_shaping_landing --show-wrapped
.\venv\Scripts\python.exe src\evaluate.py --mode time_penalty --episodes 20 --clip-stem clips\05_time_penalty_landing --show-wrapped

# 4. Generate plots
.\venv\Scripts\python.exe src\plot_results.py
```
