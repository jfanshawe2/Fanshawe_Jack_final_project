"""Train the one-drone PPO policy (SPEC 7.3) and save the model and its learning curve.

    python train_ppo.py                     # 4M steps, 8 parallel environments, seed 0
    python train_ppo.py --steps 2e6 --seed 1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import load_results
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from drone.rl_env import W_YAW, DroneTrackEnv

ROOT = Path(__file__).resolve().parent


def make_env(rank, seed, randomize=False, history=1, yaw_weight=W_YAW, max_speed=2.5):
    def _init():
        env = DroneTrackEnv(randomize=randomize, history=history, yaw_weight=yaw_weight, max_speed=max_speed)
        env.reset(seed=seed * 1000 + rank)
        return env
    return _init


def plot_curve(log_dir, out, title="PPO learning curve"):
    df = load_results(str(log_dir))
    steps, ret = np.cumsum(df["l"].values) * 1, df["r"].values
    k = max(1, len(ret) // 200)
    smooth = np.convolve(ret, np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(steps, ret, color="0.85", lw=0.5, label="episode return")
    ax.plot(steps[k - 1:], smooth, color="#1B998B", lw=2, label=f"moving average ({k} episodes)")
    ax.set(xlabel="policy steps (all environments)", ylabel="episode return",
           title=title)
    ax.legend(); fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=float, default=4e6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--out", default="models/ppo_one_drone.zip")
    ap.add_argument("--randomize", action="store_true", help="many drones: random faults each episode (SPEC 8.4)")
    ap.add_argument("--history", type=int, default=1, help="memory: stack this many observations (SPEC 8.4)")
    ap.add_argument("--net", type=int, default=128, help="hidden units per layer")
    ap.add_argument("--logs", default="ppo_logs")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--init", default=None, help="fine-tune: start from this model's weights (SPEC 10.6)")
    ap.add_argument("--max-speed", type=float, default=2.5, help="training mission speed cap (SPEC 10.6)")
    ap.add_argument("--yaw-weight", type=float, default=W_YAW, help="heading reward weight w_psi (SPEC 7.6)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    # training logs are written continuously, so they live outside OneDrive (it timed out mid-training, DEV_LOG F6)
    log_dir = Path.home() / ".cache" / "fanshawe_final" / args.logs
    log_dir.mkdir(parents=True, exist_ok=True)
    venv = VecMonitor(SubprocVecEnv([make_env(i, args.seed, args.randomize, args.history, args.yaw_weight, args.max_speed) for i in range(args.envs)]),
                      str(log_dir / "monitor"))
    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=args.batch, n_epochs=args.epochs, learning_rate=args.lr,
                gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=dict(pi=[args.net] * 2, vf=[args.net] * 2), log_std_init=-0.5),
                seed=args.seed, device="cpu", verbose=1)
    if args.init:  # same architecture: copy the trained weights, keep this run's optimiser settings
        model.policy.load_state_dict(PPO.load(str(ROOT / args.init), device="cpu").policy.state_dict())
    model.learn(total_timesteps=int(args.steps))
    out = ROOT / args.out
    out.parent.mkdir(exist_ok=True)
    model.save(str(out))
    venv.close()
    curve = ROOT / "results" / f"{Path(args.out).stem}_learning_curve.png"
    plot_curve(log_dir, curve, f"PPO learning curve: {Path(args.out).stem} (random missions)")
    print(f"saved {out} and {curve}")


if __name__ == "__main__":
    main()
