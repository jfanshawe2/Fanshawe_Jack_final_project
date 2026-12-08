"""Judge a PPO policy on the random evaluation missions only (SPEC 7.6 iteration rule; the course stays held out).

    python eval_ppo.py models/ppo_one_drone.zip
    python eval_ppo.py models/ppo_memory.zip --history 25 --faults    # also with random faults (as in training)

Prints successes out of 10 (seeds 1000-1009, P6) and the mean and max |heading| over all policy steps.
Heading and RMS error are what the policy observed (delayed under sensor delay), sampled at 50 Hz and cut short
for crashed episodes; on nominal missions (the ones the SPEC 7.6 rules use) they equal the true values.
"""
import argparse

import numpy as np
from stable_baselines3 import PPO

from drone.rl_env import DroneTrackEnv, heading


def evaluate(path, history=1, randomize=False, seeds=range(1000, 1010), max_speed=2.5):
    model = PPO.load(str(path), device="cpu")
    env = DroneTrackEnv(randomize=randomize, history=history, max_speed=max_speed)
    wins, yaws, rms = 0, [], []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        errs = []
        while True:
            obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            yaws.append(abs(np.degrees(heading(env.seen.R))))
            errs.append(float(np.linalg.norm(obs[-env.observation_space.shape[0] // history:][:3])))
            if term or trunc:
                wins += bool(trunc) and not bool(term)
                break
        rms.append(np.sqrt(np.mean(np.square(errs))))
    return {"success": wins, "n": len(seeds), "mean_yaw_deg": float(np.mean(yaws)), "max_yaw_deg": float(np.max(yaws)),
            "rms_cm": 100 * float(np.mean(rms))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--history", type=int, default=1)
    ap.add_argument("--faults", action="store_true", help="also evaluate with random faults")
    ap.add_argument("--max-speed", type=float, default=2.5, help="evaluation mission speed cap (SPEC 10.6)")
    args = ap.parse_args()
    for rnd in ([False, True] if args.faults else [False]):
        r = evaluate(args.model, args.history, rnd, max_speed=args.max_speed)
        print(f"{args.model} {'random faults' if rnd else 'nominal':<13} success {r['success']}/{r['n']}  "
              f"mean |yaw| {r['mean_yaw_deg']:.1f} deg  max |yaw| {r['max_yaw_deg']:.1f} deg  "
              f"RMS error {r['rms_cm']:.1f} cm (observed)", flush=True)


if __name__ == "__main__":
    main()
