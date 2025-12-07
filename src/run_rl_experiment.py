import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.env_portfolio import PortfolioEnv


# -----------------------------------------------------
# Train / Test split helper
# -----------------------------------------------------
def split_data(df, train_start, train_end, test_end):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    train_df = df[(df["date"] >= train_start) & (df["date"] <= train_end)].copy()
    test_df = df[(df["date"] > train_end) & (df["date"] <= test_end)].copy()
    return train_df, test_df


# -----------------------------------------------------
# PPO schedule: LR / clip decay over time
# -----------------------------------------------------
def linear_schedule(initial_value):
    """
    SB3 passes 'progress' from 1 → 0 during training.
    We scale the learning rate / clip_range with this progress.
    """
    def func(progress):
        return progress * initial_value
    return func


# -----------------------------------------------------
# Evaluation in VecEnv / VecNormalize world
# -----------------------------------------------------
def evaluate(model, env, initial_value=100000):
    """
    Evaluate a trained model on a VecEnv (with possible VecNormalize).
    - VecEnv reset() returns obs only.
    - VecEnv step() returns (obs, rewards, dones, infos)
    - For single env, rewards is shape (1,), dones is (1,), infos is [dict]
    """
    obs = env.reset()
    done = False
    nav = [initial_value]
    rewards = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, infos = env.step(action)

        # reward is a vector of length n_envs; we have 1 env
        r = float(reward[0])
        rewards.append(r)

        # infos is a list of dicts (one per env) in DummyVecEnv
        info_dict = infos[0] if isinstance(infos, list) else infos

        # raw_reward is the unscaled daily return (from env.step)
        raw_ret = info_dict.get("raw_reward", r / 100.0)

        nav.append(nav[-1] * (1 + raw_ret))

        done = bool(dones[0])

    return np.array(nav), np.array(rewards)


# -----------------------------------------------------
# Portfolio performance metrics
# -----------------------------------------------------
def compute_metrics(nav: np.ndarray):
    """
    Given NAV (array of portfolio values), compute:
    - cumulative return
    - annualized Sharpe ratio (252 trading days)
    - max drawdown
    """
    ret = nav[1:] / nav[:-1] - 1.0
    if ret.std() > 0:
        sharpe = ret.mean() / ret.std() * np.sqrt(252)
    else:
        sharpe = 0.0

    running_max = np.maximum.accumulate(nav)
    drawdown = nav / running_max - 1.0
    mdd = drawdown.min()

    cumulative = nav[-1] / nav[0] - 1.0

    return {"cumulative": cumulative, "sharpe": sharpe, "mdd": mdd}


# -----------------------------------------------------
# Main experiment runner
# -----------------------------------------------------
def run_experiment(
    agent_name: str,
    df: pd.DataFrame,
    train_start: str,
    train_end: str,
    test_end: str,
    timesteps: int = 300_000,
    tc: float = 0.001,
    max_w_change: float = 0.10,
    reward_scale: float = 100.0,
):
    tickers = df["ticker"].unique().tolist()
    train_df, test_df = split_data(df, train_start, train_end, test_end)

    # -------------------------------
    # Build train env with VecNormalize
    # -------------------------------
    train_env = DummyVecEnv([
        lambda: PortfolioEnv(
            train_df,
            tickers,
            transaction_cost=tc,
            max_w_change=max_w_change,
            reward_scale=reward_scale,
        )
    ])

    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    # -------------------------------
    # Build model depending on agent
    # -------------------------------
    agent_name = agent_name.lower()
    if agent_name == "ppo":
        device = "cpu"
        '''model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            device=device,
            learning_rate=linear_schedule(3e-4),
            clip_range=linear_schedule(0.2),
            batch_size=256,
            gamma=0.99,
        )'''
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            batch_size=128,
            gamma=0.95,
            n_steps=2048,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1,
            device=device,
        )
    elif agent_name == "sac":
        device = "cuda"
        '''model = SAC(
            "MlpPolicy",
            train_env,
            verbose=1,
            device=device,
            learning_rate=3e-4,
            batch_size=256,
            gamma=0.99,
            tau=0.005,
        )'''
        model = SAC(
            "MlpPolicy",
            train_env,
            learning_rate=1e-4,
            batch_size=128,
            gamma=0.99,
            tau=0.005,
            train_freq=1,
            gradient_steps=1,
            verbose=1,
            device=device,
        )
    elif agent_name == "td3":
        device = "cuda"
        '''model = TD3(
            "MlpPolicy",
            train_env,
            verbose=1,
            device=device,
            learning_rate=3e-4,
            batch_size=256,
            gamma=0.99,
            tau=0.005,
            policy_delay=2,
        )'''
        model = TD3(
            "MlpPolicy",
            train_env,
            learning_rate=1e-4,
            batch_size=128,
            gamma=0.99,
            tau=0.01,
            policy_delay=2,
            verbose=1,
            device=device,
        )

    else:
        raise ValueError(f"Unknown agent: {agent_name}")

    # -------------------------------
    # Train
    # -------------------------------
    model.learn(total_timesteps=timesteps)

    # Save normalizer stats so test env uses same scaling
    normalizer_path = f"./figs/rl_results/{agent_name}/normalizer.pkl"
    os.makedirs(os.path.dirname(normalizer_path), exist_ok=True)
    train_env.save(normalizer_path)

    # -------------------------------
    # Build test env with same VecNormalize stats
    # -------------------------------
    test_env = DummyVecEnv([
        lambda: PortfolioEnv(
            test_df,
            tickers,
            transaction_cost=tc,
            max_w_change=max_w_change,
            reward_scale=reward_scale,
        )
    ])
    test_env = VecNormalize.load(normalizer_path, test_env)
    test_env.training = False
    test_env.norm_reward = False  # don't normalize rewards in evaluation

    # -------------------------------
    # Evaluate
    # -------------------------------
    train_nav, train_rewards = evaluate(model, train_env)
    test_nav, test_rewards = evaluate(model, test_env)

    # -------------------------------
    # Save results
    # -------------------------------
    out_dir = f"./figs/rl_results/{agent_name}/"
    os.makedirs(out_dir, exist_ok=True)

    # NAV curves
    plt.figure(figsize=(14, 6))
    plt.plot(train_nav, label="Train NAV")
    plt.plot(
        range(len(train_nav), len(train_nav) + len(test_nav)),
        test_nav,
        label="Test NAV",
    )
    plt.title(f"{agent_name.upper()} NAV Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "nav_curve.png"))
    plt.close()

    # Reward curves
    plt.figure(figsize=(14, 6))
    plt.plot(train_rewards, label="Train Reward")
    plt.plot(test_rewards, label="Test Reward")
    plt.title(f"{agent_name.upper()} Reward Curve (scaled)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "reward_curve.png"))
    plt.close()

    # Metrics
    metrics = pd.DataFrame(
        {
            "train": compute_metrics(train_nav),
            "test": compute_metrics(test_nav),
        }
    )
    metrics.to_csv(os.path.join(out_dir, "metrics.csv"))

    return metrics


# -----------------------------------------------------
# CLI
# -----------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=str, choices=["ppo", "sac", "td3"], default="ppo")
    parser.add_argument("--data", type=str, default="./data/features_with_prices.csv")

    parser.add_argument("--train_start", type=str, default="2023-01-01")
    parser.add_argument("--train_end", type=str, default="2024-06-30")
    parser.add_argument("--test_end", type=str, default="2025-11-01")

    parser.add_argument("--timesteps", type=int, default=300000)
    parser.add_argument("--tc", type=float, default=0.001)
    parser.add_argument("--max_w_change", type=float, default=0.10)
    parser.add_argument("--reward_scale", type=float, default=100.0)

    args = parser.parse_args()

    df = pd.read_csv(args.data)
    df["date"] = pd.to_datetime(df["date"])

    results = run_experiment(
        agent_name=args.agent,
        df=df,
        train_start=args.train_start,
        train_end=args.train_end,
        test_end=args.test_end,
        timesteps=args.timesteps,
        tc=args.tc,
        max_w_change=args.max_w_change,
        reward_scale=args.reward_scale,
    )

    print("\n=== FINAL RESULTS ===")
    print(results)
