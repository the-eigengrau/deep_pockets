import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.env_portfolio import PortfolioEnv
from src.baselines import (
    equal_weight_strategy,
    momentum_strategy,
    sentiment_strategy,
    random_strategy,
)


# ------------------------------------------------------
# Split data
# ------------------------------------------------------
def split_data(df, train_start, train_end, test_end):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    train_df = df[(df["date"] >= train_start) & (df["date"] <= train_end)].copy()
    test_df  = df[(df["date"] >  train_end) & (df["date"] <= test_end)].copy()
    return train_df, test_df


# ------------------------------------------------------
# Evaluate RL model (record NAV, weights, actions)
# ------------------------------------------------------
def evaluate_rl(model, vec_env, raw_env, initial=100000):
    obs = vec_env.reset()
    done = False

    nav = [initial]
    weights_list = []
    actions_list = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, infos = vec_env.step(action)

        raw_ret = infos[0]["raw_reward"]
        nav.append(nav[-1] * (1 + raw_ret))

        # record for heatmaps
        weights_list.append(raw_env._w.copy())
        actions_list.append(action[0])

        done = bool(dones[0])

    return np.array(nav), np.array(weights_list), np.array(actions_list)


# ------------------------------------------------------
# Compute baselines on test set
# ------------------------------------------------------
def compute_baseline_test_navs(test_df):
    from src.baselines import ret_1d

    test_dates = test_df["date"].unique()

    ew_d   = equal_weight_strategy("D").loc[test_dates]
    ew_m   = equal_weight_strategy("M").loc[test_dates]
    mom    = momentum_strategy().loc[test_dates]
    sent   = sentiment_strategy().loc[test_dates]
    rand_s = random_strategy().loc[test_dates]

    # Convert returns → NAV
    def nav_from_returns(r):
        return (100000 * (1 + r).cumprod()).values

    return {
        "EW Daily":   nav_from_returns(ew_d),
        "EW Monthly": nav_from_returns(ew_m),
        "Momentum":   nav_from_returns(mom),
        "Sentiment":  nav_from_returns(sent),
        "Random":     nav_from_returns(rand_s),
    }


# ------------------------------------------------------
# Metrics
# ------------------------------------------------------
def compute_metrics(nav):
    R = nav[1:] / nav[:-1] - 1
    sharpe = R.mean() / R.std() * np.sqrt(252) if R.std() > 0 else 0
    dd = nav / np.maximum.accumulate(nav) - 1
    mdd = dd.min()
    cum = nav[-1] / nav[0] - 1
    return cum, sharpe, mdd


# ------------------------------------------------------
# MAIN RUNNER
# ------------------------------------------------------
def main(args):
    df = pd.read_csv(args.data)
    df["date"] = pd.to_datetime(df["date"])

    tickers = df["ticker"].unique().tolist()
    train_df, test_df = split_data(df, args.train_start, args.train_end, args.test_end)

    # output directory
    out_dir = f"./figs/{args.agent}"
    os.makedirs(out_dir, exist_ok=True)

    print(f"=== Training {args.agent.upper()} ===")

    # ------------ TRAIN ENV ------------
    train_env_raw = PortfolioEnv(
        train_df, tickers,
        transaction_cost=args.tc,
        max_w_change=args.max_w_change,
        reward_scale=args.reward_scale,
    )
    train_env = DummyVecEnv([lambda: train_env_raw])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)

    # ------------ MODEL ------------
    agent = args.agent.lower()

    if agent == "ppo":
        model = PPO(
            "MlpPolicy", train_env,
            learning_rate=3e-4, batch_size=128,
            gamma=0.95, n_steps=2048,
            clip_range=0.2, verbose=1, device="cpu"
        )
    elif agent == "sac":
        model = SAC(
            "MlpPolicy", train_env,
            learning_rate=1e-4, batch_size=128,
            gamma=0.99, tau=0.005,
            train_freq=1, gradient_steps=1,
            verbose=1, device="cuda"
        )
    elif agent == "td3":
        model = TD3(
            "MlpPolicy", train_env,
            learning_rate=1e-4, batch_size=128,
            gamma=0.99, tau=0.01,
            policy_delay=2, verbose=1, device="cuda"
        )

    # ------------ TRAIN ------------
    model.learn(total_timesteps=args.timesteps)

    # Save normalizer
    norm_path = f"{out_dir}/normalizer.pkl"
    train_env.save(norm_path)

    # ------------ TEST ENV ------------
    test_env_raw = PortfolioEnv(
        test_df, tickers,
        transaction_cost=args.tc,
        max_w_change=args.max_w_change,
        reward_scale=args.reward_scale
    )
    test_env = DummyVecEnv([lambda: test_env_raw])
    test_env = VecNormalize.load(norm_path, test_env)
    test_env.training = False
    test_env.norm_reward = False

    # ------------ TEST RL ------------
    rl_nav, rl_weights, rl_actions = evaluate_rl(model, test_env, test_env_raw)

    # ------------ BASELINES ------------
    baselines = compute_baseline_test_navs(test_df)

    # ------------ METRICS CSV ------------
    rows = {}
    rows["RL"] = compute_metrics(rl_nav)

    for name, nav in baselines.items():
        rows[name] = compute_metrics(nav)

    metrics_df = pd.DataFrame(rows, index=["Cumulative", "Sharpe", "MaxDD"])
    metrics_df.to_csv(f"{out_dir}/metrics.csv")
    print(metrics_df)

    # ------------ 1. NAV COMPARISON ------------
    plt.figure(figsize=(14, 6))
    plt.plot(rl_nav, label=f"{agent.upper()} RL", linewidth=2)
    for name, nav in baselines.items():
        plt.plot(nav, label=name, alpha=0.8)
    plt.legend()
    plt.title("Test NAV: RL vs Baselines")
    plt.savefig(f"{out_dir}/nav_compare.png")
    plt.close()

    # ------------ 2. ROLLING SHARPE ------------
    def rolling_sharpe(nav, win=63):
        r = nav[1:] / nav[:-1] - 1
        s = pd.Series(r)
        return s.rolling(win).mean() / s.rolling(win).std()

    plt.figure(figsize=(14, 6))
    plt.plot(rolling_sharpe(rl_nav), label=f"{agent.upper()}")
    for name, nav in baselines.items():
        plt.plot(rolling_sharpe(nav), label=name)
    plt.legend()
    plt.title("Rolling Sharpe (3M)")
    plt.savefig(f"{out_dir}/rolling_sharpe.png")
    plt.close()

    # ------------ 3. DRAWDOWN ------------
    def dd(nav):
        peak = np.maximum.accumulate(nav)
        return nav/peak - 1

    plt.figure(figsize=(14, 6))
    plt.plot(dd(rl_nav), label=f"{agent.upper()}")
    for name, nav in baselines.items():
        plt.plot(dd(nav), label=name)
    plt.legend()
    plt.title("Drawdown Comparison")
    plt.savefig(f"{out_dir}/drawdown.png")
    plt.close()

    # ------------ 4. WEIGHT HEATMAP ------------
    plt.figure(figsize=(12, 6))
    plt.imshow(rl_weights.T, aspect="auto", cmap="viridis")
    plt.colorbar()
    plt.yticks(range(len(tickers)), tickers)
    plt.title("RL Portfolio Weights (Test)")
    plt.savefig(f"{out_dir}/weights_heatmap.png")
    plt.close()

    # ------------ 5. ACTION HISTOGRAM ------------
    plt.figure(figsize=(14, 6))
    plt.hist(rl_actions.flatten(), bins=60, alpha=0.8)
    plt.title("RL Action Distribution (Test)")
    plt.xlabel("Δ Weight")
    plt.savefig(f"{out_dir}/action_hist.png")
    plt.close()

    print(f"\nAll results saved to: {out_dir}")


# ------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--agent", type=str, required=True,
                        choices=["ppo", "sac", "td3"])
    parser.add_argument("--data", type=str, default="./data/features_with_prices.csv")

    parser.add_argument("--train_start", type=str, default="2023-01-01")
    parser.add_argument("--train_end",   type=str, default="2024-06-30")
    parser.add_argument("--test_end",    type=str, default="2025-11-01")

    parser.add_argument("--timesteps", type=int, default=300000)
    parser.add_argument("--tc", type=float, default=0.001)
    parser.add_argument("--max_w_change", type=float, default=0.10)
    parser.add_argument("--reward_scale", type=float, default=100.0)

    args = parser.parse_args()
    main(args)
