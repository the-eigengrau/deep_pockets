import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


class PortfolioEnv(gym.Env):
    """
    Multi-asset portfolio allocation environment.

    Design:
    - Observation = [features for all tickers at day t, current portfolio weights]
    - Action = change in weights per ticker (delta w), clipped to +/- max_w_change
    - No shorting: weights clipped to [0, 1] and renormalized to sum to 1
    - Reward = (daily portfolio return - transaction_cost * turnover) * reward_scale
    - We also return the unscaled raw daily return in `info["raw_reward"]`
      so we can reconstruct NAV correctly outside the env.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        tickers,
        transaction_cost: float = 0.001,
        max_w_change: float = 0.10,
        reward_scale: float = 100.0,
    ):
        super().__init__()

        self.df = df.sort_values(["date", "ticker"]).reset_index(drop=True)
        self.tickers = list(tickers)
        self.n_assets = len(self.tickers)
        self.transaction_cost = transaction_cost
        self.max_w_change = max_w_change
        self.reward_scale = reward_scale

        # All feature columns except these structural ones
        self.feature_cols = [
            c for c in df.columns
            if c not in ["date", "ticker", "adj_close"]
        ]

        # Pivot into a panel:
        #   index: date
        #   columns: (feature, ticker) MultiIndex
        # Later we just flatten .values at each step.
        self.feature_panel = (
            df.pivot(index="date", columns="ticker", values=self.feature_cols)
              .sort_index()
        )

        # Daily returns panel, one column per ticker
        # ret_1d is in percent (e.g., 0.5 for 0.5%), so divide by 100 → decimal
        self.returns_panel = (
            df.pivot(index="date", columns="ticker", values="ret_1d")
              .sort_index() / 100.0
        )

        # Fill any missing values with 0 so the agent never sees NaNs
        self.feature_panel = self.feature_panel.fillna(0.0)
        self.returns_panel = self.returns_panel.fillna(0.0)

        self.dates = self.returns_panel.index.tolist()
        # Last valid step index (we use returns at current_step)
        self.max_step = len(self.dates) - 2

        # Observation: flattened features + current weights
        obs_dim = self.n_assets * len(self.feature_cols) + self.n_assets
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # Action: delta weight for each asset
        self.action_space = spaces.Box(
            low=-self.max_w_change,
            high=self.max_w_change,
            shape=(self.n_assets,),
            dtype=np.float32,
        )

        # Internal state
        self._current_step = None
        self._w = None  # current portfolio weights
        self.last_raw_reward = 0.0

    # -----------------------------------------------------
    # Gymnasium API: reset() → (obs, info)
    # -----------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self._current_step = 0
        # Start equal-weight across all assets
        self._w = np.ones(self.n_assets) / self.n_assets
        self.last_raw_reward = 0.0

        obs = self._get_obs()
        info = {}
        return obs, info

    # -----------------------------------------------------
    # Gymnasium API: step() → (obs, reward, terminated, truncated, info)
    # -----------------------------------------------------
    def step(self, action):
        # Clip action to allowed change
        delta_w = np.clip(action, -self.max_w_change, self.max_w_change)
        new_w = self._w + delta_w

        # No shorting
        new_w = np.clip(new_w, 0.0, 1.0)

        # Renormalize to sum to 1 (fully invested)
        if new_w.sum() == 0.0:
            new_w = np.ones(self.n_assets) / self.n_assets
        else:
            new_w = new_w / new_w.sum()

        # Compute transaction cost = cost * L1 turnover
        turnover = np.abs(new_w - self._w).sum()
        tc_cost = self.transaction_cost * turnover

        # Portfolio daily return (unscaled)
        ret_vec = self.returns_panel.iloc[self._current_step].values
        raw_reward = float(np.dot(new_w, ret_vec) - tc_cost)

        # Save raw reward so we can debug / inspect
        self.last_raw_reward = raw_reward

        # Scale reward for RL stability
        reward = raw_reward * self.reward_scale

        # Advance environment
        self._w = new_w
        self._current_step += 1

        terminated = self._current_step >= self.max_step
        truncated = False

        obs = self._get_obs()
        info = {"raw_reward": raw_reward}

        return obs, reward, terminated, truncated, info

    # -----------------------------------------------------
    # Helper to assemble observation vector
    # -----------------------------------------------------
    def _get_obs(self):
        # feature_panel row shape: (feature_dim_per_asset, n_assets) or flattened
        row_feats = self.feature_panel.iloc[self._current_step].values.flatten()
        obs = np.concatenate([row_feats, self._w], dtype=np.float32)
        return obs

    def render(self):
        # No custom render implemented; could print current weights, etc.
        pass
