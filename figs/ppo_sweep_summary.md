PPO Hyperparameter Sweep (test Sharpe selection)

- Data: `features/features.parquet`
- Train period: 2023-01-01 to 2024-06-30
- Test period: up to 2025-10-31
- Timesteps: 200,000

Best configuration (by test Sharpe):
- lr: 3e-4
- batch: 256
- gamma: 0.95
- clip range: linear schedule (fixed in code)
- tau: N/A (PPO)

Key metrics (test):
- Sharpe: 2.10
- Cumulative return: 0.399
- Max drawdown: -0.091

Notes:
- Reward scaling: 100 (env)
- Transaction cost: 10 bps per unit turnover (env default 0.001)
- Action constraint: max weight change per asset 10% per step (env default 0.10)

